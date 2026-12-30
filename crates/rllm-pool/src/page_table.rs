//! Virtualized tensors and logical-to-physical page tables across heterogeneous GPU/DRAM tiers.

use std::collections::BTreeMap;

use crate::allocator::PagedPoolAllocator;
use crate::backend::{PoolBackend, PoolError};
use crate::page::{AllocatedPage, DevicePageEntry, PageSize, ResidencyFlags};
use crate::tier::TierId;

/// Placement & sub-tensor sharding policy for a [`VirtualTensor`].
#[derive(Debug, Clone)]
pub enum ShardingStrategy {
    /// Strict single-tier residency (used for dense trunk, routers, shared experts, recurrent state).
    PinnedSingleTier { tier: TierId },

    /// Greedy allocation along a priority chain (e.g., `[Tier(1), Tier(2)]`).
    PrioritySpill { tier_order: Vec<TierId> },

    /// Frequency-sorted lookup table sharding (designed for Qwen4's 20.5B Engram / PLE table).
    ///
    /// Places up to `hot_fraction` of pages into `warm_vram_tier` (`GPU 1`), automatically spilling
    /// any excess hot pages and the remaining cold Zipf tail into `cold_dram_tier` (`Host DDR5`).
    ZipfRowSharded {
        hot_fraction: f32,
        warm_vram_tier: TierId,
        cold_dram_tier: TierId,
    },

    /// Proportional capacity/bandwidth sharding of one tensor across multiple tiers.
    ///
    /// Allocates consecutive page runs with page-floor quotas, so a tier boundary can
    /// fall inside an item. Data that must stay whole per tier belongs in one tensor
    /// per tier, as [`crate::PlacementPlanner`] does for the routed expert banks.
    ProportionalSplit {
        weights: Vec<(TierId, u32)>,
        spill_tier: Option<TierId>,
    },
}

/// Logical tensor backed by fixed-size pages potentially spanning multiple physical memory tiers.
#[derive(Debug)]
#[must_use = "release the tensor when its pages are no longer needed"]
pub struct VirtualTensor {
    name: String,
    size_bytes: u64,
    page_size: PageSize,
    strategy: ShardingStrategy,
    pages: Vec<AllocatedPage>,
}

impl VirtualTensor {
    /// Allocates physical pages for a logical tensor according to `strategy`.
    pub fn allocate<B: PoolBackend>(
        allocator: &mut PagedPoolAllocator<B>,
        name: impl Into<String>,
        size_bytes: u64,
        flags: ResidencyFlags,
        strategy: ShardingStrategy,
    ) -> Result<Self, PoolError> {
        let name = name.into();
        let page_size = allocator.page_size();
        let total_pages = page_size.pages_for_bytes(size_bytes);
        let checkpoint = allocator.slab_checkpoint();

        let mut pages = match &strategy {
            ShardingStrategy::PinnedSingleTier { tier } => allocator.alloc_pages_with_spill(
                total_pages,
                &[*tier],
                flags.union(ResidencyFlags::PINNED),
            )?,
            ShardingStrategy::PrioritySpill { tier_order } => {
                allocator.alloc_pages_with_spill(total_pages, tier_order, flags)?
            }
            ShardingStrategy::ZipfRowSharded {
                hot_fraction,
                warm_vram_tier,
                cold_dram_tier,
            } => {
                if !(0.0..=1.0).contains(hot_fraction) {
                    return Err(PoolError::InvalidShardingConfig(format!(
                        "hot_fraction must be within 0.0..=1.0, got {hot_fraction}"
                    )));
                }
                let hot_pages = ((total_pages as f64) * f64::from(*hot_fraction)).round() as usize;
                let hot_pages = hot_pages.min(total_pages);
                let cold_pages = total_pages - hot_pages;

                // Hot Zipf prefix tries Peer GPU VRAM first, spilling gracefully into Pinned DRAM.
                let mut all = allocator.alloc_pages_with_spill(
                    hot_pages,
                    &[*warm_vram_tier, *cold_dram_tier],
                    flags.union(ResidencyFlags::HOT_ZIPF),
                )?;

                if cold_pages > 0 {
                    match allocator.alloc_pages_with_spill(cold_pages, &[*cold_dram_tier], flags) {
                        Ok(cold_alloc) => all.extend(cold_alloc),
                        Err(err) => {
                            allocator.free_pages(&all)?;
                            allocator.trim_idle_since(checkpoint)?;
                            return Err(err);
                        }
                    }
                }
                all
            }
            ShardingStrategy::ProportionalSplit {
                weights,
                spill_tier,
            } => {
                let weight_sum: u64 = weights.iter().map(|(_, w)| u64::from(*w)).sum();
                if weights.is_empty() || weight_sum == 0 {
                    return Err(PoolError::InvalidShardingConfig(
                        "ProportionalSplit requires non-zero weights".to_string(),
                    ));
                }

                let mut all = Vec::new();
                let mut assigned = 0usize;

                for (idx, &(tier, w)) in weights.iter().enumerate() {
                    let quota = if idx + 1 == weights.len() {
                        total_pages.saturating_sub(assigned)
                    } else {
                        ((total_pages as u128 * u128::from(w)) / u128::from(weight_sum)) as usize
                    };
                    assigned += quota;

                    let mut chain = vec![tier];
                    for &(other_tier, _) in weights {
                        if other_tier != tier {
                            chain.push(other_tier);
                        }
                    }
                    if let Some(st) = *spill_tier
                        && !chain.contains(&st)
                    {
                        chain.push(st);
                    }

                    match allocator.alloc_pages_with_spill(quota, &chain, flags) {
                        Ok(chunk) => all.extend(chunk),
                        Err(err) => {
                            allocator.free_pages(&all)?;
                            allocator.trim_idle_since(checkpoint)?;
                            return Err(err);
                        }
                    }
                }
                all
            }
        };

        for page in &mut pages {
            page.tensor_owned = true;
        }
        Ok(Self {
            name,
            size_bytes,
            page_size,
            strategy,
            pages,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn size_bytes(&self) -> u64 {
        self.size_bytes
    }

    pub fn page_size(&self) -> PageSize {
        self.page_size
    }

    pub fn strategy(&self) -> &ShardingStrategy {
        &self.strategy
    }

    pub fn pages(&self) -> &[AllocatedPage] {
        &self.pages
    }

    pub fn num_pages(&self) -> usize {
        self.pages.len()
    }

    /// Exports the flat 16-byte `#[repr(C)]` page table ready for `cuMemcpyHtoD` to GPU memory.
    pub fn export_device_page_table(&self) -> Vec<DevicePageEntry> {
        self.pages.iter().map(|p| p.to_device_entry()).collect()
    }

    /// Resolves any logical byte offset within `[0, size_bytes)` to its GPU page entry and intra-page offset.
    pub fn resolve_offset(&self, logical_byte_offset: u64) -> Option<(DevicePageEntry, u64)> {
        if logical_byte_offset >= self.size_bytes {
            return None;
        }
        let page_bytes = self.page_size.bytes();
        let page_idx = (logical_byte_offset / page_bytes) as usize;
        let intra_offset = logical_byte_offset % page_bytes;
        self.pages
            .get(page_idx)
            .map(|p| (p.to_device_entry(), intra_offset))
    }

    /// Summarizes how many physical page bytes of this tensor live in each tier.
    pub fn tier_byte_breakdown(&self) -> BTreeMap<TierId, u64> {
        let mut map = BTreeMap::new();
        let page_bytes = self.page_size.bytes();
        for p in &self.pages {
            *map.entry(p.tier_id).or_insert(0) += page_bytes;
        }
        map
    }

    /// Releases all pages to their original pool. On error the tensor stays
    /// intact so the owner can retry with the correct allocator.
    pub fn release<B: PoolBackend>(
        &mut self,
        allocator: &mut PagedPoolAllocator<B>,
    ) -> Result<(), PoolError> {
        allocator.free_tensor_pages(self.pages.iter())?;
        self.pages.clear();
        self.size_bytes = 0;
        Ok(())
    }
}
