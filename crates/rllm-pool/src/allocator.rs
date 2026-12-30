//! Multi-tier fixed-page slab allocator with watermark reservation and spill-over rollback.

use std::collections::HashSet;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::backend::{PoolBackend, PoolError, TierSlabHandle};
use crate::page::{AllocatedPage, PageSize, ResidencyFlags};
use crate::tier::{TierDescriptor, TierId, TopologyProfile};

/// Error returned by [`PagedPoolAllocator::destroy`] when releasing slabs fails,
/// returning ownership of the backend alongside the first physical release error.
pub struct DestroyError<B> {
    pub backend: B,
    pub error: PoolError,
}

impl<B> fmt::Debug for DestroyError<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DestroyError")
            .field("error", &self.error)
            .finish_non_exhaustive()
    }
}

impl<B> fmt::Display for DestroyError<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.error, f)
    }
}

impl<B> std::error::Error for DestroyError<B> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.error)
    }
}

impl<B> From<DestroyError<B>> for PoolError {
    fn from(value: DestroyError<B>) -> Self {
        value.error
    }
}

static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

/// Point-in-time capacity and utilization report for a single physical memory tier.
#[derive(Debug, Clone)]
pub struct TierUsageStats {
    pub tier_id: TierId,
    pub tier_name: String,
    pub page_size: PageSize,
    pub total_pages: usize,
    pub used_pages: usize,
    pub free_pages: usize,
    pub used_bytes: u64,
    /// Physical backing retained by the backend, including reusable free pages.
    pub committed_bytes: u64,
    pub usable_bytes: u64,
}

impl TierUsageStats {
    pub fn utilization_pct(&self) -> f32 {
        if self.total_pages == 0 {
            0.0
        } else {
            (self.used_pages as f32 / self.total_pages as f32) * 100.0
        }
    }
}

struct PhysicalTierPool {
    descriptor: TierDescriptor,
    slab: Option<TierSlabHandle>,
    /// First checkout on this slab. Rollback leaves earlier cached slabs intact.
    slab_generation: u64,
    /// Zero means free. Every checkout gets a unique generation within the allocator.
    generations: Vec<u64>,
    free_list: Vec<u32>,
}

impl PhysicalTierPool {
    fn new(descriptor: TierDescriptor, page_size: PageSize) -> Result<Self, PoolError> {
        let count = u32::try_from(descriptor.usable_bytes() / page_size.bytes())
            .map_err(|_| PoolError::InvalidShardingConfig("tier exceeds u32 page count".into()))?;
        Ok(Self {
            descriptor,
            slab: None,
            slab_generation: 0,
            generations: vec![0; count as usize],
            free_list: (0..count).rev().collect(),
        })
    }

    fn used_pages(&self) -> usize {
        self.generations.len() - self.free_list.len()
    }

    fn free_pages(&self) -> usize {
        self.free_list.len()
    }

    fn ensure_slab<B: PoolBackend>(
        &mut self,
        backend: &mut B,
        page_bytes: u64,
        generation: u64,
    ) -> Result<TierSlabHandle, PoolError> {
        if let Some(slab) = self.slab {
            return Ok(slab);
        }
        let bytes = (self.generations.len() as u64) * page_bytes;
        let slab = backend.allocate_tier_slab(&self.descriptor, bytes)?;
        self.slab = Some(slab);
        self.slab_generation = generation;
        if slab.tier_id != self.descriptor.id || slab.size_bytes < bytes {
            return Err(PoolError::BackendFailure(
                "invalid tier slab returned by backend".into(),
            ));
        }
        Ok(slab)
    }
}

/// Heterogeneous multi-tier paged pool allocator.
///
/// Manages fixed-size page pools across `HotPrimaryVram` (`GPU 0`), `WarmPeerVram` (`GPU 1`),
/// and `ColdPinnedDram` (`Host DDR5`), supporting transactional spill-over allocations.
pub struct PagedPoolAllocator<B: PoolBackend> {
    // Taken only by destroy(), after all physical slabs have been returned.
    backend: Option<B>,
    id: u64,
    next_generation: u64,
    page_size: PageSize,
    pools: Vec<PhysicalTierPool>,
}

impl<B: PoolBackend> PagedPoolAllocator<B> {
    /// Creates the page metadata. The first use of a tier commits its usable
    /// capacity as one contiguous slab, retained for reuse. For a fixed model,
    /// [`crate::PlacementPlanner::allocate_qwen4`] limits slabs to the planned sizes.
    pub fn new(
        backend: B,
        topology: &TopologyProfile,
        page_size: PageSize,
    ) -> Result<Self, PoolError> {
        let mut pools = Vec::with_capacity(topology.tiers.len());
        let mut ids = HashSet::new();
        for tier in &topology.tiers {
            if !ids.insert(tier.id) {
                return Err(PoolError::InvalidShardingConfig(format!(
                    "duplicate tier {}",
                    tier.id
                )));
            }
            pools.push(PhysicalTierPool::new(tier.clone(), page_size)?);
        }
        // fetch_update supports the workspace's pre-1.100 Rust toolchains.
        #[allow(deprecated)]
        let id = NEXT_POOL_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .map_err(|_| PoolError::BackendFailure("pool identifiers exhausted".into()))?;
        Ok(Self {
            backend: Some(backend),
            id,
            next_generation: 1,
            page_size,
            pools,
        })
    }

    pub fn page_size(&self) -> PageSize {
        self.page_size
    }

    pub fn backend(&self) -> &B {
        self.backend.as_ref().expect("live allocator")
    }

    pub fn backend_mut(&mut self) -> &mut B {
        self.backend.as_mut().expect("live allocator")
    }

    pub fn free_pages_in_tier(&self, tier_id: TierId) -> Result<usize, PoolError> {
        let pool = self.pool(tier_id)?;
        Ok(pool.free_pages())
    }

    pub fn tier_descriptor(&self, tier_id: TierId) -> Result<&TierDescriptor, PoolError> {
        Ok(&self.pool(tier_id)?.descriptor)
    }

    /// Transactionally allocates `num_pages` walking `tier_order` in priority sequence.
    ///
    /// If the combined free capacity across all listed tiers is insufficient, all tentative
    /// pages are rolled back cleanly before returning [`PoolError::OutOfMemory`].
    pub fn alloc_pages_with_spill(
        &mut self,
        num_pages: usize,
        tier_order: &[TierId],
        flags: ResidencyFlags,
    ) -> Result<Vec<AllocatedPage>, PoolError> {
        if num_pages == 0 {
            return Ok(Vec::new());
        }
        if tier_order.is_empty() {
            return Err(PoolError::InvalidShardingConfig(
                "tier_order cannot be empty".to_string(),
            ));
        }

        // Preflight before reserving host metadata or physical memory. Repeating
        // a tier in a spill order cannot increase its available capacity.
        let mut chunks = Vec::new();
        let mut remaining = num_pages;
        for &tid in tier_order {
            let idx = self.pool_index(tid)?;
            let count = remaining.min(self.pools[idx].free_pages());
            if count > 0 && !chunks.iter().any(|&(i, _)| i == idx) {
                chunks.push((idx, count));
                remaining -= count;
            }
        }
        if remaining > 0 {
            return Err(PoolError::OutOfMemory {
                requested_pages: num_pages,
                allocated_pages: num_pages - remaining,
                page_bytes: self.page_size.bytes(),
            });
        }

        // Resolve every pointer before touching any free list. A failure on a
        // later tier cannot strand either a prefix of that tier or earlier tiers.
        let next_generation = self
            .next_generation
            .checked_add(num_pages as u64)
            .ok_or_else(|| PoolError::BackendFailure("page generations exhausted".into()))?;
        let allocated = match self.resolve_pages(&chunks, num_pages, flags) {
            Ok(pages) => pages,
            Err(err) => {
                self.trim_idle_since(self.next_generation)?;
                return Err(err);
            }
        };
        self.next_generation = next_generation;
        let mut pages = allocated.iter();
        for (idx, count) in chunks {
            let pool = &mut self.pools[idx];
            for page in pages.by_ref().take(count) {
                pool.generations[page.page_index as usize] = page.generation;
            }
            pool.free_list.truncate(pool.free_list.len() - count);
        }
        Ok(allocated)
    }

    fn resolve_pages(
        &mut self,
        chunks: &[(usize, usize)],
        num_pages: usize,
        flags: ResidencyFlags,
    ) -> Result<Vec<AllocatedPage>, PoolError> {
        let mut pages = Vec::with_capacity(num_pages);
        let page_bytes = self.page_size.bytes();
        let backend = self.backend.as_mut().expect("live allocator");
        for &(idx, count) in chunks {
            let pool = &mut self.pools[idx];
            let slab = pool.ensure_slab(backend, page_bytes, self.next_generation)?;
            for &page_index in pool.free_list.iter().rev().take(count) {
                let offset = u64::from(page_index) * page_bytes;
                pages.push(AllocatedPage {
                    tier_id: pool.descriptor.id,
                    tier_kind: pool.descriptor.kind,
                    page_index,
                    page_size: self.page_size,
                    device_ptr: backend.resolve_device_ptr(&slab, offset)?,
                    flags: flags.union(ResidencyFlags::RESIDENT),
                    pool_id: self.id,
                    generation: self.next_generation + pages.len() as u64,
                    tensor_owned: false,
                });
            }
        }
        Ok(pages)
    }

    /// Atomically returns raw allocations. Use [`crate::VirtualTensor::release`]
    /// for pages that are owned by a tensor.
    pub fn free_pages(&mut self, pages: &[AllocatedPage]) -> Result<(), PoolError> {
        self.free_checked(pages.iter(), false)
    }

    pub(crate) fn free_tensor_pages<'a>(
        &mut self,
        pages: impl DoubleEndedIterator<Item = &'a AllocatedPage> + Clone,
    ) -> Result<(), PoolError> {
        self.free_checked(pages, true)
    }

    fn free_checked<'a>(
        &mut self,
        pages: impl DoubleEndedIterator<Item = &'a AllocatedPage> + Clone,
        tensor_owned: bool,
    ) -> Result<(), PoolError> {
        let mut seen = HashSet::new();
        for page in pages.clone() {
            if page.page_size != self.page_size {
                return Err(PoolError::PageSizeMismatch {
                    tier: page.tier_id,
                    expected: self.page_size.bytes(),
                    requested: page.page_size.bytes(),
                });
            }
            let pool = self.pool(page.tier_id)?;
            if page.pool_id != self.id
                || page.tensor_owned != tensor_owned
                || pool.generations.get(page.page_index as usize) != Some(&page.generation)
                || !seen.insert(page.generation)
            {
                return Err(PoolError::InvalidPageFree {
                    tier: page.tier_id,
                    page_index: page.page_index,
                });
            }
        }
        // Reverse order restores the original LIFO order on rollback.
        for page in pages.rev() {
            let idx = self.pool_index(page.tier_id).expect("validated tier");
            let pool = &mut self.pools[idx];
            pool.generations[page.page_index as usize] = 0;
            pool.free_list.push(page.page_index);
        }
        Ok(())
    }

    /// Snapshot of page utilization across all physical memory tiers.
    pub fn stats(&self) -> Vec<TierUsageStats> {
        let page_bytes = self.page_size.bytes();
        self.pools
            .iter()
            .map(|p| {
                let used = p.used_pages();
                TierUsageStats {
                    tier_id: p.descriptor.id,
                    tier_name: p.descriptor.name.clone(),
                    page_size: self.page_size,
                    total_pages: p.generations.len(),
                    used_pages: used,
                    free_pages: p.free_pages(),
                    used_bytes: (used as u64) * page_bytes,
                    committed_bytes: p.slab.map_or(0, |s| s.size_bytes),
                    usable_bytes: (p.generations.len() as u64) * page_bytes,
                }
            })
            .collect()
    }

    /// Releases all underlying physical slabs and consumes the allocator.
    ///
    /// On failure, the backend is still returned inside [`DestroyError`] after
    /// attempting to free every remaining slab.
    pub fn destroy(mut self) -> Result<B, DestroyError<B>> {
        let result = self.release_slabs(|_| true);
        let backend = self.backend.take().expect("live allocator");
        match result {
            Ok(()) => Ok(backend),
            Err(error) => Err(DestroyError { backend, error }),
        }
    }

    /// Returns completely unused slabs to the backend while retaining page capacity.
    pub fn trim_idle_slabs(&mut self) -> Result<(), PoolError> {
        self.trim_idle_since(0)
    }

    pub(crate) fn slab_checkpoint(&self) -> u64 {
        self.next_generation
    }

    pub(crate) fn trim_idle_since(&mut self, checkpoint: u64) -> Result<(), PoolError> {
        self.release_slabs(|pool| pool.slab_generation >= checkpoint && pool.used_pages() == 0)
    }

    fn release_slabs(
        &mut self,
        release: impl Fn(&PhysicalTierPool) -> bool,
    ) -> Result<(), PoolError> {
        let Some(backend) = &mut self.backend else {
            return Ok(());
        };
        let mut result = Ok(());
        for pool in &mut self.pools {
            if release(pool)
                && let Some(slab) = pool.slab.take()
            {
                // Keep the first error but attempt every remaining release.
                result = result.and(backend.free_tier_slab(slab));
            }
        }
        result
    }

    fn pool(&self, tier_id: TierId) -> Result<&PhysicalTierPool, PoolError> {
        self.pools
            .iter()
            .find(|p| p.descriptor.id == tier_id)
            .ok_or(PoolError::UnknownTier(tier_id))
    }

    fn pool_index(&self, tier_id: TierId) -> Result<usize, PoolError> {
        self.pools
            .iter()
            .position(|p| p.descriptor.id == tier_id)
            .ok_or(PoolError::UnknownTier(tier_id))
    }
}

impl<B: PoolBackend> Drop for PagedPoolAllocator<B> {
    fn drop(&mut self) {
        let _ = self.release_slabs(|_| true);
    }
}
