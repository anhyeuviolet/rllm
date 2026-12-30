//! Heterogeneous placement planner for `Qwen4-35B-A3B` across asymmetric multi-GPU pools.

use std::fmt;
use std::ops::Range;

use crate::allocator::{PagedPoolAllocator, TierUsageStats};
use crate::backend::{MockPoolBackend, PoolBackend, PoolError};
use crate::page::{PageSize, ResidencyFlags};
use crate::page_table::{ShardingStrategy, VirtualTensor};
use crate::tier::{TierId, TopologyProfile};

const MOE_BANK: &str = "model.moe_routed_256x40l";
const MOE_PRIMARY_BANK: &str = "model.moe_routed.primary";
const MOE_PEER_BANK: &str = "model.moe_routed.peer";
const KV_CACHE: &str = "cache.qsa_sparse_kv_10l";
const LAYERS: usize = 40;
const EXPERTS: usize = 256;

/// Memory footprint specification for a `Qwen4-35B-A3B` deployment profile.
#[derive(Debug, Clone)]
pub struct Qwen4ModelConfig {
    pub profile_name: String,
    /// Embeddings, norms, 30× Gated DeltaNet trunk, 10× QSA projections, routers, 40× shared experts.
    pub dense_trunk_bytes: u64,
    /// Recurrent linear-attention state across 30 Gated DeltaNet layers.
    pub deltanet_state_bytes: u64,
    /// 40 layers × 256 routed experts (~31.5B params).
    pub routed_experts_bytes: u64,
    /// Layer-2 20.5B Engram / PLE lookup table (`per_layer_token_embd.weight`).
    pub engram_table_bytes: u64,
    pub engram_quant_flag: ResidencyFlags,
    /// Fraction of Engram rows prioritized for GPU 1 VRAM under Zipf sorting.
    pub engram_hot_fraction: f32,
    /// 2B Multi-Token Prediction (MTP) draft module.
    pub mtp_head_bytes: u64,
    /// Target QSA sparse KV-cache reservation (10 QSA layers).
    pub qsa_kv_cache_bytes: u64,
    /// Routed experts of every layer placed on GPU 1, out of [`Self::ROUTED_EXPERTS`].
    /// Zero keeps the whole bank on GPU 0. 64 is the `3 : 1` (`192 : 64`) split.
    pub peer_experts: usize,
    /// Fail the plan when the QSA KV cache does not fit on GPU 0, instead of spilling it.
    pub kv_cache_primary_only: bool,
}

impl Qwen4ModelConfig {
    /// Routed experts per layer.
    pub const ROUTED_EXPERTS: usize = EXPERTS;

    /// Sweet-spot profile for `48 GiB + 16 GiB`:
    /// - Trunk + Routed MoE in native Blackwell FP8 (~35.0 GiB) + 8 GiB QSA KV cache on GPU 0
    /// - 20.5B Engram table quantized to INT4/NVFP4 (~10.5 GiB) + 2B MTP FP8 (~2.0 GiB) fitting 100% on GPU 1!
    /// - **0 bytes** of model weights spilled to slow DDR5 RAM!
    pub fn phase1_fp8_trunk_int4_engram() -> Self {
        let gib = TopologyProfile::GIB;
        let mib = TopologyProfile::MIB;
        Self {
            profile_name: "Qwen4-35B-A3B (FP8 Trunk + INT4 Engram + 128K QSA KV)".to_string(),
            dense_trunk_bytes: 3584 * mib,      // 3.5 GiB
            deltanet_state_bytes: 1024 * mib,   // 1.0 GiB
            routed_experts_bytes: 31_744 * mib, // 31.0 GiB
            engram_table_bytes: 10_752 * mib,   // 10.5 GiB (INT4 / block-scaled NVFP4)
            engram_quant_flag: ResidencyFlags::QUANT_INT4,
            engram_hot_fraction: 1.0,
            mtp_head_bytes: 2 * gib,     // 2.0 GiB
            qsa_kv_cache_bytes: 8 * gib, // 8.0 GiB (~256K+ effective QSA context)
            peer_experts: 0,
            kv_cache_primary_only: false,
        }
    }

    /// Uncompressed FP8 Engram profile (~60.5 GiB weights + 8 GiB KV):
    /// Demonstrates Zipfian sub-tensor paging of the 20.5 GiB FP8 Engram table across
    /// RTX 5070 Ti and pinned DDR5 with zero OOM. On the reference topology 12,768 MiB of
    /// hot pages fit the peer beside the MTP head and 8,224 MiB go to the host.
    pub fn phase1_full_fp8_zipf_engram() -> Self {
        let gib = TopologyProfile::GIB;
        let mib = TopologyProfile::MIB;
        Self {
            profile_name: "Qwen4-35B-A3B (Full FP8 60.5 GiB + Zipf Engram Sharding)".to_string(),
            dense_trunk_bytes: 3584 * mib,
            deltanet_state_bytes: 1024 * mib,
            routed_experts_bytes: 31_744 * mib,
            engram_table_bytes: 20_992 * mib, // 20.5 GiB FP8
            engram_quant_flag: ResidencyFlags::QUANT_FP8,
            engram_hot_fraction: 0.75,
            mtp_head_bytes: 2 * gib,
            qsa_kv_cache_bytes: 8 * gib,
            peer_experts: 0,
            kv_cache_primary_only: false,
        }
    }

    /// Ultra-long-context (1M token) profile: Reserves 18 GiB for QSA KV cache on GPU 0 by
    /// splitting the 31 GiB FP8 MoE experts in an asymmetric `3 : 1` (`192 : 64` experts) ratio
    /// across GPU 0 and GPU 1.
    ///
    /// The split follows memory, not compute. On the capacities the reference node
    /// reports, GPU 0 is 496 MiB short at `192 : 64`, so this profile fails there
    /// rather than move part of the KV cache; `peer_experts = 68` is the smallest fit.
    pub fn phase3_asymmetric_moe_1m_context() -> Self {
        let gib = TopologyProfile::GIB;
        let mib = TopologyProfile::MIB;
        Self {
            profile_name: "Qwen4-35B-A3B (1M Context + 3:1 Asymmetric MoE + Zipf Engram)"
                .to_string(),
            dense_trunk_bytes: 3584 * mib,
            deltanet_state_bytes: 1536 * mib,
            routed_experts_bytes: 31_744 * mib,
            engram_table_bytes: 10_752 * mib,
            engram_quant_flag: ResidencyFlags::QUANT_INT4,
            engram_hot_fraction: 0.65,
            mtp_head_bytes: 2 * gib,
            qsa_kv_cache_bytes: 18 * gib, // Massive 1M-token sparse KV budget
            peer_experts: 64,
            kv_cache_primary_only: true,
        }
    }
}

/// Complete allocated virtual-tensor manifest produced by [`PlacementPlanner`].
#[derive(Debug)]
#[must_use = "release the plan when its tensors are no longer needed"]
pub struct Qwen4PlacementPlan {
    pub profile_name: String,
    /// Routed experts of every layer that the plan placed in the peer bank.
    pub peer_experts: usize,
    pub tensors: Vec<VirtualTensor>,
    pub tier_stats: Vec<TierUsageStats>,
}

/// Start of slot `index` when `bank_bytes` are divided evenly over every expert of every layer.
fn expert_boundary(bank_bytes: u64, index: usize) -> u64 {
    (u128::from(bank_bytes) * index as u128 / (LAYERS * EXPERTS) as u128) as u64
}

impl Qwen4PlacementPlan {
    /// The tensor that holds one routed expert, and the expert's byte range in it.
    ///
    /// With no peer experts, one bank holds every expert in layer order. Otherwise the
    /// primary bank holds experts `0..P` of *every* layer and the peer bank holds
    /// `P..256` of every layer, where `P = 256 - peer_experts`. Each bank is its own
    /// page-rounded tensor, so no page holds experts of both.
    /// When capacity forces spill, resolve the pages to determine actual tiers.
    ///
    /// These are planning ranges for a uniform expert bank, not offsets into an
    /// unpacked checkpoint. Proportional boundaries keep all bytes including
    /// rounding remainders. A loader must pack weights in the same order.
    pub fn expert_location(
        &self,
        layer: usize,
        expert: usize,
    ) -> Option<(&VirtualTensor, Range<u64>)> {
        if layer >= LAYERS || expert >= EXPERTS {
            return None;
        }
        let find = |name: &str| self.tensors.iter().find(|t| t.name() == name);
        let primary = EXPERTS - self.peer_experts;
        let (bank, bank_start, total, index) = if self.peer_experts == 0 {
            let bank = find(MOE_BANK)?;
            (bank, 0, bank.size_bytes(), layer * EXPERTS + expert)
        } else {
            let (head, tail) = (find(MOE_PRIMARY_BANK)?, find(MOE_PEER_BANK)?);
            let total = head.size_bytes() + tail.size_bytes();
            if expert < primary {
                (head, 0, total, layer * primary + expert)
            } else {
                let index = LAYERS * primary + layer * self.peer_experts + (expert - primary);
                (tail, head.size_bytes(), total, index)
            }
        };
        // The primary bank ends on a slot boundary, so peer offsets never go negative.
        let offset = |i: usize| expert_boundary(total, i) - bank_start;
        Some((bank, offset(index)..offset(index + 1)))
    }

    /// Releases all tensors atomically. The original owner can retry on error.
    pub fn release<B: PoolBackend>(
        &mut self,
        allocator: &mut PagedPoolAllocator<B>,
    ) -> Result<(), PoolError> {
        allocator.free_tensor_pages(self.tensors.iter().flat_map(|t| t.pages()))?;
        self.tensors.clear();
        self.tier_stats = allocator.stats();
        Ok(())
    }
}

impl fmt::Display for Qwen4PlacementPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "=== Placement Plan: {} ===", self.profile_name)?;
        let mib = TopologyProfile::MIB as f64;
        for t in &self.tensors {
            let breakdown: Vec<String> = t
                .tier_byte_breakdown()
                .into_iter()
                .map(|(tid, b)| format!("{tid}: {:.1} MiB", b as f64 / mib))
                .collect();
            writeln!(
                f,
                "  - {:<28} ({:>7.1} MiB, {:>4} pages) -> [{}]",
                t.name(),
                t.size_bytes() as f64 / mib,
                t.num_pages(),
                breakdown.join(", ")
            )?;
        }
        writeln!(f, "--- Planned page usage / pool capacity ---")?;
        for s in &self.tier_stats {
            writeln!(
                f,
                "  * {:<40}: {:>7.1} / {:>7.1} MiB ({:>5.1}%)",
                s.tier_name,
                s.used_bytes as f64 / mib,
                s.usable_bytes as f64 / mib,
                s.utilization_pct()
            )?;
        }
        Ok(())
    }
}

/// Deterministic placement planner mapping `Qwen4-35B-A3B` subsystems onto `rllm-pool` tiers.
pub struct PlacementPlanner;

impl PlacementPlanner {
    /// Plans on a mock backend first, then commits only the page-rounded bytes
    /// required on each tier. The resulting allocator is sized for this model.
    pub fn allocate_qwen4<B: PoolBackend>(
        backend: B,
        topology: &TopologyProfile,
        page_size: PageSize,
        cfg: &Qwen4ModelConfig,
    ) -> Result<(PagedPoolAllocator<B>, Qwen4PlacementPlan), PoolError> {
        let mut sized = topology.clone();
        {
            let mut dry_run = PagedPoolAllocator::new(MockPoolBackend::new(), topology, page_size)?;
            let planned = Self::plan_qwen4(&mut dry_run, cfg)?;
            for (tier, usage) in sized.tiers.iter_mut().zip(planned.tier_stats) {
                tier.headroom_bytes = tier.total_bytes - usage.used_bytes;
            }
        }
        let mut allocator = PagedPoolAllocator::new(backend, &sized, page_size)?;
        let plan = Self::plan_qwen4(&mut allocator, cfg)?;
        Ok((allocator, plan))
    }

    /// Allocates a complete manifest in an existing pool, rolling back every
    /// new tensor on failure. Earlier allocations in the pool are preserved.
    pub fn plan_qwen4<B: PoolBackend>(
        allocator: &mut PagedPoolAllocator<B>,
        cfg: &Qwen4ModelConfig,
    ) -> Result<Qwen4PlacementPlan, PoolError> {
        let gpu0 = TierId(0);
        let gpu1 = TierId(1);
        let host = TierId(2);

        if cfg.peer_experts >= EXPERTS {
            return Err(PoolError::InvalidShardingConfig(format!(
                "peer_experts must be below {EXPERTS}, got {}",
                cfg.peer_experts
            )));
        }
        let fp8 = ResidencyFlags::QUANT_FP8;
        let pinned = ShardingStrategy::PinnedSingleTier { tier: gpu0 };
        let spill = |tier_order: &[TierId]| ShardingStrategy::PrioritySpill {
            tier_order: tier_order.to_vec(),
        };
        // Order matters: reserve the trunk and KV cache before offloading the
        // draft head, then spend remaining peer capacity on hot Engram pages.
        let mut manifest = vec![
            (
                "model.dense_trunk_and_shared",
                cfg.dense_trunk_bytes,
                fp8,
                pinned.clone(),
            ),
            (
                "state.gated_deltanet_30l",
                cfg.deltanet_state_bytes,
                ResidencyFlags::PINNED,
                pinned.clone(),
            ),
        ];
        if cfg.peer_experts == 0 {
            manifest.push((MOE_BANK, cfg.routed_experts_bytes, fp8, pinned));
        } else {
            // Two page-rounded tensors, each pinned to its own card. A tier boundary then
            // never cuts through an expert, which one tensor split at a page quota could
            // not guarantee. A bank that does not fit its card fails the plan: spilling it
            // would move the boundary into an expert again.
            let primary_slots = LAYERS * (EXPERTS - cfg.peer_experts);
            let primary_bytes = expert_boundary(cfg.routed_experts_bytes, primary_slots);
            manifest.push((MOE_PRIMARY_BANK, primary_bytes, fp8, pinned));
            manifest.push((
                MOE_PEER_BANK,
                cfg.routed_experts_bytes - primary_bytes,
                fp8,
                ShardingStrategy::PinnedSingleTier { tier: gpu1 },
            ));
        }
        let kv_tiers: &[TierId] = if cfg.kv_cache_primary_only {
            &[gpu0]
        } else {
            &[gpu0, gpu1, host]
        };
        manifest.extend([
            (KV_CACHE, cfg.qsa_kv_cache_bytes, fp8, spill(kv_tiers)),
            (
                "model.mtp_draft_head_2b",
                cfg.mtp_head_bytes,
                fp8,
                spill(&[gpu1, host]),
            ),
            (
                "model.per_layer_token_embd",
                cfg.engram_table_bytes,
                cfg.engram_quant_flag,
                ShardingStrategy::ZipfRowSharded {
                    hot_fraction: cfg.engram_hot_fraction,
                    warm_vram_tier: gpu1,
                    cold_dram_tier: host,
                },
            ),
        ]);
        let checkpoint = allocator.slab_checkpoint();
        let mut tensors = Vec::with_capacity(manifest.len());
        for (name, bytes, flags, strategy) in manifest {
            match VirtualTensor::allocate(allocator, name, bytes, flags, strategy) {
                Ok(tensor) => tensors.push(tensor),
                Err(err) => {
                    allocator.free_tensor_pages(tensors.iter().flat_map(|t| t.pages()))?;
                    allocator.trim_idle_since(checkpoint)?;
                    return Err(err);
                }
            }
        }

        Ok(Qwen4PlacementPlan {
            profile_name: cfg.profile_name.clone(),
            peer_experts: cfg.peer_experts,
            tensors,
            tier_stats: allocator.stats(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase1_int4_engram_fits_100_percent_in_dual_gpu_vram_zero_ddr5() {
        let topo = TopologyProfile::reference_blackwell_48_16_64();
        let mut alloc =
            PagedPoolAllocator::new(MockPoolBackend::new(), &topo, PageSize::Large16MiB)
                .expect("allocator init");

        let cfg = Qwen4ModelConfig::phase1_fp8_trunk_int4_engram();
        let plan = PlacementPlanner::plan_qwen4(&mut alloc, &cfg).expect("plan succeeds");

        // Host DDR5 (Tier 2) must have ZERO used pages!
        let host_stats = &plan.tier_stats[2];
        assert_eq!(host_stats.tier_id, TierId(2));
        assert_eq!(
            host_stats.used_pages, 0,
            "Expected 0 DDR5 pages when INT4 Engram + MTP fit in 5070 Ti 16 GiB:\n{plan}"
        );

        // 100% of Engram table lives on RTX 5070 Ti (Tier 1).
        let engram = plan
            .tensors
            .iter()
            .find(|t| t.name() == "model.per_layer_token_embd")
            .unwrap();
        let breakdown = engram.tier_byte_breakdown();
        assert_eq!(
            breakdown.get(&TierId(1)).copied(),
            Some(cfg.engram_table_bytes)
        );
        assert_eq!(breakdown.get(&TierId(2)), None);
    }

    #[test]
    fn full_fp8_20gib_engram_shards_across_5070ti_and_ddr5_without_oom() {
        let topo = TopologyProfile::reference_blackwell_48_16_64();
        let mut alloc =
            PagedPoolAllocator::new(MockPoolBackend::new(), &topo, PageSize::Large16MiB)
                .expect("allocator init");

        let cfg = Qwen4ModelConfig::phase1_full_fp8_zipf_engram();
        let plan = PlacementPlanner::plan_qwen4(&mut alloc, &cfg).expect("zipf spill succeeds");

        let engram = plan
            .tensors
            .iter()
            .find(|t| t.name() == "model.per_layer_token_embd")
            .unwrap();
        let breakdown = engram.tier_byte_breakdown();

        let on_gpu1 = breakdown.get(&TierId(1)).copied().unwrap_or(0);
        let on_host = breakdown.get(&TierId(2)).copied().unwrap_or(0);

        // The 5070 Ti reports 15,841 MiB. Less 1 GiB headroom that is 926 pages, 14,816 MiB.
        // The 2 GiB MTP head goes first, and hot Engram pages fill the remaining 12,768 MiB.
        let mib = TopologyProfile::MIB;
        assert_eq!(plan.tier_stats[1].usable_bytes, 14_816 * mib);
        assert_eq!(on_gpu1, 12_768 * mib);
        assert_eq!(plan.tier_stats[1].free_pages, 0);
        assert_eq!(on_gpu1 + on_host, cfg.engram_table_bytes);

        // Verify logical offset resolution across the GPU1 -> Host tier boundary.
        let (first_entry, off0) = engram.resolve_offset(1024).unwrap();
        assert_eq!(first_entry.phys_tier, 1);
        assert_eq!(off0, 1024);

        let last_offset = cfg.engram_table_bytes - 64;
        let (tail_entry, _) = engram.resolve_offset(last_offset).unwrap();
        assert_eq!(tail_entry.phys_tier, 2);
    }

    /// The nominal product sizes, which the reference node does not quite reach.
    fn nominal_48_16_64() -> TopologyProfile {
        let mut topo = TopologyProfile::reference_blackwell_48_16_64();
        for (tier, gib) in topo.tiers.iter_mut().zip([48, 16, 64]) {
            tier.total_bytes = gib * TopologyProfile::GIB;
        }
        topo
    }

    fn mock_pool(topo: &TopologyProfile, page: PageSize) -> PagedPoolAllocator<MockPoolBackend> {
        PagedPoolAllocator::new(MockPoolBackend::new(), topo, page).expect("allocator init")
    }

    /// Checks that every expert lies whole on its tier and that each bank is covered
    /// exactly once, in the documented order.
    fn assert_expert_layout(plan: &Qwen4PlacementPlan, cfg: &Qwen4ModelConfig) {
        let primary = EXPERTS - cfg.peer_experts;
        assert!(plan.expert_location(LAYERS, 0).is_none());
        assert!(plan.expert_location(0, EXPERTS).is_none());
        let mut ranges = std::collections::BTreeMap::<&str, Vec<Range<u64>>>::new();
        for layer in 0..LAYERS {
            for expert in 0..EXPERTS {
                let (bank, range) = plan.expert_location(layer, expert).unwrap();
                assert!(!range.is_empty(), "layer {layer} expert {expert}");
                let expected = if expert < primary { 0 } else { 1 };
                for offset in [range.start, range.end - 1] {
                    assert_eq!(
                        bank.resolve_offset(offset).unwrap().0.phys_tier,
                        expected,
                        "layer {layer} expert {expert} offset {offset} of {}",
                        bank.name()
                    );
                }
                ranges.entry(bank.name()).or_default().push(range);
            }
        }
        let mut covered = 0;
        for (name, mut ranges) in ranges {
            ranges.sort_by_key(|r| r.start);
            let mut cursor = 0;
            for range in ranges {
                assert_eq!(range.start, cursor, "{name}");
                cursor = range.end;
            }
            let bank = plan.tensors.iter().find(|t| t.name() == name).unwrap();
            assert_eq!(cursor, bank.size_bytes(), "{name}");
            covered += cursor;
        }
        assert_eq!(covered, cfg.routed_experts_bytes);
    }

    #[test]
    fn asymmetric_3_to_1_moe_fits_the_nominal_sizes_and_keeps_experts_whole() {
        let mut alloc = mock_pool(&nominal_48_16_64(), PageSize::Large16MiB);
        let cfg = Qwen4ModelConfig::phase3_asymmetric_moe_1m_context();
        let plan = PlacementPlanner::plan_qwen4(&mut alloc, &cfg).expect("phase3 plan succeeds");

        let on = |name: &str, tier: u16| {
            let tensor = plan.tensors.iter().find(|t| t.name() == name).unwrap();
            let breakdown = tensor.tier_byte_breakdown();
            assert_eq!(breakdown.len(), 1, "{name} spans tiers: {breakdown:?}");
            breakdown.get(&TierId(tier)).copied().unwrap_or(0)
        };
        // 75% on the PRO 5000 and 25% on the 5070 Ti, with the KV cache whole on GPU 0.
        let (gpu0_moe, gpu1_moe) = (on(MOE_PRIMARY_BANK, 0), on(MOE_PEER_BANK, 1));
        assert_eq!(gpu0_moe, 3 * gpu1_moe);
        assert_eq!(gpu0_moe + gpu1_moe, cfg.routed_experts_bytes);
        assert_eq!(on(KV_CACHE, 0), cfg.qsa_kv_cache_bytes);
        assert_expert_layout(&plan, &cfg);
    }

    #[test]
    fn phase3_needs_68_peer_experts_on_the_reported_capacities() {
        let topo = TopologyProfile::reference_blackwell_48_16_64();
        let mut alloc = mock_pool(&topo, PageSize::Large16MiB);
        let mut cfg = Qwen4ModelConfig::phase3_asymmetric_moe_1m_context();
        assert_eq!((cfg.peer_experts, cfg.kv_cache_primary_only), (64, true));

        // GPU 0 has 2,929 pages. The trunk, state and 192 experts leave 1,121 of the
        // 1,152 pages the KV cache needs: 31 pages, 496 MiB, short.
        assert_eq!(
            PlacementPlanner::plan_qwen4(&mut alloc, &cfg).unwrap_err(),
            PoolError::OutOfMemory {
                requested_pages: 1152,
                allocated_pages: 1121,
                page_bytes: PageSize::Large16MiB.bytes(),
            }
        );
        assert!(alloc.stats().iter().all(|s| s.used_pages == 0));
        assert_eq!(alloc.backend().active_slab_count(), 0);

        // Each expert index takes 124 MiB over the 40 layers, so four more move across.
        cfg.peer_experts = 67;
        assert!(PlacementPlanner::plan_qwen4(&mut alloc, &cfg).is_err());
        // A bank stays on its own card. 128 peer experts need 992 pages of the 926 on
        // GPU 1, and the plan fails although GPU 0 has room for the other 66.
        cfg.peer_experts = 128;
        let err = PlacementPlanner::plan_qwen4(&mut alloc, &cfg).unwrap_err();
        let too_big = PoolError::OutOfMemory {
            requested_pages: 992,
            allocated_pages: 926,
            page_bytes: PageSize::Large16MiB.bytes(),
        };
        assert_eq!(err, too_big);
        assert!(alloc.stats().iter().all(|s| s.used_pages == 0));
        cfg.peer_experts = 68;
        let plan = PlacementPlanner::plan_qwen4(&mut alloc, &cfg).expect("188 : 68 fits");
        let kv = plan.tensors.iter().find(|t| t.name() == KV_CACHE).unwrap();
        assert_eq!(
            kv.tier_byte_breakdown().get(&TierId(0)).copied(),
            Some(cfg.qsa_kv_cache_bytes)
        );
        assert_eq!(plan.tier_stats[0].free_pages, 0);
        assert_eq!(plan.tier_stats[1].free_pages, 0);
        assert_eq!(plan.tier_stats[2].used_bytes, 6_416 * TopologyProfile::MIB);
        assert_expert_layout(&plan, &cfg);

        // Without the switch the same 192 : 64 plan moves 496 MiB of KV cache to GPU 1.
        let mut alloc = mock_pool(&topo, PageSize::Large16MiB);
        cfg.peer_experts = 64;
        cfg.kv_cache_primary_only = false;
        let plan = PlacementPlanner::plan_qwen4(&mut alloc, &cfg).expect("spilling plan");
        let kv = plan.tensors.iter().find(|t| t.name() == KV_CACHE).unwrap();
        assert_eq!(
            kv.tier_byte_breakdown().get(&TierId(1)).copied(),
            Some(496 * TopologyProfile::MIB)
        );
    }

    #[test]
    fn split_banks_keep_experts_whole_when_the_boundary_is_not_page_aligned() {
        // 1,000 MiB and 7 bytes over 2 MiB pages: neither the bank nor its 3 : 1
        // boundary falls on a page boundary.
        let mut cfg = Qwen4ModelConfig::phase3_asymmetric_moe_1m_context();
        cfg.routed_experts_bytes = 1000 * TopologyProfile::MIB + 7;
        cfg.kv_cache_primary_only = false;
        for peer_experts in [1, 64, 68, 255] {
            cfg.peer_experts = peer_experts;
            let mut alloc = mock_pool(&nominal_48_16_64(), PageSize::Small2MiB);
            let plan = PlacementPlanner::plan_qwen4(&mut alloc, &cfg).unwrap();
            assert_eq!(plan.peer_experts, peer_experts);
            assert_expert_layout(&plan, &cfg);
        }
        cfg.peer_experts = EXPERTS;
        let mut alloc = mock_pool(&nominal_48_16_64(), PageSize::Small2MiB);
        assert!(matches!(
            PlacementPlanner::plan_qwen4(&mut alloc, &cfg),
            Err(PoolError::InvalidShardingConfig(_))
        ));
    }

    #[test]
    fn unsharded_bank_preserves_layer_order_even_with_rounding_remainders() {
        let topo = TopologyProfile::reference_blackwell_48_16_64();
        let mut cfg = Qwen4ModelConfig::phase1_fp8_trunk_int4_engram();
        cfg.routed_experts_bytes = 10_241;
        let (_allocator, plan) = PlacementPlanner::allocate_qwen4(
            MockPoolBackend::new(),
            &topo,
            PageSize::Small2MiB,
            &cfg,
        )
        .unwrap();
        let mut offset = 0;
        for layer in 0..40 {
            for expert in 0..256 {
                let (bank, range) = plan.expert_location(layer, expert).unwrap();
                assert_eq!(bank.name(), MOE_BANK);
                assert_eq!(range.start, offset);
                offset = range.end;
            }
        }
        assert_eq!(offset, cfg.routed_experts_bytes);
    }
}
