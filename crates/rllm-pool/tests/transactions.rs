use std::cell::Cell;
use std::rc::Rc;

use rllm_pool::{
    MockPoolBackend, PageSize, PagedPoolAllocator, PlacementPlanner, PoolBackend, PoolError,
    Qwen4ModelConfig, ResidencyFlags, ShardingStrategy, TierDescriptor, TierId, TierSlabHandle,
    TopologyProfile, VirtualTensor,
};

const LOCAL: TierId = TierId(0);
const PEER: TierId = TierId(1);
const PAGE: PageSize = PageSize::Large16MiB;
const FLAGS: ResidencyFlags = ResidencyFlags::QUANT_FP8;

fn small_topology() -> TopologyProfile {
    let mut topology = TopologyProfile::reference_blackwell_48_16_64();
    for tier in &mut topology.tiers {
        tier.total_bytes = 2 * PAGE.bytes();
        tier.headroom_bytes = 0;
    }
    topology
}

fn pool() -> PagedPoolAllocator<MockPoolBackend> {
    PagedPoolAllocator::new(MockPoolBackend::new(), &small_topology(), PAGE).unwrap()
}

#[test]
fn stale_and_foreign_handles_cannot_release_new_occupants() {
    let mut a = pool();
    let mut b = pool();
    let stale = a.alloc_pages_with_spill(1, &[LOCAL], FLAGS).unwrap();
    let foreign = b.alloc_pages_with_spill(1, &[LOCAL], FLAGS).unwrap();
    assert!(matches!(
        a.free_pages(&foreign),
        Err(PoolError::InvalidPageFree { .. })
    ));
    a.free_pages(&stale).unwrap();
    let current = a.alloc_pages_with_spill(1, &[LOCAL], FLAGS).unwrap();
    assert_eq!(stale[0].device_ptr, current[0].device_ptr);
    assert!(matches!(
        a.free_pages(&stale),
        Err(PoolError::InvalidPageFree { .. })
    ));
    let other = a.alloc_pages_with_spill(1, &[LOCAL], FLAGS).unwrap();
    assert_ne!(other[0].device_ptr, current[0].device_ptr);
}

#[test]
fn invalid_batch_is_rejected_before_freeing_any_page() {
    let mut a = pool();
    let pages = a.alloc_pages_with_spill(3, &[LOCAL, PEER], FLAGS).unwrap();
    let mut forged = pages[1];
    forged.page_index = pages[0].page_index;
    for bad in [pages[2], forged] {
        assert!(a.free_pages(&[pages[2], bad]).is_err());
        assert_eq!(a.free_pages_in_tier(PEER).unwrap(), 1);
        assert_eq!(a.free_pages_in_tier(LOCAL).unwrap(), 0);
    }
    a.free_pages(&pages).unwrap();
    assert!(a.free_pages(&pages).is_err());
}

#[test]
fn tensor_owns_its_pages_and_can_retry_release_in_the_correct_pool() {
    let mut a = pool();
    let mut t = VirtualTensor::allocate(
        &mut a,
        "owned",
        PAGE.bytes() + 1,
        FLAGS,
        ShardingStrategy::PinnedSingleTier { tier: LOCAL },
    )
    .unwrap();
    assert!(a.free_pages(t.pages()).is_err());
    assert!(t.release(&mut pool()).is_err());
    assert_eq!(t.num_pages(), 2);
    assert_eq!(a.free_pages_in_tier(LOCAL).unwrap(), 0);
    t.release(&mut a).unwrap();
    assert_eq!(a.free_pages_in_tier(LOCAL).unwrap(), 2);
    assert!(t.resolve_offset(0).is_none());
}

#[test]
fn duplicate_tiers_and_impossible_requests_never_allocate_a_slab() {
    let mut topology = small_topology();
    topology.tiers[1].id = LOCAL;
    assert!(PagedPoolAllocator::new(MockPoolBackend::new(), &topology, PAGE).is_err());
    let mut a = pool();
    for n in [3, usize::MAX] {
        let err = a
            .alloc_pages_with_spill(n, &[LOCAL, LOCAL], FLAGS)
            .unwrap_err();
        assert!(matches!(
            err,
            PoolError::OutOfMemory {
                allocated_pages: 2,
                ..
            }
        ));
        assert!(!err.to_string().is_empty());
    }
    assert_eq!(a.backend().active_slab_count(), 0);
}

#[derive(Default)]
struct TestBackend {
    mock: MockPoolBackend,
    resolve_error: Cell<bool>,
    free_error: bool,
    releases: Rc<Cell<usize>>,
    requested: Vec<(TierId, u64)>,
}

#[test]
fn sharding_failure_restores_both_pages_and_cached_slab_set() {
    for strategy in [
        ShardingStrategy::ZipfRowSharded {
            hot_fraction: 0.6,
            warm_vram_tier: LOCAL,
            cold_dram_tier: PEER,
        },
        ShardingStrategy::ProportionalSplit {
            weights: vec![(LOCAL, 3), (PEER, 1)],
            spill_tier: None,
        },
    ] {
        let mut a = pool();
        let cached = a.alloc_pages_with_spill(1, &[LOCAL], FLAGS).unwrap();
        a.free_pages(&cached).unwrap();
        let err = VirtualTensor::allocate(&mut a, "too large", 5 * PAGE.bytes(), FLAGS, strategy)
            .unwrap_err();
        assert!(matches!(err, PoolError::OutOfMemory { .. }));
        assert_eq!(a.backend().active_slab_count(), 1);
        let stats = a.stats();
        assert_eq!(stats[0].committed_bytes, 2 * PAGE.bytes());
        assert_eq!(stats[1].committed_bytes, 0);
        assert!(stats.iter().all(|s| s.used_pages == 0));
        let pages = a.alloc_pages_with_spill(4, &[LOCAL, PEER], FLAGS).unwrap();
        assert_eq!(
            pages.iter().map(|p| p.page_index).collect::<Vec<_>>(),
            [0, 1, 0, 1]
        );
    }
}

impl PoolBackend for TestBackend {
    fn allocate_tier_slab(
        &mut self,
        tier: &TierDescriptor,
        bytes: u64,
    ) -> Result<TierSlabHandle, PoolError> {
        self.requested.push((tier.id, bytes));
        self.mock.allocate_tier_slab(tier, bytes)
    }

    fn resolve_device_ptr(&self, slab: &TierSlabHandle, offset: u64) -> Result<u64, PoolError> {
        if self.resolve_error.get() && slab.tier_id == PEER && offset == PAGE.bytes() {
            return Err(PoolError::BackendFailure("resolve".into()));
        }
        self.mock.resolve_device_ptr(slab, offset)
    }

    fn free_tier_slab(&mut self, slab: TierSlabHandle) -> Result<(), PoolError> {
        self.releases.set(self.releases.get() + 1);
        self.mock.free_tier_slab(slab)?;
        if self.free_error && slab.tier_id == LOCAL {
            return Err(PoolError::BackendFailure("free".into()));
        }
        Ok(())
    }
}

#[test]
fn resolve_error_on_second_tier_preserves_preexisting_pages_and_allows_retry() {
    let mut a = PagedPoolAllocator::new(TestBackend::default(), &small_topology(), PAGE).unwrap();
    let existing = a.alloc_pages_with_spill(1, &[LOCAL], FLAGS).unwrap();
    a.backend().resolve_error.set(true);
    assert_eq!(
        a.alloc_pages_with_spill(3, &[LOCAL, PEER], FLAGS)
            .unwrap_err(),
        PoolError::BackendFailure("resolve".into())
    );
    assert_eq!(a.free_pages_in_tier(LOCAL).unwrap(), 1);
    assert_eq!(a.free_pages_in_tier(PEER).unwrap(), 2);
    assert_eq!(a.backend().mock.active_slab_count(), 1);
    a.backend().resolve_error.set(false);
    let pages = a.alloc_pages_with_spill(3, &[LOCAL, PEER], FLAGS).unwrap();
    assert_eq!(pages[0].page_index, 1);
    assert_eq!(pages[1].page_index, 0);
    a.free_pages(&existing).unwrap();
    a.free_pages(&pages).unwrap();
    assert_eq!(a.destroy().unwrap().mock.active_slab_count(), 0);
}

#[test]
fn drop_and_destroy_attempt_every_physical_release_even_if_one_fails() {
    for explicit_destroy in [false, true] {
        let backend = TestBackend {
            free_error: true,
            ..TestBackend::default()
        };
        let count = backend.releases.clone();
        let mut a = PagedPoolAllocator::new(backend, &small_topology(), PAGE).unwrap();
        a.alloc_pages_with_spill(3, &[LOCAL, PEER], FLAGS).unwrap();
        if explicit_destroy {
            let Err(err) = a.destroy() else {
                panic!("expected destroy failure");
            };
            assert_eq!(err.error, PoolError::BackendFailure("free".into()));
            assert_eq!(err.backend.mock.active_slab_count(), 0);
        } else {
            drop(a);
        }
        assert_eq!(count.get(), 2);
    }
}

#[test]
fn late_plan_failure_restores_capacity_then_corrected_config_succeeds() {
    let topology = TopologyProfile::reference_blackwell_48_16_64();
    let mut a = PagedPoolAllocator::new(MockPoolBackend::new(), &topology, PAGE).unwrap();
    let existing = a.alloc_pages_with_spill(1, &[LOCAL], FLAGS).unwrap();
    let mut cfg = Qwen4ModelConfig::phase1_fp8_trunk_int4_engram();
    cfg.engram_hot_fraction = 1.1;
    assert!(matches!(
        PlacementPlanner::plan_qwen4(&mut a, &cfg),
        Err(PoolError::InvalidShardingConfig(_))
    ));
    assert_eq!(a.stats().iter().map(|s| s.used_pages).sum::<usize>(), 1);
    assert_eq!(a.backend().active_slab_count(), 1);
    cfg.engram_hot_fraction = 1.0;
    let oversize = Qwen4ModelConfig {
        engram_table_bytes: 64 * TopologyProfile::GIB,
        ..cfg.clone()
    };
    assert!(matches!(
        PlacementPlanner::plan_qwen4(&mut a, &oversize),
        Err(PoolError::OutOfMemory { .. })
    ));
    assert_eq!(a.stats().iter().map(|s| s.used_pages).sum::<usize>(), 1);
    assert_eq!(a.backend().active_slab_count(), 1);
    let mut plan = PlacementPlanner::plan_qwen4(&mut a, &cfg).unwrap();
    assert_eq!(a.backend().active_slab_count(), 2);
    assert_eq!(plan.tier_stats[2].committed_bytes, 0);
    assert!(plan.release(&mut pool()).is_err());
    plan.release(&mut a).unwrap();
    assert!(plan.tensors.is_empty());
    a.free_pages(&existing).unwrap();
    a.trim_idle_slabs().unwrap();
    assert_eq!(a.backend().active_slab_count(), 0);
}

#[test]
fn model_allocator_requests_only_the_bytes_in_the_manifest() {
    let topology = TopologyProfile::reference_blackwell_48_16_64();
    let gib = TopologyProfile::GIB;
    let mib = TopologyProfile::MIB;
    // The 192 : 64 profile does not fit the reported capacities; 188 : 68 does.
    let phase3 = Qwen4ModelConfig {
        peer_experts: 68,
        ..Qwen4ModelConfig::phase3_asymmetric_moe_1m_context()
    };
    for (cfg, host) in [
        (Qwen4ModelConfig::phase1_fp8_trunk_int4_engram(), 0),
        // 20,992 MiB of Engram less the 12,768 MiB that fit beside the MTP head on GPU 1.
        (Qwen4ModelConfig::phase1_full_fp8_zipf_engram(), 8_224 * mib),
        // 10,752 MiB of Engram less the 4,336 MiB left on GPU 1 after 68 experts and MTP.
        (phase3, 6_416 * mib),
    ] {
        let (a, plan) =
            PlacementPlanner::allocate_qwen4(TestBackend::default(), &topology, PAGE, &cfg)
                .unwrap();
        assert_eq!(plan.tier_stats[2].committed_bytes, host);
        let required: Vec<_> = plan
            .tier_stats
            .iter()
            .filter(|s| s.used_bytes > 0)
            .map(|s| (s.tier_id, s.used_bytes))
            .collect();
        assert_eq!(a.backend().requested, required);
        if host == 0 {
            assert_eq!(required, [(LOCAL, 87 * gib / 2), (PEER, 25 * gib / 2)]);
        }
    }
}
