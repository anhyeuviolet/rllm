//! Planner profiles allocated on real memory. The plan must equal the offline plan for the
//! same topology, the driver must agree about every slab, and kernels must write and
//! verify pages sampled from the start, middle and end of each slab.
//!
//! Test-only. The small tests run on any card. The full-scale tests allocate the two `phase1_*`
//! profiles on the reference pair and need both cards empty:
//!
//! ```text
//! RLLM_TEST_PRIMARY_GPU=<ordinal> RLLM_TEST_PEER_GPU=<ordinal> \
//!     cargo test --release -p rllm-bench-step0 full_scale -- --ignored --test-threads=1 --nocapture
//! ```

use std::collections::{BTreeMap, HashMap, HashSet};

use cudarc::driver::{CudaContext, result as cuda_result, sys};
use rllm_cuda::{CudaPoolBackend, GpuDeviceInfo, PeerReachability, build_live_topology};
use rllm_pool::{
    AllocatedPage, MockPoolBackend, PageSize, PagedPoolAllocator, PlacementPlanner,
    Qwen4ModelConfig, Qwen4PlacementPlan, ResidencyFlags, TierId, TierKind, TierUsageStats,
    TopologyProfile,
};

use crate::page_checks::{
    Card, Pair, TestResult, env_ordinal, exercise, pointer_attribute, tiny_topology,
};

const MIB: u64 = TopologyProfile::MIB;
const SMALL: PageSize = PageSize::Small2MiB;
type Attribute = sys::CUpointer_attribute;

/// The one slab a tier commits, as the pages of a plan describe it.
struct Slab {
    tier: TierId,
    kind: TierKind,
    base: u64,
    bytes: u64,
    /// Every page of the slab, by page index.
    pages: Vec<AllocatedPage>,
}

fn free_vram(card: &Card) -> TestResult<u64> {
    card.ctx.bind_to_thread()?;
    Ok(cuda_result::mem_get_info()?.0 as u64)
}

/// The name and size of one tensor with the tier and page index of each of its pages.
type TensorLayout<'a> = (&'a str, u64, Vec<(u16, u32)>);

fn layout(plan: &Qwen4PlacementPlan) -> Vec<TensorLayout<'_>> {
    plan.tensors
        .iter()
        .map(|t| {
            let pages = t.pages().iter().map(|p| (p.tier_id.0, p.page_index));
            (t.name(), t.size_bytes(), pages.collect())
        })
        .collect()
}

fn slabs_of(plan: &Qwen4PlacementPlan, page: PageSize) -> Vec<Slab> {
    let mut by_tier = BTreeMap::<TierId, Vec<AllocatedPage>>::new();
    for p in plan.tensors.iter().flat_map(|t| t.pages()) {
        by_tier.entry(p.tier_id).or_default().push(*p);
    }
    by_tier
        .into_iter()
        .map(|(tier, mut pages)| {
            pages.sort_by_key(|p| p.page_index);
            let first = pages[0];
            let committed = plan.tier_stats.iter().find(|s| s.tier_id == tier);
            Slab {
                tier,
                kind: first.tier_kind,
                base: first.device_ptr - u64::from(first.page_index) * page.bytes(),
                bytes: committed.map_or(0, |s| s.committed_bytes),
                pages,
            }
        })
        .collect()
}

/// The card whose context owns a slab. Host memory is checked from the primary.
fn owner(kind: TierKind, cards: usize) -> usize {
    match kind {
        TierKind::WarmPeerVram => cards - 1,
        TierKind::HotPrimaryVram | TierKind::ColdPinnedDram => 0,
    }
}

/// Pages at the start, middle and end of every slab, plus the first and last page of
/// every tensor. Each comes with the pages 4 GiB before and after it and with the page
/// at its offset modulo 4 GiB, where an address computed in 32 bits would land.
fn sample_pages(plan: &Qwen4PlacementPlan, slabs: &[Slab], page: PageSize) -> Vec<AllocatedPage> {
    let wrap = ((1u64 << 32) / page.bytes()) as i64;
    let mut seen = HashSet::new();
    let mut picked = Vec::new();
    let mut pick = |p: &AllocatedPage| {
        if seen.insert((p.tier_id, p.page_index)) {
            picked.push(*p);
        }
    };
    for slab in slabs {
        let n = slab.pages.len() as i64;
        for anchor in [0, 1, n / 2, n - 2, n - 1] {
            for index in [anchor - wrap, anchor, anchor + wrap, anchor % wrap] {
                if (0..n).contains(&index) {
                    pick(&slab.pages[index as usize]);
                }
            }
        }
    }
    for tensor in &plan.tensors {
        if let (Some(first), Some(last)) = (tensor.pages().first(), tensor.pages().last()) {
            pick(first);
            pick(last);
        }
    }
    picked
}

/// Everything that must hold while the plan is allocated. `before` is the free VRAM of
/// each card ahead of the allocation, given only for cards nothing else uses.
fn verify_allocated(
    cards: &mut [Card],
    topology: &TopologyProfile,
    plan: &Qwen4PlacementPlan,
    offline: &Qwen4PlacementPlan,
    slabs: &[Slab],
    page: PageSize,
    before: Option<&[u64]>,
) -> TestResult {
    let page_bytes = page.bytes();
    if layout(plan) != layout(offline) {
        return Err(format!("real memory got a different plan than offline:\n{offline}").into());
    }
    for (real, planned) in plan.tier_stats.iter().zip(&offline.tier_stats) {
        if real.used_bytes != planned.used_bytes || real.committed_bytes != real.used_bytes {
            return Err(format!(
                "{}: {} B used and {} B committed, planned {} B",
                real.tier_id, real.used_bytes, real.committed_bytes, planned.used_bytes
            )
            .into());
        }
    }

    // The driver's view of each slab, and every page address inside it.
    for slab in slabs {
        let tier = topology
            .tier(slab.tier)
            .ok_or("plan uses an unknown tier")?;
        if slab.pages.len() as u64 * page_bytes != slab.bytes {
            return Err(format!("{}: pages do not cover the slab", slab.tier).into());
        }
        for (index, p) in slab.pages.iter().enumerate() {
            if p.page_index as usize != index
                || p.device_ptr != slab.base + index as u64 * page_bytes
            {
                return Err(format!("{}: page {index} is {p:?}", slab.tier).into());
            }
        }
        let card = &cards[owner(slab.kind, cards.len())];
        card.ctx.bind_to_thread()?;
        // SAFETY: each attribute is read as its documented type.
        let (kind, start, size) = unsafe {
            (
                pointer_attribute::<u32>(slab.base, Attribute::CU_POINTER_ATTRIBUTE_MEMORY_TYPE)?,
                pointer_attribute::<u64>(
                    slab.base,
                    Attribute::CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
                )?,
                pointer_attribute::<usize>(slab.base, Attribute::CU_POINTER_ATTRIBUTE_RANGE_SIZE)?
                    as u64,
            )
        };
        let expected = match slab.kind {
            TierKind::ColdPinnedDram => sys::CUmemorytype::CU_MEMORYTYPE_HOST,
            _ => sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        };
        if kind != expected as u32 || start != slab.base || size < slab.bytes {
            return Err(format!(
                "{}: driver reports type {kind}, range {start:#x}+{size:#x} for a slab of {} B at {:#x}",
                slab.tier, slab.bytes, slab.base
            )
            .into());
        }
        if slab.kind != TierKind::ColdPinnedDram {
            // SAFETY: as above.
            let ordinal = unsafe {
                pointer_attribute::<u32>(slab.base, Attribute::CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL)?
            };
            if Some(ordinal as usize) != tier.device_ordinal {
                return Err(format!("{}: slab is on CUDA{ordinal}", slab.tier).into());
            }
        }
        println!(
            "{}: {} pages, {:.1} MiB at {:#x}, driver range {:.1} MiB",
            slab.tier,
            slab.pages.len(),
            slab.bytes as f64 / MIB as f64,
            slab.base,
            size as f64 / MIB as f64
        );
    }

    // A card that nothing else uses lost exactly what the plan committed on it.
    if let Some(before) = before {
        for (index, card) in cards.iter().enumerate() {
            let committed: u64 = slabs
                .iter()
                .filter(|s| {
                    s.kind != TierKind::ColdPinnedDram && owner(s.kind, cards.len()) == index
                })
                .map(|s| s.bytes)
                .sum();
            let taken = before[index].saturating_sub(free_vram(card)?);
            println!(
                "CUDA{}: free VRAM fell by {:.1} MiB for {:.1} MiB committed",
                card.ctx.ordinal(),
                taken as f64 / MIB as f64,
                committed as f64 / MIB as f64
            );
            if taken < committed || taken > committed + 256 * MIB {
                return Err(format!("CUDA{}: VRAM accounting is off", card.ctx.ordinal()).into());
            }
        }
    }

    // The page table a kernel would index, and offset resolution up to the last byte.
    for tensor in &plan.tensors {
        let pages = tensor.pages();
        let table = tensor.export_device_page_table();
        let same = table.len() == pages.len()
            && table.iter().zip(pages).all(|(entry, p)| {
                entry.device_ptr == p.device_ptr
                    && entry.page_idx == p.page_index
                    && entry.phys_tier == p.tier_id.0
            });
        if !same {
            return Err(format!("{}: exported page table differs", tensor.name()).into());
        }
        if tensor.size_bytes() == 0 {
            continue;
        }
        let last = tensor.size_bytes() - 1;
        let resolved = tensor
            .resolve_offset(last)
            .map(|(e, rest)| (e.device_ptr, rest));
        let expected = (
            pages[(last / page_bytes) as usize].device_ptr,
            last % page_bytes,
        );
        if resolved != Some(expected) || tensor.resolve_offset(tensor.size_bytes()).is_some() {
            return Err(
                format!("{}: the last byte resolves to {resolved:?}", tensor.name()).into(),
            );
        }
    }

    // Kernels write every sampled page before any is verified. VRAM stays with its own
    // card. Pinned pages cross between the cards in both directions.
    let samples = sample_pages(plan, slabs, page);
    let count = cards.len();
    exercise(cards, &samples, |i, p| match p.tier_kind {
        TierKind::ColdPinnedDram if count == 2 => (i % 2, (i + 1) % 2),
        kind => (owner(kind, count), owner(kind, count)),
    })
}

/// Returns every page and slab to the driver. Reports the bytes that were still committed
/// after the trim.
fn release_all(
    mut plan: Qwen4PlacementPlan,
    mut pool: PagedPoolAllocator<CudaPoolBackend>,
) -> TestResult<u64> {
    plan.release(&mut pool)?;
    pool.trim_idle_slabs()?;
    let left = pool.stats().iter().map(|s| s.committed_bytes).sum();
    pool.destroy()?;
    Ok(left)
}

/// Allocates `cfg` on real memory, checks it, releases it and checks that nothing is
/// left. Returns the tier usage while the plan was allocated. `dedicated_cards` adds the
/// checks on free VRAM, which only hold when nothing else uses the cards.
fn check_plan(
    cards: &mut [Card],
    backend: CudaPoolBackend,
    topology: &TopologyProfile,
    cfg: &Qwen4ModelConfig,
    page: PageSize,
    dedicated_cards: bool,
) -> TestResult<Vec<TierUsageStats>> {
    let mut dry_run = PagedPoolAllocator::new(MockPoolBackend::new(), topology, page)?;
    let offline = PlacementPlanner::plan_qwen4(&mut dry_run, cfg)?;
    let before = cards
        .iter()
        .map(free_vram)
        .collect::<TestResult<Vec<_>>>()?;

    let (pool, plan) = PlacementPlanner::allocate_qwen4(backend, topology, page, cfg)?;
    println!("{plan}");
    let stats = plan.tier_stats.clone();
    let slabs = slabs_of(&plan, page);
    let checked = verify_allocated(
        cards,
        topology,
        &plan,
        &offline,
        &slabs,
        page,
        dedicated_cards.then_some(&before),
    );
    // The memory goes back even when a check failed, and the check is reported first: a
    // kernel fault leaves an error on the context that a release would report as its own.
    let released = release_all(plan, pool);
    checked?;
    assert_eq!(released?, 0, "slabs survived the release");

    // The driver no longer knows any slab, and a dedicated card has its memory back.
    cards[0].ctx.bind_to_thread()?;
    for slab in &slabs {
        // SAFETY: the memory type is a 32-bit attribute.
        let known = unsafe {
            pointer_attribute::<u32>(slab.base, Attribute::CU_POINTER_ATTRIBUTE_MEMORY_TYPE)
        };
        assert!(known.is_err(), "{} still holds {:#x}", slab.tier, slab.base);
    }
    if dedicated_cards {
        for (card, before) in cards.iter().zip(before) {
            let after = free_vram(card)?;
            assert!(
                after.abs_diff(before) <= 64 * MIB,
                "CUDA{}: {before} B free before, {after} B after the release",
                card.ctx.ordinal()
            );
        }
    }
    Ok(stats)
}

/// A profile of a few dozen 2 MiB pages with the shape of the real ones. The expert bank
/// is three bytes over a page boundary.
fn small_config(peer_experts: usize, engram_hot_fraction: f32) -> Qwen4ModelConfig {
    let page = SMALL.bytes();
    Qwen4ModelConfig {
        profile_name: "scaled-down profile".into(),
        dense_trunk_bytes: 3 * page,
        deltanet_state_bytes: page,
        routed_experts_bytes: 20 * page + 3,
        engram_table_bytes: 12 * page,
        engram_quant_flag: ResidencyFlags::QUANT_INT4,
        engram_hot_fraction,
        mtp_head_bytes: 2 * page,
        qsa_kv_cache_bytes: 6 * page,
        peer_experts,
        kv_cache_primary_only: true,
    }
}

fn used_pages(stats: &[TierUsageStats]) -> Vec<usize> {
    stats.iter().map(|s| s.used_pages).collect()
}

#[test]
#[ignore = "requires one CUDA GPU and NVRTC"]
fn one_gpu_small_plan_matches_the_offline_plan_on_real_memory() -> TestResult {
    let ordinal = env_ordinal("RLLM_TEST_PRIMARY_GPU").unwrap_or(0);
    let ctx = CudaContext::new(ordinal)?;
    let mut cards = [Card::open(&ctx)?];
    let backend = CudaPoolBackend::new(ordinal, HashMap::from([(ordinal, ctx.clone())]))?;
    let topology = tiny_topology([Some(ordinal), Some(ordinal), None], [40, 0, 24]);
    let stats = check_plan(
        &mut cards,
        backend,
        &topology,
        &small_config(0, 0.5),
        SMALL,
        false,
    )?;
    // Primary: trunk 3, state 1, experts 21, KV cache 6. With no peer capacity the
    // 2-page MTP head and all 12 Engram pages land in pinned host memory.
    assert_eq!(used_pages(&stats), [31, 0, 14]);
    ctx.check_err()?;
    Ok(())
}

#[test]
#[ignore = "requires two CUDA GPUs and NVRTC: set RLLM_TEST_PRIMARY_GPU and RLLM_TEST_PEER_GPU"]
fn gpu_pair_small_split_plan_matches_the_offline_plan_on_real_memory() -> TestResult {
    let pair = Pair::open()?;
    let mut cards = pair.cards()?;
    let topology = tiny_topology([Some(pair.p), Some(pair.q), None], [40, 16, 24]);
    let stats = check_plan(
        &mut cards,
        pair.backend()?,
        &topology,
        &small_config(64, 0.75),
        SMALL,
        false,
    )?;
    // Primary: trunk 3, state 1, 192 experts 16, KV cache 6. Peer: 64 experts 6, MTP 2 and
    // 8 of the 9 hot Engram pages. Host: the ninth hot page and the 3 cold ones.
    assert_eq!(used_pages(&stats), [26, 16, 4]);
    pair.check_err()
}

/// The only one-card test with slabs of more than 4 GiB, on the 16 MiB pages the real
/// profiles use. Page addresses 4 GiB apart are written before any is verified, so an
/// address cut to 32 bits anywhere on the way to a kernel is caught here.
#[test]
#[ignore = "requires one CUDA GPU with 10 GiB of free VRAM, 5 GiB of host memory and NVRTC"]
fn one_gpu_large_page_plan_reaches_past_4_gib_in_vram_and_pinned_memory() -> TestResult {
    const LARGE: PageSize = PageSize::Large16MiB;
    let (page, gib) = (LARGE.bytes(), TopologyProfile::GIB);
    let ordinal = env_ordinal("RLLM_TEST_PRIMARY_GPU").unwrap_or(0);
    let ctx = CudaContext::new(ordinal)?;
    let mut cards = [Card::open(&ctx)?];
    let info = GpuDeviceInfo::probe(&ctx, ordinal)?;
    assert!(
        info.free_vram_bytes >= 10 * gib,
        "CUDA{ordinal} {} has {} MiB free, this test needs 10 GiB",
        info.name,
        info.free_vram_bytes / MIB
    );
    // Free VRAM is exact only on a card nothing else uses, and not under WDDM.
    let dedicated = cfg!(target_os = "linux")
        && info.total_vram_bytes - info.free_vram_bytes <= TopologyProfile::GIB;
    let cfg = Qwen4ModelConfig {
        profile_name: "large-page profile".into(),
        dense_trunk_bytes: 2 * gib,
        deltanet_state_bytes: page,
        routed_experts_bytes: 5 * gib + 3,
        engram_table_bytes: 4 * gib + 512 * MIB,
        engram_quant_flag: ResidencyFlags::QUANT_INT4,
        engram_hot_fraction: 0.5,
        mtp_head_bytes: 2 * page,
        qsa_kv_cache_bytes: 2 * gib,
        peer_experts: 0,
        kv_cache_primary_only: true,
    };
    let per_large = page / SMALL.bytes();
    let topology = tiny_topology(
        [Some(ordinal), Some(ordinal), None],
        [600 * per_large, 0, 300 * per_large],
    );
    let backend = CudaPoolBackend::new(ordinal, HashMap::from([(ordinal, ctx.clone())]))?;
    let stats = check_plan(&mut cards, backend, &topology, &cfg, LARGE, dedicated)?;
    // Primary: trunk 128, state 1, experts 321, KV cache 128. Host: MTP 2 and Engram 288.
    assert_eq!(used_pages(&stats), [578, 0, 290]);
    println!("free-VRAM accounting checked: {dedicated}");
    ctx.check_err()?;
    Ok(())
}

fn host_memory_bytes() -> TestResult<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo")
        .map_err(|e| format!("the full-scale tests read /proc/meminfo: {e}"))?;
    let kib = meminfo
        .lines()
        .find_map(|line| line.strip_prefix("MemTotal:"))
        .and_then(|rest| rest.trim().strip_suffix("kB"))
        .and_then(|value| value.trim().parse::<u64>().ok())
        .ok_or("no MemTotal in /proc/meminfo")?;
    Ok(kib * 1024)
}

/// Allocates a `phase1_*` profile at its real size on the topology the two cards report. Returns
/// the tier usage with that topology.
fn full_scale(cfg: &Qwen4ModelConfig) -> TestResult<(Vec<TierUsageStats>, TopologyProfile)> {
    let pair = Pair::open()?;
    assert!(!pair.same_device(), "a full-scale run needs both cards");
    let mut cards = pair.cards()?;
    let info0 = GpuDeviceInfo::probe(&pair.primary, pair.p)?;
    let info1 = GpuDeviceInfo::probe(&pair.peer, pair.q)?;
    // The live topology shrinks to whatever is free, and a plan that fits a shrunken
    // card proves nothing about the reference node.
    for info in [&info0, &info1] {
        let used = info.total_vram_bytes - info.free_vram_bytes;
        assert!(
            used <= TopologyProfile::GIB,
            "CUDA{} {} has {} MiB in use: stop the other workloads first",
            info.ordinal,
            info.name,
            used / MIB
        );
    }
    let reach = PeerReachability::probe(pair.p, pair.q)?;
    let topology = build_live_topology(&info0, &info1, reach, host_memory_bytes()?);
    for tier in &topology.tiers {
        println!(
            "{}: {:.1} MiB usable of {:.1} MiB",
            tier.name,
            tier.usable_bytes() as f64 / MIB as f64,
            tier.total_bytes as f64 / MIB as f64
        );
    }
    let stats = check_plan(
        &mut cards,
        pair.backend()?,
        &topology,
        cfg,
        PageSize::Large16MiB,
        true,
    )?;
    pair.check_err()?;
    Ok((stats, topology))
}

#[test]
#[ignore = "requires the reference pair with both cards empty: set RLLM_TEST_PRIMARY_GPU and RLLM_TEST_PEER_GPU"]
fn full_scale_phase1_int4_profile_fits_in_the_vram_of_both_cards() -> TestResult {
    let (stats, _) = full_scale(&Qwen4ModelConfig::phase1_fp8_trunk_int4_engram())?;
    // 43.5 GiB on the primary, 12.5 GiB on the peer and nothing in host memory.
    let used: Vec<u64> = stats.iter().map(|s| s.used_bytes / MIB).collect();
    assert_eq!(used, [44_544, 12_800, 0]);
    Ok(())
}

#[test]
#[ignore = "requires the reference pair with both cards empty: set RLLM_TEST_PRIMARY_GPU and RLLM_TEST_PEER_GPU"]
fn full_scale_phase1_fp8_profile_fills_the_peer_and_pins_host_memory() -> TestResult {
    let cfg = Qwen4ModelConfig::phase1_full_fp8_zipf_engram();
    let (stats, topology) = full_scale(&cfg)?;
    assert_eq!(stats[0].used_bytes / MIB, 44_544);
    // Hot Engram pages take every page the peer offers beside the MTP head. The pool is
    // sized to the plan, so its own free count says nothing: compare with the topology.
    let peer_pages = topology.tiers[1].usable_bytes() / PageSize::Large16MiB.bytes();
    assert_eq!(stats[1].used_pages as u64, peer_pages, "{stats:?}");
    // The rest of the table is pinned.
    let engram_on_peer = stats[1].used_bytes - cfg.mtp_head_bytes;
    assert_eq!(stats[2].used_bytes, cfg.engram_table_bytes - engram_on_peer);
    assert!(stats[2].used_bytes >= 4 * TopologyProfile::GIB, "{stats:?}");
    Ok(())
}
