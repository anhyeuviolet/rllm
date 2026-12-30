//! Kernel-level checks of pool pages. A kernel on each card writes and verifies the pages
//! the allocator handed out, on every tier that card can reach.
//!
//! Test-only: the runtime has no production page kernels yet. The dual-GPU test picks its
//! cards like `crates/rllm-cuda/tests/gpu_pair.rs` does:
//!
//! ```text
//! RLLM_TEST_PRIMARY_GPU=<ordinal> RLLM_TEST_PEER_GPU=<ordinal> \
//!     cargo test -p rllm-bench-step0 page_checks -- --ignored --test-threads=1 --nocapture
//! ```

use std::collections::HashMap;
use std::error::Error;
use std::ffi::c_void;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys,
};
use rllm_cuda::{CudaPoolBackend, GpuDeviceInfo};
use rllm_pool::{
    AllocatedPage, PageSize, PagedPoolAllocator, ResidencyFlags, ShardingStrategy, TierId,
    TopologyProfile, VirtualTensor,
};

use crate::compiler::compile_source;

pub(super) type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const PAGE_CHECK_CUDA_SRC: &str = r#"
__device__ __forceinline__ unsigned int page_word(unsigned int seed, unsigned int i) {
    unsigned int h = (i + seed) * 2654435761u;
    h ^= h >> 15;
    h *= 2246822519u;
    return h ^ (h >> 13);
}

extern "C" __global__ void page_fill_u32(
    unsigned int* words,
    unsigned int count,
    unsigned int seed
) {
    unsigned int stride = gridDim.x * blockDim.x;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        words[i] = page_word(seed, i);
    }
}

extern "C" __global__ void page_count_mismatches_u32(
    const unsigned int* words,
    unsigned int count,
    unsigned int seed,
    unsigned int* mismatches
) {
    unsigned int stride = gridDim.x * blockDim.x;
    unsigned int bad = 0u;
    for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        bad += (words[i] != page_word(seed, i)) ? 1u : 0u;
    }
    if (bad != 0u) {
        atomicAdd(mismatches, bad);
    }
}
"#;

const PAGE: PageSize = PageSize::Small2MiB;
/// 32-bit words in one page.
pub(super) fn word_count(page: &AllocatedPage) -> u32 {
    (page.page_size.bytes() / 4) as u32
}
const GRID: LaunchConfig = LaunchConfig {
    grid_dim: (64, 1, 1),
    block_dim: (256, 1, 1),
    shared_mem_bytes: 0,
};

/// Host mirror of the kernel pattern. Every step is a bijection on `u32`, so two
/// different seeds disagree on every word.
pub(super) fn page_word(seed: u32, i: u32) -> u32 {
    let mut h = i.wrapping_add(seed).wrapping_mul(2_654_435_761);
    h ^= h >> 15;
    h = h.wrapping_mul(2_246_822_519);
    h ^ (h >> 13)
}

/// # Safety
/// `T` must be the documented type of `attribute`.
pub(super) unsafe fn pointer_attribute<T: Copy>(
    ptr: u64,
    attribute: sys::CUpointer_attribute,
) -> TestResult<T> {
    let mut value = std::mem::MaybeUninit::<T>::zeroed();
    // SAFETY: the driver writes one `T` through the pointer, per the caller's contract.
    unsafe {
        sys::cuPointerGetAttribute(value.as_mut_ptr().cast::<c_void>(), attribute, ptr)
            .result()
            .map_err(|e| format!("{attribute:?} of {ptr:#x}: {e}"))?;
        Ok(value.assume_init())
    }
}

/// One card with the page kernels loaded and a counter the verifying kernel adds to.
pub(super) struct Card {
    pub(super) ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    fill_fn: CudaFunction,
    count_fn: CudaFunction,
    mismatches: CudaSlice<u32>,
}

impl Card {
    pub(super) fn open(ctx: &Arc<CudaContext>) -> TestResult<Self> {
        let info = GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
        let (major, minor) = info.compute_capability;
        println!("CUDA{} {} | sm_{major}{minor}", info.ordinal, info.name);
        let ptx = compile_source(PAGE_CHECK_CUDA_SRC, info.compute_capability)?;
        let module = ctx.load_module(ptx)?;
        ctx.bind_to_thread()?;
        let stream = ctx.new_stream()?;
        Ok(Self {
            ctx: ctx.clone(),
            fill_fn: module.load_function("page_fill_u32")?,
            count_fn: module.load_function("page_count_mismatches_u32")?,
            mismatches: stream.alloc_zeros::<u32>(1)?,
            stream,
        })
    }

    /// A kernel that dereferences another context's VRAM, or runs past the allocation,
    /// faults and takes the context down. Reject such a page on the host instead.
    pub(super) fn check_reachable(&self, page: &AllocatedPage) -> TestResult {
        Ok(rllm_cuda::check_ptr_reachable(
            &self.ctx,
            page.device_ptr,
            page.page_size.bytes(),
        )?)
    }

    pub(super) fn fill(&self, page: &AllocatedPage, seed: u32) -> TestResult {
        self.check_reachable(page)?;
        let count = word_count(page);
        let mut launch = self.stream.launch_builder(&self.fill_fn);
        launch.arg(&page.device_ptr).arg(&count).arg(&seed);
        // SAFETY: the page was checked to hold that many words this card can address.
        unsafe { launch.launch(GRID)? };
        // Finish before another card or the host touches the page.
        self.stream.synchronize()?;
        Ok(())
    }

    pub(super) fn count_mismatches(&mut self, page: &AllocatedPage, seed: u32) -> TestResult<u32> {
        self.check_reachable(page)?;
        self.stream.memcpy_htod(&[0u32][..], &mut self.mismatches)?;
        let count = word_count(page);
        let mut launch = self.stream.launch_builder(&self.count_fn);
        launch
            .arg(&page.device_ptr)
            .arg(&count)
            .arg(&seed)
            .arg(&mut self.mismatches);
        // SAFETY: as in `fill`. The kernel only reads the page.
        unsafe { launch.launch(GRID)? };
        let count = self.stream.clone_dtoh(&self.mismatches)?;
        self.stream.synchronize()?;
        Ok(count[0])
    }

    fn read_to_host(&self, page: &AllocatedPage) -> TestResult<Vec<u32>> {
        self.check_reachable(page)?;
        let mut words = vec![0xdead_beef_u32; word_count(page) as usize];
        // SAFETY: a unified-addressing copy of one checked page into `words`.
        unsafe {
            sys::cuMemcpy(
                words.as_mut_ptr() as u64,
                page.device_ptr,
                page.page_size.bytes() as usize,
            )
            .result()?;
        }
        Ok(words)
    }
}

/// Fills every page before verifying any, so two pages sharing memory cannot pass.
/// `roles` names the card that writes a page and the card that verifies it.
pub(super) fn exercise(
    cards: &mut [Card],
    pages: &[AllocatedPage],
    roles: impl Fn(usize, &AllocatedPage) -> (usize, usize),
) -> TestResult {
    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.subsec_nanos();
    println!("{} pages, nonce {nonce:#010x}", pages.len());
    let seed = |i: usize| nonce.wrapping_add((i as u32).wrapping_mul(0x9e37_79b9));
    for (i, page) in pages.iter().enumerate() {
        cards[roles(i, page).0].fill(page, seed(i))?;
    }
    for (i, page) in pages.iter().enumerate() {
        let (writer, checker) = roles(i, page);
        let label = format!(
            "page {i} on {} (written by CUDA{}, verified by CUDA{})",
            page.tier_id,
            cards[writer].ctx.ordinal(),
            cards[checker].ctx.ordinal()
        );
        let bad = cards[checker].count_mismatches(page, seed(i))?;
        if bad != 0 {
            return Err(format!("{label}: kernel found {bad} wrong words").into());
        }
        // A kernel that compared nothing would also report zero.
        let bad = cards[checker].count_mismatches(page, !seed(i))?;
        if bad != word_count(page) {
            return Err(format!(
                "{label}: wrong seed matched {} words",
                word_count(page) - bad
            )
            .into());
        }
        let words = cards[writer].read_to_host(page)?;
        if let Some(j) = (0..word_count(page)).find(|&j| words[j as usize] != page_word(seed(i), j))
        {
            return Err(format!("{label}: host read differs at word {j}").into());
        }
        println!("{label}: ok");
    }
    Ok(())
}

pub(super) fn tiny_topology(ordinals: [Option<usize>; 3], pages: [u64; 3]) -> TopologyProfile {
    let mut topology = TopologyProfile::reference_blackwell_48_16_64();
    for ((tier, pages), ordinal) in topology.tiers.iter_mut().zip(pages).zip(ordinals) {
        tier.device_ordinal = ordinal;
        tier.total_bytes = pages * PAGE.bytes();
        tier.headroom_bytes = 0;
    }
    topology
}

fn tiers_of(tensor: &VirtualTensor) -> Vec<u16> {
    tensor.pages().iter().map(|p| p.tier_id.0).collect()
}

fn spill_tensor(
    pool: &mut PagedPoolAllocator<CudaPoolBackend>,
    pages: u64,
    tier_order: &[u16],
) -> TestResult<VirtualTensor> {
    Ok(VirtualTensor::allocate(
        pool,
        "page-check",
        pages * PAGE.bytes(),
        ResidencyFlags::RESIDENT,
        ShardingStrategy::PrioritySpill {
            tier_order: tier_order.iter().map(|&t| TierId(t)).collect(),
        },
    )?)
}

pub(super) fn env_ordinal(var: &str) -> Option<usize> {
    let value = std::env::var(var).ok()?;
    Some(
        value
            .parse()
            .unwrap_or_else(|_| panic!("{var} must be an unsigned integer")),
    )
}

#[test]
#[ignore = "requires one CUDA GPU and NVRTC"]
fn one_gpu_kernels_fill_and_verify_pool_pages() -> TestResult {
    let ordinal = env_ordinal("RLLM_TEST_PRIMARY_GPU").unwrap_or(0);
    let ctx = CudaContext::new(ordinal)?;
    let mut cards = [Card::open(&ctx)?];
    let backend = CudaPoolBackend::new(ordinal, HashMap::from([(ordinal, ctx.clone())]))?;
    let topology = tiny_topology([Some(ordinal), Some(ordinal), None], [3, 0, 3]);
    let mut pool = PagedPoolAllocator::new(backend, &topology, PAGE)?;
    let mut tensor = spill_tensor(&mut pool, 5, &[0, 2])?;
    assert_eq!(tiers_of(&tensor), [0, 0, 0, 2, 2]);

    let result = exercise(&mut cards, tensor.pages(), |_, _| (0, 0));
    tensor.release(&mut pool)?;
    pool.destroy()?;
    result?;
    ctx.check_err()?;
    Ok(())
}

/// The two cards of a dual-GPU test, named by `RLLM_TEST_PRIMARY_GPU` and
/// `RLLM_TEST_PEER_GPU`. Such a test fails without them instead of skipping.
pub(super) struct Pair {
    pub(super) p: usize,
    pub(super) q: usize,
    pub(super) primary: Arc<CudaContext>,
    pub(super) peer: Arc<CudaContext>,
}

impl Pair {
    pub(super) fn open() -> TestResult<Self> {
        let ordinal =
            |var| env_ordinal(var).unwrap_or_else(|| panic!("{var} must name a CUDA ordinal"));
        let (p, q) = (
            ordinal("RLLM_TEST_PRIMARY_GPU"),
            ordinal("RLLM_TEST_PEER_GPU"),
        );
        if p == q {
            assert!(
                std::env::var_os("RLLM_TEST_SAME_GPU_LOGIC_CHECK").is_some(),
                "dual-GPU tests need two distinct CUDA ordinals, got {p} twice"
            );
            println!("SAME-DEVICE LOGIC CHECK: one card, one context, no second device");
        }
        let count = CudaContext::device_count()? as usize;
        assert!(
            p < count && q < count,
            "found {count} CUDA device(s), cannot open ordinals {p} and {q}"
        );
        let primary = CudaContext::new(p)?;
        let peer = CudaContext::new(q)?;
        // Ordinals depend on the enumeration order. A run can pin the card it means.
        if let Ok(expected) = std::env::var("RLLM_TEST_PRIMARY_NAME") {
            let name = primary.name()?;
            assert!(
                name.contains(&expected),
                "primary CUDA{p} is {name:?}, expected a name containing {expected:?}"
            );
        }
        Ok(Self {
            p,
            q,
            primary,
            peer,
        })
    }

    pub(super) fn same_device(&self) -> bool {
        self.p == self.q
    }

    pub(super) fn backend(&self) -> TestResult<CudaPoolBackend> {
        let mut contexts = HashMap::from([(self.p, self.primary.clone())]);
        contexts.entry(self.q).or_insert_with(|| self.peer.clone());
        Ok(CudaPoolBackend::new(self.p, contexts)?)
    }

    pub(super) fn cards(&self) -> TestResult<[Card; 2]> {
        Ok([Card::open(&self.primary)?, Card::open(&self.peer)?])
    }

    pub(super) fn check_err(&self) -> TestResult {
        self.primary.check_err()?;
        self.peer.check_err()?;
        Ok(())
    }
}

#[test]
#[ignore = "requires two CUDA GPUs and NVRTC: set RLLM_TEST_PRIMARY_GPU and RLLM_TEST_PEER_GPU"]
fn gpu_pair_kernels_reach_pool_pages_on_every_tier() -> TestResult {
    let pair = Pair::open()?;
    let mut cards = pair.cards()?;
    let topology = tiny_topology([Some(pair.p), Some(pair.q), None], [3, 3, 4]);
    let mut pool = PagedPoolAllocator::new(pair.backend()?, &topology, PAGE)?;
    let mut tensor = spill_tensor(&mut pool, 10, &[0, 1, 2])?;
    assert_eq!(tiers_of(&tensor), [0, 0, 0, 1, 1, 1, 2, 2, 2, 2]);

    // VRAM pages stay on their own card. Pinned pages cross: one card writes, the
    // other verifies, in both directions.
    let result = exercise(&mut cards, tensor.pages(), |i, page| match page.tier_id.0 {
        0 => (0, 0),
        1 => (1, 1),
        _ if i % 2 == 0 => (0, 1),
        _ => (1, 0),
    });
    tensor.release(&mut pool)?;
    pool.trim_idle_slabs()?;
    assert!(pool.stats().iter().all(|s| s.committed_bytes == 0));
    pool.destroy()?;
    result?;
    pair.check_err()
}

/// The host-side guard every page kernel relies on. Launching a kernel on a page the
/// card cannot address would fault the context instead of returning an error.
#[test]
#[ignore = "requires two CUDA GPUs and NVRTC: set RLLM_TEST_PRIMARY_GPU and RLLM_TEST_PEER_GPU"]
fn gpu_pair_card_refuses_pages_it_cannot_address() -> TestResult {
    let pair = Pair::open()?;
    let cards = pair.cards()?;
    let topology = tiny_topology([Some(pair.p), Some(pair.q), None], [1, 1, 1]);
    let mut pool = PagedPoolAllocator::new(pair.backend()?, &topology, PAGE)?;
    let mut tensor = spill_tensor(&mut pool, 3, &[0, 1, 2])?;
    let &[on_primary, on_peer, pinned] = tensor.pages() else {
        panic!("expected one page per tier, got {:?}", tiers_of(&tensor));
    };

    cards[0].check_reachable(&on_primary)?;
    cards[1].check_reachable(&on_peer)?;
    for card in &cards {
        card.check_reachable(&pinned)?;
    }
    let foreign = [
        cards[0].check_reachable(&on_peer),
        cards[1].check_reachable(&on_primary),
    ];
    if pair.same_device() {
        // One context owns both slabs, so nothing is foreign.
        for result in foreign {
            result?;
        }
    } else {
        for result in foreign {
            let err = result.expect_err("a card accepted VRAM of the other card");
            assert!(err.to_string().contains("is not VRAM of"), "{err}");
        }
    }
    // A page that starts inside a slab and ends past it.
    for (card, page) in [(0, on_primary), (1, on_peer), (0, pinned)] {
        let mut overrun = page;
        overrun.device_ptr += PAGE.bytes() / 2;
        let err = cards[card]
            .check_reachable(&overrun)
            .expect_err("a card accepted a page that leaves its allocation");
        assert!(err.to_string().contains("leaves allocation"), "{err}");
    }

    tensor.release(&mut pool)?;
    pool.destroy()?;
    pair.check_err()
}
