//! Checks that need two CUDA devices. Name both cards explicitly:
//!
//! ```text
//! RLLM_TEST_PRIMARY_GPU=<ordinal> RLLM_TEST_PEER_GPU=<ordinal> \
//!     cargo test -p rllm-cuda --test gpu_pair -- --ignored --test-threads=1 --nocapture
//! ```
//!
//! Ordinals follow the CUDA enumeration of the process, which `CUDA_DEVICE_ORDER` and
//! `CUDA_VISIBLE_DEVICES` change. Every test prints both device names and fails, rather
//! than skips, when the pair is missing.
//!
//! With one card, `RLLM_TEST_SAME_GPU_LOGIC_CHECK=1` and two equal ordinals run the same
//! code against two handles to that card's primary context. That only exercises the test
//! logic. It says nothing about a second device or a second context.

use std::collections::HashMap;
use std::error::Error;
use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::{CudaContext, result as cuda_result, sys};
use rllm_cuda::{CudaPoolBackend, MappedPinnedBuffer};
use rllm_pool::{
    PageSize, PagedPoolAllocator, PoolBackend, PoolError, ResidencyFlags, ShardingStrategy, TierId,
    TierSlabHandle, TopologyProfile, VirtualTensor,
};

type TestResult = Result<(), Box<dyn Error>>;

const PAGE: PageSize = PageSize::Small2MiB;
const IGNORE: &str = "requires two CUDA GPUs: set RLLM_TEST_PRIMARY_GPU and RLLM_TEST_PEER_GPU";

fn ordinal(var: &str) -> usize {
    std::env::var(var)
        .unwrap_or_else(|_| panic!("{var} must name a CUDA ordinal. {IGNORE}"))
        .parse()
        .unwrap_or_else(|_| panic!("{var} must be an unsigned integer"))
}

struct Pair {
    primary: Arc<CudaContext>,
    peer: Arc<CudaContext>,
    same_device: bool,
}

impl Pair {
    fn open() -> Result<Self, Box<dyn Error>> {
        // These checks drive both cards from the thread of the test.
        rllm_cuda::context::allow_several_on_this_thread();
        let p = ordinal("RLLM_TEST_PRIMARY_GPU");
        let q = ordinal("RLLM_TEST_PEER_GPU");
        let same_device = p == q;
        if same_device {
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
        let name = primary.name()?;
        println!("primary CUDA{p}: {name}");
        println!("peer    CUDA{q}: {}", peer.name()?);
        // Ordinals depend on the enumeration order. A run can pin the card it means.
        if let Ok(expected) = std::env::var("RLLM_TEST_PRIMARY_NAME") {
            assert!(
                name.contains(&expected),
                "primary CUDA{p} is {name:?}, expected a name containing {expected:?}"
            );
        }
        Ok(Self {
            primary,
            peer,
            same_device,
        })
    }

    /// The backend holds one context per ordinal, so a same-device run has no peer entry.
    fn backend(&self) -> Result<CudaPoolBackend, PoolError> {
        let mut contexts = HashMap::from([(self.primary.ordinal(), self.primary.clone())]);
        if !self.same_device {
            contexts.insert(self.peer.ordinal(), self.peer.clone());
        }
        CudaPoolBackend::new(self.primary.ordinal(), contexts)
    }

    /// The context that owns a tier's memory: Tier 1 is the peer card, the rest primary.
    fn owner(&self, tier_index: usize) -> &Arc<CudaContext> {
        if tier_index == 1 {
            &self.peer
        } else {
            &self.primary
        }
    }

    fn topology(&self, pages: [u64; 3]) -> TopologyProfile {
        let mut topology = TopologyProfile::reference_blackwell_48_16_64();
        let ordinals = [
            Some(self.primary.ordinal()),
            Some(self.peer.ordinal()),
            None,
        ];
        for ((tier, pages), ordinal) in topology.tiers.iter_mut().zip(pages).zip(ordinals) {
            tier.device_ordinal = ordinal;
            tier.total_bytes = pages * PAGE.bytes();
            tier.headroom_bytes = 0;
        }
        topology
    }

    fn check_err(&self) -> TestResult {
        self.primary.check_err()?;
        self.peer.check_err()?;
        Ok(())
    }
}

/// Reads a 32-bit pointer attribute, or the driver status for an address it does not know.
fn pointer_attribute(ptr: u64, attribute: sys::CUpointer_attribute) -> Result<u32, sys::CUresult> {
    let mut value = 0u32;
    // SAFETY: the two attributes queried below are 32-bit and written through `value`.
    match unsafe { sys::cuPointerGetAttribute((&raw mut value).cast::<c_void>(), attribute, ptr) } {
        sys::CUresult::CUDA_SUCCESS => Ok(value),
        other => Err(other),
    }
}

fn memory_type(ptr: u64) -> Result<u32, sys::CUresult> {
    pointer_attribute(
        ptr,
        sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
    )
}

fn device_ordinal(ptr: u64) -> Result<u32, sys::CUresult> {
    pointer_attribute(
        ptr,
        sys::CUpointer_attribute::CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
    )
}

const HOST_MEMORY: u32 = sys::CUmemorytype::CU_MEMORYTYPE_HOST as u32;
const DEVICE_MEMORY: u32 = sys::CUmemorytype::CU_MEMORYTYPE_DEVICE as u32;

fn pattern(seed: u32, words: usize) -> Vec<u32> {
    (0..words as u32)
        .map(|i| (i.wrapping_add(seed)).wrapping_mul(2_654_435_761) ^ seed.rotate_left(i % 32))
        .collect()
}

/// Unified-addressing copy. The driver infers each side from the address itself.
///
/// # Safety
/// Both addresses must be valid for `bytes` in the context bound to this thread.
unsafe fn copy(dst: u64, src: u64, bytes: usize) -> Result<(), cuda_result::DriverError> {
    unsafe { sys::cuMemcpy(dst, src, bytes) }.result()
}

fn write(ctx: &Arc<CudaContext>, dst: u64, data: &[u32]) -> TestResult {
    ctx.bind_to_thread()?;
    // SAFETY: the caller passes an allocation of at least `data` bytes owned by `ctx`.
    unsafe { copy(dst, data.as_ptr() as u64, size_of_val(data))? };
    Ok(())
}

fn read(ctx: &Arc<CudaContext>, src: u64, words: usize) -> Result<Vec<u32>, Box<dyn Error>> {
    ctx.bind_to_thread()?;
    let mut data = vec![0xdead_beef_u32; words];
    // SAFETY: as in `write`, with `data` as the destination.
    unsafe { copy(data.as_mut_ptr() as u64, src, size_of_val(&data[..]))? };
    Ok(data)
}

/// Moves `bytes` from `src` to `dst` through fresh VRAM of `ctx`. Copying between pinned
/// memory and a `Vec` directly never leaves the host, so it proves nothing about a card.
///
/// # Safety
/// Both addresses must be valid for `bytes` in `ctx`.
unsafe fn copy_through_card(
    ctx: &Arc<CudaContext>,
    dst: u64,
    src: u64,
    bytes: usize,
) -> TestResult {
    ctx.bind_to_thread()?;
    // SAFETY: a fresh allocation of `bytes`, freed in the same context before returning.
    unsafe {
        let vram = cuda_result::malloc_sync(bytes)?;
        let copied = copy(vram, src, bytes).and_then(|()| copy(dst, vram, bytes));
        cuda_result::free_sync(vram)?;
        copied?;
    }
    Ok(())
}

#[test]
#[ignore = "requires two CUDA GPUs: set RLLM_TEST_PRIMARY_GPU and RLLM_TEST_PEER_GPU"]
fn gpu_pair_backend_places_each_tier_on_its_own_device() -> TestResult {
    let pair = Pair::open()?;
    let topology = pair.topology([1, 2, 1]);
    let mut backend = pair.backend()?;
    let slabs: Vec<TierSlabHandle> = topology
        .tiers
        .iter()
        .map(|tier| backend.allocate_tier_slab(tier, tier.usable_bytes()))
        .collect::<Result<_, _>>()?;

    // Each VRAM slab belongs to the card its tier names. The cold tier is host memory.
    for (index, slab) in slabs.iter().enumerate() {
        pair.owner(index).bind_to_thread()?;
        assert_ne!(slab.base_device_ptr, 0, "tier {index}");
        let kind = memory_type(slab.base_device_ptr);
        if index == 2 {
            assert_eq!(kind, Ok(HOST_MEMORY), "tier {index}");
        } else {
            assert_eq!(kind, Ok(DEVICE_MEMORY), "tier {index}");
            assert_eq!(
                device_ordinal(slab.base_device_ptr),
                Ok(pair.owner(index).ordinal() as u32),
                "tier {index}"
            );
        }
    }
    let ranges: Vec<_> = slabs
        .iter()
        .map(|s| s.base_device_ptr..s.base_device_ptr + s.size_bytes)
        .collect();
    for (i, a) in ranges.iter().enumerate() {
        for b in &ranges[i + 1..] {
            assert!(a.end <= b.start || b.end <= a.start, "slabs overlap");
        }
    }

    // Write every slab before reading any, so aliased slabs cannot pass.
    let data: Vec<Vec<u32>> = slabs
        .iter()
        .enumerate()
        .map(|(index, slab)| pattern(0x5eed_0000 + index as u32, slab.size_bytes as usize / 4))
        .collect();
    // The pinned slab is host memory, so its data travels through a card's VRAM.
    let cold = slabs[2].base_device_ptr;
    let cold_bytes = size_of_val(&data[2][..]);
    for (index, slab) in slabs.iter().enumerate().take(2) {
        write(pair.owner(index), slab.base_device_ptr, &data[index])?;
    }
    // SAFETY: the pinned slab and `data[2]` both hold `cold_bytes`.
    unsafe { copy_through_card(&pair.primary, cold, data[2].as_ptr() as u64, cold_bytes)? };
    for (index, slab) in slabs.iter().enumerate().take(2) {
        let actual = read(pair.owner(index), slab.base_device_ptr, data[index].len())?;
        assert!(actual == data[index], "tier {index} lost its data");
    }
    // Each card pulls the pinned slab into its own VRAM before the host compares it.
    for ctx in [&pair.peer, &pair.primary] {
        let mut actual = vec![0xdead_beef_u32; data[2].len()];
        // SAFETY: as above, with `actual` as the destination.
        unsafe { copy_through_card(ctx, actual.as_mut_ptr() as u64, cold, cold_bytes)? };
        assert!(
            actual == data[2],
            "CUDA{} read different pinned data",
            ctx.ordinal()
        );
    }

    // Freeing the peer slab leaves the other two alone.
    backend.free_tier_slab(slabs[1])?;
    pair.owner(1).bind_to_thread()?;
    assert!(memory_type(slabs[1].base_device_ptr).is_err());
    assert!(backend.free_tier_slab(slabs[1]).is_err());
    pair.primary.bind_to_thread()?;
    assert_eq!(memory_type(slabs[0].base_device_ptr), Ok(DEVICE_MEMORY));
    assert_eq!(memory_type(slabs[2].base_device_ptr), Ok(HOST_MEMORY));
    let slab = backend.allocate_tier_slab(&topology.tiers[1], PAGE.bytes())?;
    pair.owner(1).bind_to_thread()?;
    assert_eq!(memory_type(slab.base_device_ptr), Ok(DEVICE_MEMORY));

    // Dropping with the peer context current still frees every slab in its own context.
    pair.peer.bind_to_thread()?;
    drop(backend);
    for (index, ptr) in [
        (0, slabs[0].base_device_ptr),
        (1, slab.base_device_ptr),
        (2, slabs[2].base_device_ptr),
    ] {
        pair.owner(index).bind_to_thread()?;
        assert!(memory_type(ptr).is_err(), "tier {index} leaked");
    }
    pair.check_err()
}

#[test]
#[ignore = "requires two CUDA GPUs: set RLLM_TEST_PRIMARY_GPU and RLLM_TEST_PEER_GPU"]
fn gpu_pair_pinned_buffer_has_one_address_in_both_contexts() -> TestResult {
    let pair = Pair::open()?;
    let bytes = PAGE.bytes() as usize;
    let words = bytes / 4;
    let buffer = MappedPinnedBuffer::alloc_zeroed(&pair.primary, bytes)?;
    let host = buffer.host_ptr() as u64;

    // A Tier 2 page table entry carries one address. Both cards can only share it if
    // the mapped pointer is the host pointer in every context.
    assert_eq!(buffer.device_ptr_for(&pair.primary)?, host);
    assert_eq!(buffer.device_ptr_for(&pair.peer)?, host);
    assert_eq!(memory_type(host), Ok(HOST_MEMORY));

    // Each card pulls the pinned data into its own VRAM and pushes it back out. The host
    // touches the buffer through raw pointers only, because the driver writes it too.
    let pinned = host as *mut u32;
    for (index, ctx) in [&pair.peer, &pair.primary].into_iter().enumerate() {
        let data = pattern(0xc01d_0000 + index as u32, words);
        ctx.bind_to_thread()?;
        // SAFETY: the buffer is exclusively owned, holds `words` words, and each driver
        // copy completes before the host touches it again. `vram` is a fresh allocation
        // of `bytes`, freed in the same context.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), pinned, words);
            let vram = cuda_result::malloc_sync(bytes)?;
            copy(vram, host, bytes)?;
            std::ptr::write_bytes(pinned, 0xff, words);
            copy(host, vram, bytes)?;
            cuda_result::free_sync(vram)?;
            let actual = std::slice::from_raw_parts(pinned.cast_const(), words);
            assert!(
                actual == data,
                "CUDA{} round trip changed the data",
                ctx.ordinal()
            );
        }
    }

    // The buffer frees in its own context even when the other one is current.
    pair.peer.bind_to_thread()?;
    drop(buffer);
    assert!(memory_type(host).is_err(), "pinned buffer leaked");
    pair.check_err()
}

/// Free and total VRAM of the card behind `ctx`.
fn vram(ctx: &Arc<CudaContext>) -> Result<(u64, u64), Box<dyn Error>> {
    ctx.bind_to_thread()?;
    let (free, total) = cuda_result::mem_get_info()?;
    Ok((free as u64, total as u64))
}

/// A peer tier that claims more VRAM than its card has. The driver refuses that slab in
/// the middle of an allocation that has already committed a slab on the primary, and
/// nothing of the allocation may survive.
#[test]
#[ignore = "requires two CUDA GPUs: set RLLM_TEST_PRIMARY_GPU and RLLM_TEST_PEER_GPU"]
fn gpu_pair_refused_peer_slab_rolls_back_the_primary_slab() -> TestResult {
    let pair = Pair::open()?;
    let spill = |tiers: [u16; 2]| ShardingStrategy::PrioritySpill {
        tier_order: tiers.map(TierId).to_vec(),
    };
    let before = [vram(&pair.primary)?, vram(&pair.peer)?];
    // One GiB more than the card holds. Windows can back such a request with shared
    // system memory, so ask there for more than any machine has.
    let oversize = if cfg!(windows) {
        1 << 42
    } else {
        before[1].1 + TopologyProfile::GIB
    };
    // A primary slab of 512 MiB: one left behind is far outside the 64 MiB tolerance.
    const PRIMARY_PAGES: u64 = 256;
    let request = (PRIMARY_PAGES + 1) * PAGE.bytes();
    let mut topology = pair.topology([PRIMARY_PAGES, 0, 2]);
    topology.tiers[1].total_bytes = oversize;
    let mut pool = PagedPoolAllocator::new(pair.backend()?, &topology, PAGE)?;

    // All of the primary and one page of the peer. The pool commits the whole of a tier
    // on first use, primary first.
    let err = VirtualTensor::allocate(
        &mut pool,
        "too-large-for-the-peer",
        request,
        ResidencyFlags::RESIDENT,
        spill([0, 1]),
    )
    .expect_err("the driver granted more VRAM than the card has");
    let PoolError::BackendFailure(message) = &err else {
        panic!("expected a backend failure, got {err:?}");
    };
    println!("refused: {message}");
    let peer_alloc = format!("on CUDA{} failed", pair.peer.ordinal());
    assert!(message.contains(&peer_alloc), "{message}");
    let stats = pool.stats();
    assert!(
        stats
            .iter()
            .all(|s| s.used_pages == 0 && s.committed_bytes == 0),
        "{stats:?}"
    );
    // The driver has the primary slab back, checked before the retry commits it again.
    // A display card shares its VRAM with the desktop, so only a dedicated one is held
    // to its starting value.
    let rolled_back = vram(&pair.primary)?;
    println!(
        "free VRAM on the primary: {} B before, {} B after the refusal",
        before[0].0, rolled_back.0
    );
    if !cfg!(windows) {
        assert!(
            before[0].0.abs_diff(rolled_back.0) <= 64 * TopologyProfile::MIB,
            "the primary slab survived the refusal"
        );
    }
    pair.check_err()?;

    // The pool is still usable: the same request fits once it avoids the peer tier.
    let mut tensor = VirtualTensor::allocate(
        &mut pool,
        "retry",
        request,
        ResidencyFlags::RESIDENT,
        spill([0, 2]),
    )?;
    let tiers: Vec<u16> = tensor.pages().iter().map(|p| p.tier_id.0).collect();
    let (on_primary, on_host) = tiers.split_at(PRIMARY_PAGES as usize);
    assert!(
        on_primary.iter().all(|&t| t == 0) && on_host == [2],
        "{tiers:?}"
    );
    for page in tensor.pages() {
        pair.primary.bind_to_thread()?;
        let kind = if page.tier_id.0 == 2 {
            HOST_MEMORY
        } else {
            DEVICE_MEMORY
        };
        assert_eq!(memory_type(page.device_ptr), Ok(kind), "{page:?}");
    }
    tensor.release(&mut pool)?;
    pool.destroy()?;

    // Neither card kept memory.
    let after = [vram(&pair.primary)?, vram(&pair.peer)?];
    println!("free VRAM before {before:?}, after {after:?}");
    if !cfg!(windows) {
        for (b, a) in before.iter().zip(after) {
            assert!(
                b.0.abs_diff(a.0) <= 64 * TopologyProfile::MIB,
                "{b:?} -> {a:?}"
            );
        }
    }
    pair.check_err()
}

/// How long what one chunk of 2,048 tokens leaves behind takes from card to card through pinned
/// memory, with the driver's own copies: 32 MiB are its hidden state, 8 MiB the keys and values
/// of two layers in BF16. A measurement. Run it alone, with `--nocapture`.
#[test]
#[ignore = "a measurement: requires two CUDA GPUs: set RLLM_TEST_PRIMARY_GPU and RLLM_TEST_PEER_GPU"]
fn gpu_time_copies_between_cards_through_pinned_memory() -> TestResult {
    use std::time::{Duration, Instant};
    const ROUNDS: usize = 30;
    let pair = Pair::open()?;
    let ms = |all: &mut Vec<Duration>| {
        all.sort();
        all[all.len() / 2].as_secs_f64() * 1e3
    };
    for mib in [32usize, 8] {
        let bytes = mib << 20;
        let words = bytes / 4;
        let buffer = MappedPinnedBuffer::alloc_zeroed(&pair.primary, bytes)?;
        let host = buffer.host_ptr() as u64;
        let data = pattern(0x7133_0000 + mib as u32, words);
        let on = |ctx: &Arc<CudaContext>| -> Result<u64, Box<dyn Error>> {
            ctx.bind_to_thread()?;
            // SAFETY: freed below in the same context.
            Ok(unsafe { cuda_result::malloc_sync(bytes)? })
        };
        let (a, b) = (on(&pair.primary)?, on(&pair.peer)?);
        write(&pair.primary, a, &data)?;
        // There and back, so that the primary ends with what it began with.
        let ways = [
            ("primary to peer", &pair.primary, a, &pair.peer, b),
            ("peer to primary", &pair.peer, b, &pair.primary, a),
        ];
        for (index, (name, from, src, to, dst)) in ways.into_iter().enumerate() {
            if index == 1 {
                // Only the peer still holds the data, so that it can only come back from there.
                write(&pair.primary, a, &vec![!0u32; words])?;
                // SAFETY: the buffer is exclusively owned and no driver copy is running.
                unsafe { std::ptr::write_bytes(host as *mut u8, 0, bytes) };
            }
            let (mut out, mut into) = (Vec::new(), Vec::new());
            for _ in 0..ROUNDS {
                from.bind_to_thread()?;
                let began = Instant::now();
                // SAFETY: `src` and the buffer hold `bytes`, and the copy ends before it returns.
                unsafe { copy(host, src, bytes)? };
                out.push(began.elapsed());
                to.bind_to_thread()?;
                let began = Instant::now();
                // SAFETY: as above, with `dst` as the destination.
                unsafe { copy(dst, host, bytes)? };
                into.push(began.elapsed());
            }
            let (out, into) = (ms(&mut out), ms(&mut into));
            println!(
                "COPY {mib} MiB {name}: to pinned {out:.3} ms, from pinned {into:.3} ms, \
                 {:.1} GiB/s over both",
                mib as f64 / 1024. / ((out + into) / 1e3)
            );
        }
        assert!(
            read(&pair.primary, a, words)? == data,
            "{mib} MiB came back changed"
        );
        for (ctx, ptr) in [(&pair.primary, a), (&pair.peer, b)] {
            ctx.bind_to_thread()?;
            // SAFETY: allocated above in this context, and nothing uses it any more.
            unsafe { cuda_result::free_sync(ptr)? };
        }
    }
    pair.check_err()
}
