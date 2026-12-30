//! Run on one CUDA device with `cargo test -p rllm-cuda --test cuda_smoke -- --ignored`.

use std::collections::HashMap;

use cudarc::driver::{CudaContext, sys};
use rllm_cuda::{CudaPoolBackend, MappedPinnedBuffer};
use rllm_pool::{
    PageSize, PlacementPlanner, PoolBackend, PoolError, Qwen4ModelConfig, TierId, TierSlabHandle,
    TopologyProfile,
};

// Query this exact pointer, since free-memory counters can change concurrently.
fn is_live(slab: TierSlabHandle) -> bool {
    let mut base = 0;
    let mut size = 0;
    // SAFETY: Both outputs are valid. The driver only queries the address.
    match unsafe { sys::cuMemGetAddressRange_v2(&mut base, &mut size, slab.base_device_ptr) } {
        sys::CUresult::CUDA_SUCCESS => {
            assert_eq!(base, slab.base_device_ptr);
            assert!(size as u64 >= slab.size_bytes);
            true
        }
        sys::CUresult::CUDA_ERROR_INVALID_VALUE | sys::CUresult::CUDA_ERROR_NOT_FOUND => false,
        other => panic!("cuMemGetAddressRange failed with {other:?}"),
    }
}

#[test]
#[ignore = "requires one CUDA GPU"]
fn releases_vram_on_free_drop_and_partial_initialization() -> Result<(), Box<dyn std::error::Error>>
{
    // Keep the context alive so its teardown cannot mask leaked allocations.
    let ctx = CudaContext::new(0)?;
    let backend = || CudaPoolBackend::new(0, HashMap::from([(0, ctx.clone())]));
    let topology = TopologyProfile::reference_blackwell_48_16_64();
    let primary = &topology.tiers[0];
    let bytes = 2 * TopologyProfile::MIB;
    let mut pool = backend()?;
    let slab = pool.allocate_tier_slab(primary, bytes)?;
    assert!(is_live(slab));
    assert!(pool.allocate_tier_slab(primary, bytes).is_err());
    let wrong_size = TierSlabHandle {
        size_bytes: bytes / 2,
        ..slab
    };
    assert!(pool.free_tier_slab(wrong_size).is_err());
    assert!(is_live(slab));
    pool.free_tier_slab(slab)?;
    assert!(!is_live(slab));
    assert!(pool.free_tier_slab(slab).is_err());

    let slab = pool.allocate_tier_slab(primary, bytes)?;
    assert!(is_live(slab));
    drop(pool);
    assert!(!is_live(slab));

    let mut first = None;
    let result = (|| -> Result<(), PoolError> {
        let mut pool = backend()?;
        first = Some(pool.allocate_tier_slab(primary, bytes)?);
        // The missing peer context forces an error without trying to exhaust VRAM.
        pool.allocate_tier_slab(&topology.tiers[1], bytes)?;
        Ok(())
    })();
    assert!(result.is_err());
    assert!(!is_live(first.expect("first allocation failed")));
    ctx.check_err()?;
    Ok(())
}

#[test]
#[ignore = "requires one CUDA GPU with host mapping"]
fn pinned_buffer_validates_offsets_and_drops_on_another_thread()
-> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let buf = MappedPinnedBuffer::alloc_zeroed(&ctx, 128)?;
    assert_ne!(buf.device_ptr_for(&ctx)?, 0);
    assert_eq!(buf.read_u32_volatile(124), 0);
    for invalid in [1, 128, usize::MAX] {
        assert_eq!(buf.try_read_u32_volatile(invalid), None);
    }
    std::thread::spawn(move || drop(buf)).join().unwrap();
    ctx.check_err()?;
    Ok(())
}

/// The cold tier and the gather ring pin far more than the 8 MiB `RLIMIT_MEMLOCK` that a
/// container or a service starts with. The driver pins on its own account, so the limit
/// must not apply. The driver must know the last byte as part of the page-locked range,
/// and copies between that end of the buffer and VRAM must keep the data.
#[test]
#[ignore = "requires one CUDA GPU with host mapping"]
fn pinned_buffer_of_one_gib_maps_to_its_last_page() -> Result<(), Box<dyn std::error::Error>> {
    const BYTES: usize = 1 << 30;
    const TAIL: usize = 1 << 20;
    let ctx = CudaContext::new(0)?;
    let buffer = MappedPinnedBuffer::alloc_zeroed(&ctx, BYTES)?;
    assert_eq!(buffer.len_bytes(), BYTES);
    let device = buffer.device_ptr_for(&ctx)?;
    let pattern: Vec<u8> = (0..TAIL).map(|i| (i * 31 + 7) as u8).collect();
    let mut back = vec![0u8; TAIL];
    let tail = (BYTES - TAIL) as u64;
    ctx.bind_to_thread()?;
    // SAFETY: each attribute is read as its documented type. The buffer is exclusively
    // owned. Each driver copy is synchronous and stays inside the last MiB of the
    // buffer, a fresh VRAM allocation of that size, or a Vec.
    unsafe {
        use sys::CUpointer_attribute as Attribute;
        let last = device + (BYTES - 1) as u64;
        let (mut kind, mut start, mut size) = (0u32, 0u64, 0usize);
        sys::cuPointerGetAttribute(
            (&raw mut kind).cast(),
            Attribute::CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
            last,
        )
        .result()?;
        sys::cuPointerGetAttribute(
            (&raw mut start).cast(),
            Attribute::CU_POINTER_ATTRIBUTE_RANGE_START_ADDR,
            last,
        )
        .result()?;
        sys::cuPointerGetAttribute(
            (&raw mut size).cast(),
            Attribute::CU_POINTER_ATTRIBUTE_RANGE_SIZE,
            last,
        )
        .result()?;
        assert_eq!(kind, sys::CUmemorytype::CU_MEMORYTYPE_HOST as u32);
        assert_eq!(start, device, "the last byte belongs to another range");
        assert!(size >= BYTES, "the driver maps {size} B of {BYTES}");

        std::ptr::copy_nonoverlapping(pattern.as_ptr(), buffer.host_ptr().add(BYTES - TAIL), TAIL);
        let vram = cudarc::driver::result::malloc_sync(TAIL)?;
        sys::cuMemcpy(vram, device + tail, TAIL).result()?;
        std::ptr::write_bytes(buffer.host_ptr().add(BYTES - TAIL), 0, TAIL);
        sys::cuMemcpy(device + tail, vram, TAIL).result()?;
        sys::cuMemcpy(back.as_mut_ptr() as u64, vram, TAIL).result()?;
        cudarc::driver::result::free_sync(vram)?;
        let pinned = std::slice::from_raw_parts(buffer.host_ptr().add(BYTES - TAIL), TAIL);
        assert!(pinned == pattern, "the card wrote different data back");
    }
    assert!(back == pattern, "the card read different data");
    drop(buffer);
    ctx.check_err()?;
    Ok(())
}

#[test]
#[ignore = "requires one CUDA GPU with host mapping"]
fn small_plan_backs_only_live_pages_and_trims_both_tiers() -> Result<(), Box<dyn std::error::Error>>
{
    let ctx = CudaContext::new(0)?;
    let backend = CudaPoolBackend::new(0, HashMap::from([(0, ctx.clone())]))?;
    let page = PageSize::Small2MiB;
    let mut topology = TopologyProfile::reference_blackwell_48_16_64();
    for (tier, capacity) in topology.tiers.iter_mut().zip([8, 0, 4]) {
        tier.total_bytes = capacity * page.bytes();
        tier.headroom_bytes = 0;
    }
    let mut cfg = Qwen4ModelConfig::phase1_fp8_trunk_int4_engram();
    cfg.dense_trunk_bytes = page.bytes();
    cfg.deltanet_state_bytes = 0;
    cfg.routed_experts_bytes = 0;
    cfg.qsa_kv_cache_bytes = 0;
    cfg.mtp_head_bytes = 0;
    cfg.engram_table_bytes = page.bytes();
    let (mut pool, mut plan) = PlacementPlanner::allocate_qwen4(backend, &topology, page, &cfg)?;
    let committed: Vec<_> = plan.tier_stats.iter().map(|s| s.committed_bytes).collect();
    assert_eq!(committed, [page.bytes(), 0, page.bytes()]);
    let primary = TierSlabHandle {
        tier_id: TierId(0),
        base_device_ptr: plan.tensors[0].pages()[0].device_ptr,
        size_bytes: page.bytes(),
    };
    assert!(is_live(primary));
    let cold = &plan.tensors.last().unwrap().pages()[0];
    assert_eq!(cold.tier_id, TierId(2));
    assert_ne!(cold.device_ptr, 0);
    plan.release(&mut pool)?;
    pool.trim_idle_slabs()?;
    assert!(!is_live(primary));
    assert!(pool.stats().iter().all(|s| s.committed_bytes == 0));
    ctx.check_err()?;
    Ok(())
}
