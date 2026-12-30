//! Run on one CUDA device with `cargo test -p rllm-cuda --test vmm -- --ignored`.
//! `RLLM_TEST_GPU=<ordinal>` picks the card, 0 by default.
use cudarc::driver::{CudaContext, sys};
use rllm_cuda::VmmMapper;
use rllm_pool::{KvArray, KvLayout, KvPool, PageSize};

type Res = Result<(), Box<dyn std::error::Error>>;
const PAGE: u64 = PageSize::Small2MiB.bytes();

fn set(at: u64, value: u32) -> Res {
    // SAFETY: callers pass the start of a mapped page.
    unsafe { sys::cuMemsetD32_v2(at, value, PAGE as usize / 4) }.result()?;
    Ok(())
}
/// Asks the driver. Reading an unmapped address is an error on Windows but a crash on Linux.
fn is_mapped(at: u64) -> bool {
    let mut mapped = 0u32;
    let what = sys::CUpointer_attribute_enum::CU_POINTER_ATTRIBUTE_MAPPED;
    // SAFETY: this attribute is one C int, and any address may be asked about.
    let code = unsafe { sys::cuPointerGetAttribute((&raw mut mapped).cast(), what, at) };
    code == sys::CUresult::CUDA_SUCCESS && mapped != 0
}
fn last_word(at: u64) -> Result<u32, sys::CUresult> {
    let mut got = 0u32;
    // SAFETY: the driver checks the device range; the output is one valid u32.
    let code = unsafe { sys::cuMemcpyDtoH_v2((&raw mut got).cast(), at + PAGE - 4, 4) };
    match code {
        sys::CUresult::CUDA_SUCCESS => Ok(got),
        e => Err(e),
    }
}

fn ordinal() -> usize {
    match std::env::var("RLLM_TEST_GPU") {
        Ok(v) => v
            .parse()
            .expect("RLLM_TEST_GPU must be an unsigned integer"),
        Err(_) => 0,
    }
}

/// The card has the memory of the pages that a pool gives back, and a session keeps its own.
#[test]
#[ignore = "requires one CUDA GPU"]
fn a_pool_gives_pages_back_to_the_card() -> Res {
    let ctx = CudaContext::new(ordinal())?;
    let token = KvArray {
        unit_tokens: 1,
        unit_bytes: 1024,
    };
    let layout = KvLayout::new(vec![token], 4096, PAGE)?;
    let (mapper, pages) = VmmMapper::new(&ctx, 1, layout.span(), PAGE, 300)?;
    let mut pool = KvPool::new(layout, 1, pages, mapper);
    let slot = pool.open(4096)?;
    pool.grow(slot, 1, |m, at| {
        let code = set(m.address(slot, at), 7);
        code.map_err(|e| rllm_pool::PoolError::BackendFailure(e.to_string()))
    })?;
    let before = ctx.mem_get_info()?.0;
    pool.shrink(20)?;
    let back = ctx.mem_get_info()?.0 as i64 - before as i64;
    println!("VMM back={} MiB of {}", back >> 20, (280 * PAGE) >> 20);
    // Other programs of the card may take or give a little meanwhile.
    assert!(
        (back - 280 * PAGE as i64).abs() <= (64 << 20),
        "{back} bytes came back"
    );
    assert_eq!(last_word(pool.mapper().address(slot, 0)), Ok(7));
    pool.grow(slot, 4096, |_, _| Ok(()))?;
    pool.close(slot)?;
    Ok(())
}

#[test]
#[ignore = "requires one CUDA GPU"]
fn sessions_grow_side_by_side_and_return_every_page() -> Res {
    let ordinal = ordinal();
    let ctx = CudaContext::new(ordinal)?;
    let uuid = rllm_cuda::uuid_string(&ctx.uuid()?);
    println!("VMM CUDA{ordinal}: {} {uuid}", ctx.name()?);
    let token = KvArray {
        unit_tokens: 1,
        unit_bytes: 1024,
    };
    let layout = KvLayout::new(vec![token, token], 8192, PAGE)?;
    let (mapper, pages) = VmmMapper::new(&ctx, 2, layout.span(), PAGE, 12)?;
    // Where the driver put the pages, read back from them.
    for page in &pages {
        assert_eq!(page.placed_on()?, ordinal);
    }
    println!("VMM placed_on={ordinal} pages={}", pages.len());
    let mut pool = KvPool::new(layout, 2, pages, mapper);
    let a = pool.open(6000)?;
    let b = pool.open(6000)?;
    // Alternate, so the pages of one session are not neighbours in memory.
    for tokens in [1, 2049, 4097] {
        for (slot, tag) in [(a, 0xA000_0000u32), (b, 0xB000_0000)] {
            pool.grow(slot, tokens, |m, at| {
                let code = set(m.address(slot, at), tag + (at / PAGE) as u32);
                code.map_err(|e| rllm_pool::PoolError::BackendFailure(e.to_string()))
            })?;
        }
    }
    assert_eq!(pool.mapped_pages(), 12);
    let first_of_b = pool.mapper().address(b, 0);
    for (slot, tag) in [(a, 0xA000_0000u32), (b, 0xB000_0000)] {
        // Each array has room for four pages and holds three.
        for page in [0, 1, 2, 4, 5, 6] {
            let at = pool.mapper().address(slot, page * PAGE);
            assert_eq!(last_word(at), Ok(tag + page as u32));
        }
    }
    let first_of_a = pool.mapper().address(a, 0);
    assert!(is_mapped(first_of_a) && is_mapped(first_of_b));
    pool.close(a)?;
    assert_eq!(last_word(first_of_b), Ok(0xB000_0000));
    assert!(!is_mapped(first_of_a) && is_mapped(first_of_b));

    // Same addresses, other pages, and still the old bytes of some session.
    assert_eq!(pool.open(6000)?, a);
    pool.grow(a, 1, |_, _| Ok(()))?;
    let stale = last_word(pool.mapper().address(a, 0)).map_err(|e| format!("{e:?}"))?;
    assert_eq!(stale >> 28, 0xA);
    pool.close(a)?;
    pool.close(b)?;
    for _ in 0..1000 {
        let slot = pool.open(100)?;
        pool.grow(slot, 100, |_, _| Ok(()))?;
        pool.close(slot)?;
    }
    assert_eq!((pool.mapped_pages(), pool.reserved_pages()), (0, 0));
    drop(pool);
    ctx.check_err()?;
    Ok(())
}
