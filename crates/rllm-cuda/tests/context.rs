//! Contexts and cards. Run on one CUDA device with
//! `cargo test -p rllm-cuda --test context -- --ignored --test-threads=1 --nocapture`, in a debug
//! build for the check of one context per thread.

use cudarc::driver::CudaContext;
use rllm_cuda::context;

type Res = Result<(), Box<dyn std::error::Error + Send + Sync>>;

/// A thread that binds a second context stops a debug build. Several handles to the primary context
/// are one context, and every thread starts afresh.
#[test]
#[ignore = "requires one CUDA GPU"]
fn a_thread_that_binds_a_second_context_stops_a_debug_build() -> Res {
    std::thread::spawn(|| -> Res {
        let first = CudaContext::new(0)?;
        context::bind(&first)?;
        drop(first);
        let again = CudaContext::new(0)?;
        context::bind(&again)?;
        context::bind(&again)?;
        Ok(())
    })
    .join()
    .expect("one context, bound again and again")?;

    let second = std::thread::spawn(|| -> Res {
        let primary = CudaContext::new(0)?;
        let own = CudaContext::new_non_primary(0, 0)?;
        context::bind(&primary)?;
        context::bind(&own)?;
        Ok(())
    })
    .join();
    if cfg!(debug_assertions) {
        let panic = second.expect_err("a debug build panics");
        let message = panic.downcast_ref::<String>().expect("a message");
        assert!(message.contains("one thread, one context"), "{message}");
        println!("CONTEXT PANIC {message}");
    } else {
        second.expect("a release build only binds")?;
        println!("CONTEXT release build: no check");
    }

    // The context of its own, alone on another thread, is fine.
    std::thread::spawn(|| -> Res {
        let own = CudaContext::new_non_primary(0, 0)?;
        context::bind(&own)?;
        own.synchronize()?;
        Ok(())
    })
    .join()
    .expect("one context of its own")?;
    Ok(())
}

/// The UUIDs: compare with `nvidia-smi --query-gpu=index,uuid,name,memory.total
/// --format=csv,noheader`.
#[test]
#[ignore = "requires one CUDA GPU"]
fn every_card_is_listed_without_a_context() -> Res {
    let cards = rllm_cuda::list_cards()?;
    assert!(!cards.is_empty());
    for card in &cards {
        println!(
            "CARD ordinal={} uuid={} name={:?} total_mib={}",
            card.ordinal,
            card.uuid,
            card.name,
            card.total_bytes >> 20
        );
        assert!(card.uuid.starts_with("GPU-") && card.uuid.len() == 40);
    }
    // No context was made: the primary one of card 0 is still inactive, unless something else in
    // this process made it.
    let device = cudarc::driver::result::device::get(0)?;
    let (mut flags, mut active) = (0u32, 0i32);
    // SAFETY: valid outputs and a device from `get`.
    unsafe {
        cudarc::driver::sys::cuDevicePrimaryCtxGetState(device, &mut flags, &mut active)
            .result()?;
    }
    println!("CARD primary_context_active={active}");
    assert_eq!(active, 0, "listing the cards made a context");
    let (main, peer) = (&cards[0].uuid, "GPU-00000000-0000-0000-0000-000000000000");
    assert!(rllm_cuda::pick_cards(&cards, main, peer).is_err());
    assert!(rllm_cuda::pick_cards(&cards, main, main).is_err());
    Ok(())
}
