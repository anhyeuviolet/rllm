//! Optional diagnostics, compiled out of production and acceptance builds.
use crate::Result;
use cudarc::driver::{CudaEvent, CudaStream, sys::CUevent_flags};
use sha2::{Digest, Sha256};
use std::cell::RefCell;

thread_local! {
    static EVENTS: RefCell<Vec<(&'static str,CudaEvent)>> = const { RefCell::new(Vec::new()) };
    static HASH: RefCell<Option<Sha256>> = RefCell::new(std::env::var_os("RLLM_BLOCK_HASH").map(|_|Sha256::new()));
}
pub fn mark(stream: &CudaStream, label: &'static str) -> Result<()> {
    if hashing() {
        return Ok(());
    }
    let event = stream.record_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?;
    EVENTS.with_borrow_mut(|v| v.push((label, event)));
    Ok(())
}
pub fn hashing() -> bool {
    HASH.with_borrow(Option::is_some)
}
pub fn words(values: &[u16]) {
    HASH.with_borrow_mut(|h| {
        let h = h.as_mut().unwrap();
        for v in values {
            h.update(v.to_le_bytes());
        }
    });
}
pub fn indices(values: &[i32]) {
    HASH.with_borrow_mut(|h| {
        let h = h.as_mut().unwrap();
        for v in values {
            h.update(v.to_le_bytes());
        }
    });
}
pub fn finish(n: usize) -> Result<()> {
    HASH.with_borrow_mut(|h| {
        if let Some(h) = h {
            eprintln!("BLOCK {n} {:x}", h.finalize_reset());
        }
    });
    let events = EVENTS.take();
    if events.is_empty() {
        return Ok(());
    }
    let mut sums = std::collections::BTreeMap::new();
    for pair in events.windows(2) {
        *sums.entry(pair[1].0).or_insert(0.0) += pair[0].1.elapsed_ms(&pair[1].1)?;
    }
    eprintln!("PROFILE {n} {}", serde_json::to_string(&sums)?);
    Ok(())
}
