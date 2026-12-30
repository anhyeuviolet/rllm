//! Keeps what clients send out of the log, also when the server panics. The message of a panic can
//! quote what the code worked on: the error of a number that is a text holds the text.
use std::{
    any::Any,
    sync::atomic::{AtomicBool, Ordering::Relaxed},
};

/// Whether the engine may have requests.
static SERVING: AtomicBool = AtomicBool::new(false);

/// From now on every panic keeps its message to itself.
pub fn serving() {
    SERVING.store(true, Relaxed);
}

/// Replaces the text that Rust prints for a panic. Threads of tokio read requests also while the
/// model loads. What the others say before the model serves is only about this machine, such as
/// a library of CUDA that is missing, and somebody has to read it.
pub fn panics() {
    std::panic::set_hook(Box::new(|panic| {
        let reads = tokio::runtime::Handle::try_current().is_ok();
        let whole = !reads && !SERVING.load(Relaxed);
        let said = said(panic.payload(), whole);
        let at = panic
            .location()
            .map_or_else(|| "an unknown place".into(), ToString::to_string);
        eprintln!("rllm-server: a panic at {at}: {said}");
        let trace = std::backtrace::Backtrace::capture();
        if trace.status() == std::backtrace::BacktraceStatus::Captured {
            eprintln!("{trace}");
        }
    }));
}

/// A message without values in it is part of the program and is always said.
fn said(payload: &(dyn Any + Send), whole: bool) -> &str {
    match (payload.downcast_ref::<&'static str>(), whole) {
        (Some(fixed), _) => fixed,
        (None, true) => payload.downcast_ref::<String>().map_or("no text", |s| s),
        (None, false) => "its message is left out, because it may quote a request",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panic_quotes_nothing_once_there_are_requests() {
        let number = || serde_json::from_str::<u32>("\"secret\"").unwrap();
        let quotes = std::panic::catch_unwind(number).unwrap_err();
        assert!(said(quotes.as_ref(), true).contains("secret"));
        assert!(!said(quotes.as_ref(), false).contains("secret"));
        let fixed = std::panic::catch_unwind(|| panic!("fixed words")).unwrap_err();
        assert_eq!(said(fixed.as_ref(), false), "fixed words");
    }
}
