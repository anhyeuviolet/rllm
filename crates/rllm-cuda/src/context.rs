//! Binding a CUDA context to the calling thread. Every place in this crate and in `rllm-runtime`
//! that binds one does it here.
//!
//! One thread, one context: a thread that binds a second context leaves the first one unbound under
//! code that still thinks it is current. A debug build panics when that happens through these
//! functions; a release build only binds. Code that drives several contexts from one thread on
//! purpose, as `rllm-bench-step0` does with two cards, says so first with
//! [`allow_several_on_this_thread`].
//!
//! The check sees only binds that pass through here. cudarc binds by itself as well: when a
//! context is made, synchronized or dropped.

use std::cell::Cell;

use cudarc::driver::{CudaContext, DriverError};

/// Which context a thread bound. Every handle to the primary context of a card is the same
/// context, so primaries go by their card: tests make one after another on one thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bound {
    Primary(usize),
    Other(usize),
}

impl Bound {
    fn of(ctx: &CudaContext) -> Self {
        if ctx.is_primary() {
            Self::Primary(ctx.ordinal())
        } else {
            Self::Other(ctx.cu_ctx() as usize)
        }
    }
}

thread_local! {
    /// The context that this thread bound first. None as well once the thread allowed several.
    static BOUND: Cell<Option<Bound>> = const { Cell::new(None) };
    static SEVERAL: Cell<bool> = const { Cell::new(false) };
}

/// Notes that this thread binds `ctx`. In a debug build, panics when it bound another before,
/// unless it allowed several. A release build does nothing.
pub fn claim(ctx: &CudaContext) {
    if cfg!(debug_assertions) {
        claim_as(Bound::of(ctx));
    }
}

fn claim_as(now: Bound) {
    if SEVERAL.get() {
        return;
    }
    match BOUND.get() {
        None => BOUND.set(Some(now)),
        Some(first) if first == now => {}
        Some(first) => panic!(
            "one thread, one context: thread {:?} bound {first:?} and now binds {now:?}",
            std::thread::current().name().unwrap_or("unnamed")
        ),
    }
}

/// Makes `ctx` current on the calling thread, as [`CudaContext::bind_to_thread`] does: an error
/// that an earlier asynchronous call left on `ctx` comes back first. See [`claim`].
pub fn bind(ctx: &CudaContext) -> Result<(), DriverError> {
    claim(ctx);
    ctx.bind_to_thread()
}

/// Turns the check off for the calling thread, for code that drives several contexts from one
/// thread on purpose. Not for the threads of a model.
pub fn allow_several_on_this_thread() {
    SEVERAL.set(true);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn on_a_thread_of_its_own(f: impl FnOnce() + Send + 'static) -> std::thread::Result<()> {
        std::thread::spawn(f).join()
    }

    #[test]
    fn a_thread_binds_one_context_as_often_as_it_likes() {
        let run = on_a_thread_of_its_own(|| {
            for _ in 0..3 {
                claim_as(Bound::Primary(0));
            }
        });
        assert!(run.is_ok());
        // Every thread starts with nothing bound.
        assert!(on_a_thread_of_its_own(|| claim_as(Bound::Other(7))).is_ok());
    }

    #[test]
    fn a_second_context_on_one_thread_panics_unless_allowed() {
        let panic = on_a_thread_of_its_own(|| {
            claim_as(Bound::Primary(0));
            claim_as(Bound::Other(0x1000));
        })
        .expect_err("a panic");
        let message = panic.downcast_ref::<String>().expect("a message");
        assert!(message.contains("one thread, one context"), "{message}");
        // The primary context of another card is another context too.
        let other_card = on_a_thread_of_its_own(|| {
            claim_as(Bound::Primary(0));
            claim_as(Bound::Primary(1));
        });
        assert!(other_card.is_err());
        let allowed = on_a_thread_of_its_own(|| {
            allow_several_on_this_thread();
            claim_as(Bound::Primary(0));
            claim_as(Bound::Other(0x1000));
        });
        assert!(allowed.is_ok());
    }
}
