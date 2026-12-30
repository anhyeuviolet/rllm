//! Context-bound owner for synchronous driver allocations.

use std::sync::Arc;

use cudarc::driver::{CudaContext, DriverError};

pub(crate) struct Allocation<P: Copy> {
    ctx: Arc<CudaContext>,
    ptr: Option<P>,
    free: unsafe fn(P) -> Result<(), DriverError>,
}

impl<P: Copy> Allocation<P> {
    /// # Safety
    /// The caller transfers sole ownership of `ptr` to this allocation. It must
    /// be valid to call `free(ptr)` in `ctx` once all GPU work has completed.
    pub(crate) unsafe fn new(
        ctx: Arc<CudaContext>,
        ptr: P,
        free: unsafe fn(P) -> Result<(), DriverError>,
    ) -> Self {
        Self {
            ctx,
            ptr: Some(ptr),
            free,
        }
    }

    pub(crate) fn ptr(&self) -> P {
        self.ptr.expect("CUDA allocation already released")
    }

    pub(crate) fn release(&mut self) -> Result<(), DriverError> {
        if let Some(ptr) = self.ptr {
            crate::context::bind(&self.ctx)?;
            // A free may report an earlier asynchronous error. Never issue a
            // second free on a pointer whose ownership is then uncertain.
            self.ptr = None;
            // SAFETY: The constructor associates this pointer with its matching free.
            unsafe { (self.free)(ptr)? };
        }
        Ok(())
    }
}

impl<P: Copy> Drop for Allocation<P> {
    fn drop(&mut self) {
        if self.ptr.is_some() {
            // bind_to_thread checks the context's pending error first. Keep an
            // earlier drop error from blocking cleanup of all subsequent slabs.
            let pending = self.ctx.check_err();
            let result = self.release();
            self.ctx.record_err(pending);
            self.ctx.record_err(result);
        }
    }
}
