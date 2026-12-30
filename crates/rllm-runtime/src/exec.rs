//! Pinned host staging, lightweight CUDA events, async copies, auxiliary branch stream execution,
//! and CUDA Graph capture/replay helpers.
use crate::gemm::{Bf16Gemm, bind_context_once};
use crate::{Result, RuntimeError};
use cudarc::driver::{CudaContext, CudaStream, DriverError, sys as cu_sys};
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

#[inline]
pub(crate) fn cu_check(res: cu_sys::CUresult) -> Result<()> {
    if res == cu_sys::cudaError_enum::CUDA_SUCCESS {
        Ok(())
    } else {
        Err(RuntimeError::Driver(DriverError(res)))
    }
}

/// Page-locked host buffer allocated once via `cuMemAllocHost_v2`.
pub(crate) struct PinnedHostBuf {
    ptr: *mut c_void,
    len: usize,
}

// SAFETY: page-locked host allocation is process-global and synchronized via CUDA events.
unsafe impl Send for PinnedHostBuf {}

impl PinnedHostBuf {
    pub(crate) fn new(ctx: &Arc<CudaContext>, len: usize) -> Result<Self> {
        bind_context_once(ctx)?;
        let mut ptr: *mut c_void = ptr::null_mut();
        // SAFETY: `ptr` receives a valid `len.max(1)` page-locked host allocation.
        cu_check(unsafe { cu_sys::cuMemAllocHost_v2(&mut ptr, len.max(1)) })?;
        Ok(Self { ptr, len })
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn as_ptr(&self) -> *const c_void {
        self.ptr.cast_const()
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr
    }

    pub(crate) fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` owns `len` initialized/readable bytes for the lifetime of `self`.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.len) }
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` owns `len` uniquely borrowed bytes for `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.cast::<u8>(), self.len) }
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: allocated once by `cuMemAllocHost_v2` and freed once on drop.
            let _ = unsafe { cu_sys::cuMemFreeHost(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// Non-timing CUDA event for lightweight fork/join and async HtoD pipelining.
pub(crate) struct CuEvent {
    raw: cu_sys::CUevent,
}

// SAFETY: CUDA driver events can be sent across host threads.
unsafe impl Send for CuEvent {}

impl CuEvent {
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        Self::with_flags(ctx, 0)
    }

    /// An event for which a thread sleeps instead of spinning.
    pub(crate) fn blocking(ctx: &Arc<CudaContext>) -> Result<Self> {
        let sleep = cu_sys::CUevent_flags_enum::CU_EVENT_BLOCKING_SYNC as u32;
        Self::with_flags(ctx, sleep)
    }

    fn with_flags(ctx: &Arc<CudaContext>, flags: u32) -> Result<Self> {
        bind_context_once(ctx)?;
        let mut raw: cu_sys::CUevent = ptr::null_mut();
        let flags = flags | cu_sys::CUevent_flags_enum::CU_EVENT_DISABLE_TIMING as u32;
        // SAFETY: `raw` receives a valid non-timing CUDA event handle.
        cu_check(unsafe { cu_sys::cuEventCreate(&mut raw, flags) })?;
        Ok(Self { raw })
    }

    pub(crate) fn record(&self, stream: &CudaStream) -> Result<()> {
        // SAFETY: `self.raw` and `stream.cu_stream()` belong to the bound context.
        cu_check(unsafe { cu_sys::cuEventRecord(self.raw, stream.cu_stream()) })
    }

    pub(crate) fn wait_on(&self, stream: &CudaStream) -> Result<()> {
        // SAFETY: `stream` waits for `self.raw` without blocking host.
        cu_check(unsafe { cu_sys::cuStreamWaitEvent(stream.cu_stream(), self.raw, 0) })
    }

    pub(crate) fn synchronize(&self) -> Result<()> {
        // SAFETY: waits on host until `self.raw` completes.
        cu_check(unsafe { cu_sys::cuEventSynchronize(self.raw) })
    }

    /// Whether the work before the last record is done. An event never recorded is.
    pub(crate) fn query(&self) -> Result<bool> {
        // SAFETY: asks about `self.raw` without waiting.
        match unsafe { cu_sys::cuEventQuery(self.raw) } {
            cu_sys::cudaError_enum::CUDA_ERROR_NOT_READY => Ok(false),
            res => cu_check(res).map(|()| true),
        }
    }

    /// As `synchronize`, but gives up at `deadline` and says so with false: the driver cannot bound
    /// a wait by itself. It asks again every 200 µs.
    pub(crate) fn wait_until(&self, deadline: std::time::Instant) -> Result<bool> {
        loop {
            if self.query()? {
                return Ok(true);
            }
            if std::time::Instant::now() >= deadline {
                return Ok(false);
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }
}

impl Drop for CuEvent {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: created once by `cuEventCreate` and destroyed once on drop.
            let _ = unsafe { cu_sys::cuEventDestroy_v2(self.raw) };
            self.raw = ptr::null_mut();
        }
    }
}

pub(crate) fn memcpy_htod_async(
    dst_device_ptr: u64,
    src_host_ptr: *const c_void,
    bytes: usize,
    stream: &CudaStream,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    // SAFETY: caller ensures `dst_device_ptr` and pinned `src_host_ptr` cover `bytes` bytes.
    cu_check(unsafe {
        cu_sys::cuMemcpyHtoDAsync_v2(dst_device_ptr, src_host_ptr, bytes, stream.cu_stream())
    })
}

pub(crate) fn memcpy_dtoh_async(
    dst_host_ptr: *mut c_void,
    src_device_ptr: u64,
    bytes: usize,
    stream: &CudaStream,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    // SAFETY: caller ensures pinned `dst_host_ptr` and `src_device_ptr` cover `bytes` bytes.
    cu_check(unsafe {
        cu_sys::cuMemcpyDtoHAsync_v2(dst_host_ptr, src_device_ptr, bytes, stream.cu_stream())
    })
}

/// Instantiated executable CUDA Graph owned via RAII.
pub(crate) struct CuGraphExec {
    exec: cu_sys::CUgraphExec,
}

// SAFETY: CUDA Graph executable handles are thread-safe to transfer across host threads.
unsafe impl Send for CuGraphExec {}

impl CuGraphExec {
    pub(crate) fn capture(stream: &CudaStream, f: impl FnOnce() -> Result<()>) -> Result<Self> {
        bind_context_once(stream.context())?;
        let raw_stream = stream.cu_stream();
        // SAFETY: begins stream capture on `raw_stream` in relaxed mode so cuBLASLt is allowed.
        cu_check(unsafe {
            cu_sys::cuStreamBeginCapture_v2(
                raw_stream,
                cu_sys::CUstreamCaptureMode_enum::CU_STREAM_CAPTURE_MODE_RELAXED,
            )
        })?;
        let body_res = f();
        let mut graph: cu_sys::CUgraph = ptr::null_mut();
        // SAFETY: always end capture started above cleanly before checking `body_res`.
        let end_res = cu_check(unsafe { cu_sys::cuStreamEndCapture(raw_stream, &mut graph) });
        if let Err(err) = body_res {
            if !graph.is_null() {
                // SAFETY: clean up partial graph on capture failure.
                let _ = unsafe { cu_sys::cuGraphDestroy(graph) };
            }
            return Err(err);
        }
        if let Err(err) = end_res {
            if !graph.is_null() {
                // SAFETY: clean up graph handle if end-capture returned an error.
                let _ = unsafe { cu_sys::cuGraphDestroy(graph) };
            }
            return Err(err);
        }
        let mut exec: cu_sys::CUgraphExec = ptr::null_mut();
        // SAFETY: `graph` is valid and instantiated with default flags; destroyed immediately after.
        let inst_res =
            cu_check(unsafe { cu_sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) });
        // SAFETY: `graph` template is no longer needed after instantiation.
        let _ = unsafe { cu_sys::cuGraphDestroy(graph) };
        inst_res?;
        Ok(Self { exec })
    }

    pub(crate) fn launch(&self, stream: &CudaStream) -> Result<()> {
        // SAFETY: `self.exec` is a valid instantiated graph and `stream` belongs to the same context.
        cu_check(unsafe { cu_sys::cuGraphLaunch(self.exec, stream.cu_stream()) })
    }
}

impl Drop for CuGraphExec {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            // SAFETY: created once by `cuGraphInstantiateWithFlags` and destroyed once.
            let _ = unsafe { cu_sys::cuGraphExecDestroy(self.exec) };
            self.exec = ptr::null_mut();
        }
    }
}

/// Persistent auxiliary non-blocking stream and cuBLASLt handle for multi-branch M=1 decode.
pub(crate) struct AuxBranch {
    pub(crate) stream: Arc<CudaStream>,
    pub(crate) bf: Bf16Gemm,
    fork_ev: CuEvent,
    join_ev: CuEvent,
}

impl AuxBranch {
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        let stream = ctx.new_stream()?;
        let bf = Bf16Gemm::new(stream.clone())?;
        let fork_ev = CuEvent::new(ctx)?;
        let join_ev = CuEvent::new(ctx)?;
        Ok(Self {
            stream,
            bf,
            fork_ev,
            join_ev,
        })
    }

    pub(crate) fn fork(&self, main: &CudaStream) -> Result<()> {
        self.fork_ev.record(main)?;
        self.fork_ev.wait_on(&self.stream)
    }

    pub(crate) fn join(&self, main: &CudaStream) -> Result<()> {
        self.join_ev.record(&self.stream)?;
        self.join_ev.wait_on(main)
    }
}
