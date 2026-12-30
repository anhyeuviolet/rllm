//! Zero-Copy UVA Mapped Pinned Memory (`CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE`)
//! and cache-line-isolated inter-GPU ring buffer layout.

use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::{CudaContext, DriverError, result as cuda_result, sys};

use crate::allocation::Allocation;
use crate::device::CudaError;

/// Portable, page-locked host memory mapped simultaneously into the Unified Virtual Address (UVA)
/// space of every CUDA GPU on the PCIe Root Complex.
///
/// Code submitting work through the raw pointers must synchronize all GPU
/// accesses before host access, reuse or drop. Volatile reads do not synchronize.
pub struct MappedPinnedBuffer {
    allocation: Allocation<*mut c_void>,
    len_bytes: usize,
}

// SAFETY: The allocation is portable. Its owner retains and binds the context on drop.
unsafe impl Send for MappedPinnedBuffer {}
// SAFETY: Safe shared methods only read. Writes through raw host or device
// pointers require external synchronization by the unsafe caller.
unsafe impl Sync for MappedPinnedBuffer {}

fn aligned_buffer_len(len: usize) -> Option<usize> {
    let align = ZeroCopyRingOffsets::SECTOR_ALIGN;
    len.max(align)
        .checked_next_multiple_of(align)
        .filter(|&n| n <= isize::MAX as usize)
}

fn word_ptr(base: *const u8, len: usize, offset: usize) -> Option<*const u32> {
    if offset.checked_add(size_of::<u32>())? > len {
        return None;
    }
    let ptr = base.wrapping_add(offset).cast::<u32>();
    ptr.is_aligned().then_some(ptr)
}

impl MappedPinnedBuffer {
    /// Allocates `len_bytes` (rounded up to a 128-byte GPU sector boundary) of zero-initialized,
    /// device-mapped portable pinned memory.
    pub fn alloc_zeroed(ctx: &Arc<CudaContext>, len_bytes: usize) -> Result<Self, CudaError> {
        let aligned_len = aligned_buffer_len(len_bytes)
            .ok_or(CudaError::InvalidBufferLayout("pinned buffer is too large"))?;
        crate::context::bind(ctx)?;
        let flags = sys::CU_MEMHOSTALLOC_PORTABLE | sys::CU_MEMHOSTALLOC_DEVICEMAP;
        // SAFETY: The context is bound and the driver allocation is immediately
        // paired with cuMemFreeHost. No uninitialized memory escapes.
        let raw_ptr = unsafe { cuda_result::malloc_host(aligned_len, flags)? };
        if raw_ptr.is_null() {
            return Err(CudaError::InvalidBufferLayout(
                "cuMemHostAlloc returned null",
            ));
        }
        let mut buffer = Self {
            allocation: unsafe { Allocation::new(ctx.clone(), raw_ptr, cuda_result::free_host) },
            len_bytes: aligned_len,
        };
        if raw_ptr.addr() % ZeroCopyRingOffsets::SECTOR_ALIGN != 0 {
            return Err(CudaError::InvalidBufferLayout(
                "unaligned pinned allocation",
            ));
        }
        buffer.clear();
        Ok(buffer)
    }

    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    pub fn host_ptr(&self) -> *mut u8 {
        self.allocation.ptr().cast()
    }

    pub(crate) fn release(&mut self) -> Result<(), DriverError> {
        self.allocation.release()
    }

    /// Queries the UVA `CUdeviceptr` visible to kernels executing inside `ctx`.
    pub fn device_ptr_for(&self, ctx: &Arc<CudaContext>) -> Result<u64, CudaError> {
        crate::context::bind(ctx)?;
        let mut dptr: sys::CUdeviceptr = 0;
        unsafe {
            sys::cuMemHostGetDevicePointer_v2(&mut dptr, self.allocation.ptr(), 0).result()?;
        }
        Ok(dptr)
    }

    /// Zeroes the entire mapped buffer from the host before starting a new benchmark run.
    pub fn clear(&mut self) {
        // SAFETY: The entire allocation is writable and exclusively borrowed.
        unsafe {
            std::ptr::write_bytes(self.host_ptr(), 0, self.len_bytes);
        }
    }

    /// Returns `None` if the word is misaligned or outside the buffer.
    pub fn try_read_u32_volatile(&self, byte_offset: usize) -> Option<u32> {
        let ptr = word_ptr(self.host_ptr(), self.len_bytes, byte_offset)?;
        // SAFETY: word_ptr checked alignment and the complete four-byte span.
        Some(unsafe { std::ptr::read_volatile(ptr) })
    }

    /// Reads a `u32` word at `byte_offset` using volatile semantics from the host.
    ///
    /// # Panics
    /// Panics on a misaligned or out-of-bounds offset.
    pub fn read_u32_volatile(&self, byte_offset: usize) -> u32 {
        self.try_read_u32_volatile(byte_offset)
            .expect("misaligned or out-of-bounds u32 offset")
    }
}

/// Independent single-writer watchdog status words for master (`GPU 0`) and worker (`GPU 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WatchdogStatus {
    pub master: u32,
    pub worker: u32,
}

impl WatchdogStatus {
    pub const fn is_ok(self) -> bool {
        self.master == 0 && self.worker == 0
    }
}

/// 128-byte-sector-aligned byte offsets inside a [`ZeroCopyRingChannel`].
///
/// Keeping sequence counters, acknowledgments, per-side watchdog statuses, and payload buffers on
/// distinct 128-byte boundaries prevents PCIe cache-line thrashing and prevents one writer's
/// timeout from overwriting the other side's first-fault status.
#[derive(Debug, Clone, Copy)]
pub struct ZeroCopyRingOffsets {
    /// `u32` sequence published by GPU 0 after writing `req_payload`.
    pub seq_offset: usize,
    /// `u32` acknowledgment published by GPU 1 after writing `resp_payload`.
    pub ack_offset: usize,
    /// `u32` status written solely by GPU 0 master (`0 = OK`, `1 = GPU0_TIMEOUT`).
    pub master_status_offset: usize,
    /// `u32` status written solely by GPU 1 worker (`0 = OK`, `2 = GPU1_TIMEOUT`).
    pub worker_status_offset: usize,
    /// Request payload region (`GPU 0 -> GPU 1`).
    pub req_payload_offset: usize,
    pub req_payload_bytes: usize,
    /// Response payload region (`GPU 1 -> GPU 0`).
    pub resp_payload_offset: usize,
    pub resp_payload_bytes: usize,
    pub total_bytes: usize,
}

impl ZeroCopyRingOffsets {
    pub const SECTOR_ALIGN: usize = 128;

    /// # Panics
    /// Panics if the resulting layout exceeds the maximum allocation size.
    pub const fn new(req_payload_bytes: usize, resp_payload_bytes: usize) -> Self {
        Self::try_new(req_payload_bytes, resp_payload_bytes).expect("ring layout too large")
    }

    /// Accounts for sector padding and headers without wrapping on large requests.
    pub const fn try_new(req_payload_bytes: usize, resp_payload_bytes: usize) -> Option<Self> {
        let seq_offset = 0;
        let ack_offset = 128;
        let master_status_offset = 256;
        let worker_status_offset = 384;
        let req_payload_offset = 512usize;
        let Some(aligned_req) = req_payload_bytes.checked_next_multiple_of(Self::SECTOR_ALIGN)
        else {
            return None;
        };
        let Some(resp_payload_offset) = req_payload_offset.checked_add(aligned_req) else {
            return None;
        };
        let Some(aligned_resp) = resp_payload_bytes.checked_next_multiple_of(Self::SECTOR_ALIGN)
        else {
            return None;
        };
        let Some(total_bytes) = resp_payload_offset.checked_add(aligned_resp) else {
            return None;
        };
        if total_bytes > isize::MAX as usize {
            return None;
        }

        Some(Self {
            seq_offset,
            ack_offset,
            master_status_offset,
            worker_status_offset,
            req_payload_offset,
            req_payload_bytes,
            resp_payload_offset,
            resp_payload_bytes,
            total_bytes,
        })
    }
}

/// Dual-GPU Zero-Copy UVA IPC channel backed by a [`MappedPinnedBuffer`].
pub struct ZeroCopyRingChannel {
    pub buffer: MappedPinnedBuffer,
    pub offsets: ZeroCopyRingOffsets,
    pub gpu0_base_ptr: u64,
    pub gpu1_base_ptr: u64,
}

impl ZeroCopyRingChannel {
    pub fn new(
        ctx0: &Arc<CudaContext>,
        ctx1: &Arc<CudaContext>,
        req_payload_bytes: usize,
        resp_payload_bytes: usize,
    ) -> Result<Self, CudaError> {
        let offsets = ZeroCopyRingOffsets::try_new(req_payload_bytes, resp_payload_bytes)
            .ok_or(CudaError::InvalidBufferLayout("ring layout too large"))?;
        let buffer = MappedPinnedBuffer::alloc_zeroed(ctx0, offsets.total_bytes)?;
        let gpu0_base_ptr = buffer.device_ptr_for(ctx0)?;
        let gpu1_base_ptr = buffer.device_ptr_for(ctx1)?;

        Ok(Self {
            buffer,
            offsets,
            gpu0_base_ptr,
            gpu1_base_ptr,
        })
    }

    pub fn reset(&mut self) {
        self.buffer.clear();
    }

    pub fn master_watchdog_status(&self) -> u32 {
        self.buffer
            .read_u32_volatile(self.offsets.master_status_offset)
    }

    pub fn worker_watchdog_status(&self) -> u32 {
        self.buffer
            .read_u32_volatile(self.offsets.worker_status_offset)
    }

    pub fn watchdog_status(&self) -> WatchdogStatus {
        WatchdogStatus {
            master: self.master_watchdog_status(),
            worker: self.worker_watchdog_status(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volatile_word_requires_an_aligned_in_bounds_span() {
        let words = [0u32; 32];
        let base = words.as_ptr().cast::<u8>();
        let len = size_of_val(&words);
        assert_eq!(word_ptr(base, len, 0), Some(words.as_ptr()));
        assert_eq!(word_ptr(base, len, len - 4), Some(words[31..].as_ptr()));
        for bad in [1, len - 3, len, usize::MAX] {
            assert!(word_ptr(base, len, bad).is_none());
        }
        assert!(word_ptr(base.wrapping_add(1), len - 1, 0).is_none());
    }

    #[test]
    fn sectors_are_disjoint_and_padded() {
        let offsets = ZeroCopyRingOffsets::new(129, 1);
        assert_eq!(offsets.req_payload_offset, 512);
        assert_eq!(offsets.resp_payload_offset, 768);
        assert_eq!(offsets.total_bytes, 896);
        assert_eq!(aligned_buffer_len(0), Some(128));
        assert_eq!(aligned_buffer_len(129), Some(256));
    }

    #[test]
    fn layout_rejects_offset_size_and_rounding_overflow() {
        let max = usize::MAX;
        for (req, resp) in [
            (max, 1),
            (1, max),
            (max - 127, 0),
            (128, max - 511),
            (isize::MAX as usize, 0),
        ] {
            assert!(ZeroCopyRingOffsets::try_new(req, resp).is_none());
        }
        assert!(aligned_buffer_len(max).is_none());
        assert!(aligned_buffer_len(isize::MAX as usize).is_none());
    }
}
