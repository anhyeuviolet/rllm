//! Stream-ordered, aligned suballocation from the three non-weight device
//! regions in placement A. A scratch handle retains the backing placement.
//! Only standalone operator fixtures without a placement allocate device memory.
use crate::{Result, RuntimeError, kv::SessionPages, weights::Weights};
use cudarc::driver::{
    CudaSlice, CudaStream, DevicePtr, DeviceRepr, DeviceSlice, LaunchArgs, PushKernelArg,
    SyncOnDrop, ValidAsZeroBits,
};
use std::{
    cell::{Cell, RefCell},
    ops::Deref,
    rc::{Rc, Weak},
    sync::Arc,
};

const REGIONS: [&str; 3] = ["workspace", "state.recurrent", "cache.kv"];
const ALIGN: usize = 256;
#[derive(Default)]
struct FreeList {
    free: Vec<(usize, usize)>,
    peak: usize,
}
impl FreeList {
    fn reserve(&mut self, bytes: usize) -> Option<usize> {
        let i = self.free.iter().position(|&(_, n)| n >= bytes)?;
        let (at, len) = self.free[i];
        if len == bytes {
            self.free.remove(i);
        } else {
            self.free[i] = (at + bytes, len - bytes);
        }
        self.peak = self.peak.max(at + bytes);
        Some(at)
    }
    fn release(&mut self, at: usize, n: usize) {
        let i = self.free.partition_point(|&(s, _)| s < at);
        self.free.insert(i, (at, n));
        for j in [i + 1, i] {
            if j == 0 || j >= self.free.len() {
                continue;
            }
            let (start, len) = self.free[j - 1];
            if start + len == self.free[j].0 {
                let (_, extra) = self.free.remove(j);
                self.free[j - 1].1 += extra;
            }
        }
    }
}

struct Arena {
    pool: Weights,
    regions: [RefCell<FreeList>; 3],
}

thread_local! {
    static ACTIVE: RefCell<Option<Rc<Arena>>> = const {RefCell::new(None)};
    static ARENAS: RefCell<Vec<Weak<Arena>>> = const {RefCell::new(Vec::new())};
    static ALLOCS: Cell<u64> = const {Cell::new(0)};
}

/// Count actual device allocation calls by the scratch path, not suballocations.
pub fn allocation_count() -> u64 {
    ALLOCS.get()
}

#[derive(Clone)]
pub struct Workspace(Rc<Arena>);
#[must_use]
pub struct Guard(Option<Rc<Arena>>);
impl Drop for Guard {
    fn drop(&mut self) {
        ACTIVE.set(self.0.take());
    }
}

impl Workspace {
    pub fn new(pool: &Weights) -> Result<Self> {
        ARENAS.with_borrow_mut(|arenas| {
            arenas.retain(|a| a.strong_count() > 0);
            for a in arenas.iter().filter_map(Weak::upgrade) {
                if std::ptr::eq(a.pool.loaded(), pool.loaded()) {
                    return Ok(Self(a));
                }
            }
            let arena = Rc::new(Arena {
                pool: pool.clone(),
                regions: Default::default(),
            });
            for (name, region) in REGIONS.iter().zip(&arena.regions) {
                let size = pool
                    .loaded()
                    .tensors
                    .get(*name)
                    .ok_or_else(|| RuntimeError::Invalid(format!("missing {name}")))?
                    .size_bytes();
                region.borrow_mut().free.push((0, size as usize));
            }
            arenas.push(Rc::downgrade(&arena));
            Ok(Self(arena))
        })
    }
    /// Activate the workspace for synchronous operator calls on this thread.
    pub fn enter(&self) -> Guard {
        Guard(ACTIVE.replace(Some(self.0.clone())))
    }
    /// High-water offsets in workspace, recurrent state and KV, respectively.
    pub fn peak_bytes(&self) -> [usize; 3] {
        self.0.regions.each_ref().map(|r| r.borrow().peak)
    }
}

/// Allocations on this thread come from the device until the guard is dropped, for a replay that
/// needs more than its workspace was planned for.
pub(crate) fn outside() -> Guard {
    Guard(ACTIVE.take())
}

struct Lease {
    arena: Rc<Arena>,
    region: usize,
    offset: usize,
    bytes: usize,
}
impl Drop for Lease {
    fn drop(&mut self) {
        self.arena.regions[self.region]
            .borrow_mut()
            .release(self.offset, self.bytes);
    }
}

/// A temporary operator output or cache. Do not implement DerefMut: callers
/// must not be able to move a pool-backed CudaSlice out of this handle.
pub struct Scratch<T> {
    data: Option<CudaSlice<T>>,
    owner: Owner,
}
/// What keeps the memory of a [`Scratch`] alive.
enum Owner {
    /// The slice itself, which frees it.
    Slice,
    Arena(#[allow(dead_code)] Lease),
    Pages(#[allow(dead_code)] Rc<SessionPages>),
}
impl<T> Drop for Scratch<T> {
    fn drop(&mut self) {
        if !matches!(self.owner, Owner::Slice) {
            // Detach the cudarc handle without freeing a subrange of the slab.
            self.data.take().unwrap().leak();
        }
    }
}
impl<T> From<CudaSlice<T>> for Scratch<T> {
    fn from(data: CudaSlice<T>) -> Self {
        Self {
            data: Some(data),
            owner: Owner::Slice,
        }
    }
}
impl<T> Deref for Scratch<T> {
    type Target = CudaSlice<T>;
    fn deref(&self) -> &Self::Target {
        self.data.as_ref().unwrap()
    }
}
impl<T> Scratch<T> {
    pub(crate) fn write(&mut self) -> &mut CudaSlice<T> {
        self.data.as_mut().unwrap()
    }
}
impl<T> DeviceSlice<T> for Scratch<T> {
    fn len(&self) -> usize {
        self.deref().len()
    }
    fn stream(&self) -> &Arc<CudaStream> {
        self.deref().stream()
    }
}
impl<T> DevicePtr<T> for Scratch<T> {
    fn device_ptr<'a>(&'a self, stream: &'a CudaStream) -> (u64, SyncOnDrop<'a>) {
        self.deref().device_ptr(stream)
    }
}
// SAFETY: forward the same typed reference with the original borrow lifetime.
unsafe impl<'a, 'b: 'a, T> PushKernelArg<&'b Scratch<T>> for LaunchArgs<'a> {
    fn arg(&mut self, v: &'b Scratch<T>) -> &mut Self {
        self.arg(v.deref())
    }
}
// SAFETY: as above, retaining the exclusive borrow while launching.
unsafe impl<'a, 'b: 'a, T> PushKernelArg<&'b mut Scratch<T>> for LaunchArgs<'a> {
    fn arg(&mut self, v: &'b mut Scratch<T>) -> &mut Self {
        self.arg(v.write())
    }
}

fn allocate<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    len: usize,
    region: usize,
    zero: bool,
) -> Result<Scratch<T>> {
    let Some(arena) = ACTIVE.with_borrow(Clone::clone) else {
        ALLOCS.set(ALLOCS.get() + 1);
        if zero {
            return Ok(stream.alloc_zeros(len)?.into());
        }
        // SAFETY: callers using `uninit` overwrite every element before reading.
        let slice = unsafe { stream.alloc::<T>(len)? };
        return Ok(slice.into());
    };
    if !Arc::ptr_eq(arena.pool.stream(), stream) {
        return Err(RuntimeError::Invalid("workspace stream mismatch".into()));
    }
    let bytes = len
        .checked_mul(size_of::<T>())
        .and_then(|n| n.max(1).checked_next_multiple_of(ALIGN))
        .ok_or_else(|| RuntimeError::Invalid("scratch size overflow".into()))?;
    let name = REGIONS[region];
    let offset = arena.regions[region]
        .borrow_mut()
        .reserve(bytes)
        .ok_or_else(|| {
            RuntimeError::Invalid(format!("{name} exhausted requesting {bytes} bytes"))
        })?;
    let lease = Lease {
        arena,
        region,
        offset,
        bytes,
    };
    let ptr = lease
        .arena
        .pool
        .region_ptr(name, offset as u64, bytes as u64)?;
    // SAFETY: this exclusive, aligned range is contiguous and retained by
    // the lease. Subsequent reuses on the same stream follow prior kernels.
    let slice = unsafe { stream.upgrade_device_ptr::<T>(ptr, len) };
    let mut data = Scratch {
        data: Some(slice),
        owner: Owner::Arena(lease),
    };
    if zero && len != 0 {
        stream.memset_zeros(data.write())?;
    }
    Ok(data)
}

pub(crate) fn uninit<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    len: usize,
) -> Result<Scratch<T>> {
    allocate(stream, len, 0, false)
}
pub(crate) fn zeros<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    len: usize,
) -> Result<Scratch<T>> {
    allocate(stream, len, 0, true)
}
pub(crate) fn state<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    len: usize,
) -> Result<Scratch<T>> {
    allocate(stream, len, 1, true)
}
pub(crate) fn kv<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    len: usize,
) -> Result<Scratch<T>> {
    allocate(stream, len, 2, true)
}
/// View of one KV array of a session. Only the pages mapped so far may be used.
///
/// # Safety
/// `ptr` must start an array of `len` elements inside the slot of `pages`, with no other view.
pub(crate) unsafe fn mapped<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    ptr: u64,
    len: usize,
    pages: &Rc<SessionPages>,
) -> Scratch<T> {
    Scratch {
        // SAFETY: the caller's promise. `Scratch` never frees a slice it does not own.
        data: Some(unsafe { stream.upgrade_device_ptr(ptr, len) }),
        owner: Owner::Pages(pages.clone()),
    }
}
pub(crate) fn upload<T: DeviceRepr + ValidAsZeroBits>(
    stream: &Arc<CudaStream>,
    host: &[T],
) -> Result<Scratch<T>> {
    let mut buf = uninit(stream, host.len())?;
    stream.memcpy_htod(host, buf.write())?;
    Ok(buf)
}

/// Begin the optional Linux acceptance probe. The shared library is loaded
/// only by the GPU test harness, keeping CUPTI out of normal runtime builds.
pub fn start_count() -> Result<()> {
    probe(c"rllm_alloc_start").map(|_| ())
}

/// Stop counting driver allocations. Fail closed if callbacks were inactive.
pub fn stop_count() -> Result<u64> {
    probe(c"rllm_alloc_stop")
}

#[cfg(target_os = "linux")]
fn probe(symbol: &std::ffi::CStr) -> Result<u64> {
    use std::ffi::{c_char, c_int, c_void};
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }
    // SAFETY: Linux RTLD_DEFAULT is null. Both symbols come from count-alloc.c
    // in the preloaded harness and have signature int(void).
    let ptr = unsafe { dlsym(std::ptr::null_mut(), symbol.as_ptr()) };
    if ptr.is_null() {
        return Err(RuntimeError::Invalid(
            "missing LD_PRELOAD=count-alloc.so".into(),
        ));
    }
    let counter =
        unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> c_int>(ptr) };
    // SAFETY: serialize setup and teardown of the probe's process-wide subscriber.
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = LOCK
        .lock()
        .map_err(|_| RuntimeError::Invalid("CUPTI probe lock poisoned".into()))?;
    let rc = unsafe { counter() };
    u64::try_from(rc).map_err(|_| RuntimeError::Invalid(format!("CUPTI {symbol:?} failed")))
}

#[cfg(not(target_os = "linux"))]
fn probe(_: &std::ffi::CStr) -> Result<u64> {
    Err(RuntimeError::Invalid(
        "CUPTI allocation probe requires Linux".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn arena_reuses_holes_and_rejoins_both_neighbors() {
        let mut a = FreeList {
            free: vec![(0, 1024)],
            peak: 0,
        };
        for i in 0..4 {
            assert_eq!(a.reserve(256), Some(i * 256));
        }
        assert_eq!(a.reserve(256), None);
        a.release(0, 256);
        a.release(512, 256);
        assert_eq!(a.reserve(512), None);
        a.release(256, 256);
        assert_eq!(a.reserve(768), Some(0));
        a.release(768, 256);
        a.release(0, 768);
        assert_eq!(a.free, [(0, 1024)]);
        assert_eq!(a.peak, 1024);
    }
}
