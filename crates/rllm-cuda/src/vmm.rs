//! CUDA virtual memory behind [`rllm_pool::KvPool`]: one address range per slot, 2 MiB pages.
//!
//! Measured by `examples/vmm_probe.rs`: a page must be a handle of its own, mapping neither
//! waits for running kernels nor slows them, and a page keeps its bytes when it is reused.

use std::ffi::c_int;
use std::sync::Arc;

use cudarc::driver::{CudaContext, DriverError, sys};
use rllm_pool::{PageMapper, PoolError};

fn check(what: &str, code: sys::CUresult) -> Result<(), PoolError> {
    code.result()
        .map_err(|e: DriverError| PoolError::BackendFailure(format!("{what} failed: {e}")))
}

fn bind(ctx: &CudaContext) -> Result<(), PoolError> {
    crate::context::bind(ctx).map_err(|e| PoolError::BackendFailure(e.to_string()))
}

// Every binding of cudarc defines `CUmemLocation_st` as `repr(C)`: `type_`, a 32-bit enum, then a
// C `int` that holds the id. Up to CUDA 13.1 the `int` is the field `id`; from 13.2 on it is `id`,
// the first member of a union `__bindgen_anon_1`. So the id lies at the offset of the second
// field whatever its name, and the struct is two 32-bit words in every binding.
const ID_OFFSET: usize = size_of::<sys::CUmemLocationType>().next_multiple_of(align_of::<c_int>());
const _: () = assert!(ID_OFFSET == 4 && size_of::<sys::CUmemLocation>() == 8);

/// Places memory on card `ordinal`, writing the id where every binding keeps it.
fn on_device(location: &mut sys::CUmemLocation, ordinal: c_int) {
    location.type_ = sys::CUmemLocationType_enum::CU_MEM_LOCATION_TYPE_DEVICE;
    // SAFETY: by the layout above, the `int` of the id lies at `ID_OFFSET`, inside the struct and
    // aligned for an `int`.
    unsafe {
        let at = std::ptr::from_mut(location).cast::<u8>().add(ID_OFFSET);
        at.cast::<c_int>().write(ordinal);
    }
}

/// The type of a location as the driver wrote it, and its id, read where `on_device` writes it.
fn read_location(location: &sys::CUmemLocation) -> (u32, c_int) {
    let at = std::ptr::from_ref(location).cast::<u8>();
    // SAFETY: by the layout above, two 32-bit words. The type is read as a number: the driver may
    // write one that the enum of this binding does not name.
    unsafe {
        (
            at.cast::<u32>().read(),
            at.add(ID_OFFSET).cast::<c_int>().read(),
        )
    }
}

fn ordinal_of(ctx: &CudaContext) -> Result<c_int, PoolError> {
    c_int::try_from(ctx.ordinal())
        .map_err(|_| PoolError::BackendFailure(format!("no card {}", ctx.ordinal())))
}

fn properties(ordinal: c_int) -> sys::CUmemAllocationProp {
    // SAFETY: a plain C struct of integers and one nullable pointer; zero is its default.
    let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = sys::CUmemAllocationType_enum::CU_MEM_ALLOCATION_TYPE_PINNED;
    on_device(&mut prop.location, ordinal);
    prop
}

/// One physical page, returned to the driver on drop.
pub struct VmmPage {
    ctx: Arc<CudaContext>,
    handle: sys::CUmemGenericAllocationHandle,
}

impl VmmPage {
    /// The card that the driver placed the page on, read back from the page itself.
    pub fn placed_on(&self) -> Result<usize, PoolError> {
        bind(&self.ctx)?;
        // SAFETY: zero is the default of this plain C struct.
        let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        // SAFETY: a live handle and a valid output.
        check("cuMemGetAllocationPropertiesFromHandle", unsafe {
            sys::cuMemGetAllocationPropertiesFromHandle(&mut prop, self.handle)
        })?;
        let device = sys::CUmemLocationType_enum::CU_MEM_LOCATION_TYPE_DEVICE as u32;
        match read_location(&prop.location) {
            (kind, id) if kind == device => usize::try_from(id)
                .map_err(|_| PoolError::BackendFailure(format!("a page on card {id}"))),
            (kind, _) => Err(PoolError::BackendFailure(format!(
                "a page in a location of type {kind}, not on a card"
            ))),
        }
    }
}

impl Drop for VmmPage {
    fn drop(&mut self) {
        self.ctx.record_err(crate::context::bind(&self.ctx));
        // SAFETY: the handle was created once and is released once. A range it is still mapped
        // to keeps the memory alive.
        let code = unsafe { sys::cuMemRelease(self.handle) };
        self.ctx.record_err(code.result());
    }
}

/// `slots` ranges of `span` bytes each, reserved once and kept for the life of the pool, so a
/// session that takes a slot over sees the same addresses as the one before it.
pub struct VmmMapper {
    ctx: Arc<CudaContext>,
    /// The card of `ctx`, where the pages lie and which may read and write them.
    ordinal: c_int,
    base: u64,
    span: u64,
    slots: usize,
    page_bytes: u64,
}

impl VmmMapper {
    /// Reserves the addresses and creates `pages` pages on the card of `ctx`.
    pub fn new(
        ctx: &Arc<CudaContext>,
        slots: usize,
        span: u64,
        page_bytes: u64,
        pages: usize,
    ) -> Result<(Self, Vec<VmmPage>), PoolError> {
        let invalid = |what: String| Err(PoolError::BackendFailure(what));
        let ordinal = ordinal_of(ctx)?;
        bind(ctx)?;
        let mut granularity = 0;
        // SAFETY: valid output and properties.
        check("cuMemGetAllocationGranularity", unsafe {
            sys::cuMemGetAllocationGranularity(
                &mut granularity,
                &properties(ordinal),
                sys::CUmemAllocationGranularity_flags_enum::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        })?;
        if granularity == 0 || !page_bytes.is_multiple_of(granularity as u64) {
            return invalid(format!(
                "a page of {page_bytes} bytes does not fit the granularity {granularity}"
            ));
        }
        let bytes = span
            .checked_mul(slots as u64)
            .filter(|&n| n > 0 && span.is_multiple_of(page_bytes));
        let Some(bytes) = bytes else {
            return invalid(format!("cannot reserve {slots} slots of {span} bytes"));
        };
        let mut base = 0;
        // SAFETY: valid output. The driver picks the address.
        check("cuMemAddressReserve", unsafe {
            sys::cuMemAddressReserve(&mut base, bytes as usize, page_bytes as usize, 0, 0)
        })?;
        let mapper = Self {
            ctx: ctx.clone(),
            ordinal,
            base,
            span,
            slots,
            page_bytes,
        };
        let mut created = Vec::with_capacity(pages);
        for i in 0..pages {
            let mut handle = 0;
            // SAFETY: valid output and properties; the size was checked above.
            let prop = properties(ordinal);
            let code = unsafe { sys::cuMemCreate(&mut handle, page_bytes as usize, &prop, 0) };
            check(&format!("cuMemCreate for KV page {i} of {pages}"), code)?;
            created.push(VmmPage {
                ctx: ctx.clone(),
                handle,
            });
        }
        Ok((mapper, created))
    }

    /// Device address of a byte of a slot.
    pub fn address(&self, slot: usize, offset: u64) -> u64 {
        debug_assert!(slot < self.slots && offset < self.span);
        self.base + slot as u64 * self.span + offset
    }

    fn range(&self, slot: usize, offset: u64, bytes: u64) -> Result<u64, PoolError> {
        if slot >= self.slots || offset.checked_add(bytes).is_none_or(|end| end > self.span) {
            return Err(PoolError::BackendFailure(format!(
                "KV range {offset}+{bytes} is outside slot {slot}"
            )));
        }
        bind(&self.ctx)?;
        Ok(self.address(slot, offset))
    }
}

impl PageMapper for VmmMapper {
    type Page = VmmPage;

    fn map(&mut self, slot: usize, offset: u64, page: &VmmPage) -> Result<(), PoolError> {
        let at = self.range(slot, offset, self.page_bytes)?;
        let bytes = self.page_bytes as usize;
        // SAFETY: `at` lies in the reservation, and the driver rejects a range already mapped.
        check("cuMemMap", unsafe {
            sys::cuMemMap(at, bytes, 0, page.handle, 0)
        })?;
        // SAFETY: zero is the default of this plain C struct.
        let mut access: sys::CUmemAccessDesc = unsafe { std::mem::zeroed() };
        on_device(&mut access.location, self.ordinal);
        access.flags = sys::CUmemAccess_flags_enum::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        // SAFETY: the range was mapped above.
        let granted = check("cuMemSetAccess", unsafe {
            sys::cuMemSetAccess(at, bytes, &access, 1)
        });
        if granted.is_err() {
            // SAFETY: mapped above and never handed out. The first error is the one to report.
            let _ = unsafe { sys::cuMemUnmap(at, bytes) };
        }
        granted
    }

    fn unmap(&mut self, slot: usize, offset: u64, bytes: u64) -> Result<(), PoolError> {
        let at = self.range(slot, offset, bytes)?;
        // SAFETY: the pool passes whole mapped pages that no kernel uses any more.
        check("cuMemUnmap", unsafe { sys::cuMemUnmap(at, bytes as usize) })
    }
}

impl Drop for VmmMapper {
    fn drop(&mut self) {
        self.ctx.record_err(crate::context::bind(&self.ctx));
        // SAFETY: reserved once in `new`, freed once. The driver refuses while a page is mapped.
        let code = unsafe { sys::cuMemAddressFree(self.base, self.span as usize * self.slots) };
        self.ctx.record_err(code.result());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The id lands in the field `id` of the binding of this build (CUDA 13.0; a binding from 13.2
    /// on names it otherwise and this test stops compiling, which is the point).
    #[test]
    fn the_id_of_the_card_lands_in_the_field_id() {
        for ordinal in [0, 1, 3, 0x7fff_fffe] {
            // SAFETY: zero is the default of this plain C struct.
            let mut location: sys::CUmemLocation = unsafe { std::mem::zeroed() };
            location.id = -1;
            on_device(&mut location, ordinal);
            assert_eq!(location.id, ordinal);
            let device = sys::CUmemLocationType_enum::CU_MEM_LOCATION_TYPE_DEVICE;
            assert_eq!(location.type_, device);
            assert_eq!(read_location(&location), (device as u32, ordinal));
        }
        // The other way round: what the binding writes by name, the reader finds.
        // SAFETY: as above.
        let mut location: sys::CUmemLocation = unsafe { std::mem::zeroed() };
        location.id = 5;
        assert_eq!(read_location(&location), (0, 5));
    }
}
