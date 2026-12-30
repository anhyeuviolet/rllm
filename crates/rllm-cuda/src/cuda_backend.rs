//! Concrete [`rllm_pool::PoolBackend`] backed by real CUDA VRAM slabs (`cuMemAlloc_v2`) and
//! UVA-mapped pinned host DRAM (`MappedPinnedBuffer`).

use std::collections::{HashMap, hash_map::Entry};
use std::sync::Arc;

use cudarc::driver::{CudaContext, result as cuda_result, sys};
use rllm_pool::{PoolBackend, PoolError, TierDescriptor, TierId, TierKind, TierSlabHandle};

use crate::{allocation::Allocation, pinned_ring::MappedPinnedBuffer};

enum PhysicalAllocation {
    Empty,
    DeviceVram(Allocation<sys::CUdeviceptr>),
    PinnedHost(MappedPinnedBuffer),
}

/// Multi-GPU + Pinned-DRAM physical page backing store for `rllm-pool`.
/// Each tier has one live slab. Callers must finish using its device pointers
/// before freeing the slab or dropping the backend.
pub struct CudaPoolBackend {
    contexts: HashMap<usize, Arc<CudaContext>>,
    primary_ctx: Arc<CudaContext>,
    allocations: HashMap<TierId, (TierSlabHandle, PhysicalAllocation)>,
}

impl CudaPoolBackend {
    pub fn new(
        primary_ordinal: usize,
        contexts: HashMap<usize, Arc<CudaContext>>,
    ) -> Result<Self, PoolError> {
        for (&ordinal, ctx) in &contexts {
            if ctx.ordinal() != ordinal {
                return Err(PoolError::BackendFailure(format!(
                    "context for CUDA{} registered as CUDA{ordinal}",
                    ctx.ordinal()
                )));
            }
        }
        let primary_ctx = contexts.get(&primary_ordinal).cloned().ok_or_else(|| {
            PoolError::BackendFailure(format!("missing primary CUDA context {primary_ordinal}"))
        })?;

        Ok(Self {
            contexts,
            primary_ctx,
            allocations: HashMap::new(),
        })
    }
}

impl PoolBackend for CudaPoolBackend {
    fn allocate_tier_slab(
        &mut self,
        tier: &TierDescriptor,
        slab_bytes: u64,
    ) -> Result<TierSlabHandle, PoolError> {
        let Entry::Vacant(entry) = self.allocations.entry(tier.id) else {
            return Err(PoolError::BackendFailure(format!(
                "slab already exists on {}",
                tier.id
            )));
        };
        let len = usize::try_from(slab_bytes)
            .map_err(|_| PoolError::BackendFailure("slab size exceeds address space".into()))?;

        let (base_device_ptr, allocation) = match tier.kind {
            _ if len == 0 => (0, PhysicalAllocation::Empty),
            TierKind::HotPrimaryVram | TierKind::WarmPeerVram => {
                let ord = tier.device_ordinal.ok_or_else(|| {
                    PoolError::BackendFailure(format!(
                        "VRAM tier {} missing device_ordinal",
                        tier.id
                    ))
                })?;
                let ctx = self.contexts.get(&ord).cloned().ok_or_else(|| {
                    PoolError::BackendFailure(format!(
                        "no CudaContext registered for ordinal {ord}"
                    ))
                })?;
                crate::context::bind(&ctx).map_err(|e| PoolError::BackendFailure(e.to_string()))?;

                // SAFETY: The allocation stays raw until initialized by a client.
                // Its sole owner releases it in the same context via cuMemFree.
                let dptr = unsafe { cuda_result::malloc_sync(len) }.map_err(|e| {
                    PoolError::BackendFailure(format!(
                        "cuMemAlloc({slab_bytes} B) on CUDA{ord} failed: {e}"
                    ))
                })?;
                let vram = unsafe { Allocation::new(ctx, dptr, cuda_result::free_sync) };
                (dptr, PhysicalAllocation::DeviceVram(vram))
            }
            TierKind::ColdPinnedDram => {
                let buf =
                    MappedPinnedBuffer::alloc_zeroed(&self.primary_ctx, len).map_err(|e| {
                        PoolError::BackendFailure(format!(
                            "cuMemHostAlloc({slab_bytes} B) failed: {e}"
                        ))
                    })?;
                let base_ptr = buf
                    .device_ptr_for(&self.primary_ctx)
                    .map_err(|e| PoolError::BackendFailure(e.to_string()))?;
                for (&ord, ctx) in &self.contexts {
                    let mapped = buf
                        .device_ptr_for(ctx)
                        .map_err(|e| PoolError::BackendFailure(e.to_string()))?;
                    if mapped != base_ptr {
                        return Err(PoolError::BackendFailure(format!(
                            "pinned slab mapped to {mapped:#x} on CUDA{ord}, expected {base_ptr:#x}"
                        )));
                    }
                }

                (base_ptr, PhysicalAllocation::PinnedHost(buf))
            }
        };
        let slab = TierSlabHandle {
            tier_id: tier.id,
            base_device_ptr,
            size_bytes: slab_bytes,
        };
        entry.insert((slab, allocation));
        Ok(slab)
    }

    fn free_tier_slab(&mut self, slab: TierSlabHandle) -> Result<(), PoolError> {
        let Entry::Occupied(entry) = self.allocations.entry(slab.tier_id) else {
            return Err(PoolError::BackendFailure(format!(
                "untracked slab on {}",
                slab.tier_id
            )));
        };
        if entry.get().0 != slab {
            return Err(PoolError::BackendFailure(format!(
                "mismatched slab on {}",
                slab.tier_id
            )));
        }
        let (_, mut alloc) = entry.remove();
        match &mut alloc {
            PhysicalAllocation::Empty => Ok(()),
            PhysicalAllocation::DeviceVram(vram) => vram.release(),
            PhysicalAllocation::PinnedHost(buffer) => buffer.release(),
        }
        .map_err(|e| PoolError::BackendFailure(format!("free on {} failed: {e}", slab.tier_id)))
    }
}
