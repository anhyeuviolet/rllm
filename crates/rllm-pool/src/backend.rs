//! Physical allocation backend trait and deterministic mock backend for offline planning/tests.

use std::fmt;

use crate::tier::{TierDescriptor, TierId};

/// Errors produced by `rllm-pool` allocation, backend binding, or tensor planning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PoolError {
    UnknownTier(TierId),
    PageSizeMismatch {
        tier: TierId,
        expected: u64,
        requested: u64,
    },
    OutOfMemory {
        requested_pages: usize,
        allocated_pages: usize,
        page_bytes: u64,
    },
    InvalidPageFree {
        tier: TierId,
        page_index: u32,
    },
    InvalidShardingConfig(String),
    BackendFailure(String),
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownTier(id) => write!(f, "unknown memory tier: {id}"),
            Self::PageSizeMismatch {
                tier,
                expected,
                requested,
            } => write!(
                f,
                "page size mismatch on {tier}: pool uses {expected} B pages, requested {requested} B"
            ),
            Self::OutOfMemory {
                requested_pages,
                allocated_pages,
                page_bytes,
            } => write!(
                f,
                "out of pooled memory across candidate tiers: needed {requested_pages} pages ({} MiB), only {allocated_pages} available",
                (*requested_pages as u128 * u128::from(*page_bytes)) / (1024 * 1024)
            ),
            Self::InvalidPageFree { tier, page_index } => {
                write!(
                    f,
                    "stale, duplicate, foreign or invalid page {page_index} on {tier}"
                )
            }
            Self::InvalidShardingConfig(msg) => write!(f, "invalid sharding config: {msg}"),
            Self::BackendFailure(msg) => write!(f, "hardware backend failure: {msg}"),
        }
    }
}

impl std::error::Error for PoolError {}

/// Opaque handle to a contiguous backing slab allocated on a physical device or pinned DRAM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TierSlabHandle {
    pub tier_id: TierId,
    pub base_device_ptr: u64,
    pub size_bytes: u64,
}

/// Trait decoupling page-table & placement logic from raw CUDA Driver API calls.
pub trait PoolBackend {
    /// Reserves a contiguous physical slab for `tier` of `slab_bytes`.
    fn allocate_tier_slab(
        &mut self,
        tier: &TierDescriptor,
        slab_bytes: u64,
    ) -> Result<TierSlabHandle, PoolError>;

    /// Resolves the GPU-visible virtual address (`CUdeviceptr` or UVA pointer) of a byte offset.
    fn resolve_device_ptr(
        &self,
        slab: &TierSlabHandle,
        offset_bytes: u64,
    ) -> Result<u64, PoolError> {
        if offset_bytes >= slab.size_bytes {
            return Err(PoolError::BackendFailure(format!(
                "offset {offset_bytes} exceeds slab size {}",
                slab.size_bytes
            )));
        }
        slab.base_device_ptr
            .checked_add(offset_bytes)
            .ok_or_else(|| PoolError::BackendFailure("slab address overflow".into()))
    }

    /// Releases a previously allocated physical slab.
    fn free_tier_slab(&mut self, slab: TierSlabHandle) -> Result<(), PoolError>;
}

/// Deterministic zero-hardware backend assigning distinct synthetic 64-bit UVA prefixes per tier.
#[derive(Debug, Default)]
pub struct MockPoolBackend {
    active_slabs: Vec<TierSlabHandle>,
}

impl MockPoolBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn active_slab_count(&self) -> usize {
        self.active_slabs.len()
    }
}

impl PoolBackend for MockPoolBackend {
    fn allocate_tier_slab(
        &mut self,
        tier: &TierDescriptor,
        slab_bytes: u64,
    ) -> Result<TierSlabHandle, PoolError> {
        // Assign synthetic non-overlapping 48-bit UVA regions per tier:
        // Tier 0 -> 0x1000_0000_0000, Tier 1 -> 0x2000_0000_0000, Tier 2 -> 0x3000_0000_0000
        let prefix = (u64::from(tier.id.0) + 1) << 44;
        let handle = TierSlabHandle {
            tier_id: tier.id,
            base_device_ptr: prefix,
            size_bytes: slab_bytes,
        };
        self.active_slabs.push(handle);
        Ok(handle)
    }

    fn free_tier_slab(&mut self, slab: TierSlabHandle) -> Result<(), PoolError> {
        if let Some(pos) = self.active_slabs.iter().position(|s| *s == slab) {
            self.active_slabs.swap_remove(pos);
            Ok(())
        } else {
            Err(PoolError::BackendFailure(format!(
                "attempted to free untracked slab on {}",
                slab.tier_id
            )))
        }
    }
}
