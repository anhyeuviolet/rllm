//! Fixed-size page geometry, residency metadata, and GPU-facing page table ABI.

use crate::tier::{TierId, TierKind};

/// Supported fixed page granularities in `rllm-pool`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PageSize {
    /// 2 MiB page: matches Linux THP and CUDA VMM granularity (ideal for KV blocks & fine MoE
    /// slices).
    Small2MiB,
    /// 16 MiB page: compact page tables for multi-tens-of-GiB static weight & Engram tables.
    Large16MiB,
}

impl PageSize {
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Small2MiB => 2 * 1024 * 1024,
            Self::Large16MiB => 16 * 1024 * 1024,
        }
    }

    /// Number of fixed pages required to cover `total_bytes` (ceiling division).
    pub const fn pages_for_bytes(self, total_bytes: u64) -> usize {
        if total_bytes == 0 {
            return 0;
        }
        let p = self.bytes();
        total_bytes.div_ceil(p) as usize
    }
}

/// Bitflags packed into [`DevicePageEntry::flags`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidencyFlags(pub u8);

impl ResidencyFlags {
    pub const RESIDENT: Self = Self(1 << 0);
    pub const PINNED: Self = Self(1 << 1);
    pub const HOT_ZIPF: Self = Self(1 << 2);
    pub const QUANT_FP8: Self = Self(1 << 3);
    pub const QUANT_INT4: Self = Self(1 << 4);

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Handle to an allocated physical page inside a specific tier.
///
/// Copying this handle does not extend its lifetime. Only the original allocator
/// can release a live generation. Tensor pages must be released by their owner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocatedPage {
    pub tier_id: TierId,
    pub tier_kind: TierKind,
    pub page_index: u32,
    pub page_size: PageSize,
    pub device_ptr: u64,
    pub flags: ResidencyFlags,
    // These fields are host-only. Never include them in the device ABI.
    pub(crate) pool_id: u64,
    pub(crate) generation: u64,
    pub(crate) tensor_owned: bool,
}

impl AllocatedPage {
    /// Converts this host-tracked page handle into the 16-byte GPU-resident descriptor.
    pub fn to_device_entry(self) -> DevicePageEntry {
        DevicePageEntry {
            device_ptr: self.device_ptr,
            tier_kind: self.tier_kind as u8,
            flags: self.flags.0,
            phys_tier: self.tier_id.0,
            page_idx: self.page_index,
        }
    }
}

/// 16-byte `#[repr(C)]` page descriptor uploaded directly to GPU constant/global memory.
///
/// Kernels index `page_table[logical_offset >> page_shift]` to determine whether to load
/// directly from local GDDR7, read via UVA mapped host pointer, or dispatch a remote gather
/// request over the Zero-Copy Ring Buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct DevicePageEntry {
    pub device_ptr: u64,
    pub tier_kind: u8,
    pub flags: u8,
    pub phys_tier: u16,
    pub page_idx: u32,
}

const _: () = {
    assert!(std::mem::size_of::<DevicePageEntry>() == 16);
    assert!(std::mem::align_of::<DevicePageEntry>() == 8);
};
