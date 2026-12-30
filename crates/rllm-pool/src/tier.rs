//! Physical memory tier descriptors and hardware topology profiles.

use std::fmt;

/// Compact identifier for a physical memory pool registered in the allocator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TierId(pub u16);

impl fmt::Display for TierId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Tier({})", self.0)
    }
}

/// Functional role of a memory tier in the heterogeneous hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TierKind {
    /// Primary compute GPU VRAM (e.g., RTX PRO 5000 Blackwell 48 GiB).
    HotPrimaryVram = 0,
    /// Secondary asymmetric GPU VRAM pool (e.g., RTX 5070 Ti 16 GiB).
    WarmPeerVram = 1,
    /// Page-locked (`cuMemHostAlloc`) system DRAM mapped into GPU UVA space.
    ColdPinnedDram = 2,
}

/// Physical transport path connecting a memory tier to the primary compute GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterconnectKind {
    /// Local GDDR7 bus on the primary compute GPU.
    OnDevice,
    /// Direct PCIe BAR1 Peer-to-Peer (`cuDeviceCanAccessPeer == 1`).
    DirectBar1P2p,
    /// Zero-Copy UVA Mapped Pinned Ring Buffer (`CU_MEMHOSTALLOC_DEVICEMAP`).
    ZeroCopyUvaRing,
    /// Standard PCIe DMA from pinned host memory.
    HostPciExpress,
}

/// Hardware capabilities and capacity watermarks for a single memory tier.
#[derive(Debug, Clone)]
pub struct TierDescriptor {
    pub id: TierId,
    pub name: String,
    pub kind: TierKind,
    /// CUDA device ordinal for VRAM tiers; `None` for host DRAM.
    pub device_ordinal: Option<usize>,
    /// Total physical capacity in bytes.
    pub total_bytes: u64,
    /// Reserved safety headroom (CUDA context, driver workspace, ring buffers).
    pub headroom_bytes: u64,
    /// Peak local memory bandwidth in GB/s.
    pub bandwidth_gbps: f32,
    /// Relative compute weight (e.g., the SM count ratio against the peer GPU at `1.0`).
    pub compute_weight: f32,
    pub interconnect: InterconnectKind,
}

impl TierDescriptor {
    /// Maximum bytes available for paged pool allocation after deducting headroom.
    pub fn usable_bytes(&self) -> u64 {
        self.total_bytes.saturating_sub(self.headroom_bytes)
    }
}

/// Complete multi-tier hardware topology for placement planning.
#[derive(Debug, Clone)]
pub struct TopologyProfile {
    pub tiers: Vec<TierDescriptor>,
}

impl TopologyProfile {
    pub const GIB: u64 = 1024 * 1024 * 1024;
    pub const MIB: u64 = 1024 * 1024;

    /// Memory the reference node reported (driver 595.112, Ubuntu 26.04). CUDA sees less than the
    /// nominal 48 and 16 GiB, and the kernel less than 64 GiB.
    pub const REFERENCE_PRIMARY_VRAM_BYTES: u64 = 50_754_289_664; // cuDeviceTotalMem, 47.27 GiB
    pub const REFERENCE_PEER_VRAM_BYTES: u64 = 16_611_278_848; // cuDeviceTotalMem, 15.47 GiB
    pub const REFERENCE_HOST_DRAM_BYTES: u64 = 63_771_796 * 1024; // MemTotal, 60.82 GiB

    /// Reference Ubuntu workstation topology, named after the nominal sizes of its parts.
    /// The capacities are the reported ones, so a plan that fits here fits the node:
    /// - Tier 0: RTX PRO 5000 Blackwell (47.27 GiB GDDR7 @ 1,344 GB/s, 1.5 GiB headroom)
    /// - Tier 1: RTX 5070 Ti (15.47 GiB GDDR7 @ 896 GB/s, 1.0 GiB headroom, UVA Ring)
    /// - Tier 2: Dual-Channel DDR5 (60.82 GiB DRAM @ 80 GB/s, 16 GiB OS headroom)
    pub fn reference_blackwell_48_16_64() -> Self {
        Self {
            tiers: vec![
                TierDescriptor {
                    id: TierId(0),
                    name: "CUDA0: RTX PRO 5000 Blackwell (48 GiB)".to_string(),
                    kind: TierKind::HotPrimaryVram,
                    device_ordinal: Some(0),
                    total_bytes: Self::REFERENCE_PRIMARY_VRAM_BYTES,
                    headroom_bytes: 1536 * Self::MIB, // 1.5 GiB reserved for CUDA context & scratch
                    bandwidth_gbps: 1344.0,
                    compute_weight: 110.0 / 70.0, // 110 against 70 SMs
                    interconnect: InterconnectKind::OnDevice,
                },
                TierDescriptor {
                    id: TierId(1),
                    name: "CUDA1: GeForce RTX 5070 Ti (16 GiB)".to_string(),
                    kind: TierKind::WarmPeerVram,
                    device_ordinal: Some(1),
                    total_bytes: Self::REFERENCE_PEER_VRAM_BYTES,
                    headroom_bytes: 1024 * Self::MIB, // 1.0 GiB reserved for worker context & ring
                    bandwidth_gbps: 896.0,
                    compute_weight: 1.0,
                    interconnect: InterconnectKind::ZeroCopyUvaRing,
                },
                TierDescriptor {
                    id: TierId(2),
                    name: "HOST: Pinned DDR5 Pool (64 GiB)".to_string(),
                    kind: TierKind::ColdPinnedDram,
                    device_ordinal: None,
                    total_bytes: Self::REFERENCE_HOST_DRAM_BYTES,
                    headroom_bytes: 16 * Self::GIB, // Leave 16 GiB for Ubuntu OS & page cache
                    bandwidth_gbps: 80.0,
                    compute_weight: 0.15,
                    interconnect: InterconnectKind::HostPciExpress,
                },
            ],
        }
    }

    pub fn tier(&self, id: TierId) -> Option<&TierDescriptor> {
        self.tiers.iter().find(|t| t.id == id)
    }
}
