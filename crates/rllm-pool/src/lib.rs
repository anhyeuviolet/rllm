//! `rllm-pool`: Heterogeneous Multi-GPU Tiered Paged Pool Allocator.
//!
//! Provides hardware-decoupled page management, `#[repr(C)]` GPU page-table descriptors,
//! sub-tensor sharding (Zipfian lookup tables and 3:1 asymmetric MoE banks), and
//! deterministic placement planning for `Qwen4-35B-A3B`.

pub mod allocator;
pub mod backend;
pub mod kv;
pub mod page;
pub mod page_table;
pub mod planner;
pub mod tier;

pub use allocator::{DestroyError, PagedPoolAllocator, TierUsageStats};
pub use backend::{MockPoolBackend, PoolBackend, PoolError, TierSlabHandle};
pub use kv::{KvArray, KvLayout, KvPool, PageMapper, Refusal};
pub use page::{AllocatedPage, DevicePageEntry, PageSize, ResidencyFlags};
pub use page_table::{ShardingStrategy, VirtualTensor};
pub use planner::{PlacementPlanner, Qwen4ModelConfig, Qwen4PlacementPlan};
pub use tier::{InterconnectKind, TierDescriptor, TierId, TierKind, TopologyProfile};
