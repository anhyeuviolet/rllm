//! `rllm-cuda`: CUDA Driver API Data Plane & Zero-Copy UVA Inter-GPU Ring Buffer.

mod allocation;
pub mod context;
pub mod cuda_backend;
pub mod device;
pub mod pinned_ring;
pub mod toolkit;
pub mod vmm;

pub use cuda_backend::CudaPoolBackend;
pub use device::{
    CARD_HEADROOM, Card, CardMemory, CudaError, GpuDeviceInfo, Others, PeerReachability,
    build_live_topology, card_memory, check_ptr_reachable, held_by_others, list_cards,
    measure_topology, pick_cards, uuid_string,
};
pub use pinned_ring::{
    MappedPinnedBuffer, WatchdogStatus, ZeroCopyRingChannel, ZeroCopyRingOffsets,
};
pub use toolkit::{compile_cuda_source, ensure_toolkit_libraries};
pub use vmm::{VmmMapper, VmmPage};
