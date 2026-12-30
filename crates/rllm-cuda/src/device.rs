//! Multi-GPU CUDA topology discovery, Blackwell `sm_120` capability probing, and P2P detection.

use std::ffi::c_void;
use std::fmt;
use std::sync::Arc;

use cudarc::driver::{CudaContext, DriverError, result as cuda_result, sys};
use rllm_pool::{InterconnectKind, TierDescriptor, TierId, TierKind, TopologyProfile};

/// Errors originating from CUDA Driver API or NVRTC operations.
#[derive(Debug)]
pub enum CudaError {
    Driver(DriverError),
    Nvrtc(cudarc::nvrtc::CompileError),
    InsufficientDevices {
        found: usize,
        required: usize,
    },
    UnsupportedCapability(String),
    InvalidBufferLayout(&'static str),
    UnreachablePointer(String),
    Toolkit(String),
    /// A card asked for by UUID that is missing, or asked for twice.
    NoSuchCard(String),
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Driver(e) => write!(f, "CUDA driver error: {e}"),
            Self::Nvrtc(e) => write!(f, "NVRTC compile error: {e}"),
            Self::InsufficientDevices { found, required } => {
                write!(
                    f,
                    "insufficient CUDA GPUs: found {found}, need at least {required}"
                )
            }
            Self::UnsupportedCapability(msg) => write!(f, "unsupported hardware capability: {msg}"),
            Self::InvalidBufferLayout(msg) => write!(f, "invalid CUDA buffer layout: {msg}"),
            Self::UnreachablePointer(msg) => write!(f, "unreachable CUDA pointer: {msg}"),
            Self::Toolkit(msg) => write!(f, "CUDA toolkit error: {msg}"),
            Self::NoSuchCard(msg) => write!(f, "card selection: {msg}"),
        }
    }
}

impl std::error::Error for CudaError {}

impl From<DriverError> for CudaError {
    fn from(value: DriverError) -> Self {
        Self::Driver(value)
    }
}

impl From<cudarc::nvrtc::CompileError> for CudaError {
    fn from(value: cudarc::nvrtc::CompileError) -> Self {
        Self::Nvrtc(value)
    }
}

/// Hardware telemetry probed from a single physical CUDA device.
#[derive(Debug, Clone)]
pub struct GpuDeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub compute_capability: (i32, i32),
    pub sm_count: i32,
    pub free_vram_bytes: u64,
    pub total_vram_bytes: u64,
    pub mem_bus_width_bits: i32,
    pub mem_clock_khz: i32,
    pub unified_addressing: bool,
    pub can_map_host_memory: bool,
}

impl GpuDeviceInfo {
    /// Probes live device properties and current VRAM availability for `ordinal`.
    pub fn probe(ctx: &Arc<CudaContext>, ordinal: usize) -> Result<Self, CudaError> {
        if ctx.ordinal() != ordinal {
            return Err(CudaError::UnsupportedCapability(format!(
                "requested CUDA{ordinal} but received a context for CUDA{}",
                ctx.ordinal()
            )));
        }
        crate::context::bind(ctx)?;
        let name = ctx.name()?;
        let major =
            ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?;
        let minor =
            ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?;
        let sm_count =
            ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?;
        let mem_bus_width_bits =
            ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH)?;
        let mem_clock_khz =
            ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE)?;
        let unified_addressing =
            ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING)? != 0;
        let can_map_host_memory =
            ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY)? != 0;

        let (free_vram_bytes, total_vram_bytes) = cuda_result::mem_get_info()?;

        Ok(Self {
            ordinal,
            name,
            compute_capability: (major, minor),
            sm_count,
            free_vram_bytes: free_vram_bytes as u64,
            total_vram_bytes: total_vram_bytes as u64,
            mem_bus_width_bits,
            mem_clock_khz,
            unified_addressing,
            can_map_host_memory,
        })
    }

    /// Estimates theoretical peak memory bandwidth in GB/s from bus width and DDR clock rate.
    pub fn estimated_bandwidth_gbps(&self) -> f32 {
        // CUDA reports effective memory clock in kHz; * 2 for DDR signaling / 8 bits per byte.
        let bytes_per_sec =
            (self.mem_clock_khz as f64) * 1000.0 * 2.0 * (self.mem_bus_width_bits as f64 / 8.0);
        (bytes_per_sec / 1e9) as f32
    }

    pub fn sm_arch_flag(&self) -> String {
        format!(
            "--gpu-architecture=compute_{}{}",
            self.compute_capability.0, self.compute_capability.1
        )
    }

    // A live tier excludes both existing allocations and space for upcoming work.
    fn reserved_vram_bytes(&self, workspace_bytes: u64) -> u64 {
        let free = self.free_vram_bytes.min(self.total_vram_bytes);
        self.total_vram_bytes - free.saturating_sub(workspace_bytes)
    }
}

/// A card as the driver lists it, before any context exists on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Card {
    /// Its number in this process, which `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` change.
    pub ordinal: usize,
    /// As `nvidia-smi` prints it: `GPU-` and 32 hex digits in groups of 8-4-4-4-12.
    pub uuid: String,
    pub name: String,
    pub total_bytes: u64,
}

/// The UUID of a card as `nvidia-smi` prints it.
pub fn uuid_string(uuid: &sys::CUuuid) -> String {
    let hex: String = uuid
        .bytes
        .iter()
        .map(|&b| format!("{:02x}", b as u8))
        .collect();
    format!(
        "GPU-{}-{}-{}-{}-{}",
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..]
    )
}

/// Every card this process sees, in the order of their numbers. Creates no context.
pub fn list_cards() -> Result<Vec<Card>, CudaError> {
    cuda_result::init()?;
    let count = cuda_result::device::get_count()?;
    (0..count)
        .map(|i| {
            let device = cuda_result::device::get(i)?;
            Ok(Card {
                ordinal: i as usize,
                uuid: uuid_string(&cuda_result::device::get_uuid(device)?),
                name: cuda_result::device::get_name(device)?,
                // SAFETY: a device returned by `get`.
                total_bytes: unsafe { cuda_result::device::total_mem(device) }? as u64,
            })
        })
        .collect()
}

/// What the driver says of the memory of one card, asked with a context of this process on it.
/// Bytes as CUDA counts them: the same unit as [`Card::total_bytes`], not the larger total of NVML
/// that `nvidia-smi` prints.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CardMemory {
    pub ordinal: usize,
    /// `cuDeviceTotalMem`, as [`Card::total_bytes`].
    pub total_bytes: u64,
    /// `cuMemGetInfo` with the primary context of the card current: what is left after that
    /// context and everything else on the card took its part.
    pub free_bytes: u64,
    /// How long it took to retain the context, ask, and release it.
    pub took: std::time::Duration,
}

/// Asks the driver how much memory of the card of `ordinal` is free. Retains the primary context
/// of the card on a thread of its own, asks, and releases it, so that the context current on the
/// thread of the caller does not change. Where this process holds no context on the card yet, one
/// is made and goes again: [`CardMemory::free_bytes`] lacks it, and the card has it back after.
/// After ten seconds startup leaves the thread alone and treats the card as unasked.
/// The driver lists no processes: who else holds the card is not known here.
pub fn card_memory(ordinal: usize) -> Result<CardMemory, CudaError> {
    ask_memory(ordinal, std::time::Duration::from_secs(10), move || {
        card_memory_here(ordinal)
    })
}

/// On a dedicated thread that the caller already tracks through a revival.
pub fn card_memory_here(ordinal: usize) -> Result<CardMemory, CudaError> {
    let started = std::time::Instant::now();
    let ctx = CudaContext::new(ordinal)?;
    let (free, total) = ctx.mem_get_info()?;
    drop(ctx);
    Ok(CardMemory {
        ordinal,
        total_bytes: total as u64,
        free_bytes: free as u64,
        took: started.elapsed(),
    })
}

/// What other programs hold of a card, as [`held_by_others`] finds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Others {
    pub ordinal: usize,
    /// `cuDeviceTotalMem`, as [`Card::total_bytes`].
    pub total_bytes: u64,
    /// The card less what is free with a context of this process on it, less that context where
    /// it was told apart (`context_bytes`): what the others hold, within the unit of some MiB in
    /// which the driver counts.
    pub bytes: u64,
    /// What the context of this process takes of the card: the free memory that went when a second
    /// one was made beside it. None where it was not told apart: where this process held one there
    /// already, and then `bytes` has it, with what this process put there; and where the card gave
    /// no second one (it takes one process at a time, say), when `bytes` has this process's context
    /// in what the others hold.
    pub context_bytes: Option<u64>,
}

impl Others {
    /// From what the driver said: the card of `total` bytes, of which `free` were free with the
    /// primary context of this process on it; whether that context was there already, and if not,
    /// what was free with a second context beside it, if the card gave one.
    fn of(ordinal: usize, [total, free]: [u64; 2], before: bool, beside: Option<u64>) -> Self {
        let held = total.saturating_sub(free);
        let context = beside
            .filter(|_| !before)
            .map(|beside| free.saturating_sub(beside));
        Self {
            ordinal,
            total_bytes: total,
            bytes: held.saturating_sub(context.unwrap_or(0)),
            context_bytes: context,
        }
    }
}

/// What other programs hold of the card of `ordinal`, on a thread of its own as [`card_memory`]
/// asks. The driver says what is free only with a context of this process on the card, which
/// [`card_memory`] leaves among what is not free. Its part is told apart here by making one more
/// context beside it, which takes as much, and letting it go again. That part is the card's own:
/// 106 MiB on the RTX 4060 Ti here, where nvidia-smi saw one take 107
/// (`gpu_what_others_hold_lacks_the_context_of_this_process`), not the 429 MiB that `CONTEXT_BYTES`
/// of the runtime has from the second card of the reference machine. Not measured on its main card.
pub fn held_by_others(ordinal: usize) -> Result<Others, CudaError> {
    ask_memory(ordinal, std::time::Duration::from_secs(10), move || {
        held_by_others_here(ordinal)
    })
}

fn held_by_others_here(ordinal: usize) -> Result<Others, CudaError> {
    cuda_result::init()?;
    let device = cuda_result::device::get(ordinal as i32)?;
    let (mut flags, mut active) = (0, 0);
    // SAFETY: a device of the driver, and two places to write.
    unsafe { sys::cuDevicePrimaryCtxGetState(device, &mut flags, &mut active) }.result()?;
    let ctx = CudaContext::new(ordinal)?;
    let (free, total) = ctx.mem_get_info()?;
    let beside = match active {
        0 => {
            // A second context that the card does not give (it takes one process at a time, say),
            // or that cannot be asked, tells nothing apart: what is held then has this process's
            // own context in it, and the answer says so. It is a measurement of less, not an
            // error, so that what is held stays known. The context is destroyed when it drops,
            // whether or not the destroy succeeds.
            let beside = match CudaContext::new_non_primary(ordinal, 0) {
                Ok(second) => {
                    let beside = cuda_result::mem_get_info().ok();
                    drop(second);
                    beside
                }
                Err(_) => None,
            };
            // The primary context current again on every path. Nothing below needs it but its
            // own drop, which binds it for itself, so a failure here changes no answer.
            let _ = ctx.bind_to_thread();
            beside.map(|(free_beside, _)| free_beside as u64)
        }
        _ => None,
    };
    drop(ctx);
    let readings = [total as u64, free as u64];
    Ok(Others::of(ordinal, readings, active != 0, beside))
}

fn ask_memory<T: Send + 'static>(
    ordinal: usize,
    within: std::time::Duration,
    ask: impl FnOnce() -> Result<T, CudaError> + Send + 'static,
) -> Result<T, CudaError> {
    use std::sync::mpsc::{self, RecvTimeoutError};
    let (tell, answer) = mpsc::channel();
    std::thread::Builder::new()
        .name("rllm-card-memory".into())
        .spawn(move || {
            let _ = tell.send(ask());
        })
        .map_err(|e| CudaError::Toolkit(format!("no thread to ask CUDA{ordinal}: {e}")))?;
    answer.recv_timeout(within).map_err(|error| match error {
        RecvTimeoutError::Timeout => CudaError::Toolkit(format!(
            "CUDA{ordinal} did not report free memory within {} ms",
            within.as_millis()
        )),
        RecvTimeoutError::Disconnected => CudaError::Toolkit(format!(
            "the thread that asked CUDA{ordinal} for its memory panicked"
        )),
    })?
}

/// The main card and the second one, found by UUID in `cards`. Refuses a UUID that no card has,
/// and the same card twice. Upper and lower case are alike.
pub fn pick_cards<'a>(
    cards: &'a [Card],
    main: &str,
    peer: &str,
) -> Result<(&'a Card, &'a Card), CudaError> {
    let find = |role: &str, wanted: &str| {
        let wanted = wanted.trim();
        cards
            .iter()
            .find(|c| c.uuid.eq_ignore_ascii_case(wanted))
            .ok_or_else(|| {
                let seen: Vec<&str> = cards.iter().map(|c| c.uuid.as_str()).collect();
                CudaError::NoSuchCard(format!(
                    "no {role} card {wanted:?} among {}: {seen:?}",
                    cards.len()
                ))
            })
    };
    let (main, peer) = (find("main", main)?, find("second", peer)?);
    if main.ordinal == peer.ordinal {
        return Err(CudaError::NoSuchCard(format!(
            "the main and the second card are both {} (CUDA{})",
            main.uuid, main.ordinal
        )));
    }
    Ok((main, peer))
}

/// Directional PCIe Peer-to-Peer (`BAR1`) reachability between two GPUs.
#[derive(Debug, Clone, Copy)]
pub struct PeerReachability {
    pub primary_to_peer_p2p: bool,
    pub peer_to_primary_p2p: bool,
}

impl PeerReachability {
    pub fn probe(primary_ordinal: usize, peer_ordinal: usize) -> Result<Self, CudaError> {
        if primary_ordinal == peer_ordinal {
            // A single-GPU smoke test has no peer link to probe.
            return Ok(Self {
                primary_to_peer_p2p: false,
                peer_to_primary_p2p: false,
            });
        }
        let dev_a = cuda_result::device::get(primary_ordinal as i32)?;
        let dev_b = cuda_result::device::get(peer_ordinal as i32)?;

        let mut a_to_b: i32 = 0;
        let mut b_to_a: i32 = 0;
        unsafe {
            sys::cuDeviceCanAccessPeer(&mut a_to_b, dev_a, dev_b).result()?;
            sys::cuDeviceCanAccessPeer(&mut b_to_a, dev_b, dev_a).result()?;
        }

        Ok(Self {
            primary_to_peer_p2p: a_to_b != 0,
            peer_to_primary_p2p: b_to_a != 0,
        })
    }

    pub fn bidirectional_p2p(&self) -> bool {
        self.primary_to_peer_p2p && self.peer_to_primary_p2p
    }

    /// A host-mapped ring is used even on P2P-capable devices. Capability discovery alone does not
    /// enable peer access.
    pub fn recommended_interconnect(&self) -> InterconnectKind {
        InterconnectKind::ZeroCopyUvaRing
    }
}

/// # Safety
/// `T` must match the documented output type of `attribute`.
unsafe fn pointer_attribute<T: Copy>(
    ptr: u64,
    attribute: sys::CUpointer_attribute,
) -> Result<T, DriverError> {
    let mut value = std::mem::MaybeUninit::<T>::zeroed();
    // SAFETY: `cuPointerGetAttribute` writes one `T` into `value`.
    unsafe {
        sys::cuPointerGetAttribute(value.as_mut_ptr().cast::<c_void>(), attribute, ptr).result()?;
        Ok(value.assume_init())
    }
}

/// Verifies on the host that `[ptr, ptr + bytes)` is inside a live CUDA allocation
/// reachable from `ctx` (either UVA host pinned memory or device VRAM owned by `ctx`).
pub fn check_ptr_reachable(ctx: &Arc<CudaContext>, ptr: u64, bytes: u64) -> Result<(), CudaError> {
    type Attr = sys::CUpointer_attribute;
    if bytes == 0 {
        return Ok(());
    }
    let end = ptr.checked_add(bytes).ok_or_else(|| {
        CudaError::UnreachablePointer(format!("address overflow at {ptr:#x}+{bytes}"))
    })?;
    crate::context::bind(ctx)?;
    // SAFETY: attributes match their documented integer/pointer types.
    let (kind, start, size) = unsafe {
        (
            pointer_attribute::<u32>(ptr, Attr::CU_POINTER_ATTRIBUTE_MEMORY_TYPE)?,
            pointer_attribute::<u64>(ptr, Attr::CU_POINTER_ATTRIBUTE_RANGE_START_ADDR)?,
            pointer_attribute::<usize>(ptr, Attr::CU_POINTER_ATTRIBUTE_RANGE_SIZE)? as u64,
        )
    };
    let alloc_end = start.saturating_add(size);
    if ptr < start || end > alloc_end {
        return Err(CudaError::UnreachablePointer(format!(
            "span {ptr:#x}+{bytes} leaves allocation {start:#x}+{size:#x}"
        )));
    }
    if kind == sys::CUmemorytype::CU_MEMORYTYPE_HOST as u32 {
        return Ok(());
    }
    // SAFETY: device memory pointers expose their owning CUcontext.
    let owner =
        unsafe { pointer_attribute::<sys::CUcontext>(ptr, Attr::CU_POINTER_ATTRIBUTE_CONTEXT)? };
    // Stream-ordered allocations can have a null context. Require a live
    // memory pool on this device before accepting such an allocation.
    if owner.is_null() && kind == sys::CUmemorytype::CU_MEMORYTYPE_DEVICE as u32 {
        // SAFETY: CUDA returns a pool handle and a signed device ordinal.
        let (pool, device) = unsafe {
            (
                pointer_attribute::<sys::CUmemoryPool>(
                    ptr,
                    Attr::CU_POINTER_ATTRIBUTE_MEMPOOL_HANDLE,
                )?,
                pointer_attribute::<i32>(ptr, Attr::CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL)?,
            )
        };
        if !pool.is_null() && device == ctx.ordinal() as i32 {
            return Ok(());
        }
    }
    if kind != sys::CUmemorytype::CU_MEMORYTYPE_DEVICE as u32 || owner != ctx.cu_ctx() {
        return Err(CudaError::UnreachablePointer(format!(
            "{ptr:#x} (kind={kind}, owner={owner:p}, expected={:p}) is not VRAM of CUDA{}",
            ctx.cu_ctx(),
            ctx.ordinal()
        )));
    }
    Ok(())
}

/// What the plan of a model leaves of the main card, for the context and scratch of the driver.
pub const CARD_HEADROOM: u64 = 1536 * TopologyProfile::MIB;

/// Builds a live [`TopologyProfile`] from two probed GPUs and a host DDR5 DRAM budget.
/// If the ordinals coincide, the peer tier stays addressable with zero capacity.
pub fn build_live_topology(
    gpu0: &GpuDeviceInfo,
    gpu1: &GpuDeviceInfo,
    peer: PeerReachability,
    host_dram_bytes: u64,
) -> TopologyProfile {
    let gib = TopologyProfile::GIB;
    let same_device = gpu0.ordinal == gpu1.ordinal;
    let gpu1_sm = gpu1.sm_count.max(1) as f32;
    let compute_ratio = (gpu0.sm_count as f32 / gpu1_sm).max(1.0);

    TopologyProfile {
        tiers: vec![
            TierDescriptor {
                id: TierId(0),
                name: format!("CUDA{}: {}", gpu0.ordinal, gpu0.name),
                kind: TierKind::HotPrimaryVram,
                device_ordinal: Some(gpu0.ordinal),
                total_bytes: gpu0.total_vram_bytes,
                headroom_bytes: gpu0.reserved_vram_bytes(CARD_HEADROOM),
                bandwidth_gbps: gpu0.estimated_bandwidth_gbps(),
                compute_weight: compute_ratio,
                interconnect: InterconnectKind::OnDevice,
            },
            TierDescriptor {
                id: TierId(1),
                name: format!("CUDA{}: {}", gpu1.ordinal, gpu1.name),
                kind: TierKind::WarmPeerVram,
                device_ordinal: Some(gpu1.ordinal),
                total_bytes: if same_device {
                    0
                } else {
                    gpu1.total_vram_bytes
                },
                headroom_bytes: if same_device {
                    0
                } else {
                    gpu1.reserved_vram_bytes(gib)
                },
                bandwidth_gbps: if same_device {
                    0.0
                } else {
                    gpu1.estimated_bandwidth_gbps()
                },
                compute_weight: if same_device { 0.0 } else { 1.0 },
                interconnect: peer.recommended_interconnect(),
            },
            TierDescriptor {
                id: TierId(2),
                name: "HOST: Mapped Pinned DDR5 Pool".to_string(),
                kind: TierKind::ColdPinnedDram,
                device_ordinal: None,
                total_bytes: host_dram_bytes,
                headroom_bytes: 16 * gib,
                bandwidth_gbps: 80.0,
                compute_weight: 0.15,
                interconnect: InterconnectKind::HostPciExpress,
            },
        ],
    }
}

/// Capacity for placement A after creating the context and library handles.
/// Needs cgroup v2 seen from inside a container. There the host budget is capped by the bytes
/// the container may still take; page cache the kernel can drop counts as free.
pub fn measure_topology(
    ctx: &Arc<CudaContext>,
) -> Result<TopologyProfile, Box<dyn std::error::Error>> {
    use std::fs::read_to_string;
    let mem = read_to_string("/proc/meminfo")?;
    let available = mem
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))
        .and_then(|v| v.split_whitespace().next())
        .ok_or("no MemAvailable")?
        .parse::<u64>()?
        * 1024;
    let max = read_to_string("/sys/fs/cgroup/memory.max")?;
    let current = read_to_string("/sys/fs/cgroup/memory.current")?
        .trim()
        .parse::<u64>()?;
    let cache = read_to_string("/sys/fs/cgroup/memory.stat")?
        .lines()
        .find_map(|l| l.strip_prefix("inactive_file "))
        .ok_or("no inactive_file")?
        .trim()
        .parse::<u64>()?;
    let budget = match max.trim() {
        "max" => available,
        v => available.min(
            v.parse::<u64>()?
                .saturating_sub(current.saturating_sub(cache)),
        ),
    };
    let gpu = GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
    println!(
        "LIVE gpu={} free={} total={} host_available={available} memory.max={} memory.current={current} host_budget={budget}",
        gpu.name,
        gpu.free_vram_bytes,
        gpu.total_vram_bytes,
        max.trim()
    );
    let mut topo = build_live_topology(
        &gpu,
        &gpu,
        PeerReachability::probe(ctx.ordinal(), ctx.ordinal())?,
        budget,
    );
    topo.tiers[2].headroom_bytes = (budget / 4).min(16 * TopologyProfile::GIB);
    Ok(topo)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_card_that_does_not_answer_is_skipped() {
        use std::{sync::mpsc, time::Duration};
        let (release, stuck) = mpsc::channel::<()>();
        let (done, result) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let answer = ask_memory::<CardMemory>(3, Duration::from_millis(20), move || {
                let _ = stuck.recv();
                Err(CudaError::Toolkit("released".into()))
            });
            done.send(answer).unwrap();
        });
        let answer = result.recv_timeout(Duration::from_secs(2));
        drop(release);
        worker.join().unwrap();
        let why = answer
            .expect("waited for the stuck card")
            .unwrap_err()
            .to_string();
        assert!(why.contains("CUDA3") && why.contains("20 ms"), "{why}");
    }

    const GIB: u64 = TopologyProfile::GIB;

    fn gpu(ordinal: usize, free_vram_bytes: u64) -> GpuDeviceInfo {
        GpuDeviceInfo {
            ordinal,
            name: "test GPU".into(),
            compute_capability: (12, 0),
            sm_count: 32,
            free_vram_bytes,
            total_vram_bytes: 16 * GIB,
            mem_bus_width_bits: 128,
            mem_clock_khz: 1_000_000,
            unified_addressing: true,
            can_map_host_memory: true,
        }
    }

    #[test]
    fn live_budget_reserves_workspace_from_free_memory_even_with_p2p() {
        let peer = PeerReachability {
            primary_to_peer_p2p: true,
            peer_to_primary_p2p: true,
        };
        assert!(peer.bidirectional_p2p());
        let topo = build_live_topology(&gpu(0, 12 * GIB), &gpu(1, 8 * GIB), peer, 64 * GIB);
        assert_eq!(topo.tiers[0].usable_bytes(), 10 * GIB + GIB / 2);
        assert_eq!(topo.tiers[1].usable_bytes(), 7 * GIB);
        assert_eq!(
            topo.tiers[1].interconnect,
            InterconnectKind::ZeroCopyUvaRing
        );
        assert_eq!(topo.tiers[2].usable_bytes(), 48 * GIB);

        let topo = build_live_topology(&gpu(0, GIB), &gpu(1, 0), peer, 0);
        assert!(topo.tiers.iter().all(|t| t.usable_bytes() == 0));
    }

    #[test]
    fn a_uuid_reads_as_nvidia_smi_prints_it() {
        let mut uuid = sys::CUuuid { bytes: [0; 16] };
        for (i, b) in uuid.bytes.iter_mut().enumerate() {
            *b = (0x10 * i as u8 + 0x0b) as std::ffi::c_char;
        }
        assert_eq!(
            uuid_string(&uuid),
            "GPU-0b1b2b3b-4b5b-6b7b-8b9b-abbbcbdbebfb"
        );
    }

    /// Two cards by UUID, whatever order CUDA gives them.
    #[test]
    fn two_cards_are_found_by_uuid_and_refused_when_missing_or_the_same() {
        let card = |ordinal: usize, uuid: &str, name: &str| Card {
            ordinal,
            uuid: uuid.into(),
            name: name.into(),
            total_bytes: 16 * GIB,
        };
        let main = "GPU-89abcdef-0123-4567-89ab-cdef01234567";
        let peer = "GPU-0123abcd-4567-89ab-cdef-0123456789ab";
        let cards = [
            card(0, peer, "NVIDIA GeForce RTX 5070 Ti"),
            card(1, main, "NVIDIA RTX PRO 5000"),
        ];
        let (m, p) = pick_cards(&cards, main, peer).unwrap();
        assert_eq!((m.ordinal, p.ordinal), (1, 0));
        assert_eq!(m.name, "NVIDIA RTX PRO 5000");
        // As typed by hand.
        let (m, p) = pick_cards(&cards, &main.to_uppercase(), &format!(" {peer}\n")).unwrap();
        assert_eq!((m.ordinal, p.ordinal), (1, 0));

        let refused = |main: &str, peer: &str| match pick_cards(&cards, main, peer) {
            Err(CudaError::NoSuchCard(why)) => why,
            other => panic!("{main} {peer}: {other:?}"),
        };
        let nowhere = "GPU-00000000-0000-0000-0000-000000000000";
        assert!(refused(main, nowhere).contains("no second card"));
        assert!(refused(nowhere, peer).contains("no main card"));
        assert!(refused("", peer).contains("no main card"));
        assert!(refused(main, main).contains("both"));
        assert!(refused(&main.to_lowercase(), &main.to_uppercase()).contains("both"));
        assert!(pick_cards(&[], main, peer).is_err());
    }

    /// `memory.used` and `memory.total` of the card `uuid` as nvidia-smi prints them, in MiB.
    fn smi(uuid: &str) -> Option<(u64, u64)> {
        let out = std::process::Command::new("nvidia-smi")
            .args([
                &format!("--id={uuid}"),
                "--query-gpu=memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ])
            .output()
            .ok()?;
        let text = String::from_utf8(out.stdout).ok()?;
        let mut numbers = text.trim().split(',').map(|n| n.trim().parse::<u64>().ok());
        Some((numbers.next()??, numbers.next()??))
    }

    /// What a context of this process costs on a card, and what [`card_memory`] says, beside
    /// nvidia-smi before, with and after the context.
    #[test]
    #[ignore = "requires one CUDA GPU and nvidia-smi"]
    fn gpu_the_free_memory_of_a_card_lacks_the_context_that_asked() {
        let card = list_cards().unwrap().remove(0);
        let before = smi(&card.uuid);
        let asked = card_memory(card.ordinal).unwrap();
        let after_asking = smi(&card.uuid);
        let ctx = CudaContext::new(card.ordinal).unwrap();
        let (free, total) = ctx.mem_get_info().unwrap();
        let with = smi(&card.uuid);
        drop(ctx);
        let after = smi(&card.uuid);
        assert_eq!(asked.total_bytes, card.total_bytes);
        assert_eq!(total as u64, card.total_bytes);
        assert!(asked.free_bytes < asked.total_bytes);
        println!(
            "CARD MEMORY ordinal={} name={:?} total={} free={} took_ms={:.1} held_free={free} \
             smi_used_total_mib before={before:?} after_asking={after_asking:?} with={with:?} \
             after={after:?}",
            card.ordinal,
            card.name,
            asked.total_bytes,
            asked.free_bytes,
            asked.took.as_secs_f64() * 1e3
        );
    }

    /// What [`held_by_others`] tells apart is what nvidia-smi sees one context take (NVML counts in
    /// MiB and a little more than CUDA on the same card, so to 16 MiB), and what it says the others
    /// hold is what CUDA sees held once this process has its context, less exactly that context.
    /// `--exact`, alone in its process: no other test may have made a context first.
    #[test]
    #[ignore = "requires one CUDA GPU and nvidia-smi, alone in its process"]
    fn gpu_what_others_hold_lacks_the_context_of_this_process() {
        let card = list_cards().unwrap().remove(0);
        let before = smi(&card.uuid).expect("nvidia-smi").0;
        let others = held_by_others(card.ordinal).unwrap();
        let ctx = CudaContext::new(card.ordinal).unwrap();
        let with = smi(&card.uuid).expect("nvidia-smi").0;
        drop(ctx);
        let mib = |bytes: u64| bytes as f64 / (1 << 20) as f64;
        let context = others.context_bytes.expect("told apart");
        println!(
            "OTHERS ordinal={} name={:?} others={:.1} MiB context={:.1} MiB; nvidia-smi before \
             {before} MiB, with a context {with} MiB",
            card.ordinal,
            card.name,
            mib(others.bytes),
            mib(context),
        );
        assert_eq!(others.total_bytes, card.total_bytes);
        assert!(context > 16 << 20, "{others:?}");
        let near = |a: f64, b: u64| (a - b as f64).abs() <= 16.;
        assert!(near(mib(context), with - before), "{others:?}");
        // With a context of this process there already, nothing is told apart: what is held then
        // is the others and that context, so the first answer lacks exactly the context.
        // (nvidia-smi is not the yardstick of the others: it once said 1,481 MiB, cause not found, while
        // CUDA, before and after, saw the same 1,146.5 MiB with a context.)
        let ctx = CudaContext::new(card.ordinal).unwrap();
        let again = held_by_others(card.ordinal).unwrap();
        drop(ctx);
        assert_eq!(again.context_bytes, None, "{again:?}");
        let told = mib(others.bytes + context) - mib(again.bytes);
        assert!(told.abs() <= 2., "{others:?} {again:?}");
    }

    /// The context of this process is told apart only where a second one could be made beside it,
    /// before this process held one: otherwise the answer says that it was not, and all that is
    /// held is in `bytes`.
    #[test]
    fn a_context_not_told_apart_is_said_to_be_not_known() {
        let (total, free) = (16u64 << 30, 13u64 << 30);
        let context = 106 << 20;
        let told = Others::of(0, [total, free], false, Some(free - context));
        assert_eq!(told.context_bytes, Some(context));
        assert_eq!(told.bytes, total - free - context);
        // The card gave no second context, or this process held one there already.
        for (before, beside) in [(false, None), (true, None), (true, Some(free - context))] {
            let untold = Others::of(0, [total, free], before, beside);
            assert_eq!(untold.context_bytes, None, "{before} {beside:?}");
            assert_eq!(untold.bytes, total - free, "{before} {beside:?}");
        }
    }

    #[test]
    fn single_gpu_simulation_has_no_peer_vram_or_p2p() {
        let info = gpu(0, 8 * GIB);
        let peer = PeerReachability::probe(0, 0).unwrap();
        assert!(!peer.bidirectional_p2p());
        let topo = build_live_topology(&info, &info, peer, 64 * GIB);
        assert_eq!(topo.tiers[0].usable_bytes(), 6 * GIB + GIB / 2);
        assert_eq!(topo.tiers[1].total_bytes, 0);
        assert_eq!(topo.tiers[1].usable_bytes(), 0);
    }
}
