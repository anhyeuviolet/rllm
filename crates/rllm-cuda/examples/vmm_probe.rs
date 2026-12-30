//! Can KV pages be mapped with CUDA virtual memory while a session decodes? Answers, on one card:
//!   1. page granularity, and whether one handle can be split or mapped at two addresses;
//!   2. time to map and unmap the pages one decode step may need, idle and with a kernel running,
//!      and whether either call waits for that kernel;
//!   3. whether a CUDA graph recorded earlier sees a page mapped afterwards;
//!   4. whether a recycled page keeps the previous owner's bytes;
//!   5. whether scattered pages slow random KV reads down against one contiguous slab, with the
//!      card saturated (prefill) and with few blocks (decode), and whether mapping slows a read;
//!   6. what releasing a whole session costs, and the first launch on a fresh page.
//!
//!   vmm_probe [GiB for the read test, default 2]
//!
//! It uses the first visible card and needs twice that much free memory. Handles are not
//! guarded against early errors: any failure ends the process, which returns everything.
use cudarc::driver::{
    CudaContext, CudaFunction, CudaStream, DriverError, LaunchConfig, PushKernelArg, sys,
};
use rllm_cuda::{GpuDeviceInfo, compile_cuda_source};
use std::{
    ptr,
    sync::Arc,
    time::{Duration, Instant},
};

type Res<T> = Result<T, Box<dyn std::error::Error>>;
type Handle = sys::CUmemGenericAllocationHandle;

const PAGE: usize = 2 << 20;
/// Worst step of one session: keys, values and index of the ten QSA layers fill a page together.
const BURST: usize = 30;
/// Bytes of keys one session may reach: 262,144 tokens of 512 BF16 values.
const STRIDE: usize = 256 << 20;
const ROUNDS: usize = 200;

const SRC: &str = r#"
typedef unsigned int u32;
typedef unsigned long long u64;
// Keeps the card busy, then writes to a mapped page.
extern "C" __global__ void busy(u32* p, u32 loops) {
    u32 x = p[0] | 1u;
    for (u32 i = 0; i < loops; i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; }
    p[1] = x;
}
extern "C" __global__ void fill(u32* p, u64 n, u32 seed) {
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x)
        p[i] = (u32)(i * 2654435761ull) ^ seed;
}
extern "C" __global__ void check(const u32* p, u64 n, u32 seed, u32* errors) {
    for (u64 i = (u64)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (u64)gridDim.x * blockDim.x)
        if (p[i] != ((u32)(i * 2654435761ull) ^ seed)) atomicAdd(errors, 1);
}
extern "C" __global__ void store_at(u32* base, const u32* pos) { base[*pos] = *pos ^ 0x5a5a5a5au; }
// One warp reads one 512-byte head row at a random token, as sparse attention does.
extern "C" __global__ void gather(const uint4* p, u64 rows, u32 reads, u32* sum) {
    u32 s = 0, w = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x % 32;
    for (u32 r = 0; r < reads; r++) {
        u64 h = ((u64)w * reads + r + 1) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 32; h *= 0xD6E8FEB86659FD93ull; h ^= h >> 32;
        uint4 v = p[(h % rows) * 32 + lane];
        s += v.x ^ v.y ^ v.z ^ v.w;
    }
    atomicAdd(sum, s);
}
"#;

fn cu(code: sys::CUresult) -> Result<(), DriverError> {
    code.result()
}

/// Zeroed location ids mean the first visible card in every CUDA 13 layout of the struct.
fn location(loc: &mut sys::CUmemLocation) {
    loc.type_ = sys::CUmemLocationType_enum::CU_MEM_LOCATION_TYPE_DEVICE;
}

fn properties() -> sys::CUmemAllocationProp {
    // SAFETY: a plain C struct of integers and one nullable pointer; zero is its default.
    let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = sys::CUmemAllocationType_enum::CU_MEM_ALLOCATION_TYPE_PINNED;
    location(&mut prop.location);
    prop
}

fn create(bytes: usize) -> Res<Handle> {
    let mut handle = 0;
    // SAFETY: valid output and properties, size is a multiple of the checked granularity.
    cu(unsafe { sys::cuMemCreate(&mut handle, bytes, &properties(), 0) })?;
    Ok(handle)
}

fn reserve(bytes: usize) -> Res<u64> {
    let mut at = 0;
    // SAFETY: valid output. The driver picks the address.
    cu(unsafe { sys::cuMemAddressReserve(&mut at, bytes, PAGE, 0, 0) })?;
    Ok(at)
}

fn map(at: u64, bytes: usize, offset: usize, handle: Handle) -> Result<(), DriverError> {
    // SAFETY: zero is the default of this plain C struct.
    let mut access: sys::CUmemAccessDesc = unsafe { std::mem::zeroed() };
    location(&mut access.location);
    access.flags = sys::CUmemAccess_flags_enum::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    // SAFETY: `at` lies in a reservation of this process; the driver rejects bad ranges.
    cu(unsafe { sys::cuMemMap(at, bytes, offset, handle, 0) })?;
    // SAFETY: the range was mapped on the line above.
    cu(unsafe { sys::cuMemSetAccess(at, bytes, &access, 1) })
}

fn unmap(at: u64, bytes: usize) -> Result<(), DriverError> {
    // SAFETY: callers pass a mapped range that no pending kernel touches.
    cu(unsafe { sys::cuMemUnmap(at, bytes) })
}

fn free_bytes() -> Res<usize> {
    let (mut free, mut total) = (0, 0);
    // SAFETY: both outputs are valid.
    cu(unsafe { sys::cuMemGetInfo_v2(&mut free, &mut total) })?;
    Ok(free)
}

fn report(name: &str, mut times: Vec<Duration>) {
    times.sort_unstable();
    let at = |q: usize| times[(times.len() - 1) * q / 100].as_secs_f64() * 1e6;
    println!(
        "TIME {name} n={} p50={:.1}us p95={:.1}us max={:.1}us",
        times.len(),
        at(50),
        at(95),
        at(100)
    );
}

struct Probe {
    stream: Arc<CudaStream>,
    busy: CudaFunction,
    fill: CudaFunction,
    check: CudaFunction,
    store_at: CudaFunction,
    gather: CudaFunction,
}

fn grid(blocks: u32, threads: u32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (blocks, 1, 1),
        block_dim: (threads, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Probe {
    fn busy(&self, at: u64, loops: u32) -> Res<()> {
        let mut call = self.stream.launch_builder(&self.busy);
        // SAFETY: `at` points to at least two mapped u32.
        unsafe { call.arg(&at).arg(&loops).launch(grid(1, 1))? };
        Ok(())
    }
    fn fill(&self, at: u64, bytes: usize, seed: u32) -> Res<()> {
        let n = (bytes / 4) as u64;
        let mut call = self.stream.launch_builder(&self.fill);
        // SAFETY: `at` points to `n` mapped u32.
        unsafe { call.arg(&at).arg(&n).arg(&seed).launch(grid(256, 256))? };
        Ok(())
    }
    fn errors(&self, at: u64, bytes: usize, seed: u32) -> Res<u32> {
        let n = (bytes / 4) as u64;
        let mut errors = self.stream.alloc_zeros::<u32>(1)?;
        let mut call = self.stream.launch_builder(&self.check);
        call.arg(&at).arg(&n).arg(&seed).arg(&mut errors);
        // SAFETY: `at` points to `n` mapped u32 and `errors` to one.
        unsafe { call.launch(grid(256, 256))? };
        Ok(self.stream.clone_dtoh(&errors)?[0])
    }
    fn expect(&self, what: &str, at: u64, bytes: usize, seed: u32) -> Res<()> {
        match self.errors(at, bytes, seed)? {
            0 => Ok(()),
            n => Err(format!("{what}: {n} wrong words").into()),
        }
    }
    /// Seconds for one pass of random reads by `blocks` blocks, and their checksum. `during`
    /// runs right after the launch.
    fn gather(
        &self,
        at: u64,
        bytes: usize,
        blocks: u32,
        during: impl FnOnce() -> Res<()>,
    ) -> Res<(f64, u32)> {
        let rows = (bytes / 512) as u64;
        let mut sum = self.stream.alloc_zeros::<u32>(1)?;
        self.stream.synchronize()?;
        let start = Instant::now();
        let mut call = self.stream.launch_builder(&self.gather);
        call.arg(&at).arg(&rows).arg(&READS).arg(&mut sum);
        // SAFETY: `at` points to `rows` mapped rows of 512 bytes, aligned for uint4.
        unsafe { call.launch(grid(blocks, 256))? };
        during()?;
        self.stream.synchronize()?;
        let seconds = start.elapsed().as_secs_f64();
        Ok((seconds, self.stream.clone_dtoh(&sum)?[0]))
    }
    fn running(&self) -> Res<bool> {
        // SAFETY: the stream is alive.
        match unsafe { sys::cuStreamQuery(self.stream.cu_stream()) } {
            sys::CUresult::CUDA_SUCCESS => Ok(false),
            sys::CUresult::CUDA_ERROR_NOT_READY => Ok(true),
            other => Err(DriverError(other).into()),
        }
    }

    /// Maps and unmaps `handles`, one per array, `ROUNDS` times. `loops` > 0 keeps a kernel
    /// running on `live` and checks whether it is still running when each call returns.
    fn latency(&self, name: &str, base: u64, handles: &[Handle], live: u64, loops: u32) -> Res<()> {
        let (mut maps, mut unmaps, mut ones) = (Vec::new(), Vec::new(), Vec::new());
        let (mut map_overlaps, mut unmap_overlaps) = (0, 0);
        for _ in 0..ROUNDS {
            if loops > 0 {
                self.busy(live, loops)?;
            }
            let start = Instant::now();
            for (i, &h) in handles.iter().enumerate() {
                let one = Instant::now();
                map(base + (i * STRIDE) as u64, PAGE, 0, h)?;
                ones.push(one.elapsed());
            }
            maps.push(start.elapsed());
            map_overlaps += usize::from(self.running()?);
            let start = Instant::now();
            for i in 0..handles.len() {
                unmap(base + (i * STRIDE) as u64, PAGE)?;
            }
            unmaps.push(start.elapsed());
            unmap_overlaps += usize::from(self.running()?);
            self.stream.synchronize()?;
        }
        report(&format!("{name} map 1 page"), ones);
        report(&format!("{name} map {} pages", handles.len()), maps);
        report(&format!("{name} unmap {} pages", handles.len()), unmaps);
        if loops > 0 {
            println!(
                "OVERLAP {name} kernel still running after map {map_overlaps}/{ROUNDS}, after unmap {unmap_overlaps}/{ROUNDS}"
            );
        }
        Ok(())
    }

    /// Records a graph that stores through `base` at a position read from memory, then maps the
    /// page behind that position and launches the graph.
    fn graph_sees_later_page(&self, base: u64, first: Handle, second: Handle) -> Res<()> {
        map(base, PAGE, 0, first)?;
        let mut pos = self.stream.clone_htod(&[7u32])?;
        self.stream.synchronize()?;
        let (mut graph, mut exec) = (ptr::null_mut(), ptr::null_mut());
        let raw = self.stream.cu_stream();
        // SAFETY: capture begins and ends on one live stream around one launch; `pos` and the
        // reservation outlive both launches of the instantiated graph.
        unsafe {
            cu(sys::cuStreamBeginCapture_v2(
                raw,
                sys::CUstreamCaptureMode_enum::CU_STREAM_CAPTURE_MODE_RELAXED,
            ))?;
            let mut call = self.stream.launch_builder(&self.store_at);
            call.arg(&base).arg(&pos);
            let launched = call.launch(grid(1, 1)).map(|_| ());
            cu(sys::cuStreamEndCapture(raw, &mut graph))?;
            launched?;
            cu(sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0))?;
            cu(sys::cuGraphDestroy(graph))?;
            cu(sys::cuGraphLaunch(exec, raw))?;
        }
        self.stream.synchronize()?;
        let later = (PAGE / 4 + 11) as u32;
        map(base + PAGE as u64, PAGE, 0, second)?;
        self.stream.memcpy_htod(&[later], &mut pos)?;
        // SAFETY: as above. Both positions are mapped now.
        unsafe { cu(sys::cuGraphLaunch(exec, raw))? };
        self.stream.synchronize()?;
        for at in [7, later] {
            let mut got = 0u32;
            // SAFETY: reads one mapped u32 into a valid host u32 after the stream finished.
            cu(unsafe {
                sys::cuMemcpyDtoH_v2(ptr::from_mut(&mut got).cast(), base + u64::from(at) * 4, 4)
            })?;
            if got != at ^ 0x5a5a_5a5a {
                return Err(format!("graph store at {at} read back {got:#x}").into());
            }
        }
        // SAFETY: the stream is idle.
        unsafe { cu(sys::cuGraphExecDestroy(exec))? };
        unmap(base, 2 * PAGE)?;
        println!("GRAPH a page mapped after capture is visible: yes");
        Ok(())
    }
}

/// Rows each of the 8 warps of a block reads in one pass.
const READS: u32 = 4096;
/// 1,024 blocks fill any of the cards this was written for. One decode step runs 32 blocks.
const GATHER_BLOCKS: [u32; 3] = [1024, 32, 8];

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn main() -> Res<()> {
    let gib: usize = match std::env::args().nth(1) {
        Some(v) => v.parse()?,
        None => 2,
    };
    let ctx = CudaContext::new(0)?;
    // SAFETY: everything runs on one stream, as in the runtime. Event tracking would also
    // invalidate the graph capture.
    unsafe { ctx.disable_event_tracking() };
    let info = GpuDeviceInfo::probe(&ctx, 0)?;
    let module = ctx.load_module(compile_cuda_source(SRC, info.compute_capability)?)?;
    let probe = Probe {
        stream: ctx.new_stream()?,
        busy: module.load_function("busy")?,
        fill: module.load_function("fill")?,
        check: module.load_function("check")?,
        store_at: module.load_function("store_at")?,
        gather: module.load_function("gather")?,
    };
    use sys::CUmemAllocationGranularity_flags_enum as Granularity;
    let granularity = |option| -> Res<usize> {
        let mut bytes = 0;
        // SAFETY: valid output and properties.
        cu(unsafe { sys::cuMemGetAllocationGranularity(&mut bytes, &properties(), option) })?;
        Ok(bytes)
    };
    let minimum = granularity(Granularity::CU_MEM_ALLOC_GRANULARITY_MINIMUM)?;
    let advised = granularity(Granularity::CU_MEM_ALLOC_GRANULARITY_RECOMMENDED)?;
    println!(
        "CARD {} granularity minimum={minimum} recommended={advised}",
        info.name
    );
    if !PAGE.is_multiple_of(minimum) {
        return Err(format!("a {PAGE}-byte page is not a multiple of {minimum}").into());
    }

    let space = reserve(BURST * STRIDE)?;
    let baseline = free_bytes()?;

    // One handle of two pages, mapped one page at a time.
    let pair = create(2 * PAGE)?;
    let split = match map(space, PAGE, PAGE, pair) {
        Ok(()) => {
            unmap(space, PAGE)?;
            "yes".to_string()
        }
        Err(e) => format!("no ({:?})", e.0),
    };
    println!("HANDLE part of a handle can be mapped: {split}");
    // SAFETY: nothing maps this handle any more.
    cu(unsafe { sys::cuMemRelease(pair) })?;

    let mut handles = Vec::new();
    let mut times = Vec::new();
    for _ in 0..BURST {
        let start = Instant::now();
        handles.push(create(PAGE)?);
        times.push(start.elapsed());
    }
    report("create 1 page", times);

    // One handle at two addresses, as a shared prefix page would be.
    let alias = space + STRIDE as u64;
    map(space, PAGE, 0, handles[0])?;
    match map(alias, PAGE, 0, handles[0]) {
        Ok(()) => {
            probe.fill(space, PAGE, 1)?;
            probe.stream.synchronize()?;
            probe.expect("alias", alias, PAGE, 1)?;
            unmap(alias, PAGE)?;
            println!("HANDLE one page at two addresses: yes");
        }
        Err(e) => println!("HANDLE one page at two addresses: no ({:?})", e.0),
    }
    probe.fill(space, PAGE, 2)?;
    probe.stream.synchronize()?;
    unmap(space, PAGE)?;
    map(alias, PAGE, 0, handles[0])?;
    let kept = probe.errors(alias, PAGE, 2)? == 0;
    unmap(alias, PAGE)?;
    println!(
        "HANDLE a recycled page keeps the old bytes: {}",
        if kept { "yes" } else { "no" }
    );

    probe.graph_sees_later_page(space, handles[0], handles[1])?;

    // A separate live page stands for the session that keeps decoding.
    let live_handle = create(PAGE)?;
    let live = reserve(PAGE)?;
    map(live, PAGE, 0, live_handle)?;
    probe.fill(live, PAGE, 3)?;
    probe.stream.synchronize()?;
    let start = Instant::now();
    probe.busy(live, 1_000_000)?;
    probe.stream.synchronize()?;
    let million = start.elapsed().as_secs_f64();
    // About 40 ms of work, far longer than any acceptable map.
    let loops = (1e6 * 0.04 / million).clamp(1e6, 4e9) as u32;
    println!(
        "KERNEL {:.1} ms while mapping",
        million * f64::from(loops) / 1e6 * 1e3
    );
    probe.latency("idle", space, &handles, live, 0)?;
    probe.latency("busy", space, &handles, live, loops)?;

    // The first launch on a fresh page may pay for the new mapping.
    let (mut first, mut second) = (Vec::new(), Vec::new());
    for _ in 0..ROUNDS {
        map(space, PAGE, 0, handles[0])?;
        for times in [&mut first, &mut second] {
            let start = Instant::now();
            probe.busy(space, 1)?;
            probe.stream.synchronize()?;
            times.push(start.elapsed());
        }
        unmap(space, PAGE)?;
    }
    report("first launch on a fresh page", first);
    report("second launch on that page", second);

    // Random reads: one slab against shuffled pages holding the same words.
    let pages = gib * (1 << 30) / PAGE;
    let bytes = pages * PAGE;
    let mut slab_at = 0;
    // SAFETY: valid output. The same call as the pool of the runtime; freed below.
    cu(unsafe { sys::cuMemAlloc_v2(&mut slab_at, bytes) })?;
    let mut physical = Vec::new();
    for _ in 0..pages {
        physical.push(create(PAGE)?);
    }
    let scattered = reserve(bytes)?;
    // Coprime to the page count, so every handle is used once and neighbours are far apart.
    let gcd = |mut a: usize, mut b: usize| {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let step = (pages * 5 / 13..pages)
        .find(|&s| gcd(s, pages) == 1)
        .ok_or("the read test needs at least 1 GiB")?;
    for i in 0..pages {
        let h = physical[(i * step) % pages];
        map(scattered + (i * PAGE) as u64, PAGE, 0, h)?;
    }
    for at in [slab_at, scattered] {
        probe.fill(at, bytes, 4)?;
        probe.expect("fill", at, bytes, 4)?;
    }
    for blocks in GATHER_BLOCKS {
        let mut seconds = [Vec::new(), Vec::new()];
        let mut sums = Vec::new();
        for i in 0..22 {
            for which in [i % 2, 1 - i % 2] {
                let at = [slab_at, scattered][which];
                let (time, sum) = probe.gather(at, bytes, blocks, || Ok(()))?;
                sums.push(sum);
                if i >= 2 {
                    seconds[which].push(time);
                }
            }
        }
        if sums.iter().any(|&sum| sum != sums[0]) {
            return Err("random reads of the same words differ".into());
        }
        let read = f64::from(blocks * 8) * f64::from(READS) * 512.0 / (1u64 << 30) as f64;
        for (name, seconds) in ["slab", "pages"].into_iter().zip(&mut seconds) {
            let mid = median(seconds);
            println!(
                "GATHER {name} GiB={gib} blocks={blocks} median={:.1}GiB/s range={:.1}..{:.1} per_warp={:.1}ns/read",
                read / mid,
                read / seconds[seconds.len() - 1],
                read / seconds[0],
                mid * 1e9 / f64::from(READS)
            );
        }
    }

    // The same reads while another session maps and returns pages.
    let (mut alone, mut mapping) = (Vec::new(), Vec::new());
    for i in 0..42 {
        let (a, _) = probe.gather(scattered, bytes, GATHER_BLOCKS[0], || Ok(()))?;
        let (b, _) = probe.gather(scattered, bytes, GATHER_BLOCKS[0], || {
            for (i, &h) in handles.iter().enumerate() {
                map(space + (i * STRIDE) as u64, PAGE, 0, h)?;
            }
            for i in 0..handles.len() {
                unmap(space + (i * STRIDE) as u64, PAGE)?;
            }
            Ok(())
        })?;
        if i >= 2 {
            alone.push(a);
            mapping.push(b);
        }
    }
    println!(
        "GATHER pages alone={:.2}ms while mapping {BURST} pages and back={:.2}ms",
        median(&mut alone) * 1e3,
        median(&mut mapping) * 1e3
    );

    // Mapping cost may grow with the number of live pages.
    probe.latency(
        &format!("idle, {pages} pages live"),
        space,
        &handles,
        live,
        0,
    )?;
    probe.latency(
        &format!("busy, {pages} pages live"),
        space,
        &handles,
        live,
        loops,
    )?;
    probe.expect("scattered pages after remapping", scattered, bytes, 4)?;

    let start = Instant::now();
    unmap(scattered, bytes)?;
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "RELEASE unmap {pages} pages in one call: {:.1}ms, {:.1}us per page",
        seconds * 1e3,
        seconds * 1e6 / pages as f64
    );
    unmap(live, PAGE)?;
    // SAFETY: the stream is idle and the slab is not used again.
    cu(unsafe { sys::cuMemFree_v2(slab_at) })?;
    for h in handles.into_iter().chain(physical).chain([live_handle]) {
        // SAFETY: every mapping of these handles was removed above.
        cu(unsafe { sys::cuMemRelease(h) })?;
    }
    // SAFETY: the three reservations hold no mapping any more.
    unsafe {
        cu(sys::cuMemAddressFree(scattered, bytes))?;
        cu(sys::cuMemAddressFree(live, PAGE))?;
        cu(sys::cuMemAddressFree(space, BURST * STRIDE))?;
    }
    println!(
        "MEMORY not returned after release: {} bytes",
        baseline.saturating_sub(free_bytes()?)
    );
    println!("VMM_PROBE OK");
    Ok(())
}
