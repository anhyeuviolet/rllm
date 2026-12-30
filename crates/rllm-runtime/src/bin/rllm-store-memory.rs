//! The memory of the process against the prefix store, without a card.
//!
//! Drives a [`PrefixStore`] with the sends of `speed.py hit` and the sizes of the real model: a
//! block of KV is 40 arrays (20 of 1 MiB, 10 of 128 KiB, 10 of 16 KiB), a snapshot 65,048,600
//! bytes. The threads are those of `model/reuse.rs`: this one owns the store, another moves the
//! bytes out of a buffer into memory of their own as `Part::take` does, and the bin frees the
//! blocks that the store dropped. After every send it prints what the store counts and what the
//! process holds:
//!
//!   SEND n group kind blocks= snapshots= store_mib= mem_mib= outside_mib= [hblkhd_mib= fordblks_mib=]
//!
//! `mem` is RssAnon on Linux and the private bytes on Windows, less what it was before the first
//! send; `outside` is `mem` less the store. On Linux `hblkhd` and `fordblks` are what glibc says it
//! has mapped on its own and holds free in its arenas (mallinfo2). Then the times of the store's own
//! calls and of the copies, and the memory once the store is gone.
//!
//! rllm-store-memory [--cap MIB] [--sweep-rounds N] [--keep] [--warm MIB] [--trace FILE]
//!
//! `--keep` frees the dropped blocks as an earlier server did, without giving the memory back.
//! `--trace FILE` writes every allocation, in order, with the thread that made it, for
//! `tools/target/store-alloc-replay.c` to replay on another allocator.
use rllm_runtime::prefix::{BLOCK, Block, Hit, PrefixStore, Put, empty_bin, snapshot_marks};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
    time::{Duration, Instant},
};

/// Bytes of each KV array of a block of 2048 tokens, FP8 (as the program says them: "KV arrays,
/// bytes of 2048 tokens: 10 x 16384, 10 x 131072, 20 x 1048576"), in the order of the layout.
const ARRAYS: [usize; 4] = [1 << 20, 1 << 20, 128 << 10, 16 << 10];
const LAYERS: usize = 10;
/// A snapshot of the real model, the n-gram history in front included.
const SNAPSHOT: usize = 65_048_600;
/// The n-gram history in front of a snapshot: a count and a few tokens (`context_bytes`).
const HEAD: usize = 8 + 8 * 4;
const PRIME: usize = 1024;
/// speed.py: name, blocks every request finds, the rests in blocks, and ten tails a rest.
const GROUPS: [(&str, usize, &[usize]); 4] = [
    ("hit8k", 4, &[40]),
    ("hit100k", 50, &[10]),
    ("hit200k", 100, &[4]),
    ("sweep100k", 50, &[3, 4, 6, 8]),
];
const TAILS: usize = 10;
const ORDER: [bool; 4] = [true, false, false, true];

// ---- An allocator that can write down what it does, for the replay. ----

const OWNER: u8 = 0;
const COPIER: u8 = 1;
const BIN: u8 = 2;

thread_local! {
    static TAG: Cell<u8> = const { Cell::new(OWNER) };
}

const ALLOC: u64 = 1;
const FREE: u64 = 2;
const REALLOC: u64 = 3;
const MARK: u64 = 4;

struct Traced;

static TRACING: AtomicBool = AtomicBool::new(false);
static LOCK: AtomicBool = AtomicBool::new(false);
static EVENTS: AtomicPtr<[u64; 4]> = AtomicPtr::new(std::ptr::null_mut());
static COUNT: AtomicUsize = AtomicUsize::new(0);
static ROOM: AtomicUsize = AtomicUsize::new(0);

fn lock() -> bool {
    if !TRACING.load(Ordering::Acquire) {
        return false;
    }
    while LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        std::hint::spin_loop();
    }
    true
}

fn unlock(locked: bool) {
    if locked {
        LOCK.store(false, Ordering::Release);
    }
}

/// Under the lock, so that the order is the order in which the allocator saw them.
fn record(op: u64, a: u64, b: u64, size: u64) {
    let at = COUNT.fetch_add(1, Ordering::Relaxed);
    if at < ROOM.load(Ordering::Relaxed) {
        let tag = u64::from(TAG.try_with(Cell::get).unwrap_or(OWNER));
        // SAFETY: `at` is below the room of the buffer, which lives as long as the process.
        unsafe { *EVENTS.load(Ordering::Relaxed).add(at) = [op | tag << 8, a, b, size] };
    }
}

// SAFETY: every call goes to `System` as it came; the lock only orders the records.
unsafe impl GlobalAlloc for Traced {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let locked = lock();
        // SAFETY: as the caller promised.
        let p = unsafe { System.alloc(layout) };
        if locked {
            record(ALLOC, p as u64, 0, layout.size() as u64);
        }
        unlock(locked);
        p
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let locked = lock();
        // SAFETY: as the caller promised.
        let p = unsafe { System.alloc_zeroed(layout) };
        if locked {
            record(ALLOC, p as u64, 0, layout.size() as u64);
        }
        unlock(locked);
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        let locked = lock();
        if locked {
            record(FREE, p as u64, 0, layout.size() as u64);
        }
        // SAFETY: as the caller promised.
        unsafe { System.dealloc(p, layout) };
        unlock(locked);
    }
    unsafe fn realloc(&self, p: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let locked = lock();
        // SAFETY: as the caller promised.
        let q = unsafe { System.realloc(p, layout, size) };
        if locked && !q.is_null() {
            record(REALLOC, p as u64, q as u64, size as u64);
        }
        unlock(locked);
        q
    }
}

#[global_allocator]
static ALLOCATOR: Traced = Traced;

fn start_trace(events: usize) {
    let layout = Layout::array::<[u64; 4]>(events).expect("a small trace");
    // SAFETY: a layout of non-zero size. The buffer is never freed.
    let buffer = unsafe { System.alloc_zeroed(layout) }.cast::<[u64; 4]>();
    assert!(!buffer.is_null(), "no memory for the trace");
    EVENTS.store(buffer, Ordering::Relaxed);
    ROOM.store(events, Ordering::Relaxed);
    TRACING.store(true, Ordering::Release);
}

fn mark(send: usize, store: usize, blocks: usize, snapshots: usize) {
    let locked = lock();
    if locked {
        record(
            MARK,
            send as u64,
            store as u64,
            (blocks << 32 | snapshots) as u64,
        );
    }
    unlock(locked);
}

/// Stops writing down and gives what was written.
fn stop_trace() -> Vec<u8> {
    let locked = lock();
    TRACING.store(false, Ordering::Release);
    unlock(locked);
    let count = COUNT.load(Ordering::Relaxed);
    let room = ROOM.load(Ordering::Relaxed);
    assert!(
        count <= room,
        "the trace has room for {room} events, not {count}"
    );
    let events = EVENTS.load(Ordering::Relaxed);
    let mut out = Vec::with_capacity(count * 32);
    for i in 0..count {
        // SAFETY: below the count, and nothing writes any more.
        let event = unsafe { *events.add(i) };
        out.extend(event.iter().flat_map(|w| w.to_le_bytes()));
    }
    out
}

// ---- The memory of the process. ----

#[derive(Clone, Copy, Default)]
struct Memory {
    /// RssAnon on Linux, the private bytes on Windows.
    held: usize,
    /// glibc: mapped by itself, and free in its arenas.
    mapped: Option<usize>,
    free: Option<usize>,
}

#[cfg(target_os = "linux")]
fn memory() -> Memory {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kib = status
        .lines()
        .find_map(|l| l.strip_prefix("RssAnon:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<usize>().ok())
        .unwrap_or(0);
    #[cfg(target_env = "gnu")]
    let (mapped, free) = {
        // SAFETY: a plain call that reads the allocator's counts.
        let info = unsafe { libc::mallinfo2() };
        (Some(info.hblkhd), Some(info.fordblks))
    };
    #[cfg(not(target_env = "gnu"))]
    let (mapped, free) = (None, None);
    Memory {
        held: kib << 10,
        mapped,
        free,
    }
}

#[cfg(windows)]
fn memory() -> Memory {
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        page_faults: u32,
        peak_working_set: usize,
        working_set: usize,
        quota_peak_paged: usize,
        quota_paged: usize,
        quota_peak_nonpaged: usize,
        quota_nonpaged: usize,
        pagefile: usize,
        peak_pagefile: usize,
        private: usize,
    }
    unsafe extern "system" {
        fn GetCurrentProcess() -> isize;
        fn K32GetProcessMemoryInfo(process: isize, counters: *mut Counters, cb: u32) -> i32;
    }
    let mut c = Counters {
        cb: size_of::<Counters>() as u32,
        ..Default::default()
    };
    // SAFETY: `c` is a PROCESS_MEMORY_COUNTERS_EX of the size that `cb` gives.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    assert!(ok != 0, "GetProcessMemoryInfo failed");
    Memory {
        held: c.private,
        mapped: None,
        free: None,
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
fn memory() -> Memory {
    Memory::default()
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1 << 20) as f64
}

// ---- The threads of model/reuse.rs, without a card. ----

enum Part {
    Block(usize),
    /// The state at so many tokens, after the n-gram history that the owner wrote.
    State(usize, Vec<u8>),
}

enum Bytes {
    Block(usize, Arc<Block>),
    State(usize, Vec<u8>),
}

fn append(to: &mut Vec<u8>, part: &[u8]) -> Option<()> {
    to.try_reserve_exact(part.len()).ok()?;
    to.extend_from_slice(part);
    Some(())
}

/// As `Part::take` of model/reuse.rs, from a buffer that stands in for the page-locked one.
fn take(part: Part, mut from: &[u8]) -> Option<Bytes> {
    Some(match part {
        Part::Block(index) => {
            let mut arrays = Vec::new();
            for &bytes in ARRAYS.iter().cycle().take(ARRAYS.len() * LAYERS) {
                let mut array = Vec::new();
                append(&mut array, from.split_off(..bytes)?)?;
                arrays.push(array);
            }
            Bytes::Block(index, Arc::new(Block::new(arrays)))
        }
        Part::State(at, mut head) => {
            let bytes = SNAPSHOT - head.len();
            head.try_reserve_exact(bytes).ok()?;
            append(&mut head, from.split_off(..bytes)?)?;
            Bytes::State(at, head)
        }
    })
}

/// Times of the copier: blocks and states, in microseconds.
#[derive(Default)]
struct CopyTimes {
    blocks: Vec<f64>,
    states: Vec<f64>,
}

fn copier(jobs: Receiver<Part>, done: Sender<Option<Bytes>>, source: Arc<[u8]>) -> CopyTimes {
    TAG.with(|t| t.set(COPIER));
    let mut times = CopyTimes::default();
    for part in jobs {
        let state = matches!(part, Part::State(..));
        let t = Instant::now();
        let bytes = take(part, &source);
        let us = t.elapsed().as_secs_f64() * 1e6;
        if state {
            times.states.push(us);
        } else {
            times.blocks.push(us);
        }
        if done.send(bytes).is_err() {
            break;
        }
    }
    times
}

/// The bin of the server ([`empty_bin`]), or with `keep` the earlier one, which gives no memory
/// back.
fn bin(dropped: Receiver<Arc<Block>>, keep: bool) {
    TAG.with(|t| t.set(BIN));
    if keep {
        dropped.iter().for_each(drop);
    } else {
        empty_bin(dropped);
    }
}

fn toks(seed: u32, n: usize) -> Vec<u32> {
    (0..n as u32)
        .map(|i| seed.wrapping_mul(1_000_003).wrapping_add(i))
        .collect()
}

/// The sends of `speed.py hit`: group, kind, the prompt. The sweep goes on for `rounds` times its
/// ten tails a rest, each round with new tails.
fn sends(rounds: usize) -> Vec<(&'static str, &'static str, Vec<u32>)> {
    let mut out = Vec::new();
    for (g, &(name, hit, rests)) in GROUPS.iter().enumerate() {
        let g32 = g as u32;
        let prefix = toks(100 + g32, hit * BLOCK);
        out.push((
            name,
            "prime",
            [&prefix[..], &toks(500 + g32, PRIME)].concat(),
        ));
        let rounds = if name == "sweep100k" { rounds } else { 1 };
        for (r, &rest) in rests.iter().enumerate() {
            for j in 0..TAILS * rounds {
                let seed = 10_000 + 1000 * g32 + 100 * r as u32 + j as u32;
                let prompt = [&prefix[..], &toks(seed, rest * BLOCK)].concat();
                let on = ORDER[j % ORDER.len()];
                out.push((name, "timed", prompt.clone()));
                if on {
                    out.push((name, "again", prompt));
                }
            }
        }
    }
    out
}

#[derive(Default)]
struct OwnerTimes {
    find: Vec<f64>,
    put_block: Vec<f64>,
    put_snapshot: Vec<f64>,
    end: Vec<f64>,
}

fn timed<T>(into: &mut Vec<f64>, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let out = f();
    into.push(t.elapsed().as_secs_f64() * 1e6);
    out
}

fn summary(name: &str, us: &[f64]) {
    if us.is_empty() {
        println!("TIME {name} n=0");
        return;
    }
    let mut sorted = us.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mean = us.iter().sum::<f64>() / us.len() as f64;
    let p = |q: f64| sorted[((sorted.len() - 1) as f64 * q).round() as usize];
    println!(
        "TIME {name} n={} mean_us={mean:.1} p50_us={:.1} p95_us={:.1} max_us={:.1}",
        us.len(),
        p(0.5),
        p(0.95),
        p(1.0)
    );
}

struct Args {
    cap: usize,
    rounds: usize,
    keep: bool,
    warm: usize,
    trace: Option<std::path::PathBuf>,
}

fn args() -> Result<Args, String> {
    let mut a = Args {
        cap: 16 << 30,
        rounds: 1,
        keep: false,
        warm: 0,
        trace: None,
    };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let mut value = || it.next().ok_or(format!("{flag} needs a value"));
        let number = |v: String| v.parse::<usize>().map_err(|e| format!("{v}: {e}"));
        match flag.as_str() {
            "--cap" => a.cap = number(value()?)? << 20,
            "--sweep-rounds" => a.rounds = number(value()?)?,
            "--keep" => a.keep = true,
            "--warm" => a.warm = number(value()?)? << 20,
            "--trace" => a.trace = Some(value()?.into()),
            _ => {
                return Err(format!(
                    "unknown {flag}; see the notes at the top of the source"
                ));
            }
        }
    }
    Ok(a)
}

fn main() -> Result<(), String> {
    let args = args()?;
    // The store has its own thread in the server too (the engine's), and so its own arena on glibc.
    let engine = std::thread::Builder::new().name("engine".into());
    let engine = engine
        .spawn(move || drive(args))
        .map_err(|e| e.to_string())?;
    engine.join().map_err(|_| "the engine thread panicked")?
}

fn drive(args: Args) -> Result<(), String> {
    let source: Arc<[u8]> = (0..SNAPSHOT).map(|i| (i * 7 + 3) as u8).collect();
    if args.warm > 0 {
        // What the server frees while it loads, which may raise the threshold of glibc's mmap.
        drop(std::hint::black_box(vec![1u8; args.warm]));
    }
    if args.trace.is_some() {
        start_trace(8 << 20);
    }
    let block_weight = ARRAYS.iter().sum::<usize>() * LAYERS + 4 * BLOCK;
    let sends = sends(args.rounds);
    let mut store = PrefixStore::with_cap("fp8-v1", "store-memory", args.cap);
    let (to_bin, dropped) = channel();
    store.drop_into(to_bin);
    let keep = args.keep;
    let bin = std::thread::spawn(move || bin(dropped, keep));
    let (jobs, todo) = channel();
    let (back, done) = channel();
    let copy_source = source.clone();
    let copier = std::thread::spawn(move || copier(todo, back, copy_source));
    let loaded = memory();
    println!(
        "LOADED mem_mib={:.0} cap_mib={:.0} sends={} keep={}",
        mib(loaded.held),
        mib(args.cap),
        sends.len(),
        args.keep
    );
    let mut owner = OwnerTimes::default();
    let (mut wrong_count, mut cut_short, mut peak_outside) = (0, 0, f64::MIN);
    for (n, (group, kind, prompt)) in sends.iter().enumerate() {
        let n = n + 1;
        // Reuse::plan.
        let mut pending = store.begin(prompt);
        let hit: Option<Hit> = timed(&mut owner.find, || store.find(&mut pending));
        let from = hit.as_ref().map_or(0, |h| h.tokens);
        let mut marks = snapshot_marks(prompt.len(), from, pending.common(), None);
        marks.retain(|at| store.fits(at / BLOCK, block_weight - 4 * BLOCK, SNAPSHOT));
        let end = marks.last().map_or(0, |at| at / BLOCK);
        let blocks = store.missing(&mut pending)..end;
        // The restore reads the hit and lets it go before the first chunk is read.
        if let Some(hit) = hit {
            let sum: usize = hit.blocks.iter().map(|b| b.arrays()[0][0] as usize).sum();
            std::hint::black_box(sum + hit.snapshot[0] as usize);
        }
        // Model::save at every chunk that ends a block.
        let mut in_flight = 0;
        for at in (from + BLOCK..=prompt.len()).step_by(BLOCK) {
            let index = at / BLOCK - 1;
            if blocks.contains(&index) {
                jobs.send(Part::Block(index))
                    .map_err(|_| "the copier died")?;
                in_flight += 1;
            }
            if marks.first() == Some(&at) {
                marks.remove(0);
                jobs.send(Part::State(at, vec![0u8; HEAD]))
                    .map_err(|_| "the copier died")?;
                in_flight += 1;
            }
        }
        // Reuse::settle, then the writer ends.
        let mut writing = true;
        for _ in 0..in_flight {
            let bytes = done.recv().map_err(|_| "the copier died")?;
            if !writing {
                continue;
            }
            let put = match bytes {
                Some(Bytes::Block(index, block)) => timed(&mut owner.put_block, || {
                    store.put_block(&mut pending, index, block)
                }),
                Some(Bytes::State(at, state)) => timed(&mut owner.put_snapshot, || {
                    store.put_snapshot(&mut pending, at, state)
                }),
                None => Put::NoRoom,
            };
            if !matches!(put, Put::Added | Put::Present) {
                cut_short += 1;
                writing = false;
            }
        }
        timed(&mut owner.end, || store.end(pending));
        let stats = store.stats();
        let counted = stats.blocks * block_weight + stats.snapshots * SNAPSHOT;
        if counted != stats.bytes {
            wrong_count += 1;
        }
        // A send of the server takes 0.2 s at least: time for the bin to free what was dropped.
        std::thread::sleep(Duration::from_millis(100));
        mark(n, stats.bytes, stats.blocks, stats.snapshots);
        let now = memory();
        let held = now.held as f64 - loaded.held as f64;
        let outside = mib(now.held.saturating_sub(loaded.held)) - mib(stats.bytes);
        peak_outside = peak_outside.max(outside);
        let glibc = match (now.mapped, now.free) {
            (Some(m), Some(f)) => format!(" hblkhd_mib={:.0} fordblks_mib={:.0}", mib(m), mib(f)),
            _ => String::new(),
        };
        println!(
            "SEND {n} {group} {kind} blocks={} snapshots={} store_mib={:.0} mem_mib={:.0} outside_mib={:.0}{glibc}",
            stats.blocks,
            stats.snapshots,
            mib(stats.bytes),
            held / (1 << 20) as f64,
            outside
        );
    }
    let last = store.stats();
    drop(jobs);
    let copy_times = copier.join().map_err(|_| "the copier panicked")?;
    // Give the bin a moment, then measure with the store and then without it.
    std::thread::sleep(Duration::from_millis(200));
    let full = memory();
    drop(store);
    bin.join().map_err(|_| "the bin panicked")?;
    let gone = memory();
    if let Some(path) = &args.trace {
        let trace = stop_trace();
        std::fs::write(path, &trace).map_err(|e| format!("{}: {e}", path.display()))?;
        println!("TRACE {} events into {}", trace.len() / 32, path.display());
    }
    summary("find", &owner.find);
    summary("put_block", &owner.put_block);
    summary("put_snapshot", &owner.put_snapshot);
    summary("end", &owner.end);
    summary("copy_block", &copy_times.blocks);
    summary("copy_state", &copy_times.states);
    println!(
        "END store_mib={:.0} blocks={} snapshots={} mem_mib={:.0} outside_peak_mib={peak_outside:.0} \
         count_mismatches={wrong_count} cut_short={cut_short}",
        mib(last.bytes),
        last.blocks,
        last.snapshots,
        mib(full.held.saturating_sub(loaded.held))
    );
    println!(
        "GONE mem_mib={:.0} (the store dropped and its bin done)",
        mib(gone.held.saturating_sub(loaded.held))
    );
    Ok(())
}
