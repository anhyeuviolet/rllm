//! Time and peak memory of preparing one image file, by step:
//! `cargo run --release --example bench -- <file> [repeats]`. One file per run, so the peak
//! memory belongs to it.

use std::time::Instant;

use rllm_image::{Limits, decode, file_id, image_id, patchify, read_header, resize_for_encoder};

fn peak_memory() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Counters {
            cb: u32,
            page_faults: u32,
            peak_working_set: usize,
            other: [usize; 7],
        }
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn K32GetProcessMemoryInfo(p: *mut std::ffi::c_void, c: *mut Counters, cb: u32) -> i32;
        }
        let mut c = Counters {
            cb: std::mem::size_of::<Counters>() as u32,
            page_faults: 0,
            peak_working_set: 0,
            other: [0; 7],
        };
        // SAFETY: a plain query about this process.
        unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
        c.peak_working_set as u64
    }
    #[cfg(not(windows))]
    {
        std::fs::read_to_string("/proc/self/status")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("VmHWM:"))
                    .map(|l| l.split_whitespace().nth(1).unwrap().parse::<u64>().unwrap() * 1024)
            })
            .unwrap_or(0)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("a file");
    let repeats: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(3);
    let bytes = std::fs::read(path).unwrap();
    let before = peak_memory();
    let mut best = [f64::MAX; 5];
    let mut name = f64::MAX;
    let mut tokens = 0;
    for _ in 0..repeats {
        let named = Instant::now();
        std::hint::black_box(file_id(&bytes));
        name = name.min(named.elapsed().as_secs_f64() * 1000.0);
        let t0 = Instant::now();
        let info = read_header(&bytes, &Limits::default()).unwrap();
        let t1 = Instant::now();
        let (_, image) = decode(&bytes, &Limits::default()).unwrap();
        let t2 = Instant::now();
        let (grid, resized) = resize_for_encoder(&image).unwrap();
        drop(image);
        let t3 = Instant::now();
        let id = image_id(grid, &resized);
        let patches = patchify(
            &resized,
            grid.resized_height() as usize,
            grid.resized_width() as usize,
        );
        let t4 = Instant::now();
        std::hint::black_box((id, &patches));
        tokens = info.tokens;
        for (b, d) in best
            .iter_mut()
            .zip([t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0])
        {
            *b = b.min(d.as_secs_f64() * 1000.0);
        }
    }
    println!(
        "{path}: {} bytes, {tokens} tokens; ms: header {:.3}, decode {:.1}, resize {:.1}, id+patches {:.1}, total {:.1}, file id {name:.3}; peak memory {} MiB above the file",
        bytes.len(),
        best[0],
        best[1],
        best[2],
        best[3],
        best[4],
        (peak_memory() - before) >> 20
    );
}
