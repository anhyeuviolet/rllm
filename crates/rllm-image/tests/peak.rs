//! What preparing a file takes at its peak, measured, against what [`rllm_image::peak_bytes`] says
//! from its header: the server reserves that number before it decodes, so it must never be below
//! what a file costs. And hostile files, which must stay under 200 MiB.
//!
//! Each case runs in a child process of its own, since the peak of a process only grows: the
//! working set on Windows, VmHWM on Linux, so that what libjpeg and libwebp allocate in C counts
//! too. The large files are written by the parent, so that making them costs the child nothing.

mod common;
mod writers;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Instant;

use miniz_oxide::deflate::core::{
    CompressorOxide, TDEFLFlush, TDEFLStatus, compress, create_comp_flags_from_zip_params,
};
use rllm_image::{Limits, peak_bytes, prepare_with, read_header, vp8l};
use writers::JpegKind;

const CHILD: &str = "RLLM_IMAGE_PEAK_CHILD";
const FILE: &str = "RLLM_IMAGE_PEAK_FILE";
/// The most that a hostile file may take.
const HOSTILE_MOST: u64 = 200 << 20;

/// Peak memory of this process, in bytes.
fn peak_memory() -> u64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Counters {
            cb: u32,
            page_faults: u32,
            peak_working_set: usize,
            working_set: usize,
            other: [usize; 6],
        }
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn K32GetProcessMemoryInfo(p: *mut std::ffi::c_void, c: *mut Counters, cb: u32) -> i32;
        }
        let mut c = Counters {
            cb: std::mem::size_of::<Counters>() as u32,
            page_faults: 0,
            peak_working_set: 0,
            working_set: 0,
            other: [0; 6],
        };
        // SAFETY: a plain query about this process into a struct of the documented layout.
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

fn crc(kind: &[u8], data: &[u8]) -> u32 {
    let mut crc: u32 = !0;
    for &b in kind.iter().chain(data) {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                0xEDB8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn chunk(kind: &[u8], data: &[u8]) -> Vec<u8> {
    let mut c = (data.len() as u32).to_be_bytes().to_vec();
    c.extend_from_slice(kind);
    c.extend_from_slice(data);
    c.extend_from_slice(&crc(kind, data).to_be_bytes());
    c
}

/// A PNG of `width` x `height` of one colour, `color` and `depth` as in IHDR, its rows deflated
/// one at a time so that the whole image is never in memory.
fn flat_png(width: u32, height: u32, color: u8, depth: u8, interlace: u8) -> Vec<u8> {
    let channels = match color {
        0 => 1,
        2 => 3,
        4 => 2,
        _ => 4,
    };
    let bits = channels * depth as usize;
    // The rows of each pass of Adam7, or the plain rows: their widths, and how many.
    let (w, h) = (width as usize, height as usize);
    let passes: Vec<(usize, usize)> = match interlace {
        0 => vec![(w, h)],
        _ => [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ]
        .iter()
        .filter(|&&(x0, y0, _, _)| x0 < w && y0 < h)
        .map(|&(x0, y0, dx, dy)| ((w - x0).div_ceil(dx), (h - y0).div_ceil(dy)))
        .collect(),
    };
    let mut deflate = CompressorOxide::new(create_comp_flags_from_zip_params(6, 15, 0));
    let mut idat = Vec::new();
    let mut out = vec![0u8; 1 << 20];
    let rows = passes.iter().flat_map(|&(pw, ph)| {
        let mut row = vec![0x5Au8; 1 + (pw * bits).div_ceil(8)];
        row[0] = 0;
        std::iter::repeat_n(row, ph)
    });
    for row in rows.map(Some).chain([None]) {
        let (input, flush) = match &row {
            None => (&[][..], TDEFLFlush::Finish),
            Some(row) => (&row[..], TDEFLFlush::None),
        };
        let mut at = 0;
        loop {
            let (status, read, wrote) = compress(&mut deflate, &input[at..], &mut out, flush);
            idat.extend_from_slice(&out[..wrote]);
            at += read;
            match status {
                TDEFLStatus::Done => break,
                TDEFLStatus::Okay if at == input.len() && wrote < out.len() => break,
                TDEFLStatus::Okay => {}
                other => panic!("deflate: {other:?}"),
            }
        }
    }
    let mut f = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = width.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[depth, color, 0, 0, interlace]);
    f.extend(chunk(b"IHDR", &ihdr));
    for part in idat.chunks(1 << 20) {
        f.extend(chunk(b"IDAT", part));
    }
    f.extend(chunk(b"IEND", b""));
    f
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(common::fixtures().join("files").join(name)).unwrap()
}

/// The JPEG of the fixtures with its frame header set to declare `w` x `h`.
fn jpeg_claiming(w: u16, h: u16) -> Vec<u8> {
    let mut j = fixture("q90.jpg");
    let sof = j.windows(2).position(|p| p == [0xFF, 0xC0]).unwrap();
    j[sof + 5..sof + 7].copy_from_slice(&h.to_be_bytes());
    j[sof + 7..sof + 9].copy_from_slice(&w.to_be_bytes());
    j
}

/// Prepares `bytes` once and says what the peak grew by and what the header reserved, and both
/// per source pixel.
fn measure(name: &str, bytes: &[u8]) -> (u64, Option<u64>) {
    let limits = Limits::default();
    let info = read_header(bytes, &limits).ok();
    let reserved = info.as_ref().map(peak_bytes);
    let pixels = info.map_or(0, |i| i.width as u64 * i.height as u64);
    let base = peak_memory();
    let t = Instant::now();
    let prepared = prepare_with(bytes, &limits);
    let grew = peak_memory().saturating_sub(base);
    let per = |b: u64| match pixels {
        0 => String::new(),
        p => format!(" ({:.1} B/px)", b as f64 / p as f64),
    };
    println!(
        "PEAK {name}: {} in {:.2} s, file {} KB, peak grew by {} MiB{}, reserved {}",
        match &prepared {
            Ok(p) => format!("{} tokens", p.tokens()),
            Err(e) => format!("refused ({e})"),
        },
        t.elapsed().as_secs_f64(),
        bytes.len() >> 10,
        grew >> 20,
        per(grew),
        reserved.map_or("nothing".into(), |r| format!("{} MiB{}", r >> 20, per(r)))
    );
    (grew, reserved)
}

/// One case, in the child.
#[test]
fn peak_child() {
    let Ok(case) = std::env::var(CHILD) else {
        return;
    };
    let file = || std::fs::read(std::env::var(FILE).unwrap()).unwrap();
    match case.as_str() {
        // Hostile files, one after the other: none may grow the peak past 200 MiB.
        "plan" => {
            let base = peak_memory();
            let mut wide = flat_png(201 * 64, 64, 2, 8, 0);
            // The aspect ratio is refused from the header.
            wide.truncate(wide.len() / 2);
            for (name, bytes) in [
                ("cut.png", fixture("cut.png")),
                ("cut.jpg", fixture("cut.jpg")),
                ("not_an_image.png", fixture("not_an_image.png")),
                ("empty.png", fixture("empty.png")),
                ("promises_much.png", fixture("promises_much.png")),
                ("png declares 30000 x 30000", {
                    // The IHDR of a flat 64 x 64 file, with the size and its checksum changed.
                    let mut f = flat_png(64, 64, 2, 8, 0);
                    let mut ihdr = 30_000u32.to_be_bytes().repeat(2);
                    ihdr.extend_from_slice(&f[24..29]);
                    f.splice(8..33, chunk(b"IHDR", &ihdr));
                    f
                }),
                ("png declares 13000 x 13000 over 9 bytes", {
                    let mut f = flat_png(64, 64, 2, 8, 0);
                    let mut ihdr = 13_000u32.to_be_bytes().repeat(2);
                    ihdr.extend_from_slice(&f[24..29]);
                    f.splice(8..33, chunk(b"IHDR", &ihdr));
                    f
                }),
                ("jpeg declares 30000 x 30000", jpeg_claiming(30_000, 30_000)),
                ("png 12864 x 64", wide),
            ] {
                let (_, _) = measure(name, &bytes);
                let grew = peak_memory().saturating_sub(base);
                assert!(
                    grew <= HOSTILE_MOST,
                    "{name}: the peak grew by {} MiB",
                    grew >> 20
                );
            }
        }
        // A cut file: refused, under 200 MiB whatever its header reserved.
        name if name.starts_with("cut ") || name.starts_with("hostile ") => {
            let bytes = file();
            let (grew, _) = measure(name, &bytes);
            assert!(
                prepare_with(&bytes, &Limits::default()).is_err(),
                "{name} was not refused"
            );
            assert!(
                grew <= HOSTILE_MOST,
                "{name}: the peak grew by {} MiB, more than 200 MiB",
                grew >> 20
            );
        }
        // Any other case: one file, which must not take more than its header reserved.
        name => {
            let bytes = file();
            let (grew, reserved) = measure(name, &bytes);
            let reserved = reserved.expect("a header that passes");
            assert!(
                grew <= reserved,
                "{name}: the peak grew by {} MiB, more than the {} MiB reserved",
                grew >> 20,
                reserved >> 20
            );
        }
    }
}

fn run(case: &str, file: Option<&Path>) -> String {
    let exe = std::env::current_exe().unwrap();
    let mut command = Command::new(exe);
    command
        .args(["peak_child", "--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD, case);
    if let Some(file) = file {
        command.env(FILE, file);
    }
    let out = command.output().unwrap();
    let text =
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    for line in text
        .lines()
        .filter(|l| l.contains("PEAK") || l.contains("panicked"))
    {
        eprintln!("{line}");
    }
    assert!(out.status.success(), "{case} failed:\n{text}");
    assert!(text.contains("PEAK "), "{case} did not run:\n{text}");
    text
}

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Truncated files, files that are no image, sizes and ratios refused from the header.
#[test]
fn the_hostile_files_of_the_plan_stay_under_200_mib() {
    if std::env::var_os(CHILD).is_none() {
        run("plan", None);
    }
}

fn run_all(cases: Vec<(&str, Vec<u8>)>) {
    // Tests of one process run at once: each has a directory of its own, or one would measure or remove the file
    // of another.
    static CALLS: AtomicU32 = AtomicU32::new(0);
    let call = CALLS.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("rllm-image-peak-{}-{call}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let _scratch = Scratch(dir.clone());
    for (name, bytes) in cases {
        let path = dir.join("case");
        std::fs::write(&path, &bytes).unwrap();
        run(name, Some(&path));
    }
}

/// A lossless or lossy WebP of `side` x `side` from the pixels of the writers.
fn webp_of(side: usize, lossless: bool, alpha: bool) -> Vec<u8> {
    let mut rgba = writers::image(side, side, 4);
    if !alpha {
        for p in rgba.as_chunks_mut::<4>().0 {
            p[3] = 255;
        }
    }
    writers::webp(&rgba, side, side, lossless, 1, 25.0)
}

/// The files that cost most for their header, each held to what [`peak_bytes`] reserves, real
/// files of each kind and size (written by the libraries that decode them): a valid 13,000 x 13,000
/// PNG of 650 KB (1.3 GiB), the widest PNG rows (16 bits of RGBA, interlaced: 18.9 B a pixel
/// against the 24 reserved when measured, a margin of a fifth), a baseline JPEG of 13,000 x 13,000,
/// a progressive and a CMYK one, an animated GIF and a GIF whose screen is 13,000 x 13,000 over a
/// small frame, WebP lossless, lossy with alpha and animated, and the most Huffman groups a
/// lossless WebP may have. About a minute, 1 GB in the children.
#[test]
fn what_a_file_costs_is_never_more_than_its_header_reserves() {
    if std::env::var_os(CHILD).is_some() {
        return;
    }
    let mut moving = fixture("moving.gif");
    moving[6..10].copy_from_slice(&13_000u16.to_le_bytes().repeat(2));
    let frames = |side: usize| {
        let a = writers::image(side, side, 4);
        let mut b = a.clone();
        b.reverse();
        vec![a, b]
    };
    run_all(vec![
        ("png 13000 x 13000", flat_png(13_000, 13_000, 2, 8, 0)),
        (
            "png 6000 x 6000 rgba16 interlaced",
            flat_png(6000, 6000, 6, 16, 1),
        ),
        (
            "jpeg baseline 13000 x 13000",
            writers::jpeg(13_000, 13_000, JpegKind::Baseline),
        ),
        (
            "jpeg progressive 8000 x 8000",
            writers::jpeg(8000, 8000, JpegKind::Progressive),
        ),
        (
            "jpeg cmyk 6000 x 6000",
            writers::jpeg(6000, 6000, JpegKind::Cmyk),
        ),
        (
            "gif animated 8000 x 8000",
            writers::animated_gif(8000, 8000, 2),
        ),
        ("gif screen 13000 x 13000", moving),
        ("webp lossless 6000 x 6000", webp_of(6000, true, false)),
        ("webp lossy alpha 6000 x 6000", webp_of(6000, false, true)),
        (
            "webp animated 3000 x 3000",
            writers::animated_webp(&frames(3000), 3000, 3000, false),
        ),
        (
            "webp animated lossless 2000 x 2000",
            writers::animated_webp(&frames(2000), 2000, 2000, true),
        ),
        (
            "webp 4096 huffman groups 1024 x 1024",
            writers::webp_with_groups(1024, vp8l::MAX_GROUPS as u32, 0),
        ),
    ]);
}

/// Files cut short and hostile WebP: each refused, its peak under 200 MiB whatever its header
/// reserved. Cut files are refused from their structure before their pixels are allocated
/// (`png.rs`, `jpeg.rs`, `gif.rs`; the RIFF size of WebP, by libwebp's demuxer).
#[test]
fn cut_and_hostile_files_stay_under_200_mib() {
    if std::env::var_os(CHILD).is_some() {
        return;
    }
    let half = |f: Vec<u8>| f[..f.len() / 2].to_vec();
    let png = flat_png(13_000, 13_000, 2, 8, 0);
    // Cut where a chunk ends: the first half of its image data in a whole IDAT chunk, then
    // nothing. Only zlib tells it from a file that merely lacks its IEND (which Pillow takes).
    let data = &png[33 + 8..png.len() - 12 - 4];
    assert_eq!(&png[33 + 4..33 + 8], b"IDAT");
    let mut at_chunk = png[..33].to_vec();
    at_chunk.extend(chunk(b"IDAT", &data[..data.len() / 2]));
    run_all(vec![
        ("cut png 13000 x 13000 in half", half(png.clone())),
        ("cut png 13000 x 13000 where a chunk ends", at_chunk),
        (
            "cut png 6000 x 6000 rgba16 interlaced",
            half(flat_png(6000, 6000, 6, 16, 1)),
        ),
        (
            "cut jpeg baseline 13000 x 13000",
            half(writers::jpeg(13_000, 13_000, JpegKind::Baseline)),
        ),
        (
            "cut jpeg progressive 8000 x 8000",
            half(writers::jpeg(8000, 8000, JpegKind::Progressive)),
        ),
        (
            "cut gif animated 8000 x 8000",
            half(writers::animated_gif(8000, 8000, 1)),
        ),
        (
            "cut webp lossless 6000 x 6000",
            half(webp_of(6000, true, false)),
        ),
        (
            "cut webp lossy alpha 6000 x 6000",
            half(webp_of(6000, false, true)),
        ),
        (
            "hostile webp 65536 huffman groups 1024 x 1024",
            writers::webp_with_groups(1024, 65_536, 0),
        ),
    ]);
}
