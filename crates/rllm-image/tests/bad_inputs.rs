//! Broken and hostile files: refused from the header where possible, never a panic, memory and time
//! bounded. The fuzz part runs in a child process, so that a crash in C, a hang or an allocation
//! that C makes all count.

mod common;

use std::process::Command;
use std::time::{Duration, Instant};

use rllm_image::{ImageError, Limits, decode, prepare, read_header, smart_resize};

fn png_chunk(kind: &[u8], data: &[u8]) -> Vec<u8> {
    let mut c = (data.len() as u32).to_be_bytes().to_vec();
    c.extend_from_slice(kind);
    c.extend_from_slice(data);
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
    c.extend_from_slice(&(!crc).to_be_bytes());
    c
}

fn png_claiming(w: u32, h: u32, idat: &[u8]) -> Vec<u8> {
    let mut f = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = w.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    f.extend(png_chunk(b"IHDR", &ihdr));
    f.extend(png_chunk(b"IDAT", idat));
    f.extend(png_chunk(b"IEND", b""));
    f
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(common::fixtures().join("files").join(name)).unwrap()
}

/// A JPEG with the size in its frame header set to `w` x `h`.
fn jpeg_claiming(w: u16, h: u16) -> Vec<u8> {
    let mut j = fixture("q90.jpg");
    let sof = j.windows(2).position(|p| p == [0xFF, 0xC0]).unwrap();
    j[sof + 5..sof + 7].copy_from_slice(&h.to_be_bytes());
    j[sof + 7..sof + 9].copy_from_slice(&w.to_be_bytes());
    j
}

fn gif_claiming(w: u16, h: u16) -> Vec<u8> {
    let mut g = fixture("still.gif");
    g[6..8].copy_from_slice(&w.to_le_bytes());
    g[8..10].copy_from_slice(&h.to_le_bytes());
    g
}

/// A WebP with an extended header claiming a canvas of `w` x `h` and no image.
fn webp_claiming(w: u32, h: u32) -> Vec<u8> {
    let mut vp8x = vec![0u8; 10];
    vp8x[4..7].copy_from_slice(&(w - 1).to_le_bytes()[..3]);
    vp8x[7..10].copy_from_slice(&(h - 1).to_le_bytes()[..3]);
    let mut body = b"WEBPVP8X".to_vec();
    body.extend_from_slice(&10u32.to_le_bytes());
    body.extend_from_slice(&vp8x);
    let mut f = b"RIFF".to_vec();
    f.extend_from_slice(&(body.len() as u32).to_le_bytes());
    f.extend(body);
    f
}

#[test]
fn refused_from_the_header() {
    let lim = Limits::default();
    for (what, bytes) in [
        ("png 30000 x 30000", png_claiming(30_000, 30_000, b"x")),
        ("jpeg 30000 x 30000", jpeg_claiming(30_000, 30_000)),
        ("gif 30000 x 30000", gif_claiming(30_000, 30_000)),
        ("webp 16000 x 16000", webp_claiming(16_000, 16_000)),
    ] {
        match read_header(&bytes, &lim) {
            Err(ImageError::TooManyPixels { .. }) => {}
            other => panic!("{what}: {other:?}"),
        }
        assert!(
            matches!(decode(&bytes, &lim), Err(ImageError::TooManyPixels { .. })),
            "{what}"
        );
    }
    for (what, bytes) in [
        ("png 16 x 3300", png_claiming(16, 3300, b"x")),
        ("jpeg 3300 x 16", jpeg_claiming(3300, 16)),
        (
            "gif 30000 x 1, grown to hold its 160 x 96 frame",
            gif_claiming(30_000, 1),
        ),
    ] {
        assert!(
            matches!(
                read_header(&bytes, &lim),
                Err(ImageError::AspectRatio { .. })
            ),
            "{what}"
        );
    }
    assert!(matches!(
        read_header(&png_claiming(0, 5, b"x"), &lim),
        Err(ImageError::ZeroSize)
    ));
    assert!(matches!(
        read_header(&jpeg_claiming(0, 5), &lim),
        Err(ImageError::ZeroSize)
    ));
    assert!(matches!(read_header(b"", &lim), Err(ImageError::Empty)));
    assert!(matches!(
        read_header(b"this is no image at all", &lim),
        Err(ImageError::UnknownFormat)
    ));
    assert!(matches!(
        read_header(&fixture("plain.bmp"), &lim),
        Err(ImageError::UnsupportedFormat("BMP"))
    ));
    assert!(matches!(
        read_header(&fixture("plain.tiff"), &lim),
        Err(ImageError::UnsupportedFormat("TIFF"))
    ));
    // A lower limit is honoured.
    let small = Limits {
        max_source_pixels: 1000,
    };
    assert!(matches!(
        read_header(&fixture("q90.jpg"), &small),
        Err(ImageError::TooManyPixels { .. })
    ));
}

#[test]
fn what_the_file_claims_does_not_count() {
    // The extension and the client's media type are not looked at: the bytes decide.
    let lim = Limits::default();
    let a = decode(&fixture("q90.jpg"), &lim).unwrap();
    assert_eq!(a.0, rllm_image::Format::Jpeg);
    // A PNG cut in its image data, and a JPEG without its end.
    assert!(matches!(
        decode(&fixture("cut.png"), &lim),
        Err(ImageError::Truncated)
    ));
    assert!(matches!(
        decode(&fixture("cut.jpg"), &lim),
        Err(ImageError::Truncated)
    ));
    let q = fixture("q90.jpg");
    assert!(matches!(
        decode(&q[..q.len() - 2], &lim),
        Err(ImageError::Truncated)
    ));
}

/// EXIF with one tag, ImageID (0x800D), of the text `id`.
fn exif_image_id(id: &str) -> Vec<u8> {
    let mut e = b"MM\0*\0\0\0\x08\0\x01".to_vec();
    e.extend([0x80, 0x0D, 0, 2]);
    e.extend((id.len() as u32 + 1).to_be_bytes());
    e.extend([0, 0, 0, 26, 0, 0, 0, 0]);
    e.extend(id.bytes().chain([0]));
    e
}

/// The files here: vLLM takes the ImageID of the EXIF as the key of an image when there is one.
/// Here only the pixels count: two pictures that claim one ImageID have two ids, and one picture
/// under two ImageIDs, or none, has one.
#[test]
fn the_image_id_of_the_exif_is_not_the_id_of_the_image() {
    let png = |name: &str, id: &str| {
        let mut f = fixture(name);
        // After the head: 8 bytes of signature and 25 of IHDR.
        f.splice(33..33, png_chunk(b"eXIf", &exif_image_id(id)));
        f
    };
    let jpeg = |name: &str, id: &str| {
        let mut f = fixture(name);
        let exif = [b"Exif\0\0".to_vec(), exif_image_id(id)].concat();
        let mut segment = vec![0xFF, 0xE1];
        segment.extend((exif.len() as u16 + 2).to_be_bytes());
        segment.extend(exif);
        f.splice(2..2, segment);
        f
    };
    let id = |file: &[u8]| {
        let image = prepare(file).unwrap();
        (image.id, image.grid)
    };
    const ONE: &str = "7d4b2a51-8c0e-4f0b-9a57-0d8f3c6e1b24";
    const TWO: &str = "00000000-0000-4000-8000-000000000000";
    type Tagged<'a> = &'a dyn Fn(&str, &str) -> Vec<u8>;
    let kinds: [(Tagged<'_>, [&str; 2]); 2] = [
        (&png, ["plain.png", "palette.png"]),
        (&jpeg, ["q90.jpg", "q90_444.jpg"]),
    ];
    for (tagged, [a, b]) in kinds {
        let (first, second) = (id(&tagged(a, ONE)), id(&tagged(b, ONE)));
        assert_eq!(first.1, second.1, "{a} and {b} have one grid");
        assert_ne!(first.0, second.0, "{a} and {b} under one ImageID");
        assert_eq!(first, id(&tagged(a, TWO)), "{a}");
        assert_eq!(first, id(&fixture(a)), "{a}");
    }
}

/// A progressive JPEG with one small scan repeated: every copy walks every block, so time would
/// grow without end with the copies (Pillow: 28 s for 1,010 scans of 4096 x 4096, 230 KB).
/// Refused past `MAX_JPEG_SCANS` scans.
#[test]
fn too_many_scans() {
    // A flat 512 x 512 file (tools/flat_progressive.py); Pillow accepts every count below.
    let f = std::fs::read(common::fixtures().join("flat_progressive.jpg")).unwrap();
    let sos: Vec<usize> = (0..f.len() - 1)
        .filter(|&i| f[i] == 0xFF && f[i + 1] == 0xDA)
        .collect();
    let k = (1..sos.len() - 1)
        .min_by_key(|&j| sos[j + 1] - sos[j])
        .unwrap();
    let scan = &f[sos[k]..sos[k + 1]];
    let lim = Limits::default();
    let with = |copies: usize| {
        let mut m = f[..sos[k + 1]].to_vec();
        for _ in 0..copies {
            m.extend_from_slice(scan);
        }
        m.extend_from_slice(&f[sos[k + 1]..]);
        m
    };
    let base = sos.len();
    for copies in [1, 10, rllm_image::MAX_JPEG_SCANS as usize - base] {
        let r = decode(&with(copies), &lim);
        assert!(r.is_ok(), "{copies} more scans: {r:?}");
    }
    let t = Instant::now();
    match decode(&with(5000), &lim) {
        Err(ImageError::Corrupt(why)) => assert!(why.contains("scans"), "{why}"),
        other => panic!("{other:?}"),
    }
    assert!(t.elapsed() < Duration::from_secs(5));
}

#[test]
fn trailing_garbage_is_ignored_as_pillow_does() {
    let lim = Limits::default();
    for name in [
        "plain.png",
        "q90.jpg",
        "lossy.webp",
        "still.gif",
        "progressive.jpg",
    ] {
        let f = fixture(name);
        let whole = decode(&f, &lim).unwrap();
        let mut more = f.clone();
        more.extend_from_slice(&[0x55; 3000]);
        assert_eq!(decode(&more, &lim).unwrap(), whole, "{name}");
    }
}

#[test]
fn smart_resize_random_sweep() {
    let Some(path) = common::find_file("RLLM_SHAPES_SWEEP", "target/rllm-image/shapes_sweep.txt")
    else {
        eprintln!(
            "SKIPPED: no shapes_sweep.txt; run tools/shapes_sweep.py and set RLLM_SHAPES_SWEEP"
        );
        return;
    };
    let text = std::fs::read_to_string(&path).unwrap();
    let mut n = 0;
    for line in text.lines() {
        let v: Vec<i64> = line.split(' ').map(|s| s.parse().unwrap()).collect();
        let got = smart_resize(v[0] as u64, v[1] as u64);
        match got {
            Ok((h, w)) => assert_eq!((h as i64, w as i64), (v[2], v[3]), "{line}"),
            Err(_) => assert_eq!(v[2], -1, "{line}"),
        }
        n += 1;
    }
    eprintln!("{n} random sizes agree with Python");
}

// --- fuzz in a child process ---------------------------------------------------------------

/// Peak memory of this process, in bytes: the working set on Windows, VmHWM on Linux.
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

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// Inputs made from the fixture files: every truncation of the small ones, a stride of
/// truncations of the others, bit flips, and header fields set to large values.
fn mutants() -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let mut names: Vec<_> = std::fs::read_dir(common::fixtures().join("files"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e != "json"))
        .collect();
    names.sort();
    for p in ["halves.png", "dot.png", "gray.png", "text.png"] {
        names.push(common::fixtures().join("images").join(p));
    }
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    // PNG headers of the largest allowed size over a little data, plain and interlaced.
    for interlace in [0u8, 1] {
        let mut f = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = 13_000u32.to_be_bytes().to_vec();
        ihdr.extend_from_slice(&13_000u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, interlace]);
        f.extend(png_chunk(b"IHDR", &ihdr));
        f.extend(png_chunk(b"IDAT", &[0x78, 0x9C, 0x63, 0, 0, 0, 1, 0, 1]));
        out.push((
            format!("png claims 13000 x 13000, interlace {interlace}"),
            f,
        ));
    }
    out.push((
        "webp claims 16383 x 10000".into(),
        webp_claiming(16_383, 10_000),
    ));
    for path in names {
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        let f = std::fs::read(&path).unwrap();
        let step = if f.len() <= 4096 {
            1
        } else {
            f.len() / 2000 + 1
        };
        for cut in (0..f.len()).step_by(step) {
            out.push((format!("{name} cut at {cut}"), f[..cut].to_vec()));
        }
        for i in 0..400 {
            let mut m = f.clone();
            if m.is_empty() {
                break;
            }
            let flips = 1 + rng.next() % 8;
            for _ in 0..flips {
                let at =
                    (rng.next() as usize) % m.len().min(if i % 2 == 0 { 512 } else { usize::MAX });
                m[at] ^= 1 << (rng.next() % 8);
            }
            out.push((format!("{name} flip {i}"), m));
        }
        // The largest allowed size claimed, with the data of a small image.
        if name.ends_with(".jpg") && f.windows(2).any(|p| p == [0xFF, 0xC0] || p == [0xFF, 0xC2]) {
            let mut m = f.clone();
            let sof = m
                .windows(2)
                .position(|p| p == [0xFF, 0xC0] || p == [0xFF, 0xC2])
                .unwrap();
            m[sof + 5..sof + 7].copy_from_slice(&13_000u16.to_be_bytes());
            m[sof + 7..sof + 9].copy_from_slice(&13_000u16.to_be_bytes());
            out.push((format!("{name} claims 13000 x 13000"), m));
        }
        // Large values over the first bytes, where the sizes are.
        for at in 0..f.len().min(64) {
            for v in [0xFFu8, 0x7F, 0x00, 0x80] {
                let mut m = f.clone();
                m[at] = v;
                if at + 1 < m.len() {
                    m[at + 1] = v;
                }
                out.push((format!("{name} set {at} to {v:#x}"), m));
            }
        }
    }
    out
}

const CHILD: &str = "RLLM_IMAGE_FUZZ_CHILD";
/// Bounds for one input: time, and memory above what the process held before.
const MOST_SECONDS: f64 = 2.0;
const MOST_MEMORY: u64 = 256 << 20;

/// Runs in the child: decodes every mutant, prepares those that decode, reports the worst.
#[test]
fn fuzz_child() {
    if std::env::var(CHILD).as_deref() != Ok("fuzz") {
        return;
    }
    let inputs = mutants();
    let base = peak_memory();
    let (mut slowest, mut slowest_name, mut ok) = (0f64, String::new(), 0);
    for (i, (name, bytes)) in inputs.iter().enumerate() {
        let t = Instant::now();
        let r = decode(bytes, &Limits::default());
        if r.is_ok() {
            ok += 1;
            if i % 25 == 0 {
                let _ = prepare(bytes);
            }
        }
        let s = t.elapsed().as_secs_f64();
        if s > slowest {
            slowest = s;
            slowest_name = name.clone();
        }
        let grew = peak_memory().saturating_sub(base);
        if name.contains("claims") {
            println!(
                "CLAIM {name}: {r:?}, {s:.3} s, peak so far +{} MiB",
                grew >> 20,
                r = r.as_ref().map(|_| ())
            );
        }
        assert!(
            grew <= MOST_MEMORY,
            "{name}: peak memory grew by {} MiB",
            grew >> 20
        );
        assert!(s <= MOST_SECONDS, "{name}: {s:.2} s");
    }
    println!(
        "FUZZ {} inputs, {ok} decoded, slowest {slowest:.3} s ({slowest_name}), peak memory grew by {} MiB",
        inputs.len(),
        peak_memory().saturating_sub(base) >> 20
    );
}

/// A valid GIF of 6 KB whose screen is 13,000 x 13,000 around a 160 x 96 frame: Pillow decodes
/// it, so this crate does too. The cost is bounded by the size: about 3 bytes a pixel here.
#[test]
fn large_child() {
    if std::env::var(CHILD).as_deref() != Ok("large") {
        return;
    }
    let mut g = fixture("moving.gif");
    g[6..10].copy_from_slice(&13_000u16.to_le_bytes().repeat(2));
    let base = peak_memory();
    let t = Instant::now();
    let (_, image) = decode(&g, &Limits::default()).unwrap();
    let pixels = image.width as u64 * image.height as u64;
    let grew = peak_memory().saturating_sub(base);
    println!(
        "FUZZ large GIF {}x{}: {:.2} s, peak memory grew by {} MiB ({:.2} bytes a pixel)",
        image.width,
        image.height,
        t.elapsed().as_secs_f64(),
        grew >> 20,
        grew as f64 / pixels as f64
    );
    assert!(grew <= 4 * pixels + (64 << 20));
}

#[test]
fn large_valid_image_in_a_child_process() {
    if std::env::var_os(CHILD).is_none() {
        run_child("large_child", "large");
    }
}

#[test]
fn fuzz_in_a_child_process() {
    if std::env::var_os(CHILD).is_none() {
        run_child("fuzz_child", "fuzz");
    }
}

fn run_child(test: &str, mode: &str) {
    let exe = std::env::current_exe().unwrap();
    let start = Instant::now();
    let mut child = Command::new(exe)
        .args([test, "--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD, mode)
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // The whole run is bounded too: a hang is a failure.
    let limit = Duration::from_secs(900);
    loop {
        if child.try_wait().unwrap().is_some() {
            break;
        }
        if start.elapsed() > limit {
            let _ = child.kill();
            panic!("the fuzz child ran longer than {limit:?}");
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    let out = child.wait_with_output().unwrap();
    let text =
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
    for line in text.lines().filter(|l| {
        l.contains("FUZZ") || l.contains("CLAIM") || l.contains("panicked") || l.contains("grew")
    }) {
        eprintln!("{line}");
    }
    assert!(
        out.status.success(),
        "the fuzz child failed ({:?}):\n{text}",
        out.status
    );
    assert!(text.contains("FUZZ "), "the child did not run:\n{text}");
}
