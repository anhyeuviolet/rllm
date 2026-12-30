//! The real image encoder behind the server, on the card of this machine: a non-square image that
//! is not the same when turned, `text` of the vision kit (500 x 700 pixels, 16 x 22 tokens), goes
//! through the server as a file, and the engine gets the vectors of the reference, row for row.
//! Needs the card and the kit: `RLLM_VISION_WEIGHTS`, `RLLM_VISION_CONFIG` and `RLLM_VISION_REF`
//! name them, or `RLLM_VISION_KIT` holds `visual.safetensors`, `src/config.json` and `ref/card`.
//! Ignored by default.
#[allow(dead_code)]
mod common;

use common::*;
use rllm_runtime::{
    prompt_image::PromptImage,
    vision::{Encoded, Encoder, Image, Limits},
};
use rllm_server::vision::card::{MAX_PATCHES, Place};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, atomic::AtomicBool},
};

/// The prompts and images the model opened.
type Seen = Arc<Mutex<Vec<(Vec<u32>, Vec<PromptImage>)>>>;

fn kit(name: &str, default: &str) -> PathBuf {
    std::env::var_os(name).map_or_else(
        || {
            let kit = std::env::var_os("RLLM_VISION_KIT").expect("set RLLM_VISION_KIT");
            PathBuf::from(kit).join(default)
        },
        PathBuf::from,
    )
}

/// The tensors of a Safetensors file: dtype, shape and bytes.
fn tensors(path: &Path) -> HashMap<String, (String, Vec<usize>, Vec<u8>)> {
    let file = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let len = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&file[8..8 + len]).unwrap();
    let data = &file[8 + len..];
    let mut out = HashMap::new();
    for (name, t) in header.as_object().unwrap() {
        if name == "__metadata__" {
            continue;
        }
        let at = |i: usize| t["data_offsets"][i].as_u64().unwrap() as usize;
        let shape = t["shape"].as_array().unwrap();
        let shape = shape.iter().map(|d| d.as_u64().unwrap() as usize).collect();
        let dtype = t["dtype"].as_str().unwrap().to_owned();
        out.insert(name.clone(), (dtype, shape, data[at(0)..at(1)].to_vec()));
    }
    out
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

/// A lossless PNG of `rgb`, `height` rows of `width` pixels.
fn png(width: usize, height: usize, rgb: &[u8]) -> Vec<u8> {
    let rows: Vec<u8> = rgb
        .chunks(3 * width)
        .flat_map(|row| std::iter::once(0).chain(row.iter().copied()))
        .collect();
    assert_eq!(rows.len(), height * (1 + 3 * width));
    let idat = miniz_oxide::deflate::compress_to_vec_zlib(&rows, 6);
    let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = (width as u32).to_be_bytes().to_vec();
    ihdr.extend_from_slice(&(height as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    file.extend(chunk(b"IHDR", &ihdr));
    file.extend(chunk(b"IDAT", &idat));
    file.extend(chunk(b"IEND", b""));
    file
}

fn f32_of(bf16: u16) -> f32 {
    f32::from_bits((bf16 as u32) << 16)
}

fn words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_le_bytes(*c))
        .collect()
}

fn distance(a: &[u16], b: &[u16]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (f32_of(x) as f64 - f32_of(y) as f64).powi(2))
        .sum()
}

fn free_mib(ctx: &Arc<cudarc::driver::CudaContext>) -> i64 {
    (ctx.mem_get_info().unwrap().0 >> 20) as i64
}

#[test]
#[ignore = "needs a card and the vision kit"]
fn gpu_the_engine_gets_the_vectors_of_the_reference_row_for_row() {
    let reference = kit("RLLM_VISION_REF", "ref/card").join("text");
    let pixels = tensors(&reference.join("pixels.safetensors"));
    let (_, shape, input) = &pixels["input"];
    let (height, width) = (shape[0], shape[1]);
    let (_, _, want_patches) = &pixels["patches_u8"];
    let grid: Vec<i64> = pixels["grid_thw"]
        .2
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect();
    assert_eq!((height, width, &grid[..]), (500, 700, &[1, 32, 44][..]));
    let file = png(width, height, input);
    // The server's patches of the file are those of the reference, byte for byte.
    let prepared = rllm_image::prepare(&file).unwrap();
    assert_eq!(&prepared.patches, want_patches);
    let (_, out_shape, out) = &tensors(&reference.join("merger.safetensors"))["out"];
    assert_eq!(out_shape, &[352, 2048]);
    let want = words(out);

    let weights = kit("RLLM_VISION_WEIGHTS", "visual.safetensors");
    let config = kit("RLLM_VISION_CONFIG", "src/config.json");
    let seen: Seen = Arc::default();
    let kept = seen.clone();
    let setup = Setup {
        real_encoder: Some(Place {
            weights: weights.clone(),
            config: config.clone(),
            ordinal: 0,
        }),
        // Every request encodes it again.
        image_cache: 0,
        ..Setup::default()
    };
    let ctx = cudarc::driver::CudaContext::new(0).unwrap();
    let before = free_mib(&ctx);
    let server = Server::start(setup, move |model| model.with_images = kept);
    server.wait("loaded", |s| s.metric("rllm:image_encoder_up") == 1);
    let loaded = free_mib(&ctx);
    let url = {
        use base64::{Engine, prelude::BASE64_STANDARD};
        format!("data:image/png;base64,{}", BASE64_STANDARD.encode(&file))
    };
    let body = json!({"model": MODEL, "max_tokens": 3, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "What does it say?"},
        {"type": "image_url", "image_url": {"url": url}}]}]});
    let mut after = Vec::new();
    for _ in 0..3 {
        let reply = server.post(CHAT, &body);
        assert_eq!(reply.status, 200, "{}", reply.body);
        after.push(free_mib(&ctx));
    }
    let seconds = server.number("rllm:image_encode_seconds_total").unwrap();
    println!(
        "MEMORY free {before} MiB before, {loaded} MiB loaded ({} MiB taken), after each of three \
         images {after:?}; {seconds:.3} s for three",
        before - loaded
    );
    assert_eq!(server.metric("rllm:images_encoded_total"), 3);
    // Nothing is allocated while it encodes: what is free stays put.
    for free in &after {
        assert!((free - loaded).abs() <= 8, "{after:?} after {loaded}");
    }
    server.stop();

    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 3);
    let got = &seen[0].1[0];
    assert_eq!((got.rows, got.cols), (16, 22));
    assert_eq!(got.id, prepared.id);
    assert!(
        seen.iter()
            .all(|(_, images)| images[0].vectors == got.vectors)
    );
    let got: Vec<u16> = got.vectors.to_vec();
    assert_eq!(got.len(), want.len());

    // What the engine got is what the encoder gives the patches of the reference, every bit: no
    // row moved, none lost, on the way through the server.
    let stream = ctx.new_stream().unwrap();
    let limits = Limits::for_card(&stream, MAX_PATCHES).unwrap();
    let mut encoder = Encoder::load(stream, &weights, &config, limits, false).unwrap();
    let image = Image {
        grid: [1, 32, 44],
        patches: want_patches,
    };
    let mut direct = vec![0u16; image.tokens() * 2048];
    let never = AtomicBool::new(false);
    assert_eq!(
        encoder.encode(&image, &mut direct, &never).unwrap(),
        Encoded::Done
    );
    assert!(
        direct == got,
        "the server's vectors differ from the encoder's"
    );

    // And row for row those of the reference: each row is nearest to its own of all 352.
    let rows: Vec<&[u16]> = want.as_chunks::<2048>().0.iter().map(|r| &r[..]).collect();
    let mut moved = Vec::new();
    for (r, row) in got.as_chunks::<2048>().0.iter().enumerate() {
        let own = distance(row, rows[r]);
        let nearest = (0..rows.len())
            .map(|o| (distance(row, rows[o]), o))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        if nearest.0 < own {
            moved.push((r, nearest.1));
        }
    }
    let norm: f64 = want.iter().map(|&x| (f32_of(x) as f64).powi(2)).sum();
    let all: f64 = got
        .as_chunks::<2048>()
        .0
        .iter()
        .zip(&rows)
        .map(|(a, b)| distance(a, b))
        .sum();
    println!(
        "WHOLE text 16 x 22 through the server: rel_l2 {:.6} against the reference (\
         printed, not judged); rows nearer to another row of it: {moved:?}",
        (all / norm).sqrt()
    );
    assert!(moved.is_empty(), "{moved:?}");
}

/// Sets the release threshold of the current pool of card 0: what it keeps of freed memory past
/// a synchronization.
fn keep_in_pool(ctx: &Arc<cudarc::driver::CudaContext>, mut bytes: u64) {
    use cudarc::driver::{result, sys};
    ctx.bind_to_thread().unwrap();
    // SAFETY: the device of a live context, its current pool, and a u64 as the attribute wants.
    unsafe {
        let pool = result::device::get_mem_pool(ctx.cu_device()).unwrap();
        let attr = sys::CUmemPool_attribute::CU_MEMPOOL_ATTR_RELEASE_THRESHOLD;
        result::mem_pool::set_attribute(pool, attr, &mut bytes as *mut u64 as *mut _).unwrap();
    }
}

/// When the encoder goes (its card went down, a fault, a reload), the card has its memory back, as
/// the band of the front asks it before it comes back there: with the same call
/// (`card_memory_here`, as `Revive::ask` in rllm-runtime), while another holds the primary context
/// of the card, as the band does, so that its end frees nothing. With the pool as the driver makes
/// it (it keeps nothing past a synchronization), and with a pool that keeps everything, as a
/// program in the same process may set it: then only the trim gives the memory back.
#[test]
#[ignore = "needs a card and the vision kit"]
fn gpu_the_card_has_its_memory_back_when_the_encoder_goes() {
    let place = Place {
        weights: kit("RLLM_VISION_WEIGHTS", "visual.safetensors"),
        config: kit("RLLM_VISION_CONFIG", "src/config.json"),
        ordinal: 0,
    };
    let held = cudarc::driver::CudaContext::new(0).unwrap();
    let free = || {
        let card = rllm_cuda::device::card_memory_here(0).unwrap();
        (card.free_bytes >> 20) as i64
    };
    // The first load leaves some MiB in the context for good (8 on this machine, with or without
    // the trim: kernels and libraries loaded once); it is printed, and the rounds start after it.
    let cold = free();
    drop(rllm_server::vision::card::load(&place).unwrap());
    let warm = free();
    let mut rounds = Vec::new();
    for keep in [0, u64::MAX] {
        keep_in_pool(&held, keep);
        let before = free();
        let (encoder, cost) = rllm_server::vision::card::load(&place).unwrap();
        let loaded = free();
        drop(encoder);
        let after = free();
        rounds.push((keep, before, loaded, after));
        let taken = (cost.total() >> 20) as i64;
        assert!(
            before - loaded >= taken / 2,
            "the encoder took {} MiB, said {taken}",
            before - loaded
        );
    }
    keep_in_pool(&held, 0);
    println!(
        "UNLOAD free {cold} MiB cold, {warm} after a first load and drop; (pool keeps, free \
         before, loaded, after the drop) in MiB: {rounds:?}"
    );
    assert!(cold - warm <= 64, "the first load left {} MiB", cold - warm);
    for (keep, before, _, after) in rounds {
        assert!(
            (before - after).abs() <= 4,
            "pool keeps {keep}: {before} MiB before, {after} after"
        );
    }
    drop(held);
}
