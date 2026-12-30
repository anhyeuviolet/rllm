//! Tests of the encoder. Those named `gpu_` need a card, the weights and the answers of
//! `vision.py make`, and are ignored by default: `RLLM_VISION_WEIGHTS`, `RLLM_VISION_CONFIG` and
//! `RLLM_VISION_REF` name them, or `RLLM_VISION_KIT`
//! holds `visual.safetensors`, `src/config.json` and `ref/card`.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use cudarc::driver::{CudaContext, CudaStream};
use rllm_checkpoint::fp8::{bf16_to_f32, f32_to_bf16_rne};
use rllm_checkpoint::safetensors::SavedTensors;

use super::replay::{judge_gelu, ulps};
use super::tables::{self, PATCH_VALUES};
use super::{Encoded, Encoder, Image, Limits};

#[test]
fn the_encoder_moves_to_a_thread_of_its_own() {
    fn send<T: Send>() {}
    send::<Encoder>();
}

#[test]
fn ulps_count_steps() {
    assert_eq!(ulps(1.0, 1.0), 0);
    assert_eq!(ulps(0.0, -0.0), 0);
    assert_eq!(ulps(1.0, f32::from_bits(1.0f32.to_bits() + 1)), 1);
    assert_eq!(ulps(-1.0, f32::from_bits((-1.0f32).to_bits() + 2)), 2);
    assert_eq!(ulps(f32::from_bits(1), -f32::from_bits(1)), 2);
}

#[test]
fn the_gelu_check_tells_the_two_apart() {
    // The exact values rounded pass; the other GELU does not.
    let round = |f: fn(f64) -> f64| -> Vec<u16> {
        (0..=u16::MAX)
            .map(|b| f32_to_bf16_rne(f(bf16_to_f32(b) as f64) as f32))
            .collect()
    };
    let tanh = round(tables::gelu_tanh_exact);
    let erf = round(tables::gelu_erf_exact);
    assert_eq!(judge_gelu(&tanh, tables::gelu_tanh_exact).2, 0);
    assert_eq!(judge_gelu(&erf, tables::gelu_erf_exact).2, 0);
    let (_, _, wrong, _) = judge_gelu(&tanh, tables::gelu_erf_exact);
    assert!(wrong > 100, "{wrong}");
    let (_, _, wrong, _) = judge_gelu(&erf, tables::gelu_tanh_exact);
    assert!(wrong > 100, "{wrong}");
}

/// `name` from the environment, or `default` below the kit.
fn kit(name: &str, default: &str) -> PathBuf {
    std::env::var_os(name).map_or_else(
        || {
            let kit = std::env::var_os("RLLM_VISION_KIT").expect("set RLLM_VISION_KIT");
            PathBuf::from(kit).join(default)
        },
        PathBuf::from,
    )
}

fn stream() -> Arc<CudaStream> {
    CudaContext::new(0).unwrap().new_stream().unwrap()
}

fn encoder(
    stream: &Arc<CudaStream>,
    max_patches: usize,
    rows: usize,
    queries: Option<usize>,
) -> Encoder {
    let mut limits = Limits::for_card(stream, max_patches).unwrap();
    limits.rows = rows;
    limits.queries = queries.unwrap_or(limits.queries);
    let weights = kit("RLLM_VISION_WEIGHTS", "visual.safetensors");
    let config = kit("RLLM_VISION_CONFIG", "src/config.json");
    Encoder::load(stream.clone(), &weights, &config, limits, false).unwrap()
}

/// Grid and patches of a saved image.
fn saved(name: &str) -> ([usize; 3], Vec<u8>) {
    let path = kit("RLLM_VISION_REF", "ref/card")
        .join(name)
        .join("pixels.safetensors");
    let mut pixels = SavedTensors::open(&path).unwrap();
    let (_, g) = pixels.read_i64("grid_thw").unwrap();
    let (_, raw) = pixels.read_raw("patches_u8").unwrap();
    ([g[0] as usize, g[1] as usize, g[2] as usize], raw)
}

fn encode(encoder: &mut Encoder, grid: [usize; 3], patches: &[u8]) -> Vec<u16> {
    let image = Image { grid, patches };
    let mut out = vec![0u16; image.tokens() * 2048];
    assert_eq!(
        encoder
            .encode(&image, &mut out, &AtomicBool::new(false))
            .unwrap(),
        Encoded::Done
    );
    out
}

/// Patches of a made-up image of `gh` x `gw` patches.
fn noise(gh: usize, gw: usize) -> Vec<u8> {
    (0..gh * gw * PATCH_VALUES)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
        .collect()
}

#[test]
#[ignore = "needs a card and the vision kit"]
fn gpu_vision_slices_give_the_same_bits() {
    // A query's arithmetic does not depend on its slice: any slice size, even one that does not
    // divide the rows of a step, gives the same bits. Rows of a step pick the products' shapes,
    // which may round otherwise: that is printed, not promised.
    let stream = stream();
    let (grid, patches) = saved("text");
    let mut whole = encoder(&stream, 2048, 2048, Some(2048));
    let want = encode(&mut whole, grid, &patches);
    drop(whole);
    for queries in [64, 192, 512] {
        let mut sliced = encoder(&stream, 2048, 2048, Some(queries));
        assert!(
            encode(&mut sliced, grid, &patches) == want,
            "{queries} queries a slice"
        );
    }
    for rows in [512, 640] {
        let mut other = encoder(&stream, 2048, rows, Some(128));
        let got = encode(&mut other, grid, &patches);
        let d = crate::replay::diff_bf16(&got, &want).unwrap();
        println!(
            "ROWS {rows}: {} the same bits as 2048, rel_l2 {:.6}",
            if got == want { "" } else { "NOT" },
            d.rel_l2
        );
    }
}

#[test]
#[ignore = "needs a card and the vision kit"]
fn gpu_vision_cancel_and_the_next_image() {
    let stream = stream();
    let (grid, patches) = saved("text");
    let mut fresh = encoder(&stream, 16_384, 2048, None);
    let want = encode(&mut fresh, grid, &patches);
    drop(fresh);

    let mut encoder = encoder(&stream, 16_384, 2048, None);
    let big = noise(128, 128);
    let image = Image {
        grid: [1, 128, 128],
        patches: &big,
    };
    let mut out = vec![0u16; image.tokens() * 2048];
    let flag = AtomicBool::new(false);
    let began = Instant::now();
    let stopped = std::thread::scope(|s| {
        s.spawn(|| {
            std::thread::sleep(Duration::from_millis(200));
            flag.store(true, Ordering::Relaxed);
        });
        encoder.encode(&image, &mut out, &flag).unwrap()
    });
    println!(
        "CANCEL after {:.3} s: {stopped:?}",
        began.elapsed().as_secs_f64()
    );
    assert_eq!(stopped, Encoded::Cancelled);
    // A flag already set stops before the first step.
    assert_eq!(
        encoder.encode(&image, &mut out, &flag).unwrap(),
        Encoded::Cancelled
    );
    assert!(
        encode(&mut encoder, grid, &patches) == want,
        "after a cancel"
    );
}

#[test]
#[ignore = "needs a card and the vision kit"]
fn gpu_vision_images_one_after_another() {
    let stream = stream();
    let mut alone = encoder(&stream, 2048, 2048, None);
    let (dot_grid, dot) = saved("dot");
    let dot_alone = encode(&mut alone, dot_grid, &dot);
    drop(alone);
    let mut encoder = encoder(&stream, 2048, 2048, None);
    let (grid, text) = saved("text");
    let first = encode(&mut encoder, grid, &text);
    let (gray_grid, gray) = saved("gray");
    encode(&mut encoder, gray_grid, &gray);
    assert!(
        encode(&mut encoder, dot_grid, &dot) == dot_alone,
        "dot after two others"
    );
    assert!(encode(&mut encoder, grid, &text) == first, "text again");
}

/// Free memory of the card every 10 ms while `work` runs: the least seen.
fn least_free(ctx: &Arc<CudaContext>, work: impl FnOnce()) -> usize {
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        let watcher = s.spawn(|| {
            let mut least = usize::MAX;
            while !done.load(Ordering::Relaxed) {
                least = least.min(ctx.mem_get_info().unwrap().0);
                std::thread::sleep(Duration::from_millis(10));
            }
            least.min(ctx.mem_get_info().unwrap().0)
        });
        work();
        done.store(true, Ordering::Relaxed);
        watcher.join().unwrap()
    })
}

#[test]
#[ignore = "needs a card and the vision kit"]
fn gpu_vision_time_and_memory_by_size() {
    // The sizes of `vision.py cost`, up to the largest image.
    let stream = stream();
    let ctx = stream.context().clone();
    let before = ctx.mem_get_info().unwrap().0;
    let mut encoder = encoder(&stream, 65_536, 2048, None);
    let loaded = ctx.mem_get_info().unwrap().0;
    let weights = encoder.weights().card_bytes() as usize;
    let work = encoder.work_bytes();
    println!(
        "MEMORY load took {} MiB of the card: weights {} MiB ({} MiB of tensors), work {} MiB claimed; limits {:?}",
        (before - loaded) >> 20,
        weights >> 20,
        encoder.weights().tensor_bytes >> 20,
        work >> 20,
        encoder.limits
    );
    // What a server reckons before it loads is what the load took.
    assert_eq!(encoder.config.card_bytes() as usize, weights);
    let workspace = work - encoder.limits.buffer_bytes(&encoder.config);
    assert!(
        [4 << 20, super::WORKSPACE_MOST].contains(&workspace),
        "work {work} B, of which {workspace} B are not in the plan"
    );
    for (gh, gw) in [
        (32, 32),
        (64, 64),
        (90, 90),
        (128, 128),
        (180, 182),
        (256, 256),
    ] {
        let patches = noise(gh, gw);
        let image = Image {
            grid: [1, gh, gw],
            patches: &patches,
        };
        let mut out = vec![0u16; image.tokens() * 2048];
        let mut seconds = 0.0;
        let least = least_free(&ctx, || {
            let began = Instant::now();
            assert_eq!(
                encoder
                    .encode(&image, &mut out, &AtomicBool::new(false))
                    .unwrap(),
                Encoded::Done
            );
            seconds = began.elapsed().as_secs_f64();
        });
        let attention = encoder.time_attention(0).unwrap();
        let product = encoder.time_product().unwrap();
        println!(
            "SIZE {:5} tokens {:6} patches: {seconds:.3} s; card {} MiB below the free memory after load; one attention launch {attention:.2} ms, fc1 of a row step {product:.2} ms",
            gh * gw / 4,
            gh * gw,
            (loaded.saturating_sub(least)) >> 20
        );
        assert!(out.iter().all(|&v| bf16_to_f32(v).is_finite()));
    }
    assert_eq!(
        ctx.mem_get_info().unwrap().0,
        loaded,
        "an image left memory behind"
    );
}

#[test]
#[ignore = "needs a card and the vision kit; writes the GELUs for a check by torch"]
fn gpu_vision_gelu_dump() {
    // RLLM_VISION_GELU_DUMP=FILE: the kernel's two GELUs over all 65,536 BF16 values, tanh then
    // erf, little endian, for tools that hold them to torch.
    let Some(path) = std::env::var_os("RLLM_VISION_GELU_DUMP") else {
        return;
    };
    let stream = stream();
    let mut encoder = encoder(&stream, 64, 64, Some(64));
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let mut bytes = Vec::new();
    for site in [super::Site::Block, super::Site::Merger] {
        for v in encoder.gelu_values(site, &all).unwrap() {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(path, bytes).unwrap();
}
