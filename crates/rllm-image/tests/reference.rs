//! The crate against the reference answers: what vLLM's own code made of the same images.
//!
//! Small copies of the reference data live in tests/fixtures, so these tests mean something
//! everywhere. Where the full data outside git is found (RLLM_VISION_REF, else
//! target/vision-kit/ref), they also compare against it byte for byte.

mod common;

use std::collections::BTreeMap;

use rllm_image::{
    BF16_OF_LEVEL, Grid, ImageError, Limits, PATCH_VALUES, decode, f32_of_level, image_id,
    over_white, patchify, prepare, resize_rgb, smart_resize, tokens_for,
};

fn json(path: &std::path::Path) -> serde_json::Value {
    serde_json::from_slice(
        &std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())),
    )
    .unwrap()
}

/// Size and token count of all 1,681 rows, refusals included.
#[test]
fn shapes_of_vision_shapes_json() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tools/target/ref/fixtures/vision_shapes.json");
    let rows = json(&path);
    let rows = rows["rows"].as_array().unwrap();
    assert_eq!(rows.len(), 1681);
    let mut refused = 0;
    for r in rows {
        let (h, w) = (r[0].as_u64().unwrap(), r[1].as_u64().unwrap());
        match (smart_resize(h, w), r[2].as_u64()) {
            (Ok((rh, rw)), Some(want_h)) => {
                assert_eq!((rh, rw), (want_h, r[3].as_u64().unwrap()), "{h} x {w}");
                let tokens = Grid::of(h, w).unwrap().tokens() as u64;
                assert_eq!(tokens, r[4].as_u64().unwrap(), "{h} x {w}");
                if w * h <= rllm_image::MAX_SOURCE_PIXELS {
                    assert_eq!(tokens_for(w, h).unwrap() as u64, tokens);
                }
            }
            (Err(ImageError::AspectRatio { .. }), None) => refused += 1,
            (got, want) => panic!("{h} x {w}: {got:?} against {want:?}"),
        }
    }
    eprintln!("1681 sizes, {refused} refused");
}

/// The values that the crate documentation names.
#[test]
fn tokens_of_common_sizes() {
    for (w, h, tokens) in [
        (64, 64, 64),
        (1280, 720, 880),
        (1920, 1080, 2040),
        (2560, 1440, 3600),
        (3840, 2160, 8160),
        (4096, 4096, 16384),
        (8000, 8000, 16384),
    ] {
        assert_eq!(tokens_for(w, h).unwrap(), tokens, "{w} x {h}");
        assert_eq!(tokens_for(h, w).unwrap(), tokens, "{h} x {w}");
    }
    // Python rounds 2.5 and 32.5 blocks to the even number.
    assert_eq!(smart_resize(80, 1040).unwrap(), (64, 1024));
    assert!(matches!(
        tokens_for(30_000, 30_000),
        Err(ImageError::TooManyPixels { .. })
    ));
    assert!(matches!(
        tokens_for(16, 3201),
        Err(ImageError::AspectRatio { .. })
    ));
    assert!(matches!(tokens_for(0, 5), Err(ImageError::ZeroSize)));
    // No overflow on any size: refused, or a size within the limits.
    assert!(matches!(
        tokens_for(u64::MAX, u64::MAX),
        Err(ImageError::TooManyPixels { .. })
    ));
    assert!(matches!(
        tokens_for(u64::MAX, 1),
        Err(ImageError::TooManyPixels { .. })
    ));
    assert!(matches!(
        smart_resize(u64::MAX, 1),
        Err(ImageError::AspectRatio { .. })
    ));
    let (h, w) = smart_resize(u64::MAX, u64::MAX).unwrap();
    assert!(
        h * w <= rllm_image::MAX_PIXELS && h % 32 == 0 && w % 32 == 0,
        "{h} x {w}"
    );
    let (h, w) = smart_resize(u64::MAX / 100, u64::MAX).unwrap();
    assert!(h * w <= rllm_image::MAX_PIXELS, "{h} x {w}");
}

/// The 256 values, bit for bit, as float32 and as BF16.
#[test]
fn bf16_table_bit_for_bit() {
    let t = common::safetensors(&common::fixtures().join("values.safetensors"), None);
    let (f, b) = (&t["float32"], &t["bf16"]);
    assert_eq!((f.dtype.as_str(), b.dtype.as_str()), ("F32", "BF16"));
    for level in 0..256 {
        let want_f = u32::from_le_bytes(f.data[level * 4..level * 4 + 4].try_into().unwrap());
        let want_b = u16::from_le_bytes(b.data[level * 2..level * 2 + 2].try_into().unwrap());
        assert_eq!(
            f32_of_level(level as u8).to_bits(),
            want_f,
            "float32 of {level}"
        );
        assert_eq!(BF16_OF_LEVEL[level], want_b, "BF16 of {level}");
    }
}

/// The drawn reference images of vision.py, as their PNG files: decoded, resized and cut, the
/// SHA-256 of the resized pixels and of the patches as `vision.py make` wrote them.
#[test]
fn reference_images_resized_and_patches() {
    let dir = common::fixtures().join("images");
    let want = json(&common::fixtures().join("cpu_images.json"));
    let tokens = json(&dir.join("images.json"));
    for (name, w) in want.as_object().unwrap() {
        let resized_sha = w["resized_sha256"].as_str().unwrap();
        let grid: Vec<u64> = w["grid_thw"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap())
            .collect();
        let (image, png_sha) = if name == "over" {
            // 6 MB as a file; it is vision.py's gradient(4200, 4100), drawn here.
            (gradient(4200, 4100), None)
        } else {
            let bytes = std::fs::read(dir.join(format!("{name}.png"))).unwrap();
            (
                decode(&bytes, &Limits::default()).unwrap().1,
                Some(common::sha256_hex(&bytes)),
            )
        };
        if let Some(sha) = png_sha {
            assert_eq!(
                sha,
                tokens[name]["sha256"].as_str().unwrap(),
                "{name}: the fixture file"
            );
        }
        let grid_of = Grid::of(image.height as u64, image.width as u64).unwrap();
        assert_eq!(
            vec![grid_of.t as u64, grid_of.h as u64, grid_of.w as u64],
            grid,
            "{name}"
        );
        assert_eq!(
            grid_of.tokens() as u64,
            tokens[name]["tokens"].as_u64().unwrap(),
            "{name}"
        );
        let (rh, rw) = (
            grid_of.resized_height() as usize,
            grid_of.resized_width() as usize,
        );
        let resized = resize_rgb(
            &image.data,
            image.height as usize,
            image.width as usize,
            rh,
            rw,
        );
        assert_eq!(
            common::sha256_hex(&resized),
            resized_sha,
            "{name}: resized pixels"
        );
        let patches = patchify(&resized, rh, rw);
        assert_eq!(patches.len(), grid_of.patches() * PATCH_VALUES);
        assert_eq!(
            common::sha256_hex(&patches),
            w["patches_sha256"].as_str().unwrap(),
            "{name}: patches"
        );
        // The id: the grid, then the resized pixels.
        let mut ided = Vec::new();
        for v in [grid_of.t, grid_of.h, grid_of.w] {
            ided.extend_from_slice(&v.to_le_bytes());
        }
        ided.extend_from_slice(&resized);
        assert_eq!(
            common::hex(&image_id(grid_of, &resized)),
            common::sha256_hex(&ided),
            "{name}: id"
        );
    }
}

/// `prepare` gives the same as the steps, and the id tells two images of one size apart.
#[test]
fn prepare_end_to_end() {
    let dir = common::fixtures().join("images");
    let want = json(&common::fixtures().join("cpu_images.json"));
    let a = prepare(&std::fs::read(dir.join("halves.png")).unwrap()).unwrap();
    assert_eq!(
        common::sha256_hex(&a.patches),
        want["halves"]["patches_sha256"].as_str().unwrap()
    );
    assert_eq!((a.grid, a.tokens()), (Grid { t: 1, h: 16, w: 16 }, 64));
    let bf16 = a.pixel_values_bf16();
    assert_eq!(bf16.len(), a.patches.len());
    assert!(
        bf16.iter()
            .zip(&a.patches)
            .all(|(&b, &p)| b == BF16_OF_LEVEL[p as usize])
    );
    let b = prepare(&std::fs::read(dir.join("dot.png")).unwrap()).unwrap();
    assert_eq!(a.grid, b.grid);
    assert_ne!(a.id, b.id, "same grid, other pixels, other id");
}

fn gradient(h: usize, w: usize) -> rllm_image::RgbImage {
    let mut data = Vec::with_capacity(h * w * 3);
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&[
                (x * 255 / (w - 1)) as u8,
                (y * 255 / (h - 1)) as u8,
                ((x + y) % 256) as u8,
            ]);
        }
    }
    rllm_image::RgbImage {
        width: w as u32,
        height: h as u32,
        data,
    }
}

/// The full data: input pixels, resized pixels and patches of `vision.py make`, byte for byte, for
/// the ten images; the float32 pixel values bit for bit where saved.
#[test]
fn cpu_reference_byte_for_byte() {
    let Some(r) = common::vision_ref() else {
        return;
    };
    let mut seen = 0;
    for entry in std::fs::read_dir(r.join("cpu")).unwrap() {
        let dir = entry.unwrap().path();
        let file = dir.join("pixels.safetensors");
        if !file.exists() {
            continue;
        }
        let name = dir.file_name().unwrap().to_string_lossy().to_string();
        let t = common::safetensors(&file, None);
        let input = &t["input"];
        let (h, w, c) = (input.shape[0], input.shape[1], input.shape[2]);
        // vision.py's to_rgb: grey repeated, alpha over white.
        let rgb = match c {
            1 => input.data.iter().flat_map(|&v| [v, v, v]).collect(),
            3 => input.data.clone(),
            _ => over_white(input.data.clone()),
        };
        let grid = Grid::of(h as u64, w as u64).unwrap();
        let g: Vec<i64> = t["grid_thw"]
            .data
            .chunks(8)
            .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!(
            g,
            vec![grid.t as i64, grid.h as i64, grid.w as i64],
            "{name}: grid"
        );
        let (rh, rw) = (
            grid.resized_height() as usize,
            grid.resized_width() as usize,
        );
        assert_eq!(t["resized"].shape, vec![rh, rw, 3], "{name}");
        let resized = resize_rgb(&rgb, h, w, rh, rw);
        let (px, most) = common::differences(&resized, &t["resized"].data);
        assert_eq!(
            (px, most),
            (0, 0),
            "{name}: resized pixels that differ, largest difference"
        );
        let patches = patchify(&resized, rh, rw);
        assert!(patches == t["patches_u8"].data, "{name}: patches");
        if let Some(pv) = t.get("pixel_values") {
            for (i, (&p, b)) in patches.iter().zip(pv.data.chunks(4)).enumerate() {
                let want = u32::from_le_bytes(b.try_into().unwrap());
                assert_eq!(f32_of_level(p).to_bits(), want, "{name}: pixel value {i}");
            }
        }
        seen += 1;
    }
    assert_eq!(seen, 10, "ten reference images");
}

/// The 29 files, decoded as the service does. In the fixtures as files and SHA-256 of the right
/// pixels; against FILE.rgb itself where the full data is there.
#[test]
fn reference_files() {
    let dir = common::fixtures().join("files");
    let manifest = json(&dir.join("files.json"));
    let full = common::vision_ref().map(|r| r.join("files"));
    let mut outcome = BTreeMap::new();
    for (name, e) in manifest["files"].as_object().unwrap() {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        assert_eq!(
            common::sha256_hex(&bytes),
            e["sha256"].as_str().unwrap(),
            "{name}: fixture"
        );
        let ours = decode(&bytes, &Limits::default());
        let verdict = match (e.get("error"), ours) {
            (Some(_), Err(err)) => format!("refused, as Pillow: {err}"),
            (Some(err), Ok(_)) => panic!("{name}: Pillow says {err}, we accept"),
            (None, Err(ImageError::UnsupportedFormat(f)))
                if matches!(name.as_str(), "plain.bmp" | "plain.tiff") =>
            {
                format!("refused on purpose: {f}")
            }
            (None, Err(err)) => panic!("{name}: we refuse: {err}"),
            (None, Ok((_, image))) => {
                assert_eq!(image.width as u64, e["width"].as_u64().unwrap(), "{name}");
                assert_eq!(image.height as u64, e["height"].as_u64().unwrap(), "{name}");
                if name == "gray16.png" {
                    // Pillow clips 16-bit grey at 255; this crate takes the high byte.
                    let (clipped, high): (Vec<u8>, Vec<u8>) = (0..96 * 160)
                        .map(|i| {
                            let v = (i % 160) * 65535 / 159;
                            (v.min(255) as u8, (v >> 8) as u8)
                        })
                        .unzip();
                    let rgb = |v: &[u8]| v.iter().flat_map(|&g| [g, g, g]).collect::<Vec<u8>>();
                    assert_eq!(
                        common::sha256_hex(&rgb(&clipped)),
                        e["rgb_sha256"].as_str().unwrap(),
                        "Pillow's clip"
                    );
                    assert!(image.data == rgb(&high), "gray16: the high byte");
                    "differs on purpose: the high byte, Pillow clips".to_string()
                } else {
                    assert_eq!(
                        common::sha256_hex(&image.data),
                        e["rgb_sha256"].as_str().unwrap(),
                        "{name}"
                    );
                    if let Some(f) = &full {
                        let want = std::fs::read(f.join(format!("{name}.rgb"))).unwrap();
                        assert_eq!(
                            common::differences(&image.data, &want),
                            (0, 0),
                            "{name} against FILE.rgb"
                        );
                    }
                    "same bytes".to_string()
                }
            }
        };
        outcome.insert(name.clone(), verdict);
    }
    assert_eq!(outcome.len(), 29);
    for (n, v) in &outcome {
        eprintln!("{n:20} {v}");
    }
}

/// The resize against torch on formula images, kept as SHA-256 (tests/fixtures/torch_resize.json,
/// written by torch 2.14 with F.interpolate as vision.py's resize_torch).
#[test]
fn resize_against_torch_fixture() {
    let t = json(&common::fixtures().join("torch_resize.json"));
    let mut n = 0;
    for c in t["cases"].as_array().unwrap() {
        let (ih, iw, oh, ow) = (
            c[1].as_u64().unwrap() as usize,
            c[2].as_u64().unwrap() as usize,
            c[3].as_u64().unwrap() as usize,
            c[4].as_u64().unwrap() as usize,
        );
        let input = match c[0].as_str().unwrap() {
            "gradient" => gradient_any(ih, iw),
            _ => steps(ih, iw),
        };
        let out = resize_rgb(&input, ih, iw, oh, ow);
        assert_eq!(common::sha256_hex(&out), c[5].as_str().unwrap(), "{c}");
        n += 1;
    }
    assert_eq!(n, 800);
}

fn gradient_any(h: usize, w: usize) -> Vec<u8> {
    let mut d = Vec::with_capacity(h * w * 3);
    for y in 0..h {
        for x in 0..w {
            d.extend_from_slice(&[
                (x * 255 / (w - 1).max(1)) as u8,
                (y * 255 / (h - 1).max(1)) as u8,
                ((x + y) % 256) as u8,
            ]);
        }
    }
    d
}

fn steps(h: usize, w: usize) -> Vec<u8> {
    let mut d = Vec::with_capacity(h * w * 3);
    for y in 0..h {
        for x in 0..w {
            let r = if (x / 3 + y / 5) % 2 == 1 { 255 } else { 0 };
            d.extend_from_slice(&[r, ((x * 7 + y * 13) % 256) as u8, 255 - r]);
        }
    }
    d
}

/// The resize against torch on 4,000 random cases outside git (torchdiff.py), when present.
#[test]
fn resize_against_torch_random() {
    let Some(path) = common::find_file("RLLM_TORCH_RESIZE", "target/rllm-image/torch_resize.bin")
    else {
        eprintln!("SKIPPED: no torch_resize.bin; run tools/torchdiff.py and set RLLM_TORCH_RESIZE");
        return;
    };
    let b = std::fs::read(&path).unwrap();
    let (mut at, mut cases, mut bad) = (0, 0, Vec::new());
    while at < b.len() {
        let v: Vec<usize> = (0..4)
            .map(|i| u32::from_le_bytes(b[at + 4 * i..at + 4 * i + 4].try_into().unwrap()) as usize)
            .collect();
        at += 16;
        let (ih, iw, oh, ow) = (v[0], v[1], v[2], v[3]);
        let input = &b[at..at + ih * iw * 3];
        at += ih * iw * 3;
        let want = &b[at..at + oh * ow * 3];
        at += oh * ow * 3;
        let out = resize_rgb(input, ih, iw, oh, ow);
        if out != want {
            bad.push(format!(
                "{ih}x{iw} -> {oh}x{ow}: {:?}",
                common::differences(&out, want)
            ));
        }
        cases += 1;
    }
    eprintln!("{cases} torch cases, {} differ", bad.len());
    assert!(bad.is_empty(), "{bad:?}");
}
