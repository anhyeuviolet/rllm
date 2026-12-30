//! JPEG kinds that Pillow cannot write (other sampling factors, YCCK, RGB without a transform,
//! arithmetic coding, restarts in rows, progressive gray), written with the same libjpeg so that
//! Pillow can judge them: `RLLM_IMAGE_JPEG_OUT=<dir> cargo test --test jpeg_kinds -- --ignored`,
//! then `tools/corpus.py ... <dir>`; the corpus test compares them like the rest.

use std::ffi::c_ulong;

use mozjpeg_sys as j;

struct Kind {
    name: String,
    width: usize,
    height: usize,
    /// (h, v) sampling of each component.
    sampling: Vec<(i32, i32)>,
    color: j::J_COLOR_SPACE,
    input: j::J_COLOR_SPACE,
    quality: i32,
    progressive: bool,
    arithmetic: bool,
    restart_rows: i32,
}

/// Smooth gradients with noise and a sharp edge, as in corpus.py.
fn pixels(w: usize, h: usize, channels: usize, seed: u64) -> Vec<u8> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as i32
    };
    let mut out = Vec::with_capacity(w * h * channels);
    for y in 0..h {
        for x in 0..w {
            let n = if (x / 8 + y / 8) % 3 == 0 {
                next() % 81 - 40
            } else {
                0
            };
            let base = [
                (x * 255 / (w - 1).max(1)) as i32 + n,
                (y * 255 / (h - 1).max(1)) as i32 - n,
                if (x as i32 - w as i32 / 2).pow(2) + (y as i32 - h as i32 / 3).pow(2)
                    < (w.min(h) as i32 / 3).pow(2)
                {
                    230
                } else {
                    ((x + 2 * y) * 3 % 256) as i32
                },
                ((x * y) % 256) as i32,
            ];
            for v in base.iter().take(channels) {
                out.push((*v).clamp(0, 255) as u8);
            }
        }
    }
    out
}

fn write(k: &Kind) -> Vec<u8> {
    unsafe {
        let mut err: j::jpeg_error_mgr = std::mem::zeroed();
        let mut c: j::jpeg_compress_struct = std::mem::zeroed();
        c.common.err = j::jpeg_std_error(&mut err);
        j::jpeg_create_compress(&mut c);
        let mut buf: *mut u8 = std::ptr::null_mut();
        let mut size: c_ulong = 0;
        j::jpeg_mem_dest(&mut c, &mut buf, &mut size);
        let channels = match k.input {
            j::J_COLOR_SPACE::JCS_GRAYSCALE => 1,
            j::J_COLOR_SPACE::JCS_CMYK => 4,
            _ => 3,
        };
        c.image_width = k.width as u32;
        c.image_height = k.height as u32;
        c.input_components = channels as i32;
        c.in_color_space = k.input;
        j::jpeg_c_set_int_param(
            &mut c,
            j::J_INT_PARAM::JINT_COMPRESS_PROFILE,
            j::JCP_FASTEST as i32,
        );
        j::jpeg_set_defaults(&mut c);
        j::jpeg_set_colorspace(&mut c, k.color);
        j::jpeg_set_quality(&mut c, k.quality, 1);
        for (i, &(h, v)) in k.sampling.iter().enumerate() {
            let comp = &mut *c.comp_info.add(i);
            comp.h_samp_factor = h;
            comp.v_samp_factor = v;
        }
        c.arith_code = k.arithmetic as j::boolean;
        c.restart_in_rows = k.restart_rows;
        if k.progressive {
            j::jpeg_simple_progression(&mut c);
        }
        j::jpeg_start_compress(&mut c, 1);
        let data = pixels(k.width, k.height, channels, (k.width * 7 + k.height) as u64);
        let stride = k.width * channels;
        while (c.next_scanline as usize) < k.height {
            let row = data[c.next_scanline as usize * stride..].as_ptr();
            let rows = [row];
            j::jpeg_write_scanlines(&mut c, rows.as_ptr(), 1);
        }
        j::jpeg_finish_compress(&mut c);
        let out = std::slice::from_raw_parts(buf, size as usize).to_vec();
        j::jpeg_destroy_compress(&mut c);
        out
    }
}

#[test]
#[ignore = "writes files for corpus.py"]
fn write_jpeg_kinds() {
    let Ok(out) = std::env::var("RLLM_IMAGE_JPEG_OUT") else {
        eprintln!("SKIPPED: set RLLM_IMAGE_JPEG_OUT");
        return;
    };
    let out = std::path::PathBuf::from(out);
    std::fs::create_dir_all(&out).unwrap();
    use j::J_COLOR_SPACE::*;
    let samplings: &[(&str, Vec<(i32, i32)>)] = &[
        ("440", vec![(1, 2), (1, 1), (1, 1)]),
        ("411", vec![(4, 1), (1, 1), (1, 1)]),
        ("410", vec![(4, 2), (1, 1), (1, 1)]),
        ("h3v1", vec![(3, 1), (1, 1), (1, 1)]),
        ("h1v3", vec![(1, 3), (1, 1), (1, 1)]),
        ("h3v2", vec![(3, 2), (1, 1), (1, 1)]),
        ("h2v2_h1v2", vec![(2, 2), (1, 2), (1, 1)]),
        ("chroma_bigger", vec![(1, 1), (2, 2), (2, 2)]),
        ("h2v4", vec![(2, 4), (1, 1), (1, 1)]),
        ("422", vec![(2, 1), (1, 1), (1, 1)]),
        ("420", vec![(2, 2), (1, 1), (1, 1)]),
        ("444", vec![(1, 1), (1, 1), (1, 1)]),
    ];
    let sizes = [(1, 1), (7, 5), (17, 9), (33, 31), (65, 47), (161, 97)];
    let mut kinds = Vec::new();
    for (si, (sname, s)) in samplings.iter().enumerate() {
        for (zi, &(w, h)) in sizes.iter().enumerate() {
            for (pi, &(progressive, arithmetic)) in
                [(false, false), (true, false), (false, true), (true, true)]
                    .iter()
                    .enumerate()
            {
                if (si + zi + pi) % 2 == 1 && (w, h) != (161, 97) {
                    continue;
                }
                kinds.push(Kind {
                    name: format!(
                        "ycc_{sname}_{w}x{h}_p{}_a{}.jpg",
                        progressive as u8, arithmetic as u8
                    ),
                    width: w,
                    height: h,
                    sampling: s.clone(),
                    color: JCS_YCbCr,
                    input: JCS_RGB,
                    quality: [30, 75, 92, 100][(si + zi) % 4],
                    progressive,
                    arithmetic,
                    restart_rows: 0,
                });
            }
        }
    }
    for (w, h) in [(17, 9), (161, 97)] {
        for (name, color, input, sampling) in [
            (
                "ycck",
                JCS_YCCK,
                JCS_CMYK,
                vec![(2, 2), (1, 1), (1, 1), (2, 2)],
            ),
            ("ycck_444", JCS_YCCK, JCS_CMYK, vec![(1, 1); 4]),
            ("cmyk_plain", JCS_CMYK, JCS_CMYK, vec![(1, 1); 4]),
            ("rgb_plain", JCS_RGB, JCS_RGB, vec![(1, 1); 3]),
            ("rgb_sub", JCS_RGB, JCS_RGB, vec![(2, 2), (1, 1), (1, 1)]),
            ("gray", JCS_GRAYSCALE, JCS_GRAYSCALE, vec![(1, 1)]),
            ("gray_h2v2", JCS_GRAYSCALE, JCS_GRAYSCALE, vec![(2, 2)]),
        ] {
            for (progressive, arithmetic) in [(false, false), (true, false), (false, true)] {
                kinds.push(Kind {
                    name: format!(
                        "{name}_{w}x{h}_p{}_a{}.jpg",
                        progressive as u8, arithmetic as u8
                    ),
                    width: w,
                    height: h,
                    sampling: sampling.clone(),
                    color,
                    input,
                    quality: 85,
                    progressive,
                    arithmetic,
                    restart_rows: 0,
                });
            }
        }
    }
    for rows in [1, 2, 5] {
        for (sname, s) in &samplings[9..12] {
            kinds.push(Kind {
                name: format!("rst_rows{rows}_{sname}.jpg"),
                width: 161,
                height: 97,
                sampling: s.clone(),
                color: JCS_YCbCr,
                input: JCS_RGB,
                quality: 80,
                progressive: false,
                arithmetic: rows == 2,
                restart_rows: rows,
            });
        }
    }
    for k in &kinds {
        std::fs::write(out.join(&k.name), write(k)).unwrap();
    }
    eprintln!("wrote {} JPEG files to {}", kinds.len(), out.display());
}
