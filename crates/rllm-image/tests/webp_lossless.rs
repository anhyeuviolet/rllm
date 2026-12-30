//! The lossless Huffman groups of WebP: what libwebp's encoder writes, at every method and quality,
//! with and without a palette, as alpha of a lossy image and in animations, passes the check of
//! `rllm_image::vp8l` and decodes to its pixels; a file that asks for more groups than an image
//! needs is refused before libwebp allocates them.

mod writers;

use rllm_image::{Limits, decode, vp8l};

fn opaque(width: usize, height: usize) -> (Vec<u8>, Vec<u8>) {
    let rgb = writers::image(width, height, 3);
    let mut rgba = Vec::with_capacity(width * height * 4);
    for p in rgb.as_chunks::<3>().0 {
        rgba.extend_from_slice(&[p[0], p[1], p[2], 255]);
    }
    (rgb, rgba)
}

#[test]
fn what_libwebp_writes_passes_and_decodes_to_its_pixels() {
    let (w, h) = (640, 480);
    let (rgb, rgba) = opaque(w, h);
    let mut most = 0;
    for method in 0..=6 {
        for quality in [0.0, 50.0, 100.0] {
            let file = writers::webp(&rgba, w, h, true, method, quality);
            let groups =
                vp8l::groups(&file).unwrap_or_else(|e| panic!("m{method} q{quality}: {e}"));
            most = most.max(groups);
            let (_, image) = decode(&file, &Limits::default()).unwrap();
            assert!(image.data == rgb, "method {method} quality {quality}");
            println!("GROUPS lossless method {method} quality {quality}: {groups}");
        }
    }
    // The finer methods split the image into several groups: the meta-Huffman image was read.
    assert!(most > 1, "{most}");

    // Sixteen colours: the palette transform, which narrows the rows that follow.
    let mut palette = rgba.clone();
    for p in palette.as_chunks_mut::<4>().0 {
        p[0] &= 0xC0;
        p[1] &= 0xC0;
        p[2] = 0;
    }
    let file = writers::webp(&palette, w, h, true, 6, 100.0);
    assert!(vp8l::groups(&file).is_ok());
    decode(&file, &Limits::default()).unwrap();

    // Lossy with a lossless alpha plane, and animations.
    let alpha = writers::image(w, h, 4);
    let file = writers::webp(&alpha, w, h, false, 4, 75.0);
    assert!(file.windows(4).any(|c| c == b"ALPH"));
    println!("GROUPS lossy alpha: {}", vp8l::groups(&file).unwrap());
    decode(&file, &Limits::default()).unwrap();
    for lossless in [true, false] {
        let frames = vec![alpha.clone(), rgba.clone()];
        let file = writers::animated_webp(&frames, w, h, lossless);
        assert!(file.windows(4).any(|c| c == b"ANMF"));
        println!(
            "GROUPS animated lossless {lossless}: {}",
            vp8l::groups(&file).unwrap()
        );
        decode(&file, &Limits::default()).unwrap();
    }
}

#[test]
fn more_groups_than_an_image_needs_are_refused_before_libwebp_allocates_them() {
    // A hostile file: 65,536 groups at 1024 x 1024, 364 MiB in libwebp.
    let hostile = writers::webp_with_groups(1024, 65_536, 0);
    let refused = decode(&hostile, &Limits::default())
        .unwrap_err()
        .to_string();
    assert!(refused.contains("65536 Huffman groups"), "{refused}");
    // Group numbers past the tiles of the image: an encoder numbers what it uses from 0.
    let past = writers::webp_with_groups(64, 2, 1000);
    let refused = decode(&past, &Limits::default()).unwrap_err().to_string();
    assert!(
        refused.contains("1002 Huffman groups for 256 tiles"),
        "{refused}"
    );
    // As many as allowed: they decode.
    let most = writers::webp_with_groups(1024, vp8l::MAX_GROUPS as u32, 0);
    assert_eq!(vp8l::groups(&most).unwrap(), vp8l::MAX_GROUPS);
    decode(&most, &Limits::default()).unwrap();
    let few = writers::webp_with_groups(64, 200, 0);
    assert_eq!(vp8l::groups(&few).unwrap(), 200);
    decode(&few, &Limits::default()).unwrap();
}
