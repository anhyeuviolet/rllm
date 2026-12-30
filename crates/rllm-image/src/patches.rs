//! Cutting the resized image into what the encoder's first layer reads, and the BF16 value of
//! each 8-bit level.

/// Pixels per side of a patch.
pub const PATCH: usize = 16;
/// Patches per side that one token merges.
pub const MERGE: usize = 2;
/// Frames per patch: an image stands twice.
pub const TEMPORAL: usize = 2;
/// Values per patch: 3 colours x 2 frames x 16 x 16.
pub const PATCH_VALUES: usize = 3 * TEMPORAL * PATCH * PATCH;

/// `patchify` of the image processor on HWC RGB pixels of `height` x `width` (multiples of 32):
/// patches in the order of the tokens, the four of a token together (row-major within the 2 x 2
/// group), and within a patch the order colour, frame, row, column.
pub fn patchify(rgb: &[u8], height: usize, width: usize) -> Vec<u8> {
    assert!(
        height.is_multiple_of(PATCH * MERGE) && width.is_multiple_of(PATCH * MERGE),
        "sides are multiples of 32"
    );
    assert_eq!(
        rgb.len(),
        height * width * 3,
        "RGB pixels of the given size"
    );
    let (gh, gw) = (height / PATCH, width / PATCH);
    let mut out = vec![0u8; gh * gw * PATCH_VALUES];
    let mut p = 0;
    for bh in 0..gh / MERGE {
        for bw in 0..gw / MERGE {
            for mh in 0..MERGE {
                for mw in 0..MERGE {
                    let (y0, x0) = ((bh * MERGE + mh) * PATCH, (bw * MERGE + mw) * PATCH);
                    let patch = &mut out[p * PATCH_VALUES..(p + 1) * PATCH_VALUES];
                    for c in 0..3 {
                        for py in 0..PATCH {
                            let row = (y0 + py) * width;
                            for px in 0..PATCH {
                                let v = rgb[(row + x0 + px) * 3 + c];
                                for t in 0..TEMPORAL {
                                    patch[((c * TEMPORAL + t) * PATCH + py) * PATCH + px] = v;
                                }
                            }
                        }
                    }
                    p += 1;
                }
            }
        }
    }
    out
}

/// float32 to BF16 with ties to even, as torch's `.to(torch.bfloat16)` (no NaN comes here).
const fn bf16_of(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits + 0x7FFF + lsb) >> 16) as u16
}

/// The value the encoder reads for an 8-bit level, as BF16 bits: (level - 127.5) / 127.5 in
/// float32 (`rescale_and_normalize` with mean = std = 0.5, both times 255), rounded to BF16.
pub const BF16_OF_LEVEL: [u16; 256] = {
    let mut t = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = bf16_of((i as f32 - 127.5) / 127.5);
        i += 1;
    }
    t
};

/// The float32 value before rounding to BF16, for checks.
pub fn f32_of_level(level: u8) -> f32 {
    (level as f32 - 127.5) / 127.5
}
