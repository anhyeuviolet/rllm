//! The EXIF orientation as Pillow 11 reads it (`Image.getexif`, `TiffImagePlugin`), and the turn
//! that `ImageOps.exif_transpose` makes of it. vLLM ignores every error on the way, so a broken
//! EXIF block means: not turned.
//!
//! Follows code of Pillow, MIT-CMU: see `THIRD_PARTY_NOTICES.md`.

/// Orientation 1 to 8; 1 leaves the image as it is.
pub(crate) fn orientation(exif: Option<&[u8]>, xmp: Option<&[u8]>) -> u8 {
    let tag = match exif {
        Some(data) => match exif_orientation(data) {
            Ok(tag) => tag,
            // Pillow raised while reading: nothing is turned and XMP is not looked at.
            Err(()) => return 1,
        },
        None => None,
    };
    let value = match tag {
        Some(value) => value,
        None => xmp.and_then(xmp_orientation),
    };
    match value {
        Some(v @ 2..=8) => v as u8,
        _ => 1,
    }
}

/// The value of the orientation tag: `Ok(None)` if there is no such tag, `Ok(Some(None or a
/// number that is no whole number))` if there is one that turns nothing, `Err` if Pillow raises.
fn exif_orientation(mut data: &[u8]) -> Result<Option<Option<i64>>, ()> {
    while data.starts_with(b"Exif\0\0") {
        data = &data[6..];
    }
    if data.is_empty() {
        return Ok(None);
    }
    let head = &data[..data.len().min(8)];
    const PREFIXES: [&[u8]; 6] = [
        b"MM\x00\x2a",
        b"II\x2a\x00",
        b"MM\x2a\x00",
        b"II\x00\x2a",
        b"MM\x00\x2b",
        b"II\x2b\x00",
    ];
    if head.len() < 4 || !PREFIXES.contains(&&head[..4]) {
        return Err(());
    }
    let big = head[0] == b'M';
    // BigTIFF wants 16 bytes of header but Pillow gives it 8, and fails.
    if head[2] == 43 || head.len() < 8 {
        return Err(());
    }
    let u16_at = |at: usize| -> Option<u16> {
        let b = data.get(at..at + 2)?;
        Some(if big {
            u16::from_be_bytes([b[0], b[1]])
        } else {
            u16::from_le_bytes([b[0], b[1]])
        })
    };
    let u32_of = |b: &[u8]| -> u32 {
        let b = [b[0], b[1], b[2], b[3]];
        if big {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        }
    };
    let next = u32_of(&head[4..8]) as usize;
    // Entries Pillow keeps: (type, data) of the last orientation tag.
    let mut found: Option<(u16, &[u8])> = None;
    let Some(count) = u16_at(next) else {
        return Ok(None);
    };
    let mut at = next + 2;
    for _ in 0..count {
        let Some(entry) = data.get(at..at + 12) else {
            break;
        };
        at += 12;
        let tag = if big {
            u16::from_be_bytes([entry[0], entry[1]])
        } else {
            u16::from_le_bytes([entry[0], entry[1]])
        };
        let typ = if big {
            u16::from_be_bytes([entry[2], entry[3]])
        } else {
            u16::from_le_bytes([entry[2], entry[3]])
        };
        let n = u32_of(&entry[4..8]) as u64;
        let unit: u64 = match typ {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 | 13 => 4,
            5 | 10 | 12 | 16 => 8,
            _ => continue,
        };
        let size = n * unit;
        let value: &[u8] = if size > 4 {
            let offset = u32_of(&entry[8..12]) as u64;
            match data
                .get(offset as usize..)
                .and_then(|rest| rest.get(..size as usize))
            {
                Some(v) if offset + size <= data.len() as u64 => v,
                // A short read stops Pillow's reading, keeping the tags so far.
                _ => break,
            }
        } else {
            &entry[8..8 + size as usize]
        };
        if value.is_empty() {
            continue;
        }
        if tag == 0x0112 {
            found = Some((typ, value));
        }
    }
    let Some((typ, v)) = found else {
        return Ok(None);
    };
    let i16_of = |b: &[u8]| {
        if big {
            i16::from_be_bytes([b[0], b[1]])
        } else {
            i16::from_le_bytes([b[0], b[1]])
        }
    };
    let i32_of = |b: &[u8]| u32_of(b) as i32;
    let u64_of = |b: &[u8]| {
        let a: [u8; 8] = b[..8].try_into().unwrap_or([0; 8]);
        if big {
            u64::from_be_bytes(a)
        } else {
            u64::from_le_bytes(a)
        }
    };
    let whole_f64 = |x: f64| {
        if x.fract() == 0.0 && x.abs() < 1e18 {
            Some(x as i64)
        } else {
            None
        }
    };
    let ratio = |num: i64, den: i64| {
        if den != 0 && num % den == 0 {
            Some(num / den)
        } else {
            None
        }
    };
    let value = match typ {
        // Bytes, text and undefined stay bytes or text in Pillow: they equal no number.
        1 | 2 | 7 => None,
        3 => Some(u16_at_slice(v, big) as i64),
        4 | 13 => Some(u32_of(v) as i64),
        6 => Some(v[0] as i8 as i64),
        8 => Some(i16_of(v) as i64),
        9 => Some(i32_of(v) as i64),
        16 => Some(u64_of(v) as i64),
        11 => whole_f64(f32::from_bits(u32_of(v)) as f64),
        12 => whole_f64(f64::from_bits(u64_of(v))),
        5 => ratio(u32_of(&v[0..4]) as i64, u32_of(&v[4..8]) as i64),
        10 => ratio(i32_of(&v[0..4]) as i64, i32_of(&v[4..8]) as i64),
        _ => None,
    };
    Ok(Some(value))
}

fn u16_at_slice(v: &[u8], big: bool) -> u16 {
    if big {
        u16::from_be_bytes([v[0], v[1]])
    } else {
        u16::from_le_bytes([v[0], v[1]])
    }
}

/// Pillow's fallback: the first `tiff:Orientation(="|>)([0-9])` in the XMP text.
fn xmp_orientation(xmp: &[u8]) -> Option<i64> {
    const KEY: &[u8] = b"tiff:Orientation";
    let mut from = 0;
    while let Some(i) = find(&xmp[from..], KEY) {
        let after = from + i + KEY.len();
        let rest = &xmp[after..];
        let digit_at = if rest.starts_with(b"=\"") {
            Some(2)
        } else if rest.starts_with(b">") {
            Some(1)
        } else {
            None
        };
        if let Some(d) = digit_at
            && let Some(&c) = rest.get(d)
            && c.is_ascii_digit()
        {
            return Some((c - b'0') as i64);
        }
        from = from + i + 1;
    }
    None
}

pub(crate) fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || hay.len() < needle.len() {
        return None;
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Turns interleaved pixels as `exif_transpose` does for `orientation`. Returns the new size.
pub(crate) fn transpose(
    data: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    orientation: u8,
) -> (Vec<u8>, usize, usize) {
    let swap = orientation >= 5;
    let (ow, oh) = if swap {
        (height, width)
    } else {
        (width, height)
    };
    let mut out = vec![0u8; data.len()];
    for y in 0..oh {
        for x in 0..ow {
            // The source pixel of output (x, y), for Pillow's seven transposes.
            let (sx, sy) = match orientation {
                2 => (width - 1 - x, y),              // FLIP_LEFT_RIGHT
                3 => (width - 1 - x, height - 1 - y), // ROTATE_180
                4 => (x, height - 1 - y),             // FLIP_TOP_BOTTOM
                5 => (y, x),                          // TRANSPOSE
                6 => (y, height - 1 - x),             // ROTATE_270
                7 => (width - 1 - y, height - 1 - x), // TRANSVERSE
                8 => (width - 1 - y, x),              // ROTATE_90
                _ => (x, y),
            };
            let s = (sy * width + sx) * channels;
            let d = (y * ow + x) * channels;
            out[d..d + channels].copy_from_slice(&data[s..s + channels]);
        }
    }
    (out, ow, oh)
}
