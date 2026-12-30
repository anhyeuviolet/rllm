//! Files the tests write with the same libraries that decode them (libjpeg, libwebp) or by hand
//! (GIF, a hostile lossless WebP): large and real, so that what decoding them takes is measured
//! rather than refused from a header.
#![allow(dead_code)]

use std::collections::HashMap;
use std::ffi::c_ulong;

use libwebp_sys as w;
use mozjpeg_sys as j;

/// One row of smooth gradients with noise and a sharp edge, as in corpus.py: a photo would
/// compress like this, a flat colour would not exercise the decoders.
pub fn row(width: usize, height: usize, y: usize, channels: usize, out: &mut Vec<u8>) {
    let mut s = (y as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 33) as i32
    };
    for x in 0..width {
        let n = if (x / 8 + y / 8).is_multiple_of(3) {
            next() % 81 - 40
        } else {
            0
        };
        let base = [
            (x * 255 / (width - 1).max(1)) as i32 + n,
            (y * 255 / (height - 1).max(1)) as i32 - n,
            if (x as i64 - width as i64 / 2).pow(2) + (y as i64 - height as i64 / 3).pow(2)
                < (width.min(height) as i64 / 3).pow(2)
            {
                230
            } else {
                ((x + 2 * y) * 3 % 256) as i32
            },
            // Alpha, where there is one: mostly opaque, with a soft edge.
            255 - ((x * y) % 256) as i32 / 4,
        ];
        for v in base.iter().take(channels) {
            out.push((*v).clamp(0, 255) as u8);
        }
    }
}

pub fn image(width: usize, height: usize, channels: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height * channels);
    for y in 0..height {
        row(width, height, y, channels, &mut out);
    }
    out
}

#[derive(Clone, Copy)]
pub enum JpegKind {
    Baseline,
    Progressive,
    Cmyk,
}

/// A JPEG of `width` x `height`, written row by row so that the image is never whole in memory
/// (a progressive file keeps its coefficients in the encoder).
pub fn jpeg(width: usize, height: usize, kind: JpegKind) -> Vec<u8> {
    let channels = match kind {
        JpegKind::Cmyk => 4,
        _ => 3,
    };
    unsafe {
        let mut err: j::jpeg_error_mgr = std::mem::zeroed();
        let mut c: j::jpeg_compress_struct = std::mem::zeroed();
        c.common.err = j::jpeg_std_error(&mut err);
        j::jpeg_create_compress(&mut c);
        let mut buf: *mut u8 = std::ptr::null_mut();
        let mut size: c_ulong = 0;
        j::jpeg_mem_dest(&mut c, &mut buf, &mut size);
        c.image_width = width as u32;
        c.image_height = height as u32;
        c.input_components = channels as i32;
        c.in_color_space = match kind {
            JpegKind::Cmyk => j::J_COLOR_SPACE::JCS_CMYK,
            _ => j::J_COLOR_SPACE::JCS_RGB,
        };
        j::jpeg_c_set_int_param(
            &mut c,
            j::J_INT_PARAM::JINT_COMPRESS_PROFILE,
            j::JCP_FASTEST as i32,
        );
        j::jpeg_set_defaults(&mut c);
        j::jpeg_set_quality(&mut c, 90, 1);
        if let JpegKind::Progressive = kind {
            j::jpeg_simple_progression(&mut c);
        }
        j::jpeg_start_compress(&mut c, 1);
        let mut line = Vec::with_capacity(width * channels);
        while (c.next_scanline as usize) < height {
            line.clear();
            row(width, height, c.next_scanline as usize, channels, &mut line);
            let rows = [line.as_ptr()];
            j::jpeg_write_scanlines(&mut c, rows.as_ptr(), 1);
        }
        j::jpeg_finish_compress(&mut c);
        // The buffer of jpeg_mem_dest is left to the end of the test process, as in jpeg_kinds.
        let out = std::slice::from_raw_parts(buf, size as usize).to_vec();
        j::jpeg_destroy_compress(&mut c);
        out
    }
}

fn picture(rgba: &[u8], width: usize, height: usize) -> w::WebPPicture {
    let mut p = w::WebPPicture::new().unwrap();
    p.use_argb = 1;
    p.width = width as i32;
    p.height = height as i32;
    assert!(unsafe { w::WebPPictureImportRGBA(&mut p, rgba.as_ptr(), (width * 4) as i32) } != 0);
    p
}

/// A still WebP of RGBA pixels: lossless at `method` (0 to 6) and `quality`, or lossy at
/// `quality` (its alpha lossless, libwebp's default).
pub fn webp(
    rgba: &[u8],
    width: usize,
    height: usize,
    lossless: bool,
    method: i32,
    quality: f32,
) -> Vec<u8> {
    let mut config = w::WebPConfig::new().unwrap();
    config.lossless = lossless as i32;
    config.method = method;
    config.quality = quality;
    let mut p = picture(rgba, width, height);
    unsafe {
        let mut writer: w::WebPMemoryWriter = std::mem::zeroed();
        w::WebPMemoryWriterInit(&mut writer);
        p.writer = Some(w::WebPMemoryWrite);
        p.custom_ptr = (&mut writer as *mut w::WebPMemoryWriter).cast();
        assert!(w::WebPEncode(&config, &mut p) != 0, "WebPEncode");
        let out = std::slice::from_raw_parts(writer.mem, writer.size).to_vec();
        w::WebPMemoryWriterClear(&mut writer);
        w::WebPPictureFree(&mut p);
        out
    }
}

/// An animated WebP of `frames` RGBA frames, lossless or lossy.
pub fn animated_webp(frames: &[Vec<u8>], width: usize, height: usize, lossless: bool) -> Vec<u8> {
    unsafe {
        let mut options: w::WebPAnimEncoderOptions = std::mem::zeroed();
        assert!(
            w::WebPAnimEncoderOptionsInitInternal(&mut options, w::WEBP_MUX_ABI_VERSION as i32)
                != 0
        );
        let enc = w::WebPAnimEncoderNewInternal(
            width as i32,
            height as i32,
            &options,
            w::WEBP_MUX_ABI_VERSION as i32,
        );
        assert!(!enc.is_null());
        let mut config = w::WebPConfig::new().unwrap();
        config.lossless = lossless as i32;
        config.quality = 75.0;
        for (i, rgba) in frames.iter().enumerate() {
            let mut p = picture(rgba, width, height);
            assert!(w::WebPAnimEncoderAdd(enc, &mut p, i as i32 * 100, &config) != 0);
            w::WebPPictureFree(&mut p);
        }
        w::WebPAnimEncoderAdd(
            enc,
            std::ptr::null_mut(),
            frames.len() as i32 * 100,
            &config,
        );
        let mut data = w::WebPData::default();
        assert!(w::WebPAnimEncoderAssemble(enc, &mut data) != 0);
        let out = std::slice::from_raw_parts(data.bytes, data.size).to_vec();
        w::WebPDataClear(&mut data);
        w::WebPAnimEncoderDelete(enc);
        out
    }
}

/// LZW of GIF over `pixels`, codes of at most 12 bits, in data blocks.
fn lzw(pixels: impl Iterator<Item = u8>, out: &mut Vec<u8>) {
    const CLEAR: u32 = 256;
    out.push(8);
    let mut data = Vec::new();
    let (mut acc, mut n) = (0u64, 0u32);
    let mut put = |code: u32, size: u32, data: &mut Vec<u8>| {
        acc |= (code as u64) << n;
        n += size;
        while n >= 8 {
            data.push(acc as u8);
            acc >>= 8;
            n -= 8;
        }
    };
    let mut table: HashMap<(u32, u8), u32> = HashMap::new();
    let (mut next, mut size) = (258u32, 9u32);
    put(CLEAR, size, &mut data);
    let mut prefix: Option<u32> = None;
    for p in pixels {
        let Some(pre) = prefix else {
            prefix = Some(p as u32);
            continue;
        };
        if let Some(&code) = table.get(&(pre, p)) {
            prefix = Some(code);
            continue;
        }
        put(pre, size, &mut data);
        if next < 4096 {
            table.insert((pre, p), next);
            next += 1;
            if next > (1 << size) && size < 12 {
                size += 1;
            }
        } else {
            put(CLEAR, size, &mut data);
            table.clear();
            next = 258;
            size = 9;
        }
        prefix = Some(p as u32);
    }
    if let Some(pre) = prefix {
        put(pre, size, &mut data);
    }
    put(257, size, &mut data);
    if n > 0 {
        data.push(acc as u8);
    }
    for block in data.chunks(255) {
        out.push(block.len() as u8);
        out.extend_from_slice(block);
    }
    out.push(0);
}

/// An animated GIF of `frames` frames of `width` x `height` over 256 colours.
pub fn animated_gif(width: u16, height: u16, frames: usize) -> Vec<u8> {
    let mut f = b"GIF89a".to_vec();
    f.extend_from_slice(&width.to_le_bytes());
    f.extend_from_slice(&height.to_le_bytes());
    f.extend_from_slice(&[0xF7, 0, 0]);
    for i in 0..256u32 {
        f.extend_from_slice(&[i as u8, (i * 7) as u8, (255 - i) as u8]);
    }
    f.extend_from_slice(b"\x21\xFF\x0BNETSCAPE2.0\x03\x01\x00\x00\x00");
    let (wd, ht) = (width as usize, height as usize);
    for k in 0..frames {
        f.extend_from_slice(&[0x21, 0xF9, 4, 0, 10, 0, 0, 0]);
        f.push(0x2C);
        f.extend_from_slice(&[0, 0, 0, 0]);
        f.extend_from_slice(&width.to_le_bytes());
        f.extend_from_slice(&height.to_le_bytes());
        f.push(0);
        let pixels = (0..ht).flat_map(move |y| {
            (0..wd).map(move |x| ((x / 24 + y / 16 + k) % 61 + (x * y / 4096) % 7) as u8)
        });
        lzw(pixels, &mut f);
    }
    f.push(0x3B);
    f
}

/// Bits of a VP8L stream, least significant first.
struct Bits {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl Bits {
    fn put(&mut self, value: u32, bits: u32) {
        self.acc |= (value as u64) << self.n;
        self.n += bits;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    /// A prefix code: its first bit in the stream is its most significant.
    fn code(&mut self, code: u32, length: u32) {
        for i in (0..length).rev() {
            self.put((code >> i) & 1, 1);
        }
    }
    /// A simple code of one symbol (0 bits to read it).
    fn one(&mut self, symbol: u32) {
        self.put(1, 1);
        self.put(0, 1);
        self.put(0, 1);
        self.put(symbol, 1);
    }
    /// A normal code giving symbols 0..256 of `alphabet` the length 8, the rest 0.
    fn all_eight(&mut self, alphabet: u32) {
        const ORDER: [u32; 19] = [
            17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        ];
        self.put(0, 1);
        let num = ORDER.iter().position(|&s| s == 8).unwrap() as u32 + 1;
        self.put(num - 4, 4);
        for &s in &ORDER[..num as usize] {
            self.put(if s == 0 || s == 8 { 1 } else { 0 }, 3);
        }
        self.put(0, 1);
        for s in 0..alphabet {
            self.code(if s < 256 { 1 } else { 0 }, 1);
        }
    }
    fn done(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.out.push(self.acc as u8);
        }
        self.out.extend_from_slice(&[0; 16]);
        self.out
    }
}

/// A lossless WebP of `side` x `side` whose meta-Huffman image (tiles of 4 x 4) uses `groups`
/// groups, each of five trivial codes: a few hundred KB for 65,536 of them, on which libwebp
/// allocates some 1.3 GB at a colour cache of 11 bits, 770 MB without one. `numbered_from`
/// shifts the group indices, so that some are never used.
pub fn webp_with_groups(side: u32, groups: u32, numbered_from: u32) -> Vec<u8> {
    let tiles_side = side / 4;
    let tiles = tiles_side * tiles_side;
    let mut b = Bits {
        out: Vec::new(),
        acc: 0,
        n: 0,
    };
    b.put(0x2F, 8);
    b.put(side - 1, 14);
    b.put(side - 1, 14);
    b.put(1, 1);
    b.put(0, 3);
    b.put(0, 1); // no transform
    b.put(0, 1); // no colour cache
    b.put(1, 1); // meta-Huffman codes
    b.put(0, 3); // tiles of 4 x 4
    // The entropy image: no colour cache, five codes; each tile names its group in red, green.
    b.put(0, 1);
    b.all_eight(256 + 24);
    b.all_eight(256);
    b.one(0);
    b.one(0);
    b.one(0);
    for i in 0..tiles {
        let g = numbered_from + i % groups;
        b.code(g & 0xFF, 8);
        b.code(g >> 8, 8);
    }
    for _ in 0..(numbered_from + groups) {
        for _ in 0..5 {
            b.one(0);
        }
    }
    let data = b.done();
    let mut chunk = b"VP8L".to_vec();
    chunk.extend_from_slice(&(data.len() as u32).to_le_bytes());
    chunk.extend_from_slice(&data);
    if data.len() % 2 == 1 {
        chunk.push(0);
    }
    let mut riff = b"RIFF".to_vec();
    riff.extend_from_slice(&(4 + chunk.len() as u32).to_le_bytes());
    riff.extend_from_slice(b"WEBP");
    riff.extend_from_slice(&chunk);
    riff
}
