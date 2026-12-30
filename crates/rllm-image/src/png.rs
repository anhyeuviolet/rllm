//! PNG with the rules of Pillow 11's `PngImagePlugin`, decoded here (zlib by miniz_oxide).
//!
//! What Pillow does and so this does too: chunks before the image data have their CRC checked,
//! the image data and what follows do not; the image data runs through consecutive IDAT chunks;
//! once every row is decoded zlib is only followed as far as it goes without more output (the
//! end of the block and the Adler-32 right after it); chunks after the image data are read up to
//! IEND but may be cut off. Samples of 16 bits are taken by their high byte, as Pillow does for
//! colour; Pillow clips 16-bit grey at 255 instead, which differs on purpose. Where Pillow's
//! decoder reports an error after part of the image (bad filter, bad zlib data, zlib data that ends
//! early), vLLM keeps the part; here it is refused.
//!
//! Follows code of Pillow, MIT-CMU: see `THIRD_PARTY_NOTICES.md`.

use miniz_oxide::inflate::stream::{InflateState, inflate};
use miniz_oxide::{DataFormat, MZError, MZFlush, MZStatus};

use crate::error::ImageError;
use crate::{Decoded, exif};

pub(crate) const MAGIC: &[u8] = b"\x89PNG\r\n\x1a\n";

/// Pillow's limit for one zTXt or iTXt text after decompression (`MAX_TEXT_CHUNK`).
const MAX_TEXT_CHUNK: usize = 1 << 20;

/// The modes Pillow gives each bit depth and colour type.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    /// 1-bit grey, values 0 or 255.
    One,
    /// Grey of 2, 4 or 8 bits, scaled to 8.
    L,
    /// 16-bit grey.
    I16,
    Rgb,
    P,
    La,
    Rgba,
}

#[derive(Clone, Debug)]
enum Transparency {
    /// One fully transparent palette entry.
    Index(usize),
    /// Alpha per palette entry, from the first.
    Alphas(Vec<u8>),
    /// A grey value, compared as Pillow does with the converted 8-bit value (16-bit grey: with the
    /// sample itself).
    Gray(u32),
    /// An RGB value, compared with the converted 8-bit values.
    Rgb(u32, u32, u32),
}

#[derive(Default)]
struct Text {
    /// Pillow's `info["exif"]`: `Ok(bytes)`, or `Err` when it is text and reading it fails.
    exif: Option<Result<Vec<u8>, ()>>,
    raw_profile: Option<Vec<u8>>,
    xmp: Option<Vec<u8>>,
}

struct Head {
    width: u32,
    height: u32,
    depth: u8,
    color: u8,
    mode: Option<Mode>,
    interlaced: bool,
    palette: Option<Vec<u8>>,
    trns: Option<Transparency>,
    text: Text,
    /// The first frame of an APNG, when an fcTL comes before the image data.
    bbox: Option<(u32, u32, u32, u32)>,
    frames: Option<u32>,
    default_image: bool,
    /// Where the first IDAT chunk starts (its length field).
    idat: usize,
}

fn be32(b: &[u8], at: usize) -> u32 {
    u32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// A chunk as Pillow's `PngStream.read` and `_safe_read` see it.
struct Chunk<'a> {
    kind: [u8; 4],
    /// The data, cut short where the file ends.
    data: &'a [u8],
    whole: bool,
    /// Offset after the data, where the CRC is.
    end: usize,
}

/// The chunk at `at`; `None` where 8 bytes of header are not there or the name is no name.
fn chunk(b: &[u8], at: usize) -> Option<Chunk<'_>> {
    let head = b.get(at..at.checked_add(8)?)?;
    let kind = [head[4], head[5], head[6], head[7]];
    if !kind.iter().all(|c| c.is_ascii_alphanumeric() || *c == b'_') {
        return None;
    }
    let length = be32(head, 0) as usize;
    let start = at + 8;
    let end = start.saturating_add(length);
    let data = &b[start..end.min(b.len())];
    Some(Chunk {
        kind,
        data,
        whole: end <= b.len(),
        end,
    })
}

fn crc32(kind: &[u8], data: &[u8]) -> u32 {
    let mut c: u32 = !0;
    for &byte in kind.iter().chain(data) {
        c ^= byte as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
    }
    !c
}

/// zlib data of a text chunk, up to Pillow's limit. `Ok(None)` stands for a zlib error, which
/// Pillow turns into empty text.
fn inflate_text(data: &[u8]) -> Result<Option<Vec<u8>>, ImageError> {
    let mut state = InflateState::new_boxed(DataFormat::Zlib);
    let mut out = vec![0u8; MAX_TEXT_CHUNK + 1];
    let mut written = 0;
    let mut input = data;
    loop {
        let r = inflate(&mut state, input, &mut out[written..], MZFlush::Finish);
        written += r.bytes_written;
        input = &input[r.bytes_consumed..];
        match r.status {
            Ok(MZStatus::StreamEnd) => break,
            Ok(_) if written > MAX_TEXT_CHUNK => {
                return Err(ImageError::corrupt("a PNG text chunk is too large"));
            }
            Ok(_) if r.bytes_consumed == 0 && r.bytes_written == 0 => break,
            Ok(_) => {}
            Err(MZError::Buf) => break,
            Err(_) => return Ok(None),
        }
    }
    if written > MAX_TEXT_CHUNK {
        return Err(ImageError::corrupt("a PNG text chunk is too large"));
    }
    out.truncate(written);
    Ok(Some(out))
}

/// What Pillow takes from tEXt, zTXt and iTXt.
fn text_chunk(kind: &[u8; 4], s: &[u8], text: &mut Text) -> Result<(), ImageError> {
    let (key, rest) = match s.iter().position(|&c| c == 0) {
        Some(i) => (&s[..i], &s[i + 1..]),
        None => (s, &[][..]),
    };
    match kind {
        b"tEXt" => {
            if key == b"exif" {
                text.exif = Some(Ok(rest.to_vec()));
            } else if key == b"Raw profile type exif" {
                text.raw_profile = Some(rest.to_vec());
            }
        }
        b"zTXt" => {
            let method = rest.first().copied().unwrap_or(0);
            if method != 0 {
                return Err(ImageError::corrupt(
                    "unknown compression in a PNG zTXt chunk",
                ));
            }
            let value = if rest.is_empty() {
                Vec::new()
            } else {
                inflate_text(&rest[1..])?.unwrap_or_default()
            };
            if key == b"exif" {
                // Text, not bytes: Pillow's EXIF reader fails on it.
                text.exif = Some(Err(()));
            } else if key == b"Raw profile type exif" {
                text.raw_profile = Some(value);
            }
        }
        _ => {
            // iTXt: key, flag, method, language, translated key, text.
            if rest.len() < 2 {
                return Ok(());
            }
            let (flag, method, r) = (rest[0], rest[1], &rest[2..]);
            let Some(a) = r.iter().position(|&c| c == 0) else {
                return Ok(());
            };
            let r2 = &r[a + 1..];
            let Some(b2) = r2.iter().position(|&c| c == 0) else {
                return Ok(());
            };
            let mut value = r2[b2 + 1..].to_vec();
            if flag != 0 {
                if method != 0 {
                    return Ok(());
                }
                match inflate_text(&value)? {
                    Some(v) => value = v,
                    None => return Ok(()),
                }
            }
            if key == b"XML:com.adobe.xmp" {
                text.xmp = Some(value.clone());
            }
            // The rest only counts when all parts are UTF-8.
            let utf8 = std::str::from_utf8(&r[..a]).is_ok()
                && std::str::from_utf8(&r2[..b2]).is_ok()
                && std::str::from_utf8(&value).is_ok();
            if utf8 {
                if key == b"exif" {
                    text.exif = Some(Err(()));
                } else if key == b"Raw profile type exif" {
                    text.raw_profile = Some(value);
                }
            }
        }
    }
    Ok(())
}

fn mode_of(depth: u8, color: u8) -> Option<Mode> {
    Some(match (depth, color) {
        (1, 0) => Mode::One,
        (2 | 4 | 8, 0) => Mode::L,
        (16, 0) => Mode::I16,
        (8 | 16, 2) => Mode::Rgb,
        (1 | 2 | 4 | 8, 3) => Mode::P,
        (8, 4) => Mode::La,
        (16, 4) => Mode::La,
        (8 | 16, 6) => Mode::Rgba,
        _ => return None,
    })
}

fn trns_chunk(mode: Option<Mode>, s: &[u8]) -> Result<Option<Transparency>, ImageError> {
    let i16 = |at: usize| -> Result<u32, ImageError> {
        s.get(at..at + 2)
            .map(|v| u16::from_be_bytes([v[0], v[1]]) as u32)
            .ok_or_else(|| ImageError::corrupt("short PNG tRNS chunk"))
    };
    Ok(match mode {
        Some(Mode::P) => {
            // Pillow's `_simple_palette`: one 0 among 255s is one transparent index.
            let zeros = s.iter().filter(|&&c| c == 0).count();
            let simple = zeros == 1 && s.iter().all(|&c| c == 0 || c == 255);
            if simple {
                Some(Transparency::Index(
                    s.iter().position(|&c| c == 0).unwrap_or(0),
                ))
            } else {
                Some(Transparency::Alphas(s.to_vec()))
            }
        }
        Some(Mode::One | Mode::L | Mode::I16) => Some(Transparency::Gray(i16(0)?)),
        Some(Mode::Rgb) => Some(Transparency::Rgb(i16(0)?, i16(2)?, i16(4)?)),
        _ => None,
    })
}

/// The chunks before the image data, as Pillow's `_open` reads them.
fn head(b: &[u8]) -> Result<Head, ImageError> {
    if !b.starts_with(MAGIC) {
        return Err(ImageError::UnknownFormat);
    }
    let mut h = Head {
        width: 0,
        height: 0,
        depth: 0,
        color: 0,
        mode: None,
        interlaced: false,
        palette: None,
        trns: None,
        text: Text::default(),
        bbox: None,
        frames: None,
        default_image: false,
        idat: 0,
    };
    let mut seen_ihdr = false;
    let mut seq: Option<u32> = None;
    let mut at = MAGIC.len();
    loop {
        let c = match chunk(b, at) {
            Some(c) => c,
            None if b.len() < at + 8 => return Err(ImageError::Truncated),
            None => return Err(ImageError::corrupt("broken PNG chunk")),
        };
        if &c.kind == b"IDAT" {
            if !seen_ihdr || h.mode.is_none() {
                return Err(ImageError::corrupt("PNG image data without a valid header"));
            }
            h.idat = at;
            if h.frames.is_some() && h.bbox.is_none() {
                h.default_image = true;
            }
            return Ok(h);
        }
        if &c.kind == b"IEND" {
            return Err(ImageError::corrupt("PNG without image data"));
        }
        if !c.whole {
            return Err(ImageError::Truncated);
        }
        let s = c.data;
        match &c.kind {
            b"IHDR" => {
                if s.len() < 13 {
                    return Err(ImageError::corrupt("short PNG header"));
                }
                h.width = be32(s, 0);
                h.height = be32(s, 4);
                h.depth = s[8];
                h.color = s[9];
                h.mode = mode_of(s[8], s[9]);
                if s[11] != 0 {
                    return Err(ImageError::corrupt("unknown PNG filter category"));
                }
                h.interlaced = s[12] != 0;
                seen_ihdr = true;
            }
            b"PLTE" => {
                if h.mode == Some(Mode::P) {
                    h.palette = Some(s.to_vec());
                }
            }
            b"tRNS" => {
                if let Some(t) = trns_chunk(h.mode, s)? {
                    h.trns = Some(t);
                }
            }
            b"eXIf" => {
                let mut e = b"Exif\0\0".to_vec();
                e.extend_from_slice(s);
                h.text.exif = Some(Ok(e));
            }
            b"tEXt" | b"zTXt" | b"iTXt" => text_chunk(&c.kind, s, &mut h.text)?,
            b"acTL" => {
                if s.len() < 8 {
                    return Err(ImageError::corrupt("short APNG acTL chunk"));
                }
                if h.frames.is_some() {
                    h.frames = None;
                } else {
                    let n = be32(s, 0);
                    if n != 0 && n <= 0x8000_0000 {
                        h.frames = Some(n);
                    }
                }
            }
            b"fcTL" => {
                if s.len() < 26 {
                    return Err(ImageError::corrupt("short APNG fcTL chunk"));
                }
                let n = be32(s, 0);
                if (seq.is_none() && n != 0) || seq.is_some_and(|p| p.wrapping_add(1) != n) {
                    return Err(ImageError::corrupt("APNG frame sequence error"));
                }
                seq = Some(n);
                let (w, hh, x, y) = (be32(s, 4), be32(s, 8), be32(s, 12), be32(s, 16));
                if x as u64 + w as u64 > h.width as u64 || y as u64 + hh as u64 > h.height as u64 {
                    return Err(ImageError::corrupt("APNG frame outside the image"));
                }
                h.bbox = Some((x, y, w, hh));
            }
            _ => {}
        }
        // The CRC follows; Pillow checks it for every chunk before the image data.
        let crc = b.get(c.end..c.end + 4).ok_or(ImageError::Truncated)?;
        if be32(crc, 0) != crc32(&c.kind, s) {
            return Err(ImageError::corrupt("bad PNG chunk checksum"));
        }
        at = c.end + 4;
    }
}

pub(crate) fn size(b: &[u8]) -> Result<(u32, u32), ImageError> {
    let h = head(b)?;
    Ok((h.width, h.height))
}

/// The image data: consecutive IDAT chunks (Pillow also takes DDAT and fdAT there), cut where
/// the file ends.
struct Stream<'a> {
    b: &'a [u8],
    /// Data left in the current chunk.
    left: &'a [u8],
    /// Where the next chunk header is.
    next: usize,
    done: bool,
}

impl<'a> Stream<'a> {
    fn new(b: &'a [u8], idat: usize) -> Self {
        let c = chunk(b, idat).expect("head found this chunk");
        Stream {
            b,
            left: c.data,
            next: c.end + 4,
            done: !c.whole,
        }
    }

    /// More data, or an empty slice when there is no more.
    fn more(&mut self) -> &'a [u8] {
        while self.left.is_empty() {
            if self.done {
                return &[];
            }
            match chunk(self.b, self.next) {
                Some(c) if matches!(&c.kind, b"IDAT" | b"DDAT" | b"fdAT") => {
                    let mut data = c.data;
                    if &c.kind == b"fdAT" {
                        data = &data[data.len().min(4)..];
                    }
                    self.left = data;
                    self.next = c.end + 4;
                    self.done = !c.whole;
                }
                _ => {
                    self.done = true;
                    return &[];
                }
            }
        }
        std::mem::take(&mut self.left)
    }
}

/// Fills `out` from the zlib stream, as far as the stream goes.
struct Inflater<'a> {
    state: Box<InflateState>,
    stream: Stream<'a>,
    input: &'a [u8],
    ended: bool,
}

impl<'a> Inflater<'a> {
    fn fill(&mut self, out: &mut [u8]) -> Result<(), ImageError> {
        let mut written = 0;
        while written < out.len() {
            if self.ended {
                return Err(ImageError::corrupt("the PNG image data ends early"));
            }
            if self.input.is_empty() {
                self.input = self.stream.more();
            }
            let r = inflate(
                &mut self.state,
                self.input,
                &mut out[written..],
                MZFlush::None,
            );
            self.input = &self.input[r.bytes_consumed..];
            written += r.bytes_written;
            let stuck = r.bytes_consumed == 0 && r.bytes_written == 0;
            if stuck && !self.input.is_empty() {
                return Err(ImageError::corrupt("bad zlib data in PNG"));
            }
            match r.status {
                Ok(MZStatus::StreamEnd) => self.ended = true,
                Ok(_) | Err(MZError::Buf) => {
                    if stuck && self.input.is_empty() && self.stream.done && written < out.len() {
                        return Err(ImageError::Truncated);
                    }
                }
                Err(_) => return Err(ImageError::corrupt("bad zlib data in PNG")),
            }
        }
        Ok(())
    }

    /// After the last row zlib (in Pillow) goes on as long as it needs no room for output: an
    /// end of block, then the Adler-32. A bad checksum or bad data there is an error in Pillow
    /// (vLLM then keeps the image without its last row); here it is an error. If more image data
    /// or nothing follows, nothing is checked, as in Pillow.
    fn check_end(&mut self) -> Result<(), ImageError> {
        let mut sink = [0u8; 1];
        loop {
            if self.ended {
                return Ok(());
            }
            if self.input.is_empty() {
                self.input = self.stream.more();
                if self.input.is_empty() {
                    return Ok(());
                }
            }
            let r = inflate(&mut self.state, self.input, &mut sink, MZFlush::None);
            self.input = &self.input[r.bytes_consumed..];
            match r.status {
                _ if r.bytes_written > 0 => return Ok(()),
                Ok(MZStatus::StreamEnd) => return Ok(()),
                Err(MZError::Buf) | Ok(_) if r.bytes_consumed == 0 => return Ok(()),
                Ok(_) | Err(MZError::Buf) => {}
                Err(_) => return Err(ImageError::corrupt("bad zlib data or checksum in PNG")),
            }
        }
    }
}

fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let p = a as i16 + b as i16 - c as i16;
    let pa = (p - a as i16).abs();
    let pb = (p - b as i16).abs();
    let pc = (p - c as i16).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

/// Undoes the filter of one row in place, with `prev` the unfiltered row above (zeros at first).
fn unfilter(kind: u8, row: &mut [u8], prev: &[u8], bpp: usize) -> Result<(), ImageError> {
    match kind {
        0 => {}
        1 => {
            for i in bpp..row.len() {
                row[i] = row[i].wrapping_add(row[i - bpp]);
            }
        }
        2 => {
            for i in 0..row.len() {
                row[i] = row[i].wrapping_add(prev[i]);
            }
        }
        3 => {
            for i in 0..row.len() {
                let left = if i >= bpp { row[i - bpp] } else { 0 };
                row[i] = row[i].wrapping_add(((left as u16 + prev[i] as u16) / 2) as u8);
            }
        }
        4 => {
            for i in 0..row.len() {
                let (left, upleft) = if i >= bpp {
                    (row[i - bpp], prev[i - bpp])
                } else {
                    (0, 0)
                };
                row[i] = row[i].wrapping_add(paeth(left, prev[i], upleft));
            }
        }
        _ => return Err(ImageError::corrupt("unknown PNG filter type")),
    }
    Ok(())
}

/// Turns raw rows into the pixels that vLLM's rules give: RGB, or RGBA when there is
/// transparency (then laid over white later).
struct Converter {
    mode: Mode,
    depth: u8,
    channels: usize,
    /// Palette with alpha, 256 entries.
    palette: [[u8; 4]; 256],
    trns: Option<Transparency>,
    alpha: bool,
}

impl Converter {
    fn new(h: &Head) -> Self {
        let mode = h.mode.expect("checked in head");
        let channels = match h.color {
            0 | 3 => 1,
            2 => 3,
            4 => 2,
            _ => 4,
        };
        // Indices past the PLTE, or all of them without one, are black in Pillow (measured).
        let mut palette = [[0u8, 0, 0, 255]; 256];
        if mode == Mode::P
            && let Some(pl) = &h.palette
        {
            for (i, rgb) in pl.as_chunks::<3>().0.iter().take(256).enumerate() {
                palette[i] = [rgb[0], rgb[1], rgb[2], 255];
            }
        }
        if mode == Mode::P {
            match &h.trns {
                Some(Transparency::Index(i)) if *i < 256 => palette[*i][3] = 0,
                Some(Transparency::Alphas(a)) => {
                    for (i, &v) in a.iter().take(256).enumerate() {
                        palette[i][3] = v;
                    }
                }
                _ => {}
            }
        }
        let alpha = matches!(mode, Mode::La | Mode::Rgba) || h.trns.is_some();
        Converter {
            mode,
            depth: h.depth,
            channels,
            palette,
            trns: h.trns.clone(),
            alpha,
        }
    }

    fn out_channels(&self) -> usize {
        if self.alpha { 4 } else { 3 }
    }

    /// The `i`-th sample of a raw row: 8-bit samples as they are, 16-bit ones as a pair.
    fn sample(&self, row: &[u8], i: usize) -> u32 {
        match self.depth {
            16 => u16::from_be_bytes([row[2 * i], row[2 * i + 1]]) as u32,
            8 => row[i] as u32,
            d => {
                let bit = i * d as usize;
                let byte = row[bit / 8];
                let shift = 8 - d as usize - bit % 8;
                ((byte >> shift) & ((1u8 << d) - 1)) as u32
            }
        }
    }

    /// 8-bit value of a sample: high byte of 16 bits, scaled up from 1, 2, 4 bits.
    fn level(&self, s: u32) -> u8 {
        match (self.mode, self.depth) {
            (Mode::One, _) => {
                if s != 0 {
                    255
                } else {
                    0
                }
            }
            (_, 16) => (s >> 8) as u8,
            (_, 8) => s as u8,
            (_, 4) => (s * 17) as u8,
            (_, 2) => (s * 85) as u8,
            _ => s as u8,
        }
    }

    fn convert_row(&self, row: &[u8], width: usize, out: &mut Vec<u8>) {
        for x in 0..width {
            let base = x * self.channels;
            match self.mode {
                Mode::P => {
                    let p = self.palette[(self.sample(row, base) & 255) as usize];
                    if self.alpha {
                        out.extend_from_slice(&p);
                    } else {
                        out.extend_from_slice(&p[..3]);
                    }
                }
                Mode::One | Mode::L | Mode::I16 => {
                    let s = self.sample(row, base);
                    let l = self.level(s);
                    if self.alpha {
                        let clear = match self.trns {
                            // 16-bit grey: the sample itself, since the level is correct here.
                            Some(Transparency::Gray(t)) if self.mode == Mode::I16 => s == t,
                            Some(Transparency::Gray(t)) => l as u32 == t,
                            _ => false,
                        };
                        out.extend_from_slice(&[l, l, l, if clear { 0 } else { 255 }]);
                    } else {
                        out.extend_from_slice(&[l, l, l]);
                    }
                }
                Mode::Rgb => {
                    let r = self.level(self.sample(row, base));
                    let g = self.level(self.sample(row, base + 1));
                    let b = self.level(self.sample(row, base + 2));
                    if self.alpha {
                        let clear = matches!(self.trns, Some(Transparency::Rgb(tr, tg, tb))
                            if r as u32 == tr && g as u32 == tg && b as u32 == tb);
                        out.extend_from_slice(&[r, g, b, if clear { 0 } else { 255 }]);
                    } else {
                        out.extend_from_slice(&[r, g, b]);
                    }
                }
                Mode::La => {
                    let l = self.level(self.sample(row, base));
                    let a = self.level(self.sample(row, base + 1));
                    out.extend_from_slice(&[l, l, l, a]);
                }
                Mode::Rgba => {
                    for c in 0..4 {
                        out.push(self.level(self.sample(row, base + c)));
                    }
                }
            }
        }
    }
}

fn row_bytes(width: usize, channels: usize, depth: u8) -> usize {
    (width * channels * depth as usize).div_ceil(8)
}

/// Decodes the rows of a (sub-)image of `width` x `height` into raw, unfiltered rows, pass by
/// pass when interlaced, and hands each final row to `emit` in order.
fn decode_rows(
    inf: &mut Inflater<'_>,
    width: usize,
    height: usize,
    channels: usize,
    depth: u8,
    interlaced: bool,
    mut emit: impl FnMut(&[u8]) -> Result<(), ImageError>,
) -> Result<(), ImageError> {
    let bpp = (channels * depth as usize).div_ceil(8).max(1);
    let stride = row_bytes(width, channels, depth);
    if !interlaced {
        let mut prev = vec![0u8; stride];
        let mut cur = vec![0u8; stride + 1];
        for _ in 0..height {
            inf.fill(&mut cur)?;
            let (kind, row) = cur.split_first_mut().expect("one byte at least");
            unfilter(*kind, row, &prev, bpp)?;
            emit(row)?;
            prev.copy_from_slice(row);
        }
        return Ok(());
    }
    // Adam7: the passes go into a whole raw image, then rows go out in order. The buffer is
    // zeroed lazily by the system, so a short file does not touch all of it.
    let mut whole = vec![0u8; stride * height];
    const PASSES: [(usize, usize, usize, usize); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];
    for &(x0, y0, dx, dy) in &PASSES {
        if x0 >= width || y0 >= height {
            continue;
        }
        let pw = (width - x0).div_ceil(dx);
        let ph = (height - y0).div_ceil(dy);
        let pstride = row_bytes(pw, channels, depth);
        let mut prev = vec![0u8; pstride];
        let mut cur = vec![0u8; pstride + 1];
        for py in 0..ph {
            inf.fill(&mut cur)?;
            let (kind, row) = cur.split_first_mut().expect("one byte at least");
            unfilter(*kind, row, &prev, bpp)?;
            let y = y0 + py * dy;
            let dest = &mut whole[y * stride..(y + 1) * stride];
            let bits = channels * depth as usize;
            for px in 0..pw {
                let x = x0 + px * dx;
                if bits >= 8 {
                    let n = bits / 8;
                    dest[x * n..x * n + n].copy_from_slice(&row[px * n..px * n + n]);
                } else {
                    let sb = px * bits;
                    let v = (row[sb / 8] >> (8 - bits - sb % 8)) & ((1u8 << bits) - 1);
                    let db = x * bits;
                    let shift = 8 - bits - db % 8;
                    dest[db / 8] = (dest[db / 8] & !(((1u8 << bits) - 1) << shift)) | (v << shift);
                }
            }
            prev.copy_from_slice(row);
        }
    }
    for y in 0..height {
        emit(&whole[y * stride..(y + 1) * stride])?;
    }
    Ok(())
}

/// The chunks after the image data that Pillow's `load_end` reads: up to IEND, or up to the
/// next frame of an animation, stopping quietly where the file is cut at a chunk boundary.
fn after_image(b: &[u8], mut at: usize, h: &mut Head, animated: bool) -> Result<(), ImageError> {
    loop {
        let Some(c) = chunk(b, at) else {
            return Ok(());
        };
        match &c.kind {
            b"IEND" => return Ok(()),
            b"fcTL" if animated => return Ok(()),
            _ => {}
        }
        if !c.whole {
            // `_safe_read` of a chunk that Pillow handles raises; of an unknown one too.
            return Err(ImageError::Truncated);
        }
        let s = c.data;
        match &c.kind {
            b"tRNS" => {
                if let Ok(Some(t)) = trns_chunk(h.mode, s) {
                    h.trns = Some(t);
                }
            }
            b"eXIf" => {
                let mut e = b"Exif\0\0".to_vec();
                e.extend_from_slice(s);
                h.text.exif = Some(Ok(e));
            }
            b"tEXt" | b"zTXt" | b"iTXt" => {
                // A broken text chunk ends Pillow's reading here but keeps the image.
                if text_chunk(&c.kind, s, &mut h.text).is_err() {
                    return Ok(());
                }
            }
            _ => {}
        }
        at = c.end + 4;
    }
}

/// Whether the file looks cut inside its image data: a chunk of it runs past the end of the
/// file (or its CRC does), or nothing whole follows the last one. Only then may the zlib data
/// be short of the rows, short in a way that the walk shows without inflating.
fn image_data_cut(b: &[u8], idat: usize) -> bool {
    let mut at = idat;
    loop {
        match chunk(b, at) {
            Some(c) if matches!(&c.kind, b"IDAT" | b"DDAT" | b"fdAT") => {
                if !c.whole || c.end + 4 > b.len() {
                    return true;
                }
                at = c.end + 4;
            }
            Some(_) => return false,
            None => return true,
        }
    }
}

/// Bytes of zlib output that the rows of a (sub-)image need, filter bytes included.
fn raw_len(width: usize, height: usize, channels: usize, depth: u8, interlaced: bool) -> usize {
    if !interlaced {
        return height * (1 + row_bytes(width, channels, depth));
    }
    [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ]
    .iter()
    .filter(|&&(x0, y0, _, _)| x0 < width && y0 < height)
    .map(|&(x0, y0, dx, dy)| {
        let (pw, ph) = ((width - x0).div_ceil(dx), (height - y0).div_ceil(dy));
        ph * (1 + row_bytes(pw, channels, depth))
    })
    .sum()
}

/// For a cut file: inflates the image data into a small buffer, keeping nothing, to see that it
/// holds every row before the rows are kept. What fails here would fail later, after the rows
/// decoded until the cut had taken their memory.
fn check_whole(b: &[u8], idat: usize, need: usize) -> Result<(), ImageError> {
    let mut dry = Inflater {
        state: InflateState::new_boxed(DataFormat::Zlib),
        stream: Stream::new(b, idat),
        input: &[],
        ended: false,
    };
    let mut sink = vec![0u8; 1 << 16];
    let mut left = need;
    while left > 0 {
        let n = left.min(sink.len());
        dry.fill(&mut sink[..n])?;
        left -= n;
    }
    Ok(())
}

/// Where the image data ends: after the last consecutive IDAT chunk.
fn after_idat(b: &[u8], idat: usize) -> usize {
    let mut at = idat;
    while let Some(c) = chunk(b, at) {
        if !matches!(&c.kind, b"IDAT" | b"DDAT" | b"fdAT") || !c.whole {
            break;
        }
        at = c.end + 4;
    }
    at
}

fn raw_profile_exif(v: &[u8]) -> Result<Vec<u8>, ()> {
    // "".join(v.split("\n")[3:]), then bytes.fromhex, which skips ASCII white space.
    let lines: Vec<&[u8]> = v.split(|&c| c == b'\n').collect();
    let hex: Vec<u8> = lines
        .iter()
        .skip(3)
        .flat_map(|l| l.iter().copied())
        .collect();
    let mut out = Vec::with_capacity(hex.len() / 2);
    let mut i = 0;
    let digit = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    while i < hex.len() {
        let c = hex[i];
        if matches!(c, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
            i += 1;
            continue;
        }
        let hi = digit(c).ok_or(())?;
        let lo = hex.get(i + 1).and_then(|&c| digit(c)).ok_or(())?;
        out.push(hi << 4 | lo);
        i += 2;
    }
    Ok(out)
}

pub(crate) fn decode(b: &[u8]) -> Result<(Decoded, u8), ImageError> {
    let mut h = head(b)?;
    let (width, height) = (h.width as usize, h.height as usize);
    let (fx, fy, fw, fh) = match h.bbox {
        Some((x, y, w, hh)) => (x as usize, y as usize, w as usize, hh as usize),
        None => (0, 0, width, height),
    };
    if fw == 0 || fh == 0 {
        return Err(ImageError::corrupt("empty APNG frame"));
    }
    let frames = h.frames.unwrap_or(1) as u64 + h.default_image as u64;
    let animated = h.frames.is_some() && frames > 1;
    let channels = match h.color {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        _ => 4,
    };
    if image_data_cut(b, h.idat) {
        check_whole(b, h.idat, raw_len(fw, fh, channels, h.depth, h.interlaced))?;
    }
    let mut inf = Inflater {
        state: InflateState::new_boxed(DataFormat::Zlib),
        stream: Stream::new(b, h.idat),
        input: &[],
        ended: false,
    };
    // Decode with what is known before the image data; a tRNS after it is applied later.
    let mut raw: Vec<u8> = Vec::new();
    let stride = row_bytes(fw, channels, h.depth);
    let mut rows = 0usize;
    decode_rows(&mut inf, fw, fh, channels, h.depth, h.interlaced, |row| {
        if rows == 0 {
            raw.reserve(stride * fh.min(64));
        }
        raw.extend_from_slice(row);
        rows += 1;
        Ok(())
    })?;
    inf.check_end()?;
    drop(inf);
    after_image(b, after_idat(b, h.idat), &mut h, animated)?;

    let conv = Converter::new(&h);
    let oc = conv.out_channels();
    let mut out: Vec<u8> = Vec::new();
    if (fx, fy, fw, fh) == (0, 0, width, height) {
        out.reserve(width * height * oc);
        for y in 0..height {
            conv.convert_row(&raw[y * stride..(y + 1) * stride], width, &mut out);
        }
    } else {
        // An APNG first frame smaller than the image: the rest holds zero samples, as Pillow
        // leaves them, and these are converted like any other.
        let zero = vec![0u8; row_bytes(width, channels, h.depth)];
        let mut line = Vec::with_capacity(fw * oc);
        out.reserve(width * height * oc);
        for y in 0..height {
            let start = out.len();
            conv.convert_row(&zero, width, &mut out);
            if y >= fy && y < fy + fh {
                line.clear();
                let r = &raw[(y - fy) * stride..(y - fy + 1) * stride];
                conv.convert_row(r, fw, &mut line);
                out[start + fx * oc..start + (fx + fw) * oc].copy_from_slice(&line);
            }
        }
    }
    drop(raw);

    let exif_bytes = match &h.text.exif {
        Some(Ok(v)) => Some(Ok(v.clone())),
        Some(Err(())) => Some(Err(())),
        None => h.text.raw_profile.as_ref().map(|v| raw_profile_exif(v)),
    };
    let orientation = match exif_bytes {
        Some(Err(())) => 1,
        Some(Ok(e)) => exif::orientation(Some(&e), h.text.xmp.as_deref()),
        None => exif::orientation(None, h.text.xmp.as_deref()),
    };
    Ok((
        Decoded {
            width: h.width,
            height: h.height,
            channels: oc as u8,
            data: out,
        },
        orientation,
    ))
}
