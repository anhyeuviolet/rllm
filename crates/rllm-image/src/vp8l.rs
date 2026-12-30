//! What libwebp's lossless decoder will allocate for its Huffman tables, read before it decodes.
//! For each lossless bitstream of a WebP file (a VP8L image, the lossless alpha of a lossy one,
//! each frame of an animation), libwebp reads the transforms and the meta-Huffman image, then
//! allocates `groups x kTableSize[cache bits]` table entries (`ReadHuffmanCodesHelper` of
//! `vp8l_dec.c`): up to 65,536 groups whatever the size of the image, some 1.3 GB for a file of a
//! few hundred KB. Here the same bits are read the same way, up to that allocation and no further:
//! the pixels are not decoded.
//!
//! A stream is refused when its groups go past what an honest encoder makes: more group indices
//! than tiles of its meta-Huffman image (an encoder numbers the groups it uses from 0), or more
//! than [`MAX_GROUPS`] groups allocated. What remains is bounded by [`table_bytes`], which the
//! reservation of [`crate::peak_bytes`] holds.
//!
//! Follows code of libwebp, BSD-3-Clause: see `THIRD_PARTY_NOTICES.md`.

use crate::error::ImageError;

/// Most Huffman groups one stream may allocate: above the 2,600 histograms that libwebp's own
/// encoder can make at most (`MAX_HUFF_IMAGE_SIZE` of `vp8l_enc.c`).
pub const MAX_GROUPS: u64 = 4096;

/// Bytes of one group in libwebp at the largest colour cache: `kTableSize[11]` (2,300 + 2,704)
/// entries of `HuffmanCode` (4 bytes), and the `HTreeGroup` itself (five pointers, four ints,
/// 64 packed entries of 8 bytes).
pub const GROUP_BYTES: u64 = (2300 + 2704) * 4 + 5 * 8 + 4 * 4 + 64 * 8;

const NUM_LITERAL: usize = 256;
const NUM_LENGTH: usize = 24;
const NUM_DISTANCE: usize = 40;
const CODE_LENGTH_ORDER: [usize; 19] = [
    17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
];
const CODE_TO_PLANE: [u8; 120] = [
    0x18, 0x07, 0x17, 0x19, 0x28, 0x06, 0x27, 0x29, 0x16, 0x1a, 0x26, 0x2a, 0x38, 0x05, 0x37, 0x39,
    0x15, 0x1b, 0x36, 0x3a, 0x25, 0x2b, 0x48, 0x04, 0x47, 0x49, 0x14, 0x1c, 0x35, 0x3b, 0x46, 0x4a,
    0x24, 0x2c, 0x58, 0x45, 0x4b, 0x34, 0x3c, 0x03, 0x57, 0x59, 0x13, 0x1d, 0x56, 0x5a, 0x23, 0x2d,
    0x44, 0x4c, 0x55, 0x5b, 0x33, 0x3d, 0x68, 0x02, 0x67, 0x69, 0x12, 0x1e, 0x66, 0x6a, 0x22, 0x2e,
    0x54, 0x5c, 0x43, 0x4d, 0x65, 0x6b, 0x32, 0x3e, 0x78, 0x01, 0x77, 0x79, 0x53, 0x5d, 0x11, 0x1f,
    0x64, 0x6c, 0x42, 0x4e, 0x76, 0x7a, 0x21, 0x2f, 0x75, 0x7b, 0x31, 0x3f, 0x63, 0x6d, 0x52, 0x5e,
    0x00, 0x74, 0x7c, 0x41, 0x4f, 0x10, 0x20, 0x62, 0x6e, 0x30, 0x73, 0x7d, 0x51, 0x5f, 0x40, 0x72,
    0x7e, 0x61, 0x6f, 0x50, 0x71, 0x7f, 0x60, 0x70,
];

/// Tiles of 4 x 4, the finest meta-Huffman image libwebp reads (`MIN_HUFFMAN_BITS`).
fn tiles(width: u64, height: u64) -> u64 {
    width.div_ceil(4) * height.div_ceil(4)
}

/// What libwebp may hold for the Huffman tables of a stream of `width` x `height` that passed
/// [`check`], and beside them its meta-Huffman image and the images of the predictor and
/// cross-colour transforms (4 bytes a tile each, at their finest).
pub fn table_bytes(width: u64, height: u64) -> u64 {
    let tiles = tiles(width, height);
    MAX_GROUPS.min(tiles) * GROUP_BYTES + 3 * 4 * tiles
}

fn bad(why: &str) -> ImageError {
    ImageError::corrupt(format!("WebP lossless data: {why}"))
}

/// The bits of a stream, least significant first, as `VP8LReadBits`.
struct Bits<'a> {
    data: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    fn read(&mut self, n: u32) -> Result<u32, ImageError> {
        let mut v = 0u32;
        for i in 0..n {
            let byte = *self.data.get(self.at >> 3).ok_or(ImageError::Truncated)?;
            v |= (((byte >> (self.at & 7)) & 1) as u32) << i;
            self.at += 1;
        }
        Ok(v)
    }
}

/// A canonical prefix code, read one bit at a time with the first bit as the code's most
/// significant, which is how libwebp's tables read it.
struct Code {
    count: [u16; 16],
    symbols: Vec<u16>,
}

impl Code {
    /// `VP8LBuildHuffmanTable`: lengths of at most 15, not all zero, and either one symbol (read
    /// with no bits) or a complete code.
    fn new(lengths: &[u8]) -> Result<Code, ImageError> {
        let mut count = [0u16; 16];
        for &l in lengths {
            if l > 15 {
                return Err(bad("a code longer than 15 bits"));
            }
            count[l as usize] += 1;
        }
        let used = lengths.len() - count[0] as usize;
        if used == 0 {
            return Err(bad("a code without symbols"));
        }
        let mut symbols = Vec::with_capacity(used);
        for len in 1..16u8 {
            for (s, &l) in lengths.iter().enumerate() {
                if l == len {
                    symbols.push(s as u16);
                }
            }
        }
        if used > 1 {
            let mut left: i64 = 1;
            for &n in &count[1..] {
                left = 2 * left - n as i64;
                if left < 0 {
                    return Err(bad("an over-subscribed code"));
                }
            }
            if left != 0 {
                return Err(bad("an incomplete code"));
            }
        }
        Ok(Code { count, symbols })
    }

    fn read(&self, bits: &mut Bits<'_>) -> Result<usize, ImageError> {
        if self.symbols.len() == 1 {
            return Ok(self.symbols[0] as usize);
        }
        let (mut code, mut first, mut index) = (0i64, 0i64, 0i64);
        for len in 1..16 {
            code |= bits.read(1)? as i64;
            let n = self.count[len] as i64;
            if code - first < n {
                return Ok(self.symbols[(index + code - first) as usize] as usize);
            }
            index += n;
            first = (first + n) << 1;
            code <<= 1;
        }
        Err(bad("a code that is not there"))
    }
}

/// `ReadHuffmanCode`, for an alphabet of `size` symbols.
fn read_code(bits: &mut Bits<'_>, size: usize) -> Result<Code, ImageError> {
    // libwebp's buffer is as long as the largest alphabet; symbols past `size` are not seen.
    let mut lengths = vec![0u8; size.max(NUM_LITERAL)];
    if bits.read(1)? == 1 {
        let two = bits.read(1)? == 1;
        let first_bits = if bits.read(1)? == 0 { 1 } else { 8 };
        lengths[bits.read(first_bits)? as usize] = 1;
        if two {
            lengths[bits.read(8)? as usize] = 1;
        }
    } else {
        let mut code_lengths = [0u8; 19];
        let n = bits.read(4)? as usize + 4;
        for &symbol in &CODE_LENGTH_ORDER[..n] {
            code_lengths[symbol] = bits.read(3)? as u8;
        }
        let lengths_code = Code::new(&code_lengths)?;
        let mut max_symbol = if bits.read(1)? == 1 {
            let n = 2 + 2 * bits.read(3)?;
            let max = 2 + bits.read(n)? as usize;
            if max > size {
                return Err(bad("more code lengths than symbols"));
            }
            max
        } else {
            size
        };
        let (mut symbol, mut previous) = (0usize, 8u8);
        while symbol < size {
            if max_symbol == 0 {
                break;
            }
            max_symbol -= 1;
            let length = lengths_code.read(bits)?;
            if length < 16 {
                lengths[symbol] = length as u8;
                symbol += 1;
                if length != 0 {
                    previous = length as u8;
                }
            } else {
                let slot = length - 16;
                let repeat = bits.read([2, 3, 7][slot])? as usize + [3, 3, 11][slot];
                if symbol + repeat > size {
                    return Err(bad("code lengths past the alphabet"));
                }
                let value = if length == 16 { previous } else { 0 };
                lengths[symbol..symbol + repeat].fill(value);
                symbol += repeat;
            }
        }
    }
    Code::new(&lengths[..size])
}

fn sub_size(size: u64, bits: u32) -> u64 {
    (size + (1 << bits) - 1) >> bits
}

/// `GetCopyDistance`: a length or a distance from its prefix symbol and its extra bits.
fn copy_distance(symbol: usize, bits: &mut Bits<'_>) -> Result<usize, ImageError> {
    if symbol < 4 {
        return Ok(symbol + 1);
    }
    let extra = ((symbol - 2) >> 1) as u32;
    let offset = (2 + (symbol & 1)) << extra;
    Ok(offset + bits.read(extra)? as usize + 1)
}

fn plane_to_distance(xsize: usize, code: usize) -> usize {
    if code > CODE_TO_PLANE.len() {
        return code - CODE_TO_PLANE.len();
    }
    let d = CODE_TO_PLANE[code - 1] as i64;
    let distance = (d >> 4) * xsize as i64 + 8 - (d & 0xf);
    distance.max(1) as usize
}

/// The colour cache size in bits, 0 for none.
fn cache_bits(bits: &mut Bits<'_>) -> Result<u32, ImageError> {
    if bits.read(1)? == 0 {
        return Ok(0);
    }
    match bits.read(4)? {
        b @ 1..=11 => Ok(b),
        _ => Err(bad("a colour cache of more than 11 bits")),
    }
}

/// `DecodeImageStream` below level 0: one group of codes, then the pixels, whole.
fn sub_image(bits: &mut Bits<'_>, xsize: u64, ysize: u64) -> Result<Vec<u32>, ImageError> {
    let cache = cache_bits(bits)?;
    let cache_size = if cache > 0 { 1usize << cache } else { 0 };
    let green = read_code(bits, NUM_LITERAL + NUM_LENGTH + cache_size)?;
    let red = read_code(bits, NUM_LITERAL)?;
    let blue = read_code(bits, NUM_LITERAL)?;
    let alpha = read_code(bits, NUM_LITERAL)?;
    let distance = read_code(bits, NUM_DISTANCE)?;
    let total = (xsize * ysize) as usize;
    let mut data: Vec<u32> = Vec::with_capacity(total);
    let mut colours = vec![0u32; cache_size];
    let mut cached = 0;
    while data.len() < total {
        let g = green.read(bits)?;
        if g < NUM_LITERAL {
            let r = red.read(bits)? as u32;
            let b = blue.read(bits)? as u32;
            let a = alpha.read(bits)? as u32;
            data.push((a << 24) | (r << 16) | ((g as u32) << 8) | b);
        } else if g < NUM_LITERAL + NUM_LENGTH {
            let length = copy_distance(g - NUM_LITERAL, bits)?;
            let symbol = distance.read(bits)?;
            let d = plane_to_distance(xsize as usize, copy_distance(symbol, bits)?);
            if d > data.len() || total - data.len() < length {
                return Err(bad("a copy from outside the image"));
            }
            for _ in 0..length {
                data.push(data[data.len() - d]);
            }
        } else {
            // The cache holds every pixel before this one.
            for &p in &data[cached..] {
                colours[(p.wrapping_mul(0x1e35_a7bd) >> (32 - cache)) as usize] = p;
            }
            cached = data.len();
            data.push(colours[g - NUM_LITERAL - NUM_LENGTH]);
        }
    }
    Ok(data)
}

/// The groups a level-0 stream of `width` x `height` makes libwebp allocate: its transforms
/// (read and passed over), its colour cache, its meta-Huffman image. Refused past an honest
/// encoder's.
fn stream(bits: &mut Bits<'_>, width: u64, height: u64) -> Result<u64, ImageError> {
    let mut xsize = width;
    let mut seen = 0u8;
    while bits.read(1)? == 1 {
        let kind = bits.read(2)?;
        if seen & (1 << kind) != 0 {
            return Err(bad("a transform twice"));
        }
        seen |= 1 << kind;
        match kind {
            0 | 1 => {
                let b = bits.read(3)? + 2;
                sub_image(bits, sub_size(xsize, b), sub_size(height, b))?;
            }
            3 => {
                let colours = bits.read(8)? + 1;
                let b = match colours {
                    17.. => 0,
                    5.. => 1,
                    3.. => 2,
                    _ => 3,
                };
                sub_image(bits, colours as u64, 1)?;
                xsize = sub_size(xsize, b);
            }
            _ => {}
        }
    }
    cache_bits(bits)?;
    if bits.read(1)? == 0 {
        return Ok(1);
    }
    let precision = bits.read(3)? + 2;
    let (hx, hy) = (sub_size(xsize, precision), sub_size(height, precision));
    let image = sub_image(bits, hx, hy)?;
    let mut used = vec![false; 1 << 16];
    let (mut max, mut distinct) = (0u64, 0u64);
    for p in image {
        let group = ((p >> 8) & 0xffff) as usize;
        max = max.max(group as u64 + 1);
        if !used[group] {
            used[group] = true;
            distinct += 1;
        }
    }
    if max > hx * hy {
        return Err(bad(&format!("{max} Huffman groups for {} tiles", hx * hy)));
    }
    // libwebp maps the groups to those used past 1,000, or past the pixels.
    let allocated = if max > 1000 || max > xsize * height {
        distinct
    } else {
        max
    };
    if allocated > MAX_GROUPS {
        return Err(bad(&format!(
            "{allocated} Huffman groups, more than the {MAX_GROUPS} an image needs"
        )));
    }
    Ok(allocated)
}

fn le24(b: &[u8]) -> u64 {
    b[0] as u64 | (b[1] as u64) << 8 | (b[2] as u64) << 16
}

/// A RIFF chunk: its name and its payload.
type Chunk<'a> = ([u8; 4], &'a [u8]);

/// The chunks of `data`, as (name, payload), within it. A chunk that runs past it is a cut file.
fn chunks(mut data: &[u8]) -> Result<Vec<Chunk<'_>>, ImageError> {
    let mut out = Vec::new();
    while data.len() >= 8 {
        let name = [data[0], data[1], data[2], data[3]];
        let size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
        let body = data.get(8..8 + size).ok_or(ImageError::Truncated)?;
        out.push((name, body));
        data = &data[(8 + size + (size & 1)).min(data.len())..];
    }
    Ok(out)
}

/// The lossless streams among `chunks` of an image or frame of `width` x `height`, each checked.
fn image_chunks(
    found: &[Chunk<'_>],
    width: u64,
    height: u64,
    most: &mut u64,
) -> Result<(), ImageError> {
    for (name, body) in found {
        let groups = match name {
            b"VP8L" => {
                let mut bits = Bits { data: body, at: 0 };
                if bits.read(8)? != 0x2f {
                    return Err(bad("no signature"));
                }
                let w = bits.read(14)? as u64 + 1;
                let h = bits.read(14)? as u64 + 1;
                bits.read(1)?;
                if bits.read(3)? != 0 {
                    return Err(bad("an unknown version"));
                }
                stream(&mut bits, w, h)?
            }
            // Compression 1: the alpha plane is a lossless stream with no header of its own.
            b"ALPH" if body.first().is_some_and(|b| b & 3 == 1) => {
                let mut bits = Bits {
                    data: &body[1..],
                    at: 0,
                };
                stream(&mut bits, width, height)?
            }
            _ => continue,
        };
        *most = (*most).max(groups);
    }
    Ok(())
}

/// Checks every lossless stream of a WebP file, and says the most groups one of them makes libwebp
/// allocate.
/// The file has passed libwebp's demuxer, so its RIFF size holds.
pub fn groups(file: &[u8]) -> Result<u64, ImageError> {
    if file.len() < 12 || &file[..4] != b"RIFF" || &file[8..12] != b"WEBP" {
        return Err(ImageError::corrupt("WebP file structure"));
    }
    let size = u32::from_le_bytes([file[4], file[5], file[6], file[7]]) as usize;
    let body = file.get(12..8 + size).ok_or(ImageError::Truncated)?;
    let found = chunks(body)?;
    let (mut width, mut height) = (0, 0);
    if let Some((_, vp8x)) = found.iter().find(|(name, _)| name == b"VP8X") {
        if vp8x.len() < 10 {
            return Err(ImageError::corrupt("WebP file structure"));
        }
        width = le24(&vp8x[4..7]) + 1;
        height = le24(&vp8x[7..10]) + 1;
    }
    let mut most = 0;
    image_chunks(&found, width, height, &mut most)?;
    for (name, frame) in &found {
        if name == b"ANMF" {
            if frame.len() < 16 {
                return Err(ImageError::corrupt("WebP frame"));
            }
            let (w, h) = (le24(&frame[6..9]) + 1, le24(&frame[9..12]) + 1);
            image_chunks(&chunks(&frame[16..])?, w, h, &mut most)?;
        }
    }
    Ok(most)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bound_of_one_group_is_what_libwebp_allocates_at_most() {
        assert_eq!(GROUP_BYTES, 20_584);
        // 4,096 groups and three images of tiles at most: some 84 MB at 1024 x 1024 and more.
        assert_eq!(table_bytes(1024, 1024), 4096 * GROUP_BYTES + 12 * 65_536);
        assert_eq!(table_bytes(8, 8), 4 * GROUP_BYTES + 48);
    }

    #[test]
    fn a_complete_code_reads_its_symbols() {
        // Lengths 1, 2, 2: codes 0, 10, 11.
        let code = Code::new(&[1, 2, 2]).unwrap();
        // Bits in order 0 | 1 0 | 1 1, least significant first: 0b11_01_0 = 0x1A.
        let mut bits = Bits {
            data: &[0b0001_1010],
            at: 0,
        };
        let got: Vec<_> = (0..3).map(|_| code.read(&mut bits).unwrap()).collect();
        assert_eq!(got, [0, 1, 2]);
        assert!(Code::new(&[1, 2]).is_err(), "incomplete");
        assert!(Code::new(&[1, 1, 1]).is_err(), "over-subscribed");
        assert!(Code::new(&[0, 0]).is_err(), "empty");
        assert_eq!(Code::new(&[0, 3]).unwrap().read(&mut bits).unwrap(), 1);
    }
}
