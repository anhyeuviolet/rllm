//! The first frame of a GIF, with the rules of Pillow 11's `GifImagePlugin` and the LZW decoder
//! of its `GifDecode.c`: the screen grows to hold the first frame; without a palette (or with a
//! grey-ramp palette) the frame is grey; pixels outside the frame are the transparent index when
//! there is one, else index 0; the transparent index is laid over white later. Decoding stops
//! only when the frame is full: Pillow reads past end codes and empty data blocks (the bytes
//! after them are taken as more blocks), so data that ends early is a truncated file.
//!
//! Follows code of Pillow, MIT-CMU: see `THIRD_PARTY_NOTICES.md`.

use crate::Decoded;
use crate::error::ImageError;

struct Frame {
    width: u32,
    height: u32,
    x0: u32,
    y0: u32,
    fw: u32,
    fh: u32,
    interlaced: bool,
    /// The palette that applies, if Pillow keeps one (P mode); `None` means L mode.
    palette: Option<Vec<u8>>,
    transparency: Option<u8>,
    bits: u8,
    /// Where the LZW data blocks start.
    data: usize,
}

/// Pillow's `_is_palette_needed`: a palette that is the grey ramp 0, 1, 2, ... is dropped.
fn needed(p: &[u8]) -> bool {
    p.chunks(3)
        .enumerate()
        .any(|(i, c)| c.iter().any(|&v| v as usize != i))
}

/// Reads one data sub-block as Pillow's `data()` does: `None` for the empty one or the end.
fn sub_block(b: &[u8], at: &mut usize) -> Result<Option<(usize, usize)>, ImageError> {
    let n = *b.get(*at).ok_or(ImageError::Truncated)? as usize;
    *at += 1;
    if n == 0 {
        return Ok(None);
    }
    let start = *at;
    *at += n;
    if *at > b.len() {
        return Err(ImageError::Truncated);
    }
    Ok(Some((start, n)))
}

fn le16(b: &[u8], at: usize) -> u32 {
    u16::from_le_bytes([b[at], b[at + 1]]) as u32
}

fn frame(b: &[u8]) -> Result<Frame, ImageError> {
    if b.len() < 13 {
        return Err(ImageError::Truncated);
    }
    let (sw, sh) = (le16(b, 6), le16(b, 8));
    let flags = b[10];
    let mut at = 13;
    let mut global: Option<Vec<u8>> = None;
    if flags & 0x80 != 0 {
        let n = 3usize << ((flags & 7) + 1);
        let p = b.get(at..at + n).ok_or(ImageError::Truncated)?;
        at += n;
        if needed(p) {
            global = Some(p.to_vec());
        }
    }
    let mut transparency = None;
    loop {
        let Some(&c) = b.get(at) else {
            return Err(ImageError::corrupt("no image in the GIF file"));
        };
        at += 1;
        match c {
            b';' => return Err(ImageError::corrupt("no image in the GIF file")),
            b'!' => {
                let label = *b.get(at).ok_or(ImageError::Truncated)?;
                at += 1;
                let first = sub_block(b, &mut at)?;
                if label == 249
                    && let Some((s, n)) = first
                {
                    let block = &b[s..s + n];
                    if block[0] & 1 != 0 {
                        transparency = Some(*block.get(3).ok_or(ImageError::Truncated)?);
                    }
                }
                if first.is_some() {
                    while sub_block(b, &mut at)?.is_some() {}
                }
            }
            b',' => {
                let d = b.get(at..at + 9).ok_or(ImageError::Truncated)?;
                let (x0, y0, fw, fh) = (le16(d, 0), le16(d, 2), le16(d, 4), le16(d, 6));
                let lflags = d[8];
                at += 9;
                let mut palette = global.clone();
                if lflags & 0x80 != 0 {
                    let n = 3usize << ((lflags & 7) + 1);
                    let p = b.get(at..at + n).ok_or(ImageError::Truncated)?;
                    at += n;
                    palette = if needed(p) { Some(p.to_vec()) } else { None };
                }
                let bits = *b.get(at).ok_or(ImageError::Truncated)?;
                at += 1;
                return Ok(Frame {
                    width: sw.max(x0 + fw),
                    height: sh.max(y0 + fh),
                    x0,
                    y0,
                    fw,
                    fh,
                    interlaced: lflags & 0x40 != 0,
                    palette,
                    transparency,
                    bits,
                    data: at,
                });
            }
            // Pillow skips any other byte.
            _ => {}
        }
    }
}

pub(crate) fn size(b: &[u8]) -> Result<(u32, u32), ImageError> {
    let f = frame(b)?;
    Ok((f.width, f.height))
}

const TABLE: usize = 4096;

/// GifDecode.c: fills `frame` (the frame's own rectangle, `fw` wide) with indices; with no
/// frame, only follows the codes to see that the data holds every pixel.
fn lzw(b: &[u8], f: &Frame, mut frame: Option<&mut [u8]>) -> Result<(), ImageError> {
    let bits = f.bits as u32;
    if bits > 12 {
        return Err(ImageError::corrupt("bad GIF code size"));
    }
    let (xsize, ysize) = (f.fw as usize, f.fh as usize);
    if xsize == 0 || ysize == 0 {
        return Err(ImageError::corrupt("empty GIF frame"));
    }
    let clear = 1usize << bits;
    let end = clear + 1;
    let mut data = [0u8; TABLE];
    let mut link = [0u16; TABLE];
    let mut stack = [0u8; TABLE];
    let mut next = clear + 2;
    let mut codesize = bits + 1;
    let mut codemask = (1usize << codesize) - 1;
    // 2: just cleared; 3: inside a string.
    let mut state = 2;
    let (mut lastdata, mut lastcode) = (0u8, 0usize);
    let (mut bitbuffer, mut bitcount) = (0u32, 0u32);
    let mut blocksize = 0usize;
    let mut at = f.data;
    let (mut x, mut y) = (0usize, 0usize);
    let (mut step, mut pass) = (
        if f.interlaced { 8 } else { 1 },
        if f.interlaced { 1 } else { 0 },
    );
    loop {
        while bitcount < codesize {
            if blocksize > 0 {
                let c = *b.get(at).ok_or(ImageError::Truncated)?;
                at += 1;
                blocksize -= 1;
                bitbuffer |= (c as u32) << bitcount;
                bitcount += 8;
            } else {
                let c = *b.get(at).ok_or(ImageError::Truncated)? as usize;
                // Pillow starts a block only once all of it is there.
                if b.len() < at + 1 + c {
                    return Err(ImageError::Truncated);
                }
                // An empty block does not end the data for Pillow: it reads the next length.
                at += 1;
                blocksize = c;
            }
        }
        let mut c = (bitbuffer as usize) & codemask;
        bitbuffer >>= codesize;
        bitcount -= codesize;
        if c == clear {
            if state != 2 {
                next = clear + 2;
                codesize = bits + 1;
                codemask = (1 << codesize) - 1;
                state = 2;
            }
            continue;
        }
        if c == end {
            // Pillow leaves its loop and asks for more data, then goes on decoding what follows;
            // in a well-formed file that is the empty block that ends the data.
            continue;
        }
        let mut sp = TABLE;
        if state == 2 {
            if c > clear {
                return Err(ImageError::corrupt("bad GIF code"));
            }
            lastdata = c as u8;
            lastcode = c;
            state = 3;
            sp -= 1;
            stack[sp] = lastdata;
        } else {
            let this = c;
            if c > next {
                return Err(ImageError::corrupt("bad GIF code"));
            }
            if c == next {
                sp -= 1;
                stack[sp] = lastdata;
                c = lastcode;
            }
            while c >= clear {
                if sp == 0 || c >= TABLE {
                    return Err(ImageError::corrupt("bad GIF code"));
                }
                sp -= 1;
                stack[sp] = data[c];
                c = link[c] as usize;
            }
            lastdata = c as u8;
            if sp == 0 {
                return Err(ImageError::corrupt("bad GIF code"));
            }
            sp -= 1;
            stack[sp] = lastdata;
            if next < TABLE {
                data[next] = c as u8;
                link[next] = lastcode as u16;
                if next == codemask && codesize < 12 {
                    codesize += 1;
                    codemask = (1 << codesize) - 1;
                }
                next += 1;
            }
            lastcode = this;
        }
        for &p in &stack[sp..] {
            if let Some(frame) = frame.as_deref_mut() {
                frame[y * xsize + x] = p;
            }
            x += 1;
            if x >= xsize {
                x = 0;
                y += step;
                while y >= ysize {
                    match pass {
                        1 => {
                            y = 4;
                            pass = 2;
                        }
                        2 => {
                            step = 4;
                            y = 2;
                            pass = 3;
                        }
                        3 => {
                            step = 2;
                            y = 1;
                            pass = 0;
                        }
                        _ => return Ok(()),
                    }
                }
            }
        }
    }
}

/// Whether the data blocks from `at` run past the end of the file before an empty block.
fn blocks_cut(b: &[u8], mut at: usize) -> bool {
    loop {
        match b.get(at) {
            None => return true,
            Some(0) => return false,
            Some(&n) => at += 1 + n as usize,
        }
        if at > b.len() {
            return true;
        }
    }
}

pub(crate) fn decode(b: &[u8]) -> Result<Decoded, ImageError> {
    let f = frame(b)?;
    let (width, height) = (f.width as usize, f.height as usize);
    // The frame first, in its own buffer (zeroed lazily by the system, so a short file does not
    // touch all of it); the screen only once the frame is whole. A whole frame has every pixel
    // written, so what the buffer held before does not matter.
    let (fw, fh) = (f.fw as usize, f.fh as usize);
    // Data blocks that run past the file (or end it without their empty block) are first followed
    // without the frame, so that a cut file is refused before its frame and the rows decoded until
    // the cut take memory. Pillow reads on past an empty block until the frame is full, so only the
    // codes say whether the data was enough.
    if blocks_cut(b, f.data) {
        lzw(b, &f, None)?;
    }
    let mut frame_px = vec![0u8; fw * fh];
    lzw(b, &f, Some(&mut frame_px))?;
    // Palette with alpha. In L mode (no palette) the level is the index; in P mode indices past
    // the palette are black, as Pillow gives them (measured).
    let mut pal = [[0u8, 0, 0, 255]; 256];
    if f.palette.is_none() {
        for (i, p) in pal.iter_mut().enumerate() {
            *p = [i as u8, i as u8, i as u8, 255];
        }
    }
    if let Some(p) = &f.palette {
        for (i, rgb) in p.as_chunks::<3>().0.iter().take(256).enumerate() {
            pal[i] = [rgb[0], rgb[1], rgb[2], 255];
        }
    }
    // In L mode the transparent value is compared with the grey value, which is the index.
    if let Some(t) = f.transparency {
        pal[t as usize][3] = 0;
    }
    let channels = if f.transparency.is_some() { 4 } else { 3 };
    // Outside the frame: the transparent index if there is one, else index 0.
    let fill = &pal[f.transparency.unwrap_or(0) as usize][..channels];
    let (x0, y0) = (f.x0 as usize, f.y0 as usize);
    let mut out = Vec::with_capacity(width * height * channels);
    for y in 0..height {
        for x in 0..width {
            if (y0..y0 + fh).contains(&y) && (x0..x0 + fw).contains(&x) {
                let i = frame_px[(y - y0) * fw + x - x0];
                out.extend_from_slice(&pal[i as usize][..channels]);
            } else {
                out.extend_from_slice(fill);
            }
        }
    }
    Ok(Decoded {
        width: f.width,
        height: f.height,
        channels: channels as u8,
        data: out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_blocks_that_run_past_the_file_are_seen_before_the_frame_is_made() {
        // Blocks of 2 and 1 bytes, then the empty block.
        let whole = [2, 9, 9, 1, 9, 0];
        assert!(!blocks_cut(&whole, 0));
        for cut in 0..whole.len() {
            assert!(blocks_cut(&whole[..cut], 0), "cut at {cut}");
        }
    }
}
