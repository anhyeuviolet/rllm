//! JPEG by libjpeg-turbo's decoder (the mozjpeg fork of it, built from C), with Pillow's rules:
//! islow IDCT and fancy upsampling (libjpeg's defaults, which Pillow keeps), CMYK read as
//! inverted (Pillow's "CMYK;I") and turned into RGB as Pillow does.
//!
//! libjpeg reports a fatal error by calling `error_exit`, which must not return. Ours unwinds
//! with `resume_unwind` (no panic message) and `decode` catches it, so this needs `panic =
//! "unwind"`: with `panic = "abort"` a broken JPEG ends the process.
//!
//! Follows code of Pillow, MIT-CMU: see `THIRD_PARTY_NOTICES.md`.

use std::ffi::c_long;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

use mozjpeg_sys as j;

use crate::Decoded;
use crate::error::ImageError;

/// What Pillow's own reading of the markers finds, up to the first scan.
#[derive(Default)]
pub(crate) struct Markers {
    pub width: u32,
    pub height: u32,
    pub bits: u8,
    pub components: u8,
    /// The first "Exif\0\0" APP1 segment, with the data of later ones appended, as Pillow keeps it.
    pub exif: Option<Vec<u8>>,
    /// The last XMP APP1 segment, after its name.
    pub xmp: Option<Vec<u8>>,
}

fn be16(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes([*b.get(at)?, *b.get(at + 1)?]))
}

/// Walks the markers as Pillow's `JpegImageFile._open` does, up to the start of scan.
pub(crate) fn markers(b: &[u8]) -> Result<Markers, ImageError> {
    let mut m = Markers::default();
    let mut seen_frame = false;
    let mut at = 2; // after FF D8
    loop {
        // Pillow skips bytes that are not FF, and fill bytes FF FF.
        let Some(&first) = b.get(at) else {
            return Err(ImageError::Truncated);
        };
        if first != 0xFF {
            at += 1;
            continue;
        }
        let Some(&kind) = b.get(at + 1) else {
            return Err(ImageError::Truncated);
        };
        match kind {
            0xFF => {
                at += 1;
                continue;
            }
            0x00 => {
                at += 2;
                continue;
            }
            0xD0..=0xD9 | 0x01 => {
                // RSTn, SOI, EOI and TEM carry no length.
                if kind == 0x01 {
                    return Err(ImageError::corrupt("no JPEG marker found"));
                }
                at += 2;
                continue;
            }
            _ => {}
        }
        if !(0xC0..=0xFE).contains(&kind) {
            return Err(ImageError::corrupt("no JPEG marker found"));
        }
        let length = be16(b, at + 2).ok_or(ImageError::Truncated)? as usize;
        let body_start = at + 4;
        let body_end = (at + 2 + length).max(body_start);
        if body_end > b.len() {
            return Err(ImageError::Truncated);
        }
        let s = &b[body_start..body_end];
        match kind {
            0xDA => {
                if !seen_frame {
                    return Err(ImageError::corrupt("a scan comes before the frame header"));
                }
                return Ok(m);
            }
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                if s.len() < 6 {
                    return Err(ImageError::corrupt("short JPEG frame header"));
                }
                m.bits = s[0];
                m.height = be16(s, 1).unwrap_or(0) as u32;
                m.width = be16(s, 3).unwrap_or(0) as u32;
                m.components = s[5];
                if m.bits != 8 {
                    return Err(ImageError::corrupt(format!(
                        "cannot handle {}-bit JPEG samples",
                        m.bits
                    )));
                }
                if !matches!(m.components, 1 | 3 | 4) {
                    return Err(ImageError::corrupt(format!(
                        "cannot handle {} JPEG components",
                        m.components
                    )));
                }
                seen_frame = true;
            }
            0xE1 if s.starts_with(b"Exif\0\0") => match &mut m.exif {
                Some(exif) => exif.extend_from_slice(&s[6..]),
                None => m.exif = Some(s.to_vec()),
            },
            0xE1 if s.starts_with(b"http://ns.adobe.com/xap/1.0/\0") => {
                m.xmp = Some(s[29..].to_vec());
            }
            _ => {}
        }
        at = body_end;
    }
}

pub(crate) fn size(b: &[u8]) -> Result<(u32, u32), ImageError> {
    let m = markers(b)?;
    Ok((m.width, m.height))
}

/// Our source of bytes: the whole file at once. Asking for more means the file ended early.
#[repr(C)]
struct Source {
    public: j::jpeg_source_mgr,
    truncated: bool,
}

static FAKE_EOI: [u8; 2] = [0xFF, 0xD9];

unsafe extern "C-unwind" fn init_source(_: &mut j::jpeg_decompress_struct) {}
unsafe extern "C-unwind" fn term_source(_: &mut j::jpeg_decompress_struct) {}

unsafe extern "C-unwind" fn fill_input_buffer(cinfo: &mut j::jpeg_decompress_struct) -> j::boolean {
    // SAFETY: `src` points at the `Source` that `decode` set up and that outlives the decoder.
    let src = unsafe { &mut *(cinfo.src as *mut Source) };
    src.truncated = true;
    src.public.next_input_byte = FAKE_EOI.as_ptr();
    src.public.bytes_in_buffer = FAKE_EOI.len();
    1
}

unsafe extern "C-unwind" fn skip_input_data(cinfo: &mut j::jpeg_decompress_struct, n: c_long) {
    if n <= 0 {
        return;
    }
    // SAFETY: as in `fill_input_buffer`.
    let src = unsafe { &mut *(cinfo.src as *mut Source) };
    let n = n as usize;
    if n > src.public.bytes_in_buffer {
        unsafe { fill_input_buffer(cinfo) };
    } else {
        // SAFETY: n bytes are left in the buffer.
        src.public.next_input_byte = unsafe { src.public.next_input_byte.add(n) };
        src.public.bytes_in_buffer -= n;
    }
}

/// The payload of the unwind out of `error_exit`: libjpeg's message, its "%d" left as is.
struct Fatal(String);

unsafe extern "C-unwind" fn error_exit(cinfo: &mut j::jpeg_common_struct) {
    // SAFETY: `err` is the error manager that `decode` set up, and its table holds C strings
    // for the codes up to `last_jpeg_message`.
    let text = unsafe {
        let err = &*cinfo.err;
        let code = err.msg_code;
        if code > 0 && code <= err.last_jpeg_message && !err.jpeg_message_table.is_null() {
            let p = *err.jpeg_message_table.add(code as usize);
            if p.is_null() {
                format!("libjpeg error {code}")
            } else {
                std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        } else {
            format!("libjpeg error {code}")
        }
    };
    resume_unwind(Box::new(Fatal(text)));
}

unsafe extern "C-unwind" fn output_message(_: &mut j::jpeg_common_struct) {}

/// The payload when the scan data ends before the image does.
struct ShortData;

/// libjpeg's warnings are let pass, as Pillow does, except one: the entropy data of a scan ends
/// before its last block ("premature end of data segment"). libjpeg would go on with zeros and
/// Pillow would keep the grey rest; here that is a cut file, and it stops at once, so that a small
/// file that claims a large size costs only what its data holds.
unsafe extern "C-unwind" fn emit_message(
    cinfo: &mut j::jpeg_common_struct,
    level: std::ffi::c_int,
) {
    // SAFETY: `err` is the error manager that `decode` set up.
    let err = unsafe { &mut *cinfo.err };
    if level < 0 {
        if err.msg_code == j::JWRN_HIT_MARKER as std::ffi::c_int {
            resume_unwind(Box::new(ShortData));
        }
        err.num_warnings += 1;
    }
}

/// Most scans of a progressive JPEG. Each scan walks every block of the image, so a small file
/// that repeats a tiny scan costs time without end: a 230 KB file of 1,010 scans of 4096 x 4096
/// takes Pillow 28 s. Encoders write about 10 (libjpeg's default script) to 20 (mozjpeg).
pub const MAX_SCANS: i32 = 100;

/// The payload when a file has more scans than [`MAX_SCANS`].
struct TooManyScans;

/// Called by libjpeg as it reads; stops a file with too many scans.
unsafe extern "C-unwind" fn progress(cinfo: &mut j::jpeg_common_struct) {
    // SAFETY: only decompressors are made here, and `common` is their first field.
    let d = unsafe { &*(cinfo as *mut j::jpeg_common_struct as *const j::jpeg_decompress_struct) };
    if d.input_scan_number > MAX_SCANS {
        resume_unwind(Box::new(TooManyScans));
    }
}

/// Pillow's `cmyk2rgb`, on CMYK that is already inverted.
fn cmyk_to_rgb(c: u8, k: u8) -> u8 {
    let nk = 255 - k as i32;
    let t = c as i32 * nk + 128;
    let v = nk - (((t >> 8) + t) >> 8);
    v.clamp(0, 255) as u8
}

/// Whether the file reaches its end marker (EOI), walking segments by their lengths and the
/// entropy-coded data of each scan as libjpeg does (stuffed zeros, restart markers, fill bytes).
/// libjpeg reads up to EOI in `jpeg_finish_decompress`, so a file without one always asks
/// `fill_input_buffer` for more and is refused as cut; this finds it before any buffer is made.
/// Data after EOI is not looked at.
fn reaches_end(b: &[u8]) -> bool {
    let mut at = 2;
    loop {
        // libjpeg skips what is not a marker, and fill bytes.
        while at < b.len() && b[at] != 0xFF {
            at += 1;
        }
        while at + 1 < b.len() && b[at + 1] == 0xFF {
            at += 1;
        }
        let Some(&m) = b.get(at + 1) else {
            return false;
        };
        match m {
            0xD9 => return true,
            0x01 | 0xD0..=0xD8 => at += 2,
            _ => {
                let Some(length) = be16(b, at + 2) else {
                    return false;
                };
                at += 2 + length as usize;
                if at > b.len() {
                    return false;
                }
                if m == 0xDA {
                    // Entropy-coded data: up to the next marker that is not a restart.
                    loop {
                        match (b.get(at), b.get(at + 1)) {
                            (Some(0xFF), Some(0x00 | 0xD0..=0xD7)) => at += 2,
                            (Some(0xFF), Some(0xFF)) => at += 1,
                            (Some(0xFF), Some(_)) => break,
                            (Some(_), _) => at += 1,
                            (None, _) => return false,
                        }
                    }
                }
            }
        }
    }
}

pub(crate) fn decode(b: &[u8], m: &Markers) -> Result<Decoded, ImageError> {
    if !reaches_end(b) {
        return Err(ImageError::Truncated);
    }
    let width = m.width as usize;
    let height = m.height as usize;
    let components = m.components as usize;
    // SAFETY: zeroed structs are what libjpeg's create functions expect; everything they point
    // at is boxed and lives until `jpeg_destroy_decompress`.
    let mut err: Box<j::jpeg_error_mgr> = Box::new(unsafe { std::mem::zeroed() });
    let mut cinfo: Box<j::jpeg_decompress_struct> = Box::new(unsafe { std::mem::zeroed() });
    let mut src = Box::new(Source {
        public: j::jpeg_source_mgr {
            next_input_byte: b.as_ptr(),
            bytes_in_buffer: b.len(),
            init_source: Some(init_source),
            fill_input_buffer: Some(fill_input_buffer),
            skip_input_data: Some(skip_input_data),
            resync_to_restart: Some(j::jpeg_resync_to_restart),
            term_source: Some(term_source),
        },
        truncated: false,
    });
    unsafe { j::jpeg_std_error(&mut err) };
    err.error_exit = Some(error_exit);
    err.output_message = Some(output_message);
    err.emit_message = Some(emit_message);
    cinfo.common.err = &mut *err;
    let mut monitor = Box::new(j::jpeg_progress_mgr {
        progress_monitor: Some(progress),
        pass_counter: 0,
        pass_limit: 0,
        completed_passes: 0,
        total_passes: 0,
    });

    let mut pixels: Vec<u8> = Vec::new();
    let run = catch_unwind(AssertUnwindSafe(|| unsafe {
        j::jpeg_create_decompress(&mut *cinfo);
        cinfo.src = &mut src.public;
        // After create, which clears everything but the error manager.
        cinfo.common.progress = &mut *monitor;
        j::jpeg_read_header(&mut cinfo, 1);
        if cinfo.image_width as usize != width
            || cinfo.image_height as usize != height
            || cinfo.num_components as usize != components
        {
            return Err(ImageError::corrupt("the JPEG headers disagree"));
        }
        cinfo.out_color_space = match components {
            1 => j::J_COLOR_SPACE::JCS_GRAYSCALE,
            3 => j::J_COLOR_SPACE::JCS_RGB,
            _ => j::J_COLOR_SPACE::JCS_CMYK,
        };
        // Whole-image buffers (progressive files) get no more than such an image needs.
        let most = (width * height).saturating_mul(8).saturating_add(16 << 20);
        (*cinfo.common.mem).max_memory_to_use = most.min(c_long::MAX as usize) as c_long;
        j::jpeg_start_decompress(&mut cinfo);
        if cinfo.output_components as usize != components
            || cinfo.output_width as usize != width
            || cinfo.output_height as usize != height
        {
            return Err(ImageError::corrupt("unexpected JPEG output"));
        }
        let stride = width * components;
        let mut row = vec![0u8; stride];
        // Grows with the rows that are decoded, so a short file costs little.
        let out_channels = 3;
        pixels.reserve(width.min(1 << 16) * out_channels);
        while (cinfo.output_scanline as usize) < height {
            let mut ptr = row.as_mut_ptr();
            let got = j::jpeg_read_scanlines(&mut cinfo, &mut ptr, 1);
            if got != 1 {
                return Err(ImageError::Truncated);
            }
            match components {
                1 => {
                    for &l in &row {
                        pixels.extend_from_slice(&[l, l, l]);
                    }
                }
                3 => pixels.extend_from_slice(&row),
                _ => {
                    for p in row.as_chunks::<4>().0 {
                        // Pillow reads CMYK JPEG as inverted ("CMYK;I").
                        let (c, mm, y, k) = (255 - p[0], 255 - p[1], 255 - p[2], 255 - p[3]);
                        pixels.extend_from_slice(&[
                            cmyk_to_rgb(c, k),
                            cmyk_to_rgb(mm, k),
                            cmyk_to_rgb(y, k),
                        ]);
                    }
                }
            }
        }
        j::jpeg_finish_decompress(&mut cinfo);
        Ok(())
    }));
    let truncated = src.truncated;
    // SAFETY: destroying is allowed after a fatal error, and after a finished decode.
    unsafe { j::jpeg_destroy_decompress(&mut cinfo) };
    match run {
        Ok(Ok(())) if !truncated => {}
        Ok(Ok(())) => return Err(ImageError::Truncated),
        Ok(Err(e)) => return Err(e),
        Err(payload) if payload.is::<ShortData>() => return Err(ImageError::Truncated),
        Err(payload) if payload.is::<TooManyScans>() => {
            return Err(ImageError::corrupt(format!(
                "JPEG with more than {MAX_SCANS} scans"
            )));
        }
        Err(payload) => {
            let Some(Fatal(text)) = payload.downcast_ref::<Fatal>() else {
                // A panic of our own code, not of libjpeg: not hidden.
                resume_unwind(payload);
            };
            if truncated {
                return Err(ImageError::Truncated);
            }
            return Err(ImageError::corrupt(format!("JPEG: {text}")));
        }
    }
    Ok(Decoded {
        width: m.width,
        height: m.height,
        channels: 3,
        data: pixels,
    })
}
