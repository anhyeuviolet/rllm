//! WebP by libwebp (built from C). Pillow 11 opens every WebP with `WebPAnimDecoderNew` (default
//! options: RGBA, fancy upsampling) and calls it RGBA when `WebPGetFeatures` says it has alpha,
//! else RGB. Here a still image is decoded by `WebPDecode` with the same options straight into
//! RGB or RGBA, which gives the same pixels for half the memory; an animation goes through the
//! animation decoder as in Pillow and gives its first frame. The file must pass libwebp's
//! demuxer first, as in Pillow, so a cut file is refused even where the pixels are whole.

use std::ffi::c_char;
use std::ptr;

use libwebp_sys as w;

use crate::error::ImageError;
use crate::{Decoded, exif};

fn features(b: &[u8]) -> Result<w::WebPBitstreamFeatures, ImageError> {
    // SAFETY: plain data, filled by libwebp from the header only.
    let mut f: w::WebPBitstreamFeatures = unsafe { std::mem::zeroed() };
    let status = unsafe { w::WebPGetFeatures(b.as_ptr(), b.len(), &mut f) };
    match status {
        w::VP8StatusCode::VP8_STATUS_OK => Ok(f),
        w::VP8StatusCode::VP8_STATUS_NOT_ENOUGH_DATA => Err(ImageError::Truncated),
        other => Err(ImageError::corrupt(format!("WebP header: {other:?}"))),
    }
}

pub(crate) fn size(b: &[u8]) -> Result<(u32, u32), ImageError> {
    let f = features(b)?;
    if f.width <= 0 || f.height <= 0 {
        return Err(ImageError::ZeroSize);
    }
    Ok((f.width as u32, f.height as u32))
}

/// The libwebp demuxer over the whole file; deleted when dropped.
struct Demux(*mut w::WebPDemuxer);

impl Drop for Demux {
    fn drop(&mut self) {
        // SAFETY: made by WebPDemuxInternal and not yet deleted.
        unsafe { w::WebPDemuxDelete(self.0) }
    }
}

impl Demux {
    fn new(b: &[u8]) -> Result<Demux, ImageError> {
        let data = w::WebPData {
            bytes: b.as_ptr(),
            size: b.len(),
        };
        // SAFETY: `data` points at `b`, which outlives the demuxer.
        let d = unsafe {
            w::WebPDemuxInternal(&data, 0, ptr::null_mut(), w::WEBP_DEMUX_ABI_VERSION as i32)
        };
        if d.is_null() {
            // What Pillow says: "could not create decoder object".
            return Err(ImageError::corrupt("WebP file structure"));
        }
        Ok(Demux(d))
    }

    /// The first chunk named `fourcc`, as Pillow's `get_chunk`.
    fn chunk(&self, fourcc: &[u8; 4]) -> Option<Vec<u8>> {
        let mut name = [0 as c_char; 5];
        for (d, s) in name.iter_mut().zip(fourcc) {
            *d = *s as c_char;
        }
        // SAFETY: the iterator is plain data and released below.
        let mut it: w::WebPChunkIterator = unsafe { std::mem::zeroed() };
        let found = unsafe { w::WebPDemuxGetChunk(self.0, name.as_ptr(), 1, &mut it) };
        if found == 0 {
            return None;
        }
        // SAFETY: the chunk points into the file the demuxer reads.
        let v = unsafe { std::slice::from_raw_parts(it.chunk.bytes, it.chunk.size) }.to_vec();
        unsafe { w::WebPDemuxReleaseChunkIterator(&mut it) };
        if v.is_empty() { None } else { Some(v) }
    }
}

/// The first frame of an animation, RGBA, as `WebPAnimDecoderGetNext` gives it.
fn first_frame(b: &[u8], width: usize, height: usize) -> Result<Vec<u8>, ImageError> {
    let data = w::WebPData {
        bytes: b.as_ptr(),
        size: b.len(),
    };
    // SAFETY: default options as Pillow passes NULL; the decoder is deleted on every path.
    let dec = unsafe { w::WebPAnimDecoderNew(&data, ptr::null()) };
    if dec.is_null() {
        return Err(ImageError::corrupt("WebP animation"));
    }
    let result = (|| {
        let mut info = w::WebPAnimInfo::default();
        if unsafe { w::WebPAnimDecoderGetInfo(dec, &mut info) } == 0 {
            return Err(ImageError::corrupt("WebP animation"));
        }
        if info.canvas_width as usize != width || info.canvas_height as usize != height {
            return Err(ImageError::corrupt("WebP canvas size"));
        }
        let mut buf: *mut u8 = ptr::null_mut();
        let mut timestamp = 0;
        if unsafe { w::WebPAnimDecoderGetNext(dec, &mut buf, &mut timestamp) } == 0 || buf.is_null()
        {
            return Err(ImageError::corrupt("WebP frame"));
        }
        // SAFETY: the canvas is width x height x 4 bytes and lives until the decoder is deleted.
        Ok(unsafe { std::slice::from_raw_parts(buf, width * height * 4) }.to_vec())
    })();
    unsafe { w::WebPAnimDecoderDelete(dec) };
    result
}

/// A still image straight into RGB or RGBA.
fn still(b: &[u8], width: usize, height: usize, alpha: bool) -> Result<Vec<u8>, ImageError> {
    let channels = if alpha { 4 } else { 3 };
    // Zeroed lazily by the system; libwebp writes it row by row.
    let mut out = vec![0u8; width * height * channels];
    // SAFETY: the config is initialised by libwebp; the output buffer is ours and big enough.
    let mut config: w::WebPDecoderConfig = unsafe { std::mem::zeroed() };
    if !unsafe { w::WebPInitDecoderConfig(&mut config) } {
        return Err(ImageError::corrupt("libwebp version"));
    }
    config.output.colorspace = if alpha {
        w::WEBP_CSP_MODE::MODE_RGBA
    } else {
        w::WEBP_CSP_MODE::MODE_RGB
    };
    config.output.is_external_memory = 1;
    config.output.u.RGBA = w::WebPRGBABuffer {
        rgba: out.as_mut_ptr(),
        stride: (width * channels) as i32,
        size: out.len(),
    };
    let status = unsafe { w::WebPDecode(b.as_ptr(), b.len(), &mut config) };
    unsafe { w::WebPFreeDecBuffer(&mut config.output) };
    match status {
        w::VP8StatusCode::VP8_STATUS_OK => Ok(out),
        w::VP8StatusCode::VP8_STATUS_NOT_ENOUGH_DATA => Err(ImageError::Truncated),
        other => Err(ImageError::corrupt(format!("WebP data: {other:?}"))),
    }
}

pub(crate) fn decode(b: &[u8]) -> Result<(Decoded, u8), ImageError> {
    let f = features(b)?;
    let (width, height) = (f.width as usize, f.height as usize);
    if width == 0 || height == 0 {
        return Err(ImageError::ZeroSize);
    }
    let demux = Demux::new(b)?;
    // Before libwebp allocates its Huffman tables: a file whose lossless streams ask for more
    // groups than an image needs is refused here (crate::vp8l).
    crate::vp8l::groups(b)?;
    let alpha = f.has_alpha != 0;
    let data = if f.has_animation != 0 {
        let rgba = first_frame(b, width, height)?;
        if alpha {
            rgba
        } else {
            // Pillow's "RGBX": the fourth byte is dropped.
            let mut rgb = Vec::with_capacity(width * height * 3);
            for p in rgba.as_chunks::<4>().0 {
                rgb.extend_from_slice(&p[..3]);
            }
            rgb
        }
    } else {
        still(b, width, height, alpha)?
    };
    let exif_data = demux.chunk(b"EXIF");
    let xmp = demux.chunk(b"XMP ");
    drop(demux);
    let orientation = exif::orientation(exif_data.as_deref(), xmp.as_deref());
    Ok((
        Decoded {
            width: width as u32,
            height: height as u32,
            channels: if alpha { 4 } else { 3 },
            data,
        },
        orientation,
    ))
}
