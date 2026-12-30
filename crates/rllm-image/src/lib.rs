//! From an image file to what the Qwen4 image encoder reads, on the CPU, byte for byte as the
//! vLLM service prepares it (Pillow 11 decoding with vLLM's rules, then the Qwen2-VL image
//! processor with torch's resize).
//!
//! The steps, each public for tests and tools:
//!
//! 1. [`read_header`]: format and size from the first bytes only, the limits checked, the
//!    number of tokens. Costs no memory beyond the input. The server calls it before decoding,
//!    for limits and for usage (`/tokenize`, `count_tokens`).
//! 2. [`decode`]: PNG, JPEG, WebP or the first frame of a GIF to RGB8, turned by the EXIF
//!    orientation and with transparency laid over white, as vLLM's `normalize_image` and
//!    `convert_image_mode` do with Pillow's results.
//! 3. [`smart_resize`] and [`resize_rgb`]: to sides that are multiples of 32, between 65,536 and
//!    16,777,216 pixels, by torch's antialiased bicubic on uint8 in whole numbers.
//! 4. [`patchify`]: patches of 3 x 2 x 16 x 16 levels in the order the encoder reads them, and
//!    [`BF16_OF_LEVEL`] for the BF16 value of each level.
//!
//! [`prepare`] does all of it and gives a [`PreparedImage`].
//!
//! # Tokens as a function of the size
//!
//! For a stored image of `width` x `height` pixels (EXIF turning swaps the two and changes
//! nothing here), with `R(n)` = `n` rounded to a multiple of 32, halves to the even multiple:
//!
//! - refused if either side is 0, if `width * height` > [`MAX_SOURCE_PIXELS`] (Pillow's
//!   limit), or if the long side is more than 200 times the short one;
//! - `h, w = R(height), R(width)`;
//! - if `h * w > 16,777,216`: `b = sqrt(height * width / 16,777,216)`, `h = max(32,
//!   floor(height / b / 32) * 32)`, same for `w`;
//! - else if `h * w < 65,536`: `b = sqrt(65,536 / (height * width))`, `h = ceil(height * b /
//!   32) * 32`, same for `w`;
//! - tokens = `h * w / 1024`, from 64 to 16,384. Patches = 4 x tokens.
//!
//! So 1920 x 1080 gives 1920 x 1088, 2,040 tokens; 1280 x 720 gives 880; 3840 x 2160 gives
//! 8,160; 4096 x 4096 and larger squares give 16,384.
//!
//! # Memory
//!
//! Bounded by the size, which the header gives and the limits check before any decoding. For an
//! image of `P` source pixels, measured peaks above the file (release, this crate's
//! `examples/bench.rs`): baseline JPEG, WebP and GIF about 3 bytes x `P`, PNG and progressive
//! JPEG 6 to 7 x `P` (raw rows, or libjpeg's coefficients), plus 4 x `P` when there is alpha and
//! 3 x `P` more when EXIF turns the image; an animated WebP adds libwebp's two canvases (8 x
//! `P`). After the resize: at most 48 MiB of resized pixels and 96 MiB of u8 patches (192 MiB
//! more as BF16 if [`PreparedImage::pixel_values_bf16`] is called). Measured: 1920 x 1080, 18
//! MiB; 4096 x 4096, 144 MiB; 8000 x 6000, 266 to 326 MiB; 13,000 x 13,000 JPEG, 684 MiB. The
//! worst case at [`MAX_SOURCE_PIXELS`] is about 2.6 GB (animated WebP with alpha and a turn).
//! A file that only claims a size costs about what its data holds: buffers are filled as data
//! arrives and a JPEG stops at the first scan that runs out of data. A cut file is refused before
//! its pixels are allocated where its structure shows the cut cheaply: PNG image data that ends
//! inside a chunk or right after the last one, a JPEG without its end marker, GIF data blocks
//! that run past the file (the data is then run through LZW without its pixels first), a WebP
//! whose RIFF size is past the file. WebP's lossless Huffman tables do not grow with the image:
//! they are bounded by [`vp8l`] (at most [`vp8l::MAX_GROUPS`] groups, some 84 MB).
//!
//! # Panics
//!
//! No input makes this panic. libjpeg's fatal errors unwind out of C and are caught here, which
//! needs `panic = "unwind"` (the default).

mod error;
mod exif;
mod format;
mod gif;
mod jpeg;
mod patches;
mod png;
mod resize;
pub mod vp8l;
mod webp;

use sha2::{Digest, Sha256};

pub use error::ImageError;
pub use format::{Format, Header, sniff};
pub use jpeg::MAX_SCANS as MAX_JPEG_SCANS;
pub use patches::{BF16_OF_LEVEL, MERGE, PATCH, PATCH_VALUES, TEMPORAL, f32_of_level, patchify};
pub use resize::{FACTOR, MAX_PIXELS, MAX_RATIO, MIN_PIXELS, resize_rgb, smart_resize};

/// Pillow refuses images above this many pixels (twice `Image.MAX_IMAGE_PIXELS`), as a
/// decompression bomb.
pub const MAX_SOURCE_PIXELS: u64 = 178_956_970;

/// Limits that are checked from the header, before any decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    /// Most pixels (width x height as stored) of an image that is decoded.
    pub max_source_pixels: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Limits {
            max_source_pixels: MAX_SOURCE_PIXELS,
        }
    }
}

/// The grid of patches of a prepared image, as the encoder and the text model's positions take
/// it: `t` frames (always 1), `h` rows and `w` columns of 16 x 16 patches. `h` and `w` are even.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Grid {
    pub t: u32,
    pub h: u32,
    pub w: u32,
}

impl Grid {
    /// The grid of an image of `height` x `width` pixels after any EXIF turn.
    pub fn of(height: u64, width: u64) -> Result<Grid, ImageError> {
        let (h, w) = smart_resize(height, width)?;
        Ok(Grid {
            t: 1,
            h: (h / PATCH as u64) as u32,
            w: (w / PATCH as u64) as u32,
        })
    }

    /// Patches, each of [`PATCH_VALUES`] levels.
    pub fn patches(&self) -> usize {
        self.t as usize * self.h as usize * self.w as usize
    }

    /// `<|image_pad|>` tokens: one for every 2 x 2 patches.
    pub fn tokens(&self) -> usize {
        self.patches() / (MERGE * MERGE)
    }

    /// Rows and columns of tokens.
    pub fn token_rows(&self) -> u32 {
        self.h / MERGE as u32
    }

    pub fn token_cols(&self) -> u32 {
        self.w / MERGE as u32
    }

    /// Size of the resized image in pixels.
    pub fn resized_height(&self) -> u32 {
        self.h * PATCH as u32
    }

    pub fn resized_width(&self) -> u32 {
        self.w * PATCH as u32
    }
}

/// The number of tokens of an image of `width` x `height` pixels (stored or turned: the same),
/// with the default limits. See the crate documentation for the formula.
pub fn tokens_for(width: u64, height: u64) -> Result<usize, ImageError> {
    check_size(width, height, &Limits::default())?;
    Ok(Grid::of(height, width)?.tokens())
}

fn check_size(width: u64, height: u64, limits: &Limits) -> Result<(), ImageError> {
    if width == 0 || height == 0 {
        return Err(ImageError::ZeroSize);
    }
    if width.saturating_mul(height) > limits.max_source_pixels {
        return Err(ImageError::TooManyPixels {
            width,
            height,
            limit: limits.max_source_pixels,
        });
    }
    if width.max(height) as u128 > MAX_RATIO as u128 * width.min(height) as u128 {
        return Err(ImageError::AspectRatio { width, height });
    }
    Ok(())
}

/// What [`read_header`] finds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageInfo {
    pub format: Format,
    /// Size as stored, before any EXIF turn.
    pub width: u32,
    pub height: u32,
    /// `<|image_pad|>` tokens the image will take.
    pub tokens: usize,
}

/// Format, size and token count from the header alone, with the limits checked. An image that
/// passes may still fail to decode.
pub fn read_header(bytes: &[u8], limits: &Limits) -> Result<ImageInfo, ImageError> {
    let h = format::header(bytes)?;
    check_size(h.width as u64, h.height as u64, limits)?;
    let tokens = Grid::of(h.height as u64, h.width as u64)?.tokens();
    Ok(ImageInfo {
        format: h.format,
        width: h.width,
        height: h.height,
        tokens,
    })
}

/// Bytes a source pixel may take at the peak of [`prepare`], by format, whatever the file holds
/// beside its header: the measured multiples of the crate documentation ("Memory") with every
/// extra a header does not rule out (alpha, an EXIF turn, an animated WebP's canvases), and the
/// growth of PNG's raw rows by doubling. `tests/peak.rs` holds files of each kind to them.
const PEAK_PER_PIXEL: [(Format, u64); 4] = [
    (Format::Png, 24),
    (Format::Jpeg, 12),
    (Format::Webp, 18),
    (Format::Gif, 12),
];

/// What [`prepare`] may take at its peak, above the file, for an image whose header says `info`:
/// [`PEAK_PER_PIXEL`] for each source pixel, the resized pixels and the u8 patches (three times
/// the resized RGB), and 16 MiB for the decoders' own state; for WebP also the Huffman tables
/// that libwebp's lossless decoder may allocate for a stream that passed [`vp8l`]'s check
/// ([`vp8l::table_bytes`]), which do not grow with the pixels. A server reserves this before it
/// decodes, so that a file which only declares a size cannot take more than its reservation, and
/// files decoded together not more than their sum. Never below what a file of this header costs.
pub fn peak_bytes(info: &ImageInfo) -> u64 {
    let (width, height) = (info.width as u64, info.height as u64);
    let per = PEAK_PER_PIXEL
        .iter()
        .find(|(format, _)| *format == info.format)
        .map_or(18, |(_, per)| *per);
    let resized = info.tokens as u64 * (MERGE * MERGE * PATCH * PATCH) as u64 * 3;
    let tables = match info.format {
        Format::Webp => vp8l::table_bytes(width, height),
        _ => 0,
    };
    per * width * height + 3 * resized + tables + (16 << 20)
}

/// Decoded pixels: RGB, three bytes a pixel, row after row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RgbImage {
    pub width: u32,
    pub height: u32,
    pub data: Vec<u8>,
}

/// What a decoder gives before the alpha and the turn: 3 (RGB) or 4 (RGBA) channels.
pub(crate) struct Decoded {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub data: Vec<u8>,
}

/// vLLM's `rgba_to_rgb`: Pillow's paste of RGBA pixels over white with alpha as the mask, in
/// whole numbers as Pillow rounds. RGBA in, RGB out (the same buffer).
pub fn over_white(mut data: Vec<u8>) -> Vec<u8> {
    let n = data.len() / 4;
    for i in 0..n {
        let a = data[i * 4 + 3] as u32;
        for c in 0..3 {
            let t = 255 * (255 - a) + data[i * 4 + c] as u32 * a + 128;
            data[i * 3 + c] = (((t >> 8) + t) >> 8) as u8;
        }
    }
    data.truncate(n * 3);
    data.shrink_to_fit();
    data
}

/// A name for the bytes of an image file. The same bytes always prepare to the same image, so what
/// is known of one file is good for every other of its name. Not [`image_id`]: two files can hold
/// one image.
pub fn file_id(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

/// Decodes `bytes` to RGB as the service does: EXIF orientation applied, transparency laid over
/// white. Refuses what [`read_header`] refuses, and broken or cut files.
pub fn decode(bytes: &[u8], limits: &Limits) -> Result<(Format, RgbImage), ImageError> {
    let info = read_header(bytes, limits)?;
    let (decoded, orientation) = match info.format {
        Format::Png => png::decode(bytes)?,
        Format::Jpeg => {
            let m = jpeg::markers(bytes)?;
            let orientation = exif::orientation(m.exif.as_deref(), m.xmp.as_deref());
            (jpeg::decode(bytes, &m)?, orientation)
        }
        Format::Webp => webp::decode(bytes)?,
        Format::Gif => (gif::decode(bytes)?, 1),
    };
    let (w, h) = (decoded.width as usize, decoded.height as usize);
    if (w, h) != (info.width as usize, info.height as usize)
        || decoded.data.len() != w * h * decoded.channels as usize
    {
        return Err(ImageError::corrupt("decoded size differs from the header"));
    }
    let rgb = if decoded.channels == 4 {
        over_white(decoded.data)
    } else {
        decoded.data
    };
    let (data, width, height) = if orientation != 1 {
        exif::transpose(&rgb, w, h, 3, orientation)
    } else {
        (rgb, w, h)
    };
    Ok((
        info.format,
        RgbImage {
            width: width as u32,
            height: height as u32,
            data,
        },
    ))
}

/// The id of a prepared image for kept prefixes: SHA-256 of the grid (`t`, `h`, `w`, each as
/// u32 little endian) followed by the resized RGB pixels, row after row. Nothing the client
/// says about the image goes in.
pub fn image_id(grid: Grid, resized: &[u8]) -> [u8; 32] {
    let mut hash = Sha256::new();
    for v in [grid.t, grid.h, grid.w] {
        hash.update(v.to_le_bytes());
    }
    hash.update(resized);
    hash.finalize().into()
}

/// An image ready for the encoder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedImage {
    pub format: Format,
    /// Size after the EXIF turn, before the resize.
    pub width: u32,
    pub height: u32,
    pub grid: Grid,
    /// `grid.patches()` x [`PATCH_VALUES`] 8-bit levels, in the encoder's order. Level `v`
    /// stands for `BF16_OF_LEVEL[v]`.
    pub patches: Vec<u8>,
    /// See [`image_id`].
    pub id: [u8; 32],
}

impl PreparedImage {
    pub fn tokens(&self) -> usize {
        self.grid.tokens()
    }

    /// The encoder's input, `[patches, 1536]` BF16 as bits.
    pub fn pixel_values_bf16(&self) -> Vec<u16> {
        self.patches
            .iter()
            .map(|&v| BF16_OF_LEVEL[v as usize])
            .collect()
    }
}

/// Resizes decoded pixels as the service does and returns the grid and the resized pixels.
pub fn resize_for_encoder(image: &RgbImage) -> Result<(Grid, Vec<u8>), ImageError> {
    let grid = Grid::of(image.height as u64, image.width as u64)?;
    let resized = resize_rgb(
        &image.data,
        image.height as usize,
        image.width as usize,
        grid.resized_height() as usize,
        grid.resized_width() as usize,
    );
    Ok((grid, resized))
}

/// Everything from the file to the patches, with the default limits.
pub fn prepare(bytes: &[u8]) -> Result<PreparedImage, ImageError> {
    prepare_with(bytes, &Limits::default())
}

pub fn prepare_with(bytes: &[u8], limits: &Limits) -> Result<PreparedImage, ImageError> {
    let (format, image) = decode(bytes, limits)?;
    let (width, height) = (image.width, image.height);
    let (grid, resized) = resize_for_encoder(&image)?;
    drop(image);
    let id = image_id(grid, &resized);
    let patches = patchify(
        &resized,
        grid.resized_height() as usize,
        grid.resized_width() as usize,
    );
    Ok(PreparedImage {
        format,
        width,
        height,
        grid,
        patches,
        id,
    })
}
