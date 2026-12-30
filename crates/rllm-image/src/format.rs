//! Which format a file is in, from its first bytes, and its size from the header alone.

use crate::error::ImageError;
use crate::{gif, jpeg, png, webp};

/// The four formats that are accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    Png,
    Jpeg,
    Webp,
    Gif,
}

impl Format {
    /// The media type that belongs to the format.
    pub fn mime(self) -> &'static str {
        match self {
            Format::Png => "image/png",
            Format::Jpeg => "image/jpeg",
            Format::Webp => "image/webp",
            Format::Gif => "image/gif",
        }
    }
}

/// The format of `bytes`, from the same first bytes that Pillow looks at. What a client says the
/// format is does not count.
pub fn sniff(bytes: &[u8]) -> Result<Format, ImageError> {
    if bytes.is_empty() {
        return Err(ImageError::Empty);
    }
    if bytes.starts_with(png::MAGIC) {
        return Ok(Format::Png);
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Ok(Format::Jpeg);
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Ok(Format::Gif);
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Ok(Format::Webp);
    }
    Err(match other_format(bytes) {
        Some(name) => ImageError::UnsupportedFormat(name),
        None => ImageError::UnknownFormat,
    })
}

/// Names of formats that Pillow (and so vLLM) would open, for a clear refusal.
fn other_format(b: &[u8]) -> Option<&'static str> {
    let starts = |p: &[u8]| b.starts_with(p);
    if starts(b"BM") {
        Some("BMP")
    } else if starts(b"II*\0") || starts(b"MM\0*") || starts(b"II+\0") || starts(b"MM\0+") {
        Some("TIFF")
    } else if b.len() >= 12 && &b[4..8] == b"ftyp" {
        Some(match &b[8..12] {
            b"avif" | b"avis" => "AVIF",
            _ => "HEIF or another ISO media",
        })
    } else if starts(b"\0\0\0\x0cjP  \r\n\x87\n") || starts(&[0xFF, 0x4F, 0xFF, 0x51]) {
        Some("JPEG 2000")
    } else if starts(b"\0\0\x01\0") {
        Some("ICO")
    } else if starts(b"\0\0\x02\0") {
        Some("CUR")
    } else if starts(b"8BPS") {
        Some("PSD")
    } else if starts(b"qoif") {
        Some("QOI")
    } else if starts(b"DDS ") {
        Some("DDS")
    } else if starts(b"SIMPLE") {
        Some("FITS")
    } else if starts(&[0x01, 0xDA]) {
        Some("SGI")
    } else if starts(b"/* XPM */") {
        Some("XPM")
    } else if b.len() >= 2 && b[0] == b'P' && (b'1'..=b'7').contains(&b[1]) {
        Some("PPM")
    } else if starts(b"RIFF") {
        Some("RIFF that is not WebP")
    } else {
        None
    }
}

/// What the header says, before any pixel is decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub format: Format,
    /// Size as stored. EXIF may turn the image a quarter, which swaps the two but changes no
    /// token count.
    pub width: u32,
    pub height: u32,
}

/// Reads the size from the header only. Costs no memory beyond the input.
pub(crate) fn header(bytes: &[u8]) -> Result<Header, ImageError> {
    let format = sniff(bytes)?;
    let (width, height) = match format {
        Format::Png => png::size(bytes)?,
        Format::Jpeg => jpeg::size(bytes)?,
        Format::Webp => webp::size(bytes)?,
        Format::Gif => gif::size(bytes)?,
    };
    Ok(Header {
        format,
        width,
        height,
    })
}
