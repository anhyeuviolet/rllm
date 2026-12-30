//! Why an image was refused. Every case is the client's: the server answers 400.

use std::fmt;

/// An image file that is not turned into patches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ImageError {
    /// No bytes at all.
    Empty,
    /// The bytes are no image that is known here.
    UnknownFormat,
    /// A known image format that is not accepted (BMP, TIFF, AVIF, ...).
    UnsupportedFormat(&'static str),
    /// A width or a height of zero.
    ZeroSize,
    /// More pixels than [`crate::Limits::max_source_pixels`].
    TooManyPixels { width: u64, height: u64, limit: u64 },
    /// The long side is more than 200 times the short side.
    AspectRatio { width: u64, height: u64 },
    /// The file ends before the image does.
    Truncated,
    /// The data is broken or uses a feature that is not supported.
    Corrupt(String),
}

impl ImageError {
    pub(crate) fn corrupt(what: impl Into<String>) -> Self {
        ImageError::Corrupt(what.into())
    }
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ImageError::Empty => write!(f, "the image is empty"),
            ImageError::UnknownFormat => {
                write!(
                    f,
                    "the data is not an image in PNG, JPEG, WebP or GIF format"
                )
            }
            ImageError::UnsupportedFormat(name) => write!(
                f,
                "{name} images are not accepted; send PNG, JPEG, WebP or GIF"
            ),
            ImageError::ZeroSize => write!(f, "the image has a width or height of zero"),
            ImageError::TooManyPixels {
                width,
                height,
                limit,
            } => write!(
                f,
                "the image is {width} x {height} pixels, more than the limit of {limit} pixels"
            ),
            ImageError::AspectRatio { width, height } => write!(
                f,
                "the image is {width} x {height} pixels: the long side must be at most 200 times the short side"
            ),
            ImageError::Truncated => write!(f, "the image file is truncated"),
            ImageError::Corrupt(what) => write!(f, "the image file is broken: {what}"),
        }
    }
}

impl std::error::Error for ImageError {}
