//! Images out of the messages of a request, in the OpenAI form that both interfaces give the
//! template, before any of them is decoded.
//!
//! The order of the checks: videos, then the number of images, then for every image its URL, its
//! base64 and the size its header declares; only then is any image decoded. So a small file that
//! declares 30,000 x 30,000 pixels, or a ninth image, costs no memory.
//!
//! The words of the errors. No answer of vLLM to an image fault was recorded when this was written,
//! so the status is always 400 and the texts are:
//! - from vLLM's code, `vllm/multimodal`: the number of images and videos
//!   (`processing/context.py:730`), a data URL without a comma or without base64, a file URL, a URL
//!   of another scheme (`media/connector.py:334-447`), and the prefix "Failed to load image: " of a
//!   file that does not decode (`media/image.py`);
//! - from Transformers, `smart_resize` of `image_processing_qwen2_vl.py`: the aspect ratio;
//! - ours: http(s) URLs, which this server does not fetch, base64 that does not decode, a part
//!   without its URL, and what follows the prefix above.
use super::{Held, MAX_IMAGES, Picture};
use crate::error::ApiError;
use base64::{
    Engine,
    alphabet::STANDARD,
    engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig},
};
use rllm_image::{Grid, ImageError, Limits, MAX_RATIO, PreparedImage};
use serde_json::{Value, json};

/// The field that names an image in the part the template gets in its place: its number in the
/// request, in [`take`]'s order.
pub const MARKER: &str = "rllm_image";

/// `pybase64.b64decode(data, validate=True)`: the standard alphabet with its padding, and
/// nothing else, not even a line break. Python does not look at the bits after the last byte.
const BASE64: GeneralPurpose = GeneralPurpose::new(
    &STANDARD,
    GeneralPurposeConfig::new()
        .with_decode_allow_trailing_bits(true)
        .with_decode_padding_mode(DecodePaddingMode::RequireCanonical),
);

/// How far the images of a request are read.
#[derive(Clone, Copy)]
pub enum Use {
    /// Refused, with the words of a server without images: no encoder, or `--no-vision`.
    Refuse,
    /// Counted from their headers: `/tokenize` and `count_tokens`.
    Count,
    /// Counted from their headers and kept, for an answer: [`super::prepare::images`] decodes
    /// them later, outside the readers of bodies.
    Prepare,
}

/// Takes every image out of `messages` and puts in its place a part that names it ([`MARKER`]),
/// for [`rllm_text::chat::encode_with_images`]. Returns them in that order, with `start` still 0.
/// Decodes none: rows and columns are those of the header, before any EXIF turn.
pub fn take(messages: &mut [Value], how: Use) -> Result<Vec<Picture>, ApiError> {
    let parts: Vec<&mut Value> = messages
        .iter_mut()
        .filter_map(|message| message.get_mut("content"))
        .filter_map(Value::as_array_mut)
        .flat_map(|parts| parts.iter_mut())
        .filter(|part| kind(part).is_some())
        .collect();
    if parts
        .iter()
        .any(|part| matches!(kind(part), Some("video" | "video_url")))
    {
        // The service runs with `--limit-mm-per-prompt` of no video.
        let message = "At most 0 video(s) may be provided in one prompt.";
        return Err(ApiError::bad_request(message).at("video"));
    }
    if let Some(part) = parts.iter().find(|part| kind(part) == Some("image")) {
        // The OpenAI form of an image is `image_url`.
        let message = format!(
            "unsupported content part type: '{}'",
            kind(part).unwrap_or_default()
        );
        return Err(ApiError::bad_request(message));
    }
    if parts.len() > MAX_IMAGES {
        let message = format!("At most {MAX_IMAGES} image(s) may be provided in one prompt.");
        return Err(ApiError::bad_request(message).at("image"));
    }
    let limits = Limits::default();
    let mut files = Vec::with_capacity(parts.len());
    for part in &parts {
        let bytes = file(url(part)?)?;
        let info = rllm_image::read_header(&bytes, &limits).map_err(refused)?;
        files.push((bytes, info));
    }
    let mut pictures = Vec::with_capacity(files.len());
    for (bytes, info) in files {
        let held = match how {
            Use::Refuse => return Err(ApiError::internal("images were taken without an encoder")),
            Use::Count => Held::Counted,
            Use::Prepare => Held::File(bytes.into()),
        };
        let grid = Grid::of(info.height as u64, info.width as u64).map_err(refused)?;
        pictures.push(Picture {
            start: 0,
            rows: grid.token_rows(),
            cols: grid.token_cols(),
            held,
        });
    }
    for (n, part) in parts.into_iter().enumerate() {
        *part = json!({"type": "image_url", MARKER: n});
    }
    Ok(pictures)
}

/// The number of the image that a part put in by [`take`] names.
pub fn marker(part: &Value) -> rllm_text::Result<usize> {
    let n = part.get(MARKER).and_then(Value::as_u64);
    n.map(|n| n as usize)
        .ok_or_else(|| rllm_text::Error("an image part that was not read".into()))
}

/// The type of a part that holds a picture or a video, which the template would render.
fn kind(part: &Value) -> Option<&str> {
    let kind = part.get("type").and_then(Value::as_str)?;
    matches!(kind, "image" | "image_url" | "video" | "video_url").then_some(kind)
}

/// The URL of an image part. `detail` changes nothing, but one that vLLM does not know is refused
/// as there (`detail.other` of `tools/target/ref/witness_vision.py`).
fn url(part: &Value) -> Result<&str, ApiError> {
    let image = part.get("image_url");
    let url = image
        .and_then(|image| image.get("url"))
        .and_then(Value::as_str);
    let url = url.ok_or_else(|| {
        ApiError::bad_request("an `image_url` part needs `image_url.url`, a data URL of the image")
    })?;
    match image.and_then(|image| image.get("detail")) {
        None | Some(Value::Null) => Ok(url),
        Some(Value::String(detail))
            if matches!(detail.as_str(), "auto" | "low" | "high" | "original") =>
        {
            Ok(url)
        }
        Some(_) => Err(ApiError::bad_request(
            "image_url.detail: Input should be 'auto', 'low', 'high' or 'original'",
        )),
    }
}

/// The bytes of the file a URL holds, as `load_from_url` of vLLM reads it, but for http(s).
fn file(url: &str) -> Result<Vec<u8>, ApiError> {
    if url
        .get(..5)
        .is_some_and(|head| head.eq_ignore_ascii_case("data:"))
    {
        let (spec, data) = url[5..].split_once(',').ok_or_else(|| {
            let head: String = url.chars().take(32).collect();
            let message = format!(
                "Invalid data URL {}: missing ',' separator.",
                py_repr(&head)
            );
            ApiError::bad_request(message)
        })?;
        if spec
            .rsplit_once(';')
            .is_none_or(|(_, encoding)| encoding != "base64")
        {
            // A 501, as vLLM answers it.
            return Err(ApiError::not_implemented(
                "Only base64 data URLs are supported for now.",
            ));
        }
        return BASE64.decode(data).map_err(|e| {
            ApiError::bad_request(format!(
                "Failed to load image: the base64 data is broken: {e}"
            ))
        });
    }
    let scheme = url
        .split_once(':')
        .map(|(scheme, _)| scheme.to_ascii_lowercase())
        .filter(|scheme| {
            !scheme.is_empty()
                && scheme
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"+-.".contains(&b))
        });
    match scheme.as_deref() {
        Some("http" | "https") => Err(ApiError::bad_request(
            "This server does not fetch images from http(s) URLs: send the image itself, as a data \
             URL (data:image/png;base64,...) in `image_url.url`, or on /v1/messages as an `image` \
             block with a base64 source.",
        )),
        Some("file") => Err(ApiError::bad_request(
            "Cannot load local files without `--allowed-local-media-path`.",
        )),
        _ => Err(ApiError::bad_request(
            "The URL must be either a HTTP, data or file URL.",
        )),
    }
}

/// Decodes where a panic of a decoder is caught: the request fails, the server goes on.
pub(super) fn decode_with(bytes: &[u8], limits: &Limits) -> Result<PreparedImage, ApiError> {
    guarded(|| rllm_image::prepare_with(bytes, limits))
}

fn guarded(
    decode: impl FnOnce() -> Result<PreparedImage, ImageError> + std::panic::UnwindSafe,
) -> Result<PreparedImage, ApiError> {
    match std::panic::catch_unwind(decode) {
        Ok(Ok(image)) => Ok(image),
        Ok(Err(e)) => Err(refused(e)),
        Err(_) => Err(ApiError::bad_request(
            "Failed to load image: the decoder failed on this file",
        )),
    }
}

pub(super) fn refused(e: ImageError) -> ApiError {
    let message = match e {
        ImageError::AspectRatio { width, height } => format!(
            "absolute aspect ratio must be smaller than {MAX_RATIO}, got {:?}",
            width.max(height) as f64 / width.min(height) as f64
        ),
        e => format!("Failed to load image: {e}"),
    };
    ApiError::bad_request(message)
}

/// `repr` of a Python string, for the texts vLLM writes with `!r`.
fn py_repr(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out += "\\\\",
            '\n' => out += "\\n",
            '\r' => out += "\\r",
            '\t' => out += "\\t",
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out += &format!("\\x{:02x}", c as u32),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn data_urls_are_read_as_vllm_reads_them() {
        let error = |url: &str| file(url).unwrap_err().message;
        assert_eq!(
            error("data:image/png;base64"),
            "Invalid data URL 'data:image/png;base64': missing ',' separator."
        );
        assert_eq!(
            error("data:image/png;base64AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"),
            "Invalid data URL 'data:image/png;base64AAAAAAAAAAA': missing ',' separator."
        );
        assert_eq!(
            error("data:image/png,abc"),
            "Only base64 data URLs are supported for now."
        );
        assert_eq!(file("data:image/png,abc").unwrap_err().status, 501);
        assert!(
            error("data:image/png;base64,@@@@").starts_with("Failed to load image: the base64")
        );
        assert!(error("data:image/png;base64,AAA").starts_with("Failed to load image: the base64"));
        assert!(
            error("data:image/png;base64,AA\nAA").starts_with("Failed to load image: the base64")
        );
        assert!(error("http://127.0.0.1:9/a.png").starts_with("This server does not fetch"));
        assert!(error("HTTPS://example.com/a.png").starts_with("This server does not fetch"));
        assert_eq!(
            error("file:///etc/hostname"),
            "Cannot load local files without `--allowed-local-media-path`."
        );
        for other in [
            "",
            "ftp://127.0.0.1/a.png",
            "a.png",
            "://x",
            "httpx://a/b.png",
        ] {
            assert_eq!(
                error(other),
                "The URL must be either a HTTP, data or file URL.",
                "{other}"
            );
        }
        // The media type is not looked at, as in vLLM; an absent one is fine.
        assert_eq!(file("data:image/jpeg;base64,AAEC").unwrap(), [0, 1, 2]);
        assert_eq!(file("DATA:;base64,AAE=").unwrap(), [0, 1]);
        assert_eq!(file("data:;base64,").unwrap(), [0u8; 0]);
        // Python ignores the bits after the last byte.
        assert_eq!(file("data:;base64,AAF=").unwrap(), [0, 1]);
    }

    #[test]
    fn a_decoder_that_panics_fails_its_request_only() {
        let error = guarded(|| panic!("a decoder that panics")).unwrap_err();
        assert_eq!(error.status.as_u16(), 400);
        assert_eq!(
            error.message,
            "Failed to load image: the decoder failed on this file"
        );
        let error = guarded(|| Err(ImageError::Truncated)).unwrap_err();
        assert_eq!(
            error.message,
            "Failed to load image: the image file is truncated"
        );
    }

    #[test]
    fn python_quotes_as_vllm_writes_them() {
        assert_eq!(py_repr("data:a"), "'data:a'");
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(py_repr("a'\"b"), "'a\\'\"b'");
        assert_eq!(py_repr("a\\b\n"), "'a\\\\b\\n'");
    }

    #[test]
    fn the_aspect_ratio_is_said_as_transformers_says_it() {
        let error = refused(ImageError::AspectRatio {
            width: 201,
            height: 1,
        });
        assert_eq!(
            error.message,
            "absolute aspect ratio must be smaller than 200, got 201.0"
        );
        assert_eq!(error.status.as_u16(), 400);
    }
}
