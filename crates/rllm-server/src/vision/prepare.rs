//! Decoding the images of a request on its way to the engine.
//!
//! The reader of the body has only read the headers ([`super::source::take`]), so that decoding
//! never holds one of [`crate::policy::READERS`]: four large images there stalled every text
//! request for seconds. Here, in this order, each check cheaper than the next:
//!
//! 1. the encoder is up (else a 503) and the queue of the engine has room (else the 429 of a full
//!    queue), before anything is decoded;
//! 2. the memory of images has room for the patches and vectors that the headers promise (else a
//!    429, or a 400 for a request that would never fit);
//! 3. a file that was decoded before, whose vectors are still kept, takes them and is done: the same
//!    bytes always give the same image;
//! 4. each other image decodes on a blocking thread, with one of [`super::Limits::decoders`] places and
//!    the MiB of [`rllm_image::peak_bytes`] out of [`super::Limits::decode_bytes`], which the
//!    decoding keeps until it ends. A client that leaves drops this future: the image being
//!    decoded runs to its end (a decoder cannot be stopped in the middle, and its memory stays
//!    counted until then) and the others never start.
use super::{
    Held, Known, PATCH_BYTES_PER_TOKEN, Picture, Prepared, VECTOR_BYTES_PER_TOKEN, Vision,
    budget::{Hold, Short},
    mib,
    source::{self, decode_with},
};
use crate::{error::ApiError, metrics::ImageFailure, request::Prompt};
use rllm_image::{Limits, read_header};
use std::sync::{Arc, atomic::Ordering::Relaxed};

/// Decodes every image of `prompt` that still is a file, and puts its share of the memory of
/// images into the prompt.
pub async fn images(vision: &Vision, prompt: &mut Prompt) -> Result<(), ApiError> {
    let files = prompt
        .images
        .iter()
        .filter(|p| matches!(p.held, Held::File(_)))
        .count();
    if files == 0 {
        return Ok(());
    }
    let counts = &vision.counts;
    counts.requests.fetch_add(1, Relaxed);
    counts.images.fetch_add(prompt.images.len() as u64, Relaxed);
    vision.usable()?;
    // Its place in the queue, kept until the engine thread takes it, or it fails.
    let place = vision.room()?;
    let mut hold = share(vision, &prompt.images)?;
    for picture in prompt.images.iter_mut() {
        if let Held::File(bytes) = &picture.held {
            let bytes = bytes.clone();
            let file = hold.split(bytes.len() as u64);
            let decoded = decode(vision, picture, bytes).await;
            // The file is decoded (or refused): its bytes go, and their share with them.
            drop(file);
            decoded.inspect_err(|_| counts.failed(ImageFailure::File))?;
            // The share of its patches goes with them; from the cache there are none to hold.
            let patches = hold.split(picture.tokens() as u64 * PATCH_BYTES_PER_TOKEN);
            if let Held::Encode(image) = &mut picture.held {
                Arc::get_mut(image).expect("just made").hold = Some(patches);
            }
        }
    }
    // What is left is that of the vectors, held until the request ends.
    prompt.holds.push(hold);
    prompt.place = Some(place);
    Ok(())
}

/// The share of the memory of images that the request holds from now on: the bytes of its files
/// until each is decoded (a request that waits for a decoder keeps them), and the patches and
/// vectors that their headers promise. The vectors of images found in the cache count too, though
/// the cache holds them as well: so a request costs the same whatever the cache keeps.
fn share(vision: &Vision, pictures: &[Picture]) -> Result<Hold, ApiError> {
    let tokens: u64 = pictures.iter().map(|p| p.tokens() as u64).sum();
    let files: u64 = pictures
        .iter()
        .map(|p| match &p.held {
            Held::File(bytes) => bytes.len() as u64,
            _ => 0,
        })
        .sum();
    let bytes = tokens * (PATCH_BYTES_PER_TOKEN + VECTOR_BYTES_PER_TOKEN) + files;
    let budget = &vision.held;
    budget.take(bytes).map_err(|short| {
        let mib = |bytes: u64| bytes.div_ceil(1 << 20);
        match short {
            Short::Never => {
                vision.counts.failed(ImageFailure::File);
                ApiError::bad_request(format!(
                    "the images of this request need {} MiB to be read, more than the {} MiB \
                     this server gives images (--image-ram-mib)",
                    mib(bytes),
                    mib(budget.cap())
                ))
            }
            Short::Now => {
                vision.counts.failed(ImageFailure::Busy);
                vision.metrics.rejected.fetch_add(1, Relaxed);
                rllm_runtime::engine::Rejected::QueueFull.into()
            }
        }
    })
}

/// Decodes the file of `picture` beside the HTTP threads, within the limits of decoding, and
/// puts in its place the decoded image, or its vectors from the cache.
async fn decode(vision: &Vision, picture: &mut Picture, bytes: Arc<[u8]>) -> Result<(), ApiError> {
    let limits = Limits::default();
    let info = read_header(&bytes, &limits).map_err(source::refused)?;
    let peak = rllm_image::peak_bytes(&info);
    if peak > vision.limits.decode_bytes {
        return Err(ApiError::bad_request(format!(
            "Failed to load image: decoding an image of {} x {} may take {} MiB, more than the {} \
             MiB this server decodes at once (--image-decode-mib)",
            info.width,
            info.height,
            mib(peak),
            mib(vision.limits.decode_bytes)
        )));
    }
    let gone = || ApiError::unavailable("the decoding of images has stopped");
    // Beside the HTTP threads too: a file may have tens of MiB.
    let named = bytes.clone();
    let file = tokio::task::spawn_blocking(move || rllm_image::file_id(&named))
        .await
        .map_err(|_| gone())?;
    if let Some((Known { id, rows, cols }, vectors)) = vision.known(&file) {
        (picture.rows, picture.cols) = (rows, cols);
        picture.held = Held::Ready { id, vectors };
        return Ok(());
    }
    let place = vision.decoders.clone().acquire_owned().await;
    let room = vision
        .decode_mib
        .clone()
        .acquire_many_owned(mib(peak) as u32);
    let (place, room) = (place.map_err(|_| gone())?, room.await.map_err(|_| gone())?);
    // The places go with the work: one whose client left still counts until it ends.
    let counts = vision.counts.clone();
    let work = move || {
        let _held = (place, room);
        counts.decoding.fetch_add(1, Relaxed);
        let decoded = decode_with(&bytes, &limits);
        counts.decoding.fetch_sub(1, Relaxed);
        counts.decoded.fetch_add(1, Relaxed);
        decoded
    };
    let image = tokio::task::spawn_blocking(work)
        .await
        .unwrap_or_else(|_| Err(ApiError::internal("decoding the image failed")))?;
    // The header counted the tokens of the prompt; the EXIF turn may swap rows and columns.
    let (rows, cols) = (image.grid.token_rows(), image.grid.token_cols());
    if rows as usize * cols as usize != picture.tokens() {
        return Err(ApiError::bad_request(
            "Failed to load image: the decoded size differs from the header",
        ));
    }
    (picture.rows, picture.cols) = (rows, cols);
    let id = image.id;
    vision.learn(file, Known { id, rows, cols });
    picture.held = match vision.cached(&image.id) {
        Some(vectors) => Held::Ready {
            id: image.id,
            vectors,
        },
        None => Held::Encode(Arc::new(Prepared::new(image))),
    };
    Ok(())
}
