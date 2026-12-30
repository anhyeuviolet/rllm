//! The real image encoder behind [`ImageEncoder`]: [`rllm_runtime::vision::Encoder`] in the primary
//! context of its card, which the band of the front shares on the second card, on a stream of its
//! own. It allocates everything when it loads, for the largest image, and nothing while it encodes;
//! attention runs in slices of queries and it looks at the cancel flag between two steps.
use super::{ImageEncoder, MakeEncoder};
use cudarc::driver::CudaStream;
use rllm_image::PreparedImage;
use rllm_runtime::{
    RuntimeError,
    vision::{Encoded, Encoder, Image, Limits, VisionConfig, WORKSPACE_MOST},
};
use std::{
    path::{Path, PathBuf},
    sync::{Arc, atomic::AtomicBool},
};

/// Patches of the largest image the service takes: 16,384 tokens of four.
pub const MAX_PATCHES: usize = (rllm_image::MAX_PIXELS / 256) as usize;
/// What a context of cuBLASLt and the module of kernels may take on the card beside the buffers;
/// measured: about 60 MiB on the RTX 5070 Ti.
pub const CONTEXT_MOST: u64 = 96 << 20;

pub struct CardEncoder {
    /// None only while it is dropped.
    encoder: Option<Encoder>,
}

impl ImageEncoder for CardEncoder {
    fn encode(
        &mut self,
        image: &PreparedImage,
        out: &mut [u16],
        cancel: &AtomicBool,
    ) -> rllm_runtime::Result<Encoded> {
        let grid = [1, image.grid.h as usize, image.grid.w as usize];
        let image = Image {
            grid,
            patches: &image.patches,
        };
        let encoder = self.encoder.as_mut().expect("dropped only once");
        encoder.encode(&image, out, cancel)
    }
}

/// The card has its memory back when the encoder goes, before the band of the front comes back
/// there and asks the card how much is free: what its stream still runs ends first, its buffers go
/// (cudarc frees them on the stream, into the pool of the card), and the pool gives what it keeps
/// back to the card. An encoder that never returns from a call of the card is never dropped: its
/// memory stays until the server ends.
impl Drop for CardEncoder {
    fn drop(&mut self) {
        let Some(encoder) = self.encoder.take() else {
            return;
        };
        let stream = encoder.stream().clone();
        // A card that failed says so here too; its memory goes with the context all the same.
        let _ = stream.synchronize();
        drop(encoder);
        if let Err(e) = give_back(&stream) {
            eprintln!("images: the memory of the encoder was not given back to its card: {e}");
        }
    }
}

/// Waits for the frees on `stream`, then trims the pool that its allocations come from: the
/// current pool of the card, which `cuMemAllocAsync` uses, to nothing kept.
fn give_back(stream: &Arc<CudaStream>) -> Result<(), cudarc::driver::DriverError> {
    stream.synchronize()?;
    let ctx = stream.context();
    ctx.bind_to_thread()?;
    // SAFETY: the device is that of a live context, and the pool its current one; a trim leaves
    // what is still allocated from it alone.
    unsafe {
        let pool = cudarc::driver::result::device::get_mem_pool(ctx.cu_device())?;
        cudarc::driver::result::mem_pool::trim_to(pool, 0)
    }
}

/// Where the encoder reads its weights from, and on which card it runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Place {
    /// A checkpoint directory or one Safetensors file of `model.visual.*`.
    pub weights: PathBuf,
    /// config.json with `vision_config`.
    pub config: PathBuf,
    /// The CUDA ordinal of its card.
    pub ordinal: usize,
}

/// What the encoder will take on its card, known before it loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cost {
    pub weights: u64,
    /// Its buffers, the workspace of cuBLASLt and [`CONTEXT_MOST`].
    pub work: u64,
}

impl Cost {
    pub fn total(&self) -> u64 {
        self.weights + self.work
    }

    /// From the config alone, for the largest image and the rows of [`Limits::for_card`].
    pub fn of(config: &Path) -> Result<Self, String> {
        let config = VisionConfig::read(config).map_err(|e| e.to_string())?;
        let limits = Limits {
            max_patches: MAX_PATCHES,
            rows: 2048,
            queries: 64,
            ahead: 8,
        };
        Ok(Self {
            weights: config.card_bytes(),
            work: (limits.buffer_bytes(&config) + WORKSPACE_MOST) as u64 + CONTEXT_MOST,
        })
    }
}

/// Loads the encoder in the primary context of its card. What it took is the measured
/// [`Encoder::work_bytes`] and [`rllm_runtime::vision::VisionWeights::card_bytes`].
pub fn load(place: &Place) -> Result<(CardEncoder, Cost), String> {
    let ctx = cudarc::driver::CudaContext::new(place.ordinal).map_err(|e| e.to_string())?;
    let stream = ctx.new_stream().map_err(|e| e.to_string())?;
    let limits = Limits::for_card(&stream, MAX_PATCHES).map_err(|e| e.to_string())?;
    let encoder = Encoder::load(stream, &place.weights, &place.config, limits, false)
        .map_err(|e: RuntimeError| e.to_string())?;
    let cost = Cost {
        weights: encoder.weights().card_bytes(),
        work: encoder.work_bytes() as u64,
    };
    let encoder = Some(encoder);
    Ok((CardEncoder { encoder }, cost))
}

/// Builds the encoder on the thread of images each time it is wanted: at start, after a fault,
/// and when its card comes back. The first load says what it took.
pub fn factory(place: Place) -> MakeEncoder {
    let mut loads = 0u64;
    Box::new(move || {
        let (encoder, cost) = load(&place)?;
        loads += 1;
        let mib = |b: u64| b.div_ceil(1 << 20);
        if loads == 1 {
            eprintln!(
                "images: the encoder took {} MiB of card {} ({} MiB of weights, {} MiB of work)",
                mib(cost.total()),
                place.ordinal,
                mib(cost.weights),
                mib(cost.work)
            );
        }
        Ok(Box::new(encoder) as Box<dyn ImageEncoder>)
    })
}
