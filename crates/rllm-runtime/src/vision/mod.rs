//! The image encoder of Qwen4-35B-A3B: 27 blocks and a merger that turn the patches of one image
//! into BF16 vectors of 2,048, one for each four patches, as Transformers 5.27.1 computes them
//! (`tools/target/ref/vision.py`).
//!
//! - [`load`]: the 333 tensors `model.visual.*` in one slab of the card.
//! - [`tables`]: positions, interpolation, cos and sin on the host in float32.
//! - [`encoder`]: the steps on the card, in rows and slices of attention, with cancel.
//! - [`replay`]: the check against the saved answers, for `rllm-replay-vision`.
//!
//! Wiring: make an [`Encoder`] with the stream of the card it is to run on (its own stream; it
//! touches no other buffer of the process), then call [`Encoder::encode`] for one image at a
//! time from one thread. Set the flag to stop an image between two steps.

mod encoder;
mod gemm;
pub mod load;
pub mod replay;
pub mod tables;
#[cfg(test)]
mod tests;

pub use encoder::{Encoded, Encoder, Image, Limits, NORM_EPS, Site, WORKSPACE_MOST};
pub use load::{VisionConfig, VisionWeights};
pub use tables::Mistake;
