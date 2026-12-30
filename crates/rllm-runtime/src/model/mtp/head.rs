//! Smaller copies of the `lm_head` that only draft tokens.
//!
//! The product of a draft step with the BF16 `lm_head` is bound by the memory it reads, 970 MiB. A
//! copy that reads less is faster by as much. A guess that it gets wrong costs a token of speed: the
//! model checks every draft with its own head, which stays as it is. The two-bit copy reads some rows of
//! that one besides, to choose between its candidates.
use super::{H, invalid};
use crate::{
    Result,
    first_token::{BEST_WORDS, dim, rows},
    kernels::RUNTIME_CUDA_SRC,
    workspace,
};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaViewMut, LaunchConfig, PushKernelArg,
};
use std::{fmt, str::FromStr, sync::Arc};

/// Rows of streams that one launch takes.
const TILE: usize = 4;
/// Rows of the head that a block takes, in either format.
const BLOCK_ROWS: usize = 256;
/// Rows of the head of which the two-bit copy sends the best one to the BF16 head, spread evenly
/// over the vocabulary. A warp has them, `TWO_ROWS` in head.cu.
pub(crate) const GROUP: usize = 64;
/// Words of a turned row, `TURNED` in head.cu.
const TURNED: usize = 516;
/// Words of what a block writes for a row, `Best` in head.cu.
const PART: usize = 3;

/// What the MTP layer drafts with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DraftHead {
    /// The `lm_head` of the model itself.
    #[default]
    Bf16,
    /// A copy in E4M3 with a scale for each row, 485.9 MiB.
    Fp8,
    /// A copy in two bits, 122.2 MiB, which picks one row in 64. The BF16 `lm_head` decides between
    /// those.
    TwoBit,
}

impl FromStr for DraftHead {
    type Err = String;
    fn from_str(name: &str) -> std::result::Result<Self, String> {
        match name {
            "bf16" => Ok(Self::Bf16),
            "fp8" => Ok(Self::Fp8),
            "2bit" => Ok(Self::TwoBit),
            _ => Err(format!("a draft head {name}, not bf16, fp8 or 2bit")),
        }
    }
}

impl DraftHead {
    /// Bytes on the card of the copy of an `lm_head` of `vocab` rows: codes and a scale a row.
    pub fn card_bytes(self, vocab: usize) -> usize {
        match self {
            Self::Bf16 => 0,
            Self::Fp8 => vocab * (H + 4),
            Self::TwoBit => vocab * (H / 4 + 4),
        }
    }
}

impl fmt::Display for DraftHead {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Bf16 => "bf16",
            Self::Fp8 => "fp8",
            Self::TwoBit => "2bit",
        })
    }
}

/// A copy of an `lm_head` and the kernels that read it.
pub(crate) struct SmallHead {
    pub(crate) kind: DraftHead,
    vocab: usize,
    pub(crate) codes: CudaSlice<u8>,
    pub(crate) scales: CudaSlice<f32>,
    turn: CudaFunction,
    /// By rows of streams, from one to [`TILE`].
    best: [CudaFunction; TILE],
    last: CudaFunction,
}

impl SmallHead {
    /// Makes the copy on the card, straight from the BF16 rows there, without any other memory of the
    /// card.
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        lm_head: &CudaSlice<u16>,
        kind: DraftHead,
    ) -> Result<Self> {
        let (width, prefix) = match kind {
            DraftHead::Bf16 => return Err(invalid("the lm_head itself is no copy")),
            DraftHead::Fp8 => (H, "head_fp8"),
            DraftHead::TwoBit => (H / 4, "head_two"),
        };
        let vocab = rows(lm_head.len(), H)?;
        if !vocab.is_multiple_of(BLOCK_ROWS) {
            return Err(invalid(format!(
                "a draft head of {vocab} rows, no multiple of {BLOCK_ROWS}"
            )));
        }
        let ctx = stream.context();
        let info = rllm_cuda::GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
        let source = source();
        let module = ctx.load_module(rllm_cuda::compile_cuda_source(
            &source,
            info.compute_capability,
        )?)?;
        // SAFETY: the kernels below write all of both.
        let (mut codes, mut scales) =
            unsafe { (stream.alloc::<u8>(vocab * width)?, stream.alloc(vocab)?) };
        let count = dim(vocab)?;
        let block = |blocks| LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        if kind == DraftHead::Fp8 {
            let pack = module.load_function("head_pack_fp8")?;
            let mut call = stream.launch_builder(&pack);
            call.arg(lm_head)
                .arg(&mut codes)
                .arg(&mut scales)
                .arg(&count);
            // SAFETY: a warp reads the 2,048 numbers of a row and writes as many bytes and a scale.
            unsafe { call.launch(block(count.div_ceil(8)))? };
        } else {
            let pack = module.load_function("head_pack_two")?;
            let mut call = stream.launch_builder(&pack);
            call.arg(lm_head)
                .arg(&mut codes)
                .arg(&mut scales)
                .arg(&count);
            // SAFETY: a block reads the 2,048 numbers of a row and writes 512 bytes and a scale.
            unsafe { call.launch(block(count))? };
        }
        let on_host: Vec<f32> = stream.clone_dtoh(&scales)?;
        if let Some(at) = on_host.iter().position(|s| !s.is_finite()) {
            let token = match kind {
                DraftHead::TwoBit => at % GROUP * (vocab / GROUP) + at / GROUP,
                _ => at,
            };
            return Err(invalid(format!(
                "row {token} of the lm_head is not finite, so it cannot be a draft head"
            )));
        }
        let [a, b, c, d] =
            [1, 2, 3, 4].map(|rows| module.load_function(&format!("{prefix}_{rows}")));
        Ok(Self {
            kind,
            vocab,
            codes,
            scales,
            turn: module.load_function("head_turn")?,
            best: [a?, b?, c?, d?],
            last: module.load_function("head_final")?,
        })
    }

    /// Bytes on the card.
    pub(crate) fn device_bytes(&self) -> usize {
        self.codes.len() + 4 * self.scales.len()
    }

    /// The best token after each row of `x`, `[rows, 2048]`, in the four words of
    /// `TextOps::best_rows`. `lm_head` is what the copy was made from.
    pub(crate) fn best_rows(
        &self,
        stream: &Arc<CudaStream>,
        lm_head: &CudaSlice<u16>,
        x: &CudaSlice<u16>,
        out: &mut CudaViewMut<'_, u32>,
    ) -> Result<()> {
        let n = rows(x.len(), H)?;
        if lm_head.len() != self.vocab * H || out.len() < n * BEST_WORDS {
            return Err(invalid("a draft head of another shape than its lm_head"));
        }
        let (vocab, blocks) = (dim(self.vocab)?, self.vocab / BLOCK_ROWS);
        let mut part = workspace::uninit::<u32>(stream, n * blocks * PART)?;
        let two = self.kind == DraftHead::TwoBit;
        let turned = if two {
            let mut turned = workspace::uninit::<u32>(stream, n * TURNED)?;
            let mut call = stream.launch_builder(&self.turn);
            call.arg(x).arg(turned.write());
            // SAFETY: a block reads one row and writes the words of one.
            unsafe {
                call.launch(LaunchConfig {
                    grid_dim: (dim(n)?, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            Some(turned)
        } else {
            None
        };
        for at in (0..n).step_by(TILE) {
            let m = (n - at).min(TILE);
            let row = x.slice(at * H..(at + m) * H);
            let turned = turned
                .as_ref()
                .map(|t| t.slice(at * TURNED..(at + m) * TURNED));
            let mut parts = part
                .write()
                .slice_mut(at * blocks * PART..(at + m) * blocks * PART);
            let mut call = stream.launch_builder(&self.best[m - 1]);
            call.arg(&row);
            if let Some(turned) = &turned {
                call.arg(turned);
            }
            call.arg(&self.codes).arg(&self.scales);
            if two {
                call.arg(lm_head);
            }
            call.arg(&vocab).arg(&mut parts);
            // SAFETY: the blocks share all rows of the copy, and of the head, whose number is a
            // multiple of `BLOCK_ROWS`. Each writes `PART` words for each of `m` rows.
            unsafe {
                call.launch(LaunchConfig {
                    grid_dim: (dim(blocks)?, 1, 1),
                    block_dim: (if two { 128 } else { 256 }, 1, 1),
                    shared_mem_bytes: if two { 0 } else { (m * H * 2) as u32 },
                })?;
            }
        }
        let parts = dim(blocks)?;
        let mut call = stream.launch_builder(&self.last);
        call.arg(&part).arg(&parts).arg(out);
        // SAFETY: a block reads the parts of one row and writes its four words.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (dim(n)?, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(())
    }
}

fn source() -> String {
    format!("{RUNTIME_CUDA_SRC}\n{}", include_str!("head.cu"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_heads_have_names() {
        for kind in [DraftHead::Bf16, DraftHead::Fp8, DraftHead::TwoBit] {
            assert_eq!(kind.to_string().parse(), Ok(kind));
        }
        assert_eq!(DraftHead::default(), DraftHead::Bf16);
        assert!("4bit".parse::<DraftHead>().is_err());
    }

    #[test]
    #[ignore = "requires NVRTC, but no card"]
    fn the_kernels_compile_for_both_cards() -> Result<()> {
        for card in [(8, 9), (12, 0)] {
            rllm_cuda::compile_cuda_source(&source(), card)?;
        }
        Ok(())
    }
}
