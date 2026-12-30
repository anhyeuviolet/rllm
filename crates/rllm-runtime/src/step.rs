//! The input of one decode step over a few rows, as `StepRows` in `kernels.rs` reads it.
//!
//! A row is one position of one session. Consecutive positions of a session form a group and run
//! as a causal chain; groups do not see each other. Everything that tells sessions apart is data
//! on the device, so one recorded graph serves any sessions. Each row gets exactly the arithmetic
//! it would get in a step of its own, whatever shares the step with it.
use cudarc::driver::{CudaSlice, CudaView};

/// Rows in one step at most.
pub const MAX_ROWS: usize = 16;
/// Decoder layers, then one place for the state of the PLE.
pub(crate) const PLE_STATE: usize = 40;
pub(crate) const PLE_ROW_BYTES: usize = 2048;

/// Rows of a step, with room for those of the PLE in `PLE` of them, and the state of `LAYERS` layers.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct RowsInput<const PLE: usize, const LAYERS: usize> {
    pub id: [u32; MAX_ROWS],
    pub past: [i32; MAX_ROWS],
    first: [i32; MAX_ROWS],
    count: [i32; MAX_ROWS],
    group: [i32; MAX_ROWS],
    pub min_p: [u32; MAX_ROWS],
    pub temperature: [f32; MAX_ROWS],
    pub ln_min_p: [f32; MAX_ROWS],
    pub cos: [[u16; 64]; MAX_ROWS],
    pub sin: [[u16; 64]; MAX_ROWS],
    pub ple: [[u8; PLE_ROW_BYTES]; PLE],
    state: [[[u64; MAX_ROWS]; 4]; LAYERS],
}

/// A step of the whole model.
pub(crate) type StepInput = RowsInput<MAX_ROWS, { PLE_STATE + 1 }>;
/// A step of one layer that stands alone, whose state is that of layer 0.
pub(crate) type LayerInput = RowsInput<0, 1>;

const ROWS_BYTES: usize = 8 * 4 * MAX_ROWS + 2 * 128 * MAX_ROWS;
const STATE_AT: usize = ROWS_BYTES + PLE_ROW_BYTES * MAX_ROWS;
const LAYER_BYTES: usize = 4 * 8 * MAX_ROWS;
pub(crate) const STEP_BYTES: usize = STATE_AT + (PLE_STATE + 1) * LAYER_BYTES;
const _: () = assert!(size_of::<StepInput>() == STEP_BYTES);
const _: () = assert!(std::mem::offset_of!(StepInput, ple) == ROWS_BYTES);
const _: () = assert!(std::mem::offset_of!(StepInput, state) == STATE_AT);
pub(crate) const LAYER_STEP_BYTES: usize = ROWS_BYTES + LAYER_BYTES;
const _: () = assert!(size_of::<LayerInput>() == LAYER_STEP_BYTES);
const _: () = assert!(std::mem::offset_of!(LayerInput, state) == ROWS_BYTES);

impl<const PLE: usize, const LAYERS: usize> RowsInput<PLE, LAYERS> {
    /// The step in `bytes`, which must have the alignment of a `u64`.
    pub fn new(bytes: &mut [u8]) -> &mut Self {
        let step = Self::of(bytes);
        step.count = [0; MAX_ROWS];
        step
    }
    /// As `new`, with the groups that `bytes` has already.
    pub fn of(bytes: &mut [u8]) -> &mut Self {
        assert!(bytes.len() == size_of::<Self>() && bytes.as_ptr().cast::<u64>().is_aligned());
        // SAFETY: size and alignment were checked, and every bit pattern is a valid value.
        unsafe { &mut *bytes.as_mut_ptr().cast::<Self>() }
    }
    /// Makes rows `first..first + count` group `g`.
    pub fn group(&mut self, g: usize, first: usize, count: usize) {
        self.first[g] = first as i32;
        self.count[g] = count as i32;
        self.group[first..first + count].fill(g as i32);
    }
    /// Copies a speculative step and changes each group's row count to its accepted prefix.
    pub fn commit_of(&mut self, window: &Self, accepted: &[i32]) {
        *self = *window;
        for (count, &accepted) in self.count.iter_mut().zip(accepted) {
            *count = accepted;
        }
    }
    /// Rows of every group.
    #[cfg(test)]
    pub fn counts(&self) -> [i32; MAX_ROWS] {
        self.count
    }
    /// Device addresses of the state of group `g` in one layer. A DeltaNet layer has its
    /// convolution history and state, an attention layer its keys, values, compressed groups
    /// and group tail.
    pub fn state(&mut self, layer: usize, g: usize, addresses: &[u64]) {
        for (kind, &address) in self.state[layer].iter_mut().zip(addresses) {
            kind[g] = address;
        }
    }
}

/// A [`StepInput`] or a [`LayerInput`] on the device.
pub(crate) struct Step<'a> {
    pub rows: usize,
    pub regime: Regime,
    buf: &'a CudaSlice<u8>,
    /// Where it starts, and where its states do.
    at: usize,
    states: usize,
}
impl<'a> Step<'a> {
    pub fn new(buf: &'a CudaSlice<u8>, rows: usize, regime: Regime) -> Self {
        assert!((1..=MAX_ROWS).contains(&rows));
        Self {
            rows,
            regime,
            buf,
            at: 0,
            states: STATE_AT,
        }
    }
    /// The first `rows` rows of the `i`-th [`LayerInput`] in `buf`.
    pub fn of_layer(buf: &'a CudaSlice<u8>, i: usize, rows: usize, regime: Regime) -> Self {
        let at = i * LAYER_STEP_BYTES;
        Self {
            at,
            states: at + ROWS_BYTES,
            ..Self::new(buf, rows, regime)
        }
    }
    pub fn input(&self) -> CudaView<'a, u8> {
        self.buf.slice(self.at..self.at + ROWS_BYTES)
    }
    pub fn ple(&self) -> CudaView<'a, u8> {
        assert_eq!(self.states, STATE_AT, "a layer alone has no PLE rows");
        self.buf
            .slice(ROWS_BYTES..ROWS_BYTES + self.rows * PLE_ROW_BYTES)
    }
    pub fn state(&self, layer: usize) -> CudaView<'a, u8> {
        let at = self.states + layer * LAYER_BYTES;
        self.buf.slice(at..at + LAYER_BYTES)
    }
}

/// Which attention kernels the rows of a step need. Each kernel skips the rows of the others.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Regime {
    /// Some row sees at most 256 tokens.
    pub small: bool,
    /// Some row sees more.
    pub split: bool,
    /// Some row has more groups than the budget, and few enough for the scalar kernel.
    pub scalar: bool,
    /// Some row has so many groups that Tensor Cores score them.
    pub mma: bool,
    /// Groups a row of scores has room for, 0 when every row fits the budget. It grows in
    /// powers of two, so that a long answer records few graphs.
    pub stride: usize,
}

/// Up to this many groups the scalar kernel scores them, as in a prompt.
pub(crate) const SCALAR_GROUPS: usize = 1024;

impl Regime {
    /// For rows at the positions `past`.
    pub fn of(past: impl IntoIterator<Item = usize>, budget: usize, has_mma: bool) -> Self {
        let mut r = Self {
            small: false,
            split: false,
            scalar: false,
            mma: false,
            stride: 0,
        };
        for past in past {
            let groups = (past + 1) / 4;
            *(if past < 256 {
                &mut r.small
            } else {
                &mut r.split
            }) = true;
            if past + 1 > budget {
                let mma = has_mma && groups > SCALAR_GROUPS;
                *(if mma { &mut r.mma } else { &mut r.scalar }) = true;
                r.stride = r.stride.max(groups.next_power_of_two().max(SCALAR_GROUPS));
            }
        }
        r
    }
}

#[cfg(any(test, feature = "testing"))]
pub(crate) mod testing {
    use super::*;
    use crate::Result;
    use cudarc::driver::CudaStream;
    use std::sync::Arc;

    /// Pseudo-random BF16 values in [-1, 1), different for every seed. Long arrays repeat after an
    /// odd length, so that no two rows of a matrix are the same.
    pub fn noise(stream: &Arc<CudaStream>, len: usize, seed: u64) -> Result<CudaSlice<u16>> {
        const PERIOD: usize = (1 << 20) + 7;
        let mut x = seed.wrapping_mul(0x9e37_79b9) + 1;
        let mut host: Vec<_> = (0..len.min(PERIOD))
            .map(|_| {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                rllm_checkpoint::fp8::f32_to_bf16_rne((x >> 40) as f32 / (1u32 << 23) as f32 - 1.)
            })
            .collect();
        // Whole periods up to the last one.
        while host.len() < len {
            let more = host.len().min(len - host.len());
            host.extend_from_within(..more);
        }
        Ok(stream.clone_htod(&host)?)
    }

    /// BF16 values on the device as FP32.
    #[cfg(test)]
    pub fn floats<S>(stream: &Arc<CudaStream>, x: &S) -> Result<Vec<f32>>
    where
        S: cudarc::driver::DevicePtr<u16>,
    {
        let host = stream.clone_dtoh(x)?;
        let float = |&v| rllm_checkpoint::fp8::bf16_to_f32(v);
        Ok(host.iter().map(float).collect())
    }

    /// Every row of `x` times every row of `w`, both of width `k`, in FP32 on the CPU.
    #[cfg(test)]
    pub fn times(x: &[f32], w: &[f32], k: usize) -> Vec<f32> {
        assert!(x.len().is_multiple_of(k) && w.len().is_multiple_of(k));
        let mut out = Vec::with_capacity(x.len() / k * (w.len() / k));
        for x in x.chunks(k) {
            for w in w.chunks(k) {
                let mut sum = 0f32;
                for (x, w) in x.iter().zip(w) {
                    sum += x * w;
                }
                out.push(sum);
            }
        }
        out
    }

    /// A step on the device, as `fill` writes it.
    #[cfg(test)]
    pub fn upload(
        stream: &Arc<CudaStream>,
        fill: impl FnOnce(&mut StepInput),
    ) -> Result<CudaSlice<u8>> {
        let mut words = vec![0u64; STEP_BYTES / 8];
        // SAFETY: plain integers of the same total size.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), STEP_BYTES) };
        fill(StepInput::new(bytes));
        Ok(stream.clone_htod(&*bytes)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regimes_follow_the_positions() {
        let of = |past: &[usize]| Regime::of(past.iter().copied(), 2048, true);
        let r = of(&[0, 255]);
        assert!(r.small && !r.split && r.stride == 0);
        let r = of(&[255, 256, 2047]);
        assert!(r.small && r.split && r.stride == 0);
        let r = of(&[2048]);
        assert!(!r.small && r.scalar && !r.mma && r.stride == 1024);
        // 1,024 groups, then 1,025.
        assert_eq!(of(&[4098]), r);
        let r = of(&[4099]);
        assert!(!r.scalar && r.mma && r.stride == 2048);
        let r = of(&[3000, 262_143]);
        assert!(r.scalar && r.mma && r.stride == 65536);
        // Without Tensor Cores the scalar kernel scores any number of groups.
        let r = Regime::of([262_143], 2048, false);
        assert!(r.scalar && !r.mma && r.stride == 65536);
        // 65,536 complete groups and three tokens, then a group more, up to the last position.
        let stride = |past| of(&[past]).stride;
        assert_eq!([stride(262_146), stride(262_147)], [65_536, 131_072]);
        assert_eq!([stride(524_290), stride(524_291)], [131_072, 262_144]);
        assert_eq!(stride(1_048_575), 262_144);
    }

    #[test]
    fn commit_input_copies_state_and_accepted_counts() {
        let mut window_words = vec![0u64; STEP_BYTES / 8];
        let window_bytes = unsafe {
            std::slice::from_raw_parts_mut(window_words.as_mut_ptr().cast::<u8>(), STEP_BYTES)
        };
        let window = StepInput::new(window_bytes);
        window.id[0] = 17;
        window.group(0, 0, 3);
        window.group(1, 3, 2);
        window.state(0, 0, &[11, 12, 13, 14]);

        let mut commit_words = vec![0u64; STEP_BYTES / 8];
        let commit_bytes = unsafe {
            std::slice::from_raw_parts_mut(commit_words.as_mut_ptr().cast::<u8>(), STEP_BYTES)
        };
        let commit = StepInput::new(commit_bytes);
        commit.commit_of(window, &[2, 1]);

        assert_eq!(commit.id[0], 17);
        assert_eq!(&commit.count[..2], &[2, 1]);
        assert_eq!(
            commit.state[0]
                .iter()
                .map(|kind| kind[0])
                .collect::<Vec<_>>(),
            vec![11, 12, 13, 14]
        );
    }
}
