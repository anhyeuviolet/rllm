//! The encoder of one image: patches -> BF16 vectors of 2,048, one for each four patches.
//!
//! Every step works on `rows` rows at a time, and attention on `queries` queries at a time over
//! all keys, so that no launch runs long on a card that others share. Between two steps the
//! caller's flag can stop the image, and at most `ahead` steps are queued on the stream. All
//! buffers are made at load for the largest image allowed; nothing is allocated while an image
//! is read. The products always have `rows` rows (the last step of an image computes rows past
//! its end, which nothing reads), so that their algorithms are fixed at load.

use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cudarc::driver::{
    CudaEvent, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg, sys,
};
use rllm_cuda::{GpuDeviceInfo, compile_cuda_source};

use super::gemm::Linear;
use super::load::{VisionConfig, VisionWeights};
use super::tables::{self, ANGLES, HEAD_DIM, HEADS, MERGE, Mistake, PATCH_VALUES};
use crate::gemm::bind_context_once;
use crate::{Result, RuntimeError};

const HIDDEN: usize = HEADS * HEAD_DIM;
/// Queries of one attention block of the kernel.
const QUERY_BLOCK: usize = 64;
/// eps of every layer norm of the encoder (`HF:1797`, `HF:1913-1914`).
pub const NORM_EPS: f32 = 1e-6;

/// What the encoder is sized for, fixed at load.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// The largest image, in patches (64 to 65,536 in the service).
    pub max_patches: usize,
    /// Rows of every row by row step; a multiple of 64.
    pub rows: usize,
    /// Queries of one attention launch; a multiple of 64.
    pub queries: usize,
    /// Steps queued on the stream before the oldest is waited for.
    pub ahead: usize,
}

impl Limits {
    /// About two attention blocks for each SM in a launch: 256 queries on the 34 SMs of the RTX
    /// 4060 Ti, 512 on the 70 of the RTX 5070 Ti.
    pub fn for_card(stream: &Arc<CudaStream>, max_patches: usize) -> Result<Self> {
        let ctx = stream.context();
        let info = GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
        let blocks = (2 * info.sm_count as usize / HEADS).clamp(1, 32);
        Ok(Self {
            max_patches,
            rows: 2048,
            queries: blocks * QUERY_BLOCK,
            ahead: 8,
        })
    }

    /// Bytes of the buffers that [`Encoder::load`] makes for these limits, without the
    /// workspace of cuBLASLt ([`WORKSPACE_MOST`] at most): known before anything is allocated,
    /// so that a server can refuse a card it does not fit. [`Encoder::work_bytes`] is this plus
    /// that workspace.
    pub fn buffer_bytes(&self, config: &VisionConfig) -> usize {
        let (rows, cap) = (self.rows, round_up(self.max_patches, self.rows));
        let wide = config.intermediate_size.max(3 * HIDDEN).max(PATCH_VALUES);
        let (u16s, f32s, i32s) = (2, 4, 4);
        u16s * (cap * HIDDEN + 3 * HEADS * cap * HEAD_DIM)
            + f32s * 2 * cap * ANGLES
            + i32s * cap * 4
            + f32s * cap * 4
            + u16s * (cap / (MERGE * MERGE) * config.out_hidden_size)
            + u16s * rows * (3 * HIDDEN + wide)
            + rows * PATCH_VALUES
            + u16s * 256
    }
}

/// The most that the workspace of cuBLASLt of the encoder takes (32 MiB from compute capability
/// 9, 4 MiB below).
pub const WORKSPACE_MOST: usize = 32 << 20;

/// One image as `rllm-image` cuts it, as `vision.py` stores `patches_u8`: `grid` is (1, height,
/// width) in patches of 16, both even; `patches` is [height x width, 1536] of u8, each patch 3
/// colours x 2 frames x 16 x 16, the four patches of a token one after another.
#[derive(Debug, Clone, Copy)]
pub struct Image<'a> {
    pub grid: [usize; 3],
    pub patches: &'a [u8],
}

impl Image<'_> {
    pub fn patches(&self) -> usize {
        self.grid[1] * self.grid[2]
    }
    pub fn tokens(&self) -> usize {
        self.patches() / (MERGE * MERGE)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoded {
    Done,
    /// The flag was set; the stream is idle and the encoder can take the next image.
    Cancelled,
}

/// Where a GELU runs: the blocks have tanh, the merger erf.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Site {
    Block,
    Merger,
}

struct Kernels {
    pixels: CudaFunction,
    embed: CudaFunction,
    norm: CudaFunction,
    add: CudaFunction,
    gelu: CudaFunction,
    split: CudaFunction,
    attention: CudaFunction,
}

struct BlockWeights {
    norm1: [u64; 2],
    qkv: [u64; 2],
    proj: [u64; 2],
    norm2: [u64; 2],
    fc1: [u64; 2],
    fc2: [u64; 2],
}

/// A buffer of the card and its address.
struct Buffer<T> {
    slice: CudaSlice<T>,
    ptr: u64,
}

impl<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits> Buffer<T> {
    fn new(stream: &Arc<CudaStream>, len: usize) -> Result<Self> {
        let slice = stream.alloc_zeros::<T>(len.max(1))?;
        let ptr = slice.device_ptr(stream).0;
        Ok(Self { slice, ptr })
    }
    fn at(&self, element: usize) -> u64 {
        self.ptr + (element * std::mem::size_of::<T>()) as u64
    }
    fn bytes(&self) -> usize {
        self.slice.len() * std::mem::size_of::<T>()
    }
}

/// Waits so that at most `ahead` steps are queued, and looks at the flag before each step.
struct Pacer {
    events: Vec<CudaEvent>,
    steps: usize,
}

/// The encoder on one card. It owns its weights and buffers and works on the stream it was
/// given; nothing else may use them. `Send`, so that it can be made on one thread and run on
/// another, one image at a time.
pub struct Encoder {
    stream: Arc<CudaStream>,
    pub config: VisionConfig,
    pub limits: Limits,
    weights: VisionWeights,
    linear: Linear,
    k: Kernels,
    blocks: Vec<BlockWeights>,
    patch: [u64; 2],
    position_table: u64,
    merger: [u64; 6],
    /// Rows of the big buffers: the largest image, rounded up to `rows`.
    cap: usize,
    x: Buffer<u16>,
    q: Buffer<u16>,
    key: Buffer<u16>,
    vt: Buffer<u16>,
    cos: Buffer<f32>,
    sin: Buffer<f32>,
    index: Buffer<i32>,
    weight: Buffer<f32>,
    out: Buffer<u16>,
    a: Buffer<u16>,
    b: Buffer<u16>,
    c: Buffer<u16>,
    o: Buffer<u16>,
    staging: Buffer<u8>,
    table: Buffer<u16>,
    host: HostTables,
    pacer: Pacer,
    /// Patches of the image the tables were made for.
    n: usize,
    grid: [usize; 3],
    mistake: Option<Mistake>,
}

#[derive(Default)]
struct HostTables {
    index: Vec<i32>,
    weight: Vec<f32>,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

/// Taps and weights of the position table, cos and sin, as the card holds them.
pub(super) type CardTables = (Vec<i32>, Vec<f32>, Vec<f32>, Vec<f32>);

fn round_up(x: usize, to: usize) -> usize {
    x.div_ceil(to) * to
}

fn elementwise(count: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (count.div_ceil(256).clamp(1, 4096) as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Encoder {
    /// Loads the 333 tensors from `weights` (a checkpoint directory or one Safetensors file)
    /// with the `vision_config` of `config`, makes every buffer for `limits`, and encodes a small
    /// image once so that every kernel and product is loaded before the first real one.
    pub fn load(
        stream: Arc<CudaStream>,
        weights: &Path,
        config: &Path,
        limits: Limits,
        check: bool,
    ) -> Result<Self> {
        let config = VisionConfig::read(config)?;
        if limits.rows == 0
            || limits.queries == 0
            || !limits.rows.is_multiple_of(QUERY_BLOCK)
            || !limits.queries.is_multiple_of(QUERY_BLOCK)
            || limits.ahead == 0
            || limits.max_patches < 64
        {
            return Err(RuntimeError::Invalid(format!(
                "vision limits {limits:?}: rows and queries are multiples of {QUERY_BLOCK}, none is zero"
            )));
        }
        let ctx = stream.context().clone();
        bind_context_once(&ctx)?;
        let info = GpuDeviceInfo::probe(&ctx, ctx.ordinal())?;
        let module = ctx.load_module(compile_cuda_source(
            include_str!("vision.cu"),
            info.compute_capability,
        )?)?;
        let k = Kernels {
            pixels: module.load_function("vision_pixels")?,
            embed: module.load_function("vision_embed")?,
            norm: module.load_function("vision_norm")?,
            add: module.load_function("vision_add")?,
            gelu: module.load_function("vision_gelu")?,
            split: module.load_function("vision_split")?,
            attention: module.load_function("vision_attention")?,
        };
        let weights = VisionWeights::load(weights, &config, &stream, check)?;
        let w = |name: &str| weights.ptr(name);
        let pair = |name: &str| -> Result<[u64; 2]> {
            Ok([w(&format!("{name}.weight"))?, w(&format!("{name}.bias"))?])
        };
        let blocks = (0..config.depth)
            .map(|i| {
                let p = |n: &str| pair(&format!("blocks.{i}.{n}"));
                Ok(BlockWeights {
                    norm1: p("norm1")?,
                    qkv: p("attn.qkv")?,
                    proj: p("attn.proj")?,
                    norm2: p("norm2")?,
                    fc1: p("mlp.linear_fc1")?,
                    fc2: p("mlp.linear_fc2")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let patch = pair("patch_embed.proj")?;
        let position_table = w("pos_embed.weight")?;
        let [n1, n2] = pair("merger.norm")?;
        let [f1, b1] = pair("merger.linear_fc1")?;
        let [f2, b2] = pair("merger.linear_fc2")?;
        let merger = [n1, n2, f1, b1, f2, b2];

        let rows = limits.rows;
        let cap = round_up(limits.max_patches, rows);
        let wide = config.intermediate_size.max(3 * HIDDEN).max(PATCH_VALUES);
        let out_width = config.out_hidden_size;
        let table = Buffer::new(&stream, 256)?;
        let mut encoder = Self {
            x: Buffer::new(&stream, cap * HIDDEN)?,
            q: Buffer::new(&stream, HEADS * cap * HEAD_DIM)?,
            key: Buffer::new(&stream, HEADS * cap * HEAD_DIM)?,
            vt: Buffer::new(&stream, HEADS * HEAD_DIM * cap)?,
            cos: Buffer::new(&stream, cap * ANGLES)?,
            sin: Buffer::new(&stream, cap * ANGLES)?,
            index: Buffer::new(&stream, cap * 4)?,
            weight: Buffer::new(&stream, cap * 4)?,
            out: Buffer::new(&stream, cap / (MERGE * MERGE) * out_width)?,
            a: Buffer::new(&stream, rows * HIDDEN)?,
            b: Buffer::new(&stream, rows * wide)?,
            c: Buffer::new(&stream, rows * HIDDEN)?,
            o: Buffer::new(&stream, rows * HIDDEN)?,
            staging: Buffer::new(&stream, rows * PATCH_VALUES)?,
            table,
            linear: Linear::new(stream.clone())?,
            pacer: Pacer {
                events: (0..limits.ahead)
                    .map(|_| ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING)))
                    .collect::<std::result::Result<_, _>>()?,
                steps: 0,
            },
            stream,
            config,
            limits,
            weights,
            k,
            blocks,
            patch,
            position_table,
            merger,
            cap,
            host: HostTables::default(),
            n: 0,
            grid: [0; 3],
            mistake: None,
        };
        let (_, pixel_table) = tables::pixel_values();
        encoder
            .stream
            .memcpy_htod(&pixel_table, &mut encoder.table.slice)?;
        // Every shape of product a step can have, once, on rows of zeros and zero tables: what
        // cuBLASLt loads on first use is loaded now.
        let never = AtomicBool::new(false);
        let zeros = vec![0u8; rows * PATCH_VALUES];
        let mut m = QUERY_BLOCK;
        loop {
            let m_rows = m.min(rows);
            encoder.n = m_rows;
            encoder.embed(Some(&zeros[..m_rows * PATCH_VALUES]), true, &never)?;
            encoder.block(0, &never)?;
            encoder.merge(&never)?;
            if m >= rows {
                break;
            }
            m *= 2;
        }
        encoder.n = 0;
        encoder.stream.synchronize()?;
        Ok(encoder)
    }

    /// Puts a mistake in on purpose, for the test that a check catches it.
    #[doc(hidden)]
    pub fn put_mistake(&mut self, mistake: Option<Mistake>) {
        self.mistake = mistake;
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }

    pub fn weights(&self) -> &VisionWeights {
        &self.weights
    }

    /// Bytes this encoder holds on the card beside its weights: what decides them is the four
    /// buffers of `cap` rows x 1,152 (the hidden state, q, k and v).
    pub fn work_bytes(&self) -> usize {
        [
            &self.x,
            &self.q,
            &self.key,
            &self.vt,
            &self.out,
            &self.a,
            &self.b,
            &self.c,
            &self.o,
            &self.table,
        ]
        .iter()
        .map(|b| b.bytes())
        .sum::<usize>()
            + [&self.cos, &self.sin, &self.weight]
                .iter()
                .map(|b| b.bytes())
                .sum::<usize>()
            + self.index.bytes()
            + self.staging.bytes()
            + self.linear.workspace_bytes()
    }

    /// Encodes one image into `out`, [tokens, 2048] BF16. Returns `Cancelled` when `cancel` was
    /// set before a step; the stream is then idle and nothing of the image is left in use.
    pub fn encode(
        &mut self,
        image: &Image,
        out: &mut [u16],
        cancel: &AtomicBool,
    ) -> Result<Encoded> {
        let width = self.config.out_hidden_size;
        if out.len() != image.tokens() * width {
            return Err(RuntimeError::Invalid(format!(
                "vision output of {} values for {} tokens of {width}",
                out.len(),
                image.tokens()
            )));
        }
        self.pacer.steps = 0;
        let done = self.run(image, cancel);
        if done.is_err() || matches!(done, Ok(Encoded::Cancelled)) {
            self.stream.synchronize()?;
            return done;
        }
        self.stream
            .memcpy_dtoh(&self.out.slice.slice(0..out.len()), out)?;
        self.stream.synchronize()?;
        Ok(Encoded::Done)
    }

    fn run(&mut self, image: &Image, cancel: &AtomicBool) -> Result<Encoded> {
        self.prepare(image.grid)?;
        if image.patches.len() != self.n * PATCH_VALUES {
            return Err(RuntimeError::Invalid(format!(
                "{} bytes of patches for a grid {:?}",
                image.patches.len(),
                image.grid
            )));
        }
        if !self.embed(Some(image.patches), true, cancel)? {
            return Ok(Encoded::Cancelled);
        }
        for i in 0..self.blocks.len() {
            if !self.block(i, cancel)? {
                return Ok(Encoded::Cancelled);
            }
        }
        if !self.merge(cancel)? {
            return Ok(Encoded::Cancelled);
        }
        Ok(Encoded::Done)
    }

    /// Makes and uploads the tables of a grid: taps and weights of the position table, cos and
    /// sin of every patch.
    pub(super) fn prepare(&mut self, grid: [usize; 3]) -> Result<()> {
        let [t, gh, gw] = grid;
        let n = gh * gw;
        if t != 1 || gh == 0 || gw == 0 || !gh.is_multiple_of(MERGE) || !gw.is_multiple_of(MERGE) {
            return Err(RuntimeError::Invalid(format!(
                "grid {grid:?}: one frame, even sides"
            )));
        }
        if n > self.limits.max_patches {
            return Err(RuntimeError::Invalid(format!(
                "{n} patches, more than the {} this encoder was made for",
                self.limits.max_patches
            )));
        }
        let h = &mut self.host;
        let corners = self.mistake != Some(Mistake::HalfPixel);
        tables::interpolation(gh, gw, corners, &mut h.index, &mut h.weight);
        tables::rotary(gh, gw, self.mistake, &mut h.cos, &mut h.sin);
        self.stream
            .memcpy_htod(&h.index, &mut self.index.slice.slice_mut(0..n * 4))?;
        self.stream
            .memcpy_htod(&h.weight, &mut self.weight.slice.slice_mut(0..n * 4))?;
        self.stream
            .memcpy_htod(&h.cos, &mut self.cos.slice.slice_mut(0..n * ANGLES))?;
        self.stream
            .memcpy_htod(&h.sin, &mut self.sin.slice.slice_mut(0..n * ANGLES))?;
        self.n = n;
        self.grid = grid;
        Ok(())
    }

    /// The starts of the row steps of the image.
    fn chunks(&self) -> std::iter::StepBy<std::ops::Range<usize>> {
        (0..self.n).step_by(self.limits.rows)
    }

    /// Rows of the image in the step from `row0`, and the rows its products compute: the least
    /// power of two from 64 that holds them, or `rows`. So a small image does not pay for a full
    /// step, and the shapes are few enough to be loaded at load.
    fn step_rows(&self, row0: usize) -> (usize, usize) {
        let valid = self.limits.rows.min(self.n - row0);
        (
            valid,
            valid
                .next_power_of_two()
                .max(QUERY_BLOCK)
                .min(self.limits.rows),
        )
    }

    /// Before each step: false when the flag is set. Waits for the step `ahead` steps back.
    fn pace(&mut self, cancel: &AtomicBool) -> Result<bool> {
        if cancel.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let p = &mut self.pacer;
        let slot = p.steps % p.events.len();
        if p.steps >= p.events.len() {
            p.events[slot].synchronize()?;
        }
        Ok(true)
    }

    /// After each step.
    fn paced(&mut self) -> Result<()> {
        let p = &mut self.pacer;
        let slot = p.steps % p.events.len();
        p.events[slot].record(&self.stream)?;
        p.steps += 1;
        Ok(())
    }

    fn launch<'a>(
        &'a self,
        f: &'a CudaFunction,
        config: LaunchConfig,
        args: impl FnOnce(&mut cudarc::driver::LaunchArgs<'a>),
    ) -> Result<()> {
        let mut launch = self.stream.launch_builder(f);
        args(&mut launch);
        // SAFETY: every caller passes the addresses and sizes its kernel in vision.cu expects,
        // inside the buffers made at load for `cap` rows.
        unsafe { launch.launch(config)? };
        Ok(())
    }

    fn norm_eps(&self) -> f32 {
        if self.mistake == Some(Mistake::Eps1e5) {
            1e-5
        } else {
            NORM_EPS
        }
    }

    /// LayerNorm of `rows` rows of 1,152 from `src` into `dst`, with the weight and bias given.
    pub(super) fn norm(
        &self,
        src: u64,
        dst: u64,
        rows: usize,
        [gamma, beta]: [u64; 2],
    ) -> Result<()> {
        let (rows_u32, eps) = (rows as u32, self.norm_eps());
        let config = LaunchConfig {
            grid_dim: (rows.div_ceil(4) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        self.launch(&self.k.norm, config, |l| {
            l.arg(&src)
                .arg(&dst)
                .arg(&gamma)
                .arg(&beta)
                .arg(&rows_u32)
                .arg(&eps);
        })
    }

    /// GELU in place over `count` BF16 values: the one of `site`.
    pub(super) fn activate(&self, site: Site, at: u64, count: usize) -> Result<()> {
        let erf = match (site, self.mistake) {
            (Site::Block, Some(Mistake::ErfInBlocks)) => true,
            (Site::Merger, Some(Mistake::TanhInMerger)) => false,
            (Site::Block, _) => false,
            (Site::Merger, _) => true,
        };
        let (count_u32, mode) = (count as u32, u32::from(erf));
        self.launch(&self.k.gelu, elementwise(count), |l| {
            l.arg(&at).arg(&count_u32).arg(&mode);
        })
    }

    fn add(&self, x: u64, y: u64, count: usize) -> Result<()> {
        let count_u32 = count as u32;
        self.launch(&self.k.add, elementwise(count), |l| {
            l.arg(&x).arg(&y).arg(&count_u32);
        })
    }

    /// Rotates and scatters the qkv output in `b` for the rows from `row0`.
    pub(super) fn split(&self, row0: usize, rows: usize) -> Result<()> {
        let (b, q, k, vt, cos, sin) = (
            self.b.ptr,
            self.q.ptr,
            self.key.ptr,
            self.vt.ptr,
            self.cos.ptr,
            self.sin.ptr,
        );
        let (row0_u32, rows_u32, cap_u32) = (row0 as u32, rows as u32, self.cap as u32);
        let rotate = u32::from(self.mistake != Some(Mistake::NoRotation));
        let config = LaunchConfig {
            grid_dim: (
                (rows * HEAD_DIM).div_ceil(256).clamp(1, 1024) as u32,
                HEADS as u32,
                1,
            ),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        self.launch(&self.k.split, config, |l| {
            l.arg(&b)
                .arg(&q)
                .arg(&k)
                .arg(&vt)
                .arg(&cos)
                .arg(&sin)
                .arg(&row0_u32)
                .arg(&rows_u32)
                .arg(&cap_u32)
                .arg(&rotate);
        })
    }

    /// Attention of `count` queries from `q0` over all keys of the image, into `o` from row
    /// `q0 - chunk`.
    fn attend_slice(&self, chunk: usize, q0: usize, count: usize) -> Result<()> {
        let scale_log2 = ((HEAD_DIM as f64).powf(-0.5) * std::f64::consts::LOG2_E) as f32;
        let (q, k, vt, o) = (
            self.q.ptr,
            self.key.ptr,
            self.vt.ptr,
            self.o.at((q0 - chunk) * HIDDEN),
        );
        let (cap, n, q0_u32, count_u32) = (self.cap as u32, self.n as u32, q0 as u32, count as u32);
        let config = LaunchConfig {
            grid_dim: (count.div_ceil(QUERY_BLOCK) as u32, HEADS as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        self.launch(&self.k.attention, config, |l| {
            l.arg(&q)
                .arg(&k)
                .arg(&vt)
                .arg(&o)
                .arg(&cap)
                .arg(&n)
                .arg(&q0_u32)
                .arg(&count_u32)
                .arg(&scale_log2);
        })
    }

    /// Patch embedding and position into the hidden state. `patches` None leaves the hidden state
    /// as it is and adds the position alone; `position` false leaves the position out.
    pub(super) fn embed(
        &mut self,
        patches: Option<&[u8]>,
        position: bool,
        cancel: &AtomicBool,
    ) -> Result<bool> {
        for row0 in self.chunks() {
            if !self.pace(cancel)? {
                return Ok(false);
            }
            let (valid, rows) = self.step_rows(row0);
            if let Some(patches) = patches {
                let src = &patches[row0 * PATCH_VALUES..(row0 + valid) * PATCH_VALUES];
                self.stream
                    .memcpy_htod(src, &mut self.staging.slice.slice_mut(0..src.len()))?;
                if valid < rows {
                    let tail = src.len()..rows * PATCH_VALUES;
                    self.stream
                        .memset_zeros(&mut self.staging.slice.slice_mut(tail))?;
                }
                let count = rows * PATCH_VALUES;
                let (src, table, dst, count_u32) =
                    (self.staging.ptr, self.table.ptr, self.b.ptr, count as u32);
                self.launch(&self.k.pixels, elementwise(count), |l| {
                    l.arg(&src).arg(&table).arg(&dst).arg(&count_u32);
                })?;
                self.linear.run(
                    self.b.ptr,
                    self.patch[0],
                    None,
                    self.x.at(row0 * HIDDEN),
                    rows,
                    HIDDEN,
                    PATCH_VALUES,
                )?;
            }
            let (x, bias, table, index, weight) = (
                self.x.at(row0 * HIDDEN),
                self.patch[1],
                self.position_table,
                self.index.ptr,
                self.weight.ptr,
            );
            let (row0_u32, valid_u32) = (row0 as u32, valid as u32);
            let (with_bias, with_position) = (u32::from(patches.is_some()), u32::from(position));
            self.launch(&self.k.embed, elementwise(valid * HIDDEN), |l| {
                l.arg(&x)
                    .arg(&bias)
                    .arg(&table)
                    .arg(&index)
                    .arg(&weight)
                    .arg(&row0_u32)
                    .arg(&valid_u32)
                    .arg(&with_bias)
                    .arg(&with_position);
            })?;
            self.paced()?;
        }
        Ok(true)
    }

    /// q, k and v of block `i` for every patch; from the norm of the hidden state, or from the
    /// hidden state itself without `normalize`.
    pub(super) fn qkv(&mut self, i: usize, normalize: bool, cancel: &AtomicBool) -> Result<bool> {
        for row0 in self.chunks() {
            if !self.pace(cancel)? {
                return Ok(false);
            }
            let (valid, rows) = self.step_rows(row0);
            let w = &self.blocks[i];
            let src = if normalize {
                self.norm(self.x.at(row0 * HIDDEN), self.a.ptr, rows, w.norm1)?;
                self.a.ptr
            } else {
                self.x.at(row0 * HIDDEN)
            };
            let [qkv_w, qkv_b] = w.qkv;
            self.linear.run(
                src,
                qkv_w,
                Some(qkv_b),
                self.b.ptr,
                rows,
                3 * HIDDEN,
                HIDDEN,
            )?;
            self.split(row0, valid)?;
            self.paced()?;
        }
        Ok(true)
    }

    /// Attention of block `i` over the q, k and v made by `qkv`, then its projection, added to
    /// the hidden state (or put in its place without `residual`), rows step by rows step.
    pub(super) fn attend(&mut self, i: usize, residual: bool, cancel: &AtomicBool) -> Result<bool> {
        let queries = self.limits.queries;
        for chunk in self.chunks() {
            let (valid, rows) = self.step_rows(chunk);
            let end = chunk + valid;
            for q0 in (chunk..end).step_by(queries) {
                if !self.pace(cancel)? {
                    return Ok(false);
                }
                let mut count = queries.min(end - q0);
                if self.mistake == Some(Mistake::SliceBorder) {
                    count -= 1;
                }
                if count > 0 {
                    self.attend_slice(chunk, q0, count)?;
                }
                self.paced()?;
            }
            if !self.pace(cancel)? {
                return Ok(false);
            }
            let [proj_w, proj_b] = self.blocks[i].proj;
            let x = self.x.at(chunk * HIDDEN);
            if residual {
                self.linear.run(
                    self.o.ptr,
                    proj_w,
                    Some(proj_b),
                    self.c.ptr,
                    rows,
                    HIDDEN,
                    HIDDEN,
                )?;
                self.add(x, self.c.ptr, rows * HIDDEN)?;
            } else {
                self.linear
                    .run(self.o.ptr, proj_w, Some(proj_b), x, rows, HIDDEN, HIDDEN)?;
            }
            self.paced()?;
        }
        Ok(true)
    }

    /// The MLP of block `i`, as `attend`.
    pub(super) fn mlp(
        &mut self,
        i: usize,
        normalize: bool,
        residual: bool,
        cancel: &AtomicBool,
    ) -> Result<bool> {
        let inter = self.config.intermediate_size;
        for row0 in self.chunks() {
            if !self.pace(cancel)? {
                return Ok(false);
            }
            let (_, rows) = self.step_rows(row0);
            let w = &self.blocks[i];
            let x = self.x.at(row0 * HIDDEN);
            let src = if normalize {
                self.norm(x, self.a.ptr, rows, w.norm2)?;
                self.a.ptr
            } else {
                x
            };
            let ([fc1_w, fc1_b], [fc2_w, fc2_b]) = (w.fc1, w.fc2);
            self.linear
                .run(src, fc1_w, Some(fc1_b), self.b.ptr, rows, inter, HIDDEN)?;
            self.activate(Site::Block, self.b.ptr, rows * inter)?;
            if residual {
                self.linear.run(
                    self.b.ptr,
                    fc2_w,
                    Some(fc2_b),
                    self.c.ptr,
                    rows,
                    HIDDEN,
                    inter,
                )?;
                self.add(x, self.c.ptr, rows * HIDDEN)?;
            } else {
                self.linear
                    .run(self.b.ptr, fc2_w, Some(fc2_b), x, rows, HIDDEN, inter)?;
            }
            self.paced()?;
        }
        Ok(true)
    }

    pub(super) fn block(&mut self, i: usize, cancel: &AtomicBool) -> Result<bool> {
        Ok(self.qkv(i, true, cancel)?
            && self.attend(i, true, cancel)?
            && self.mlp(i, true, true, cancel)?)
    }

    /// The merger: norm of each patch, four patches to one row of 4,608, two products with erf
    /// GELU between, into the output.
    pub(super) fn merge(&mut self, cancel: &AtomicBool) -> Result<bool> {
        let wide = HIDDEN * MERGE * MERGE;
        let width = self.config.out_hidden_size;
        let [nw, nb, f1, b1, f2, b2] = self.merger;
        for row0 in self.chunks() {
            if !self.pace(cancel)? {
                return Ok(false);
            }
            let (_, rows) = self.step_rows(row0);
            let tokens = rows / (MERGE * MERGE);
            self.norm(self.x.at(row0 * HIDDEN), self.a.ptr, rows, [nw, nb])?;
            self.linear
                .run(self.a.ptr, f1, Some(b1), self.b.ptr, tokens, wide, wide)?;
            self.activate(Site::Merger, self.b.ptr, tokens * wide)?;
            let out = self.out.at(row0 / (MERGE * MERGE) * width);
            self.linear
                .run(self.b.ptr, f2, Some(b2), out, tokens, width, wide)?;
            self.paced()?;
        }
        Ok(true)
    }

    // --- what the replay and the tests use ------------------------------------------------

    /// Puts rows of 1,152 into the hidden state, for a grid the tables were made for.
    pub(super) fn set_hidden(&mut self, rows: &[u16]) -> Result<()> {
        if rows.len() != self.n * HIDDEN {
            return Err(RuntimeError::Invalid(format!(
                "{} values for {} patches",
                rows.len(),
                self.n
            )));
        }
        self.stream
            .memcpy_htod(rows, &mut self.x.slice.slice_mut(0..rows.len()))?;
        Ok(())
    }

    pub(super) fn zero_hidden(&mut self) -> Result<()> {
        self.stream.memset_zeros(&mut self.x.slice)?;
        Ok(())
    }

    pub(super) fn hidden(&self) -> Result<Vec<u16>> {
        let mut out = vec![0u16; self.n * HIDDEN];
        self.stream
            .memcpy_dtoh(&self.x.slice.slice(0..out.len()), &mut out)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    pub(super) fn output(&self) -> Result<Vec<u16>> {
        let mut out = vec![0u16; self.n / (MERGE * MERGE) * self.config.out_hidden_size];
        self.stream
            .memcpy_dtoh(&self.out.slice.slice(0..out.len()), &mut out)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    /// LayerNorm of the hidden state in place with the norm `which` (1 or 2) of block `i`, or
    /// that of the merger for `i` past the blocks, through the call the blocks make.
    pub(super) fn norm_hidden(&mut self, i: usize, which: usize) -> Result<()> {
        let weights = match self.blocks.get(i) {
            Some(w) if which == 1 => w.norm1,
            Some(w) => w.norm2,
            None => [self.merger[0], self.merger[1]],
        };
        for row0 in self.chunks() {
            let x = self.x.at(row0 * HIDDEN);
            let (valid, rows) = self.step_rows(row0);
            self.norm(x, self.a.ptr, rows, weights)?;
            let valid = valid * HIDDEN;
            self.stream.memcpy_dtod(
                &self.a.slice.slice(0..valid),
                &mut self.x.slice.slice_mut(row0 * HIDDEN..row0 * HIDDEN + valid),
            )?;
        }
        Ok(())
    }

    /// The norm of block `i` over rows of the caller's, through the same call.
    pub(super) fn norm_rows(&mut self, i: usize, rows: &[u16]) -> Result<Vec<u16>> {
        let count = rows.len() / HIDDEN;
        if count == 0 || count > self.limits.rows || rows.len() != count * HIDDEN {
            return Err(RuntimeError::Invalid("rows for a norm".into()));
        }
        self.stream
            .memcpy_htod(rows, &mut self.c.slice.slice_mut(0..rows.len()))?;
        self.norm(self.c.ptr, self.a.ptr, count, self.blocks[i].norm1)?;
        let mut out = vec![0u16; rows.len()];
        self.stream
            .memcpy_dtoh(&self.a.slice.slice(0..rows.len()), &mut out)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    /// GELU of `site` over the caller's values, through the call the blocks or the merger make.
    pub(super) fn gelu_values(&mut self, site: Site, values: &[u16]) -> Result<Vec<u16>> {
        self.stream
            .memcpy_htod(values, &mut self.b.slice.slice_mut(0..values.len()))?;
        self.activate(site, self.b.ptr, values.len())?;
        let mut out = vec![0u16; values.len()];
        self.stream
            .memcpy_dtoh(&self.b.slice.slice(0..values.len()), &mut out)?;
        self.stream.synchronize()?;
        Ok(out)
    }

    /// The tables of the grid as the card holds them: taps, weights, cos and sin.
    pub(super) fn tables_on_card(&self) -> Result<CardTables> {
        let n = self.n;
        let mut index = vec![0i32; n * 4];
        let mut weight = vec![0f32; n * 4];
        let mut cos = vec![0f32; n * ANGLES];
        let mut sin = vec![0f32; n * ANGLES];
        self.stream
            .memcpy_dtoh(&self.index.slice.slice(0..n * 4), &mut index)?;
        self.stream
            .memcpy_dtoh(&self.weight.slice.slice(0..n * 4), &mut weight)?;
        self.stream
            .memcpy_dtoh(&self.cos.slice.slice(0..n * ANGLES), &mut cos)?;
        self.stream
            .memcpy_dtoh(&self.sin.slice.slice(0..n * ANGLES), &mut sin)?;
        self.stream.synchronize()?;
        Ok((index, weight, cos, sin))
    }

    /// Rows of a qkv output through the split of the blocks, for rows from 0: q and k as they
    /// come out, [rows][16][72] each.
    pub(super) fn split_rows(&mut self, qkv: &[u16]) -> Result<(Vec<u16>, Vec<u16>)> {
        let rows = qkv.len() / (3 * HIDDEN);
        if rows == 0 || rows > self.limits.rows.min(self.n) || qkv.len() != rows * 3 * HIDDEN {
            return Err(RuntimeError::Invalid("rows for the split".into()));
        }
        self.stream
            .memcpy_htod(qkv, &mut self.b.slice.slice_mut(0..qkv.len()))?;
        self.split(0, rows)?;
        let mut q = vec![0u16; HEADS * self.cap * HEAD_DIM];
        let mut k = vec![0u16; HEADS * self.cap * HEAD_DIM];
        self.stream.memcpy_dtoh(&self.q.slice, &mut q)?;
        self.stream.memcpy_dtoh(&self.key.slice, &mut k)?;
        self.stream.synchronize()?;
        let gather = |all: &[u16]| {
            let mut out = Vec::with_capacity(rows * HIDDEN);
            for r in 0..rows {
                for h in 0..HEADS {
                    let at = (h * self.cap + r) * HEAD_DIM;
                    out.extend_from_slice(&all[at..at + HEAD_DIM]);
                }
            }
            out
        };
        Ok((gather(&q), gather(&k)))
    }

    /// The host tables of the grid prepared last: cos and sin, 36 each a patch.
    pub(super) fn host_rotary(&self) -> (&[f32], &[f32]) {
        (&self.host.cos, &self.host.sin)
    }

    /// Times one attention launch of `queries` queries at `q0` over the image prepared last.
    pub(super) fn time_attention(&self, q0: usize) -> Result<f32> {
        let ctx = self.stream.context();
        let start = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let end = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let chunk = q0 - q0 % self.limits.rows;
        let count = self
            .limits
            .queries
            .min(self.n - q0)
            .min(chunk + self.limits.rows - q0);
        start.record(&self.stream)?;
        self.attend_slice(chunk, q0, count)?;
        end.record(&self.stream)?;
        Ok(start.elapsed_ms(&end)?)
    }

    /// Times one launch of the largest product of a row step, fc1 of the MLP.
    pub(super) fn time_product(&mut self) -> Result<f32> {
        let ctx = self.stream.context().clone();
        let start = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let end = ctx.new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
        let [w, b] = self.blocks[0].fc1;
        start.record(&self.stream)?;
        self.linear.run(
            self.a.ptr,
            w,
            Some(b),
            self.b.ptr,
            self.limits.rows,
            self.config.intermediate_size,
            HIDDEN,
        )?;
        end.record(&self.stream)?;
        Ok(start.elapsed_ms(&end)?)
    }
}
