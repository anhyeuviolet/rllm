//! Layer 3 has QSA, the indexer, both branch mixers and 256 FP8 experts.
//! Use a second copy, loaded without any mtp.* tensors. The small fixture
//! already owns the same layer with made-up weights.
//!
//! Project one embedding and four residuals per position, then broadcast and add. The four
//! residuals and the greedy token go on to the next step. Full groups are used again. The index
//! projection and KV writes still run.
use super::*;

#[cfg(test)]
mod tests;

pub(super) struct HostHead {
    lm: Vec<u16>,
}

impl HostHead {
    pub(super) fn read(model: &Model<'_>) -> Result<Self> {
        let h = Head::of(&model.head)?;
        let s = &model.stream;
        Ok(Self {
            lm: s.clone_dtoh(&*h.lm_head)?,
        })
    }
}

struct Packed {
    gemm: Fp8BlockGemm,
    data: CudaSlice<u8>,
    scales: CudaSlice<f32>,
}

impl Packed {
    fn new(s: &Arc<CudaStream>, pack: &CudaFunction, source: &CudaSlice<u16>) -> Result<Self> {
        let len = VOCAB * H;
        assert_eq!(source.len(), len);
        let tiles = len / (128 * 128);
        let mut data = s.alloc_zeros::<u8>(len)?;
        let mut scales = s.alloc_zeros::<f32>(tiles)?;
        let mut call = s.launch_builder(pack);
        call.arg(source).arg(&mut data).arg(&mut scales);
        // SAFETY: each 256-thread block reads and writes one full tile and one scale.
        unsafe {
            call.launch(LaunchConfig {
                grid_dim: (tiles as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        Ok(Self {
            gemm: Fp8BlockGemm::new(s.context(), s.clone())?,
            data,
            scales,
        })
    }
}

const WINDOW_LIMITS: Limits = Limits {
    batch: 1,
    max_input_tokens: 1,
    max_new_tokens: 1,
};

#[derive(Default)]
struct StandIn {
    weights: usize,
    page_bytes: usize,
    window_state: usize,
    window_workspace: usize,
    window_kv: usize,
}

impl StandIn {
    fn window(placement: &rllm_checkpoint::placement::Placement) -> Result<Self> {
        let layout = placement
            .chosen()
            .ok_or_else(|| invalid("draft window has no chosen layout"))?;
        let bytes = |name: &str| {
            layout
                .regions
                .iter()
                .find(|r| r.tier == 0 && r.region == name)
                .map(|r| (r.pages * layout.page_bytes) as usize)
                .ok_or_else(|| invalid(&format!("missing draft window region {name}")))
        };
        Ok(Self {
            weights: placement.copies.iter().map(|c| c.bytes as usize).sum(),
            page_bytes: 0,
            window_state: bytes("state.recurrent")?,
            window_workspace: bytes("workspace")?,
            window_kv: bytes("cache.kv")?,
        })
    }

    fn projection(
        &self,
        pools: Pools,
        peer: bool,
        weights: usize,
        measured: usize,
        buffers: usize,
    ) -> Value {
        // The layer window reserves the full model's state, workspace and KV.
        // The draft uses the model's workspace and its own KV pages.
        let unused = self.window_state + self.window_workspace + self.window_kv;
        let remaining = measured.saturating_sub(self.weights + self.page_bytes + unused);
        let extra = buffers.max(remaining);
        let mut memory = pools.projection(peer, weights, extra);
        memory["stand_in_weights_bytes"] = json!(self.weights);
        memory["kv_pages_bytes_in_run"] = json!(self.page_bytes);
        memory["window_recurrent_state_bytes"] = json!(self.window_state);
        memory["window_workspace_bytes"] = json!(self.window_workspace);
        memory["window_kv_bytes"] = json!(self.window_kv);
        memory["peak_delta_bytes"] = json!(measured);
        memory["measured_extra_bytes"] = json!(remaining);
        memory["private_buffers_bytes"] = json!(buffers);
        memory["extra_workspace_bytes"] = json!(extra);
        memory
    }
}

struct Draft {
    layer: Option<Layer>,
    layer_index: usize,
    proj: [CudaSlice<u16>; 2],
    norm: [CudaSlice<u16>; 2],
    mixer: [CudaSlice<u16>; 3],
    branches: CudaSlice<u32>,
    peer_head: Option<CudaSlice<u16>>,
    packed: Option<Packed>,
    advance: CudaFunction,
    cache: Vec<QsaCache>,
    budget: usize,
    stand_in: StandIn,
}

// A short round writes inside what would otherwise be a longer prompt.
fn slot(past: usize, row: usize) -> usize {
    usize::from(past == PAST[1]) * 4 + row
}

impl Draft {
    fn new(
        model: &Model<'_>,
        card: Card,
        host: Option<HostHead>,
        positions: usize,
    ) -> Result<Self> {
        let s = &model.stream;
        let ctx = s.context();
        let mut t = model.manifest.config.text_config.clone();
        let budget = t.indexer_budget.unwrap_or(2048);
        if model.embed.len() != VOCAB * H
            || t.moe_intermediate_size != 512
            || t.shared_expert_intermediate_size != 512
            || budget != 2048
        {
            return Err(invalid("wrong embedding shape for the draft stand-in"));
        }
        let layer_index = if model.resident.len() > LAYER {
            LAYER
        } else {
            model
                .resident
                .iter()
                .rposition(|layer| matches!(layer.attention, AttentionWeights::Qsa(_)))
                .ok_or_else(|| invalid("the stand-in needs a full-attention layer"))?
        };
        let on_disk = &model.pool.loaded().manifest.config.text_config;
        let (layer, mut stand_in) = if on_disk.num_hidden_layers > layer_index {
            let pool = Weights::window_with_limits(
                model.dir,
                &model.manifest,
                s,
                layer_index..layer_index + 1,
                WINDOW_LIMITS,
            )?;
            let stand_in = StandIn::window(&pool.loaded().placement)?;
            (Some(Layer::load(&pool, layer_index)?), stand_in)
        } else {
            // A made-up fixture can keep the stand-in resident without a checkpoint window.
            (None, StandIn::default())
        };
        let info = rllm_cuda::GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
        let source = format!(
            "{}\n{}",
            crate::kernels::RUNTIME_CUDA_SRC,
            include_str!("draft.cu")
        );
        let module = ctx.load_module(rllm_cuda::compile_cuda_source(
            &source,
            info.compute_capability,
        )?)?;
        let advance = module.load_function("advance_draft")?;
        let project = |i: usize| -> Result<_> {
            let start = i * H * H;
            Ok(s.clone_dtod(&model.embed.slice(start..start + H * H))?)
        };
        let proj = [project(0)?, project(1)?];
        let ones = |n| s.clone_htod(&vec![0x3f80u16; n]);
        let norm = [ones(H)?, ones(WIDTH)?];
        // Use independent, reproducible small weights for the private mixer.
        let mixer_weight = |mut seed| {
            let data: Vec<u16> = (0..WIDTH * 256)
                .map(|_| 0x3b00 | (next(&mut seed) as u16 & 0x81ff))
                .collect();
            s.clone_htod(&data)
        };
        let mixer = [ones(WIDTH)?, mixer_weight(426)?, mixer_weight(427)?];
        let peer_head = host.map(|h| s.clone_htod(&h.lm)).transpose()?;
        let branches = s.clone_htod(&branch_rows(PREFILL_CHUNK))?;
        let packed = if card == Card::Fp8 {
            Some(Packed::new(
                s,
                &module.load_function("pack_head")?,
                &Head::of(&model.head)?.lm_head,
            )?)
        } else {
            None
        };
        stand_in.weights += proj
            .iter()
            .chain(&norm)
            .chain(&mixer)
            .chain(&peer_head)
            .map(|x| x.len() * 2)
            .sum::<usize>()
            + packed
                .as_ref()
                .map_or(0, |p| p.data.len() + p.scales.len() * 4);
        // Match the resident kernels' fixed offset from keys to FP8 scales.
        t.layer_types = vec![LayerType::FullAttention];
        let layout = kv::layout(&t, positions as u64, &FP8)?;
        let capacities = PAST.map(|past| past + PREFILL_CHUNK);
        let pages = capacities.iter().map(|&n| 4 * layout.pages(n as u64)).sum();
        stand_in.page_bytes = pages * kv::PAGE as usize;
        let pool = PagedKv::new(s, &FP8, layout, 8, pages)?;
        let mut cache = Vec::new();
        for capacity in capacities {
            for _ in 0..4 {
                let slot = pool.open(capacity)?;
                slot.grow(capacity)?;
                cache.push(model.attention.qsa_cache_paged(capacity, 0, &slot)?);
            }
        }
        Ok(Self {
            layer,
            layer_index,
            branches,
            proj,
            norm,
            mixer,
            peer_head,
            packed,
            advance,
            cache,
            budget,
            stand_in,
        })
    }

    fn mix(
        &self,
        model: &mut Model<'_>,
        embed: &CudaSlice<u16>,
        hidden: &CudaSlice<u16>,
        decode: bool,
    ) -> Result<Scratch<u16>> {
        let mut project = |x: &CudaSlice<u16>, i: usize| -> Result<_> {
            let x = model.text.rms_norm(x, &self.norm[i], H, model.eps, None)?;
            if decode {
                let mut out = uninit(&model.stream, x.len())?;
                model.text.lm_head_rows(&x, &self.proj[i], H, out.write())?;
                Ok(out)
            } else {
                model.text.lm_head(&x, &self.proj[i], H)
            }
        };
        let e = project(embed, 0)?;
        let h = project(hidden, 1)?;
        let rows = e.len() / H;
        assert_eq!(h.len(), rows * WIDTH);
        let expanded =
            model
                .text
                .embedding_device_ids(&e, self.branches.slice(..rows * 4), rows * 4, H)?;
        model.decoder.add(&expanded, &h)
    }

    fn chunk(
        &mut self,
        model: &mut Model<'_>,
        row: usize,
        chunk: &Chunk,
        work: &mut Work,
    ) -> Result<Scratch<u16>> {
        let n = chunk.hidden.len() / WIDTH;
        let embed = model
            .text
            .embedding_device_ids(&model.embed, chunk.ids.slice(..), n, H)?;
        work.embedded += n;
        let mut x = self.mix(model, &embed, &chunk.hidden, false)?;
        work.mixed += x.len();
        drop(embed);
        let pair = self
            .layer
            .as_ref()
            .unwrap_or(&model.resident[self.layer_index]);
        let AttentionWeights::Qsa(w) = &pair.attention else {
            return Err(invalid("expected QSA"));
        };
        let layer = &pair.decoder;
        let aux = &mut model.accel.as_mut().unwrap().aux_branch;
        let a = model.decoder.hyper_with_aux(&x, &layer.attn, Some(aux))?;
        let cache = &mut self.cache[row];
        cache.past = chunk.past;
        let rope = RopeViews {
            cos: chunk.rope.slice(..n * 64),
            sin: chunk.rope.slice(n * 64..),
            past: chunk.past,
            len: n,
        };
        let (block, picks) =
            model
                .attention
                .qsa_with_rope_views(&a.mixed, w, cache, &rope, Some(aux))?;
        work.selected += picks.len() / (self.budget + 3);
        work.attended += block.len() / H;
        drop(picks);
        let m = model.decoder.residual_and_hyper_prequant_with_aux(
            x.write(),
            &block,
            &a.injection,
            &layer.mlp,
            Some(aux),
        )?;
        let moe = model.decoder.sparse_moe_output_prequant_with_aux(
            &m.mixed,
            &m.x_fp8,
            &m.act_scales,
            layer,
            Some(aux),
        )?;
        work.experts += moe.len() / H;
        model
            .decoder
            .residual_in_place(x.write(), &moe, &m.injection)?;
        work.residual += x.len();
        Ok(x)
    }

    fn record(&mut self, model: &mut Model<'_>, round: &mut Round) -> Result<Work> {
        let n = round.sessions;
        let mut work = Work::default();
        let mut previous = None;
        for i in 0..round.inputs.len() {
            let step = Step::new(
                &round.inputs[i],
                n,
                model.attention.regime([round.past + i]),
            );
            // SAFETY: StepInput starts with MAX_ROWS aligned u32 IDs. The
            // producer checks initial IDs and advance_draft bounds later IDs.
            let ids = unsafe { round.inputs[i].transmute::<u32>(n) }.unwrap();
            let embed = model.text.embedding_device_ids(&model.embed, ids, n, H)?;
            work.embedded += embed.len() / H;
            let hidden = previous
                .as_deref()
                .unwrap_or(&round.hidden[if round.catch_up { i } else { 0 }]);
            let mut x = self.mix(model, &embed, hidden, true)?;
            work.mixed += x.len();
            drop(embed);
            let pair = self
                .layer
                .as_ref()
                .unwrap_or(&model.resident[self.layer_index]);
            let AttentionWeights::Qsa(w) = &pair.attention else {
                return Err(invalid("expected QSA"));
            };
            let layer = &pair.decoder;
            let aux = &mut model.accel.as_mut().unwrap().aux_branch;
            let a = model.decoder.hyper_rows(&x, &layer.attn, aux)?;
            let block = model.attention.draft_rows(
                &a.mixed,
                w,
                &step,
                &mut round.picks,
                i == 0 || round.catch_up,
                aux,
            )?;
            work.attended += block.len() / H;
            if i == 0 || round.catch_up {
                work.selected += round.picks.len() / (self.budget + 3);
            }
            let m = model.decoder.residual_and_hyper_prequant_rows(
                x.write(),
                &block,
                &a.injection,
                &layer.mlp,
                aux,
            )?;
            model
                .stream
                .memcpy_dtod(&*m.mixed, &mut round.router_input[i])?;
            let moe = model.decoder.sparse_moe_rows(&m, layer, aux)?;
            #[cfg(test)]
            model.stream.memcpy_dtod(&*moe, &mut round.moe_output[i])?;
            work.experts += moe.len() / H;
            model
                .decoder
                .residual_in_place(x.write(), &moe, &m.injection)?;
            work.residual += x.len();
            if round.catch_up {
                continue;
            }
            let [norm, down, up] = &self.mixer;
            let mut normalized = uninit(&model.stream, x.len())?;
            model.text.rms_norm_rows(
                &model.stream,
                &x,
                norm,
                normalized.write(),
                H,
                model.eps,
                n,
            )?;
            let mixed = model.text.final_mixer_rows(&normalized, down, up)?;
            work.final_rows += mixed.len() / H;
            let logits = &mut round.logits[i];
            if let Some(p) = &self.packed {
                p.gemm
                    .matmul_bf16(&mixed, &p.data, &p.scales, logits, n, VOCAB, H)?;
                work.head += p.data.len();
                work.scales += p.scales.len() * 4;
            } else {
                let head = match &self.peer_head {
                    Some(h) => h,
                    None => &*Head::of(&model.head)?.lm_head,
                };
                assert_eq!(head.len(), VOCAB * H);
                model.text.lm_head_rows(&mixed, head, H, logits)?;
                work.head += head.len() * 2;
            }
            model
                .text
                .sample_rows(logits.slice(..), &step, &mut round.samples)?;
            work.drawn += round.samples.len() / SAMPLE_WORDS;
            let more = i + 1 < round.inputs.len();
            let next = if more { i + 1 } else { 0 };
            let (stride, offset, budget, more) = (
                SAMPLE_WORDS as i32,
                (i * n) as i32,
                self.budget as i32,
                i32::from(more),
            );
            let mut call = model.stream.launch_builder(&self.advance);
            call.arg(&round.samples)
                .arg(&mut round.tokens)
                .arg(&mut round.inputs[next])
                .arg(&mut round.picks)
                .arg(&stride)
                .arg(&offset)
                .arg(&budget)
                .arg(&more);
            // SAFETY: one lane per group. A depth of at most three from an
            // aligned past leaves all new positions in the three tail slots.
            unsafe {
                call.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (n as u32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            previous = Some(x);
        }
        Ok(work)
    }
}

#[derive(Default, Debug, PartialEq)]
struct Work {
    embedded: usize,
    mixed: usize,
    selected: usize,
    attended: usize,
    experts: usize,
    residual: usize,
    final_rows: usize,
    head: usize,
    scales: usize,
    drawn: usize,
}

fn branch_rows(n: usize) -> Vec<u32> {
    (0..n as u32).flat_map(|i| [i; 4]).collect()
}

struct Chunk {
    past: usize,
    ids: CudaSlice<u32>,
    hidden: CudaSlice<u16>,
    rope: CudaSlice<u16>,
}

impl Chunk {
    fn new(model: &Model<'_>, past: usize, n: usize, row: usize) -> Result<Self> {
        let s = &model.stream;
        let (mut cos, sin) = crate::attention::rotary(past, n, model.attention.theta);
        cos.extend(sin);
        let ids = ids(n, past + row + 1);
        let at = (row * 4 * n) * H;
        let hidden = s.clone_dtod(&model.embed.slice(at..at + n * WIDTH))?;
        Ok(Self {
            past,
            ids: s.clone_htod(&ids)?,
            hidden,
            rope: s.clone_htod(&cos)?,
        })
    }
}

// A launch starts in a different complete group. Never cross the tail
// boundary in advance_draft, or read beyond the initialized prompt.
fn draws(past: usize) -> Vec<(usize, Vec<u32>)> {
    let mut positions = order(STEPS, 924);
    let first = positions.iter().position(|&p| p == 0).unwrap();
    positions.swap(first, 0);
    positions
        .into_iter()
        .enumerate()
        .map(|(i, k)| (past - 4 * k, ids(12, 924 + i)))
        .collect()
}

// A shorter draw writes inside the next draw's prefix. Save the affected
// range once. Put back just the group written by each replay. The next
// aligned start ignores the open tail and overwrites it.
struct Prefix {
    arrays: Vec<(CudaSlice<u16>, usize)>,
}

impl Prefix {
    fn save(s: &Arc<CudaStream>, c: &QsaCache, past: usize) -> Result<Self> {
        let (words, beside) = crate::attention::token_words(&FP8);
        let mut arrays = Vec::new();
        for (a, stride) in [
            (&c.keys, words),
            (&c.values, words),
            (c.beside.as_ref().unwrap(), beside),
            (&c.compressed, 128 / 4),
        ] {
            let from = past - 4 * (STEPS - 1);
            arrays.push((
                s.clone_dtod(&a.slice(from * stride..past * stride))?,
                stride,
            ));
        }
        Ok(Self { arrays })
    }

    fn restore(
        &self,
        s: &Arc<CudaStream>,
        c: &mut QsaCache,
        past: usize,
        pos: usize,
    ) -> Result<()> {
        if pos == past {
            return Ok(());
        }
        let offset = pos - (past - 4 * (STEPS - 1));
        let to = [
            &mut c.keys,
            &mut c.values,
            c.beside.as_mut().unwrap(),
            &mut c.compressed,
        ];
        for ((src, stride), dst) in self.arrays.iter().zip(to) {
            s.memcpy_dtod(
                &src.slice(offset * stride..(offset + 4) * stride),
                &mut dst.write().slice_mut(pos * stride..(pos + 4) * stride),
            )?;
        }
        Ok(())
    }
}

struct Input {
    pos: usize,
    first: Vec<u32>,
}

struct Round {
    past: usize,
    sessions: usize,
    inputs: Vec<CudaSlice<u8>>,
    picks: CudaSlice<i32>,
    hidden: Vec<CudaSlice<u16>>,
    states: CudaSlice<u16>,
    draws: Vec<Input>,
    staged: PinnedHostBuf,
    catch_up: bool,
    router_input: Vec<CudaSlice<u16>>,
    #[cfg(test)]
    moe_output: Vec<CudaSlice<u16>>,
    logits: Vec<CudaSlice<u16>>,
    samples: CudaSlice<u32>,
    tokens: CudaSlice<u32>,
}

#[derive(Default)]
struct Traffic {
    steps: Vec<usize>,
    experts: std::collections::BTreeSet<i32>,
}

impl Traffic {
    fn add(&mut self, ids: &[i32]) {
        let used: std::collections::BTreeSet<_> = ids.iter().copied().collect();
        self.steps.push(used.len());
        self.experts.extend(used);
    }
}

impl Round {
    fn new(model: &Model<'_>, draft: &Draft, past: usize, n: usize, depth: usize) -> Result<Self> {
        assert!(
            past.is_multiple_of(4)
                && past + depth <= POSITIONS
                && (1..=3).contains(&depth)
                && (1..=4).contains(&n)
        );
        let s = &model.stream;
        let mut sets = Vec::new();
        let mut staged = PinnedHostBuf::new(s.context(), STEPS * STEP_BYTES * depth)?;
        staged.as_mut_slice().fill(0);
        for ((pos, tokens), host) in draws(past)
            .into_iter()
            .zip(staged.as_mut_slice().chunks_exact_mut(STEP_BYTES * depth))
        {
            for (i, bytes) in host.as_chunks_mut::<STEP_BYTES>().0.iter_mut().enumerate() {
                let input = StepInput::new(bytes);
                let (cos, sin) = model.attention.rotary_step(pos + i);
                for row in 0..n {
                    input.group(row, row, 1);
                    // Rotate whole sessions as well as changing the write position.
                    let cache_row = (sets.len() + row) % 4;
                    input.state(0, row, &draft.cache[slot(past, cache_row)].pointers(s));
                    input.id[row] = tokens[i * 4 + row];
                    input.past[row] = (pos + i) as i32;
                    input.cos[row].copy_from_slice(&cos);
                    input.sin[row].copy_from_slice(&sin);
                    input.temperature[row] = 1.;
                }
            }
            sets.push(Input {
                pos,
                first: tokens[..n].to_vec(),
            });
        }
        let buffers = |count, len| {
            (0..count)
                .map(|_| s.alloc_zeros::<u16>(len))
                .collect::<std::result::Result<Vec<_>, _>>()
        };
        Ok(Self {
            past,
            sessions: n,
            inputs: (0..depth)
                .map(|_| s.alloc_zeros(STEP_BYTES))
                .collect::<std::result::Result<_, _>>()?,
            logits: buffers(depth, n * VOCAB)?,
            picks: s.alloc_zeros(n * (draft.budget + 3))?,
            hidden: buffers(depth, n * WIDTH)?,
            states: s.clone_htod(&link::seed(STEPS * 4 * WIDTH))?,
            draws: sets,
            staged,
            catch_up: false,
            router_input: buffers(depth, n * H)?,
            #[cfg(test)]
            moe_output: buffers(depth, n * H)?,
            samples: s.alloc_zeros(n * SAMPLE_WORDS)?,
            tokens: s.alloc_zeros(n * depth)?,
        })
    }

    fn stage(&mut self, s: &Arc<CudaStream>, index: usize, peer: bool) -> Result<()> {
        let host = &self.staged.as_slice()[index * self.inputs.len() * STEP_BYTES..];
        for (i, input) in self.inputs.iter().enumerate() {
            memcpy_htod_async(
                input.device_ptr(s).0,
                host[i * STEP_BYTES..].as_ptr().cast(),
                STEP_BYTES,
                s,
            )?;
        }
        for (i, to) in self.hidden.iter_mut().enumerate() {
            let offset = (index + i) % STEPS * 4 * WIDTH;
            if peer {
                #[cfg(test)]
                s.memset_zeros(to)?;
            } else {
                s.memcpy_dtod(&self.states.slice(offset..offset + to.len()), to)?;
            }
        }
        s.synchronize()?;
        Ok(())
    }

    // The router in sparse_moe_rows uses these exact inputs and route_rows.
    // Read its choices after the clock so no extra router GEMV is timed.
    fn inspect(&self, model: &mut Model<'_>, draft: &Draft, traffic: &mut Traffic) -> Result<()> {
        let pair = draft
            .layer
            .as_ref()
            .unwrap_or(&model.resident[draft.layer_index]);
        let mut ids = Vec::new();
        for (i, x) in self.router_input.iter().enumerate() {
            let routing = model.decoder.route_rows(x, &pair.decoder)?;
            ids.extend(model.stream.clone_dtoh(&*routing.ids)?);
            #[cfg(test)]
            {
                let input = model.stream.clone_dtoh(x)?;
                let output = model.stream.clone_dtoh(&self.moe_output[i])?;
                assert!(input != output, "MoE copied its input");
                assert!(output.iter().any(|&v| v != 0));
                let quant = model.decoder.prequantized(x)?;
                let reference = model.decoder.sparse_moe_rows(
                    &quant,
                    &pair.decoder,
                    &mut model.accel.as_mut().unwrap().aux_branch,
                )?;
                assert_eq!(output, model.stream.clone_dtoh(&*reference)?);
            }
            #[cfg(not(test))]
            let _ = i;
        }
        traffic.add(&ids);
        Ok(())
    }

    #[cfg(test)]
    fn measure(
        &mut self,
        model: &mut Model<'_>,
        draft: &mut Draft,
        peer: Option<&mut link::Link>,
        steps: usize,
    ) -> Result<(f64, Work)> {
        let (ms, work, _) = self.run(model, draft, peer, None, false, steps)?;
        Ok((ms, work))
    }

    fn run(
        &mut self,
        model: &mut Model<'_>,
        draft: &mut Draft,
        mut peer: Option<&mut link::Link>,
        mut bank: Option<&mut verify::Bank>,
        verify: bool,
        steps: usize,
    ) -> Result<(f64, Work, Traffic)> {
        if verify {
            if let Some(link) = &mut peer {
                link.reset(self.past, self.sessions)?;
            } else {
                bank.as_mut()
                    .unwrap()
                    .reset(model, self.past, self.sessions)?;
            }
        }
        model.synchronize()?;
        let mut work = Work::default();
        let graph = CuGraphExec::capture(&model.stream.clone(), || {
            work = draft.record(model, self)?;
            Ok(())
        })?;
        let s = model.stream.clone();
        let mut host = PinnedHostBuf::new(s.context(), self.tokens.len() * 4)?;
        let saved = (0..4)
            .map(|row| Prefix::save(&s, &draft.cache[slot(self.past, row)], self.past))
            .collect::<Result<Vec<_>>>()?;
        let mut traffic = Traffic::default();
        let mut launch = 0;
        let ms = median_steps(steps, || {
            let index = (STEPS - 2 + launch) % STEPS;
            self.stage(&s, index, peer.is_some())?;
            let first = &self.draws[index].first;
            let start = Instant::now();
            if let Some(link) = &mut peer {
                let count = if self.catch_up { self.hidden.len() } else { 1 };
                for (i, hidden) in self.hidden.iter().take(count).enumerate() {
                    link.hidden_at(&s, hidden, (index + i) % STEPS * 4 * WIDTH)?;
                }
            }
            graph.launch(&s)?;
            if self.catch_up {
                s.synchronize()?;
            } else if let Some(link) = &mut peer {
                link.tokens(&s, &self.tokens, verify.then_some((self.past, first)))?;
            } else {
                memcpy_dtoh_async(
                    host.as_mut_ptr(),
                    self.tokens.device_ptr(&s).0,
                    self.tokens.len() * 4,
                    &s,
                )?;
                s.synchronize()?;
                if verify {
                    bank.as_mut().unwrap().verify(
                        model,
                        self.past,
                        first,
                        &link::words(&host, self.tokens.len()),
                    )?;
                }
            }
            let ms = elapsed(start);
            s.context().check_err()?;
            for row in 0..self.sessions {
                let r = (index + row) % 4;
                saved[r].restore(
                    &s,
                    &mut draft.cache[slot(self.past, r)],
                    self.past,
                    self.draws[index].pos,
                )?;
            }
            #[cfg(test)]
            if peer.is_some() {
                let at = index * 4 * WIDTH;
                assert_eq!(
                    s.clone_dtoh(&self.hidden[0])?,
                    s.clone_dtoh(&self.states.slice(at..at + self.sessions * WIDTH))?
                );
            }
            if !self.catch_up
                && s.clone_dtoh(&self.tokens)?
                    .iter()
                    .any(|&x| x as usize >= VOCAB)
            {
                return Err(invalid("non-finite draft logits"));
            }
            if launch >= 2 {
                self.inspect(model, draft, &mut traffic)?;
            }
            launch += 1;
            Ok(ms)
        })?;
        Ok((ms, work, traffic))
    }
}

fn fill(model: &mut Model<'_>, draft: &mut Draft) -> Result<()> {
    for end in PAST {
        for row in 0..4 {
            for start in (0..end).step_by(PREFILL_CHUNK) {
                let chunk = Chunk::new(model, start, (end - start).min(PREFILL_CHUNK), row)?;
                draft.chunk(model, slot(end, row), &chunk, &mut Work::default())?;
            }
        }
    }
    model.synchronize()
}

fn timings(
    model: &mut Model<'_>,
    draft: &mut Draft,
    card: Card,
    mut peer: Option<&mut link::Link>,
    mut bank: Option<&mut verify::Bank>,
    rounds: bool,
    report: &mut Value,
) -> Result<()> {
    let _guard = model.workspace.enter();
    fill(model, draft)?;
    if let Some(link) = &mut peer {
        link.ready()?;
    }
    let name = card.name();
    let mut samples = vec![Vec::new(); 36];
    let mut prompt = [Vec::new(), Vec::new()];
    let mut transfer = Vec::new();
    for pass in 0..SAMPLES {
        for i in order(if rounds { 36 } else { 24 }, pass) {
            let kind = ["draft", "catch_up", "round"][i / 12];
            let catch = kind == "catch_up";
            let (past, n, d) = (PAST[i / 6 % 2], [1, 4][i / 3 % 2], i % 3 + 1);
            let mut round = Round::new(model, draft, past, n, d)?;
            round.catch_up = catch;
            let (ms, work, traffic) = round.run(
                model,
                draft,
                peer.as_deref_mut(),
                bank.as_deref_mut(),
                kind == "round",
                STEPS,
            )?;
            let reads = if catch {
                0
            } else if card == Card::Fp8 {
                n
            } else {
                1
            };
            let cell = json!({"kind":kind,"card":name,"past":past,"sessions":n,"depth":d,
                "head_matrix_bytes":work.head,"head_scale_bytes":work.scales,
                "head_matrices_read":reads*d,"head_matrices_per_position":reads,
                "head_load_bytes":work.head*reads,"head_scale_load_bytes":work.scales*reads,
                "expert_ids_per_row":8, "distinct_experts_per_step":traffic.steps,
                "distinct_experts_per_sample":traffic.experts.len(),
                "routed_weight_bytes_per_step":work.experts*8*3*512*H,
                "routed_scale_bytes_per_step":work.experts*8*3*512*H/128/128*4,
                "shared_weight_bytes_per_step":d*(n*(2*512+1)+512)*H*2,
                "router_weight_bytes_per_step":d*256*H*2,
                "hidden_bytes_across":if peer.is_some(){n*WIDTH*2*if catch {d} else {1}}else{0},
                "token_bytes_back":if peer.is_some()&&!catch {n*d*4}else{0}});
            let key = format!("{kind}_ms{}", if n == 1 { "" } else { "_4" });
            let dest = &mut table(report, past)["card"][name];
            let entry = &mut dest["samples"][&key][d.to_string()][(pass + 1).to_string()];
            *entry = cell.clone();
            entry["ms"] = json!(ms);
            let val = sample(cell, &mut samples[i], ms, STEPS);
            dest[key][d.to_string()] = json!(val);
        }
        if card == Card::Fp8 {
            continue;
        }
        for (i, past) in PAST.into_iter().enumerate() {
            let mut chunk = Chunk::new(model, past, PREFILL_CHUNK, 0)?;
            model
                .stream
                .memcpy_htod(&link::seed(chunk.hidden.len()), &mut chunk.hidden)?;
            model.synchronize()?;
            if i == 0
                && let Some(link) = &mut peer
            {
                let ms = median_steps(STEPS, || {
                    let start = Instant::now();
                    link.hidden(&model.stream, &chunk.hidden)?;
                    Ok(elapsed(start))
                })?;
                let cell = json!({"kind":"hidden","card":name,"bytes":chunk.hidden.len()*2});
                report["hidden_32mib_ms"] = json!(sample(cell, &mut transfer, ms, STEPS));
            }
            let ms = median_steps(STEPS, || {
                let start = Instant::now();
                if let Some(link) = &mut peer {
                    link.hidden(&model.stream, &chunk.hidden)?;
                }
                draft.chunk(model, slot(past, 0), &chunk, &mut Work::default())?;
                model.synchronize()?;
                Ok(elapsed(start))
            })?;
            let cell = json!({"kind":"prefill","card":name,"past":past,"tokens":PREFILL_CHUNK});
            table(report, past)["card"][name]["prefill_ms"] =
                json!(sample(cell, &mut prompt[i], ms, STEPS));
        }
    }
    Ok(())
}

const CAPACITIES: [u64; 4] = [185989, 185988, 185988, 185988];
const MAIN_PAGES: usize = 3888;

#[derive(Clone, Copy)]
pub(super) struct Pools {
    main: [usize; 4],
    draft: [usize; 4],
}

impl Pools {
    pub(super) fn new(t: &TextConfig) -> Result<Self> {
        let layout = kv::layout(t, DEFAULT_POSITIONS as u64, &FP8)?;
        Ok(Self {
            main: CAPACITIES.map(|tokens| layout.pages(tokens)),
            draft: page_counts(t)?,
        })
    }

    fn projection(self, peer: bool, weights: usize, extra: usize) -> Value {
        let page = kv::PAGE as usize;
        let required = self.main.iter().sum::<usize>();
        let growth = required.saturating_sub(MAIN_PAGES) * page;
        let kv = self.draft.iter().sum::<usize>() * page;
        let need = weights + kv + extra;
        let transfer = if peer {
            PREFILL_CHUNK * WIDTH * 2 + 12 * 4
        } else {
            0
        };
        let primary = growth + transfer + if peer { 0 } else { need };
        let spare = if peer { (3883 - 852) * MIB } else { 1920 * MIB };
        let increment = if peer { need } else { primary };
        let fit = if primary > 1920 * MIB {
            "miss"
        } else {
            status(increment, spare, peer)
        };
        let mut left = MAIN_PAGES;
        let refused = self.main.iter().position(|&pages| {
            if pages > left {
                return true;
            }
            left -= pages;
            false
        });
        json!({
            "kv_pages_per_session":self.draft,"kv_tokens_per_session":CAPACITIES,
            "kv_tokens":CAPACITIES.iter().sum::<u64>(),"kv_bytes":kv,
            "page_bytes":page,"main_pages_per_session":self.main,
            "present_pool":{"pages":MAIN_PAGES,"bytes":MAIN_PAGES*page,
                "first_refused_session":refused.map(|i| i+1),"four_sessions_fit":refused.is_none()},
            "required_pool":{"pages":required,"bytes":required*page,"growth_bytes":growth,
                "four_sessions_fit":true,"joint_status":fit},
            "primary_transfer_buffers_bytes":transfer,"primary_increment_bytes":primary,
            "draft_increment_bytes":need,"joint_increment_bytes":growth+transfer+need,
            "increment_bytes":increment,"p12_budget_bytes":spare,"p12_status":fit
        })
    }
}

fn page_counts(t: &TextConfig) -> Result<[usize; 4]> {
    let mut one = t.clone();
    one.layer_types = vec![LayerType::FullAttention];
    let layout = kv::layout(&one, DEFAULT_POSITIONS as u64, &FP8)?;
    Ok(CAPACITIES.map(|tokens| layout.pages(tokens)))
}

fn status(need: usize, spare: usize, peer: bool) -> &'static str {
    if need > spare {
        "miss"
    } else if peer {
        "unknown"
    } else {
        "fit"
    }
}

pub(super) fn measure(
    model: &mut Model<'_>,
    card: Card,
    source: Option<(HostHead, &mut link::Link)>,
    bank: Option<&mut verify::Bank>,
    rounds: bool,
    pools: Pools,
    report: &mut Value,
) -> Result<()> {
    let ctx = model.stream.context().clone();
    let peer = card == Card::Peer;
    let positions = if peer { DEFAULT_POSITIONS } else { POSITIONS };
    let free = ctx.mem_get_info()?.0;
    let (host, link) = source.unzip();
    let mut draft = Draft::new(model, card, host, positions)?;
    model.synchronize()?;
    let allocated = free.saturating_sub(ctx.mem_get_info()?.0);
    let reading = monitor(ctx.ordinal(), || {
        timings(model, &mut draft, card, link, bank, rounds, report)
    })?;
    let least_free = reading.low;
    let chunk_bytes = PREFILL_CHUNK * (WIDTH * 2 + 4 + 128 * 2);
    let decode_bytes = 3 * STEP_BYTES
        + STEPS * 4 * WIDTH * 2
        + 4 * ((draft.budget + 3) * 4
            + 3 * WIDTH * 2
            + 3 * H * 2
            + 3 * VOCAB * 2
            + SAMPLE_WORDS * 4
            + 3 * 4);
    let buffers =
        chunk_bytes.max(decode_bytes) + 4 * 1024 * 2 + 256 * 6 * 8 + PREFILL_CHUNK * 4 * 4;
    let measured = allocated + reading.before.saturating_sub(least_free);
    let weights = MTP_BYTES
        + if peer { VOCAB * H * 2 } else { 0 }
        + draft
            .packed
            .as_ref()
            .map_or(0, |p| p.data.len() + p.scales.len() * 4);
    let mut memory = draft
        .stand_in
        .projection(pools, peer, weights, measured, buffers);
    let observed = json!({"kind":"memory","card":card.name(),"weights_bytes":weights,
        "free_after_poll_context_bytes":reading.before,
        "minimum_free_bytes":least_free,
        "shared_workspace_peak_bytes":model.workspace.peak_bytes()[0],
        "allocated_before_samples_bytes":allocated,"free_before_bytes":free,
        "vision_reserved_bytes":if peer {852*MIB} else {0},"vision_workspace_bytes":null});
    memory
        .as_object_mut()
        .unwrap()
        .extend(observed.as_object().unwrap().clone());
    println!("{memory}");
    report["card"][card.name()]["memory"] = memory;
    Ok(())
}
