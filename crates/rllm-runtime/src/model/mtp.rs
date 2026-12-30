//! The MTP layer: one more attention layer after the model, which drafts up to three tokens that
//! the model then checks.
//!
//! At position `p` it reads token `p + 1` and the four residual streams of the model at `p`, before
//! the final norm of the model, and gives four streams of its own. Its final mixer and the
//! `lm_head` of the model turn those into a guess of token `p + 2`. A second and a third guess come
//! from the guessed token and the streams of the MTP layer itself, one position further each. They
//! attend to what the last row of the first step attended to, and leave no trace that the next
//! first step would not write over: no index, and keys and values beyond the settled positions.
//!
//! [`Mtp::read_step`], [`Mtp::draft_step`] and [`Mtp::draft`] go kernel by kernel and show every
//! block: replays and tests hold the layer to others with them. [`draft`] has the same bits in one
//! recorded graph, unless it guesses with a smaller copy of the `lm_head`, see [`head`].
use super::{round::RoundTimes, *};
#[cfg(any(test, feature = "testing"))]
use crate::decoder::testing::ExpertBytes;
use crate::{
    attention::{QsaWeights, RopeViews, mtp::Sees, rotary, rotary_at},
    governor::{Governor, Stall},
    workspace,
};
use cudarc::driver::CudaSlice;

pub(super) mod draft;
pub(super) mod head;
pub use draft::Guess;
pub mod replay;
use draft::{Drafts, Waiting};
pub use head::DraftHead;
use head::SmallHead;

const H: usize = 2048;
/// Four residual streams.
const WIDTH: usize = 4 * H;
/// Rows that a session settles at once and drafts from: a round of the model keeps that many
/// tokens at most.
pub const MTP_ROWS: usize = 4;
/// Tokens that one draft guesses at most.
pub const MTP_DEPTH: usize = 3;

fn invalid(reason: impl Into<String>) -> RuntimeError {
    RuntimeError::Invalid(reason.into())
}

/// The rows of image vectors that the tokens `[from, from + n)` read in place of their embedding,
/// for a session that sees images ([`MtpSession::positions`]): the token after row `p` is at `p + 1`.
fn image_rows(session: &MtpSession, from: usize, n: usize) -> Vec<(usize, &[u16])> {
    crate::prompt_image::image_rows(&session.images, from, n)
}

pub struct MtpWeights {
    /// The layer between the joined inputs and the final mixer.
    pub(super) layer: DecoderLayer,
    pub(super) attention: QsaWeights,
    /// Of the token, then of the streams, which all go through the same matrix.
    pub(crate) fc: [Buf; 2],
    /// In front of them. The second one is over all four streams together.
    pub(crate) norms: [Buf; 2],
    /// The norm of the final mixer, over each stream alone, and its two matrices.
    pub(crate) mixer: [Buf; 3],
    /// What the experts of a made-up layer are addresses in.
    #[cfg(any(test, feature = "testing"))]
    _experts: Option<ExpertBytes>,
}

impl MtpWeights {
    /// From the pool of [`Weights::mtp`], which has checked every shape.
    pub fn load(weights: &Weights) -> Result<Self> {
        let read = |name: &str| weights.bf_prefix("mtp", name);
        let mixer = |name| read(&format!("hyper_connection_mixer.{name}"));
        Ok(Self {
            layer: DecoderLayer::load_prefix(weights, 0, "mtp")?,
            attention: QsaWeights::load_prefix(weights, 0, "mtp")?,
            fc: [read("fc_embedding")?, read("fc_hidden")?],
            norms: [read("pre_fc_norm_embedding")?, read("pre_fc_norm_hidden")?],
            mixer: [
                mixer("hc_norm")?,
                mixer("input_mix_weight_down")?,
                mixer("input_mix_weight_up")?,
            ],
            #[cfg(any(test, feature = "testing"))]
            _experts: None,
        })
    }

    /// Noise, for a made-up model.
    #[cfg(any(test, feature = "testing"))]
    pub fn made_up(model: &Model<'_>) -> Result<Self> {
        const SEED: u64 = 9000;
        let (s, config) = (&model.stream, &model.manifest.config.text_config);
        let experts = ExpertBytes::new(s, config)?;
        let w = |len, at| crate::step::testing::noise(s, len, SEED + at).map(Buf::from);
        Ok(Self {
            layer: crate::decoder::testing::layer(s, config, &experts, SEED)?,
            attention: crate::attention::testing::qsa(s, SEED)?,
            fc: [w(H * H, 51)?, w(H * H, 52)?],
            norms: [w(H, 53)?, w(WIDTH, 54)?],
            mixer: [w(WIDTH, 55)?, w(WIDTH * 256, 56)?, w(WIDTH * 256, 57)?],
            _experts: Some(experts),
        })
    }
}

pub struct Mtp {
    pub(crate) weights: MtpWeights,
    pub(crate) kv: Rc<PagedKv>,
    /// What recorded drafts read in place of the `lm_head`, if anything.
    pub(crate) small: Option<SmallHead>,
    /// Row `i` four times, for every `i`: what puts a projected token on every stream.
    streams: CudaSlice<u32>,
    /// Positions that its sessions hold at most.
    pub(super) capacity: usize,
    /// Sessions that `kv` has places for.
    sessions: usize,
    /// Bytes of the weights on the card, if they came from a checkpoint.
    weight_bytes: u64,
    /// Made by the first draft that is recorded or the first prompt that is followed.
    drafts: Option<Drafts>,
    pub(super) times: RoundTimes,
    /// Chooses the depths of the rounds of [`Model::step_governed`].
    pub(crate) governor: Governor,
    /// Runs of rounds in which a session could draft and nobody did, for the log and `/metrics`.
    pub(crate) stall: Stall,
    /// Rows that launches read without drafting from them.
    pub(super) caught_up: u64,
    /// Graphs of windows that the model keeps at most while this layer is attached.
    pub(super) window_cap: usize,
    /// Changes the drafts of a turn, by its place in the round, before the model checks them.
    #[cfg(any(test, feature = "testing"))]
    pub(crate) swap: Option<Swap>,
    /// The next thing to fail, and for which slot of the pages.
    #[cfg(any(test, feature = "testing"))]
    pub(crate) poke: Option<(DraftStage, usize)>,
    /// Drafts that are what earlier answers drew after the same tokens ([`Model::recall_drafts`]).
    #[cfg(any(test, feature = "testing"))]
    pub(crate) recall: Option<super::drafting::Recall>,
    /// The hidden rows of every chunk of a prompt, once there is a place for them.
    #[cfg(test)]
    pub(super) log: Option<Vec<Vec<u16>>>,
    /// Its sessions see the images of their prompts ([`MtpSession::positions`]): off, as vLLM.
    sees_images: bool,
}

#[cfg(any(test, feature = "testing"))]
pub(crate) type Swap = Box<dyn FnMut(usize, &mut Vec<u32>)>;

/// What the MTP layer keeps of one session. It counts a position less than the model, whose last
/// token it has not seen followed by another.
pub struct MtpSession {
    pub(crate) cache: QsaCache,
    pub(super) pages: Rc<SessionPages>,
    /// What each row of the last read attends to, if it was one of few rows.
    picks: CudaSlice<i32>,
    /// Rows of that read, 0 after a longer one.
    rows: usize,
    /// Positions drafted since then.
    ahead: usize,
    /// Set while a read changes the state. A read that fails leaves it set, because the index may
    /// already count rows that the rest does not.
    broken: bool,
    /// Settled positions that it has not read.
    pub(crate) waiting: Waiting,
    /// It gets no pages any more.
    #[cfg(test)]
    pub(crate) starved: bool,
    /// The images of the prompt, if its layer lets drafts see them ([`Mtp::let_drafts_see_images`]),
    /// else none. Taken when the prompt is read ([`super::round::Follower::start`]).
    pub(crate) images: Vec<PromptImage>,
}

impl MtpSession {
    /// The positions (T, H, W) that the MTP layer turns its rows `[from, from + n)` by. Without
    /// images, so as vLLM does whatever images the prompt has, the index on all three axes: the MTP
    /// layer of vLLM takes no image vectors and reads the text embedding of `<|image_pad|>`. With
    /// the images of a layer that sees them, those of the model, as
    /// [`crate::prompt_image::position`] gives them for row `p`, and the vectors for the tokens
    /// that the rows read ([`Mtp::fuse`]).
    pub(crate) fn positions(&self, from: usize, n: usize) -> Vec<[usize; 3]> {
        crate::prompt_image::positions(&self.images, from, n)
    }
}

/// One session's part of a draft.
pub struct MtpFeed<'a> {
    pub session: &'a mut MtpSession,
    /// The tokens after the newly settled positions, 1 to [`MTP_ROWS`]. The first guess follows the
    /// last of them.
    pub tokens: &'a [u32],
    /// The four streams of the model at those positions, `[rows, 8192]`.
    pub hidden: &'a CudaSlice<u16>,
}

/// What the layer gave in one step. All of it but `multi_out` only if the caller asked to keep it.
/// It lies in the workspace of the model, where a recorded decode step may write over it: use it
/// before the next step of the model.
pub struct MtpStep {
    /// The joined inputs, `[rows, 8192]`.
    pub fused: Option<Scratch<u16>>,
    pub attn_in: Option<Scratch<u16>>,
    pub attn_out: Option<Scratch<u16>>,
    pub mlp_in: Option<Scratch<u16>>,
    pub mlp_out: Option<Scratch<u16>>,
    /// The tokens that each row attends to, as the selection writes them.
    pub picks: Option<Scratch<i32>>,
    /// The four streams after the layer, `[rows, 8192]`.
    pub multi_out: Scratch<u16>,
}

/// Where the rows of a step stand.
#[derive(Clone, Copy)]
pub(super) struct Place {
    /// The position of the first one.
    pub past: usize,
    /// For a row that sees what a row of the last read saw: the position of that one, and its place
    /// in the read.
    pub seen: Option<(usize, usize)>,
}

fn aux(accel: &mut Option<ResidentAccel>) -> Result<&mut AuxBranch> {
    match accel {
        Some(accel) => Ok(&mut accel.aux_branch),
        None => Err(invalid("the MTP layer needs a resident model")),
    }
}

fn copy<T, S>(stream: &Arc<CudaStream>, from: &S) -> Result<Scratch<T>>
where
    T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits,
    S: DevicePtr<T>,
{
    let mut to = workspace::uninit::<T>(stream, from.len())?;
    stream.memcpy_dtod(from, to.write())?;
    Ok(to)
}

/// The best token, and of several alike the first, as the sampler of the model takes it.
fn best(logits: &[u16]) -> Result<u32> {
    let mut best = (f32::NEG_INFINITY, None);
    for (id, &bits) in logits.iter().enumerate() {
        let v = bf16_to_f32(bits);
        if !v.is_finite() {
            return Err(invalid("the logits of the MTP layer are not finite"));
        }
        if v > best.0 {
            best = (v, Some(id as u32));
        }
    }
    best.1
        .ok_or_else(|| invalid("the logits of the MTP layer are empty"))
}

impl Mtp {
    /// What chooses the depths of its rounds, to read what it was set to and what it learned.
    pub fn governor(&self) -> &Governor {
        &self.governor
    }

    /// For `sessions` sessions of up to `capacity` positions, whose keys and values share `pages`
    /// pages. `format` and `capacity` are those of the model, whose kernels know both. Recorded
    /// drafts read `head`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model: &Model<'_>,
        weights: MtpWeights,
        format: &'static KvFormat,
        capacity: usize,
        sessions: usize,
        pages: usize,
        head: DraftHead,
    ) -> Result<Self> {
        let layout = Self::layout(model, format, capacity)?;
        let rows = 0..PREFILL_CHUNK as u32;
        let streams: Vec<u32> = rows.flat_map(|row| [row; 4]).collect();
        Ok(Self {
            weights,
            kv: PagedKv::new(&model.stream, format, layout, sessions, pages)?,
            small: Self::small_head(model, head)?,
            streams: model.stream.clone_htod(&streams)?,
            capacity,
            sessions,
            weight_bytes: 0,
            drafts: None,
            times: RoundTimes::default(),
            governor: Governor::new(MTP_DEPTH),
            stall: Stall::default(),
            caught_up: 0,
            window_cap: MAX_GRAPHS,
            #[cfg(any(test, feature = "testing"))]
            swap: None,
            #[cfg(any(test, feature = "testing"))]
            poke: None,
            #[cfg(any(test, feature = "testing"))]
            recall: None,
            #[cfg(test)]
            log: None,
            sees_images: false,
        })
    }

    /// Whether the sessions of this layer that read a prompt from now on see its images, their
    /// vectors in place of the embedding of `<|image_pad|>` and the positions (T, H, W) of the
    /// model ([`MtpSession::positions`]). Off by default, as the MTP layer of vLLM. It changes how
    /// many drafts are right, never the answer. For measurements only: no flag of the service sets
    /// it, and it must not change while a session has read anything.
    #[doc(hidden)]
    pub fn let_drafts_see_images(&mut self, on: bool) {
        self.sees_images = on;
    }

    /// See [`Mtp::let_drafts_see_images`].
    pub fn drafts_see_images(&self) -> bool {
        self.sees_images
    }

    /// The MTP layer of the checkpoint of `model`, in the KV format of the model.
    pub fn load(
        model: &Model<'_>,
        capacity: usize,
        sessions: usize,
        pages: usize,
        head: DraftHead,
    ) -> Result<Self> {
        let format = match &model.kv {
            Some(kv) => kv.format(),
            None => return Err(invalid("the MTP layer needs a resident model")),
        };
        let pool = Weights::mtp(model.dir, &model.manifest, &model.stream)?;
        let weights = MtpWeights::load(&pool)?;
        let mut mtp = Self::new(model, weights, format, capacity, sessions, pages, head)?;
        mtp.weight_bytes = pool.card_bytes()[1];
        Ok(mtp)
    }

    /// Pages of 2 MiB that the MTP layer takes for sessions of these many positions, beside those
    /// of the model with the text config `text`.
    pub fn pages(text: &TextConfig, positions: &[u64], format: &KvFormat) -> Result<usize> {
        let mut one = text.clone();
        one.layer_types = vec![LayerType::FullAttention];
        // The pages of so many positions are the same in a layout for more.
        let layout = kv::layout(&one, MAX_POSITIONS as u64, format)?;
        Ok(positions.iter().map(|&n| layout.pages(n)).sum())
    }

    fn layout(
        model: &Model<'_>,
        format: &KvFormat,
        capacity: usize,
    ) -> Result<rllm_pool::KvLayout> {
        let mut config = model.manifest.config.text_config.clone();
        config.layer_types = vec![LayerType::FullAttention];
        kv::layout(&config, capacity as u64, format)
    }

    /// Of noise, with pages for `sessions` full sessions.
    #[cfg(any(test, feature = "testing"))]
    pub fn made_up(
        model: &Model<'_>,
        capacity: usize,
        sessions: usize,
        format: &'static KvFormat,
    ) -> Result<Self> {
        let weights = MtpWeights::made_up(model)?;
        let pages = sessions * Self::layout(model, format, capacity)?.pages(capacity as u64);
        let head = DraftHead::default();
        Self::new(model, weights, format, capacity, sessions, pages, head)
    }

    fn small_head(model: &Model<'_>, head: DraftHead) -> Result<Option<SmallHead>> {
        if head == DraftHead::Bf16 {
            return Ok(None);
        }
        let lm_head = &Head::of(&model.head)?.lm_head;
        SmallHead::new(&model.stream, lm_head, head).map(Some)
    }

    pub fn session(&self, model: &Model<'_>, capacity: usize) -> Result<MtpSession> {
        let pages = self.kv.open(capacity)?;
        // The regions of the model are planned for its own sessions.
        let _outside = workspace::outside();
        let cache = model.attention.qsa_cache_paged(capacity, 0, &pages)?;
        let picks = MTP_ROWS * (model.attention.budget() + 3);
        Ok(MtpSession {
            cache,
            pages,
            picks: model.stream.alloc_zeros(picks)?,
            rows: 0,
            ahead: 0,
            broken: false,
            waiting: Waiting::default(),
            #[cfg(test)]
            starved: false,
            images: Vec::new(),
        })
    }

    /// Joins the embedding of `tokens` and the streams `hidden` before them. With `alike` each row
    /// gets the arithmetic of a row of its own. `images` are rows of image vectors that tokens of
    /// them read in place of their embedding, as [`crate::prompt_image::image_rows`] gives them:
    /// none unless the session sees images ([`MtpSession::positions`]).
    pub(super) fn fuse(
        &self,
        model: &mut Model<'_>,
        tokens: &[u32],
        hidden: &CudaSlice<u16>,
        alike: bool,
        images: &[(usize, &[u16])],
    ) -> Result<Scratch<u16>> {
        let ids = workspace::upload(&model.stream, tokens)?;
        self.fuse_ids(model, ids.slice(..), hidden, alike, images)
    }

    /// As `fuse`, with tokens on the card, all of them in the vocabulary.
    fn fuse_ids(
        &self,
        model: &mut Model<'_>,
        ids: CudaView<'_, u32>,
        hidden: &CudaSlice<u16>,
        alike: bool,
        images: &[(usize, &[u16])],
    ) -> Result<Scratch<u16>> {
        let (stream, n) = (&model.stream, ids.len());
        let mut embed = model.text.embedding_device_ids(&model.embed, ids, n, H)?;
        for &(at, rows) in images {
            let count = rows.len() / H;
            if rows.len() % H != 0 || at + count > n {
                return Err(invalid(format!(
                    "{} image values at row {at} do not fit {n} rows of the MTP layer",
                    rows.len()
                )));
            }
            let mut to = embed.write().slice_mut(at * H..(at + count) * H);
            stream.memcpy_htod(rows, &mut to)?;
        }
        let mut project = |x: &CudaSlice<u16>, norm: &Buf, fc: &Buf| -> Result<Scratch<u16>> {
            let mut normed = workspace::uninit::<u16>(stream, x.len())?;
            let (out, rows) = (normed.write(), if alike { n } else { 1 });
            model
                .text
                .rms_norm_rows(stream, x, norm, out, norm.len(), model.eps, rows)?;
            if !alike {
                return model.text.lm_head(&normed, fc, H);
            }
            let mut out = workspace::uninit::<u16>(stream, x.len())?;
            model.text.lm_head_rows(&normed, fc, H, out.write())?;
            Ok(out)
        };
        let [norm_embed, norm_hidden] = &self.weights.norms;
        let [fc_embed, fc_hidden] = &self.weights.fc;
        let e = project(&embed, norm_embed, fc_embed)?;
        let h = project(hidden, norm_hidden, fc_hidden)?;
        let streams = self.streams.slice(..4 * n);
        let e = model.text.embedding_device_ids(&e, streams, 4 * n, H)?;
        model.decoder.add(&h, &e)
    }

    /// `rows` rows from position `past` on, as the kernels of a decode step read them.
    pub(super) fn upload(
        model: &Model<'_>,
        session: &MtpSession,
        past: usize,
        rows: usize,
    ) -> Result<Scratch<u8>> {
        let mut words = vec![0u64; STEP_BYTES / 8];
        // SAFETY: plain integers of the same total size.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), STEP_BYTES) };
        let input = StepInput::new(bytes);
        input.group(0, 0, rows);
        input.state(0, 0, &session.cache.pointers(&model.stream));
        for (row, at) in session.positions(past, rows).into_iter().enumerate() {
            let (cos, sin) = model.attention.rotary_step_at(at);
            input.past[row] = (past + row) as i32;
            input.cos[row].copy_from_slice(&cos);
            input.sin[row].copy_from_slice(&sin);
        }
        workspace::upload(&model.stream, &*bytes)
    }

    /// Attention for the rows `x` from position `at.past` on, each with the arithmetic it would get
    /// alone. The picks of a row that sees its own past end in `session.picks`, at its place.
    pub(super) fn attention(
        &self,
        model: &mut Model<'_>,
        session: &mut MtpSession,
        at: Place,
        x: &CudaSlice<u16>,
    ) -> Result<Scratch<u16>> {
        let n = x.len() / H;
        session.pages.grow(at.past + n)?;
        let input = Self::upload(model, session, at.past, n)?;
        let regime = model.attention.regime(at.past..at.past + n);
        let step = Step::new(&input, n, regime);
        let w = &self.weights.attention;
        let Some((past, row)) = at.seen else {
            let aux = aux(&mut model.accel)?;
            let sees = Sees::Own(&mut session.picks);
            return model.attention.mtp_rows(x, w, &step, sees, aux);
        };
        let input = Self::upload(model, session, past, 1)?;
        let seen = Step::new(&input, 1, model.attention.regime([past]));
        let picks = session.picks.slice(row * (model.attention.budget() + 3)..);
        let aux = aux(&mut model.accel)?;
        let sees = Sees::Earlier(&seen, picks);
        model.attention.mtp_rows(x, w, &step, sees, aux)
    }

    /// The layer over a few rows, each with the arithmetic it would get alone.
    fn rows(
        &self,
        model: &mut Model<'_>,
        session: &mut MtpSession,
        at: Place,
        tokens: &[u32],
        hidden: &CudaSlice<u16>,
        keep: bool,
    ) -> Result<MtpStep> {
        let stream = model.stream.clone();
        let layer = &self.weights.layer;
        let images = image_rows(session, at.past + 1, tokens.len());
        let mut x = self.fuse(model, tokens, hidden, true, &images)?;
        let fused = keep.then(|| copy(&stream, &*x)).transpose()?;
        let a =
            aux(&mut model.accel).and_then(|aux| model.decoder.hyper_rows(&x, &layer.attn, aux))?;
        let block = self.attention(model, session, at, &a.mixed)?;
        let stride = model.attention.budget() + 3;
        let first = at.seen.map_or(0, |(_, row)| row);
        let picks = session
            .picks
            .slice(first * stride..(first + tokens.len()) * stride);
        let picks = keep.then(|| copy(&stream, &picks)).transpose()?;
        let aux = aux(&mut model.accel)?;
        let m = model.decoder.residual_and_hyper_prequant_rows(
            x.write(),
            &block,
            &a.injection,
            &layer.mlp,
            aux,
        )?;
        let moe = model.decoder.sparse_moe_rows(&m, layer, aux)?;
        model
            .decoder
            .residual_in_place(x.write(), &moe, &m.injection)?;
        Ok(MtpStep {
            fused,
            attn_in: keep.then_some(a.mixed),
            attn_out: keep.then_some(block),
            mlp_in: keep.then_some(m.mixed),
            mlp_out: keep.then_some(moe),
            picks,
            multi_out: x,
        })
    }

    /// The layer over a piece of a prompt, with the kernels of a prompt.
    fn chunk(
        &self,
        model: &mut Model<'_>,
        session: &mut MtpSession,
        tokens: &[u32],
        hidden: &CudaSlice<u16>,
        keep: bool,
    ) -> Result<MtpStep> {
        let (n, past) = (tokens.len(), session.cache.past);
        session.pages.grow(past + n)?;
        let images = image_rows(session, past + 1, n);
        let mut x = self.fuse(model, tokens, hidden, false, &images)?;
        let stream = model.stream.clone();
        let fused = keep.then(|| copy(&stream, &*x)).transpose()?;
        let (cos, sin) = rotary_at(&session.positions(past, n), model.attention.theta);
        let cos = workspace::upload(&stream, &cos)?;
        let sin = workspace::upload(&stream, &sin)?;
        let rope = RopeViews {
            cos: cos.slice(..),
            sin: sin.slice(..),
            past,
            len: n,
        };
        let (layer, w) = (&self.weights.layer, &self.weights.attention);
        let aux = aux(&mut model.accel)?;
        let a = model
            .decoder
            .hyper_with_aux(&x, &layer.attn, Some(&mut *aux))?;
        let cache = &mut session.cache;
        let ops = &mut model.attention;
        let (block, picks) = ops.qsa_with_rope_views(&a.mixed, w, cache, &rope, Some(&mut *aux))?;
        let m = model.decoder.residual_and_hyper_prequant_with_aux(
            x.write(),
            &block,
            &a.injection,
            &layer.mlp,
            Some(&mut *aux),
        )?;
        let moe = model.decoder.sparse_moe_output_prequant_with_aux(
            &m.mixed,
            &m.x_fp8,
            &m.act_scales,
            layer,
            Some(aux),
        )?;
        model
            .decoder
            .residual_in_place(x.write(), &moe, &m.injection)?;
        Ok(MtpStep {
            fused,
            attn_in: keep.then_some(a.mixed),
            attn_out: keep.then_some(block),
            mlp_in: keep.then_some(m.mixed),
            mlp_out: keep.then_some(moe),
            picks: keep.then_some(picks),
            multi_out: x,
        })
    }

    /// Whether `session` can read `tokens` and then draft `ahead` more positions.
    fn check(
        model: &Model<'_>,
        session: &MtpSession,
        tokens: &[u32],
        hidden: &CudaSlice<u16>,
        ahead: usize,
    ) -> Result<()> {
        let n = tokens.len();
        if session.broken {
            return Err(invalid("the MTP session failed before"));
        }
        if session.waiting.rows != 0 {
            return Err(invalid("rows of the MTP session wait for a recorded read"));
        }
        if n == 0 || hidden.len() != n * WIDTH {
            let values = hidden.len();
            return Err(invalid(format!(
                "{n} tokens and {values} hidden values are no rows of the MTP layer"
            )));
        }
        let (past, capacity) = (session.cache.past, session.cache.capacity);
        if n + ahead > capacity - past {
            return Err(invalid(format!(
                "an MTP session of {capacity} positions has no room for {n} and {ahead} more after {past}"
            )));
        }
        model.text.check_vocab(&model.embed, tokens, H)
    }

    /// Reads the next settled positions: the tokens after them, and the streams of the model at
    /// them. At most [`MTP_ROWS`] rows go one by one, bit for bit, however they are split into
    /// calls. More take the kernels of a prompt, up to [`PREFILL_CHUNK`].
    pub fn read_step(
        &mut self,
        model: &mut Model<'_>,
        session: &mut MtpSession,
        tokens: &[u32],
        hidden: &CudaSlice<u16>,
        keep: bool,
    ) -> Result<MtpStep> {
        Self::check(model, session, tokens, hidden, 0)?;
        let (n, past) = (tokens.len(), session.cache.past);
        if n > PREFILL_CHUNK {
            return Err(invalid(format!("{n} tokens are more than a chunk")));
        }
        let _guard = model.workspace.enter();
        session.broken = true;
        (session.rows, session.ahead) = (0, 0);
        let step = if n <= MTP_ROWS {
            let at = Place { past, seen: None };
            let step = self.rows(model, session, at, tokens, hidden, keep)?;
            session.cache.past = past + n;
            session.rows = n;
            step
        } else {
            self.chunk(model, session, tokens, hidden, keep)?
        };
        session.broken = false;
        Ok(step)
    }

    /// One position beyond the last read and the drafts since: the token guessed there, and
    /// `multi_out` of the row before it.
    pub fn draft_step(
        &mut self,
        model: &mut Model<'_>,
        session: &mut MtpSession,
        token: u32,
        hidden: &CudaSlice<u16>,
        keep: bool,
    ) -> Result<MtpStep> {
        Self::check(model, session, &[token], hidden, session.ahead)?;
        let settled = session.cache.past;
        let Some(row) = session.rows.checked_sub(1) else {
            return Err(invalid(
                "a draft goes on from a read of few rows, whose picks it takes over",
            ));
        };
        let _guard = model.workspace.enter();
        let at = Place {
            past: settled + session.ahead,
            seen: Some((settled - 1, row)),
        };
        let step = self.rows(model, session, at, &[token], hidden, keep)?;
        session.ahead += 1;
        Ok(step)
    }

    /// The last of the rows in `x`, `[rows, 8192]`.
    pub fn last_row(&self, model: &Model<'_>, x: Scratch<u16>) -> Result<Scratch<u16>> {
        if x.len() == WIDTH {
            return Ok(x);
        }
        let _guard = model.workspace.enter();
        copy(&model.stream, &x.slice(x.len() - WIDTH..))
    }

    /// The one stream and the logits after a row of `multi_out`.
    pub fn head(
        &self,
        model: &mut Model<'_>,
        x: &CudaSlice<u16>,
    ) -> Result<(Scratch<u16>, Scratch<u16>)> {
        let _guard = model.workspace.enter();
        let single = self.single(model, x)?;
        let (stream, rows) = (&model.stream, x.len() / WIDTH);
        let lm_head = &Head::of(&model.head)?.lm_head;
        let mut logits = workspace::uninit::<u16>(stream, rows * (lm_head.len() / H))?;
        model
            .text
            .lm_head_rows(&single, lm_head, H, logits.write())?;
        Ok((single, logits))
    }

    /// The four streams of every row as one, which the head reads.
    fn single(&self, model: &mut Model<'_>, x: &CudaSlice<u16>) -> Result<Scratch<u16>> {
        let stream = &model.stream;
        let [norm, down, up] = &self.weights.mixer;
        let mut normed = workspace::uninit::<u16>(stream, x.len())?;
        let rows = x.len() / WIDTH;
        model
            .text
            .rms_norm_rows(stream, x, norm, normed.write(), H, model.eps, rows)?;
        model.text.final_mixer_rows(&normed, down, up)
    }

    /// Reads a piece of a prompt whose first position is `past`, and gives its `multi_out`. The
    /// caveat of [`MtpStep`] holds for it.
    pub fn read_chunk(
        &mut self,
        model: &mut Model<'_>,
        session: &mut MtpSession,
        tokens: &[u32],
        hidden: &CudaSlice<u16>,
        past: usize,
    ) -> Result<Scratch<u16>> {
        if session.cache.past != past {
            let read = session.cache.past;
            return Err(invalid(format!(
                "the MTP session has read {read} positions, not {past}"
            )));
        }
        let step = self.read_step(model, session, tokens, hidden, false)?;
        Ok(step.multi_out)
    }

    /// Reads what the model settled in the last round and guesses the next `depth` tokens of every
    /// session. A call that is refused for its arguments has read nothing.
    pub fn draft(
        &mut self,
        model: &mut Model<'_>,
        feeds: &mut [MtpFeed<'_>],
        depth: usize,
    ) -> Result<Vec<Vec<u32>>> {
        if !(1..=MTP_DEPTH).contains(&depth) {
            return Err(invalid(format!("a draft of {depth} tokens")));
        }
        for feed in &*feeds {
            let n = feed.tokens.len();
            if n > MTP_ROWS {
                return Err(invalid(format!("a draft cannot read {n} rows at once")));
            }
            Self::check(model, feed.session, feed.tokens, feed.hidden, depth - 1)?;
        }
        let mut drafts = Vec::with_capacity(feeds.len());
        for feed in feeds {
            let session = &mut *feed.session;
            let step = self.read_step(model, session, feed.tokens, feed.hidden, false)?;
            let mut row = self.last_row(model, step.multi_out)?;
            let mut ids = Vec::with_capacity(depth);
            loop {
                let (_, logits) = self.head(model, &row)?;
                let id = best(&model.stream.clone_dtoh(&*logits)?)?;
                ids.push(id);
                if ids.len() == depth {
                    break;
                }
                row = self.draft_step(model, session, id, &row, false)?.multi_out;
            }
            drafts.push(ids);
        }
        model.stream.context().check_err()?;
        Ok(drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::best;
    use rllm_checkpoint::fp8::f32_to_bf16_rne as bf;

    #[test]
    fn the_first_of_the_best_tokens_is_taken() {
        let of = |x: &[f32]| best(&x.iter().map(|&v| bf(v)).collect::<Vec<_>>());
        assert_eq!(of(&[-3., 2., 1., 2.]).unwrap(), 1);
        assert_eq!(of(&[-3., -2.]).unwrap(), 1);
        assert!(of(&[1., f32::NAN]).is_err());
        assert!(of(&[1., f32::INFINITY]).is_err());
        assert!(of(&[]).is_err());
    }
}
