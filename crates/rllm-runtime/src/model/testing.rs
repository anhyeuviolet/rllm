//! A model of the real shape with made-up weights, for a card that cannot hold the checkpoint.
//! It needs about 9 GB, and only tests build it: those of this crate, and those of others through
//! the feature `testing`.
use super::*;
use crate::{
    attention,
    decoder::{self, testing::ExpertBytes},
    kv_format::{BF16, KvFormat},
    step::testing::noise,
};
use rllm_checkpoint::{
    qwen4::{Config, TextConfig},
    safetensors::tensor_bytes,
};
use rllm_pool::TopologyProfile;
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::PathBuf};

pub(crate) struct TempDir(pub(crate) PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A checkpoint of two narrow layers on disk, with the PLE branch and table of the real width.
/// The model takes its PLE weights, its workspace and its recurrent state from there.
#[cfg(test)]
pub(super) fn checkpoint() -> Result<(TempDir, Config, Manifest)> {
    checkpoint_with(512)
}

/// As `checkpoint`, with DeltaNet values of `width` numbers. The recurrent state grows with them.
fn checkpoint_with(width: usize) -> Result<(TempDir, Config, Manifest)> {
    made_up(json!({
        "model_type": "qwen4_moe",
        "tie_word_embeddings": false,
        "text_config": {
            "rms_norm_eps": 1e-6,
            "vocab_size": 256, "hidden_size": 2048, "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "max_position_embeddings": 1048576, "hc_count": 4, "hc_lowrank": 8, "head_dim": 256,
            "num_attention_heads": 1, "num_key_value_heads": 1,
            "rope_parameters": {"partial_rotary_factor": 0.25},
            "indexer_n_heads": 1, "indexer_kv_heads": 1, "indexer_head_dim": 128,
            "indexer_compress_ratio": 4, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 1024,
            "linear_num_key_heads": 1, "linear_num_value_heads": 1, "linear_value_head_dim": width,
            "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 32, "ple_layer_ids": [2], "ple_embed_dim": 2048,
            "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 8,
            "make_ngram_vocab_size_divisible_by": 8, "split_ngram_parts": 4
        },
        "quantization_config": {
            "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]
        }
    }))
}

/// A checkpoint of noise on disk, of the shape that `config` says, with 64 rows for each of 16
/// hash heads of the PLE table.
pub(crate) fn made_up(config: Value) -> Result<(TempDir, Config, Manifest)> {
    let dir = TempDir(std::env::temp_dir().join(format!("rllm-model-{}", std::process::id())));
    fs::create_dir(&dir.0)?;
    let parsed = Config::parse(config.to_string().as_bytes())?;
    let table = "model.language_model.layers.1.ple.ple_embedding.";
    let words = |v: Vec<i64>| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
    // 16 hash heads of 64 rows each.
    let mut header: BTreeMap<String, Value> = BTreeMap::new();
    let (mut payload, mut files) = (Vec::new(), BTreeMap::new());
    let mut x = 1u64;
    for t in parsed.text_tensors(256) {
        let bytes = tensor_bytes(t.dtype, &t.shape).expect("a small tensor") as usize;
        let content = match t.name.strip_prefix(table) {
            Some("layer_multipliers") => words(vec![3, 5, 7]),
            Some("ngram_heads_vocab_sizes") => words(vec![64; 16]),
            Some("ngram_heads_offsets") => words((0..16).map(|i| i * 64).collect()),
            Some("ngram_embedding.weight_scale") => 0x3c00u16.to_le_bytes().to_vec(),
            // FP8 below its NaN, or BF16 between 2^-15 and 1 of either sign.
            _ => (0..bytes)
                .map(|i| {
                    x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let byte = (x >> 56) as u8;
                    if t.name.starts_with(table) || i % 2 == 0 {
                        byte & 0xf7
                    } else {
                        byte & 0x87 | 0x38
                    }
                })
                .collect(),
        };
        let begin = payload.len();
        payload.extend_from_slice(&content);
        let offsets = [begin, payload.len()];
        let entry = json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": offsets});
        header.insert(t.name.clone(), entry);
        files.insert(t.name, "model-0.safetensors");
    }
    let total = payload.len();
    let header = serde_json::to_vec(&header)?;
    let mut raw = (header.len() as u64).to_le_bytes().to_vec();
    raw.extend(header);
    raw.extend(payload);
    fs::write(dir.0.join("model-0.safetensors"), raw)?;
    let index = json!({"metadata": {"total_size": total}, "weight_map": files});
    fs::write(
        dir.0.join("model.safetensors.index.json"),
        index.to_string(),
    )?;
    fs::write(dir.0.join("config.json"), config.to_string())?;
    let (config, manifest) = Manifest::read(&dir.0, Identity::default())?;
    Ok((dir, config, manifest))
}

/// The primary context of card 0, whose streams only wait for each other when told to, and its
/// main stream.
pub(super) fn device() -> Result<(Arc<CudaContext>, Arc<CudaStream>)> {
    device_on(CudaContext::new(0)?)
}

/// As `device`, on a context of its own on card 0: what stands in for a second card on a machine
/// with one. Make it, use it and drop it on one thread that binds no other context.
pub(super) fn device_of_its_own() -> Result<(Arc<CudaContext>, Arc<CudaStream>)> {
    device_on(CudaContext::new_non_primary(0, 0)?)
}

fn device_on(ctx: Arc<CudaContext>) -> Result<(Arc<CudaContext>, Arc<CudaStream>)> {
    rllm_cuda::context::bind(&ctx)?;
    // SAFETY: as in `Model::open_with_kv`.
    unsafe {
        ctx.disable_event_tracking();
    }
    let stream = ctx.new_stream()?;
    Ok((ctx, stream))
}

pub(super) fn pool_within(
    dir: &Path,
    config: &Config,
    manifest: &Manifest,
    stream: &Arc<CudaStream>,
    limits: Limits,
) -> Result<Weights> {
    let topology = TopologyProfile::reference_blackwell_48_16_64();
    let plan = plan_with_paged_kv(config, manifest, "hash".into(), limits, &topology)?;
    let backend = CudaLoadBackend::new(stream.context().clone())?;
    let options = LoadOptions::default();
    let loaded = load_placement_a(dir, manifest.clone(), plan, &topology, backend, options)?;
    Weights::new(loaded, stream.clone())
}

/// A model with made-up weights on the stream of `pool`, of the layers of `real`. Without `kv`
/// it has no QSA layer. With fewer than 40 layers it is a band, as `Model::open_front` gives
/// one: no final norm, final mixer or `lm_head`.
pub(super) fn model_on<'a>(
    dir: &'a Path,
    manifest: &Manifest,
    real: &TextConfig,
    experts: &mut Option<ExpertBytes>,
    pool: Weights,
    format: &'static KvFormat,
    kv: Option<Rc<PagedKv>>,
) -> Result<Model<'a>> {
    let stream = pool.stream().clone();
    let experts = &*experts.insert(ExpertBytes::new(&stream, real)?);
    let resident = (0..real.num_hidden_layers)
        .map(|i| {
            let seed = 100 * (i as u64 + 1);
            Ok(Layer {
                decoder: decoder::testing::layer(&stream, real, experts, seed)?,
                attention: match real.layer_types[i] {
                    LayerType::LinearAttention => {
                        AttentionWeights::Delta(attention::testing::delta(&stream, seed)?)
                    }
                    LayerType::FullAttention => {
                        AttentionWeights::Qsa(attention::testing::qsa(&stream, seed)?)
                    }
                },
            })
        })
        .collect::<Result<_>>()?;
    let weight = |len: usize, seed: u64| noise(&stream, len, seed).map(Weight::from);
    let checkpoint = Arc::new(Checkpoint::read(dir, manifest, "test")?);
    let mut manifest = manifest.clone();
    manifest.config.text_config = real.clone();
    let beside = kv.as_ref().map_or(Ok(0), |kv| kv.beside())?;
    let attention = AttentionOps::with_kv(stream.clone(), real, format, beside)?;
    // Each weight has a seed of its own, so a band leaves the others as they are.
    let head = match real.num_hidden_layers {
        PLE_STATE => Some(Head {
            lm_head: weight(VOCAB * 2048, 2)?,
            down: weight(256 * 8192, 3)?,
            up: weight(256 * 8192, 4)?,
            norm: weight(8192, 5)?,
        }),
        _ => None,
    };
    Ok(Model {
        checkpoint,
        kv,
        accel: Some(ResidentAccel::new(stream.context())?),
        reuse: None,
        dir,
        manifest,
        text: TextOps::new(stream.clone())?,
        decoder: DecoderOps::new(stream.clone(), real)?,
        attention,
        ple: PleOps::load(&pool)?,
        workspace: Workspace::new(&pool)?,
        pool,
        resident,
        embed: weight(VOCAB * 2048, 1)?,
        head,
        eps: 1e-6,
        ple_raw: Vec::new(),
        cut: 0,
        probe: None,
        front: None,
        front_gone: None,
        front_life: None,
        on_the_way: OnTheWay::default(),
        front_fail_next: false,
        front_maker: None,
        report: ReadReport::default(),
        mtp: None,
        draft_stats: RefCell::default(),
        round_report: RoundReport::default(),
        read_share: crate::governor::READ_SHARE,
        band_wait: Duration::ZERO,
        steer: std::cell::OnceCell::new(),
        stream,
    })
}

/// As `pool`, for `layers` layers of the real shape.
pub(super) fn pool_for(
    dir: &Path,
    config: &Config,
    manifest: &Manifest,
    stream: &Arc<CudaStream>,
    layers: usize,
    positions: usize,
) -> Result<Weights> {
    // The narrow layers count one recurrent state each, so plan as many sessions as there are
    // layers of the real shape.
    pool_within(dir, config, manifest, stream, limits_for(layers, positions))
}

/// What `Model::open_front_on` gives for layers `0..k` of `model` on the context of `stream`: the
/// same layers, embedding and PLE branch, under a config that ends after them, with a pool for
/// those layers and without a head.
#[allow(clippy::too_many_arguments)]
pub(super) fn front<'a>(
    stream: &Arc<CudaStream>,
    format: &'static KvFormat,
    dir: &'a Path,
    config: &Config,
    manifest: &Manifest,
    real: &TextConfig,
    experts: &mut Option<ExpertBytes>,
    positions: usize,
    k: usize,
) -> Result<Model<'a>> {
    check_band(k)?;
    let band = crate::loader::band_config(real, k);
    let pool = pool_for(dir, config, manifest, stream, k, positions)?;
    let kv = match kv_layout(&band, positions as u64, format)? {
        Some(layout) => {
            let pages = layout.pages(positions as u64);
            Some(PagedKv::new(stream, format, layout, 1, pages)?)
        }
        None => None,
    };
    model_on(dir, manifest, &band, experts, pool, format, kv)
}

/// The files behind the made-up model, and what it takes to build one.
pub struct Fixture {
    pub(super) dir: TempDir,
    config: Config,
    pub(super) manifest: Manifest,
    real: TextConfig,
}

impl Fixture {
    /// For at most two sessions.
    pub fn new() -> Result<Self> {
        Self::for_sessions(2)
    }

    /// For at most `sessions` sessions, whose recurrent state the largest batch of the narrow
    /// checkpoint has to hold.
    pub fn for_sessions(sessions: usize) -> Result<Self> {
        let (dir, config, manifest) = checkpoint_with(512 * sessions.div_ceil(2).max(1))?;
        let real = attention::testing::config()?;
        Ok(Self {
            dir,
            config,
            manifest,
            real,
        })
    }

    /// Runs `f` on a model for `sessions` sessions of up to `positions` tokens, whose pages hold
    /// `tokens` tokens together. More than two sessions need [`Fixture::for_sessions`].
    pub fn with<T>(
        &self,
        sessions: usize,
        positions: usize,
        tokens: usize,
        f: impl FnOnce(&mut Model<'_>) -> Result<T>,
    ) -> Result<T> {
        self.with_kv(&BF16, sessions, positions, tokens, f)
    }

    /// As `with`, with keys and values in `format`.
    pub fn with_kv<T>(
        &self,
        format: &'static KvFormat,
        sessions: usize,
        positions: usize,
        tokens: usize,
        f: impl FnOnce(&mut Model<'_>) -> Result<T>,
    ) -> Result<T> {
        let (_, stream) = device()?;
        // As `pool`. The largest batch has the recurrent state of the sessions of the real shape
        // that the fixture is for. The workspace needs far less than planned.
        let limits = Limits {
            batch: 64,
            max_input_tokens: 512,
            max_new_tokens: positions as u64,
        };
        let pool = pool_within(&self.dir.0, &self.config, &self.manifest, &stream, limits)?;
        let layout = crate::kv::layout(&self.real, positions as u64, format)?;
        let pages = layout.pages(tokens as u64) + layout.arrays() * sessions;
        let kv = PagedKv::new(&stream, format, layout, sessions, pages)?;
        // Outlives the model, whose experts are addresses in there.
        let mut experts = None;
        let (manifest, real) = (&self.manifest, &self.real);
        let kv = Some(kv);
        let mut model = model_on(&self.dir.0, manifest, real, &mut experts, pool, format, kv)?;
        let out = f(&mut model)?;
        assert_eq!(model.kv_pages()[..2], [0, 0], "pages were left behind");
        model.stream.context().check_err()?;
        Ok(out)
    }

    /// Writes `manifest.json` and `placement.json` of the made-up checkpoint into `to`, as
    /// `checkpoint-manifest` does, for a program that reads them before it loads anything.
    pub fn write_manifest(&self, to: &Path) -> Result<()> {
        let manifest = serde_json::to_vec(&self.manifest)?;
        let sha = format!("{:x}", Sha256::digest(&manifest));
        let topology = TopologyProfile::reference_blackwell_48_16_64();
        let limits = Limits {
            batch: 1,
            max_input_tokens: 512,
            max_new_tokens: 512,
        };
        let placement = plan_with_paged_kv(&self.config, &self.manifest, sha, limits, &topology)?;
        fs::write(to.join("manifest.json"), manifest)?;
        fs::write(to.join("placement.json"), serde_json::to_vec(&placement)?)?;
        Ok(())
    }

    /// A front of layers `0..k` of this model in `format`, for one session of up to `positions`
    /// tokens, on a context of its own of card 0: what stands in for a second card on a machine
    /// with one, as the tests of this crate build it. Attach it to a model of [`Fixture::with_kv`]
    /// in the same format. It has no [`Front::budget`].
    pub fn front(&self, format: &'static KvFormat, k: usize, positions: usize) -> Result<Front> {
        Front::spawn(
            self.band(format, k, positions),
            std::time::Duration::from_secs(600),
        )
    }

    /// How a model of [`Fixture::with_kv`] brings a dead front back in the tests of other crates,
    /// as the server has it do ([`Model::keep_front_alive`]): give this to `keep_front_alive`, and
    /// call [`Fixture::revive_with_bands`] on the model. The card is asked for room for a band of
    /// the 2 layers of the checkpoint on disk, without a reserve, as `model::tests::front_revive`
    /// asks: the main model is on the same card here. The backoff and `W` are those of
    /// [`Revive::new`].
    pub fn revive(&self, format: &'static KvFormat, positions: usize) -> Revive {
        let mut options = FrontOptions::new(2, 0);
        options.positions = positions;
        options.kv.format = format;
        options.reserve_bytes = 0;
        Revive::new(self.dir.0.clone(), self.dir.0.clone(), options)
    }

    /// [`Model::tend_front`] of `model` loads its bands as [`Fixture::front`] makes them, of
    /// layers `0..k` in `format` for `positions` tokens, rather than what [`Front::open_with`]
    /// opens: the checkpoint on disk has fewer layers than the model of the real shape.
    pub fn revive_with_bands(
        &self,
        model: &mut Model<'_>,
        format: &'static KvFormat,
        k: usize,
        positions: usize,
    ) {
        let bands = self.bands();
        model.make_fronts_with(Arc::new(move || {
            Front::opening(
                bands.clone().band(format, k, positions),
                crate::model::front::TIMEOUT,
            )
        }));
    }

    /// What builds a band of layers `0..k` of this model on a context of its own, and serves it.
    fn band(
        &self,
        format: &'static KvFormat,
        k: usize,
        positions: usize,
    ) -> impl FnOnce(Reader) + Send + 'static {
        self.bands().band(format, k, positions)
    }

    fn bands(&self) -> Bands {
        Bands {
            dir: self.dir.0.clone(),
            config: self.config.clone(),
            manifest: self.manifest.clone(),
            real: self.real.clone(),
        }
    }
}

/// What a band of the made-up model is made of, owned, for a thread of its own.
#[derive(Clone)]
struct Bands {
    dir: PathBuf,
    config: Config,
    manifest: Manifest,
    real: TextConfig,
}

impl Bands {
    fn band(
        self,
        format: &'static KvFormat,
        k: usize,
        positions: usize,
    ) -> impl FnOnce(Reader) + Send + 'static {
        let Self {
            dir,
            config,
            manifest,
            real,
        } = self;
        move |reader: Reader| {
            // Outlives the band, whose experts are addresses in there.
            let mut experts = None;
            let built = device_of_its_own().and_then(|(_, stream)| {
                let experts = &mut experts;
                front(
                    &stream, format, &dir, &config, &manifest, &real, experts, positions, k,
                )
            });
            match built {
                Ok(mut band) => reader.serve(&mut band),
                Err(e) => reader.fail(e),
            }
        }
    }
}

/// An MTP layer of noise for a model of [`Fixture::with_kv`] in the same format, for as many
/// positions.
pub fn mtp(
    model: &Model<'_>,
    positions: usize,
    sessions: usize,
    format: &'static KvFormat,
) -> Result<mtp::Mtp> {
    mtp::Mtp::made_up(model, positions, sessions, format)
}
