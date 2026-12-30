//! What `config.json` of Qwen4-35B-A3B calls for: every tensor of the text model with its
//! shape and role, and the row map of the PLE table.

use serde::{Deserialize, Serialize};

use crate::safetensors::Dtype;
use crate::{CheckpointError, Result, bail};

const TEXT: &str = "model.language_model.";
const MTP: &str = "mtp.";

/// The fields this crate uses. Fields that no tensor shape confirms, such as how a product
/// of heads and head size splits, are only as good as the file: pin it with a source lock.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub model_type: String,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub text_config: TextConfig,
    pub quantization_config: Quantization,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    LinearAttention,
    FullAttention,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Quantization {
    pub quant_method: String,
    pub activation_scheme: String,
    pub weight_block_size: [u64; 2],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Rope {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_theta: Option<f32>,
    pub partial_rotary_factor: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenId {
    One(i64),
    Many(Vec<i64>),
}

impl EosTokenId {
    pub fn primary(&self) -> Option<i64> {
        match self {
            Self::One(id) => Some(*id),
            Self::Many(ids) => ids.first().copied(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TextConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rms_norm_eps: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_gate_type: Option<String>,
    pub vocab_size: u64,
    pub hidden_size: u64,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<LayerType>,
    pub max_position_embeddings: u64,
    pub hc_count: u64,
    pub hc_lowrank: u64,
    pub head_dim: u64,
    pub num_attention_heads: u64,
    pub num_key_value_heads: u64,
    pub rope_parameters: Rope,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub indexer_budget: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_act: Option<String>,
    pub indexer_n_heads: u64,
    pub indexer_kv_heads: u64,
    pub indexer_head_dim: u64,
    pub indexer_compress_ratio: u64,
    pub linear_conv_kernel_dim: u64,
    pub linear_key_head_dim: u64,
    pub linear_num_key_heads: u64,
    pub linear_num_value_heads: u64,
    pub linear_value_head_dim: u64,
    pub num_experts: u64,
    pub num_experts_per_tok: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub norm_topk_prob: Option<bool>,
    pub moe_intermediate_size: u64,
    pub shared_expert_intermediate_size: u64,
    /// Counted from one: `[2]` is the branch stored under `layers.1.ple`.
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: u64,
    pub ple_conv_kernel_size: u64,
    pub ngram_size: u64,
    pub heads_per_ngram: u64,
    pub make_ngram_vocab_size_divisible_by: u64,
    pub split_ngram_parts: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eos_token_id: Option<EosTokenId>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Embedding,
    HyperConnection,
    DeltaNet,
    Attention,
    QsaIndexer,
    Router,
    SharedExpert,
    Expert,
    ExpertScale,
    PleTable,
    PleTableScale,
    PleHashConstants,
    PleBranch,
    FinalMixer,
    LmHead,
    /// Present in the files, not part of a text-only run.
    Vision,
    Mtp,
}

impl Role {
    pub const fn text_only(self) -> bool {
        !matches!(self, Self::Vision | Self::Mtp)
    }

    /// Role of a tensor that the text model does not call for.
    pub fn excluded(name: &str) -> Option<Self> {
        if name.starts_with("model.visual.") {
            Some(Self::Vision)
        } else if name.starts_with(MTP) {
            Some(Self::Mtp)
        } else {
            None
        }
    }
}

/// A tensor the text model needs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Expected {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub role: Role,
    pub layer: Option<usize>,
    pub expert: Option<u64>,
}

impl Config {
    /// Parses `config.json` and refuses what this crate does not model.
    pub fn parse(json: &[u8]) -> Result<Self> {
        let config: Self = serde_json::from_slice(json)
            .map_err(|err| CheckpointError::Invalid(format!("config.json: {err}")))?;
        let (t, q) = (&config.text_config, &config.quantization_config);
        if config.model_type != "qwen4_moe" {
            bail!(
                "config.json: model_type {} is not qwen4_moe",
                config.model_type
            );
        }
        if q.quant_method != "fp8" || q.activation_scheme != "dynamic" {
            bail!(
                "config.json: unsupported quantization {} / {}",
                q.quant_method,
                q.activation_scheme
            );
        }
        t.check_ranges()?;
        if t.layer_types.len() != t.num_hidden_layers {
            bail!(
                "config.json: {} layer_types for {} layers",
                t.layer_types.len(),
                t.num_hidden_layers
            );
        }
        if t.ple_layer_ids.len() != 1 || !(1..=t.num_hidden_layers).contains(&t.ple_layer_ids[0]) {
            bail!(
                "config.json: ple_layer_ids {:?} is not one layer",
                t.ple_layer_ids
            );
        }
        for (what, value, divisor) in [
            ("hidden_size", t.hidden_size, q.weight_block_size[0]),
            ("hidden_size", t.hidden_size, q.weight_block_size[1]),
            (
                "moe_intermediate_size",
                t.moe_intermediate_size,
                q.weight_block_size[0],
            ),
            (
                "moe_intermediate_size",
                t.moe_intermediate_size,
                q.weight_block_size[1],
            ),
            ("ple_embed_dim", t.ple_embed_dim, t.ngram_heads()),
            ("num_experts", t.num_experts, 1),
            ("split_ngram_parts", t.split_ngram_parts, 1),
            (
                "make_ngram_vocab_size_divisible_by",
                t.make_ngram_vocab_size_divisible_by,
                1,
            ),
            ("indexer_compress_ratio", t.indexer_compress_ratio, 1),
        ] {
            if value == 0 || divisor == 0 || !value.is_multiple_of(divisor) {
                bail!("config.json: {what} {value} is not a positive multiple of {divisor}");
            }
        }
        Ok(config)
    }

    /// Layer that holds the PLE branch, counted from zero.
    pub fn ple_layer(&self) -> usize {
        self.text_config.ple_layer_ids[0] - 1
    }

    /// Name prefix of the n-gram embedding.
    pub fn ple_prefix(&self) -> String {
        format!("{TEXT}layers.{}.ple.ple_embedding.", self.ple_layer())
    }

    /// Every tensor of the text model, in the order a forward pass reaches them.
    /// The PLE table has `rows_per_shard` rows in each of its parts.
    pub fn text_tensors(&self, rows_per_shard: u64) -> Vec<Expected> {
        let t = &self.text_config;
        let (hidden, streams) = (t.hidden_size, t.hidden_size * t.hc_count);
        let mut list = Builder::default();

        list.add(
            Role::Embedding,
            TEXT,
            "embed_tokens.weight",
            &[t.vocab_size, hidden],
        );
        for (layer, kind) in t.layer_types.iter().enumerate() {
            let at = &format!("{TEXT}layers.{layer}.");
            list.layer = Some(layer);
            if layer == self.ple_layer() {
                self.ple_tensors(&mut list, at, rows_per_shard);
            }
            list.hyper_connection(
                Role::HyperConnection,
                &format!("{at}attn_hyper_connection."),
                t,
                true,
            );
            match kind {
                LayerType::LinearAttention => {
                    let (keys, values) = (
                        t.linear_num_key_heads * t.linear_key_head_dim,
                        t.linear_num_value_heads * t.linear_value_head_dim,
                    );
                    let qkv = 2 * keys + values;
                    for (name, shape) in [
                        ("in_proj_qkv.weight", &[qkv, hidden][..]),
                        ("in_proj_z.weight", &[values, hidden]),
                        ("in_proj_a.weight", &[t.linear_num_value_heads, hidden]),
                        ("in_proj_b.weight", &[t.linear_num_value_heads, hidden]),
                        ("conv1d.weight", &[qkv, 1, t.linear_conv_kernel_dim]),
                        ("A_log", &[t.linear_num_value_heads]),
                        ("dt_bias", &[t.linear_num_value_heads]),
                        ("norm.weight", &[t.linear_value_head_dim]),
                        ("out_proj.weight", &[hidden, values]),
                    ] {
                        list.add(Role::DeltaNet, at, &format!("linear_attn.{name}"), shape);
                    }
                }
                LayerType::FullAttention => {
                    let heads = t.num_attention_heads * t.head_dim;
                    let kv = t.num_key_value_heads * t.head_dim;
                    for (name, shape) in [
                        // The second half of the query projection gates the output.
                        ("q_proj.weight", &[2 * heads, hidden][..]),
                        ("k_proj.weight", &[kv, hidden]),
                        ("v_proj.weight", &[kv, hidden]),
                        ("q_norm.weight", &[t.head_dim]),
                        ("k_norm.weight", &[t.head_dim]),
                        ("o_proj.weight", &[hidden, heads]),
                    ] {
                        list.add(Role::Attention, at, &format!("self_attn.{name}"), shape);
                    }
                    let qk = (t.indexer_n_heads + t.indexer_kv_heads) * t.indexer_head_dim;
                    for (name, shape) in [
                        ("index_qk_proj.weight", &[qk, hidden][..]),
                        ("q_layernorm.weight", &[t.indexer_head_dim]),
                        ("k_layernorm.weight", &[t.indexer_head_dim]),
                    ] {
                        list.add(
                            Role::QsaIndexer,
                            at,
                            &format!("self_attn.indexer.{name}"),
                            shape,
                        );
                    }
                }
            }
            list.hyper_connection(
                Role::HyperConnection,
                &format!("{at}mlp_hyper_connection."),
                t,
                true,
            );
            list.add(
                Role::Router,
                at,
                "mlp.gate.weight",
                &[t.num_experts, hidden],
            );
            let shared = t.shared_expert_intermediate_size;
            for (name, shape) in [
                ("gate_proj", [shared, hidden]),
                ("up_proj", [shared, hidden]),
                ("down_proj", [hidden, shared]),
            ] {
                list.add(
                    Role::SharedExpert,
                    at,
                    &format!("mlp.shared_expert.{name}.weight"),
                    &shape,
                );
            }
            list.add(
                Role::SharedExpert,
                at,
                "mlp.shared_expert_gate.weight",
                &[1, hidden],
            );
            let (inner, block) = (
                t.moe_intermediate_size,
                self.quantization_config.weight_block_size,
            );
            for expert in 0..t.num_experts {
                list.expert = Some(expert);
                let matrices = [
                    ("gate_proj", [inner, hidden]),
                    ("up_proj", [inner, hidden]),
                    ("down_proj", [hidden, inner]),
                ];
                // The three matrices, then their scales: gate above up is one matrix for a kernel.
                for (name, shape) in matrices {
                    let name = format!("{at}mlp.experts.{expert}.{name}.weight");
                    list.push(Role::Expert, Dtype::F8E4M3, name, &shape);
                }
                for (name, [rows, columns]) in matrices {
                    let name = format!("{at}mlp.experts.{expert}.{name}.weight_scale_inv");
                    let shape = [rows / block[0], columns / block[1]];
                    list.push(Role::ExpertScale, Dtype::F32, name, &shape);
                }
            }
            list.expert = None;
        }
        list.layer = None;
        list.hyper_connection(
            Role::FinalMixer,
            &format!("{TEXT}hyper_connection_mixer."),
            t,
            false,
        );
        if !self.tie_word_embeddings {
            list.add(Role::LmHead, "", "lm_head.weight", &[t.vocab_size, hidden]);
        }
        debug_assert_eq!(streams % hidden, 0);
        list.tensors
    }

    /// Every tensor of the MTP layer: an attention layer and a final mixer as those of the text
    /// model, and before them what joins a token to the hidden streams of the one before it. The
    /// embedding and `lm_head` are those of the text model.
    pub fn mtp_tensors(&self) -> Vec<Expected> {
        let mut one = self.clone();
        one.tie_word_embeddings = true;
        one.text_config.num_hidden_layers = 1;
        one.text_config.layer_types = vec![LayerType::FullAttention];
        // The layer after the only one, so that no layer has a PLE branch.
        one.text_config.ple_layer_ids = vec![2];
        let (hidden, streams) = {
            let t = &self.text_config;
            (t.hidden_size, t.hidden_size * t.hc_count)
        };
        let mut list = Builder::default();
        for (name, shape) in [
            ("pre_fc_norm_embedding.weight", &[hidden][..]),
            ("pre_fc_norm_hidden.weight", &[streams]),
            ("fc_embedding.weight", &[hidden, hidden]),
            ("fc_hidden.weight", &[hidden, hidden]),
        ] {
            list.add(Role::Mtp, MTP, name, shape);
        }
        let rest = one.text_tensors(0);
        let rest = rest.into_iter().filter(|t| t.role != Role::Embedding);
        list.tensors.extend(rest.map(|t| Expected {
            name: t.name.replacen(TEXT, MTP, 1),
            role: Role::Mtp,
            layer: None,
            expert: None,
            ..t
        }));
        list.tensors
    }

    fn ple_tensors(&self, list: &mut Builder, at: &str, rows_per_shard: u64) {
        let t = &self.text_config;
        let (streams, heads) = (t.hidden_size * t.hc_count, t.ngram_heads());
        let table = self.ple_prefix();
        for (name, len) in [
            ("layer_multipliers", t.ngram_size),
            ("ngram_heads_vocab_sizes", heads),
            ("ngram_heads_offsets", heads),
        ] {
            list.push(
                Role::PleHashConstants,
                Dtype::I64,
                format!("{table}{name}"),
                &[len],
            );
        }
        for part in 0..t.split_ngram_parts {
            let name = format!("{table}ngram_embedding.shard_{part}.weight");
            list.push(
                Role::PleTable,
                Dtype::F8E4M3,
                name,
                &[rows_per_shard, t.ple_row_bytes()],
            );
        }
        list.add(
            Role::PleTableScale,
            &table,
            "ngram_embedding.weight_scale",
            &[1],
        );
        for (name, shape) in [
            ("key_proj.weight", &[streams, t.ple_embed_dim][..]),
            ("value_proj.weight", &[t.hidden_size, t.ple_embed_dim]),
            ("norm_key.weight", &[streams]),
            ("norm_query.weight", &[streams]),
            ("norm_conv.weight", &[streams]),
            ("conv1d.weight", &[streams, 1, t.ple_conv_kernel_size]),
        ] {
            list.add(Role::PleBranch, at, &format!("ple.{name}"), shape);
        }
    }
}

impl TextConfig {
    /// Keeps every size far from overflow: a product of a count, a width, the token limits
    /// and the element size stays below 2^64.
    fn check_ranges(&self) -> Result<()> {
        const COUNT: u64 = 1 << 12;
        const WIDTH: u64 = 1 << 16;
        const LENGTH: u64 = 1 << 20;
        for (what, value, most) in [
            ("vocab_size", self.vocab_size, LENGTH),
            (
                "max_position_embeddings",
                self.max_position_embeddings,
                LENGTH,
            ),
            ("hidden_size", self.hidden_size, WIDTH),
            ("num_hidden_layers", self.num_hidden_layers as u64, 256),
            ("hc_count", self.hc_count, 64),
            ("hc_lowrank", self.hc_lowrank, WIDTH),
            ("head_dim", self.head_dim, WIDTH),
            ("num_attention_heads", self.num_attention_heads, COUNT),
            ("num_key_value_heads", self.num_key_value_heads, COUNT),
            ("indexer_n_heads", self.indexer_n_heads, COUNT),
            // The reference refuses any other number.
            ("indexer_kv_heads", self.indexer_kv_heads, 1),
            ("indexer_head_dim", self.indexer_head_dim, WIDTH),
            ("indexer_compress_ratio", self.indexer_compress_ratio, COUNT),
            ("linear_conv_kernel_dim", self.linear_conv_kernel_dim, COUNT),
            ("linear_key_head_dim", self.linear_key_head_dim, COUNT),
            ("linear_num_key_heads", self.linear_num_key_heads, COUNT),
            ("linear_num_value_heads", self.linear_num_value_heads, COUNT),
            ("linear_value_head_dim", self.linear_value_head_dim, COUNT),
            ("num_experts", self.num_experts, 1024),
            (
                "num_experts_per_tok",
                self.num_experts_per_tok,
                self.num_experts,
            ),
            ("moe_intermediate_size", self.moe_intermediate_size, WIDTH),
            (
                "shared_expert_intermediate_size",
                self.shared_expert_intermediate_size,
                WIDTH,
            ),
            ("ple_embed_dim", self.ple_embed_dim, WIDTH),
            ("ple_conv_kernel_size", self.ple_conv_kernel_size, COUNT),
            ("ngram_size", self.ngram_size, 64),
            ("heads_per_ngram", self.heads_per_ngram, 64),
            (
                "make_ngram_vocab_size_divisible_by",
                self.make_ngram_vocab_size_divisible_by,
                LENGTH,
            ),
            ("split_ngram_parts", self.split_ngram_parts, COUNT),
        ] {
            if !(1..=most).contains(&value) {
                bail!("config.json: {what} {value} is outside 1..={most}");
            }
        }
        let rotary = self.rope_parameters.partial_rotary_factor;
        if !(rotary > 0.0 && rotary <= 1.0) {
            bail!("config.json: partial_rotary_factor {rotary} is outside 0..=1");
        }
        if let Some(eos) = &self.eos_token_id
            && eos.primary().is_none()
        {
            bail!("config.json: eos_token_id list is empty");
        }
        Ok(())
    }

    /// Hash heads of the PLE table: `heads_per_ngram` for each n-gram order from two up.
    pub fn ngram_heads(&self) -> u64 {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    /// One FP8 row. A token reads one row per head.
    pub fn ple_row_bytes(&self) -> u64 {
        self.ple_embed_dim / self.ngram_heads()
    }

    /// Primary EOS token ID used to reset N-gram history, defaulting to Qwen4's `248044`.
    pub fn eos_token_id_or_default(&self) -> i64 {
        self.eos_token_id
            .as_ref()
            .and_then(EosTokenId::primary)
            .unwrap_or(crate::ngram::DEFAULT_EOS_TOKEN_ID)
    }
}

#[derive(Default)]
struct Builder {
    tensors: Vec<Expected>,
    layer: Option<usize>,
    expert: Option<u64>,
}

impl Builder {
    fn push(&mut self, role: Role, dtype: Dtype, name: String, shape: &[u64]) {
        self.tensors.push(Expected {
            name,
            dtype,
            shape: shape.to_vec(),
            role,
            layer: self.layer,
            expert: self.expert,
        });
    }

    fn add(&mut self, role: Role, prefix: &str, name: &str, shape: &[u64]) {
        self.push(role, Dtype::Bf16, format!("{prefix}{name}"), shape);
    }

    fn hyper_connection(&mut self, role: Role, at: &str, t: &TextConfig, inject: bool) {
        let streams = t.hidden_size * t.hc_count;
        self.add(role, at, "hc_norm.weight", &[streams]);
        self.add(
            role,
            at,
            "input_mix_weight_down.weight",
            &[t.hc_lowrank, streams],
        );
        self.add(
            role,
            at,
            "input_mix_weight_up.weight",
            &[streams, t.hc_lowrank],
        );
        if inject {
            self.add(
                role,
                at,
                "block_inject_weight.weight",
                &[t.hc_count, streams],
            );
        }
    }
}

/// Maps a global row of the PLE table to its hash head and to its place in the shards.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PleTable {
    pub multipliers: Vec<i64>,
    pub head_rows: Vec<u64>,
    pub head_offsets: Vec<u64>,
    /// Rows some ID can reach. The stored rows after them are padding.
    pub used_rows: u64,
    pub shards: u64,
    pub rows_per_shard: u64,
    pub row_bytes: u64,
}

impl PleTable {
    /// Checks the three stored constants against the config and each other.
    pub fn new(
        config: &TextConfig,
        multipliers: Vec<i64>,
        sizes: &[i64],
        offsets: &[i64],
    ) -> Result<Self> {
        let heads = config.ngram_heads() as usize;
        if multipliers.len() as u64 != config.ngram_size
            || sizes.len() != heads
            || offsets.len() != heads
        {
            bail!("PLE table: the hash constants do not cover {heads} heads");
        }
        let mut used_rows = 0u64;
        for (head, (&size, &offset)) in sizes.iter().zip(offsets).enumerate() {
            if size <= 0 || u64::try_from(offset) != Ok(used_rows) {
                bail!(
                    "PLE table: head {head} has {size} rows at {offset}, expected offset {used_rows}"
                );
            }
            let Some(next) = used_rows.checked_add(size as u64) else {
                bail!("PLE table: head {head} overflows the row count");
            };
            used_rows = next;
        }
        let stored = used_rows.checked_next_multiple_of(config.make_ngram_vocab_size_divisible_by);
        let Some(stored) = stored.filter(|rows| rows.is_multiple_of(config.split_ngram_parts))
        else {
            bail!(
                "PLE table: {used_rows} padded rows do not split into {} parts",
                config.split_ngram_parts
            );
        };
        Ok(Self {
            multipliers,
            head_rows: sizes.iter().map(|&s| s as u64).collect(),
            head_offsets: offsets.iter().map(|&o| o as u64).collect(),
            used_rows,
            shards: config.split_ngram_parts,
            rows_per_shard: stored / config.split_ngram_parts,
            row_bytes: config.ple_row_bytes(),
        })
    }

    pub fn padding_rows(&self) -> u64 {
        self.shards * self.rows_per_shard - self.used_rows
    }

    /// Shard and row inside it. `None` for padding and beyond, which no valid ID names.
    pub fn locate(&self, row: u64) -> Option<(u64, u64)> {
        (row < self.used_rows).then(|| (row / self.rows_per_shard, row % self.rows_per_shard))
    }

    /// The hash head whose ID range holds `row`.
    pub fn head_of(&self, row: u64) -> Option<usize> {
        (row < self.used_rows).then(|| self.head_offsets.partition_point(|&o| o <= row) - 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checkpoint's own config, without the fields this crate ignores.
    const REAL: &[u8] = include_bytes!("../tests/qwen4-35b-a3b.config.json");
    const ROWS: u64 = 1_250_028;

    #[test]
    fn the_real_config_yields_the_measured_inventory() {
        let config = Config::parse(REAL).unwrap();
        let tensors = config.text_tensors(ROWS);
        let sum = |pick: &dyn Fn(&Expected) -> bool| -> (usize, u64) {
            let chosen = tensors.iter().filter(|t| pick(t));
            chosen.fold((0, 0), |(n, b), t| {
                (
                    n + 1,
                    b + crate::safetensors::tensor_bytes(t.dtype, &t.shape).unwrap(),
                )
            })
        };
        // Counts and bytes of a scan of the headers of the real files.
        assert_eq!(tensors.len(), 62_463);
        assert_eq!(sum(&|t| t.role == Role::PleTable), (128, 20_480_458_752));
        assert_eq!(sum(&|t| t.role == Role::Expert), (30_720, 32_212_254_720));
        assert_eq!(sum(&|t| t.role == Role::ExpertScale), (30_720, 7_864_320));
        let unique: std::collections::HashSet<_> = tensors.iter().map(|t| &t.name).collect();
        assert_eq!(unique.len(), tensors.len());
        // 36,116 MiB on the card without the table.
        let card = sum(&|t| t.role != Role::PleTable).1;
        assert_eq!(card, 37_870_823_962);
    }

    #[test]
    fn the_mtp_layer_has_the_measured_inventory() {
        let tensors = Config::parse(REAL).unwrap().mtp_tensors();
        let sum = |dtype: Dtype| -> (usize, u64) {
            let chosen = tensors.iter().filter(|t| t.dtype == dtype);
            chosen.fold((0, 0), |(n, b), t| {
                let bytes = crate::safetensors::tensor_bytes(t.dtype, &t.shape).unwrap();
                (n + 1, b + bytes)
            })
        };
        // Counts and bytes of a scan of the headers of the real files.
        let (bf16, experts, scales) = (sum(Dtype::Bf16), sum(Dtype::F8E4M3), sum(Dtype::F32));
        assert_eq!((bf16.0, experts.0, scales.0), (29, 3 * 256, 3 * 256));
        assert_eq!(bf16.1 + experts.1 + scales.1, 912_139_776);
        assert!(tensors.iter().all(|t| t.role == Role::Mtp));
        // Names of the reference's loader, one of each kind.
        for name in [
            "mtp.fc_embedding.weight",
            "mtp.fc_hidden.weight",
            "mtp.pre_fc_norm_embedding.weight",
            "mtp.pre_fc_norm_hidden.weight",
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
            "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
            "mtp.layers.0.mlp.experts.255.down_proj.weight_scale_inv",
        ] {
            assert_eq!(
                tensors.iter().filter(|t| t.name == name).count(),
                1,
                "{name}"
            );
        }
    }

    #[test]
    fn unsupported_configs_are_refused() {
        let text = std::str::from_utf8(REAL).unwrap();
        for (from, to, message) in [
            ("\"qwen4_moe\"", "\"qwen3_moe\"", "not qwen4_moe"),
            ("\"dynamic\"", "\"static\"", "unsupported quantization"),
            (
                "\"num_hidden_layers\": 40",
                "\"num_hidden_layers\": 39",
                "40 layer_types for 39",
            ),
            (
                "\"ple_layer_ids\": [2]",
                "\"ple_layer_ids\": [0]",
                "is not one layer",
            ),
            (
                "\"moe_intermediate_size\": 512",
                "\"moe_intermediate_size\": 500",
                "multiple of 128",
            ),
            (
                "\"indexer_compress_ratio\": 4",
                "\"indexer_compress_ratio\": 576460752303423488",
                "outside 1..=4096",
            ),
            (
                "\"indexer_kv_heads\": 1",
                "\"indexer_kv_heads\": 2",
                "outside 1..=1",
            ),
            (
                "\"num_experts_per_tok\": 8",
                "\"num_experts_per_tok\": 257",
                "outside 1..=256",
            ),
            (
                "\"num_experts_per_tok\": 8",
                "\"num_experts_per_tok\": 0",
                "outside 1..=256",
            ),
            (
                "\"partial_rotary_factor\": 0.25",
                "\"partial_rotary_factor\": -0.25",
                "partial_rotary_factor",
            ),
        ] {
            assert!(text.contains(from), "{from}");
            let err = Config::parse(text.replace(from, to).as_bytes()).unwrap_err();
            assert!(err.to_string().contains(message), "{err}");
        }
    }

    #[test]
    fn ple_rows_map_across_shard_and_head_boundaries() {
        let mut config = Config::parse(REAL).unwrap().text_config;
        // Sizes near ten million, as stored, whose sum pads to the stored row count.
        let mut sizes = vec![10_000_193i64; 16];
        sizes[15] = 160_003_086 - 15 * 10_000_193;
        let offsets: Vec<i64> = (0..16).map(|h| h * 10_000_193).collect();
        let table = PleTable::new(&config, vec![1, 2, 3], &sizes, &offsets).unwrap();
        assert_eq!((table.rows_per_shard, table.row_bytes), (ROWS, 128));
        assert_eq!((table.used_rows, table.padding_rows()), (160_003_086, 498));

        assert_eq!(table.locate(ROWS - 1), Some((0, ROWS - 1)));
        assert_eq!(table.locate(ROWS), Some((1, 0)));
        let last = table.used_rows - 1;
        assert_eq!(table.locate(last), Some((127, ROWS - 499)));
        assert_eq!(table.head_of(last), Some(15));
        assert_eq!(
            (table.head_of(0), table.head_of(10_000_192)),
            (Some(0), Some(0))
        );
        assert_eq!(table.head_of(10_000_193), Some(1));
        // None of the 498 padding rows resolves.
        assert!(
            (last + 1..=last + 498)
                .all(|r| table.locate(r).is_none() && table.head_of(r).is_none())
        );

        let new = |c: &TextConfig, s: &[i64], o: &[i64]| PleTable::new(c, vec![1, 2, 3], s, o);
        let mut shifted = offsets.clone();
        shifted[3] += 1;
        assert!(
            new(&config, &sizes, &shifted)
                .unwrap_err()
                .to_string()
                .contains("head 3")
        );
        assert!(new(&config, &sizes[1..], &offsets[1..]).is_err());
        sizes[2] = -1;
        assert!(new(&config, &sizes, &offsets).is_err());
        config.split_ngram_parts = 127;
        sizes[2] = 10_000_193;
        assert!(
            new(&config, &sizes, &offsets)
                .unwrap_err()
                .to_string()
                .contains("127 parts")
        );
    }
}
