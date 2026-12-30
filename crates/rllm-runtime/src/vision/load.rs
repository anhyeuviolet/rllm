//! The 333 tensors `model.visual.*`, from the shards of the checkpoint or from one file that
//! holds them alone, in one slab of the card that the encoder owns.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};
use rllm_checkpoint::safetensors::{Dtype, Shard};
use serde::Deserialize;

use super::tables::{HEAD_DIM, HEADS, MERGE, PATCH_VALUES, SIDE};
use crate::{Result, RuntimeError};

const PREFIX: &str = "model.visual.";
/// Every tensor starts on 256 bytes in the slab.
const ALIGN: usize = 128;

/// `vision_config` of `config.json`, refused unless it is the encoder these kernels compute.
#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub hidden_act: String,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_position_embeddings: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub in_channels: usize,
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
}

impl VisionConfig {
    pub fn read(path: &Path) -> Result<Self> {
        #[derive(Deserialize)]
        struct Outer {
            vision_config: VisionConfig,
        }
        let outer: Outer = serde_json::from_slice(&std::fs::read(path)?)?;
        let c = outer.vision_config;
        let fixed = [
            ("hidden_size", c.hidden_size, HEADS * HEAD_DIM),
            ("num_heads", c.num_heads, HEADS),
            (
                "num_position_embeddings",
                c.num_position_embeddings,
                SIDE * SIDE,
            ),
            ("patch_size", c.patch_size, 16),
            ("spatial_merge_size", c.spatial_merge_size, MERGE),
            ("temporal_patch_size", c.temporal_patch_size, 2),
            ("in_channels", c.in_channels, 3),
        ];
        for (name, got, want) in fixed {
            if got != want {
                return Err(RuntimeError::Invalid(format!(
                    "vision_config.{name} is {got}; the encoder is built for {want}"
                )));
            }
        }
        if c.hidden_act != "gelu_pytorch_tanh" || !c.deepstack_visual_indexes.is_empty() {
            return Err(RuntimeError::Invalid(format!(
                "vision_config: hidden_act {} and deepstack {:?}; the encoder has tanh GELU and no deepstack",
                c.hidden_act, c.deepstack_visual_indexes
            )));
        }
        if c.depth == 0 || c.intermediate_size == 0 || c.out_hidden_size == 0 {
            return Err(RuntimeError::Invalid("vision_config: empty sizes".into()));
        }
        Ok(c)
    }

    /// Bytes of the slab of weights on the card, as [`VisionWeights::card_bytes`] will say: known
    /// from the config alone, before anything is read or allocated.
    pub fn card_bytes(&self) -> u64 {
        let elements = |shape: &Vec<u64>| shape.iter().product::<u64>() as usize;
        let slab: usize = self
            .tensors()
            .iter()
            .map(|(_, shape)| elements(shape).div_ceil(ALIGN) * ALIGN)
            .sum();
        slab as u64 * 2
    }

    /// Every tensor the encoder needs, with its shape, in file order of the names.
    pub fn tensors(&self) -> Vec<(String, Vec<u64>)> {
        let h = self.hidden_size as u64;
        let i = self.intermediate_size as u64;
        let m = h * (MERGE * MERGE) as u64;
        let mut out = vec![
            ("patch_embed.proj.weight".into(), vec![h, 3, 2, 16, 16]),
            ("patch_embed.proj.bias".into(), vec![h]),
            (
                "pos_embed.weight".into(),
                vec![self.num_position_embeddings as u64, h],
            ),
        ];
        for b in 0..self.depth {
            let p = format!("blocks.{b}.");
            for (name, shape) in [
                ("norm1.weight", vec![h]),
                ("norm1.bias", vec![h]),
                ("attn.qkv.weight", vec![3 * h, h]),
                ("attn.qkv.bias", vec![3 * h]),
                ("attn.proj.weight", vec![h, h]),
                ("attn.proj.bias", vec![h]),
                ("norm2.weight", vec![h]),
                ("norm2.bias", vec![h]),
                ("mlp.linear_fc1.weight", vec![i, h]),
                ("mlp.linear_fc1.bias", vec![i]),
                ("mlp.linear_fc2.weight", vec![h, i]),
                ("mlp.linear_fc2.bias", vec![h]),
            ] {
                out.push((format!("{p}{name}"), shape));
            }
        }
        let o = self.out_hidden_size as u64;
        for (name, shape) in [
            ("merger.norm.weight", vec![h]),
            ("merger.norm.bias", vec![h]),
            ("merger.linear_fc1.weight", vec![m, m]),
            ("merger.linear_fc1.bias", vec![m]),
            ("merger.linear_fc2.weight", vec![o, m]),
            ("merger.linear_fc2.bias", vec![o]),
        ] {
            out.push((name.into(), shape));
        }
        debug_assert_eq!(
            out[0].1.iter().skip(1).product::<u64>(),
            PATCH_VALUES as u64
        );
        out
    }
}

/// Where one stored tensor is.
struct Stored {
    path: std::path::PathBuf,
    file_offset: u64,
    bytes: u64,
    dtype: Dtype,
    shape: Vec<u64>,
}

/// The stored `model.visual.*` tensors of a checkpoint directory (through its index) or of one
/// Safetensors file, by name without the prefix.
fn stored(source: &Path) -> Result<HashMap<String, Stored>> {
    let mut files: BTreeMap<String, std::path::PathBuf> = BTreeMap::new();
    if source.is_dir() {
        #[derive(Deserialize)]
        struct Index {
            weight_map: HashMap<String, String>,
        }
        let index = source.join("model.safetensors.index.json");
        let index: Index = serde_json::from_slice(&std::fs::read(&index)?)?;
        for (name, file) in index.weight_map {
            if name.starts_with(PREFIX) {
                files.insert(file.clone(), source.join(file));
            }
        }
    } else {
        let name = source
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into());
        files.insert(name, source.to_path_buf());
    }
    let mut out = HashMap::new();
    for (file, path) in files {
        let shard = Shard::read(&path, &file)?;
        for t in &shard.tensors {
            let Some(name) = t.name.strip_prefix(PREFIX) else {
                continue;
            };
            let entry = Stored {
                path: path.clone(),
                file_offset: shard.file_offset(t),
                bytes: t.bytes,
                dtype: t.dtype,
                shape: t.shape.clone(),
            };
            if out.insert(name.to_owned(), entry).is_some() {
                return Err(RuntimeError::Invalid(format!(
                    "{PREFIX}{name} is stored twice"
                )));
            }
        }
    }
    Ok(out)
}

/// The weights on the card: one slab, and where each tensor starts in it, in BF16 elements.
pub struct VisionWeights {
    slab: CudaSlice<u16>,
    base: u64,
    at: HashMap<String, (usize, usize)>,
    /// Bytes of the tensors as stored, without the alignment between them.
    pub tensor_bytes: u64,
}

impl VisionWeights {
    /// Reads every tensor that `config` calls for, refuses missing, extra, mistyped or misshapen
    /// ones, and copies them to the card. With `check`, reads the slab back and compares.
    pub fn load(
        source: &Path,
        config: &VisionConfig,
        stream: &Arc<CudaStream>,
        check: bool,
    ) -> Result<Self> {
        let mut stored = stored(source)?;
        let wanted = config.tensors();
        let mut plan = Vec::with_capacity(wanted.len());
        let mut elements = 0usize;
        let mut tensor_bytes = 0u64;
        for (name, shape) in &wanted {
            let Some(s) = stored.remove(name) else {
                return Err(RuntimeError::Invalid(format!(
                    "{PREFIX}{name} is missing from {}",
                    source.display()
                )));
            };
            if s.dtype != Dtype::Bf16 || &s.shape != shape {
                return Err(RuntimeError::Invalid(format!(
                    "{PREFIX}{name}: {:?} {:?}, the config calls for BF16 {shape:?}",
                    s.dtype, s.shape
                )));
            }
            let len = (s.bytes / 2) as usize;
            plan.push((name.clone(), elements, s));
            elements += len.div_ceil(ALIGN) * ALIGN;
            tensor_bytes += len as u64 * 2;
        }
        if let Some(extra) = stored.keys().next() {
            return Err(RuntimeError::Invalid(format!(
                "{PREFIX}{extra} is in {} but no part of the encoder",
                source.display()
            )));
        }
        let mut slab = stream.alloc_zeros::<u16>(elements)?;
        let mut at = HashMap::with_capacity(plan.len());
        let mut words = Vec::new();
        let mut bytes = Vec::new();
        for (name, offset, s) in plan {
            let len = (s.bytes / 2) as usize;
            bytes.resize(s.bytes as usize, 0);
            let mut file = File::open(&s.path)?;
            file.seek(SeekFrom::Start(s.file_offset))?;
            file.read_exact(&mut bytes)?;
            words.clear();
            words.extend(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&c| u16::from_le_bytes(c)),
            );
            stream.memcpy_htod(&words, &mut slab.slice_mut(offset..offset + len))?;
            if check {
                let mut back = vec![0u16; len];
                stream.memcpy_dtoh(&slab.slice(offset..offset + len), &mut back)?;
                stream.synchronize()?;
                if back != words {
                    return Err(RuntimeError::Verification(format!(
                        "{PREFIX}{name} differs on the card"
                    )));
                }
            }
            at.insert(name, (offset, len));
        }
        stream.synchronize()?;
        let base = slab.device_ptr(stream).0;
        Ok(Self {
            slab,
            base,
            at,
            tensor_bytes,
        })
    }

    /// Bytes of the slab on the card.
    pub fn card_bytes(&self) -> u64 {
        self.slab.len() as u64 * 2
    }

    /// The address of a tensor, by its name below `model.visual.`.
    pub fn ptr(&self, name: &str) -> Result<u64> {
        let &(offset, _) = self
            .at
            .get(name)
            .ok_or_else(|| RuntimeError::Invalid(format!("weight not loaded: {PREFIX}{name}")))?;
        Ok(self.base + offset as u64 * 2)
    }

    /// The elements of a tensor, read back from the card.
    pub fn read(&self, stream: &Arc<CudaStream>, name: &str) -> Result<Vec<u16>> {
        let &(offset, len) = self
            .at
            .get(name)
            .ok_or_else(|| RuntimeError::Invalid(format!("weight not loaded: {PREFIX}{name}")))?;
        let mut out = vec![0u16; len];
        stream.memcpy_dtoh(&self.slab.slice(offset..offset + len), &mut out)?;
        stream.synchronize()?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> VisionConfig {
        serde_json::from_value(serde_json::json!({
            "depth": 27, "hidden_size": 1152, "hidden_act": "gelu_pytorch_tanh",
            "intermediate_size": 4304, "num_heads": 16, "num_position_embeddings": 2304,
            "out_hidden_size": 2048, "patch_size": 16, "spatial_merge_size": 2,
            "temporal_patch_size": 2, "in_channels": 3, "deepstack_visual_indexes": []
        }))
        .unwrap()
    }

    #[test]
    fn the_encoder_has_333_tensors_of_852_mib() {
        let tensors = config().tensors();
        assert_eq!(tensors.len(), 333);
        let elements: u64 = tensors.iter().map(|(_, s)| s.iter().product::<u64>()).sum();
        // 852 MiB, as `visual.safetensors` holds them.
        assert_eq!(elements * 2, 893_142_496);
        let names: std::collections::HashSet<_> = tensors.iter().map(|(n, _)| n).collect();
        assert_eq!(names.len(), 333);
    }

    /// A Safetensors file of BF16 tensors of the given shapes.
    fn write_shard(path: &Path, tensors: &[(&str, Vec<u64>)]) {
        let mut header = serde_json::Map::new();
        let mut at = 0u64;
        for (name, shape) in tensors {
            let bytes = shape.iter().product::<u64>() * 2;
            header.insert(
                (*name).into(),
                serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [at, at + bytes]}),
            );
            at += bytes;
        }
        let header = serde_json::to_vec(&header).unwrap();
        let mut raw = (header.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(&header);
        raw.resize(raw.len() + at as usize, 0);
        std::fs::write(path, raw).unwrap();
    }

    #[test]
    fn tensors_are_found_across_shards_and_once() {
        let dir = std::env::temp_dir().join(format!("rllm-vision-shards-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        write_shard(
            &dir.join("a.safetensors"),
            &[
                ("model.visual.merger.norm.bias", vec![4]),
                ("model.language_model.x", vec![2]),
            ],
        );
        write_shard(
            &dir.join("b.safetensors"),
            &[("model.visual.pos_embed.weight", vec![3, 4])],
        );
        let index = serde_json::json!({"metadata": {"total_size": 0}, "weight_map": {
            "model.visual.merger.norm.bias": "a.safetensors",
            "model.language_model.x": "a.safetensors",
            "model.visual.pos_embed.weight": "b.safetensors"
        }});
        std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
        let found = stored(&dir).unwrap();
        let mut names: Vec<_> = found.keys().cloned().collect();
        names.sort();
        assert_eq!(names, ["merger.norm.bias", "pos_embed.weight"]);
        assert_eq!(found["pos_embed.weight"].shape, [3, 4]);
        // One file alone gives what it holds.
        assert_eq!(stored(&dir.join("b.safetensors")).unwrap().len(), 1);
        // A tensor in two shards is refused.
        write_shard(
            &dir.join("b.safetensors"),
            &[("model.visual.merger.norm.bias", vec![4])],
        );
        let index = serde_json::json!({"metadata": {"total_size": 0}, "weight_map": {
            "model.visual.merger.norm.bias": "a.safetensors",
            "model.visual.pos_embed.weight": "b.safetensors"
        }});
        std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
        assert!(stored(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn other_encoders_are_refused() {
        let dir = std::env::temp_dir().join(format!("rllm-vision-config-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.json");
        let mut c = serde_json::to_value(serde_json::json!({
            "depth": 27, "hidden_size": 1152, "hidden_act": "gelu_pytorch_tanh",
            "intermediate_size": 4304, "num_heads": 16, "num_position_embeddings": 2304,
            "out_hidden_size": 2048, "patch_size": 16, "spatial_merge_size": 2,
            "temporal_patch_size": 2, "in_channels": 3, "deepstack_visual_indexes": []
        }))
        .unwrap();
        std::fs::write(&path, serde_json::json!({"vision_config": c}).to_string()).unwrap();
        assert_eq!(VisionConfig::read(&path).unwrap().depth, 27);
        c["num_heads"] = 12.into();
        std::fs::write(&path, serde_json::json!({"vision_config": c}).to_string()).unwrap();
        assert!(VisionConfig::read(&path).is_err());
        c["num_heads"] = 16.into();
        c["deepstack_visual_indexes"] = serde_json::json!([8]);
        std::fs::write(&path, serde_json::json!({"vision_config": c}).to_string()).unwrap();
        assert!(VisionConfig::read(&path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
