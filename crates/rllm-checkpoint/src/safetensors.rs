//! Safetensors shard headers. Only the header is read. Every offset is checked against the
//! length of the file, so a loader can trust the ranges without looking at the payload.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::marker::PhantomData;
use std::path::Path;

use serde::de::{Deserialize, Deserializer, Error as _, MapAccess, Visitor};
use serde::{Deserialize as DeriveDeserialize, Serialize};
use serde_json::value::RawValue;

use crate::{CheckpointError, Result, bail};

/// The length field in front of the header.
const PREFIX: u64 = 8;
/// The format's own cap on a header.
const MAX_HEADER: u64 = 100_000_000;

/// Element types this checkpoint family uses. Anything else is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, DeriveDeserialize)]
pub enum Dtype {
    #[serde(rename = "BF16")]
    Bf16,
    #[serde(rename = "F32")]
    F32,
    #[serde(rename = "I64")]
    I64,
    #[serde(rename = "F8_E4M3")]
    F8E4M3,
}

impl Dtype {
    pub const fn bytes(self) -> u64 {
        match self {
            Self::F8E4M3 => 1,
            Self::Bf16 => 2,
            Self::F32 => 4,
            Self::I64 => 8,
        }
    }

    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "BF16" => Self::Bf16,
            "F32" => Self::F32,
            "I64" => Self::I64,
            "F8_E4M3" => Self::F8E4M3,
            _ => return None,
        })
    }
}

/// Bytes of a dense tensor, or `None` when the product overflows.
pub fn tensor_bytes(dtype: Dtype, shape: &[u64]) -> Option<u64> {
    shape
        .iter()
        .try_fold(dtype.bytes(), |acc, &dim| acc.checked_mul(dim))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    /// Relative to the start of the payload, as in the header.
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone)]
pub struct Shard {
    pub file: String,
    pub file_bytes: u64,
    /// Start of the payload: the length field and the header, with its padding.
    pub payload_start: u64,
    /// In payload order. They cover the payload without gaps or overlaps.
    pub tensors: Vec<Tensor>,
}

impl Shard {
    /// Reads and validates the header of one shard.
    pub fn read(path: &Path, file: &str) -> Result<Self> {
        let mut source = File::open(path).map_err(CheckpointError::io(path))?;
        let file_bytes = source.metadata().map_err(CheckpointError::io(path))?.len();
        if file_bytes < PREFIX {
            bail!("{file}: {file_bytes} bytes is too short for a Safetensors file");
        }
        let mut prefix = [0; PREFIX as usize];
        source
            .read_exact(&mut prefix)
            .map_err(CheckpointError::io(path))?;
        let header_bytes = u64::from_le_bytes(prefix);
        if header_bytes > MAX_HEADER || header_bytes > file_bytes - PREFIX {
            bail!("{file}: a header of {header_bytes} bytes does not fit the file");
        }
        let mut header = vec![0; header_bytes as usize];
        source
            .read_exact(&mut header)
            .map_err(CheckpointError::io(path))?;
        Self::parse(file, &header, file_bytes)
    }

    /// Validates a header against the length of its file.
    pub fn parse(file: &str, header: &[u8], file_bytes: u64) -> Result<Self> {
        let payload_start = PREFIX + header.len() as u64;
        let Some(payload) = file_bytes.checked_sub(payload_start) else {
            bail!("{file}: the header does not fit the file");
        };
        let entries: UniqueMap<Box<RawValue>> = serde_json::from_slice(header)
            .map_err(|err| CheckpointError::Invalid(format!("{file}: header: {err}")))?;
        let mut tensors = Vec::with_capacity(entries.0.len());
        for (name, raw) in entries.0 {
            if name == "__metadata__" {
                continue;
            }
            let entry: RawEntry = serde_json::from_str(raw.get())
                .map_err(|err| CheckpointError::Invalid(format!("{file}: {name}: {err}")))?;
            let Some(dtype) = Dtype::parse(&entry.dtype) else {
                bail!("{file}: {name}: unsupported dtype {}", entry.dtype);
            };
            let [begin, end] = entry.data_offsets;
            if begin > end || end > payload {
                bail!("{file}: {name}: bytes {begin}..{end} leave the payload of {payload} bytes");
            }
            if tensor_bytes(dtype, &entry.shape) != Some(end - begin) {
                bail!(
                    "{file}: {name}: {} bytes do not match {dtype:?} {:?}",
                    end - begin,
                    entry.shape
                );
            }
            tensors.push(Tensor {
                name,
                dtype,
                shape: entry.shape,
                offset: begin,
                bytes: end - begin,
            });
        }
        tensors.sort_by(|a, b| (a.offset, a.bytes, &a.name).cmp(&(b.offset, b.bytes, &b.name)));
        let mut cursor = 0;
        for t in &tensors {
            if t.offset != cursor {
                let what = if t.offset < cursor {
                    "overlaps the previous tensor"
                } else {
                    "leaves a gap"
                };
                bail!(
                    "{file}: {}: offset {} {what}, which ends at {cursor}",
                    t.name,
                    t.offset
                );
            }
            cursor += t.bytes;
        }
        if cursor != payload {
            bail!(
                "{file}: the last {} payload bytes belong to no tensor",
                payload - cursor
            );
        }
        Ok(Self {
            file: file.to_string(),
            file_bytes,
            payload_start,
            tensors,
        })
    }

    pub fn payload_bytes(&self) -> u64 {
        self.file_bytes - self.payload_start
    }

    /// Position of a tensor's first byte in the file.
    pub fn file_offset(&self, tensor: &Tensor) -> u64 {
        self.payload_start + tensor.offset
    }
}

/// Tensor dtypes allowed in saved reference `.safetensors` bundles (`tools/target/ref/reference.py`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SavedDtype {
    Bf16,
    F32,
    F16,
    I64,
    I32,
    U8,
    Bool,
    F8E4M3,
}

impl SavedDtype {
    pub const fn bytes(self) -> u64 {
        match self {
            Self::U8 | Self::Bool | Self::F8E4M3 => 1,
            Self::Bf16 | Self::F16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::I64 => 8,
        }
    }

    fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "BF16" => Self::Bf16,
            "F32" => Self::F32,
            "F16" => Self::F16,
            "I64" => Self::I64,
            "I32" => Self::I32,
            "U8" => Self::U8,
            "BOOL" => Self::Bool,
            "F8_E4M3" => Self::F8E4M3,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct SavedTensorMeta {
    pub dtype: SavedDtype,
    pub shape: Vec<u64>,
    pub file_offset: u64,
    pub bytes: u64,
}

/// Reader for reference `.safetensors` files with optional `__metadata__.alias` deduplication.
pub struct SavedTensors {
    file: File,
    tensors: HashMap<String, SavedTensorMeta>,
    aliases: HashMap<String, String>,
}

impl SavedTensors {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).map_err(CheckpointError::io(path))?;
        let file_bytes = file.metadata().map_err(CheckpointError::io(path))?.len();
        if file_bytes < PREFIX {
            bail!("{}: truncated safetensors file", path.display());
        }
        let mut prefix = [0u8; PREFIX as usize];
        file.read_exact(&mut prefix)
            .map_err(CheckpointError::io(path))?;
        let header_bytes = u64::from_le_bytes(prefix);
        if header_bytes > MAX_HEADER || header_bytes > file_bytes - PREFIX {
            bail!("{}: invalid safetensors header length", path.display());
        }
        let mut header = vec![0u8; header_bytes as usize];
        file.read_exact(&mut header)
            .map_err(CheckpointError::io(path))?;
        let payload_start = PREFIX + header_bytes;
        let payload = file_bytes - payload_start;

        let entries: UniqueMap<Box<RawValue>> = serde_json::from_slice(&header)
            .map_err(|err| CheckpointError::Invalid(format!("{}: {err}", path.display())))?;
        let mut tensors = HashMap::new();
        let mut aliases = HashMap::new();
        for (name, raw) in entries.0 {
            if name == "__metadata__" {
                let meta: BTreeMap<String, String> =
                    serde_json::from_str(raw.get()).map_err(|err| {
                        CheckpointError::Invalid(format!("{}: metadata: {err}", path.display()))
                    })?;
                if let Some(alias_json) = meta.get("alias") {
                    aliases = serde_json::from_str(alias_json).map_err(|err| {
                        CheckpointError::Invalid(format!("{}: alias: {err}", path.display()))
                    })?;
                }
                continue;
            }
            let entry: RawEntry = serde_json::from_str(raw.get()).map_err(|err| {
                CheckpointError::Invalid(format!("{}: {name}: {err}", path.display()))
            })?;
            let Some(dtype) = SavedDtype::parse(&entry.dtype) else {
                bail!(
                    "{}: {name}: unsupported dtype {}",
                    path.display(),
                    entry.dtype
                );
            };
            let [begin, end] = entry.data_offsets;
            if begin > end || end > payload {
                bail!("{}: {name}: offsets leave payload", path.display());
            }
            let expected_bytes = entry
                .shape
                .iter()
                .try_fold(dtype.bytes(), |acc, &d| acc.checked_mul(d));
            if expected_bytes != Some(end - begin) {
                bail!("{}: {name}: byte count mismatch", path.display());
            }
            tensors.insert(
                name,
                SavedTensorMeta {
                    dtype,
                    shape: entry.shape,
                    file_offset: payload_start + begin,
                    bytes: end - begin,
                },
            );
        }
        Ok(Self {
            file,
            tensors,
            aliases,
        })
    }

    pub fn resolve<'a>(&'a self, key: &'a str) -> Option<(&'a str, &'a SavedTensorMeta)> {
        let canonical = self.aliases.get(key).map_or(key, String::as_str);
        self.tensors.get(canonical).map(|m| (canonical, m))
    }

    pub fn read_raw(&mut self, key: &str) -> Result<(SavedTensorMeta, Vec<u8>)> {
        let meta = self
            .resolve(key)
            .map(|(_, m)| m.clone())
            .ok_or_else(|| CheckpointError::Invalid(format!("missing tensor {key}")))?;
        let len = usize::try_from(meta.bytes)
            .map_err(|_| CheckpointError::Invalid(format!("{key}: exceeds host usize")))?;
        let mut buf = vec![0u8; len];
        self.file
            .seek(SeekFrom::Start(meta.file_offset))
            .and_then(|_| self.file.read_exact(&mut buf))
            .map_err(|err| CheckpointError::Invalid(format!("read {key}: {err}")))?;
        Ok((meta, buf))
    }

    pub fn read_bf16(&mut self, key: &str) -> Result<(Vec<u64>, Vec<u16>)> {
        let (meta, raw) = self.read_raw(key)?;
        if meta.dtype != SavedDtype::Bf16 {
            bail!("{key}: expected BF16, got {:?}", meta.dtype);
        }
        let words = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| u16::from_le_bytes(c))
            .collect();
        Ok((meta.shape, words))
    }

    pub fn read_f32(&mut self, key: &str) -> Result<(Vec<u64>, Vec<f32>)> {
        let (meta, raw) = self.read_raw(key)?;
        if meta.dtype != SavedDtype::F32 {
            bail!("{key}: expected F32, got {:?}", meta.dtype);
        }
        let words = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        Ok((meta.shape, words))
    }

    pub fn read_i64(&mut self, key: &str) -> Result<(Vec<u64>, Vec<i64>)> {
        let (meta, raw) = self.read_raw(key)?;
        if meta.dtype != SavedDtype::I64 {
            bail!("{key}: expected I64, got {:?}", meta.dtype);
        }
        let words = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c))
            .collect();
        Ok((meta.shape, words))
    }
}

#[derive(DeriveDeserialize)]
#[serde(deny_unknown_fields)]
struct RawEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

/// A JSON object whose repeated keys are an error. `serde_json` maps keep the last one, which
/// would hide a tensor that a file names twice.
#[derive(Debug)]
pub(crate) struct UniqueMap<V>(pub Vec<(String, V)>);

impl<'de, V: Deserialize<'de>> Deserialize<'de> for UniqueMap<V> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> std::result::Result<Self, D::Error> {
        struct Pairs<V>(PhantomData<V>);
        impl<'de, V: Deserialize<'de>> Visitor<'de> for Pairs<V> {
            type Value = UniqueMap<V>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object with unique keys")
            }

            fn visit_map<A: MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Self::Value, A::Error> {
                let (mut seen, mut pairs) = (HashSet::new(), Vec::new());
                while let Some((key, value)) = map.next_entry::<String, V>()? {
                    if !seen.insert(key.clone()) {
                        return Err(A::Error::custom(format!("{key} appears twice")));
                    }
                    pairs.push((key, value));
                }
                Ok(UniqueMap(pairs))
            }
        }
        deserializer.deserialize_map(Pairs(PhantomData))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: &str = r#""a":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}"#;

    /// Parses a header in front of `payload` bytes.
    fn parse(header: &str, payload: u64) -> Result<Shard> {
        Shard::parse("s", header.as_bytes(), 8 + header.len() as u64 + payload)
    }

    fn error(header: &str, payload: u64) -> String {
        parse(header, payload).unwrap_err().to_string()
    }

    #[test]
    fn offsets_past_4_gib_keep_their_value() {
        let big = 5 << 30;
        let header = format!(
            r#"{{"__metadata__":{{"format":"pt"}},"b":{{"dtype":"I64","shape":[1],"data_offsets":[{big},{}]}},"a":{{"dtype":"F8_E4M3","shape":[{big}],"data_offsets":[0,{big}]}}}}"#,
            big + 8
        );
        let shard = parse(&header, big + 8).unwrap();
        assert_eq!(shard.tensors[1].name, "b");
        assert_eq!(shard.tensors[1].offset, 5_368_709_120);
        assert_eq!(
            shard.file_offset(&shard.tensors[1]),
            8 + header.len() as u64 + 5_368_709_120
        );
    }

    #[test]
    fn damaged_headers_name_the_file_and_the_tensor() {
        let ok = format!("{{{A}}}");
        assert_eq!(parse(&ok, 12).unwrap().payload_bytes(), 12);
        // A truncated file, trailing bytes, a tensor named twice.
        assert!(error(&ok, 11).contains("s: a: bytes 0..12 leave the payload"));
        assert!(error(&ok, 13).contains("last 1 payload bytes"));
        assert!(error(&format!("{{{A},{A}}}"), 12).contains("a appears twice"));

        let b = |dtype: &str, shape: &str, range: &str| {
            format!(r#"{{{A},"b":{{"dtype":"{dtype}","shape":{shape},"data_offsets":{range}}}}}"#)
        };
        assert!(parse(&b("F32", "[1]", "[12,16]"), 16).is_ok());
        assert!(error(&b("F32", "[1]", "[10,14]"), 14).contains("b: offset 10 overlaps"));
        assert!(error(&b("F32", "[1]", "[16,20]"), 20).contains("b: offset 16 leaves a gap"));
        assert!(error(&b("F32", "[2]", "[12,16]"), 16).contains("do not match"));
        assert!(error(&b("F16", "[2]", "[12,16]"), 16).contains("unsupported dtype F16"));
        assert!(error(&b("F32", "[1]", "[16,12]"), 16).contains("leave the payload"));
        assert!(error(&b("F32", "[-1]", "[12,16]"), 16).contains("s: b: "));
        // 2^62 * 4 is 2^64, which wraps to zero without checked arithmetic.
        assert!(error(&b("F32", "[4611686018427387904]", "[12,12]"), 12).contains("do not match"));
        assert!(Shard::parse("s", b"{}", 9).is_err());
    }

    #[test]
    fn saved_tensors_reads_metadata_aliases_and_dtypes() {
        let dir = std::env::temp_dir().join(format!("rllm-st-alias-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ref.safetensors");

        let bf16_vals = [0x3f80u16, 0x4000u16]; // 1.0, 2.0
        let f32_vals = [1.5f32, -0.25f32];
        let i64_vals = [10i64, -7i64];
        let u8_vals = [0x38u8, 0x40u8, 0x42u8];

        let mut payload = Vec::new();
        let b0 = payload.len();
        for v in bf16_vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let b1 = payload.len();
        for v in f32_vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let b2 = payload.len();
        for v in i64_vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let b3 = payload.len();
        payload.extend_from_slice(&u8_vals);
        let b4 = payload.len();

        let header = serde_json::json!({
            "__metadata__": { "alias": "{\"dup\": \"w\"}" },
            "w": { "dtype": "BF16", "shape": [1, 2], "data_offsets": [b0, b1] },
            "f": { "dtype": "F32", "shape": [2], "data_offsets": [b1, b2] },
            "i": { "dtype": "I64", "shape": [2], "data_offsets": [b2, b3] },
            "u": { "dtype": "F8_E4M3", "shape": [3], "data_offsets": [b3, b4] }
        });
        let hbytes = serde_json::to_vec(&header).unwrap();
        let mut raw = (hbytes.len() as u64).to_le_bytes().to_vec();
        raw.extend_from_slice(&hbytes);
        raw.extend_from_slice(&payload);
        std::fs::write(&path, raw).unwrap();

        let mut st = SavedTensors::open(&path).unwrap();
        let (canonical, meta_w) = st.resolve("dup").unwrap();
        assert_eq!(canonical, "w");
        assert_eq!(meta_w.dtype, SavedDtype::Bf16);

        let (shape_w, got_w) = st.read_bf16("w").unwrap();
        let (shape_dup, got_dup) = st.read_bf16("dup").unwrap();
        assert_eq!(shape_w, vec![1, 2]);
        assert_eq!(shape_dup, vec![1, 2]);
        assert_eq!(got_w, bf16_vals);
        assert_eq!(got_dup, bf16_vals);

        let (shape_f, got_f) = st.read_f32("f").unwrap();
        assert_eq!(shape_f, vec![2]);
        assert_eq!(got_f, f32_vals);

        let (shape_i, got_i) = st.read_i64("i").unwrap();
        assert_eq!(shape_i, vec![2]);
        assert_eq!(got_i, i64_vals);

        let (meta_u, got_u) = st.read_raw("u").unwrap();
        assert_eq!(meta_u.dtype, SavedDtype::F8E4M3);
        assert_eq!(got_u, u8_vals);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
