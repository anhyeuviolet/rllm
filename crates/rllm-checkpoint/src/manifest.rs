//! Joins index, shard headers and config into one checked list: every byte of every shard has
//! a tensor, and every tensor has a role or a reason to be left out.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::qwen4::{Config, Expected, PleTable, Role};
use crate::safetensors::{Dtype, Shard, Tensor, UniqueMap};
use crate::{CheckpointError, Result, bail};

pub const SCHEMA: u32 = 1;
const INDEX: &str = "model.safetensors.index.json";
const CONFIG: &str = "config.json";

/// One tensor as stored. `offset` is relative to the payload, `file_offset` to the file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Entry {
    pub name: String,
    pub role: Role,
    pub layer: Option<usize>,
    pub expert: Option<u64>,
    pub dtype: Dtype,
    pub shape: Vec<u64>,
    pub file: String,
    pub offset: u64,
    pub file_offset: u64,
    pub bytes: u64,
    /// The tensor this one is multiplied by after decoding FP8.
    pub scale: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileRecord {
    pub file: String,
    pub bytes: u64,
    /// Zero for files that are not shards.
    pub payload_start: u64,
    pub tensors: usize,
    /// From the source lock. The shards' content was compared with it only if
    /// [`Manifest::shards_hashed`] says so.
    pub sha256: Option<String>,
    pub revision: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Total {
    pub tensors: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub schema: u32,
    /// Public repository the files were matched to, when a source lock was given.
    pub repo: Option<String>,
    pub shards_hashed: bool,
    pub files: Vec<FileRecord>,
    /// The part of `config.json` that the roles, shapes and placement depend on.
    pub config: Config,
    pub ple_table: PleTable,
    pub totals: BTreeMap<Role, Total>,
    /// The text model in forward order, then vision and MTP in file order.
    pub tensors: Vec<Entry>,
}

/// Published identity of the files, written by `tools/target/ref/source_lock.py`.
#[derive(Debug, Deserialize)]
struct SourceLock {
    repo: String,
    files: BTreeMap<String, LockedFile>,
}

#[derive(Debug, Deserialize)]
struct LockedFile {
    size: u64,
    sha256: String,
    revision: String,
}

#[derive(Deserialize)]
struct Index {
    metadata: IndexMetadata,
    weight_map: UniqueMap<String>,
}

#[derive(Deserialize)]
struct IndexMetadata {
    total_size: u64,
}

/// What to check beyond the headers.
#[derive(Debug, Default, Clone, Copy)]
pub struct Identity<'a> {
    pub source_lock: Option<&'a Path>,
    /// Read every shard in full and compare its hash. Needs a source lock.
    pub hash_shards: bool,
}

impl Manifest {
    /// Reads the checkpoint in `dir`. Weights are not read, apart from the three small
    /// integer tensors that define the PLE hash, unless hashing was asked for.
    pub fn read(dir: &Path, identity: Identity) -> Result<(Config, Self)> {
        let config = Config::parse(&read(&dir.join(CONFIG))?)?;
        let index: Index = serde_json::from_slice(&read(&dir.join(INDEX))?)
            .map_err(|err| CheckpointError::Invalid(format!("{INDEX}: {err}")))?;
        let shards = read_shards(dir, &index)?;

        let mut stored: HashMap<&str, (&Shard, &Tensor)> = HashMap::new();
        for shard in &shards {
            for tensor in &shard.tensors {
                if let Some((other, _)) = stored.insert(&tensor.name, (shard, tensor)) {
                    bail!(
                        "{} is in both {} and {}",
                        tensor.name,
                        other.file,
                        shard.file
                    );
                }
            }
        }
        for (name, file) in &index.weight_map.0 {
            match stored.get(name.as_str()) {
                Some((shard, _)) if shard.file == *file => {}
                Some((shard, _)) => {
                    bail!("{INDEX} places {name} in {file}, it is in {}", shard.file)
                }
                None => bail!("{INDEX} lists {name} in {file}, no shard has it"),
            }
        }
        if stored.len() != index.weight_map.0.len() {
            let listed: std::collections::HashSet<_> = index
                .weight_map
                .0
                .iter()
                .map(|(name, _)| name.as_str())
                .collect();
            let extra = stored.keys().filter(|n| !listed.contains(*n)).min();
            bail!(
                "{INDEX} does not list {}",
                extra.expect("more tensors than names")
            );
        }
        let payload: u64 = shards.iter().map(Shard::payload_bytes).sum();
        if payload != index.metadata.total_size {
            bail!(
                "{INDEX} counts {} bytes, the shards hold {payload}",
                index.metadata.total_size
            );
        }

        let ple_table = read_ple_table(dir, &config, &stored)?;
        let mut tensors = Vec::with_capacity(stored.len());
        for expected in config.text_tensors(ple_table.rows_per_shard) {
            let Some((shard, tensor)) = stored.remove(expected.name.as_str()) else {
                bail!("{} is missing from the checkpoint", expected.name);
            };
            if (tensor.dtype, &tensor.shape) != (expected.dtype, &expected.shape) {
                bail!(
                    "{}: {}: {:?} {:?}, the config calls for {:?} {:?}",
                    shard.file,
                    tensor.name,
                    tensor.dtype,
                    tensor.shape,
                    expected.dtype,
                    expected.shape
                );
            }
            tensors.push(entry(shard, tensor, expected));
        }
        // What is left must belong to a part that a text-only run skips.
        for shard in &shards {
            for tensor in &shard.tensors {
                if !stored.contains_key(tensor.name.as_str()) {
                    continue;
                }
                let Some(role) = Role::excluded(&tensor.name) else {
                    bail!("{}: {} has no known role", shard.file, tensor.name);
                };
                let expected = Expected {
                    name: tensor.name.clone(),
                    dtype: tensor.dtype,
                    shape: tensor.shape.clone(),
                    role,
                    layer: None,
                    expert: None,
                };
                tensors.push(entry(shard, tensor, expected));
            }
        }
        let mut totals = BTreeMap::<Role, Total>::new();
        for t in &tensors {
            let total = totals.entry(t.role).or_default();
            total.tensors += 1;
            total.bytes += t.bytes;
        }
        debug_assert_eq!(totals.values().map(|t| t.bytes).sum::<u64>(), payload);

        let mut manifest = Self {
            schema: SCHEMA,
            repo: None,
            shards_hashed: false,
            files: shards
                .iter()
                .map(|s| FileRecord {
                    file: s.file.clone(),
                    bytes: s.file_bytes,
                    payload_start: s.payload_start,
                    tensors: s.tensors.len(),
                    sha256: None,
                    revision: None,
                })
                .collect(),
            config: config.clone(),
            ple_table,
            totals,
            tensors,
        };
        manifest.identify(dir, identity)?;
        Ok((config, manifest))
    }

    /// Compares the files with the source lock. Small files are always hashed.
    fn identify(&mut self, dir: &Path, identity: Identity) -> Result<()> {
        let Some(path) = identity.source_lock else {
            if identity.hash_shards {
                bail!("hashing the shards needs a source lock to compare with");
            }
            return Ok(());
        };
        let lock: SourceLock = serde_json::from_slice(&read(path)?)
            .map_err(|err| CheckpointError::Invalid(format!("{}: {err}", path.display())))?;
        let mut files = Vec::new();
        for (file, locked) in &lock.files {
            let local = dir.join(file);
            let bytes = fs::metadata(&local)
                .map_err(CheckpointError::io(&local))?
                .len();
            if bytes != locked.size {
                bail!(
                    "{file}: {bytes} bytes, the source lock says {}",
                    locked.size
                );
            }
            let shard = self.files.iter().find(|f| f.file == *file);
            if (shard.is_none() || identity.hash_shards) && sha256(&local)? != locked.sha256 {
                bail!("{file}: the content differs from the source lock");
            }
            files.push(FileRecord {
                file: file.clone(),
                bytes,
                payload_start: shard.map_or(0, |s| s.payload_start),
                tensors: shard.map_or(0, |s| s.tensors),
                sha256: Some(locked.sha256.clone()),
                revision: Some(locked.revision.clone()),
            });
        }
        let shards = self.files.iter().map(|f| f.file.as_str());
        for needed in shards.chain([CONFIG, INDEX]) {
            if !lock.files.contains_key(needed) {
                bail!("{needed} is not in the source lock");
            }
        }
        self.files = files;
        self.repo = Some(lock.repo);
        self.shards_hashed = identity.hash_shards;
        Ok(())
    }

    /// The hash of the names and hashes of all files: the same for two manifests of one checkpoint,
    /// also when different versions of this program wrote them. Every file of the source lock counts,
    /// the README too. None if a shard was not hashed.
    pub fn content_sha256(&self) -> Option<String> {
        if !self.shards_hashed {
            return None;
        }
        let mut all = Sha256::new();
        for file in &self.files {
            all.update(format!("{}  {}\n", file.sha256.as_ref()?, file.file));
        }
        Some(format!("{:x}", all.finalize()))
    }

    /// Tensors that a text-only run needs, in forward order.
    pub fn text(&self) -> impl Iterator<Item = &Entry> {
        self.tensors.iter().filter(|t| t.role.text_only())
    }

    /// The tensors of the MTP layer, in the order of [`Config::mtp_tensors`]. A checkpoint may
    /// lack them or hold others: nothing but this call minds.
    pub fn mtp(&self) -> Result<Vec<&Entry>> {
        let mut stored: HashMap<&str, &Entry> = self
            .tensors
            .iter()
            .filter(|t| t.role == Role::Mtp)
            .map(|t| (t.name.as_str(), t))
            .collect();
        if stored.is_empty() {
            bail!("the checkpoint has no MTP layer: it holds no mtp.* tensor");
        }
        let mut found = Vec::with_capacity(stored.len());
        for want in self.config.mtp_tensors() {
            let Some(t) = stored.remove(want.name.as_str()) else {
                bail!("{} is missing from the checkpoint", want.name);
            };
            if (t.dtype, &t.shape) != (want.dtype, &want.shape) {
                bail!(
                    "{}: {}: {:?} {:?}, the config calls for {:?} {:?}",
                    t.file,
                    t.name,
                    t.dtype,
                    t.shape,
                    want.dtype,
                    want.shape
                );
            }
            found.push(t);
        }
        if let Some(name) = stored.keys().min() {
            bail!("{name} has no known role in the MTP layer");
        }
        Ok(found)
    }
}

fn entry(shard: &Shard, tensor: &Tensor, expected: Expected) -> Entry {
    let scale = match expected.role {
        Role::Expert => Some(format!("{}_scale_inv", expected.name)),
        Role::PleTable => expected
            .name
            .rsplit_once("shard_")
            .map(|(table, _)| format!("{table}weight_scale")),
        _ => None,
    };
    Entry {
        name: expected.name,
        role: expected.role,
        layer: expected.layer,
        expert: expected.expert,
        dtype: expected.dtype,
        shape: expected.shape,
        file: shard.file.clone(),
        offset: tensor.offset,
        file_offset: shard.file_offset(tensor),
        bytes: tensor.bytes,
        scale,
    }
}

/// Reads the header of every shard. The index and the directory must name the same files.
fn read_shards(dir: &Path, index: &Index) -> Result<Vec<Shard>> {
    let mut listed: Vec<&str> = index.weight_map.0.iter().map(|(_, f)| f.as_str()).collect();
    listed.sort_unstable();
    listed.dedup();
    let mut present = Vec::new();
    for item in fs::read_dir(dir).map_err(CheckpointError::io(dir))? {
        let name = item.map_err(CheckpointError::io(dir))?.file_name();
        let name = name.to_string_lossy().into_owned();
        if name.ends_with(".safetensors") {
            present.push(name);
        }
    }
    present.sort_unstable();
    if let Some(missing) = listed.iter().find(|f| !present.iter().any(|p| p == *f)) {
        bail!("{INDEX} names {missing}, which is not in the checkpoint");
    }
    if let Some(extra) = present.iter().find(|p| !listed.contains(&p.as_str())) {
        bail!("{extra} is not named by {INDEX}");
    }
    present
        .iter()
        .map(|file| Shard::read(&dir.join(file), file))
        .collect()
}

fn read_ple_table(
    dir: &Path,
    config: &Config,
    stored: &HashMap<&str, (&Shard, &Tensor)>,
) -> Result<PleTable> {
    let read = |name: &str| -> Result<Vec<i64>> {
        let name = format!("{}{name}", config.ple_prefix());
        let Some((shard, tensor)) = stored.get(name.as_str()) else {
            bail!("{name} is missing from the checkpoint");
        };
        // A few heads at most. A large size here means a wrong file, not a longer read.
        if tensor.dtype != Dtype::I64 || tensor.shape.len() != 1 || tensor.bytes > 4096 {
            bail!(
                "{name}: {:?} {:?} is not a short I64 vector",
                tensor.dtype,
                tensor.shape
            );
        }
        let path = dir.join(&shard.file);
        let mut file = File::open(&path).map_err(CheckpointError::io(&path))?;
        let mut bytes = vec![0; tensor.bytes as usize];
        file.seek(SeekFrom::Start(shard.file_offset(tensor)))
            .and_then(|_| file.read_exact(&mut bytes))
            .map_err(CheckpointError::io(&path))?;
        let (words, _) = bytes.as_chunks::<8>();
        Ok(words.iter().map(|w| i64::from_le_bytes(*w)).collect())
    };
    PleTable::new(
        &config.text_config,
        read("layer_multipliers")?,
        &read("ngram_heads_vocab_sizes")?,
        &read("ngram_heads_offsets")?,
    )
}

fn read(path: &Path) -> Result<Vec<u8>> {
    fs::read(path).map_err(CheckpointError::io(path))
}

/// Hash of a file, read as a stream.
pub fn sha256(path: &Path) -> Result<String> {
    let mut file = File::open(path).map_err(CheckpointError::io(path))?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0; 8 << 20];
    loop {
        match file.read(&mut buffer).map_err(CheckpointError::io(path))? {
            0 => return Ok(hex(&hasher.finalize())),
            n => hasher.update(&buffer[..n]),
        }
    }
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// Path of a manifest product that must not exist yet.
pub(crate) fn fresh(dir: &Path, name: &str) -> Result<PathBuf> {
    let path = dir.join(name);
    if path.exists() {
        bail!(
            "{} exists already. Give every run its own directory.",
            path.display()
        );
    }
    Ok(path)
}
