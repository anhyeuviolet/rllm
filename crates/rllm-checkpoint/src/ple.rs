//! Read-only memory-mapped PLE table reader (`PleRowSource` Path A CPU implementation).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use crate::fp8::{bf16_to_f32, f32_to_bf16_rne, fp8_e4m3_to_f32};
use crate::manifest::Manifest;
use crate::qwen4::{PleTable, Role};
use crate::safetensors::Dtype;
use crate::{CheckpointError, Result, bail};

/// Platform read-only file mapping without extra external dependencies.
struct ReadOnlyMmap {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping: usize,
    _file: File,
}

// SAFETY: Mapping is immutable and read-only (`PROT_READ` / `FILE_MAP_READ`), and `_file`
// stays open for the lifetime of the view until `Drop`.
unsafe impl Send for ReadOnlyMmap {}
unsafe impl Sync for ReadOnlyMmap {}

impl ReadOnlyMmap {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).map_err(CheckpointError::io(path))?;
        let file_len = file.metadata().map_err(CheckpointError::io(path))?.len();
        let len = usize::try_from(file_len).map_err(|_| {
            CheckpointError::Invalid(format!("{}: file exceeds address space", path.display()))
        })?;
        if len == 0 {
            bail!("{}: cannot mmap empty file", path.display());
        }

        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            // SAFETY: Read-only shared mapping of an open file descriptor over `len` bytes.
            let ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr == libc::MAP_FAILED {
                return Err(CheckpointError::Io(
                    path.to_path_buf(),
                    std::io::Error::last_os_error(),
                ));
            }
            Ok(Self {
                ptr: ptr.cast::<u8>(),
                len,
                _file: file,
            })
        }

        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            const PAGE_READONLY: u32 = 0x02;
            const FILE_MAP_READ: u32 = 0x04;
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn CreateFileMappingW(
                    file: usize,
                    attrs: *const std::ffi::c_void,
                    protect: u32,
                    max_high: u32,
                    max_low: u32,
                    name: *const u16,
                ) -> usize;
                fn MapViewOfFile(
                    mapping: usize,
                    access: u32,
                    off_high: u32,
                    off_low: u32,
                    bytes: usize,
                ) -> *const std::ffi::c_void;
                fn CloseHandle(handle: usize) -> i32;
            }
            // SAFETY: Creating a read-only file mapping and mapping the entire file read-only.
            unsafe {
                let mapping = CreateFileMappingW(
                    file.as_raw_handle() as usize,
                    std::ptr::null(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                );
                if mapping == 0 {
                    return Err(CheckpointError::Io(
                        path.to_path_buf(),
                        std::io::Error::last_os_error(),
                    ));
                }
                let ptr = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, len);
                if ptr.is_null() {
                    let err = std::io::Error::last_os_error();
                    CloseHandle(mapping);
                    return Err(CheckpointError::Io(path.to_path_buf(), err));
                }
                Ok(Self {
                    ptr: ptr.cast::<u8>(),
                    len,
                    mapping,
                    _file: file,
                })
            }
        }
    }

    fn slice(&self, offset: u64, len: usize) -> Result<&[u8]> {
        let start = usize::try_from(offset)
            .map_err(|_| CheckpointError::Invalid("mmap offset overflows usize".into()))?;
        let end = start
            .checked_add(len)
            .ok_or_else(|| CheckpointError::Invalid("mmap slice overflows usize".into()))?;
        if end > self.len {
            bail!(
                "mmap slice {start}..{end} exceeds mapped length {}",
                self.len
            );
        }
        // SAFETY: `start..end` is validated within `[0, self.len]` of the immutable view.
        Ok(unsafe { std::slice::from_raw_parts(self.ptr.add(start), len) })
    }
}

impl Drop for ReadOnlyMmap {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: `ptr` and `len` come from a successful `libc::mmap`.
        unsafe {
            let _ = libc::munmap(self.ptr.cast_mut().cast(), self.len);
        }

        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn UnmapViewOfFile(base: *const std::ffi::c_void) -> i32;
                fn CloseHandle(handle: usize) -> i32;
            }
            // SAFETY: `ptr` and `mapping` were successfully opened in `ReadOnlyMmap::open`.
            unsafe {
                let _ = UnmapViewOfFile(self.ptr.cast());
                let _ = CloseHandle(self.mapping);
            }
        }
    }
}

/// Shared contract for PLE row lookup (Path A CPU mmap or Path B GPU 1 peer offload).
pub trait PleRowSource {
    fn table(&self) -> &PleTable;
    fn weight_scale_bf16(&self) -> u16;
    fn gather_raw_rows(&self, row_ids: &[u64], out_fp8: &mut [u8]) -> Result<()>;

    fn scale_raw_to_bf16(&self, raw_fp8: &[u8], out_bf16: &mut [u16]) {
        assert_eq!(raw_fp8.len(), out_bf16.len());
        let scale = bf16_to_f32(self.weight_scale_bf16());
        for (&fp8, dst) in raw_fp8.iter().zip(out_bf16.iter_mut()) {
            *dst = f32_to_bf16_rne(fp8_e4m3_to_f32(fp8) * scale);
        }
    }

    fn gather_scaled_bf16(&self, row_ids: &[u64], out_bf16: &mut [u16]) -> Result<()> {
        let row_bytes = self.table().row_bytes as usize;
        let mut raw = vec![0u8; row_ids.len() * row_bytes];
        self.gather_raw_rows(row_ids, &mut raw)?;
        self.scale_raw_to_bf16(&raw, out_bf16);
        Ok(())
    }
}

struct ShardSlice {
    map_idx: usize,
    file_offset: u64,
    bytes: u64,
}

#[cfg(unix)]
fn read_mem_available_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

#[cfg(unix)]
fn prewarm_ple_shards(maps: &[ReadOnlyMmap], shards: &[ShardSlice]) {
    use std::sync::atomic::{AtomicUsize, Ordering};

    if shards.is_empty() {
        return;
    }
    // SAFETY: sysconf(_SC_PAGESIZE) takes no pointers and returns the host page size.
    let raw_page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size = if raw_page > 0 {
        raw_page as usize
    } else {
        4096
    };
    let page_mask = page_size - 1;
    let mut regions: Vec<(usize, usize)> = Vec::with_capacity(shards.len());
    let mut total_bytes: u64 = 0;

    for slice in shards {
        let Some(map) = maps.get(slice.map_idx) else {
            continue;
        };
        let off = slice.file_offset as usize;
        let end = off.saturating_add(slice.bytes as usize).min(map.len);
        if end <= off {
            continue;
        }
        let aligned_start = off & !page_mask;
        let len = end - aligned_start;
        // SAFETY: `aligned_start..end` lies strictly inside `map.ptr..map.ptr + map.len`.
        let addr = unsafe { map.ptr.add(aligned_start) as usize };
        // SAFETY: `addr..addr + len` is page-aligned at start and within one mmap mapping.
        let _ = unsafe { libc::madvise(addr as *mut libc::c_void, len, libc::MADV_RANDOM) };
        regions.push((addr, len));
        total_bytes = total_bytes.saturating_add(slice.bytes);
    }

    if total_bytes < (64 << 20) {
        return;
    }
    let Some(avail_bytes) = read_mem_available_bytes() else {
        return;
    };
    if avail_bytes < total_bytes.saturating_add(4 << 30) {
        return;
    }

    const MADV_POPULATE_READ: libc::c_int = 22;
    let next = AtomicUsize::new(0);
    let workers = 8usize.min(regions.len());
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(addr, len)) = regions.get(idx) else {
                        break;
                    };
                    // SAFETY: `addr..addr + len` is a valid read-only mmap slice owned by `maps`.
                    let rc = unsafe {
                        libc::madvise(addr as *mut libc::c_void, len, MADV_POPULATE_READ)
                    };
                    if rc != 0 {
                        let ptr = addr as *const u8;
                        let mut off = 0usize;
                        while off < len {
                            // SAFETY: `off < len` is within the mapped read-only file extent.
                            let _ = unsafe { std::ptr::read_volatile(ptr.add(off)) };
                            off += page_size;
                        }
                    }
                    // SAFETY: restore random-access hint after PTE population.
                    let _ =
                        unsafe { libc::madvise(addr as *mut libc::c_void, len, libc::MADV_RANDOM) };
                }
            });
        }
    });
}

/// Read-only mmap-backed PLE embedding table across all 128 checkpoint shards.
pub struct MappedPleTable {
    table: PleTable,
    weight_scale_bf16: u16,
    maps: Vec<ReadOnlyMmap>,
    shards: Vec<ShardSlice>,
}

impl MappedPleTable {
    /// Opens read-only memory mappings for all `Role::PleTable` shards in `manifest`.
    pub fn open(checkpoint_dir: &Path, manifest: &Manifest) -> Result<Self> {
        let table = manifest.ple_table.clone();
        let row_bytes = usize::try_from(table.row_bytes)
            .map_err(|_| CheckpointError::Invalid("PLE row_bytes overflows usize".into()))?;
        let shard_bytes = table
            .rows_per_shard
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| CheckpointError::Invalid("PLE shard size overflow".into()))?;

        let scale_entry = manifest
            .tensors
            .iter()
            .find(|t| t.role == Role::PleTableScale)
            .ok_or_else(|| {
                CheckpointError::Invalid("manifest missing Role::PleTableScale".into())
            })?;
        if scale_entry.dtype != Dtype::Bf16 || scale_entry.bytes != 2 {
            bail!(
                "invalid PLE weight_scale: {:?} {} bytes",
                scale_entry.dtype,
                scale_entry.bytes
            );
        }
        let scale_path = checkpoint_dir.join(&scale_entry.file);
        let mut scale_file = File::open(&scale_path).map_err(CheckpointError::io(&scale_path))?;
        let mut scale_raw = [0u8; 2];
        scale_file
            .seek(SeekFrom::Start(scale_entry.file_offset))
            .and_then(|_| scale_file.read_exact(&mut scale_raw))
            .map_err(CheckpointError::io(&scale_path))?;
        let weight_scale_bf16 = u16::from_le_bytes(scale_raw);

        let prefix = format!("{}ngram_embedding.shard_", manifest.config.ple_prefix());
        let mut by_part: HashMap<u64, _> = HashMap::new();
        for entry in manifest.tensors.iter().filter(|t| t.role == Role::PleTable) {
            let Some(rest) = entry.name.strip_prefix(&prefix) else {
                bail!("unexpected PLE shard tensor name {}", entry.name);
            };
            let Some(part_str) = rest.strip_suffix(".weight") else {
                bail!("unexpected PLE shard tensor suffix {}", entry.name);
            };
            let part: u64 = part_str.parse().map_err(|_| {
                CheckpointError::Invalid(format!("invalid PLE shard index in {}", entry.name))
            })?;
            if entry.dtype != Dtype::F8E4M3 || entry.bytes != shard_bytes {
                bail!(
                    "{}: expected F8E4M3 {shard_bytes} B, got {:?} {} B",
                    entry.name,
                    entry.dtype,
                    entry.bytes
                );
            }
            if by_part.insert(part, entry).is_some() {
                bail!("duplicate PLE shard index {part}");
            }
        }

        let mut file_to_map: HashMap<String, usize> = HashMap::new();
        let mut maps = Vec::new();
        let mut shards = Vec::with_capacity(table.shards as usize);
        for part in 0..table.shards {
            let entry = by_part
                .get(&part)
                .ok_or_else(|| CheckpointError::Invalid(format!("missing PLE shard {part}")))?;
            let map_idx = if let Some(&idx) = file_to_map.get(&entry.file) {
                idx
            } else {
                let idx = maps.len();
                let map = ReadOnlyMmap::open(&checkpoint_dir.join(&entry.file))?;
                maps.push(map);
                file_to_map.insert(entry.file.clone(), idx);
                idx
            };
            let end = entry
                .file_offset
                .checked_add(entry.bytes)
                .ok_or_else(|| CheckpointError::Invalid("PLE shard file offset overflow".into()))?;
            if end > maps[map_idx].len as u64 {
                bail!(
                    "{}: {} bytes at {} exceed file length {}",
                    entry.file,
                    entry.bytes,
                    entry.file_offset,
                    maps[map_idx].len
                );
            }
            shards.push(ShardSlice {
                map_idx,
                file_offset: entry.file_offset,
                bytes: entry.bytes,
            });
        }

        #[cfg(unix)]
        prewarm_ple_shards(&maps, &shards);

        Ok(Self {
            table,
            weight_scale_bf16,
            maps,
            shards,
        })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn mapped_file_count(&self) -> usize {
        self.maps.len()
    }
}

impl PleRowSource for MappedPleTable {
    fn table(&self) -> &PleTable {
        &self.table
    }

    fn weight_scale_bf16(&self) -> u16 {
        self.weight_scale_bf16
    }

    fn gather_raw_rows(&self, row_ids: &[u64], out_fp8: &mut [u8]) -> Result<()> {
        let row_bytes = self.table.row_bytes as usize;
        let expected_len = row_ids
            .len()
            .checked_mul(row_bytes)
            .ok_or_else(|| CheckpointError::Invalid("PLE output buffer overflow".into()))?;
        if out_fp8.len() != expected_len {
            bail!(
                "PLE output length {} does not match {} rows x {row_bytes} B",
                out_fp8.len(),
                row_ids.len()
            );
        }
        let gather_slice = |ids: &[u64], dst_buf: &mut [u8]| -> Result<()> {
            for (&row_id, dst) in ids.iter().zip(dst_buf.chunks_exact_mut(row_bytes)) {
                let Some((shard_idx, local_row)) = self.table.locate(row_id) else {
                    bail!(
                        "PLE row ID {row_id} is out of bounds or in padding (used_rows={})",
                        self.table.used_rows
                    );
                };
                let slice = &self.shards[shard_idx as usize];
                let byte_off = local_row * (row_bytes as u64);
                debug_assert!(byte_off + (row_bytes as u64) <= slice.bytes);
                let src =
                    self.maps[slice.map_idx].slice(slice.file_offset + byte_off, row_bytes)?;
                dst.copy_from_slice(src);
            }
            Ok(())
        };
        if row_ids.len() >= 4096 {
            let chunk_rows = row_ids.len().div_ceil(8);
            std::thread::scope(|s| -> Result<()> {
                let handles: Vec<_> = row_ids
                    .chunks(chunk_rows)
                    .zip(out_fp8.chunks_mut(chunk_rows * row_bytes))
                    .map(|(ids, dst)| s.spawn(move || gather_slice(ids, dst)))
                    .collect();
                for h in handles {
                    h.join().map_err(|_| {
                        CheckpointError::Invalid("PLE gather thread panicked".into())
                    })??;
                }
                Ok(())
            })?;
        } else {
            gather_slice(row_ids, out_fp8)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::Identity;
    use crate::qwen4::Config;
    use crate::safetensors::tensor_bytes;
    use serde_json::{Value, json};
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let path = std::env::temp_dir().join(format!(
                "rllm-ple-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_fixture() -> (TempDir, Manifest) {
        let cfg_json = json!({
            "model_type": "qwen4_moe",
            "tie_word_embeddings": false,
            "text_config": {
                "vocab_size": 64, "hidden_size": 128, "num_hidden_layers": 2,
                "layer_types": ["linear_attention", "full_attention"],
                "max_position_embeddings": 4096, "hc_count": 2, "hc_lowrank": 8, "head_dim": 16,
                "num_attention_heads": 4, "num_key_value_heads": 2,
                "rope_parameters": {"partial_rotary_factor": 0.25},
                "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 8,
                "indexer_compress_ratio": 4, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8,
                "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_value_head_dim": 8,
                "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 128,
                "shared_expert_intermediate_size": 32, "ple_layer_ids": [2], "ple_embed_dim": 64,
                "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 2,
                "make_ngram_vocab_size_divisible_by": 8, "split_ngram_parts": 4
            },
            "quantization_config": {
                "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]
            }
        });
        let parsed = Config::parse(cfg_json.to_string().as_bytes()).unwrap();
        let ple_prefix = "model.language_model.layers.1.ple.ple_embedding.";
        let row_bytes = 16usize;
        let rows_per_shard = 10u64;

        let dir = TempDir::new();
        let mut weight_map = BTreeMap::new();
        let mut total = 0usize;
        type ShardTensor = (String, String, Vec<u64>, Vec<u8>);
        let mut per_shard: [Vec<ShardTensor>; 3] = [vec![], vec![], vec![]];

        for (i, t) in parsed.text_tensors(rows_per_shard).into_iter().enumerate() {
            let dtype = serde_json::to_value(t.dtype).unwrap();
            let bytes = tensor_bytes(t.dtype, &t.shape).unwrap() as usize;
            let words = |v: &[i64]| v.iter().flat_map(|w| w.to_le_bytes()).collect();
            let content = match t.name.strip_prefix(ple_prefix) {
                Some("layer_multipliers") => words(&[3, 5, 7]),
                Some("ngram_heads_vocab_sizes") => words(&[5, 7, 11, 13]),
                Some("ngram_heads_offsets") => words(&[0, 5, 12, 23]),
                Some("ngram_embedding.weight_scale") => 0x4000u16.to_le_bytes().to_vec(), // 2.0 in BF16
                Some(rest) if rest.starts_with("ngram_embedding.shard_") => {
                    let part: usize = rest
                        .strip_prefix("ngram_embedding.shard_")
                        .unwrap()
                        .strip_suffix(".weight")
                        .unwrap()
                        .parse()
                        .unwrap();
                    let mut buf = vec![0u8; bytes];
                    for r in 0..rows_per_shard as usize {
                        let global_row = part * rows_per_shard as usize + r;
                        // Encode unique FP8 E4M3 values (0x38 = 1.0, 0x40 = 2.0, etc.) + row ID bytes.
                        let row_slice = &mut buf[r * row_bytes..(r + 1) * row_bytes];
                        row_slice[0] = 0x38; // 1.0f32
                        row_slice[1] = 0x40; // 2.0f32
                        row_slice[2..10].copy_from_slice(&(global_row as u64).to_le_bytes());
                    }
                    buf
                }
                _ => vec![0u8; bytes],
            };
            per_shard[i % 3].push((t.name, dtype.as_str().unwrap().to_owned(), t.shape, content));
        }
        for (s_idx, items) in per_shard.into_iter().enumerate() {
            let file = format!("model-{s_idx}.safetensors");
            let mut header: BTreeMap<String, Value> = BTreeMap::new();
            let mut payload = Vec::new();
            for (name, dtype, shape, content) in items {
                let begin = payload.len();
                payload.extend_from_slice(&content);
                header.insert(
                    name.clone(),
                    json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, payload.len()]}),
                );
                weight_map.insert(name, file.clone());
            }
            total += payload.len();
            let header_bytes = serde_json::to_vec(&header).unwrap();
            let mut raw = (header_bytes.len() as u64).to_le_bytes().to_vec();
            raw.extend(header_bytes);
            raw.extend(payload);
            fs::write(dir.0.join(file), raw).unwrap();
        }
        let index = json!({"metadata": {"total_size": total}, "weight_map": weight_map});
        fs::write(
            dir.0.join("model.safetensors.index.json"),
            index.to_string(),
        )
        .unwrap();
        fs::write(dir.0.join("config.json"), cfg_json.to_string()).unwrap();
        let (_, manifest) = Manifest::read(&dir.0, Identity::default()).unwrap();
        (dir, manifest)
    }

    #[test]
    fn mmap_ple_reads_across_shards_rejects_padding_and_detects_swapped_rows() {
        let (dir, manifest) = write_fixture();
        let ple = MappedPleTable::open(&dir.0, &manifest).unwrap();
        assert_eq!(ple.shard_count(), 4);
        assert_eq!(ple.mapped_file_count(), 3);
        assert_eq!(ple.weight_scale_bf16(), 0x4000);

        // Row 0, last row of shard 0 (9), first row of shard 1 (10), duplicate 9, last used row (35).
        let ids = [0u64, 9, 10, 9, 35];
        let mut raw = vec![0u8; ids.len() * 16];
        ple.gather_raw_rows(&ids, &mut raw).unwrap();
        for (&id, row) in ids.iter().zip(raw.as_chunks::<16>().0) {
            assert_eq!(row[0], 0x38);
            assert_eq!(row[1], 0x40);
            assert_eq!(u64::from_le_bytes(row[2..10].try_into().unwrap()), id);
        }

        // Swapping two distinct row IDs produces a different output (proves row-order sensitivity).
        let mut swapped = vec![0u8; ids.len() * 16];
        ple.gather_raw_rows(&[0u64, 10, 9, 9, 35], &mut swapped)
            .unwrap();
        assert_ne!(raw, swapped);

        // Scale to BF16: 1.0 * 2.0 = 2.0 (0x4000), 2.0 * 2.0 = 4.0 (0x4080).
        let mut bf16 = vec![0u16; ids.len() * 16];
        ple.gather_scaled_bf16(&ids, &mut bf16).unwrap();
        assert_eq!(bf16[0], 0x4000);
        assert_eq!(bf16[1], 0x4080);

        // Padding rows 36..=39 must be rejected.
        for bad in [36u64, 39, 40, u64::MAX] {
            let mut one = vec![0u8; 16];
            assert!(ple.gather_raw_rows(&[bad], &mut one).is_err(), "row {bad}");
        }
    }
}
