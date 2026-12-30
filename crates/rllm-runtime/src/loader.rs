//! Placement A weight loader, readback hash verifier, and Path A PLE staging.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg, sys};
use rllm_checkpoint::manifest::Manifest;
use rllm_checkpoint::ngram::NgramHistory;
use rllm_checkpoint::placement::{Copy as PlanCopy, Layout, Limits, Placement, plan};
use rllm_checkpoint::ple::{MappedPleTable, PleRowSource};
use rllm_checkpoint::qwen4::Role;
use rllm_cuda::{CudaPoolBackend, check_ptr_reachable, compile_cuda_source};
use rllm_pool::{
    MockPoolBackend, PageSize, PagedPoolAllocator, PoolBackend, PoolError, ResidencyFlags,
    ShardingStrategy, TierDescriptor, TierId, TierSlabHandle, TopologyProfile, VirtualTensor,
};
use sha2::{Digest, Sha256};

use crate::kernels::RUNTIME_CUDA_SRC;
use crate::{Result, RuntimeError};

/// Physical transfer abstraction allowing full loader & fault-injection testing on CPU (`MockLoadBackend`)
/// as well as real CUDA VRAM + UVA pinned staging (`CudaLoadBackend`).
pub trait LoadBackend: PoolBackend {
    fn write_staging(&mut self, staging_ptr: u64, offset: u64, data: &[u8]) -> Result<()>;
    fn copy_staged_to_device(
        &mut self,
        dst_ptr: u64,
        staging_ptr: u64,
        staging_offset: u64,
        bytes: u64,
    ) -> Result<()>;
    fn sync_stream(&mut self) -> Result<()>;
    fn read_device_bytes(&mut self, src_ptr: u64, out: &mut [u8]) -> Result<()>;

    fn scale_ple_to_device(
        &mut self,
        staged_fp8_ptr: u64,
        dst_bf16_ptr: u64,
        weight_scale_bf16: u16,
        elems: usize,
        ple: &MappedPleTable,
        row_ids: &[u64],
    ) -> Result<()>;
}

/// CPU-only deterministic backing store for `MockLoadBackend` unit & fault tests.
#[derive(Default)]
pub struct MockLoadBackend {
    mock: MockPoolBackend,
    slabs: HashMap<u64, Vec<u8>>,
    pub fail_copy_after_calls: Option<usize>,
    pub corrupt_readback_at_byte: Option<usize>,
    pub reject_dst_ptr: Option<u64>,
    copy_calls: usize,
    read_calls: usize,
}

impl MockLoadBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn active_slab_count(&self) -> usize {
        self.mock.active_slab_count()
    }

    fn locate_mut(&mut self, ptr: u64, len: usize) -> std::result::Result<&mut [u8], PoolError> {
        for (&base, buf) in &mut self.slabs {
            if let Some(off) = ptr.checked_sub(base) {
                let off =
                    usize::try_from(off).map_err(|_| PoolError::BackendFailure("offset".into()))?;
                if off.checked_add(len).is_some_and(|end| end <= buf.len()) {
                    return Ok(&mut buf[off..off + len]);
                }
            }
        }
        Err(PoolError::BackendFailure(format!(
            "unmapped mock pointer {ptr:#x} ({len} B)"
        )))
    }

    fn locate(&self, ptr: u64, len: usize) -> std::result::Result<&[u8], PoolError> {
        for (&base, buf) in &self.slabs {
            if let Some(off) = ptr.checked_sub(base) {
                let off =
                    usize::try_from(off).map_err(|_| PoolError::BackendFailure("offset".into()))?;
                if off.checked_add(len).is_some_and(|end| end <= buf.len()) {
                    return Ok(&buf[off..off + len]);
                }
            }
        }
        Err(PoolError::BackendFailure(format!(
            "unmapped mock pointer {ptr:#x} ({len} B)"
        )))
    }
}

impl PoolBackend for MockLoadBackend {
    fn allocate_tier_slab(
        &mut self,
        tier: &TierDescriptor,
        slab_bytes: u64,
    ) -> std::result::Result<TierSlabHandle, PoolError> {
        let slab = self.mock.allocate_tier_slab(tier, slab_bytes)?;
        let len = usize::try_from(slab_bytes)
            .map_err(|_| PoolError::BackendFailure("mock slab overflows usize".into()))?;
        self.slabs.insert(slab.base_device_ptr, vec![0u8; len]);
        Ok(slab)
    }

    fn free_tier_slab(&mut self, slab: TierSlabHandle) -> std::result::Result<(), PoolError> {
        self.slabs.remove(&slab.base_device_ptr);
        self.mock.free_tier_slab(slab)
    }
}

impl LoadBackend for MockLoadBackend {
    fn write_staging(&mut self, staging_ptr: u64, offset: u64, data: &[u8]) -> Result<()> {
        let dst = self.locate_mut(staging_ptr + offset, data.len())?;
        dst.copy_from_slice(data);
        Ok(())
    }

    fn copy_staged_to_device(
        &mut self,
        dst_ptr: u64,
        staging_ptr: u64,
        staging_offset: u64,
        bytes: u64,
    ) -> Result<()> {
        self.copy_calls += 1;
        if let Some(limit) = self.fail_copy_after_calls
            && self.copy_calls > limit
        {
            return Err(RuntimeError::Invalid("injected copy failure".into()));
        }
        if self.reject_dst_ptr == Some(dst_ptr) {
            return Err(RuntimeError::Cuda(
                rllm_cuda::CudaError::UnreachablePointer(format!(
                    "injected unreachable pointer {dst_ptr:#x}"
                )),
            ));
        }
        let len = bytes as usize;
        let src = self.locate(staging_ptr + staging_offset, len)?.to_vec();
        let dst = self.locate_mut(dst_ptr, len)?;
        dst.copy_from_slice(&src);
        Ok(())
    }

    fn sync_stream(&mut self) -> Result<()> {
        Ok(())
    }

    fn read_device_bytes(&mut self, src_ptr: u64, out: &mut [u8]) -> Result<()> {
        self.read_calls += 1;
        let src = self.locate(src_ptr, out.len())?;
        out.copy_from_slice(src);
        if self.read_calls == 1
            && let Some(idx) = self.corrupt_readback_at_byte
            && idx < out.len()
        {
            out[idx] ^= 0x5A;
        }
        Ok(())
    }

    fn scale_ple_to_device(
        &mut self,
        staged_fp8_ptr: u64,
        dst_bf16_ptr: u64,
        _weight_scale_bf16: u16,
        elems: usize,
        ple: &MappedPleTable,
        row_ids: &[u64],
    ) -> Result<()> {
        let raw = self.locate(staged_fp8_ptr, elems)?.to_vec();
        let mut expected = vec![0u16; elems];
        ple.scale_raw_to_bf16(&raw, &mut expected);
        let mut direct = vec![0u16; elems];
        ple.gather_scaled_bf16(row_ids, &mut direct)?;
        if expected != direct {
            return Err(RuntimeError::Verification(
                "PLE staged bytes mismatch".into(),
            ));
        }
        let dst = self.locate_mut(dst_bf16_ptr, elems * 2)?;
        for (chunk, word) in dst.as_chunks_mut::<2>().0.iter_mut().zip(expected) {
            *chunk = word.to_le_bytes();
        }
        Ok(())
    }
}

/// Real CUDA Driver + NVRTC backend for Placement A loading and PLE GPU scaling.
pub struct CudaLoadBackend {
    pool: CudaPoolBackend,
    primary: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    ple_kernel: CudaFunction,
}

impl CudaLoadBackend {
    pub fn new(primary: Arc<CudaContext>) -> Result<Self> {
        let ordinal = primary.ordinal();
        let info = rllm_cuda::GpuDeviceInfo::probe(&primary, ordinal)?;
        let ptx = compile_cuda_source(RUNTIME_CUDA_SRC, info.compute_capability)?;
        let module = primary.load_module(ptx)?;
        let ple_kernel = module.load_function("ple_fp8_scale_to_bf16")?;
        rllm_cuda::context::bind(&primary)?;
        let stream = primary.new_stream()?;
        let pool = CudaPoolBackend::new(ordinal, HashMap::from([(ordinal, primary.clone())]))?;
        Ok(Self {
            pool,
            primary,
            stream,
            ple_kernel,
        })
    }

    pub fn primary(&self) -> &Arc<CudaContext> {
        &self.primary
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }
}

impl PoolBackend for CudaLoadBackend {
    fn allocate_tier_slab(
        &mut self,
        tier: &TierDescriptor,
        slab_bytes: u64,
    ) -> std::result::Result<TierSlabHandle, PoolError> {
        self.pool.allocate_tier_slab(tier, slab_bytes)
    }

    fn resolve_device_ptr(
        &self,
        slab: &TierSlabHandle,
        offset_bytes: u64,
    ) -> std::result::Result<u64, PoolError> {
        self.pool.resolve_device_ptr(slab, offset_bytes)
    }

    fn free_tier_slab(&mut self, slab: TierSlabHandle) -> std::result::Result<(), PoolError> {
        self.pool.free_tier_slab(slab)
    }
}

impl LoadBackend for CudaLoadBackend {
    fn write_staging(&mut self, staging_ptr: u64, offset: u64, data: &[u8]) -> Result<()> {
        let ptr = staging_ptr
            .checked_add(offset)
            .ok_or_else(|| RuntimeError::Invalid("staging pointer overflow".into()))?;
        check_ptr_reachable(&self.primary, ptr, data.len() as u64)?;
        // SAFETY: `check_ptr_reachable` verified `[ptr, ptr + data.len())` is inside a live
        // host-pinned UVA allocation, and the caller synchronized the stream before reusing staging.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());
        }
        Ok(())
    }

    fn copy_staged_to_device(
        &mut self,
        dst_ptr: u64,
        staging_ptr: u64,
        staging_offset: u64,
        bytes: u64,
    ) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let src_ptr = staging_ptr
            .checked_add(staging_offset)
            .ok_or_else(|| RuntimeError::Invalid("staging pointer overflow".into()))?;
        check_ptr_reachable(&self.primary, src_ptr, bytes)?;
        check_ptr_reachable(&self.primary, dst_ptr, bytes)?;
        let len = usize::try_from(bytes)
            .map_err(|_| RuntimeError::Invalid("copy size exceeds usize".into()))?;
        // SAFETY: both pointers were verified reachable from `self.primary` for `len` bytes.
        unsafe {
            sys::cuMemcpyAsync(dst_ptr, src_ptr, len, self.stream.cu_stream()).result()?;
        }
        Ok(())
    }

    fn sync_stream(&mut self) -> Result<()> {
        rllm_cuda::context::bind(&self.primary)?;
        self.stream.synchronize()?;
        Ok(())
    }

    fn read_device_bytes(&mut self, src_ptr: u64, out: &mut [u8]) -> Result<()> {
        if out.is_empty() {
            return Ok(());
        }
        check_ptr_reachable(&self.primary, src_ptr, out.len() as u64)?;
        self.stream.synchronize()?;
        // SAFETY: `src_ptr` was validated reachable for `out.len()` bytes.
        unsafe {
            sys::cuMemcpy(out.as_mut_ptr() as u64, src_ptr, out.len()).result()?;
        }
        Ok(())
    }

    fn scale_ple_to_device(
        &mut self,
        staged_fp8_ptr: u64,
        dst_bf16_ptr: u64,
        weight_scale_bf16: u16,
        elems: usize,
        _ple: &MappedPleTable,
        _row_ids: &[u64],
    ) -> Result<()> {
        if elems == 0 {
            return Ok(());
        }
        check_ptr_reachable(&self.primary, staged_fp8_ptr, elems as u64)?;
        check_ptr_reachable(&self.primary, dst_bf16_ptr, (elems * 2) as u64)?;
        let count = elems as u64;
        let blocks = (elems.div_ceil(256)).min(4096) as u32;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = self.stream.launch_builder(&self.ple_kernel);
        launch
            .arg(&staged_fp8_ptr)
            .arg(&dst_bf16_ptr)
            .arg(&weight_scale_bf16)
            .arg(&count);
        // SAFETY: `staged_fp8_ptr` holds `elems` u8s and `dst_bf16_ptr` holds `elems` u16s.
        unsafe { launch.launch(cfg)? };
        Ok(())
    }
}

/// Options controlling Placement A loading and verification.
#[derive(Debug, Clone, Copy)]
pub struct LoadOptions {
    pub verify_readback_hashes: bool,
    /// Optional cap on layers loaded (still allocates the full planned regions when using a plan,
    /// or subsets copies by layer prefix). `None` loads all copies.
    pub max_layers: Option<usize>,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            verify_readback_hashes: true,
            max_layers: None,
        }
    }
}

/// Statistics returned by [`load_placement_a`].
#[derive(Debug, Clone)]
pub struct LoadSummary {
    pub page_bytes: u64,
    pub copies_loaded: usize,
    pub bytes_loaded: u64,
    pub staging_load_bytes: u64,
    pub staging_ple_bytes: u64,
    pub verified_hashes: usize,
}

/// Live loaded Placement A pools, tensors, and memory-mapped PLE source.
pub struct LoadedPlacementA<B: LoadBackend> {
    pub pool: PagedPoolAllocator<B>,
    pub tensors: BTreeMap<String, VirtualTensor>,
    pub manifest: Manifest,
    pub placement: Placement,
    pub ple: MappedPleTable,
    pub ngram_history: NgramHistory,
    pub summary: LoadSummary,
    page_bytes: u64,
    staging_load_offset: u64,
    staging_load_bytes: u64,
    staging_ple_offset: u64,
    staging_ple_bytes: u64,
}

impl<B: LoadBackend> LoadedPlacementA<B> {
    /// Resolves `(region, offset)` inside a loaded region to its physical `device_ptr` and
    /// remaining contiguous bytes inside that page.
    pub fn resolve_region_ptr(&self, region: &str, offset: u64) -> Result<(u64, u64)> {
        let tensor = self
            .tensors
            .get(region)
            .ok_or_else(|| RuntimeError::Invalid(format!("missing loaded region {region}")))?;
        let (entry, intra) = tensor.resolve_offset(offset).ok_or_else(|| {
            RuntimeError::Invalid(format!(
                "offset {offset} out of bounds for {region} ({} B)",
                tensor.size_bytes()
            ))
        })?;
        let remaining = self.page_bytes - intra;
        Ok((entry.device_ptr + intra, remaining))
    }

    /// Require physical contiguity across *every* page before exposing a
    /// pointer to cuBLASLt or to kernels that use ordinary pointer arithmetic.
    pub fn contiguous_region_ptr(&self, region: &str, offset: u64, bytes: u64) -> Result<u64> {
        let pool = self;
        let tensor = pool
            .tensors
            .get(region)
            .ok_or_else(|| RuntimeError::Invalid(format!("unknown region {region}")))?;
        if bytes == 0
            || offset
                .checked_add(bytes)
                .is_none_or(|end| end > tensor.size_bytes())
        {
            return Err(RuntimeError::Invalid(format!("invalid range in {region}")));
        }
        let (base, mut done) = pool.resolve_region_ptr(region, offset)?;
        while done < bytes {
            let (ptr, n) = pool.resolve_region_ptr(region, offset + done)?;
            if Some(ptr) != base.checked_add(done) {
                return Err(RuntimeError::Invalid(format!(
                    "non-contiguous region {region}"
                )));
            }
            done += n;
        }
        Ok(base)
    }

    /// Streams `bytes` starting at `(region, offset)` back from the device into `out`.
    pub fn read_region(&mut self, region: &str, offset: u64, out: &mut [u8]) -> Result<()> {
        let mut cursor = 0usize;
        while cursor < out.len() {
            let (ptr, avail) = self.resolve_region_ptr(region, offset + cursor as u64)?;
            let chunk = (out.len() - cursor).min(avail as usize);
            let dst = &mut out[cursor..cursor + chunk];
            self.pool.backend_mut().read_device_bytes(ptr, dst)?;
            cursor += chunk;
        }
        Ok(())
    }

    /// Computes N-gram IDs for `tokens` on batch slot 0, gathers raw FP8 PLE rows via `mmap`,
    /// writes them into `host.staging/ple_rows`, and runs the GPU scaling kernel into `dst_bf16_ptr`.
    pub fn stage_ple_tokens(&mut self, tokens: &[i64], dst_bf16_ptr: u64) -> Result<Vec<u64>> {
        let row_ids = self
            .ngram_history
            .step(0, &self.manifest.ple_table, tokens)?;
        let row_bytes = self.manifest.ple_table.row_bytes as usize;
        let total_fp8_bytes = row_ids.len() * row_bytes;
        if total_fp8_bytes as u64 > self.staging_ple_bytes {
            return Err(RuntimeError::Invalid(format!(
                "PLE staging buffer ({} B) is smaller than {total_fp8_bytes} B for {} tokens",
                self.staging_ple_bytes,
                tokens.len()
            )));
        }
        let mut raw = vec![0u8; total_fp8_bytes];
        self.ple.gather_raw_rows(&row_ids, &mut raw)?;

        let staging_ptr = self
            .resolve_region_ptr("host.staging", self.staging_ple_offset)?
            .0;
        let weight_scale = self.ple.weight_scale_bf16();
        let backend = self.pool.backend_mut();
        backend.sync_stream()?;
        backend.write_staging(staging_ptr, 0, &raw)?;
        backend.scale_ple_to_device(
            staging_ptr,
            dst_bf16_ptr,
            weight_scale,
            total_fp8_bytes,
            &self.ple,
            &row_ids,
        )?;
        backend.sync_stream()?;
        Ok(row_ids)
    }

    /// Releases all allocated tensors and destroys the pool cleanly.
    pub fn release(mut self) -> Result<B> {
        let sync_err = self.pool.backend_mut().sync_stream().err();
        for (_, mut tensor) in self.tensors {
            tensor.release(&mut self.pool)?;
        }
        self.pool.trim_idle_slabs()?;
        let backend = self.pool.destroy().map_err(|e| e.error)?;
        if let Some(err) = sync_err {
            return Err(err);
        }
        Ok(backend)
    }
}

fn page_size_for(bytes: u64) -> Result<PageSize> {
    if bytes == PageSize::Small2MiB.bytes() {
        Ok(PageSize::Small2MiB)
    } else if bytes == PageSize::Large16MiB.bytes() {
        Ok(PageSize::Large16MiB)
    } else {
        Err(RuntimeError::Invalid(format!(
            "unsupported placement page size {bytes}"
        )))
    }
}

fn staging_item(placement: &Placement, name: &str) -> Result<(u64, u64)> {
    let found = placement
        .assumed
        .iter()
        .find(|a| a.region == "host.staging" && a.item.name == name)
        .ok_or_else(|| {
            RuntimeError::Invalid(format!("placement missing host.staging item {name}"))
        })?;
    Ok((found.item.offset, found.item.bytes))
}

fn verify_manifest_files(checkpoint_dir: &Path, manifest: &Manifest) -> Result<()> {
    for record in &manifest.files {
        let path = checkpoint_dir.join(&record.file);
        let len = fs::metadata(&path)?.len();
        if len != record.bytes {
            return Err(RuntimeError::Invalid(format!(
                "{}: size {} B differs from manifest {} B",
                record.file, len, record.bytes
            )));
        }
    }
    Ok(())
}

fn copy_selected(copy: &PlanCopy, max_layers: Option<usize>) -> bool {
    let Some(limit) = max_layers else {
        return true;
    };
    let Some(rest) = copy.tensor.split("layers.").nth(1) else {
        return true;
    };
    let Some(layer_str) = rest.split('.').next() else {
        return true;
    };
    match layer_str.parse::<usize>() {
        Ok(layer) => layer < limit,
        Err(_) => true,
    }
}

/// Re-plans Placement A keeping only text tensors for `layer < max_layers` (plus non-layer
/// weights and all `Role::PleTable` / `Role::PleHashConstants` entries) so subset loading and
/// PLE staging can run cleanly on smaller cards (e.g. a 16 GiB GPU).
pub fn plan_layer_subset(
    manifest: &Manifest,
    limits: Limits,
    topology: &TopologyProfile,
    max_layers: usize,
) -> Result<(Manifest, Placement)> {
    plan_layer_window(manifest, limits, topology, 0..max_layers)
}

/// Repack a contiguous layer window while keeping the host PLE source available.
pub fn plan_layer_window(
    manifest: &Manifest,
    limits: Limits,
    topology: &TopologyProfile,
    layers: std::ops::Range<usize>,
) -> Result<(Manifest, Placement)> {
    repack_window(manifest, limits, topology, layers, false)
}

/// Repack a layer window using the fixed runtime workspace instead of the offline estimate.
pub fn plan_layer_window_with_workspace(
    manifest: &Manifest,
    limits: Limits,
    topology: &TopologyProfile,
    layers: std::ops::Range<usize>,
) -> Result<(Manifest, Placement)> {
    repack_window(manifest, limits, topology, layers, true)
}

fn repack_window(
    manifest: &Manifest,
    limits: Limits,
    topology: &TopologyProfile,
    layers: std::ops::Range<usize>,
    fixed: bool,
) -> Result<(Manifest, Placement)> {
    if layers.is_empty() || layers.end > manifest.config.text_config.num_hidden_layers {
        return Err(RuntimeError::Invalid(format!(
            "invalid layer window {layers:?}"
        )));
    }
    let mut subset = manifest.clone();
    subset.tensors.retain(|e| in_window(e, &layers));
    let sha = format!("{:x}", Sha256::digest(serde_json::to_vec(&subset)?));
    let planner = if fixed {
        rllm_checkpoint::placement::plan_with_workspace
    } else {
        plan
    };
    let mut placement = planner(&subset.config, &subset, sha, limits, topology)?;
    // Every window needs the mmap scale on the host. Copy it only once to the GPU.
    if layers.start > 0 {
        let scale = subset
            .tensors
            .iter()
            .find(|t| t.role == Role::PleTableScale)
            .ok_or_else(|| RuntimeError::Invalid("missing PLE scale".into()))?;
        placement.copies.retain(|c| c.tensor != scale.name);
    }
    Ok((subset, placement))
}

/// Whether a window of layers keeps a tensor: those of its layers, the PLE table on the host, and
/// with the first layer the tensors of no layer.
fn in_window(e: &rllm_checkpoint::manifest::Entry, layers: &std::ops::Range<usize>) -> bool {
    matches!(
        e.role,
        Role::PleTable | Role::PleHashConstants | Role::PleTableScale
    ) || e.layer.map_or(layers.start == 0, |l| layers.contains(&l))
}

/// The text config of a model that holds only layers `0..k`.
pub fn band_config(
    t: &rllm_checkpoint::qwen4::TextConfig,
    k: usize,
) -> rllm_checkpoint::qwen4::TextConfig {
    let mut t = t.clone();
    t.num_hidden_layers = k;
    t.layer_types.truncate(k);
    t
}

/// The manifest of a model that holds only layers `0..k`: the tensors that `plan_layer_window`
/// keeps for them but the final mixer and `lm_head`, under a config that ends after them, so that
/// its plan, its sessions and its keys and values have room for those layers alone. A band hands
/// its hidden rows on and draws no token.
pub fn band_manifest(manifest: &Manifest, k: usize) -> Result<Manifest> {
    if k == 0 || k > manifest.config.text_config.num_hidden_layers {
        return Err(RuntimeError::Invalid(format!("invalid band of {k} layers")));
    }
    let mut band = manifest.clone();
    band.tensors
        .retain(|e| in_window(e, &(0..k)) && !matches!(e.role, Role::FinalMixer | Role::LmHead));
    band.config.text_config = band_config(&manifest.config.text_config, k);
    Ok(band)
}

/// The copies that a plan of `band` loads: every text tensor but the PLE table and its hash
/// constants, which stay on the host.
pub fn band_copies(band: &Manifest) -> usize {
    let host = |role| matches!(role, Role::PleTable | Role::PleHashConstants);
    band.text().filter(|e| !host(e.role)).count()
}

/// Refuses weights unless every copy was read back and matched, and there are `wanted` of them.
pub fn check_verified<B: LoadBackend>(loaded: &LoadedPlacementA<B>, wanted: usize) -> Result<()> {
    let verified = loaded.summary.verified_hashes;
    if verified != loaded.placement.copies.len() || verified != wanted {
        return Err(RuntimeError::Verification(
            "incomplete resident readback".into(),
        ));
    }
    Ok(())
}

/// Validates `manifest` and `placement` against `checkpoint_dir` and `topology`, allocates
/// a fresh cut pool on `backend`, streams every copy through the bounded staging buffer, and
/// optionally verifies SHA-256 readback hashes. On any error, synchronizes, frees all
/// allocated pages and slabs, and returns the **first** error.
pub fn load_placement_a<B: LoadBackend>(
    checkpoint_dir: &Path,
    manifest: Manifest,
    placement: Placement,
    topology: &TopologyProfile,
    backend: B,
    options: LoadOptions,
) -> Result<LoadedPlacementA<B>> {
    if placement.plan != "A" {
        return Err(RuntimeError::Invalid(format!(
            "expected placement A, got {:?}",
            placement.plan
        )));
    }
    verify_manifest_files(checkpoint_dir, &manifest)?;
    let layout: Layout = placement
        .chosen()
        .cloned()
        .ok_or_else(|| RuntimeError::Invalid("placement has no fitting layout".into()))?;
    let page_size = page_size_for(layout.page_bytes)?;
    let cut_topology = layout
        .pool_topology(topology)
        .ok_or_else(|| RuntimeError::Invalid("layout does not fit topology".into()))?;
    let (staging_load_offset, staging_load_bytes) = staging_item(&placement, "load")?;
    let (staging_ple_offset, staging_ple_bytes) = staging_item(&placement, "ple_rows")?;
    if staging_load_bytes == 0 {
        return Err(RuntimeError::Invalid(
            "host.staging/load must be non-zero".into(),
        ));
    }

    let ple = MappedPleTable::open(checkpoint_dir, &manifest)?;
    let eos = manifest.config.text_config.eos_token_id_or_default();
    let ngram_history =
        NgramHistory::from_table(placement.limits.batch as usize, &manifest.ple_table, eos)?;

    let mut pool = PagedPoolAllocator::new(backend, &cut_topology, page_size)?;
    let mut tensors = BTreeMap::new();

    let alloc_result = (|| -> Result<()> {
        for want in &layout.regions {
            let region_bytes = placement
                .regions
                .iter()
                .find(|r| r.name == want.region)
                .map_or(want.pages * layout.page_bytes, |r| r.bytes);
            let flags = if want.region == "weights.experts" {
                ResidencyFlags::QUANT_FP8
            } else {
                ResidencyFlags::PINNED
            };
            let tensor = VirtualTensor::allocate(
                &mut pool,
                &want.region,
                region_bytes,
                flags,
                ShardingStrategy::PinnedSingleTier {
                    tier: TierId(want.tier),
                },
            )?;
            let expected_pages = want.first_page..want.first_page + want.pages;
            if !tensor
                .pages()
                .iter()
                .map(|p| u64::from(p.page_index))
                .eq(expected_pages)
            {
                return Err(RuntimeError::Invalid(format!(
                    "pool allocated unexpected page indices for {}",
                    want.region
                )));
            }
            tensors.insert(want.region.clone(), tensor);
        }
        Ok(())
    })();

    if let Err(first_err) = alloc_result {
        rollback_and_destroy(pool, tensors);
        return Err(first_err);
    }

    let mut loaded = LoadedPlacementA {
        pool,
        tensors,
        manifest,
        placement,
        ple,
        ngram_history,
        summary: LoadSummary {
            page_bytes: layout.page_bytes,
            copies_loaded: 0,
            bytes_loaded: 0,
            staging_load_bytes,
            staging_ple_bytes,
            verified_hashes: 0,
        },
        page_bytes: layout.page_bytes,
        staging_load_offset,
        staging_load_bytes,
        staging_ple_offset,
        staging_ple_bytes,
    };

    if let Err(first_err) = stream_and_verify(&mut loaded, checkpoint_dir, options) {
        let _ = loaded.release();
        return Err(first_err);
    }
    Ok(loaded)
}

fn rollback_and_destroy<B: LoadBackend>(
    mut pool: PagedPoolAllocator<B>,
    tensors: BTreeMap<String, VirtualTensor>,
) {
    let _ = pool.backend_mut().sync_stream();
    for (_, mut tensor) in tensors {
        let _ = tensor.release(&mut pool);
    }
    let _ = pool.trim_idle_slabs();
    let _ = pool.destroy();
}

fn stream_and_verify<B: LoadBackend>(
    loaded: &mut LoadedPlacementA<B>,
    checkpoint_dir: &Path,
    options: LoadOptions,
) -> Result<()> {
    let copies: Vec<PlanCopy> = loaded
        .placement
        .copies
        .iter()
        .filter(|c| copy_selected(c, options.max_layers))
        .cloned()
        .collect();
    let staging_bytes = usize::try_from(loaded.staging_load_bytes)
        .map_err(|_| RuntimeError::Invalid("staging buffer overflows usize".into()))?;
    let mut host_buf = vec![0u8; staging_bytes.min(8 << 20)];
    let mut files: HashMap<String, File> = HashMap::new();
    let mut expected_hashes: Vec<([u8; 32], PlanCopy)> = Vec::new();

    for copy in copies {
        let file = match files.entry(copy.file.clone()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(File::open(checkpoint_dir.join(&copy.file))?)
            }
        };
        file.seek(SeekFrom::Start(copy.file_offset))?;

        let mut source_hasher = options.verify_readback_hashes.then(Sha256::new);
        let mut remaining = copy.bytes;
        let mut reg_off = copy.region_offset;
        while remaining > 0 {
            let chunk_cap = host_buf
                .len()
                .min(loaded.staging_load_bytes as usize)
                .min(remaining as usize);
            let slice = &mut host_buf[..chunk_cap];
            file.read_exact(slice)?;
            if let Some(h) = &mut source_hasher {
                h.update(&*slice);
            }

            let staging_ptr = loaded
                .resolve_region_ptr("host.staging", loaded.staging_load_offset)?
                .0;
            loaded.pool.backend_mut().sync_stream()?;
            loaded
                .pool
                .backend_mut()
                .write_staging(staging_ptr, 0, slice)?;

            // Copy out of staging across any page boundary in the destination region.
            let mut inner = 0u64;
            while inner < chunk_cap as u64 {
                let (dst_ptr, page_avail) = loaded.resolve_region_ptr(&copy.region, reg_off)?;
                let sub = (chunk_cap as u64 - inner).min(page_avail);
                loaded.pool.backend_mut().copy_staged_to_device(
                    dst_ptr,
                    staging_ptr,
                    inner,
                    sub,
                )?;
                inner += sub;
                reg_off += sub;
            }
            loaded.pool.backend_mut().sync_stream()?;
            remaining -= chunk_cap as u64;
        }

        if let Some(h) = source_hasher {
            expected_hashes.push((h.finalize().into(), copy.clone()));
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            const PAGE: u64 = 4096;
            let start = copy.file_offset.div_ceil(PAGE) * PAGE;
            let end = (copy.file_offset + copy.bytes) / PAGE * PAGE;
            if end > start {
                // SAFETY: `file` is open and `start..end` is an inward page-aligned byte range.
                unsafe {
                    let _ = libc::posix_fadvise(
                        file.as_raw_fd(),
                        start as libc::off_t,
                        (end - start) as libc::off_t,
                        libc::POSIX_FADV_DONTNEED,
                    );
                }
            }
        }
        loaded.summary.copies_loaded += 1;
        loaded.summary.bytes_loaded += copy.bytes;
    }

    if options.verify_readback_hashes {
        let mut read_buf = vec![0u8; staging_bytes.min(8 << 20)];
        for (expected, copy) in expected_hashes {
            let mut hasher = Sha256::new();
            let mut rem = copy.bytes;
            let mut reg_off = copy.region_offset;
            while rem > 0 {
                let chunk = (rem as usize).min(read_buf.len());
                loaded.read_region(&copy.region, reg_off, &mut read_buf[..chunk])?;
                hasher.update(&read_buf[..chunk]);
                rem -= chunk as u64;
                reg_off += chunk as u64;
            }
            let actual: [u8; 32] = hasher.finalize().into();
            if actual != expected {
                return Err(RuntimeError::Verification(format!(
                    "readback SHA-256 mismatch for {} ({} B at {}+{})",
                    copy.tensor, copy.bytes, copy.region, copy.region_offset
                )));
            }
            loaded.summary.verified_hashes += 1;
        }
    }
    Ok(())
}

/// Loads `manifest.json` and `placement.json` produced by `checkpoint-manifest`, checking
/// `placement.manifest_sha256` against the raw bytes of `manifest.json`.
pub fn read_manifest_and_placement(manifest_dir: &Path) -> Result<(Manifest, Placement)> {
    let manifest_bytes = fs::read(manifest_dir.join("manifest.json"))?;
    let manifest_sha = format!("{:x}", Sha256::digest(&manifest_bytes));
    let manifest: Manifest = serde_json::from_slice(&manifest_bytes)?;
    let placement_bytes = fs::read(manifest_dir.join("placement.json"))?;
    let placement: Placement = serde_json::from_slice(&placement_bytes)?;
    if placement.manifest_sha256 != manifest_sha {
        return Err(RuntimeError::Invalid(format!(
            "placement manifest_sha256 {} != manifest.json sha256 {manifest_sha}",
            placement.manifest_sha256
        )));
    }
    Ok((manifest, placement))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rllm_checkpoint::manifest::Identity;
    use rllm_checkpoint::placement::{Limits, plan};
    use rllm_checkpoint::qwen4::Config;
    use rllm_checkpoint::safetensors::tensor_bytes;
    use serde_json::{Value, json};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new() -> Self {
            static NEXT: AtomicU32 = AtomicU32::new(0);
            let path = std::env::temp_dir().join(format!(
                "rllm-loader-{}-{}",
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

    fn write_test_checkpoint(hidden_size: u64) -> (TempDir, Manifest, Placement) {
        let cfg_json = json!({
            "model_type": "qwen4_moe",
            "tie_word_embeddings": false,
            "text_config": {
                "vocab_size": 256, "hidden_size": hidden_size, "num_hidden_layers": 2,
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
                Some("ngram_embedding.weight_scale") => 0x4000u16.to_le_bytes().to_vec(),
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
                        let row = &mut buf[r * row_bytes..(r + 1) * row_bytes];
                        row[0] = 0x38; // 1.0
                        row[1] = 0x42; // 2.5
                        row[2..10].copy_from_slice(&(global_row as u64).to_le_bytes());
                    }
                    buf
                }
                _ => (0..bytes)
                    .map(|k| ((i * 131 + k * 17 + 5) & 0xFF) as u8)
                    .collect(),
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

        let (config, manifest) = Manifest::read(&dir.0, Identity::default()).unwrap();
        let topo = TopologyProfile::reference_blackwell_48_16_64();
        let limits = Limits {
            batch: 1,
            max_input_tokens: 8,
            max_new_tokens: 2,
        };
        let placement = plan(&config, &manifest, "hash".into(), limits, &topo).unwrap();
        (dir, manifest, placement)
    }

    #[test]
    fn loads_across_2mib_page_boundaries_verifies_hashes_and_stages_ple() {
        // hidden_size=2048 pushes weights.dense well past one 2 MiB page boundary.
        let (dir, manifest, placement) = write_test_checkpoint(2048);
        let dense = placement
            .regions
            .iter()
            .find(|r| r.name == "weights.dense")
            .unwrap();
        assert!(dense.bytes > PageSize::Small2MiB.bytes());

        let topo = TopologyProfile::reference_blackwell_48_16_64();
        let loaded = load_placement_a(
            &dir.0,
            manifest,
            placement,
            &topo,
            MockLoadBackend::new(),
            LoadOptions::default(),
        )
        .unwrap();
        assert_eq!(loaded.summary.copies_loaded, loaded.placement.copies.len());
        assert_eq!(
            loaded.summary.verified_hashes,
            loaded.placement.copies.len()
        );
        for copy in &loaded.placement.copies {
            let ptr = loaded
                .contiguous_region_ptr(&copy.region, copy.region_offset, copy.bytes)
                .unwrap();
            let start = loaded.resolve_region_ptr(&copy.region, 0).unwrap().0;
            assert_eq!(ptr, start + copy.region_offset);
        }
        let region = "weights.dense";
        let len = loaded.tensors[region].size_bytes();
        assert!(loaded.contiguous_region_ptr(region, 0, len).is_ok());
        assert!(loaded.contiguous_region_ptr(region, len - 1, 2).is_err());
        assert!(loaded.contiguous_region_ptr(region, 0, 0).is_err());
        assert!(loaded.contiguous_region_ptr(region, u64::MAX, 1).is_err());
        let backend = loaded.release().unwrap();
        assert_eq!(backend.active_slab_count(), 0);
    }

    #[test]
    fn windows_cover_every_original_copy_once() {
        let (dir, manifest, placement) = write_test_checkpoint(128);
        let topo = TopologyProfile::reference_blackwell_48_16_64();
        let mut remaining: HashMap<_, _> = placement
            .copies
            .iter()
            .map(|c| (c.tensor.as_str(), (&c.file, c.file_offset, c.bytes)))
            .collect();
        for first in 0..2 {
            let (subset, packed) =
                plan_layer_window(&manifest, placement.limits, &topo, first..first + 1).unwrap();
            for c in &packed.copies {
                assert_eq!(
                    remaining.remove(c.tensor.as_str()),
                    Some((&c.file, c.file_offset, c.bytes))
                );
            }
            let loaded = load_placement_a(
                &dir.0,
                subset,
                packed,
                &topo,
                MockLoadBackend::new(),
                LoadOptions::default(),
            )
            .unwrap();
            assert_eq!(
                loaded.summary.verified_hashes,
                loaded.placement.copies.len()
            );
            assert_eq!(loaded.release().unwrap().active_slab_count(), 0);
        }
        assert!(remaining.is_empty());
        assert!(plan_layer_window(&manifest, placement.limits, &topo, 2..3).is_err());
    }

    /// As far as it goes without a card: a band of layers is planned for its own layers, and its
    /// weights count only when every copy of it was read back and matched.
    #[test]
    fn a_band_is_refused_unless_every_copy_of_it_is_verified() {
        let (dir, manifest, placement) = write_test_checkpoint(128);
        let topo = TopologyProfile::reference_blackwell_48_16_64();
        assert!(band_manifest(&manifest, 0).is_err());
        assert!(band_manifest(&manifest, 3).is_err());
        // The second layer is the only attention layer, and it holds the PLE branch.
        let band = band_manifest(&manifest, 1).unwrap();
        assert_eq!(band.config.text_config.num_hidden_layers, 1);
        assert_eq!(band.config.text_config.layer_types.len(), 1);
        assert!(band.tensors.iter().all(|e| e.layer.is_none_or(|l| l == 0)
            || matches!(
                e.role,
                Role::PleTable | Role::PleHashConstants | Role::PleTableScale
            )));
        // The whole model has a head and a final mixer, the band neither. It keeps the embedding,
        // which its first layer reads.
        let roles = |m: &Manifest, role| m.tensors.iter().filter(|e| e.role == role).count();
        assert_eq!(roles(&manifest, Role::LmHead), 1);
        assert_eq!(roles(&manifest, Role::FinalMixer), 3);
        assert_eq!(
            roles(&band, Role::LmHead) + roles(&band, Role::FinalMixer),
            0
        );
        assert_eq!(
            roles(&band, Role::Embedding),
            roles(&manifest, Role::Embedding)
        );
        // Every copy of the whole model but those of layer 1, the head and the final mixer. The
        // scale of the PLE table belongs to layer 1 and to every band.
        let of_layer_1 = (manifest.text())
            .filter(|e| {
                e.layer == Some(1)
                    && !matches!(
                        e.role,
                        Role::PleTable | Role::PleHashConstants | Role::PleTableScale
                    )
            })
            .count();
        assert_eq!(band_copies(&band), placement.copies.len() - of_layer_1 - 4);
        let plan = rllm_checkpoint::placement::plan_with_paged_kv(
            &band.config,
            &band,
            "hash".into(),
            placement.limits,
            &topo,
        )
        .unwrap();
        let wanted = band_copies(&band);
        assert_eq!(plan.copies.len(), wanted);
        assert!(wanted < placement.copies.len());
        let load = |backend, verify| {
            let options = LoadOptions {
                verify_readback_hashes: verify,
                max_layers: None,
            };
            load_placement_a(&dir.0, band.clone(), plan.clone(), &topo, backend, options)
        };
        let loaded = load(MockLoadBackend::new(), true).unwrap();
        assert_eq!(loaded.summary.verified_hashes, wanted);
        check_verified(&loaded, wanted).unwrap();
        assert!(check_verified(&loaded, wanted + 1).is_err());
        assert_eq!(loaded.release().unwrap().active_slab_count(), 0);
        // Loaded without reading back: nothing is verified, so it is refused.
        let loaded = load(MockLoadBackend::new(), false).unwrap();
        assert_eq!(loaded.summary.verified_hashes, 0);
        assert!(check_verified(&loaded, wanted).is_err());
        assert_eq!(loaded.release().unwrap().active_slab_count(), 0);
        // A byte that differs on the card from what was read from the file.
        let mut bad = MockLoadBackend::new();
        bad.corrupt_readback_at_byte = Some(7);
        let err = load(bad, true).err().expect("a corrupt copy");
        assert!(err.to_string().contains("SHA-256 mismatch"), "{err}");
    }

    #[test]
    fn fault_injection_rolls_back_all_slabs_and_preserves_first_error() {
        let (dir, manifest, placement) = write_test_checkpoint(128);
        let topo = TopologyProfile::reference_blackwell_48_16_64();

        // 1. Mid-copy failure.
        let mut mid = MockLoadBackend::new();
        mid.fail_copy_after_calls = Some(3);
        let err = match load_placement_a(
            &dir.0,
            manifest.clone(),
            placement.clone(),
            &topo,
            mid,
            LoadOptions::default(),
        ) {
            Ok(_) => panic!("expected mid-copy failure"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("injected copy failure"), "{err}");

        // 2. Readback corruption detection.
        let mut bad_read = MockLoadBackend::new();
        bad_read.corrupt_readback_at_byte = Some(7);
        let err = match load_placement_a(
            &dir.0,
            manifest.clone(),
            placement.clone(),
            &topo,
            bad_read,
            LoadOptions::default(),
        ) {
            Ok(_) => panic!("expected readback verification failure"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("SHA-256 mismatch"), "{err}");

        // 3. Insufficient VRAM on primary card.
        let mut tiny_topo = topo.clone();
        tiny_topo.tiers[0].headroom_bytes = tiny_topo.tiers[0].total_bytes - (2 << 20);
        let err = match load_placement_a(
            &dir.0,
            manifest.clone(),
            placement.clone(),
            &tiny_topo,
            MockLoadBackend::new(),
            LoadOptions::default(),
        ) {
            Ok(_) => panic!("expected OOM / layout failure"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("does not fit"), "{err}");

        // 4. Retry on fresh pool succeeds.
        let loaded = load_placement_a(
            &dir.0,
            manifest,
            placement,
            &topo,
            MockLoadBackend::new(),
            LoadOptions::default(),
        )
        .unwrap();
        assert_eq!(loaded.release().unwrap().active_slab_count(), 0);
    }

    #[test]
    #[ignore = "requires one CUDA GPU and NVRTC"]
    fn cuda_loads_fixture_verifies_readback_and_scales_ple_rows_on_gpu()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        let (dir, manifest, placement) = write_test_checkpoint(2048);
        let ctx = CudaContext::new(0)?;
        let backend = CudaLoadBackend::new(ctx.clone())?;
        let topo = TopologyProfile::reference_blackwell_48_16_64();
        let mut loaded = load_placement_a(
            &dir.0,
            manifest,
            placement,
            &topo,
            backend,
            LoadOptions::default(),
        )?;
        assert_eq!(
            loaded.summary.verified_hashes,
            loaded.placement.copies.len()
        );

        // Allocate a BF16 destination buffer in GPU VRAM and run stage_ple_tokens.
        let tokens = [5i64, 17, 248_044, 9, 12];
        let elems = tokens.len()
            * loaded.manifest.ple_table.head_rows.len()
            * loaded.manifest.ple_table.row_bytes as usize;
        let stream = loaded.pool.backend().stream().clone();
        let mut dst_dev = stream.alloc_zeros::<u16>(elems)?;
        let dst_ptr = {
            use cudarc::driver::DevicePtrMut;
            let (ptr, _guard) = dst_dev.device_ptr_mut(&stream);
            ptr
        };
        let row_ids = loaded.stage_ple_tokens(&tokens, dst_ptr)?;
        let gpu_bf16 = stream.clone_dtoh(&dst_dev)?;
        stream.synchronize()?;

        let mut cpu_bf16 = vec![0u16; elems];
        loaded.ple.gather_scaled_bf16(&row_ids, &mut cpu_bf16)?;
        assert_eq!(gpu_bf16, cpu_bf16);

        let _ = loaded.release()?;
        ctx.check_err()?;
        Ok(())
    }
}
