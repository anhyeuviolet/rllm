//! Immutable device views on verified Placement A copies.
//! All views and expert pointer tables keep the underlying page pool alive.
use crate::{
    Result, RuntimeError,
    loader::{
        CudaLoadBackend, LoadOptions, LoadedPlacementA, check_verified, load_placement_a,
        plan_layer_window_with_workspace,
    },
    model::NO_ROOM,
};
use cudarc::driver::{CudaSlice, CudaStream};
use rllm_checkpoint::{
    manifest::{Entry, Manifest},
    placement::{Layout, Limits, Placement, plan_with_workspace},
    qwen4::Role,
    safetensors::Dtype,
};
use rllm_cuda::{GpuDeviceInfo, PeerReachability, build_live_topology};
use rllm_pool::TopologyProfile;
use std::{
    collections::HashMap,
    ops::{Deref, Range},
    path::Path,
    rc::Rc,
    sync::Arc,
};

struct Pool {
    loaded: LoadedPlacementA<CudaLoadBackend>,
    stream: Arc<CudaStream>,
    // Tensor name -> verified copy index and storage type.
    index: HashMap<String, (usize, Dtype)>,
}

impl Drop for Pool {
    fn drop(&mut self) {
        // Pool slabs may be released by the loader on a different stream.
        let _ = self.stream.synchronize();
    }
}

#[derive(Clone)]
pub struct Weights(Rc<Pool>);

/// What the pool of the MTP layer may take on the card beyond its tensors: padding, and the rest
/// of the last page.
pub const MTP_POOL_OVERHEAD: u64 = TopologyProfile::MIB * 16;

pub struct Weight<T> {
    view: Option<CudaSlice<T>>,
    /// None only for the weights a test makes up, which own their memory.
    pool: Option<Weights>,
}

impl<T> Deref for Weight<T> {
    type Target = CudaSlice<T>;
    fn deref(&self) -> &Self::Target {
        self.view.as_ref().expect("view is present until drop")
    }
}

impl<T> Drop for Weight<T> {
    fn drop(&mut self) {
        // Release cudarc events and stream handle without freeing a subrange.
        if let Some(view) = self.view.take().filter(|_| self.pool.is_some()) {
            view.leak();
        }
    }
}

#[cfg(any(test, feature = "testing"))]
impl<T> From<CudaSlice<T>> for Weight<T> {
    fn from(view: CudaSlice<T>) -> Self {
        Self {
            view: Some(view),
            pool: None,
        }
    }
}

impl Weights {
    pub fn new(loaded: LoadedPlacementA<CudaLoadBackend>, stream: Arc<CudaStream>) -> Result<Self> {
        if !Arc::ptr_eq(loaded.pool.backend().primary(), stream.context())
            || loaded.summary.copies_loaded != loaded.placement.copies.len()
        {
            return Err(RuntimeError::Invalid(
                "incomplete or foreign weight pool".into(),
            ));
        }
        let entries: HashMap<_, _> = loaded
            .manifest
            .tensors
            .iter()
            .map(|e| (e.name.as_str(), e))
            .collect();
        let mut index = HashMap::new();
        for (i, copy) in loaded.placement.copies.iter().enumerate() {
            let e = entries
                .get(copy.tensor.as_str())
                .ok_or_else(|| RuntimeError::Invalid(format!("unknown copy {}", copy.tensor)))?;
            if copy.tier != 0
                || copy.file != e.file
                || copy.file_offset != e.file_offset
                || copy.bytes != e.bytes
                || index.insert(copy.tensor.clone(), (i, e.dtype)).is_some()
            {
                return Err(RuntimeError::Invalid(format!(
                    "invalid weight copy {}",
                    copy.tensor
                )));
            }
        }
        Ok(Self(Rc::new(Pool {
            loaded,
            stream,
            index,
        })))
    }

    /// Repack just these layers on the peer. The loader replay independently
    /// verifies all readback hashes before any numerical block replay.
    pub fn window(
        dir: &Path,
        manifest: &Manifest,
        stream: &Arc<CudaStream>,
        layers: Range<usize>,
    ) -> Result<Self> {
        Self::window_with_limits(
            dir,
            manifest,
            stream,
            layers,
            Limits {
                batch: 1,
                max_input_tokens: 128,
                max_new_tokens: 64,
            },
        )
    }

    pub fn window_with_limits(
        dir: &Path,
        manifest: &Manifest,
        stream: &Arc<CudaStream>,
        layers: Range<usize>,
        limits: Limits,
    ) -> Result<Self> {
        let ctx = stream.context();
        let gpu = ctx.ordinal();
        let info = GpuDeviceInfo::probe(ctx, gpu)?;
        let topology = build_live_topology(
            &info,
            &info,
            PeerReachability::probe(gpu, gpu)?,
            64 * TopologyProfile::GIB,
        );

        let (subset, plan) = plan_layer_window_with_workspace(manifest, limits, &topology, layers)?;
        let backend = CudaLoadBackend::new(ctx.clone())?;
        let loaded = load_placement_a(
            dir,
            subset,
            plan,
            &topology,
            backend,
            LoadOptions {
                verify_readback_hashes: false,
                max_layers: None,
            },
        )?;
        Self::new(loaded, stream.clone())
    }

    /// The tensors of the MTP layer, in a pool of their own. The plan of the text model does not
    /// know them. A checkpoint without them, or with others than the config calls for, is refused
    /// here and nowhere else.
    pub fn mtp(dir: &Path, manifest: &Manifest, stream: &Arc<CudaStream>) -> Result<Self> {
        // Plans leave out the role `Mtp`. The loader opens the PLE table of any manifest, but
        // copies nothing of it but its scale.
        let layer = manifest.mtp()?;
        let layer = layer.into_iter().map(|e| Entry {
            role: Role::Embedding,
            ..e.clone()
        });
        let ple = |e: &&Entry| {
            matches!(
                e.role,
                Role::PleTable | Role::PleTableScale | Role::PleHashConstants
            )
        };
        let table = manifest.tensors.iter().filter(ple).cloned();
        let mut mtp = Manifest {
            tensors: layer.chain(table).collect(),
            files: manifest.files.clone(),
            config: manifest.config.clone(),
            ple_table: manifest.ple_table.clone(),
            totals: manifest.totals.clone(),
            repo: manifest.repo.clone(),
            ..*manifest
        };
        let ctx = stream.context();
        let info = GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
        let mut topology = build_live_topology(
            &info,
            &info,
            PeerReachability::probe(ctx.ordinal(), ctx.ordinal())?,
            64 * TopologyProfile::GIB,
        );
        // Without layers there is no state and no KV, and the least workspace. The rest of what a
        // plan sets aside for a running model goes below.
        let limits = Limits {
            batch: 1,
            max_input_tokens: 1,
            max_new_tokens: 1,
        };
        mtp.config.text_config.num_hidden_layers = 0;
        mtp.config.text_config.layer_types.clear();
        // Where the weights lie does not depend on what is free now, so the plan has the whole card:
        // what it sets aside beside them is not taken. They then have all that is free: what comes
        // after them is counted by the plan of the server (`drafts::Plan`). The tools that attach
        // a layer without one may run out of memory later.
        topology.tiers[0].headroom_bytes = 0;
        let plan = plan_with_workspace(&mtp.config, &mtp, "mtp".into(), limits, &topology)?;
        let plan = weights_alone(plan)?;
        let free = info.free_vram_bytes.min(info.total_vram_bytes);
        topology.tiers[0].headroom_bytes = info.total_vram_bytes - free;
        let fits = |layout: &Layout| layout.pool_topology(&topology).is_some();
        if !plan.chosen().is_some_and(fits) {
            return Err(RuntimeError::Invalid(format!(
                "the weights of the MTP layer {NO_ROOM}: {} MiB are free",
                free >> 20
            )));
        }
        mtp.config = manifest.config.clone();
        let backend = CudaLoadBackend::new(ctx.clone())?;
        let loaded = load_placement_a(dir, mtp, plan, &topology, backend, LoadOptions::default())?;
        check_verified(&loaded, loaded.placement.copies.len())?;
        let weights = Self::new(loaded, stream.clone())?;
        let [tensors, card] = weights.card_bytes();
        if card > tensors + MTP_POOL_OVERHEAD {
            return Err(RuntimeError::Invalid(format!(
                "the pool of the MTP layer takes {card} bytes for {tensors} bytes of tensors"
            )));
        }
        Ok(weights)
    }

    /// Bytes of the tensors copied to the card, and bytes of the pages the pool holds there.
    pub fn card_bytes(&self) -> [u64; 2] {
        let placement = &self.loaded().placement;
        let tensors = placement.copies.iter().map(|copy| copy.bytes).sum();
        let tiers = placement.chosen().into_iter().flat_map(|l| &l.tiers);
        let card = tiers.filter(|t| t.tier == 0).map(|t| t.used_bytes).sum();
        [tensors, card]
    }

    pub fn stream(&self) -> &Arc<CudaStream> {
        &self.0.stream
    }
    pub fn loaded(&self) -> &LoadedPlacementA<CudaLoadBackend> {
        &self.0.loaded
    }

    pub fn region_ptr(&self, region: &str, offset: u64, bytes: u64) -> Result<u64> {
        self.loaded().contiguous_region_ptr(region, offset, bytes)
    }

    fn resolve(&self, name: &str, dtype: Dtype) -> Result<(u64, usize)> {
        let &(i, ty) = self
            .0
            .index
            .get(name)
            .ok_or_else(|| RuntimeError::Invalid(format!("weight not loaded: {name}")))?;
        let c = &self.loaded().placement.copies[i];
        let ptr = self.region_ptr(&c.region, c.region_offset, c.bytes)?;
        if ty != dtype || !c.bytes.is_multiple_of(ty.bytes()) || !ptr.is_multiple_of(ty.bytes()) {
            return Err(RuntimeError::Invalid(format!(
                "invalid {dtype:?} copy {name}"
            )));
        }
        Ok((ptr, (c.bytes / ty.bytes()) as usize))
    }

    pub(crate) fn expert_ptr(&self, name: &str, ty: Dtype, expected: usize) -> Result<u64> {
        let (ptr, n) = self.resolve(name, ty)?;
        if n != expected {
            return Err(RuntimeError::Invalid(format!(
                "wrong expert weight length {name}"
            )));
        }
        Ok(ptr)
    }

    fn view<T>(&self, name: &str, ty: Dtype) -> Result<Weight<T>> {
        let (ptr, n) = self.resolve(name, ty)?;
        // SAFETY: only the primitive types below are used. resolve checks
        // dtype, alignment, length, and page adjacency. Weight is immutable,
        // owns a pool reference, and disarms CudaSlice's deallocator on drop.
        let view = unsafe { self.stream().upgrade_device_ptr(ptr, n) };
        Ok(Weight {
            view: Some(view),
            pool: Some(self.clone()),
        })
    }
    pub fn bf16(&self, name: &str) -> Result<Weight<u16>> {
        self.view(name, Dtype::Bf16)
    }
    pub(crate) fn fp8(&self, name: &str) -> Result<Weight<u8>> {
        self.view(name, Dtype::F8E4M3)
    }
    pub(crate) fn f32(&self, name: &str) -> Result<Weight<f32>> {
        self.view(name, Dtype::F32)
    }
    /// A BF16 weight below `root`, which is `mtp` for the MTP layer.
    pub(crate) fn bf_prefix(&self, root: &str, name: &str) -> Result<Weight<u16>> {
        self.bf16(&format!("{root}.{name}.weight"))
    }
}

/// A plan without layers, cut down to its weights and what the loader stages them in.
fn weights_alone(mut plan: Placement) -> Result<Placement> {
    let keep = |region: &str| matches!(region, "weights.dense" | "host.staging");
    let page = plan
        .chosen_page_bytes
        .ok_or_else(|| RuntimeError::Invalid(format!("the weights of the MTP layer {NO_ROOM}")))?;
    plan.regions.retain(|region| keep(&region.name));
    plan.layouts.retain(|layout| layout.page_bytes == page);
    for layout in &mut plan.layouts {
        layout.regions.retain(|region| keep(&region.region));
        for tier in &mut layout.tiers {
            // The weights come first on the card, and the staging buffer is alone on the host.
            let mine = layout.regions.iter().filter(|r| r.tier == tier.tier);
            let (pages, requested) = mine.fold((0, 0), |(pages, requested), region| {
                debug_assert_eq!(region.first_page, pages);
                (pages + region.pages, requested + region.requested_bytes)
            });
            tier.used_pages = pages;
            tier.used_bytes = pages * page;
            tier.free_bytes = tier.pages.saturating_sub(pages) * page;
            tier.requested_bytes = requested;
        }
    }
    Ok(plan)
}

/// Reuse a single four-layer placement across consecutive replay cases.
/// Drop it before allocating the next window on the 16 GiB peer.
pub(crate) struct ReplayWindows<'a> {
    dir: &'a Path,
    manifest: &'a Manifest,
    stream: &'a Arc<CudaStream>,
    tokens: u64,
    positions: u64,
    current: Option<(Range<usize>, Weights)>,
}

impl<'a> ReplayWindows<'a> {
    pub fn new(dir: &'a Path, manifest: &'a Manifest, stream: &'a Arc<CudaStream>) -> Self {
        Self {
            dir,
            manifest,
            stream,
            tokens: 128,
            positions: 192,
            current: None,
        }
    }
    /// Make room for a replay that feeds `tokens` at once.
    pub fn with_tokens(mut self, tokens: usize) -> Self {
        self.tokens = self.tokens.max(tokens as u64);
        self.positions = self.positions.max(self.tokens.saturating_add(64));
        self
    }
    /// Make room for chunked replay (`step_tokens` per call, `total_positions` in KV cache).
    pub fn with_chunk_and_positions(mut self, step_tokens: usize, total_positions: usize) -> Self {
        let step = (step_tokens as u64).max(1);
        self.tokens = self.tokens.max(step);
        self.positions = self
            .positions
            .max(total_positions as u64)
            .max(step.saturating_add(64));
        self
    }
    pub fn layer(&mut self, i: usize) -> Result<Weights> {
        if let Some((range, pool)) = &self.current
            && range.contains(&i)
        {
            return Ok(pool.clone());
        }
        self.current = None;
        let end = self
            .manifest
            .config
            .text_config
            .num_hidden_layers
            .min(i.saturating_add(4));
        let max_in = self.tokens.max(1);
        let max_new = self.positions.saturating_sub(max_in).max(64);
        let limits = Limits {
            batch: 1,
            max_input_tokens: max_in,
            max_new_tokens: max_new,
        };
        let weights =
            Weights::window_with_limits(self.dir, self.manifest, self.stream, i..end, limits)?;
        self.current = Some((i..end, weights.clone()));
        Ok(weights)
    }
}
