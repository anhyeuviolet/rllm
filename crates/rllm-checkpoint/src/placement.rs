//! Placement A: the text model, its state and its caches on the primary card. The PLE table
//! stays in the mapped checkpoint files, and the host copies the rows a step needs.
//!
//! Weight sizes come from the manifest. Everything else is a formula over the config and
//! the token limits, kept apart so that a reader can tell measured from assumed.

use serde::{Deserialize, Serialize};

use rllm_pool::{
    MockPoolBackend, PageSize, PagedPoolAllocator, ResidencyFlags, ShardingStrategy, TierId,
    TopologyProfile, VirtualTensor,
};

use crate::manifest::{Entry, Manifest};
use crate::qwen4::{Config, LayerType, Role, TextConfig};
use crate::{CheckpointError, Result, bail};

pub const SCHEMA: u32 = 1;
/// Start of every tensor and buffer inside its region.
pub const ALIGN: u64 = 256;
/// Pinned buffer that weights pass through on their way to the card. A choice, not a measurement.
const LOAD_STAGING: u64 = 64 * TopologyProfile::MIB;
const PAGE_SIZES: [PageSize; 2] = [PageSize::Small2MiB, PageSize::Large16MiB];
const PRIMARY: TierId = TierId(0);
const HOST: TierId = TierId(2);
const DENSE: &str = "weights.dense";
const EXPERTS: &str = "weights.experts";
const WORKSPACE: &str = "workspace";

/// The largest request a plan has room for.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Limits {
    pub batch: u64,
    pub max_input_tokens: u64,
    pub max_new_tokens: u64,
}

impl Limits {
    /// Positions the caches hold.
    pub fn positions(&self) -> u64 {
        self.max_input_tokens + self.max_new_tokens
    }

    fn check(&self, config: &TextConfig) -> Result<()> {
        let most = config.max_position_embeddings;
        if !(1..=64).contains(&self.batch) {
            bail!("batch {} is outside 1..=64", self.batch);
        }
        if self.max_input_tokens == 0 || self.max_new_tokens == 0 {
            bail!("the token limits must be at least one");
        }
        if self.max_input_tokens > most || self.max_new_tokens > most || self.positions() > most {
            bail!("the token limits exceed the model's {most} positions");
        }
        Ok(())
    }
}

/// A buffer or tensor inside a region.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Item {
    pub name: String,
    pub offset: u64,
    pub bytes: u64,
    /// How an assumed size was computed. Absent when the size was read from the checkpoint.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub formula: Option<String>,
}

/// Contiguous, page-rounded allocation in one tier.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Region {
    pub name: String,
    pub tier: u16,
    /// End of the last item, with the padding between items.
    pub bytes: u64,
    #[serde(skip, default)]
    pub items: Vec<Item>,
}

impl Region {
    fn new(name: &str, tier: TierId) -> Self {
        Self {
            name: name.to_owned(),
            tier: tier.0,
            bytes: 0,
            items: Vec::new(),
        }
    }

    fn push(&mut self, name: impl Into<String>, bytes: u64, formula: Option<String>) -> u64 {
        let offset = self.bytes.next_multiple_of(ALIGN);
        self.items.push(Item {
            name: name.into(),
            offset,
            bytes,
            formula,
        });
        self.bytes = offset + bytes;
        offset
    }

    /// Bytes the items asked for, without padding.
    pub fn requested(&self) -> u64 {
        self.items.iter().map(|i| i.bytes).sum()
    }
}

/// One copy from the checkpoint. Bytes are copied unchanged.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Copy {
    pub tensor: String,
    pub file: String,
    pub file_offset: u64,
    pub bytes: u64,
    pub region: String,
    pub region_offset: u64,
    pub tier: u16,
    /// First page, counted inside the tier's pool, and the offset in it. The copy runs on
    /// into the next pages. Both hold for a new pool only, see [`Layout::pool_topology`].
    /// Absent when no page size fits.
    pub page: Option<u64>,
    pub page_offset: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierUse {
    pub tier: u16,
    pub name: String,
    pub total_bytes: u64,
    pub headroom_bytes: u64,
    pub pages: u64,
    pub used_pages: u64,
    /// What the regions asked for. The rest of the used pages is padding.
    pub requested_bytes: u64,
    pub used_bytes: u64,
    /// Budget left outside a pool of `used_pages`. Such a pool has no free page itself.
    pub free_bytes: u64,
    pub short_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RegionPages {
    pub region: String,
    pub tier: u16,
    pub first_page: u64,
    pub pages: u64,
    pub requested_bytes: u64,
    /// Alignment between items plus the unused end of the last page.
    pub padding_bytes: u64,
}

/// The regions laid out with one page size.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Layout {
    pub page_bytes: u64,
    pub fits: bool,
    /// First region that runs past its tier's budget.
    pub overflowing_region: Option<String>,
    pub tiers: Vec<TierUse>,
    pub regions: Vec<RegionPages>,
    /// Experts whose bytes lie on more than one page. Kernels need the pages to be adjacent.
    pub experts_across_pages: u64,
}

impl Layout {
    /// `topology` cut down to the pages this layout uses, for the pool to load into.
    ///
    /// The page numbers hold for a new pool that allocates the regions in order. A pool that
    /// has released pages hands them out in another order, so a retry needs a new pool. A
    /// pool on the uncut topology would commit a tier's whole budget at its first use, which
    /// on the host means pinning tens of GiB for a small staging buffer. `None` when the
    /// layout does not fit.
    pub fn pool_topology(&self, topology: &TopologyProfile) -> Option<TopologyProfile> {
        if !self.fits {
            return None;
        }
        let mut cut = topology.clone();
        for need in &self.tiers {
            if need.used_bytes > 0
                && !cut
                    .tiers
                    .iter()
                    .any(|t| t.id.0 == need.tier && t.usable_bytes() >= need.used_bytes)
            {
                return None;
            }
        }
        for tier in &mut cut.tiers {
            let used = self.tiers.iter().find(|t| t.tier == tier.id.0);
            let used = used.map_or(0, |t| t.used_bytes);
            tier.headroom_bytes = tier.total_bytes.checked_sub(used)?;
        }
        Some(cut)
    }
}

/// A tier of the topology the plan was made for, used or not.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TierBudget {
    pub tier: u16,
    pub name: String,
    pub total_bytes: u64,
    pub headroom_bytes: u64,
}

/// Another way to place the model on the primary card, for comparison.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Alternative {
    pub name: String,
    pub primary_bytes: u64,
    pub budget_bytes: u64,
    pub short_bytes: u64,
    /// Why placement A was preferred.
    pub reason: String,
    pub note: String,
}

/// Bytes alive at once on the primary card.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Phase {
    pub name: String,
    pub weights: u64,
    pub state_and_caches: u64,
    pub workspace: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostUse {
    /// Left in the files and read through the page cache. Not pinned and not copied whole.
    pub mapped_bytes: u64,
    pub heap: Vec<Item>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Placement {
    pub schema: u32,
    pub plan: String,
    pub manifest_sha256: String,
    /// Where the budgets come from. A plan for a live node needs its own measurement.
    pub budget: String,
    pub topology: Vec<TierBudget>,
    pub limits: Limits,
    pub positions: u64,
    pub align: u64,
    pub regions: Vec<Region>,
    pub layouts: Vec<Layout>,
    /// Page size of the layout to load with: the fitting one that uses the fewest bytes.
    pub chosen_page_bytes: Option<u64>,
    pub alternatives: Vec<Alternative>,
    pub phases: Vec<Phase>,
    pub host: HostUse,
    /// State, caches, workspace and staging: every size that is computed, not read.
    pub assumed: Vec<Assumed>,
    pub copies: Vec<Copy>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Assumed {
    pub region: String,
    #[serde(flatten)]
    pub item: Item,
}

impl Placement {
    pub fn chosen(&self) -> Option<&Layout> {
        self.layouts
            .iter()
            .find(|l| Some(l.page_bytes) == self.chosen_page_bytes)
    }
}

/// Computes placement A. A plan that does not fit is still returned, with what is short.
pub fn plan(
    config: &Config,
    manifest: &Manifest,
    manifest_sha256: String,
    limits: Limits,
    topology: &TopologyProfile,
) -> Result<Placement> {
    let arena = Arena::Estimate;
    make_plan(config, manifest, manifest_sha256, limits, topology, arena)
}

/// How a plan sizes the memory of a running step.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Arena {
    /// Estimated buffers, for a plan made ahead of the runtime.
    Estimate,
    /// The fixed arena of the runtime, of so many bytes if they are given.
    Fixed(Option<u64>),
    /// As `Fixed`, with keys, values and index keys outside the plan.
    PagedKv(Option<u64>),
}

/// Live layout. All operator buffers share a fixed, reusable arena. Each sequence
/// keeps its residuals while the current layer runs one sequence at a time.
pub fn plan_with_workspace(
    config: &Config,
    manifest: &Manifest,
    manifest_sha256: String,
    limits: Limits,
    topology: &TopologyProfile,
) -> Result<Placement> {
    let arena = Arena::Fixed(None);
    make_plan(config, manifest, manifest_sha256, limits, topology, arena)
}

/// As [`plan_with_workspace`], for sessions that keep their KV arrays in a page pool. The caller
/// adds the size of that pool to the headroom of the card in `topology`.
pub fn plan_with_paged_kv(
    config: &Config,
    manifest: &Manifest,
    manifest_sha256: String,
    limits: Limits,
    topology: &TopologyProfile,
) -> Result<Placement> {
    let arena = Arena::PagedKv(None);
    make_plan(config, manifest, manifest_sha256, limits, topology, arena)
}

/// As [`plan_with_paged_kv`], with a workspace of `workspace` bytes. The one of the other plans has
/// room for the logits of every row of a chunk; a server, which only asks for those of the last
/// row, takes a fifth of it. A workspace that is too small ends the step that needs more with an error:
/// nothing is ever written past its end.
pub fn plan_with_paged_kv_in(
    config: &Config,
    manifest: &Manifest,
    manifest_sha256: String,
    limits: Limits,
    topology: &TopologyProfile,
    workspace: Option<u64>,
) -> Result<Placement> {
    let arena = Arena::PagedKv(workspace);
    make_plan(config, manifest, manifest_sha256, limits, topology, arena)
}

fn make_plan(
    config: &Config,
    manifest: &Manifest,
    manifest_sha256: String,
    limits: Limits,
    topology: &TopologyProfile,
    arena: Arena,
) -> Result<Placement> {
    let fixed = arena != Arena::Estimate;
    let paged = matches!(arena, Arena::PagedKv(_));
    let text = &config.text_config;
    limits.check(text)?;

    let mut dense = Region::new(DENSE, PRIMARY);
    let mut experts = Region::new(EXPERTS, PRIMARY);
    let (mut mapped_bytes, mut heap, mut copies) = (0, Vec::new(), Vec::new());
    for t in manifest.text() {
        let region = match t.role {
            Role::PleTable => {
                mapped_bytes += t.bytes;
                continue;
            }
            // Row IDs are computed on the host.
            Role::PleHashConstants => {
                heap.push(Item {
                    name: t.name.clone(),
                    offset: 0,
                    bytes: t.bytes,
                    formula: None,
                });
                continue;
            }
            Role::Expert | Role::ExpertScale => &mut experts,
            _ => &mut dense,
        };
        let region_offset = region.push(t.name.clone(), t.bytes, None);
        copies.push(copy_of(t, region, region_offset));
    }
    let history = limits.batch * (text.ngram_size - 1) * 8;
    heap.push(Item {
        name: "ple.token_history".into(),
        offset: 0,
        bytes: history,
        formula: Some(format!("B{} x {} x I64", limits.batch, text.ngram_size - 1)),
    });

    let state = recurrent_state(config, limits);
    let kv = kv_cache(text, limits, paged);
    let table_entries = tier(topology, PRIMARY)?.usable_bytes() / PageSize::Small2MiB.bytes();
    let workspace = if let Arena::Fixed(Some(bytes)) | Arena::PagedKv(Some(bytes)) = arena {
        let mut arena = Region::new(WORKSPACE, PRIMARY);
        arena.push("activations", bytes, Some("chosen".into()));
        arena
    } else if fixed {
        let mut arena = Region::new(WORKSPACE, PRIMARY);
        // Largest single operator holds all logits (496640 B/token). Reserve
        // another 158720 B/token for normalization, mixed activations and
        // transient holes, plus 1 MiB for alignment. Fail closed on exhaustion.
        arena.push(
            "activations",
            (1 << 20) + limits.max_input_tokens * (640 + 16 * limits.batch) * 1024,
            Some("1 MiB + N x (640 KiB + B x 16 KiB)".into()),
        );
        arena
    } else {
        workspace(text, limits, limits.max_input_tokens, table_entries)
    };
    let mut staging = Region::new("host.staging", HOST);
    staging.push("load", LOAD_STAGING, Some("chosen".into()));
    let row_bytes = text.ngram_heads() * text.ple_row_bytes();
    staging.push(
        "ple_rows",
        limits.batch * limits.max_input_tokens * row_bytes,
        Some(format!(
            "B{} x N{} x {row_bytes}",
            limits.batch, limits.max_input_tokens
        )),
    );

    let weights = dense.bytes + experts.bytes;
    let caches = state.bytes + kv.bytes;
    let decode = if fixed {
        workspace.bytes
    } else {
        self::workspace(text, limits, 1, table_entries).bytes
    };
    let phases = vec![
        Phase {
            name: "load".into(),
            weights,
            state_and_caches: 0,
            workspace: 0,
        },
        Phase {
            name: "prefill".into(),
            weights,
            state_and_caches: caches,
            workspace: workspace.bytes,
        },
        Phase {
            name: "decode".into(),
            weights,
            state_and_caches: caches,
            workspace: decode,
        },
    ];

    let regions = vec![dense, experts, state, kv, workspace, staging];
    let expert_ranges = expert_ranges(manifest, &regions[1]);
    let layouts = PAGE_SIZES
        .iter()
        .map(|&page| layout(&regions, &expert_ranges, topology, page))
        .collect::<Result<Vec<_>>>()?;
    let best = layouts
        .iter()
        .filter(|l| l.fits)
        .min_by_key(|l| l.tiers.iter().map(|t| t.used_bytes).sum::<u64>());
    if let Some(best) = best {
        for copy in &mut copies {
            let region = best.regions.iter().find(|r| r.region == copy.region);
            let first = region.expect("every region is laid out").first_page;
            copy.page = Some(first + copy.region_offset / best.page_bytes);
            copy.page_offset = Some(copy.region_offset % best.page_bytes);
        }
    }
    let used = best.map(|l| l.tiers[0].used_bytes);
    let alternatives = alternatives(&regions, &expert_ranges, mapped_bytes, topology, used)?;
    let assumed = regions
        .iter()
        .flat_map(|r| r.items.iter().map(|i| (r.name.as_str(), i)))
        .filter(|(_, i)| i.formula.is_some())
        .map(|(region, item)| Assumed {
            region: region.to_owned(),
            item: item.clone(),
        })
        .collect();
    Ok(Placement {
        schema: SCHEMA,
        plan: "A".into(),
        manifest_sha256,
        budget: if fixed {
            "measured device, fixed runtime workspace"
        } else {
            "reference topology, live measurement pending"
        }
        .into(),
        topology: topology
            .tiers
            .iter()
            .map(|t| TierBudget {
                tier: t.id.0,
                name: t.name.clone(),
                total_bytes: t.total_bytes,
                headroom_bytes: t.headroom_bytes,
            })
            .collect(),
        limits,
        positions: limits.positions(),
        align: ALIGN,
        chosen_page_bytes: best.map(|l| l.page_bytes),
        regions,
        layouts,
        alternatives,
        phases,
        host: HostUse { mapped_bytes, heap },
        assumed,
        copies,
    })
}

fn copy_of(t: &Entry, region: &Region, region_offset: u64) -> Copy {
    Copy {
        tensor: t.name.clone(),
        file: t.file.clone(),
        file_offset: t.file_offset,
        bytes: t.bytes,
        region: region.name.clone(),
        region_offset,
        tier: region.tier,
        page: None,
        page_offset: None,
    }
}

/// State that a step reads and replaces. Shapes as the reference run saved them.
fn recurrent_state(config: &Config, limits: Limits) -> Region {
    let (t, b) = (&config.text_config, limits.batch);
    let mut region = Region::new("state.recurrent", PRIMARY);
    let (heads, key, value) = (
        t.linear_num_value_heads,
        t.linear_key_head_dim,
        t.linear_value_head_dim,
    );
    let channels = 2 * t.linear_num_key_heads * key + heads * value;
    for (layer, kind) in t.layer_types.iter().enumerate() {
        if *kind == LayerType::LinearAttention {
            region.push(
                format!("layers.{layer}.delta"),
                b * heads * key * value * 4,
                Some(format!("B{b} x {heads} x {key} x {value} x F32")),
            );
            let kernel = t.linear_conv_kernel_dim;
            region.push(
                format!("layers.{layer}.conv"),
                b * channels * kernel * 2,
                Some(format!("B{b} x {channels} x {kernel} x BF16")),
            );
        }
        if layer == config.ple_layer() {
            // The convolution is dilated by the n-gram size.
            let (streams, length) = (
                t.hidden_size * t.hc_count,
                (t.ple_conv_kernel_size - 1) * t.ngram_size,
            );
            region.push(
                format!("layers.{layer}.ple_conv"),
                b * streams * length * 2,
                Some(format!("B{b} x {streams} x {length} x BF16")),
            );
        }
    }
    region
}

/// Keys, values and the indexer's compressed keys of the attention layers. With `paged` only the
/// unfinished index groups, which a session rewrites in place.
fn kv_cache(t: &TextConfig, limits: Limits, paged: bool) -> Region {
    let (b, p) = (limits.batch, limits.positions());
    let mut region = Region::new("cache.kv", PRIMARY);
    let (groups, dim) = (
        p.div_ceil(t.indexer_compress_ratio),
        t.indexer_kv_heads * t.indexer_head_dim,
    );
    let rope = (t.head_dim as f64 * t.rope_parameters.partial_rotary_factor) as u64;
    for (layer, kind) in t.layer_types.iter().enumerate() {
        if *kind != LayerType::FullAttention {
            continue;
        }
        if !paged {
            for part in ["keys", "values"] {
                region.push(
                    format!("layers.{layer}.{part}"),
                    b * t.num_key_value_heads * p * t.head_dim * 2,
                    Some(format!(
                        "B{b} x {} x P{p} x {} x BF16",
                        t.num_key_value_heads, t.head_dim
                    )),
                );
            }
            region.push(
                format!("layers.{layer}.indexer_keys"),
                b * groups * dim * 2,
                Some(format!(
                    "B{b} x ceil(P{p}/{}) x {dim} x BF16",
                    t.indexer_compress_ratio
                )),
            );
        }
        region.push(
            format!("layers.{layer}.indexer_tail"),
            b * t.indexer_compress_ratio * (dim + 2 * rope) * 2,
            Some(format!(
                "B{b} x {} x ({dim} + 2 x {rope}) x BF16",
                t.indexer_compress_ratio
            )),
        );
    }
    region
}

/// Estimated temporary buffers of a step over `n` tokens, not a bound: the kernels decide.
/// Values count as F32, although the model mostly uses BF16, and buffers inside a block are
/// not reused. Masks and rotary tables are left out. The scratch memory of a matrix library
/// is unknown until one is chosen and must come out of the headroom.
fn workspace(t: &TextConfig, limits: Limits, n: u64, page_table_entries: u64) -> Region {
    let (b, p, h) = (limits.batch, limits.positions(), t.hidden_size);
    let streams = h * t.hc_count;
    let tokens = b * n;
    let qkv = 2 * t.linear_num_key_heads * t.linear_key_head_dim
        + t.linear_num_value_heads * t.linear_value_head_dim;
    let values = t.linear_num_value_heads * t.linear_value_head_dim;
    let query = t.num_attention_heads * t.head_dim;
    let kv = t.num_key_value_heads * t.head_dim;
    let indexer = (t.indexer_n_heads + t.indexer_kv_heads) * t.indexer_head_dim;
    let groups = p.div_ceil(t.indexer_compress_ratio);

    // The reference runs the delta rule over chunks of 64 padded tokens. It holds five buffers
    // of key width, four of value width and three chunk-square matrices per head.
    const CHUNK: u64 = 64;
    let rule = t.linear_num_value_heads
        * (5 * t.linear_key_head_dim + 4 * t.linear_value_head_dim + 3 * CHUNK);
    let deltanet = tokens * (2 * qkv + 2 * values + 2 * t.linear_num_value_heads) * 4
        + b * n.next_multiple_of(CHUNK) * rule * 4;
    // The indexer scores every group per head and then picks up to `p` I64 positions.
    let picks = groups * (t.indexer_n_heads + 1) + 2 * p;
    let attention = tokens * (3 * query + 2 * kv + indexer + picks + t.num_attention_heads * p) * 4;
    let experts = tokens
        * (t.num_experts_per_tok * (2 * h + 3 * t.moe_intermediate_size)
            + t.num_experts
            + 3 * t.shared_expert_intermediate_size
            + h)
        * 4;
    let ple = tokens * (t.ple_embed_dim + 3 * streams + h) * 4;
    let scratch = deltanet.max(attention).max(experts).max(ple);

    let mut region = Region::new(WORKSPACE, PRIMARY);
    let per_token = |width: u64| Some(format!("B{b} x N{n} x {width} x F32"));
    region.push(
        "residual_streams",
        tokens * 2 * streams * 4,
        per_token(2 * streams),
    );
    let mix = streams + t.hc_lowrank + 2 * h;
    region.push("hyper_connection", tokens * mix * 4, per_token(mix));
    region.push(
        "block_scratch",
        scratch,
        Some(format!(
            "max of deltanet {deltanet}, attention {attention}, experts {experts}, ple {ple} at N{n}"
        )),
    );
    region.push(
        "logits",
        b * t.vocab_size * 4,
        Some(format!("B{b} x {} x F32", t.vocab_size)),
    );
    region.push(
        "page_table",
        page_table_entries * 16,
        Some(format!("{page_table_entries} pages x 16")),
    );
    region
}

/// First byte and end of every expert, matrices and scales together.
fn expert_ranges(manifest: &Manifest, region: &Region) -> Vec<(u64, u64)> {
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    let mut last = None;
    let entries = manifest
        .text()
        .filter(|t| matches!(t.role, Role::Expert | Role::ExpertScale));
    for (t, item) in entries.zip(&region.items) {
        debug_assert_eq!(t.name, item.name);
        let end = item.offset + item.bytes;
        if last == Some((t.layer, t.expert)) {
            ranges.last_mut().expect("an expert is open").1 = end;
        } else {
            ranges.push((item.offset, end));
            last = Some((t.layer, t.expert));
        }
    }
    ranges
}

fn tier(topology: &TopologyProfile, id: TierId) -> Result<&rllm_pool::TierDescriptor> {
    topology.tier(id).ok_or_else(|| {
        CheckpointError::Invalid(format!("placement A needs {id}, which is not available"))
    })
}

fn layout(
    regions: &[Region],
    experts: &[(u64, u64)],
    topology: &TopologyProfile,
    page: PageSize,
) -> Result<Layout> {
    let page_bytes = page.bytes();
    let (mut tiers, mut placed, mut overflowing_region) = (Vec::new(), Vec::new(), None);
    for id in [PRIMARY, HOST] {
        let descriptor = tier(topology, id)?;
        let pages = descriptor.usable_bytes() / page_bytes;
        let (mut used_pages, mut requested_bytes) = (0, 0);
        for region in regions.iter().filter(|r| r.tier == id.0) {
            let need = page.pages_for_bytes(region.bytes) as u64;
            placed.push(RegionPages {
                region: region.name.clone(),
                tier: id.0,
                first_page: used_pages,
                pages: need,
                requested_bytes: region.requested(),
                padding_bytes: need * page_bytes - region.requested(),
            });
            used_pages += need;
            requested_bytes += region.requested();
            if used_pages > pages && overflowing_region.is_none() {
                overflowing_region = Some(region.name.clone());
            }
        }
        tiers.push(TierUse {
            tier: id.0,
            name: descriptor.name.clone(),
            total_bytes: descriptor.total_bytes,
            headroom_bytes: descriptor.headroom_bytes,
            pages,
            used_pages,
            requested_bytes,
            used_bytes: used_pages * page_bytes,
            free_bytes: pages.saturating_sub(used_pages) * page_bytes,
            short_bytes: used_pages.saturating_sub(pages) * page_bytes,
        });
    }
    let layout = Layout {
        page_bytes,
        fits: overflowing_region.is_none(),
        overflowing_region,
        tiers,
        regions: placed,
        experts_across_pages: experts
            .iter()
            .filter(|(start, end)| start / page_bytes != (end - 1) / page_bytes)
            .count() as u64,
    };
    if layout.fits {
        allocate(regions, &layout, topology, page)?;
    }
    Ok(layout)
}

/// Runs the plan through a new pool of exactly the planned size and checks that it hands out
/// the planned pages. Tensors cross page boundaries, so a region's pages must be adjacent.
fn allocate(
    regions: &[Region],
    layout: &Layout,
    topology: &TopologyProfile,
    page: PageSize,
) -> Result<()> {
    let pool_error = |err| CheckpointError::Invalid(format!("pool allocator: {err}"));
    let cut = layout.pool_topology(topology);
    let cut = cut.ok_or_else(|| CheckpointError::Invalid("the layout does not fit".into()))?;
    let mut pool =
        PagedPoolAllocator::new(MockPoolBackend::new(), &cut, page).map_err(pool_error)?;
    let mut held = Vec::new();
    for want in &layout.regions {
        let region = regions
            .iter()
            .find(|r| r.name == want.region)
            .expect("a planned region");
        let strategy = ShardingStrategy::PinnedSingleTier {
            tier: TierId(region.tier),
        };
        let flags = if region.name == EXPERTS {
            ResidencyFlags::QUANT_FP8
        } else {
            ResidencyFlags::PINNED
        };
        let tensor =
            VirtualTensor::allocate(&mut pool, &region.name, region.bytes, flags, strategy)
                .map_err(pool_error)?;
        let planned = want.first_page..want.first_page + want.pages;
        if !tensor
            .pages()
            .iter()
            .map(|p| u64::from(p.page_index))
            .eq(planned)
        {
            bail!(
                "pool allocator: {} did not get the planned pages",
                region.name
            );
        }
        held.push(tensor);
    }
    for tier in &layout.tiers {
        let stats = pool.stats();
        let committed = stats.iter().find(|s| s.tier_id.0 == tier.tier);
        if committed.map(|s| s.committed_bytes) != Some(tier.used_bytes) {
            bail!("pool allocator: {} commits more than the plan", tier.name);
        }
    }
    for mut tensor in held {
        tensor.release(&mut pool).map_err(pool_error)?;
    }
    Ok(())
}

fn alternatives(
    regions: &[Region],
    experts: &[(u64, u64)],
    table_bytes: u64,
    topology: &TopologyProfile,
    chosen_bytes: Option<u64>,
) -> Result<Vec<Alternative>> {
    let mut list = Vec::new();
    let mut add =
        |name: String, page: PageSize, expert_pages: u64, extra: u64, note: &str| -> Result<()> {
            let bytes = page.bytes();
            let others: u64 = regions
                .iter()
                .filter(|r| r.tier == PRIMARY.0 && r.name != EXPERTS)
                .map(|r| page.pages_for_bytes(r.bytes) as u64)
                .sum();
            let primary_bytes =
                (others + expert_pages + page.pages_for_bytes(extra) as u64) * bytes;
            let budget_bytes = tier(topology, PRIMARY)?.usable_bytes() / bytes * bytes;
            let short_bytes = primary_bytes.saturating_sub(budget_bytes);
            let reason = match chosen_bytes {
                _ if short_bytes > 0 => format!("does not fit, {short_bytes} bytes short"),
                Some(chosen) => format!(
                    "fits, but takes {} bytes more",
                    primary_bytes.saturating_sub(chosen)
                ),
                None => "fits on the primary card, but the plan does not fit".into(),
            };
            list.push(Alternative {
                name,
                primary_bytes,
                budget_bytes,
                short_bytes,
                reason,
                note: note.to_owned(),
            });
            Ok(())
        };
    let packed = regions
        .iter()
        .find(|r| r.name == EXPERTS)
        .expect("experts")
        .bytes;
    for page in PAGE_SIZES {
        let pages = experts
            .iter()
            .map(|(s, e)| page.pages_for_bytes(e - s) as u64)
            .sum();
        let name = format!("every expert starts a {} MiB page", page.bytes() >> 20);
        add(
            name,
            page,
            pages,
            0,
            "no expert needs adjacent pages beyond its own",
        )?;
    }
    let small = PageSize::Small2MiB;
    let pages = |bytes| small.pages_for_bytes(bytes) as u64;
    add(
        "experts expanded to BF16".into(),
        small,
        pages(2 * packed),
        0,
        "upper bound: scales are doubled too",
    )?;
    add(
        "PLE table on the primary card".into(),
        small,
        pages(packed),
        table_bytes,
        "the table stays FP8",
    )?;
    Ok(list)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn items_are_aligned_and_may_cross_a_page_boundary() {
        let page = PageSize::Small2MiB.bytes();
        let mut region = Region::new(DENSE, PRIMARY);
        assert_eq!(region.push("to the edge", page - 1, None), 0);
        // One byte short of the page, so the next aligned start is the page itself.
        assert_eq!(region.push("next page", 2, None), page);
        assert_eq!(region.push("after two bytes", 1, None), page + ALIGN);
        assert_eq!(region.push("across", page, None), page + 2 * ALIGN);
        assert_eq!(region.bytes, 2 * page + 2 * ALIGN);
        assert_eq!(region.requested(), 2 * page + 2);

        let topology = TopologyProfile::reference_blackwell_48_16_64();
        let experts = [
            (0, page - 1),
            (page, page + 2),
            (page + 512, 2 * page + 512),
        ];
        let layout = layout(&[region], &experts, &topology, PageSize::Small2MiB).unwrap();
        assert!(layout.fits);
        assert_eq!(layout.regions[0].pages, 3);
        assert_eq!(layout.regions[0].padding_bytes, page - 2);
        assert_eq!(layout.experts_across_pages, 1);
    }

    #[test]
    fn limits_outside_the_model_are_refused() {
        let config = Config::parse(include_bytes!("../tests/qwen4-35b-a3b.config.json")).unwrap();
        let check = |batch, max_input_tokens, max_new_tokens| {
            let limits = Limits {
                batch,
                max_input_tokens,
                max_new_tokens,
            };
            limits.check(&config.text_config).is_ok()
        };
        assert!(check(1, 128, 2) && check(1, 1_048_575, 1));
        assert!(!check(0, 128, 2) && !check(65, 128, 2) && !check(1, 0, 2) && !check(1, 128, 0));
        assert!(!check(1, 1_048_576, 1) && !check(1, u64::MAX, 2) && !check(1, 2, u64::MAX));
    }
}
