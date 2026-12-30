//! The memory that a band of layers takes on the card of its front, before it is loaded.
use super::*;
use rllm_pool::TopologyProfile;
use std::fmt;

/// What the driver takes on the card of a band beside the pool of its regions and its mapped KV:
/// the context, the kernels, the recorded graphs and the buffers of the streams. Measured once, on
/// the second card of the reference machine (band of 10 layers, FP8, one prompt of 255,000 tokens,
/// `rllm-front pipe`): the peak of nvidia-smi was 11,950 MiB, of which `POOL tier=0
/// committed=11410604032` and 270 mapped KV pages of 2 MiB were the band's. `FRONT PEER PEAK
/// kv=566235136` there counts the 4,096 bytes of the `cache.kv` region beside the 566,231,040 of
/// the pages. 12,530,483,200 - 11,410,604,032 - 566,231,040 = 553,648,128 bytes, 528 MiB and 4 KiB.
/// nvidia-smi counts in MiB.
pub const DRIVER_BYTES: u64 = 553_648_128;

/// What the card keeps for other work by default, as `--front-reserve-mib` of the server.
pub const RESERVE_BYTES: u64 = 2700 << 20;

/// What one context of this process takes on a card, as CUDA counts it: the total less what
/// `cuMemGetInfo` says is free right after the context was made, on a card that nothing else held.
/// Measured on the second card of the reference machine: 16,611,278,848 - 16,161,177,600 =
/// 450,101,248 bytes, 429.25 MiB. Part of [`DRIVER_BYTES`].
pub const CONTEXT_BYTES: u64 = 450_101_248;

/// Whether a band fits a card, or why not: too small whatever is free, or busy now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fit {
    /// It fits, and the card has this many bytes left past the band and the reserve.
    Fits { spare: u64 },
    /// The card less the reserve is smaller than the band: it never fits.
    TooSmall,
    /// The card is large enough, but others hold so much of it that the band does not fit now:
    /// short by `short` bytes.
    Busy { short: u64 },
}

/// The pages of the pool and of the KV pool.
const PAGE: u64 = 2 << 20;

/// The peak that a band is expected to reach on its card, in bytes, by part.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BandBudget {
    /// The tensors of the band that the card holds: its layers and the embedding, as the manifest
    /// sizes them.
    pub weights: u64,
    /// The regions of the plan on the card, each on whole pages of 2 MiB: the weights with the
    /// padding between them, the recurrent state, the fixed workspace and the small KV region.
    /// What the pool commits.
    pub regions: u64,
    /// Of `regions`, the workspace and the state.
    pub workspace: u64,
    pub state: u64,
    /// The KV pages of one session of `positions` tokens. The band holds one prompt at a time.
    pub kv: u64,
    pub kv_pages: usize,
    pub positions: usize,
    /// [`DRIVER_BYTES`].
    pub driver: u64,
}

impl BandBudget {
    /// The band of layers `0..k` of the model of `manifest`, keeping its keys and values in
    /// `format` for one session of up to `positions` tokens, prompt and answer together.
    pub fn of(manifest: &Manifest, k: usize, positions: usize, format: &KvFormat) -> Result<Self> {
        check_band(k)?;
        let band = band_manifest(manifest, k)?;
        let limits = limits_for(1, positions);
        let topology = TopologyProfile::reference_blackwell_48_16_64();
        let plan = plan_with_paged_kv(&band.config, &band, String::new(), limits, &topology)?;
        let on_card = || plan.regions.iter().filter(|r| r.tier == 0);
        let pages = |bytes: u64| bytes.div_ceil(PAGE) * PAGE;
        let region = |name: &str| on_card().filter(|r| r.name == name).map(|r| r.bytes).sum();
        let t = &band.config.text_config;
        let (kv_pages, page_bytes) = match kv_layout(t, limits.positions(), format)? {
            Some(layout) => (layout.pages(limits.positions()), layout.page_bytes()),
            None => (0, PAGE),
        };
        let weights = plan.copies.iter().map(|c| c.bytes).sum();
        Ok(Self {
            weights,
            regions: on_card().map(|r| pages(r.bytes)).sum(),
            workspace: region("workspace"),
            state: region("state.recurrent"),
            kv: kv_pages as u64 * page_bytes,
            kv_pages,
            positions,
            driver: DRIVER_BYTES,
        })
    }

    /// The peak that the card is expected to reach.
    pub fn total(&self) -> u64 {
        self.regions + self.kv + self.driver
    }

    /// Refuses a band whose peak runs past a card of `card` bytes that keeps `reserve` for other
    /// work.
    pub fn check(&self, card: u64, reserve: u64) -> Result<()> {
        let room = card.saturating_sub(reserve);
        if self.total() <= room {
            return Ok(());
        }
        let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
        Err(RuntimeError::Invalid(format!(
            "the band needs {} bytes, {:.0} MiB, at its peak ({:.0} of weights, state and \
             workspace, {:.0} of KV for {} tokens, {:.0} for the driver), and a card of {:.0} MiB \
             that keeps {:.0} for other work has room for {room} bytes: {} MiB are missing",
            self.total(),
            mib(self.total()),
            mib(self.regions),
            mib(self.kv),
            self.positions,
            mib(self.driver),
            mib(card),
            mib(reserve),
            (self.total() - room).div_ceil(1 << 20),
        )))
    }

    /// What a card needs, in the unit of [`rllm_cuda::card_memory`]: a card of `total` bytes, of
    /// which `free` are free with a context of this process on it, fits the band and `reserve` when
    /// `free + CONTEXT_BYTES >= total() + reserve`. The context that asked is counted once: it is
    /// in [`DRIVER_BYTES`], and `free` lacks it. A card that fails [`BandBudget::check`] with its
    /// total is too small, whatever is free.
    pub fn fit(&self, total: u64, free: u64, reserve: u64) -> Fit {
        let need = self.total().saturating_add(reserve);
        if self.check(total, reserve).is_err() {
            return Fit::TooSmall;
        }
        let have = free.saturating_add(CONTEXT_BYTES);
        match have.checked_sub(need) {
            Some(spare) => Fit::Fits { spare },
            None => Fit::Busy { short: need - have },
        }
    }
}

impl fmt::Display for BandBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "total={} weights={} regions={} workspace={} state={} kv={} kv_pages={} positions={} \
             driver={}",
            self.total(),
            self.weights,
            self.regions,
            self.workspace,
            self.state,
            self.kv,
            self.kv_pages,
            self.positions,
            self.driver
        )
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::kv_format::{FORMATS, FP4B, FP8};
    use rllm_checkpoint::{
        manifest::Entry,
        qwen4::{Config, PleTable, Role},
        safetensors::tensor_bytes,
    };

    /// The manifest of the real checkpoint as far as a plan reads it: every tensor of the text
    /// model with its size, from the real `config.json`.
    pub(in super::super) fn real() -> Manifest {
        let config = Config::parse(include_bytes!(
            "../../../rllm-checkpoint/tests/qwen4-35b-a3b.config.json"
        ))
        .expect("the real config");
        let tensors = config.text_tensors(1 << 20).into_iter().map(|t| Entry {
            bytes: tensor_bytes(t.dtype, &t.shape).expect("a size"),
            name: t.name,
            role: t.role,
            layer: t.layer,
            expert: t.expert,
            dtype: t.dtype,
            shape: t.shape,
            file: String::new(),
            offset: 0,
            file_offset: 0,
            scale: None,
        });
        let ple_table = PleTable {
            multipliers: Vec::new(),
            head_rows: Vec::new(),
            head_offsets: Vec::new(),
            used_rows: 0,
            shards: 0,
            rows_per_shard: 0,
            row_bytes: 0,
        };
        Manifest {
            schema: 1,
            repo: None,
            shards_hashed: false,
            files: Vec::new(),
            config,
            ple_table,
            totals: Default::default(),
            tensors: tensors.collect(),
        }
    }

    /// The weights and the KV of the budget are the sizes of the manifest and of the KV pages to
    /// the byte, and for the band that [`DRIVER_BYTES`] was measured with they are what it loaded
    /// and mapped.
    #[test]
    fn the_budget_of_a_band_is_the_sizes_of_its_manifest_and_pages() {
        let manifest = real();
        for k in [2, 10, 20] {
            for format in FORMATS {
                let budget = BandBudget::of(&manifest, k, DEFAULT_POSITIONS, format).unwrap();
                let band = band_manifest(&manifest, k).unwrap();
                let card = |role: Role| !matches!(role, Role::PleTable | Role::PleHashConstants);
                let tensors: u64 = band.text().filter(|t| card(t.role)).map(|t| t.bytes).sum();
                assert_eq!(budget.weights, tensors, "k={k} {format}");
                let t = &band.config.text_config;
                let layout = kv_layout(t, DEFAULT_POSITIONS as u64, format).unwrap();
                let kv = layout.map_or(0, |l| {
                    l.pages(DEFAULT_POSITIONS as u64) as u64 * l.page_bytes()
                });
                assert_eq!(budget.kv, kv, "k={k} {format}");
                assert_eq!(budget.kv == 0, k <= 3, "k={k}: QSA layers are 3, 7, ...");
                assert!(budget.regions >= budget.weights + budget.workspace + budget.state);
                assert_eq!(budget.regions % PAGE, 0);
                assert_eq!(budget.total(), budget.regions + budget.kv + DRIVER_BYTES);
                println!("BAND BUDGET k={k} {format} {budget}");
            }
        }
        // Band 10, FP8, one prompt of 255,000 tokens, as `rllm-front pipe` printed it.
        let budget = BandBudget::of(&manifest, 10, 255_000, &FP8).unwrap();
        assert_eq!(budget.weights, 10_010_851_330, "RESIDENT bytes");
        assert_eq!(budget.regions, 11_410_604_032, "POOL tier=0 committed");
        assert_eq!(budget.state, 17_448_960, "REGION state.recurrent");
        assert_eq!(budget.workspace, 1_376_780_288, "REGION workspace");
        assert_eq!(
            (budget.kv_pages, budget.kv),
            (270, 566_231_040),
            "FRONT PEER PEAK kv - 4096"
        );
        assert_eq!(budget.total(), 11_950 << 20, "the peak of nvidia-smi");
    }

    /// What the context changes of the band is its KV: at 1,048,576 tokens a band of 10 layers no
    /// longer fits the 15,843 MiB of the second card of the reference machine beside the reserve in
    /// FP8, and does in 4 bits.
    #[test]
    fn a_band_for_a_million_tokens_fits_the_second_card_in_4_bits_only() {
        let card = 16_611_278_848;
        let of = |positions, format| BandBudget::of(&real(), 10, positions, format).unwrap();
        for (format, mib, fits) in [(&FP8, 13_602, false), (&FP4B, 12_690, true)] {
            let long = of(MAX_POSITIONS, format);
            assert_eq!(long.total().div_ceil(1 << 20), mib, "{format}");
            assert_eq!(long.check(card, RESERVE_BYTES).is_ok(), fits, "{format}");
            let short = of(DEFAULT_POSITIONS, format);
            assert!(short.check(card, RESERVE_BYTES).is_ok());
            assert_eq!(long.total() - long.kv, short.total() - short.kv);
        }
    }

    #[test]
    fn a_band_that_runs_past_the_card_is_refused() {
        let budget = BandBudget::of(&real(), 10, DEFAULT_POSITIONS, &FP8).unwrap();
        let card = budget.total() + RESERVE_BYTES;
        budget.check(card, RESERVE_BYTES).unwrap();
        let err = budget
            .check(card - 1, RESERVE_BYTES)
            .unwrap_err()
            .to_string();
        assert!(err.contains("the band needs"), "{err}");
        assert!(err.ends_with(": 1 MiB are missing"), "{err}");
        assert!(budget.check(u64::MAX, u64::MAX).is_err());
    }

    /// The numbers of the second card of the reference machine: about 1,183 MiB spare on an empty
    /// card, counting the context once.
    #[test]
    fn a_card_fits_the_band_by_what_is_free_counting_the_context_once() {
        let budget = BandBudget::of(&real(), 10, 262_064, &FP8).unwrap();
        assert_eq!(
            budget.total(),
            12_538_871_808,
            "BAND BUDGET total as the server printed it"
        );
        let (total, free) = (16_611_278_848, 16_161_177_600);
        let Fit::Fits { spare } = budget.fit(total, free, RESERVE_BYTES) else {
            panic!("the empty card fits");
        };
        assert_eq!(spare, free + CONTEXT_BYTES - budget.total() - RESERVE_BYTES);
        assert_eq!(spare >> 20, 1183);
        // Another process holds what is spare and one byte more.
        let busy = budget.fit(total, free - spare - 1, RESERVE_BYTES);
        assert_eq!(busy, Fit::Busy { short: 1 });
        assert_eq!(
            budget.fit(total, free - spare, RESERVE_BYTES),
            Fit::Fits { spare: 0 }
        );
        // A reserve that leaves less than the band is too small whatever is free.
        let reserve = total - budget.total() + 1;
        assert_eq!(budget.fit(total, total, reserve), Fit::TooSmall);
        assert_eq!(budget.fit(total, 0, 15_000 << 20), Fit::TooSmall);
    }
}
