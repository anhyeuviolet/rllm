//! What a server can know from the files alone, before anything loads: the KV pages that its card has
//! room for at the very most, and the least that its store has to hold. Both err on the side of the
//! server: whatever they refuse is refused after the load too.
use super::*;
use crate::prefix::{BLOCK, PrefixStore};
use rllm_checkpoint::placement::Layout;
use rllm_pool::TopologyProfile;

/// The most KV pages of 2 MiB that [`Model::open_on`] takes when nobody says how many, on a card of
/// `total` bytes with nothing else on it, not even the context of this process: by the plan that it
/// makes itself, for `sessions` sessions of up to `positions` tokens. What other programs hold makes
/// them fewer, never more, and so does the MTP layer, which is not counted.
pub fn most_pages(
    manifest_dir: &Path,
    sessions: usize,
    positions: usize,
    workspace: Option<u64>,
    total: u64,
) -> Result<usize> {
    let (manifest, _) = read_manifest_and_placement(manifest_dir)?;
    most_pages_of(&manifest, sessions, positions, workspace, total)
}

fn most_pages_of(
    manifest: &Manifest,
    sessions: usize,
    positions: usize,
    workspace: Option<u64>,
    total: u64,
) -> Result<usize> {
    let mut topology = TopologyProfile::reference_blackwell_48_16_64();
    let card = &mut topology.tiers[0];
    (card.total_bytes, card.headroom_bytes) = (total, rllm_cuda::CARD_HEADROOM.min(total));
    // Never the reason here: what the host has free may be more at the next start.
    let host = &mut topology.tiers[2];
    (host.total_bytes, host.headroom_bytes) = (1 << 40, 0);
    let limits = limits_for(sessions, positions);
    let config = &manifest.config;
    let plan = plan_with_paged_kv_in(
        config,
        manifest,
        String::new(),
        limits,
        &topology,
        workspace,
    )?;
    let free = plan.chosen().map_or(0, |l| l.tiers[0].free_bytes);
    Ok(default_pages(free, kv::PAGE, usize::MAX))
}

/// The bytes that a prompt of `tokens` tokens takes in the kept prefixes at the least: its blocks, with
/// those of the MTP layer if there is a `layer`. The states are left out, some 65 MB each, whose size
/// only a loaded model knows: [`Model::kept_need`] is a little more.
pub fn kept_least(
    checkpoint: &Path,
    format: &KvFormat,
    tokens: usize,
    layer: bool,
) -> Result<usize> {
    let config = std::fs::read(checkpoint.join("config.json"))?;
    let config = rllm_checkpoint::qwen4::Config::parse(&config)?;
    kept_least_of(&config.text_config, format, tokens, layer)
}

pub(super) fn kept_least_of(
    text: &TextConfig,
    format: &KvFormat,
    tokens: usize,
    layer: bool,
) -> Result<usize> {
    let block = |text: &TextConfig| -> Result<usize> {
        let layout = kv::layout(text, MAX_POSITIONS as u64, format)?;
        let arrays = (0..layout.arrays()).map(|i| layout.array(i));
        let bytes = arrays.map(|a| BLOCK as u64 / a.unit_tokens * a.unit_bytes);
        Ok(bytes.sum::<u64>() as usize)
    };
    let mut one = text.clone();
    one.layer_types = vec![LayerType::FullAttention];
    let beside = if layer { block(&one)? } else { 0 };
    let blocks = tokens.saturating_sub(1) / BLOCK;
    Ok(PrefixStore::need(blocks, block(text)? + beside, 0))
}

/// Why none of `layouts` fits, by the memory that is short: the card, where the model and its `pages`
/// KV pages go, or that of the host, through which the model loads.
pub(super) fn short_of(layouts: &[Layout], pages: usize) -> String {
    let short = |l: &Layout, card: bool| -> u64 {
        let tiers = l.tiers.iter().filter(|t| (t.tier == 0) == card);
        tiers.map(|t| t.short_bytes).sum()
    };
    let least = |card| layouts.iter().map(|l| short(l, card)).min().unwrap_or(0);
    let (card, host) = (least(true), least(false));
    let mib = |bytes: u64| bytes.div_ceil(1 << 20);
    let mut why = Vec::new();
    if card > 0 || host == 0 {
        why.push(format!(
            "the model and {pages} KV pages of 2 MiB {NO_ROOM}: {} MiB are missing",
            mib(card)
        ));
    }
    if host > 0 {
        why.push(format!(
            "the buffers that the model loads through {NO_HOST_ROOM}: {} MiB of it are missing",
            mib(host)
        ));
    }
    why.join("; ")
}

#[cfg(test)]
mod tests {
    use super::{super::band_budget::tests::real, *};
    use crate::kv_format::{FP4B, FP8};

    /// The main card of the reference machine, as CUDA counts it.
    const CARD: u64 = 48_403 << 20;

    /// A session of 1,048,576 tokens never fits the card in FP8, which takes 5,480 pages, and does
    /// in 4 bits, which take 3,200. Three sessions of 262,144 tokens in FP8 do too.
    #[test]
    fn a_card_with_nothing_on_it_has_room_for_so_many_pages_at_the_most() {
        let manifest = real();
        let most = |sessions, positions, workspace, total| {
            most_pages_of(&manifest, sessions, positions, workspace, total).unwrap()
        };
        let service = Some(512 << 20);
        let long = most(4, MAX_POSITIONS, service, CARD);
        // With the workspace that the service asks for, and with the default one.
        assert_eq!([long, most(4, MAX_POSITIONS, None, CARD)], [4_608, 4_159]);
        // The pages do not depend on how long a session may be, and one MiB of the card more or of
        // the workspace less is one MiB for them.
        assert_eq!(long, most(4, DEFAULT_POSITIONS, service, CARD));
        assert_eq!(
            long + 50,
            most(4, MAX_POSITIONS, service, CARD + (100 << 20))
        );
        assert_eq!(long - 50, most(4, MAX_POSITIONS, Some(612 << 20), CARD));
        assert!(most(1, MAX_POSITIONS, service, CARD) >= long);
        // A card that the model alone does not fit.
        for total in [0, 1 << 30, 30 << 30] {
            assert_eq!(most(4, DEFAULT_POSITIONS, service, total), 0);
        }
    }

    /// The bytes of a block with the part of the MTP layer, as measured.
    #[test]
    fn a_prompt_takes_its_blocks_of_the_store_at_the_least() {
        let config = real().config.text_config;
        for (format, block) in [(&FP8, 24_690_688), (&FP4B, 14_417_920)] {
            let of = |tokens, layer| kept_least_of(&config, format, tokens, layer).unwrap();
            let with = PrefixStore::need(511, block, 0);
            assert_eq!(of(MAX_POSITIONS, true), with, "{format}");
            assert!(of(MAX_POSITIONS, false) < with);
            assert_eq!(of(BLOCK, true), 0);
            assert_eq!(of(BLOCK + 1, true), PrefixStore::need(1, block, 0));
        }
    }

    #[test]
    fn a_model_that_does_not_fit_says_which_memory_is_short() {
        use rllm_checkpoint::placement::TierUse;
        let layout = |card: u64, host: u64| Layout {
            page_bytes: 2 << 20,
            fits: false,
            overflowing_region: None,
            tiers: [(0, card), (2, host)]
                .map(|(tier, mib)| TierUse {
                    tier,
                    name: "a tier".into(),
                    total_bytes: 0,
                    headroom_bytes: 0,
                    pages: 0,
                    used_pages: 0,
                    requested_bytes: 0,
                    used_bytes: 0,
                    free_bytes: 0,
                    short_bytes: mib << 20,
                })
                .into(),
            regions: Vec::new(),
            experts_across_pages: 0,
        };
        let card = "the model and 9 KV pages of 2 MiB do not fit the card: 5 MiB are missing";
        let host = "the buffers that the model loads through do not fit the memory of the host: \
                    7 MiB of it are missing";
        let of = |layouts: &[Layout]| short_of(layouts, 9);
        assert_eq!(of(&[layout(5, 0), layout(6, 0)]), card);
        assert_eq!(of(&[layout(0, 7), layout(0, 16)]), host);
        assert_eq!(of(&[layout(5, 7)]), format!("{card}; {host}"));
    }
}
