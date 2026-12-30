//! Writes `manifest.json`, `placement.json` and `placement.md`. The same inputs give the same
//! bytes: no times, no absolute paths.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};

use rllm_pool::{Qwen4ModelConfig, TopologyProfile};

use crate::manifest::{Manifest, fresh, hex};
use crate::placement::{Layout, Limits, Placement, plan, plan_with_workspace};
use crate::qwen4::{Config, Role};
use crate::{CheckpointError, Result};

/// Plans against `topology` and writes the three products into `out`.
pub fn write(
    out: &Path,
    config: &Config,
    manifest: &Manifest,
    limits: Limits,
    topology: &TopologyProfile,
) -> Result<Placement> {
    write_products(out, config, manifest, limits, topology, false)
}

/// As [`write`], for a `topology` measured on this machine and the runtime's fixed workspace.
pub fn write_live(
    out: &Path,
    config: &Config,
    manifest: &Manifest,
    limits: Limits,
    topology: &TopologyProfile,
) -> Result<Placement> {
    write_products(out, config, manifest, limits, topology, true)
}

fn write_products(
    out: &Path,
    config: &Config,
    manifest: &Manifest,
    limits: Limits,
    topology: &TopologyProfile,
    live: bool,
) -> Result<Placement> {
    let manifest_json = to_json(manifest);
    let hash = hex(&Sha256::digest(&manifest_json));
    let planner = if live { plan_with_workspace } else { plan };
    let placement = planner(config, manifest, hash, limits, topology)?;
    fs::create_dir_all(out).map_err(CheckpointError::io(out))?;
    let products = [
        ("manifest.json", manifest_json),
        ("placement.json", to_json(&placement)),
        (
            "placement.md",
            markdown(manifest, &placement, live).into_bytes(),
        ),
    ];
    let mut files = Vec::new();
    for (name, content) in products {
        files.push((fresh(out, name)?, content));
    }
    for (path, content) in files {
        fs::write(&path, content).map_err(CheckpointError::io(&path))?;
    }
    Ok(placement)
}

/// JSON with one line per top-level field and per element of a top-level array, so that a
/// file of 64,000 tensors can be read and compared line by line.
fn to_json(value: &impl Serialize) -> Vec<u8> {
    let Ok(Value::Object(fields)) = serde_json::to_value(value) else {
        unreachable!("the products are structs with string keys");
    };
    let mut lines = Vec::new();
    for (key, value) in fields {
        lines.push(match value {
            Value::Array(items) if !items.is_empty() => {
                let items: Vec<_> = items.iter().map(Value::to_string).collect();
                format!("\"{key}\":[\n{}\n]", items.join(",\n"))
            }
            other => format!("\"{key}\":{other}"),
        });
    }
    format!("{{\n{}\n}}\n", lines.join(",\n")).into_bytes()
}

fn mib(bytes: u64) -> String {
    let value = bytes as f64 / TopologyProfile::MIB as f64;
    if bytes == 0 {
        "0".into()
    } else if value < 0.1 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{value:.1}")
    }
}

fn layout_lines(md: &mut String, layout: &Layout, chosen: bool) {
    let mark = if chosen { ", chosen" } else { "" };
    let verdict = if layout.fits { "fits" } else { "does not fit" };
    _ = writeln!(
        md,
        "\n### Pages of {} MiB: {verdict}{mark}\n",
        layout.page_bytes >> 20
    );
    _ = writeln!(
        md,
        "| Region | Tier | Pages | Asked (MiB) | Padding (MiB) |\n| --- | ---: | ---: | ---: | ---: |"
    );
    for r in &layout.regions {
        _ = writeln!(
            md,
            "| `{}` | {} | {} | {} | {} |",
            r.region,
            r.tier,
            r.pages,
            mib(r.requested_bytes),
            mib(r.padding_bytes)
        );
    }
    _ = writeln!(md);
    for t in &layout.tiers {
        _ = write!(
            md,
            "- **{}:** {} of {} pages in use, {} MiB. ",
            t.name,
            t.used_pages,
            t.pages,
            mib(t.used_bytes)
        );
        _ = if t.short_bytes > 0 {
            writeln!(md, "Short by {} MiB.", mib(t.short_bytes))
        } else {
            writeln!(md, "{} MiB left.", mib(t.free_bytes))
        };
    }
    if let Some(region) = &layout.overflowing_region {
        _ = writeln!(md, "- **The first region that does not fit:** `{region}`.");
    }
    _ = writeln!(
        md,
        "- **Experts that lie on more than one page:** {}. Every region needs pages in a row.",
        layout.experts_across_pages
    );
}

fn markdown(manifest: &Manifest, placement: &Placement, live: bool) -> String {
    let mut md = String::new();
    let total = |roles: &[Role]| -> u64 {
        roles
            .iter()
            .filter_map(|r| manifest.totals.get(r))
            .map(|t| t.bytes)
            .sum()
    };
    let text: u64 = manifest.text().map(|t| t.bytes).sum();
    let l = placement.limits;
    _ = writeln!(
        md,
        "# Placement A: the whole text model on the primary card, the PLE table on the host\n"
    );
    _ = match placement.chosen() {
        Some(layout) => writeln!(
            md,
            "**It fits.** Pages of {} MiB are chosen. The primary card uses {} MiB, and {} MiB of its budget are left.",
            layout.page_bytes >> 20,
            mib(layout.tiers[0].used_bytes),
            mib(layout.tiers[0].free_bytes)
        ),
        None => writeln!(
            md,
            "**It does not fit** with either page size. What is short stands below."
        ),
    };
    _ = writeln!(
        md,
        "\n{}\n\n\
         - **Limits:** batch {}, at most {} input tokens and {} new tokens.\n\
         - **Manifest:** sha256 `{}`.\n\
         - **Source:** {}. {}\n",
        if live {
            "The budget was measured on this machine, after the CUDA context was made. The workspace is the fixed region of the runtime."
        } else {
            "The budget is that of the reference topology. This machine was not measured."
        },
        l.batch,
        l.max_input_tokens,
        l.max_new_tokens,
        placement.manifest_sha256,
        manifest.repo.as_deref().unwrap_or("not compared"),
        if manifest.shards_hashed {
            "The contents of all files were hashed and match."
        } else {
            "The contents of the shards were not verified in this run, only headers and sizes."
        }
    );

    let old = Qwen4ModelConfig::phase1_full_fp8_zipf_engram();
    let expert = total(&[Role::Expert, Role::ExpertScale]);
    let table = total(&[Role::PleTable]);
    let mtp = total(&[Role::Mtp]);
    _ = writeln!(md, "## Sizes read from the checkpoint\n");
    _ = writeln!(
        md,
        "| Group | Size (MiB) | Early estimate (MiB) | Difference (MiB) |\n| --- | ---: | ---: | ---: |"
    );
    for (name, real, planned) in [
        (
            "Routed experts and scales",
            expert,
            old.routed_experts_bytes,
        ),
        (
            "The rest of the text model",
            text - expert - table,
            old.dense_trunk_bytes,
        ),
        ("PLE table", table, old.engram_table_bytes),
        ("MTP (not loaded)", mtp, old.mtp_head_bytes),
    ] {
        let difference = (real as f64 - planned as f64) / TopologyProfile::MIB as f64;
        _ = writeln!(
            md,
            "| {name} | {} | {} | {difference:+.1} |",
            mib(real),
            mib(planned)
        );
    }
    _ = writeln!(
        md,
        "| Vision (not loaded) | {} | not counted | |",
        mib(total(&[Role::Vision]))
    );

    _ = writeln!(md, "\n| Role | Tensors | Bytes |\n| --- | ---: | ---: |");
    for (role, t) in &manifest.totals {
        let name = serde_json::to_value(role).expect("a unit variant");
        _ = writeln!(
            md,
            "| `{}` | {} | {} |",
            name.as_str().unwrap_or_default(),
            t.tensors,
            t.bytes
        );
    }

    _ = writeln!(md, "\n## Layouts");
    for layout in &placement.layouts {
        layout_lines(
            &mut md,
            layout,
            Some(layout.page_bytes) == placement.chosen_page_bytes,
        );
    }

    _ = writeln!(
        md,
        "\nThe numbers of pages hold only for a new pool that is cut to the pages in use and gives the regions in the order above. A load after an error needs a new pool. What is left of the budget is outside the pool."
    );

    _ = writeln!(md, "\n## Memory in use on the primary card, by phase\n");
    _ = writeln!(
        md,
        "The regions are allocated once and kept. This table has the part that really holds data.\n"
    );
    _ = writeln!(
        md,
        "| Phase | Weights (MiB) | State and caches (MiB) | Workspace (MiB) | Total (MiB) |\n| --- | ---: | ---: | ---: | ---: |"
    );
    for p in &placement.phases {
        _ = writeln!(
            md,
            "| {} | {} | {} | {} | {} |",
            p.name,
            mib(p.weights),
            mib(p.state_and_caches),
            mib(p.workspace),
            mib(p.weights + p.state_and_caches + p.workspace)
        );
    }

    _ = writeln!(md, "\n## Host\n");
    _ = writeln!(
        md,
        "- **Mapped files:** {} MiB, the PLE table. Not pinned, and the table is not copied to RAM as a whole.\n\
         - **Pinned RAM:** the region `host.staging`, if the pool is cut to the pages in use.\n\
         - **Ordinary RAM:** {} bytes of hash constants and token history.",
        mib(placement.host.mapped_bytes),
        placement.host.heap.iter().map(|i| i.bytes).sum::<u64>()
    );

    _ = writeln!(
        md,
        "\n## Other placements that were computed and not chosen\n"
    );
    _ = writeln!(
        md,
        "| Placement | Needed on the primary card (MiB) | Budget (MiB) | Reason |\n| --- | ---: | ---: | --- |"
    );
    let used = placement.chosen().map(|l| l.tiers[0].used_bytes);
    for a in &placement.alternatives {
        let reason = match used {
            _ if a.short_bytes > 0 => format!("Does not fit, short by {} MiB", mib(a.short_bytes)),
            Some(used) => format!(
                "Fits, but takes {} MiB more",
                mib(a.primary_bytes.saturating_sub(used))
            ),
            None => "Fits".into(),
        };
        _ = writeln!(
            md,
            "| {} | {} | {} | {} |",
            a.name,
            mib(a.primary_bytes),
            mib(a.budget_bytes),
            reason
        );
    }

    _ = writeln!(md, "\n## Assumed numbers\n");
    _ = writeln!(
        md,
        "These sizes are computed from the configuration and the token limits, not read from a file. What the matrix library takes to work in is not known and has to fit in the reserve of the card.\n"
    );
    _ = writeln!(md, "| Region | Items | Bytes |\n| --- | ---: | ---: |");
    for region in &placement.regions {
        let items: Vec<_> = region
            .items
            .iter()
            .filter(|i| i.formula.is_some())
            .collect();
        if !items.is_empty() {
            let bytes: u64 = items.iter().map(|i| i.bytes).sum();
            _ = writeln!(md, "| `{}` | {} | {bytes} |", region.name, items.len());
        }
    }
    _ = writeln!(
        md,
        "\nThe formula of each item is in the field `assumed` of `placement.json`."
    );

    _ = writeln!(md, "\n## Weights by layer\n");
    _ = writeln!(
        md,
        "| Layer | Experts (MiB) | The rest on the card (MiB) |\n| ---: | ---: | ---: |"
    );
    let layers = manifest
        .text()
        .filter_map(|t| t.layer)
        .max()
        .map_or(0, |l| l + 1);
    let mut rows = vec![(0u64, 0u64); layers];
    for t in manifest.text() {
        let Some(layer) = t.layer else { continue };
        match t.role {
            Role::Expert | Role::ExpertScale => rows[layer].0 += t.bytes,
            Role::PleTable | Role::PleHashConstants => {}
            _ => rows[layer].1 += t.bytes,
        }
    }
    for (layer, (experts, rest)) in rows.iter().enumerate() {
        _ = writeln!(md, "| {layer} | {} | {} |", mib(*experts), mib(*rest));
    }
    md
}
