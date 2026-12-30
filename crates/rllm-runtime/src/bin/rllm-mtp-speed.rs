//! Speed of answers with drafts of the MTP layer, beside the same answers without.
//!
//! The cases come from `speed.py` or `batch_speed.py` of `tools/target/ref`, which give the same
//! token IDs to other engines. One resident model, fresh sessions for every answer, keys and values
//! as `RLLM_KV_FORMAT` says, prompts on one card. Every answer is saved as
//! `OUT_DIR/NAME-SESSIONSx-dDEPTH-SEED-PLACE.txt`, and the lines printed are explained in
//! `rllm_runtime::mtp_speed`.
use rllm_runtime::{
    Result, RuntimeError,
    generate::end_tokens,
    kv,
    kv_format::KvFormat,
    model::{
        DEFAULT_POSITIONS, KvOptions, Model, limits_for,
        mtp::{DraftHead, MTP_DEPTH, Mtp},
    },
    mtp_speed::{Case, Plan, measure},
};
use rllm_text::tokenizer::Tokenizer;
use serde_json::json;
use std::{path::PathBuf, time::Instant};

const USAGE: &str = "rllm-mtp-speed CHECKPOINT MANIFEST CASES.json OUT_DIR [--depths 0,1,2,3] \
                     [--sessions 1,4] [--seeds N] [--only NAME,NAME] \
                     [--draft-head bf16|fp8|2bit]";
/// The capacity that is asked for with the MTP layer, and what the card may take then.
const FULL: [u64; 4] = [716_748 / 4; 4];
const LIMIT_MIB: usize = 48_140;

fn invalid(what: impl Into<String>) -> RuntimeError {
    RuntimeError::Invalid(what.into())
}

/// What the card would hold with the pages for [`FULL`], where the run took `other` bytes beside its
/// pages. Only a run of as many sessions with the deepest drafts had their recurrent state, their
/// workspace and the graphs of up to 16 rows, so no other one says whether it fits.
fn at_full_capacity(
    sessions: usize,
    deepest: usize,
    other: usize,
    [kv, mtp_kv]: [usize; 2],
) -> serde_json::Value {
    let mut out = json!({"tokens": FULL.iter().sum::<u64>(), "sessions": FULL.len(), "kv": kv,
                         "mtp_kv": mtp_kv, "limit_mib": LIMIT_MIB});
    if sessions < FULL.len() || deepest < MTP_DEPTH {
        out["unknown"] = json!(format!(
            "measured {sessions} sessions and {deepest} drafts, not {} and {MTP_DEPTH}",
            FULL.len()
        ));
        return out;
    }
    let peak = other + kv + mtp_kv;
    out["peak_bytes"] = json!(peak);
    out["peak_mib"] = json!(peak >> 20);
    out["fits"] = json!(peak <= LIMIT_MIB << 20);
    out
}

struct Args {
    paths: [PathBuf; 4],
    plan: Plan,
    only: Option<Vec<String>>,
    head: DraftHead,
}

fn args(given: impl Iterator<Item = String>) -> Result<Args> {
    let (mut paths, mut only) = (Vec::new(), None);
    let mut plan = Plan {
        depths: vec![0, 1, 2, 3],
        sessions: vec![1, 4],
        seeds: 3,
    };
    let mut head = DraftHead::default();
    let mut given = given;
    while let Some(arg) = given.next() {
        if !arg.starts_with("--") {
            paths.push(PathBuf::from(arg));
            continue;
        }
        let value = given.next().ok_or_else(|| invalid(USAGE))?;
        let numbers = || -> Result<Vec<usize>> {
            let one = |n: &str| n.parse().map_err(|_| invalid(format!("{arg} {value}")));
            value.split(',').map(one).collect()
        };
        match arg.as_str() {
            "--depths" => plan.depths = numbers()?,
            "--sessions" => plan.sessions = numbers()?,
            "--seeds" => plan.seeds = numbers()?[0],
            "--only" => only = Some(value.split(',').map(str::to_owned).collect()),
            "--draft-head" => head = value.parse().map_err(invalid)?,
            _ => return Err(invalid(USAGE)),
        }
    }
    let paths = paths.try_into().map_err(|_| invalid(USAGE))?;
    Ok(Args {
        paths,
        plan,
        only,
        head,
    })
}

fn main() -> Result<()> {
    let Args {
        paths: [checkpoint, manifest, cases, answers],
        plan,
        only,
        head,
    } = args(std::env::args().skip(1))?;
    let mut cases: Vec<Case> = serde_json::from_slice(&std::fs::read(cases)?)?;
    if let Some(only) = only {
        cases.retain(|case| only.contains(&case.name));
        if cases.len() != only.len() {
            return Err(invalid(format!("not all of {only:?} are cases")));
        }
    }
    let format = KvFormat::from_env()?;
    // The positions of every group of sessions that will be open at once.
    let mut groups: Vec<Vec<u64>> = Vec::new();
    for case in &cases {
        for prompts in plan.sessions.iter().filter_map(|&k| case.prompts(k)) {
            let positions = |p: &&[u32]| (p.len() + case.max_tokens) as u64;
            groups.push(prompts.iter().map(positions).collect());
        }
    }
    let longest = *(groups.iter().flatten().max()).ok_or_else(|| invalid("nothing to measure"))?;
    let sessions = groups.iter().map(Vec::len).max().unwrap_or(1);
    let limits = limits_for(sessions, longest as usize);
    let config = std::fs::read(checkpoint.join("config.json"))?;
    let text = rllm_checkpoint::qwen4::Config::parse(&config)?.text_config;
    // The pages that the plan would take for all positions. A session has fewer.
    let layout = kv::layout(&text, limits.positions(), format)?;
    let taken = |group: &Vec<u64>| group.iter().map(|&n| layout.pages(n)).sum::<usize>();
    let pages = groups.iter().map(taken).max().unwrap_or(0);
    let options = KvOptions {
        pages: Some(pages),
        format,
        ..Default::default()
    };
    let start = Instant::now();
    let mut model = Model::open_with_kv(&checkpoint, &manifest, true, limits, options)?;
    model.synchronize()?;
    let (total, before) = (model.card_bytes()?, model.free_bytes()?);
    let drafts = |groups: &[Vec<u64>]| -> Result<usize> {
        let pages = groups.iter().map(|group| Mtp::pages(&text, group, format));
        Ok(pages
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(0))
    };
    let own_pages = drafts(&groups)?;
    let positions = limits.positions() as usize;
    let mut mtp = Mtp::load(&model, positions, sessions, own_pages, head)?;
    model.synchronize()?;
    let after = model.free_bytes()?;
    println!(
        "LOAD {}",
        json!({"seconds": start.elapsed().as_secs_f64(), "format": format.to_string(),
               "draft_head": head.to_string(),
               "sessions": sessions, "positions": longest, "kv_pages": pages,
               "mtp_kv_pages": own_pages, "card_bytes": total, "used_without_mtp": total - before,
               "used_with_mtp": total - after})
    );

    let tokenizer = Tokenizer::load(&checkpoint).map_err(|e| invalid(e.0))?;
    let end = end_tokens(&checkpoint)?;
    let mut wrong = Vec::new();
    let mut least = 0;
    measure(
        &mut model,
        &mut mtp,
        &cases,
        &plan,
        &end,
        &mut |case, k, depth, seed, place, tokens| {
            let text = tokenizer.decode(tokens).map_err(|e| invalid(e.0))?;
            let seed = seed.map_or("greedy".into(), |seed| seed.to_string());
            let name = format!("{}-{k}x-d{depth}-{seed}-{place}.txt", case.name);
            std::fs::write(answers.join(&name), &text)?;
            let passcode_ok = case.passcode.as_ref().map(|passcode| {
                let first: String = text.chars().take(case.passcode_within).collect();
                first.contains(passcode)
            });
            if passcode_ok == Some(false) {
                wrong.push(name.clone());
            }
            Ok(json!({"file": name, "passcode_ok": passcode_ok}))
        },
        &mut |kind, line| {
            if kind == "FREE" {
                least = line["least_free_bytes"].as_u64().unwrap_or(0) as usize;
            }
            println!("{kind} {line}");
            Ok(())
        },
    )?;

    let page = layout.page_bytes() as usize;
    let [weights, own_kv, buffers] = mtp.card_bytes();
    let [graphs, graph_bytes] = mtp.graphs();
    let peak = total - least;
    let whole = kv::layout(&text, DEFAULT_POSITIONS as u64, format)?;
    let full = FULL.iter().map(|&n| whole.pages(n)).sum::<usize>() * page;
    let own_full = Mtp::pages(&text, &FULL, format)? * page;
    let other = peak - pages * page - own_kv;
    let deepest = plan.depths.iter().copied().max().unwrap_or(0);
    let at_full = at_full_capacity(sessions, deepest, other, [full, own_full]);
    println!(
        "MEMORY {}",
        json!({"peak_bytes": peak, "peak_workspace_state_kv": model.peak_bytes(),
               "mtp": {"weights": weights, "draft_head": mtp.head_bytes(), "kv": own_kv, "buffers": buffers,
                       "graphs": graph_bytes, "graph_count": graphs},
               "at_full_capacity": at_full})
    );
    if !wrong.is_empty() {
        return Err(RuntimeError::Verification(format!(
            "no passcode in {}",
            wrong.join(", ")
        )));
    }
    println!("MTP SPEED DONE");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(line: &str) -> Result<Args> {
        args(line.split(' ').map(str::to_owned))
    }

    #[test]
    fn only_four_sessions_say_what_the_full_capacity_takes() {
        const MIB: usize = 1 << 20;
        let of = |sessions, deepest, other| {
            at_full_capacity(sessions, deepest, other * MIB, [7600 * MIB, 760 * MIB])
        };
        let known = of(4, 3, LIMIT_MIB - 8360);
        assert_eq!(known["peak_mib"], LIMIT_MIB);
        assert_eq!(known["fits"], true);
        assert_eq!(of(4, 3, LIMIT_MIB - 8359)["fits"], false);
        for (sessions, deepest) in [(1, 3), (3, 3), (4, 2)] {
            let unknown = of(sessions, deepest, 10);
            assert!(unknown["fits"].is_null() && unknown["peak_mib"].is_null());
            assert!(unknown["unknown"].is_string(), "{unknown}");
        }
    }

    #[test]
    fn arguments_are_read_or_refused() {
        let a = read("c m j o --depths 0,2 --seeds 5 --only code,long").unwrap();
        assert_eq!(a.head, DraftHead::Bf16);
        let b = read("c m j o --draft-head 2bit").unwrap();
        assert_eq!(b.head, DraftHead::TwoBit);
        assert_eq!((a.plan.depths, a.plan.sessions), (vec![0, 2], vec![1, 4]));
        assert_eq!((a.plan.seeds, a.only.unwrap().len()), (5, 2));
        assert_eq!(a.paths[3], PathBuf::from("o"));
        for bad in [
            "c m j",
            "c m j o p",
            "c m j o --depths",
            "c m j o --depths x",
            "c m j o --what 1",
            "c m j o --draft-head fp4",
        ] {
            assert!(read(bad).is_err(), "{bad}");
        }
    }
}
