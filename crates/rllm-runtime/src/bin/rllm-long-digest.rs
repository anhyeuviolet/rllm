//! Digests of the state after long prompts, read and continued the way the service does it:
//! staged chunks on two streams, then one decode step per token.
//!
//! Equal digests prove that nothing changed. They do not prove that it is right: the replays
//! against the reference and `tier2-blocks.sh` do that. `tools/target/long-digest.sh` holds them to
//! `long_states.sha256`. `tools/target/profile-long.sh live` runs the same program built with
//! `profile-live`.
//!
//! With a pattern, every KV page is filled with it before a session gets the page. Runs under
//! different patterns only agree when no kernel reads what was not written yet.
//!
//! With RLLM_FRONT_PEER, RLLM_FRONT_MAIN (two UUIDs as `nvidia-smi` prints them) and
//! RLLM_FRONT_LAYERS=K, the first K layers of every chunk of a prompt read on the peer card. The
//! states must be those of one card. The pages of the band on the peer card get the same pattern,
//! and each prompt says how many of its chunks went through the pipe:
//!   CARD role=main|peer ordinal= uuid= total_mib= name=
//!   BAND layers= hashes= copies=
//!   BAND WEIGHTS group= copies= bytes=
//!   BAND POISON <pattern>
//!   PIPED <name> chunks= of= band=
//!
//! With `--store` every prompt goes through the prefix store, as the server reads it. Each prompt P
//! gets a store of its own, empty, because the three prompts are starts of one text and the second
//! would otherwise find the first. P is read through [`Model::open_prompt`] and must find nothing:
//! its lines are those above, held to the same recorded states. Then "P and a tail" opens. It must
//! find the snapshot that P just left at the last block below its length, reads the rest (through
//! the front, if there is one and the runtime lets the rest go through it), and draws `TAIL_STEPS`
//! tokens. The tail is the start of P, so no other data is needed. Runs on one card and on two have
//! to print the same STORE and TAIL lines:
//!   STORE <name> prompts= hits= hit_tokens= cut_short= failed= blocks= snapshots= bytes=
//!   STORE <name>.tail ...
//!   TAIL <name> tokens= cached= planned= digest= token= steps=
//!   TAILED <name> piped= of= band= ms=        piped chunks of the rest, and what the read took
use cudarc::driver::CudaContext;
use rllm_cuda::{list_cards, pick_cards};
use rllm_runtime::{
    Result, RuntimeError,
    kv_format::KvFormat,
    model::KvOptions,
    model::{
        BandBudget, Feed, Front, Model, PREFILL_CHUNK, Reader, Session, check_band, limits_for,
    },
};
use rllm_text::sampler::{Random, Sampling};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

/// Tokens drawn after each prompt. The last one is never fed back.
const TOKENS: usize = 64;
const SEED: u64 = 0;
/// With `--store`: the tail after each prompt, eight chunks and a few tokens, so that the rest after
/// the snapshot is long enough to go through the front. Less where the context ends.
const TAIL: usize = 8 * PREFILL_CHUNK + 5;
/// Tokens drawn after the tail.
const TAIL_STEPS: usize = 16;
/// The positions of its longest session, as recorded: the default of the server, less a margin.
const POSITIONS: usize = 262_144 - 64;

fn step(
    model: &mut Model<'_>,
    session: &mut Session,
    token: u32,
    sampling: &Sampling,
    random: &mut Random,
) -> Result<u32> {
    let feed = Feed {
        session,
        tokens: &[token],
        sampling,
        random,
    };
    Ok(model.step(&mut [feed]).remove(0)?[0])
}

/// The front that the environment asks for: the main card, and the band already loaded on the
/// peer card with `pattern` on its KV pages. None when no peer is named.
fn front_from_env(
    checkpoint: &Path,
    manifest: &Path,
    kv: KvOptions,
    positions: usize,
    pattern: Option<u32>,
) -> Result<Option<(usize, Front)>> {
    let var = |name: &str| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
    let Some(peer) = var("RLLM_FRONT_PEER") else {
        return Ok(None);
    };
    let need = |name: &str| {
        var(name).ok_or_else(|| RuntimeError::Invalid(format!("RLLM_FRONT_PEER needs {name}")))
    };
    let main = need("RLLM_FRONT_MAIN")?;
    let k = need("RLLM_FRONT_LAYERS")?;
    let k: usize = k.trim().parse().map_err(|_| {
        RuntimeError::Invalid(format!("RLLM_FRONT_LAYERS={k} is no number of layers"))
    })?;
    check_band(k)?;
    let seen = list_cards()?;
    let (main, peer) = pick_cards(&seen, &main, &peer)?;
    for (role, card) in [("main", main), ("peer", peer)] {
        println!(
            "CARD role={role} ordinal={} uuid={} total_mib={} name={}",
            card.ordinal,
            card.uuid,
            card.total_bytes >> 20,
            card.name
        );
    }
    // What the server would budget for this band: the same session of `positions` tokens.
    let budget = Front::band_budget(checkpoint, k, positions, kv.format)?;
    println!("{}", budget_line(&budget));
    let (dir, manifest_dir) = (checkpoint.to_owned(), manifest.to_owned());
    let (ordinal, limits) = (peer.ordinal, limits_for(1, positions));
    let build = move |reader: Reader| {
        let opened = CudaContext::new(ordinal)
            .map_err(RuntimeError::from)
            .and_then(|ctx| Model::open_front_on(ctx, &dir, &manifest_dir, k, limits, kv));
        match opened {
            Ok(mut band) => {
                band.poison_kv(pattern);
                reader.serve(&mut band);
            }
            Err(e) => reader.fail(e),
        }
    };
    let front = Front::spawn(build, Duration::from_secs(1800))?;
    let band = front.band();
    println!(
        "BAND layers={} hashes={} copies={}",
        band.layers, band.verified_hashes, band.copies
    );
    for (group, copies, bytes) in &band.weight_bytes {
        println!("BAND WEIGHTS group={group} copies={copies} bytes={bytes}");
    }
    if let Some(word) = pattern {
        println!("BAND POISON {word:08x}");
    }
    Ok(Some((main.ordinal, front)))
}

/// The peak that the band is expected to reach on the peer card, in whole MiB rounded up as the
/// server says it, then its parts. A script can hold the MiB to the peak that nvidia-smi saw.
fn budget_line(budget: &BandBudget) -> String {
    format!(
        "BAND BUDGET mib={} {budget}",
        budget.total().div_ceil(1 << 20)
    )
}

/// How many chunks of the last prompt went through the front, after checking that it lives.
fn piped(model: &Model<'_>) -> Result<Option<usize>> {
    let Some(front) = model.front() else {
        return Ok(None);
    };
    match front.error() {
        Some(why) => Err(RuntimeError::Invalid(format!("the front died: {why}"))),
        None => Ok(Some(model.last_read().piped)),
    }
}

/// The tail that follows `prompt` with `--store`: its own start, as long as the context allows.
fn tail_of(prompt: &[u32]) -> &[u32] {
    let room = POSITIONS.saturating_sub(prompt.len() + TAIL_STEPS);
    &prompt[..TAIL.min(room).min(prompt.len())]
}

/// Where the store keeps the state of a prompt of `len` tokens: the last block below its length.
fn planned_hit(len: usize) -> usize {
    len.saturating_sub(1) / PREFILL_CHUNK * PREFILL_CHUNK
}

fn store_line(model: &Model<'_>, name: &str) -> Result<()> {
    let stats = model
        .prefix_stats()
        .ok_or_else(|| RuntimeError::Invalid("no prefix store".into()))?;
    let kept = &stats.store;
    println!(
        "STORE {name} prompts={} hits={} hit_tokens={} cut_short={} failed={} blocks={} \
         snapshots={} bytes={}",
        stats.prompts,
        stats.hits,
        stats.hit_tokens,
        stats.cut_short,
        u8::from(stats.failed),
        kept.blocks,
        kept.snapshots,
        kept.bytes
    );
    if kept.blocks == 0 || kept.snapshots == 0 || stats.cut_short != 0 || stats.failed {
        return Err(RuntimeError::Invalid(format!(
            "the prefix store did not keep {name}"
        )));
    }
    Ok(())
}

/// `--store`: reads `prompt` through a store of its own, then the prompt with a tail, which has to
/// find what the first one left. False when the tail found another number of tokens than planned:
/// the run goes on, so that every line is printed, and fails at its end.
fn through_store(
    model: &mut Model<'_>,
    name: &str,
    prompt: &[u32],
    sampling: &Sampling,
) -> Result<bool> {
    // Empty for every prompt: they are starts of one text.
    model.keep_prefixes(None)?;
    let mut random = Random::new(SEED);
    let start = Instant::now();
    let opened = model.open_prompt(prompt, None, prompt.len() + TOKENS - 1)?;
    if opened.cached != 0 {
        return Err(RuntimeError::Invalid(format!(
            "{name} found {} tokens in an empty store",
            opened.cached
        )));
    }
    let mut session = opened.session;
    let mut token = model.prefill_and_draw(prompt, &mut session, sampling, &mut random)?;
    let prompt_seconds = start.elapsed().as_secs_f64();
    if let Some(chunks) = piped(model)? {
        let (of, band) = (
            prompt.len().div_ceil(PREFILL_CHUNK),
            model.front().map_or(0, Front::layers),
        );
        println!("PIPED {name} chunks={chunks} of={of} band={band}");
    }
    println!("STATE {} {name}.read", model.digest(&session)?);
    let mut tokens = vec![token];
    let mut steps = Vec::new();
    while tokens.len() < TOKENS {
        let start = Instant::now();
        token = step(model, &mut session, token, sampling, &mut random)?;
        steps.push(start.elapsed().as_secs_f64() * 1e3);
        tokens.push(token);
    }
    println!("STATE {} {name}.decoded", model.digest(&session)?);
    println!("TOKENS {name} {tokens:?}");
    println!(
        "TIME {name} {}",
        json!({"prompt_seconds": prompt_seconds, "step_ms": steps})
    );
    model.close(session);
    model.settle_prefixes();
    store_line(model, name)?;

    // A prompt of one token on a session of its own clears what the last read reports, so that a
    // rest read on one card does not show the chunks of the prompt before.
    {
        let mut session = model.session(2)?;
        model.prefill_and_draw(&prompt[..1], &mut session, sampling, &mut Random::new(SEED))?;
    }
    let tail = tail_of(prompt);
    let whole: Vec<u32> = prompt.iter().chain(tail).copied().collect();
    let planned = planned_hit(prompt.len());
    let mut random = Random::new(SEED);
    let start = Instant::now();
    let opened = model.open_prompt(&whole, None, whole.len() + TAIL_STEPS)?;
    let cached = opened.cached;
    let mut session = opened.session;
    let mut token = model.prefill_and_draw(&whole, &mut session, sampling, &mut random)?;
    model.synchronize()?;
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let piped = piped(model)?;
    let digest = model.digest(&session)?;
    let first = token;
    let mut drawn = Vec::new();
    for _ in 0..TAIL_STEPS {
        token = step(model, &mut session, token, sampling, &mut random)?;
        drawn.push(token.to_string());
    }
    println!(
        "TAIL {name} tokens={} cached={cached} planned={planned} digest={digest} token={first} \
         steps={}",
        whole.len(),
        drawn.join(",")
    );
    println!(
        "TAILED {name} piped={} of={} band={} ms={ms:.1}",
        piped.unwrap_or(0),
        (whole.len() - cached).div_ceil(PREFILL_CHUNK),
        model.front().map_or(0, Front::layers)
    );
    model.close(session);
    model.settle_prefixes();
    store_line(model, &format!("{name}.tail"))?;
    if cached != planned {
        println!("TAIL MISSED {name}: found {cached} tokens in the store, planned {planned}");
    }
    Ok(cached == planned)
}

fn main() -> Result<()> {
    let mut args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let usage = || {
        RuntimeError::Invalid(
            "rllm-long-digest CHECKPOINT MANIFEST PROMPTS.json [PATTERN] [--store]: a list of \
             [name, token IDs], and up to eight hex digits"
                .into(),
        )
    };
    let store = match args.iter().position(|a| a.as_os_str() == "--store") {
        Some(at) => {
            args.remove(at);
            true
        }
        None => false,
    };
    let [checkpoint, manifest, prompts, pattern @ ..] = args.as_slice() else {
        return Err(usage());
    };
    let pattern = match pattern {
        [] => None,
        [word] => {
            let word = word.to_str().and_then(|w| u32::from_str_radix(w, 16).ok());
            Some(word.ok_or_else(usage)?)
        }
        _ => return Err(usage()),
    };
    let prompts: Vec<(String, Vec<u32>)> = serde_json::from_slice(&std::fs::read(prompts)?)?;
    let longest = prompts.iter().map(|(_, ids)| ids.len()).max();
    let longest = longest
        .filter(|_| prompts.iter().all(|(_, ids)| ids.len() > PREFILL_CHUNK))
        .ok_or_else(|| RuntimeError::Invalid("expected prompts of several chunks".into()))?;
    // With a tail, a session holds the prompt, its tail and what is drawn after it.
    let (positions, band) = match store {
        false => (longest + TOKENS, longest),
        true => {
            let tailed = prompts
                .iter()
                .map(|(_, ids)| ids.len() + tail_of(ids).len());
            let tailed = tailed.max().unwrap_or(0);
            (longest.max(tailed) + TOKENS, tailed)
        }
    };
    let limits = limits_for(1, positions);
    let kv = KvOptions {
        format: KvFormat::from_env()?,
        ..Default::default()
    };
    let front = front_from_env(checkpoint, manifest, kv, band, pattern)?;
    let mut model = match front {
        None => Model::open_with_kv(checkpoint, manifest, true, limits, kv)?,
        Some((main, front)) => {
            // The band loaded first: whatever fails on the peer card fails before the long load.
            let ctx = CudaContext::new(main)?;
            let mut model = Model::open_on(ctx, checkpoint, manifest, true, limits, kv)?;
            model.attach_front(front)?;
            model
        }
    };
    model.poison_kv(pattern);
    if let Some(word) = pattern {
        println!("POISON {word:08x}");
    }
    // The service draws like this. End tokens are ignored, so every run has the same length.
    let sampling = Sampling::default();

    // Two chunks and two steps first, so that no prompt pays for what only the first one needs.
    {
        let prompt = &prompts[0].1[..PREFILL_CHUNK + 1];
        let mut random = Random::new(SEED);
        let mut session = model.session(prompt.len() + 2)?;
        let mut token = model.prefill_and_draw(prompt, &mut session, &sampling, &mut random)?;
        for _ in 0..2 {
            token = step(&mut model, &mut session, token, &sampling, &mut random)?;
        }
    }
    // And three chunks through the front, if there is one, so that the pipe is warm as well.
    if model.front().is_some() {
        let prompt = &prompts[0].1[..2 * PREFILL_CHUNK + 1];
        let mut session = model.session(prompt.len())?;
        model.prefill_and_draw(prompt, &mut session, &sampling, &mut Random::new(SEED))?;
        if piped(&model)? != Some(3) {
            return Err(RuntimeError::Invalid(
                "the first three chunks did not go through the front".into(),
            ));
        }
    }

    let mut tails_found = true;
    for (name, prompt) in &prompts {
        let mut hash = Sha256::new();
        for id in prompt {
            hash.update(id.to_le_bytes());
        }
        println!(
            "PROMPT {name} tokens={} sha256={:x}",
            prompt.len(),
            hash.finalize()
        );
        if store {
            tails_found &= through_store(&mut model, name, prompt, &sampling)?;
            continue;
        }
        let mut random = Random::new(SEED);
        let start = Instant::now();
        let mut session = model.session(prompt.len() + TOKENS - 1)?;
        let mut token = model.prefill_and_draw(prompt, &mut session, &sampling, &mut random)?;
        let prompt_seconds = start.elapsed().as_secs_f64();
        if let Some(chunks) = piped(&model)? {
            let (of, band) = (
                prompt.len().div_ceil(PREFILL_CHUNK),
                model.front().map_or(0, Front::layers),
            );
            println!("PIPED {name} chunks={chunks} of={of} band={band}");
        }
        println!("STATE {} {name}.read", model.digest(&session)?);
        let mut tokens = vec![token];
        let mut steps = Vec::new();
        while tokens.len() < TOKENS {
            let start = Instant::now();
            token = step(&mut model, &mut session, token, &sampling, &mut random)?;
            steps.push(start.elapsed().as_secs_f64() * 1e3);
            tokens.push(token);
        }
        println!("STATE {} {name}.decoded", model.digest(&session)?);
        println!("TOKENS {name} {tokens:?}");
        println!(
            "TIME {name} {}",
            json!({"prompt_seconds": prompt_seconds, "step_ms": steps})
        );
    }
    println!("PEAK workspace,state,kv={:?}", model.peak_bytes());
    if let Some(front) = model.front() {
        println!("BAND PEAK workspace,state,kv={:?}", front.band_peak_bytes());
    }
    if !tails_found {
        return Err(RuntimeError::Invalid(
            "a prompt with its tail did not find what the store was to hold".into(),
        ));
    }
    println!("LONG DIGEST OK");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The line that scripts read the budget from: `^BAND BUDGET mib=N `, N the first number,
    /// rounded up.
    #[test]
    fn the_budget_line_starts_with_its_mib() {
        let budget = BandBudget {
            weights: 1,
            regions: (11_950 << 20) - DRIVER - 1,
            workspace: 0,
            state: 0,
            kv: 1,
            kv_pages: 1,
            positions: 262_144,
            driver: DRIVER,
        };
        let line = budget_line(&budget);
        assert!(line.starts_with("BAND BUDGET mib=11950 total="), "{line}");
        let more = BandBudget { kv: 2, ..budget };
        assert!(budget_line(&more).starts_with("BAND BUDGET mib=11951 "));
    }
    const DRIVER: u64 = rllm_runtime::model::DRIVER_BYTES;
}
