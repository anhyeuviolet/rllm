//! Reading a prompt on two cards. `front`, `split` and `whole` measure what it would take, one card
//! and one process at a time: each card sees itself as device 0, and nothing moves between them.
//! `pipe` does it: one process, the first K layers of every chunk on the peer card, the rest on the
//! main one.
//!
//!   rllm-front CHECKPOINT MANIFEST PROMPTS.json front K|split K|whole
//!              [--probe] [--keep-prefixes] [--repeat N] [--wait-for FILE]
//!   rllm-front CHECKPOINT MANIFEST PROMPTS.json pipe K --main UUID --peer UUID
//!              [--alternate] [--repeat N] [--steps N] [--tokens N] [--probe]
//!   rllm-front cards MAIN_UUID PEER_UUID
//!
//! `cards` loads nothing: it lists every card that the process sees, then names the two, or says
//! which one is missing. `pipe K` finds its two cards the same way, by the UUID that `nvidia-smi`
//! prints, whatever numbers the cards have in this process. `--alternate` reads the prompt in
//! pairs, once on one card with the peer attached and idle and once through the pipe, the order
//! turning with every pair; without it every read goes through the pipe. `--steps N` draws N more
//! tokens after each read. `--tokens N` reads the first N tokens of the prompt only.
//!
//! `front K` holds layers 0..K alone, without the final norm, final mixer and `lm_head`, and reads
//! the prompt through them; it draws nothing, and prints `token=none`. `split K` is the whole
//! model with the read cut before layer K, and
//! `whole` the whole model uncut. PROMPTS.json holds one [name, token IDs] of more than one
//! chunk, as `long_states.py prompts` writes it. RLLM_KV_FORMAT chooses the KV format.
//!
//! `--probe` waits for the card at the start, the cut and the end of every chunk, so its total is
//! no read time. Without it only the total is measured, to the last wait of the read.
//! `--keep-prefixes` keeps prefixes in a store that is empty at every read (not with `front`).
//! `--wait-for` prints READY once loaded, and reads once FILE exists.
//!
//! Lines, their fields always in this order:
//!   FRONT MODE mode= k= kv= prompt= tokens= chunks= probe= keep_prefixes= repeat=
//!   FRONT WEIGHTS group= copies= bytes=        `layers`, then every role of no layer
//!   FRONT HASHES verified=
//!   FRONT READY
//!   FRONT CHUNK rep= chunk= tokens= front_ms= back_ms= cut=
//!   FRONT BAND rep= layers= digest=            layers 0..K, all of them with `whole`
//!   FRONT STORE rep= prompts= hits= hit_tokens= cut_short= failed= blocks= snapshots= bytes=
//!   FRONT TOTAL rep= tokens= ms= tok_s= probe= token=
//!   FRONT PEAK workspace= state= kv=
//!   FRONT KV block_bytes= peak_pages= pages=   bytes of 2,048 tokens in each KV array, pages of 2 MiB
//!   FRONT OK
//! and of `pipe` and `cards`:
//!   FRONT CARD role=seen|main|peer ordinal= uuid= total_mib= name=
//!   FRONT MODE ... keep_prefixes=0 repeat= alternate= steps=
//!   FRONT PEER WEIGHTS group= copies= bytes=
//!   FRONT PEER HASHES verified= copies=
//!   FRONT PEER HANDS piece= bytes=             what a full chunk hands over
//!   FRONT READ rep= pair= path=one|pipe tokens= ms= tok_s= piped= digest= token= steps=
//!   FRONT PIPE rep= chunk= tokens= wait_ms= up_ms= back_ms= stage_ms= front_ms= down_ms=
//!   FRONT PARTS rep= path= stage_ms= head_ms= final_wait_ms= wait_ms= up_ms= back_ms=
//!               peer_stage_ms= peer_layers_ms= peer_down_ms=
//!   FRONT PEER PEAK workspace= state= kv=
//! `piped` is the number of chunks that went through the pipe, `digest` the state after the read,
//! `steps` the tokens drawn after `token`, or `-`. FRONT PIPE and FRONT PARTS come with `--probe`,
//! whose reads wait for the cards at every stage and are no read times.
//!
//! More flags of `pipe`:
//!   --timeout-ms N   the deadline of every wait for the front, in place of its default
//!   --cut-one        the reads on one card cut before layer K, and with --probe their chunks are
//!                    printed as FRONT CHUNK lines: layers K..39 of both paths, side by side
//!   --fault fail|hang|rule2 [--fail-at C]   after the reads above, one more read through the pipe
//!                    that the front spoils on purpose: the reader fails chunk C (by default the
//!                    middle one), answers nothing until the read is over, or breaks rule 2 of the
//!                    pipe (`model/front.rs`). Only in a build with the feature `testing`; needs
//!                    --alternate, so that the log holds reads on one card to compare with. It
//!                    prints
//!   FRONT FAULT kind= at= deadline_ms= tokens= ms= result=read|error piped= digest= token= steps=
//!               live=
//!   FRONT FAULT ERROR <why>                    when the read or a draw after it failed
//! `ms` is the whole read, `live` whether the front still lives after it. A draw after the first
//! token that finds the logits empty or not finite ends the line with `result=error`, the digest
//! and first token of the read, and the tokens drawn before it; <why> then begins with `step N:`,
//! and the run goes on. Any other error of such a draw ends the run.
use cudarc::driver::CudaContext;
use rllm_cuda::{Card, list_cards, pick_cards};
use rllm_runtime::{
    Result, RuntimeError,
    kv_format::KvFormat,
    model::{
        Feed, Front, KvOptions, Model, PREFILL_CHUNK, Progress, Session, check_band, limits_for,
    },
};
use rllm_text::sampler::{Random, Sampling};
use std::{
    io::Write,
    path::PathBuf,
    time::{Duration, Instant},
};

const SEED: u64 = 0;

struct Args {
    checkpoint: PathBuf,
    manifest: PathBuf,
    prompts: PathBuf,
    mode: String,
    /// 0 for `whole`.
    k: usize,
    probe: bool,
    keep: bool,
    repeat: usize,
    wait_for: Option<PathBuf>,
    /// Of `pipe`.
    main: Option<String>,
    peer: Option<String>,
    alternate: bool,
    steps: usize,
    tokens: Option<usize>,
    timeout_ms: Option<u64>,
    cut_one: bool,
    fault: Option<String>,
    fail_at: Option<usize>,
}

/// How long the band may take to load on the peer card.
const BAND_READY: Duration = Duration::from_secs(1800);

fn args() -> Result<Args> {
    let usage = || {
        RuntimeError::Invalid(
            "rllm-front CHECKPOINT MANIFEST PROMPTS.json front K|split K|whole [--probe] \
             [--keep-prefixes] [--repeat N] [--wait-for FILE], or ... pipe K --main UUID \
             --peer UUID [--alternate] [--repeat N] [--steps N] [--tokens N] [--probe] \
             [--timeout-ms N] [--cut-one] [--fault fail|hang|rule2 [--fail-at C]], or \
             rllm-front cards MAIN_UUID PEER_UUID"
                .into(),
        )
    };
    let mut rest = std::env::args().skip(1);
    let mut next = || rest.next().ok_or_else(usage);
    let (checkpoint, manifest, prompts) = (next()?.into(), next()?.into(), next()?.into());
    let mode = next()?;
    let k = match mode.as_str() {
        "front" | "split" | "pipe" => next()?.parse().map_err(|_| usage())?,
        "whole" => 0,
        _ => return Err(usage()),
    };
    let mut args = Args {
        checkpoint,
        manifest,
        prompts,
        mode,
        k,
        probe: false,
        keep: false,
        repeat: 1,
        wait_for: None,
        main: None,
        peer: None,
        alternate: false,
        steps: 0,
        tokens: None,
        timeout_ms: None,
        cut_one: false,
        fault: None,
        fail_at: None,
    };
    let pipe = args.mode == "pipe";
    while let Ok(flag) = next() {
        match flag.as_str() {
            "--probe" => args.probe = true,
            "--keep-prefixes" => args.keep = true,
            "--repeat" => args.repeat = next()?.parse().map_err(|_| usage())?,
            "--wait-for" => args.wait_for = Some(next()?.into()),
            "--main" if pipe => args.main = Some(next()?),
            "--peer" if pipe => args.peer = Some(next()?),
            "--alternate" if pipe => args.alternate = true,
            "--steps" if pipe => args.steps = next()?.parse().map_err(|_| usage())?,
            "--tokens" if pipe => args.tokens = Some(next()?.parse().map_err(|_| usage())?),
            "--timeout-ms" if pipe => {
                args.timeout_ms = Some(next()?.parse().map_err(|_| usage())?);
            }
            "--cut-one" if pipe => args.cut_one = true,
            "--fault" if pipe => args.fault = Some(next()?),
            "--fail-at" if pipe => args.fail_at = Some(next()?.parse().map_err(|_| usage())?),
            _ => return Err(usage()),
        }
    }
    match args.fault.as_deref() {
        None if args.fail_at.is_some() => return Err(usage()),
        None => {}
        Some("fail") => {}
        Some("hang" | "rule2") if args.fail_at.is_none() => {}
        Some(_) => return Err(usage()),
    }
    if args.fault.is_some() && !args.alternate {
        return Err(RuntimeError::Invalid(
            "--fault needs --alternate: reads on one card to compare the spoiled one with".into(),
        ));
    }
    if args.fault.is_some() && !cfg!(feature = "testing") {
        return Err(RuntimeError::Invalid(
            "--fault needs a build with the feature `testing`: cargo build --features testing \
             --bin rllm-front"
                .into(),
        ));
    }
    // Before anything is loaded.
    if args.mode != "whole" {
        check_band(args.k)?;
    }
    if args.repeat == 0 || (args.keep && args.mode == "front") {
        return Err(usage());
    }
    if pipe && (args.main.is_none() || args.peer.is_none() || args.keep || args.wait_for.is_some())
    {
        return Err(usage());
    }
    Ok(args)
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Reads all of `prompt`, chunk by chunk. The token drawn after it, or None from a band of layers,
/// which draws nothing.
fn read_all(
    model: &mut Model<'_>,
    prompt: &[u32],
    session: &mut Session,
    sampling: &Sampling,
    random: &mut Random,
) -> Result<Option<u32>> {
    let mut rest = prompt;
    while !rest.is_empty() {
        match model.read(rest, session, sampling, random)? {
            Progress::Read(n) => rest = &rest[n..],
            Progress::Drawn(token) => return Ok(Some(token)),
        }
    }
    Ok(None)
}

fn say(role: &str, card: &Card) {
    println!(
        "FRONT CARD role={role} ordinal={} uuid={} total_mib={} name={}",
        card.ordinal,
        card.uuid,
        card.total_bytes >> 20,
        card.name
    );
}

/// Lists every card that the process sees, then names the two that `main` and `peer` ask for.
/// No context is made for it.
fn cards(main: &str, peer: &str) -> Result<(Card, Card)> {
    let seen = list_cards()?;
    for card in &seen {
        say("seen", card);
    }
    let (main, peer) = pick_cards(&seen, main, peer)?;
    say("main", main);
    say("peer", peer);
    Ok((main.clone(), peer.clone()))
}

/// What `Model::draw` and `TextOps::sample_row` say when no token can be drawn from the logits.
#[cfg(feature = "testing")]
const NOT_FINITE: &str = "logits are empty or not finite";

/// One read through the pipe that the front spoils on purpose (`--fault`). Whatever the read gives,
/// a token or an error, is printed for front_pair.py to judge. Of the draws after the first token,
/// only one that finds the logits empty or not finite is printed as a result; any other error of a
/// draw, and a failure of the card or of printing, ends the run.
#[cfg(feature = "testing")]
fn spoiled(
    args: &Args,
    kind: &str,
    model: &mut Model<'_>,
    prompt: &[u32],
    positions: usize,
    sampling: &Sampling,
) -> Result<()> {
    use rllm_runtime::model::Poke;
    let chunks = prompt.len().div_ceil(PREFILL_CHUNK);
    let front = model.front_mut().expect("attached");
    front.set_on(true);
    // The reader keeps waiting on this until the read is over, then stops.
    let mut release = None;
    let at = match kind {
        "fail" => {
            let at = args.fail_at.unwrap_or(chunks / 2);
            front.poke(Some(Poke::FailAt(at)));
            at
        }
        "hang" => {
            let (hold, wait) = std::sync::mpsc::channel::<()>();
            release = Some(hold);
            front.poke(Some(Poke::NeverAnswer(wait)));
            0
        }
        _ => {
            front.poke(Some(Poke::BreakRule2));
            0
        }
    };
    let deadline = front.timeout();
    let mut session = model.session(positions)?;
    let mut random = Random::new(SEED);
    let start = Instant::now();
    let read = read_all(model, prompt, &mut session, sampling, &mut random);
    let read = read.and_then(|token| model.synchronize().map(|()| token));
    let took = start.elapsed();
    drop(release);
    // Some pokes stay for the prompts after this one.
    if let Some(front) = model.front_mut() {
        front.poke(None);
    }
    let piped = model.last_read().piped;
    let (result, digest, first, drawn, error) = match read {
        Ok(Some(mut token)) => {
            let first = token;
            let digest = model.digest(&session)?;
            let mut drawn = Vec::new();
            let mut failed = None;
            for step in 1..=args.steps {
                let feed = Feed {
                    session: &mut session,
                    tokens: &[token],
                    sampling,
                    random: &mut random,
                };
                // Breaking rule 2 may also leave a state that the first token is still drawn from
                // and a later one is not (seen on two cards: "logits are empty or not finite" in a
                // step). That is a result to judge, not the end of the run. Only that: any other
                // error (of the card, of memory) ends the run.
                match model.step(&mut [feed]).remove(0) {
                    Ok(tokens) => {
                        token = tokens[0];
                        drawn.push(token.to_string());
                    }
                    Err(RuntimeError::Invalid(why)) if why == NOT_FINITE => {
                        failed = Some(format!("step {step}: {why}"));
                        break;
                    }
                    Err(e) => return Err(e),
                }
            }
            let drawn = if drawn.is_empty() {
                "-".into()
            } else {
                drawn.join(",")
            };
            let result = if failed.is_some() { "error" } else { "read" };
            (result, digest, first.to_string(), drawn, failed)
        }
        Ok(None) => (
            "error",
            "-".into(),
            "-".into(),
            "-".into(),
            Some("no token".into()),
        ),
        // Breaking rule 2 may leave values that no token can be drawn from ("logits are empty or
        // not finite"). The state after the prompt still says what the read left.
        Err(e) => (
            "error",
            model.digest(&session).unwrap_or_else(|_| "-".into()),
            "-".into(),
            "-".into(),
            Some(e.to_string()),
        ),
    };
    println!(
        "FRONT FAULT kind={kind} at={at} deadline_ms={} tokens={} ms={:.3} result={result} \
         piped={piped} digest={digest} token={first} steps={drawn} live={}",
        deadline.as_millis(),
        prompt.len(),
        ms(took),
        u8::from(model.front().is_some_and(|f| f.error().is_none()))
    );
    if let Some(why) = error {
        println!("FRONT FAULT ERROR {why}");
    }
    std::io::stdout().flush()?;
    Ok(())
}

/// `pipe K`: reads the prompt in one process on two cards, and on one card to compare.
fn pipe(args: &Args, name: &str, prompt: &[u32]) -> Result<()> {
    let prompt = &prompt[..args.tokens.unwrap_or(prompt.len()).min(prompt.len())];
    let chunks = prompt.len().div_ceil(PREFILL_CHUNK);
    if chunks < 3 {
        return Err(RuntimeError::Invalid(
            "a prompt of fewer than three chunks reads on one card".into(),
        ));
    }
    let (main, peer) = cards(
        args.main.as_deref().expect("checked"),
        args.peer.as_deref().expect("checked"),
    )?;
    let format = KvFormat::from_env()?;
    let kv = KvOptions {
        format,
        ..Default::default()
    };
    // The band first: it is the smaller load, and whatever fails on the peer card fails before
    // the long load of the main one.
    let front = Front::open(
        args.checkpoint.clone(),
        args.manifest.clone(),
        args.k,
        peer.ordinal,
        limits_for(1, prompt.len()),
        kv,
        BAND_READY,
    )?;
    let positions = prompt.len() + args.steps;
    let ctx = CudaContext::new(main.ordinal)?;
    let mut model = Model::open_on(
        ctx,
        &args.checkpoint,
        &args.manifest,
        true,
        limits_for(1, positions),
        kv,
    )?;
    println!(
        "FRONT MODE mode=pipe k={} kv={format} prompt={name} tokens={} chunks={chunks} probe={} \
         keep_prefixes=0 repeat={} alternate={} steps={} cut_one={} fault={}",
        args.k,
        prompt.len(),
        u8::from(args.probe),
        args.repeat,
        u8::from(args.alternate),
        args.steps,
        u8::from(args.cut_one),
        args.fault.as_deref().unwrap_or("-")
    );
    for (group, copies, bytes) in model.weight_bytes() {
        println!("FRONT WEIGHTS group={group} copies={copies} bytes={bytes}");
    }
    println!("FRONT HASHES verified={}", model.verified_hashes());
    let band = front.band();
    for (group, copies, bytes) in &band.weight_bytes {
        println!("FRONT PEER WEIGHTS group={group} copies={copies} bytes={bytes}");
    }
    println!(
        "FRONT PEER HASHES verified={} copies={}",
        band.verified_hashes, band.copies
    );
    for (piece, bytes) in &band.hand_over {
        println!("FRONT PEER HANDS piece={piece} bytes={bytes}");
    }
    model.attach_front(front)?;
    if let Some(ms) = args.timeout_ms {
        let front = model.front_mut().expect("attached");
        front.set_timeout(Duration::from_millis(ms));
    }
    let live = |model: &Model<'_>| match model.front().and_then(Front::error) {
        Some(why) => Err(RuntimeError::Invalid(format!("the front died: {why}"))),
        None => Ok(()),
    };
    let sampling = Sampling::default();

    // Before anything is timed: two chunks on one card, then three through the pipe, so that no
    // read pays for what only the first one needs on either card.
    for (tokens, piped) in [(PREFILL_CHUNK + 1, 0), (2 * PREFILL_CHUNK + 1, 3)] {
        let warm = &prompt[..tokens];
        let mut session = model.session(warm.len())?;
        let mut random = Random::new(SEED);
        read_all(&mut model, warm, &mut session, &sampling, &mut random)?;
        model.synchronize()?;
        live(&model)?;
        if model.last_read().piped != piped {
            return Err(RuntimeError::Invalid(format!(
                "{} chunks of the first {tokens} tokens went through the pipe, not {piped}",
                model.last_read().piped
            )));
        }
    }

    // One card first in even pairs, the pipe first in odd ones: A B B A.
    let paths: Vec<(usize, bool)> = (0..args.repeat)
        .flat_map(|pair| match (args.alternate, pair % 2) {
            (false, _) => vec![(pair, true)],
            (true, 0) => vec![(pair, false), (pair, true)],
            (true, _) => vec![(pair, true), (pair, false)],
        })
        .collect();
    for (rep, &(pair, piped)) in paths.iter().enumerate() {
        model.front_mut().expect("attached").set_on(piped);
        if args.cut_one {
            // No cut through the pipe: there the main card starts at layer K anyway.
            model.set_cut(if piped { 0 } else { args.k })?;
        }
        let path = if piped { "pipe" } else { "one" };
        let mut session = model.session(positions)?;
        model.probe(args.probe);
        let mut random = Random::new(SEED);
        let start = Instant::now();
        let token = read_all(&mut model, prompt, &mut session, &sampling, &mut random)?;
        model.synchronize()?;
        let took = start.elapsed();
        live(&model)?;
        let Some(mut token) = token else {
            return Err(RuntimeError::Invalid("the read drew no token".into()));
        };
        let first = token;
        let report = model.last_read().clone();
        if args.probe {
            // What a read on one card measured chunk by chunk is printed only when it was cut.
            let probes = model.take_probe();
            if args.cut_one && !piped {
                for (chunk, p) in probes.iter().enumerate() {
                    println!(
                        "FRONT CHUNK rep={rep} chunk={chunk} tokens={} front_ms={:.3} \
                         back_ms={:.3} cut={}",
                        p.tokens,
                        ms(p.front),
                        ms(p.back),
                        p.cut
                    );
                }
            }
            model.probe(false);
            let (mut wait, mut up, mut back) = (0.0, 0.0, 0.0);
            let (mut peer_stage, mut peer_layers, mut peer_down) = (0.0, 0.0, 0.0);
            for p in &report.chunks {
                println!(
                    "FRONT PIPE rep={rep} chunk={} tokens={} wait_ms={:.3} up_ms={:.3} \
                     back_ms={:.3} stage_ms={:.3} front_ms={:.3} down_ms={:.3}",
                    p.chunk,
                    p.tokens,
                    ms(p.wait),
                    ms(p.copy_up),
                    ms(p.back),
                    ms(p.reader.stage),
                    ms(p.reader.layers),
                    ms(p.reader.copy_down)
                );
                wait += ms(p.wait);
                up += ms(p.copy_up);
                back += ms(p.back);
                peer_stage += ms(p.reader.stage);
                peer_layers += ms(p.reader.layers);
                peer_down += ms(p.reader.copy_down);
            }
            println!(
                "FRONT PARTS rep={rep} path={path} stage_ms={:.3} head_ms={:.3} \
                 final_wait_ms={:.3} wait_ms={wait:.3} up_ms={up:.3} back_ms={back:.3} \
                 peer_stage_ms={peer_stage:.3} peer_layers_ms={peer_layers:.3} \
                 peer_down_ms={peer_down:.3}",
                ms(report.stage),
                ms(report.head),
                ms(report.final_wait)
            );
        }
        let digest = model.digest(&session)?;
        let mut drawn = Vec::new();
        for _ in 0..args.steps {
            let feed = Feed {
                session: &mut session,
                tokens: &[token],
                sampling: &sampling,
                random: &mut random,
            };
            token = model.step(&mut [feed]).remove(0)?[0];
            drawn.push(token.to_string());
        }
        let drawn = match drawn.is_empty() {
            true => "-".into(),
            false => drawn.join(","),
        };
        println!(
            "FRONT READ rep={rep} pair={pair} path={path} tokens={} ms={:.3} tok_s={:.1} \
             piped={} digest={digest} token={first} steps={drawn}",
            prompt.len(),
            ms(took),
            prompt.len() as f64 / took.as_secs_f64(),
            report.piped
        );
        std::io::stdout().flush()?;
    }
    if args.cut_one {
        model.set_cut(0)?;
    }
    #[cfg(feature = "testing")]
    if let Some(kind) = &args.fault {
        spoiled(args, kind, &mut model, prompt, positions, &sampling)?;
    }
    let [workspace, state, kv] = model.front().expect("attached").band_peak_bytes();
    println!("FRONT PEER PEAK workspace={workspace} state={state} kv={kv}");
    let [workspace, state, kv] = model.peak_bytes();
    println!("FRONT PEAK workspace={workspace} state={state} kv={kv}");
    let blocks = model
        .kv_blocks()
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>();
    let pages = model.kv_pages();
    println!(
        "FRONT KV block_bytes={} peak_pages={} pages={}",
        blocks.join(","),
        pages[2],
        pages[3]
    );
    println!("FRONT OK");
    Ok(())
}

fn main() -> Result<()> {
    let first: Vec<String> = std::env::args().skip(1).take(4).collect();
    if let [mode, main, peer] = first.as_slice()
        && mode == "cards"
    {
        cards(main, peer)?;
        println!("FRONT OK");
        return Ok(());
    }
    let args = args()?;
    let prompts: Vec<(String, Vec<u32>)> = serde_json::from_slice(&std::fs::read(&args.prompts)?)?;
    let [(name, prompt)] = prompts.as_slice() else {
        return Err(RuntimeError::Invalid("expected one prompt".into()));
    };
    if args.mode == "pipe" {
        return pipe(&args, name, prompt);
    }
    if prompt.len() <= PREFILL_CHUNK {
        return Err(RuntimeError::Invalid(
            "expected a prompt of several chunks".into(),
        ));
    }
    let chunks = prompt.len().div_ceil(PREFILL_CHUNK);
    let format = KvFormat::from_env()?;
    let kv = KvOptions {
        format,
        ..Default::default()
    };
    let limits = limits_for(1, prompt.len());
    let (dir, manifest) = (&args.checkpoint, &args.manifest);
    let mut model = match args.mode.as_str() {
        "front" => Model::open_front(dir, manifest, args.k, limits, kv)?,
        _ => Model::open_with_kv(dir, manifest, true, limits, kv)?,
    };
    if args.mode == "split" {
        model.set_cut(args.k)?;
    }
    println!(
        "FRONT MODE mode={} k={} kv={format} prompt={name} tokens={} chunks={chunks} probe={} \
         keep_prefixes={} repeat={}",
        args.mode,
        args.k,
        prompt.len(),
        u8::from(args.probe),
        u8::from(args.keep),
        args.repeat
    );
    for (group, copies, bytes) in model.weight_bytes() {
        println!("FRONT WEIGHTS group={group} copies={copies} bytes={bytes}");
    }
    println!("FRONT HASHES verified={}", model.verified_hashes());
    let sampling = Sampling::default();

    // Two chunks first, so that no read pays for what only the first one needs.
    {
        let warm = &prompt[..PREFILL_CHUNK + 1];
        let mut session = model.session(warm.len())?;
        read_all(
            &mut model,
            warm,
            &mut session,
            &sampling,
            &mut Random::new(SEED),
        )?;
    }
    if let Some(file) = &args.wait_for {
        println!("FRONT READY");
        std::io::stdout().flush()?;
        while !file.exists() {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    // The band digest covers layers 0..K, or all of them.
    let layers = if args.k == 0 { 40 } else { args.k };
    for rep in 0..args.repeat {
        let mut session = if args.keep {
            // Empty again, so that no read finds the last one.
            model.keep_prefixes(None)?;
            let opened = model.open_prompt(prompt, None, prompt.len())?;
            if opened.cached != 0 {
                return Err(RuntimeError::Invalid("the store was not empty".into()));
            }
            opened.session
        } else {
            model.session(prompt.len())?
        };
        model.probe(args.probe);
        let mut random = Random::new(SEED);
        let start = Instant::now();
        let token = read_all(&mut model, prompt, &mut session, &sampling, &mut random)?;
        model.synchronize()?;
        let took = start.elapsed();
        // Only a band draws nothing, and a band always draws nothing.
        if token.is_none() != (args.mode == "front") {
            return Err(RuntimeError::Invalid(format!(
                "{} drew {token:?}",
                args.mode
            )));
        }
        let token = token.map_or("none".into(), |t| t.to_string());
        if args.probe {
            let probes = model.take_probe();
            if probes.len() != chunks {
                return Err(RuntimeError::Invalid(format!(
                    "{} chunks measured of {chunks}",
                    probes.len()
                )));
            }
            for (chunk, p) in probes.iter().enumerate() {
                println!(
                    "FRONT CHUNK rep={rep} chunk={chunk} tokens={} front_ms={:.3} back_ms={:.3} \
                     cut={}",
                    p.tokens,
                    ms(p.front),
                    ms(p.back),
                    p.cut
                );
            }
            let digest = model.band_digest(&session, layers)?;
            println!("FRONT BAND rep={rep} layers={layers} digest={digest}");
            model.probe(false);
        }
        if args.keep {
            model.settle_prefixes();
            let stats = model.prefix_stats().expect("kept");
            let kept = &stats.store;
            println!(
                "FRONT STORE rep={rep} prompts={} hits={} hit_tokens={} cut_short={} failed={} \
                 blocks={} snapshots={} bytes={}",
                stats.prompts,
                stats.hits,
                stats.hit_tokens,
                stats.cut_short,
                u8::from(stats.failed),
                kept.blocks,
                kept.snapshots,
                kept.bytes
            );
            // A store that kept nothing would have cost nothing.
            if kept.blocks == 0 || kept.snapshots == 0 || stats.cut_short != 0 || stats.failed {
                return Err(RuntimeError::Invalid(
                    "the prefix store did not keep the prompt".into(),
                ));
            }
            model.close(session);
        }
        println!(
            "FRONT TOTAL rep={rep} tokens={} ms={:.3} tok_s={:.1} probe={} token={token}",
            prompt.len(),
            ms(took),
            prompt.len() as f64 / took.as_secs_f64(),
            u8::from(args.probe)
        );
    }
    let [workspace, state, kv] = model.peak_bytes();
    println!("FRONT PEAK workspace={workspace} state={state} kv={kv}");
    let blocks = model
        .kv_blocks()
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>();
    let pages = model.kv_pages();
    println!(
        "FRONT KV block_bytes={} peak_pages={} pages={}",
        blocks.join(","),
        pages[2],
        pages[3]
    );
    println!("FRONT OK");
    Ok(())
}
