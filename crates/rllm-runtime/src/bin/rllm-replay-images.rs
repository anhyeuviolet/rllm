//! Holds the text model to a reference whose prompts have images, or to the text reference, which
//! has none and must give what the other replays give. Ends with REPLAY_OK, or REPLAY_MISSED and
//! code 3 when something does not hold. Any other code: no verdict.
//!
//! `strip` needs no reference: it holds the model to itself on two cards (`replay_images::strip`).
//! It ends with REPLAY_NOT_JUDGED and code 4 when nothing was missed but a case did not happen.
use cudarc::driver::CudaContext;
use rllm_cuda::{list_cards, pick_cards};
use rllm_runtime::{
    Result, RuntimeError,
    attention::replay_attention_with,
    decoder::replay_decoder_with,
    first_token::replay_text_with,
    kv,
    kv_format::{BF16, KvFormat},
    model::{Front, KvOptions, Model, check_band, limits_for},
    ple::replay_ple_with,
    replay::RunReport,
    replay_images::{
        Mistake, ReplayOptions,
        strip::{self, Tally, Verdict},
    },
    summary::Summary,
};
use std::{
    ops::Range,
    path::Path,
    time::{Duration, Instant},
};

const USAGE: &str = "rllm-replay-images PART CHECKPOINT REFERENCE [--images CARD] [--manifest DIR]
  [--prompt NAME] [--layers START..END] [--chunk TOKENS] [--mistake NAME] [--summary FILE]
rllm-replay-images strip CHECKPOINT PROMPTS.json --images CARD --manifest DIR --main UUID --peer UUID
  [--front-layers K] [--longest TOKENS]

  PART        text, decoder, attention or ple: each block from the input that the reference saved,
              with the limits of its tolerance.json (as rllm-replay-text and the others)
              live: the whole model on one card, which holds all of it. What enters the layers to
              the bit, the tokens where the reference is not near a tie, the drift without a limit
  --images    the card of vision.py make, with the vectors of the images
  --manifest  the directory of manifest.json and placement.json, for live
  --layers    not for live. text reads the ends of the model whatever the layers
  --chunk     attention: feed the saved input in pieces of so many tokens
  --mistake   put in one mistake on purpose, to see the replay miss: vectors-one-row-off or
              index-positions

  strip       the whole model on the main card, layers 0..K (default 10) on the peer card: prompts
              with images through both and on the main card alone leave the same state, and so do
              prompts with the kept prefixes on and off. PROMPTS.json is what long_states.py prompts
              writes; its longest prompt, cut to --longest (default 88000), is the text. Keys and
              values as RLLM_KV_FORMAT says";

/// How long the band may take to load, as `rllm-front` gives it.
const BAND_READY: Duration = Duration::from_secs(1800);
/// Every wait for the band. Speed is not judged here, and a first read pays for what only it needs.
const BAND_WAIT: Duration = Duration::from_secs(30);
/// Layers of the band, as `rllm-server` has them.
const BAND_LAYERS: usize = 10;
const LONGEST: usize = 88_000;
/// Host memory for the kept prefixes: the prompts of the store have three blocks each.
const KEPT_BYTES: usize = 4 << 30;

#[derive(Debug, Default, PartialEq)]
struct Args {
    paths: Vec<String>,
    card: Option<String>,
    manifest: Option<String>,
    mistake: Option<Mistake>,
    prompt: Option<String>,
    layers: Option<Range<usize>>,
    chunk: Option<usize>,
    /// Of `strip`.
    main: Option<String>,
    peer: Option<String>,
    front_layers: Option<usize>,
    longest: Option<usize>,
}

fn parse(args: &[String]) -> Option<Args> {
    let mut read = Args::default();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        if !arg.starts_with("--") {
            read.paths.push(arg.clone());
            continue;
        }
        let value = args.next()?;
        match arg.as_str() {
            "--images" => read.card = Some(value.clone()),
            "--manifest" => read.manifest = Some(value.clone()),
            "--prompt" => read.prompt = Some(value.clone()),
            "--mistake" => read.mistake = Some(Mistake::named(value)?),
            "--chunk" => read.chunk = Some(value.parse().ok().filter(|&n| n > 0)?),
            "--main" => read.main = Some(value.clone()),
            "--peer" => read.peer = Some(value.clone()),
            "--front-layers" => read.front_layers = Some(value.parse().ok()?),
            "--longest" => read.longest = Some(value.parse().ok()?),
            "--layers" => {
                let (from, to) = value.split_once("..")?;
                read.layers = Some(from.parse().ok()?..to.parse().ok()?);
            }
            _ => return None,
        }
    }
    let [part, _, _] = read.paths.as_slice() else {
        return None;
    };
    // An option that a part would leave aside is no option of it.
    if part == "strip" {
        let given = [&read.card, &read.manifest, &read.main, &read.peer];
        let other = read.prompt.is_some()
            || read.layers.is_some()
            || read.chunk.is_some()
            || read.mistake.is_some();
        return (given.iter().all(|g| g.is_some()) && !other).then_some(read);
    }
    let of_strip = read.main.is_some()
        || read.peer.is_some()
        || read.front_layers.is_some()
        || read.longest.is_some();
    if of_strip {
        return None;
    }
    let known = match part.as_str() {
        "live" => read.manifest.is_some() && read.layers.is_none(),
        "text" | "decoder" | "attention" | "ple" => read.manifest.is_none(),
        _ => false,
    };
    let fits = (read.chunk.is_none() || part == "attention")
        && (read.layers.is_none() || part != "ple")
        // The blocks of the other parts see neither the vectors nor the positions.
        && match read.mistake {
            None => true,
            Some(Mistake::VectorsOneRowOff) => part == "text" || part == "live",
            Some(Mistake::IndexPositions) => part == "attention" || part == "live",
        };
    (known && fits).then_some(read)
}

fn live(ckpt: &Path, reference: &Path, manifest: &Path, options: &ReplayOptions<'_>) -> Result<()> {
    let run: RunReport = serde_json::from_slice(&std::fs::read(reference.join("run.json"))?)?;
    let longest = run.run.prompts.iter().map(|p| p.ids.len()).max();
    let positions = longest.unwrap_or_default() + 1;
    let config = std::fs::read(ckpt.join("config.json"))?;
    let text = rllm_checkpoint::qwen4::Config::parse(&config)?.text_config;
    let limits = limits_for(1, positions);
    let layout = kv::layout(&text, limits.positions(), &BF16)?;
    let kv = KvOptions {
        pages: Some(layout.pages(limits.positions())),
        format: &BF16,
        ..Default::default()
    };
    let mut model = Model::open_with_kv(ckpt, manifest, true, limits, kv)?;
    model.replay_prompts(reference, options)?;
    println!("PEAK workspace,state,kv={:?}", model.peak_bytes());
    Ok(())
}

/// The part `strip`: loads the band, then the model, and runs every case.
fn strip(args: &Args) -> Result<Verdict> {
    let [ckpt, prompts] = [1, 2].map(|i| Path::new(&args.paths[i]));
    let given = |arg: &Option<String>| arg.clone().expect("parse saw it");
    let (card, manifest) = (given(&args.card), given(&args.manifest));
    let k = args.front_layers.unwrap_or(BAND_LAYERS);
    check_band(k)?;
    let prompts: Vec<(String, Vec<u32>)> = serde_json::from_slice(&std::fs::read(prompts)?)?;
    let text = prompts.into_iter().map(|(_, ids)| ids).max_by_key(Vec::len);
    let text = text.ok_or_else(|| RuntimeError::Invalid("no prompts".into()))?;
    let vectors = strip::card_vectors(Path::new(&card))?;
    let cases = strip::strip_cases(&text, &vectors, args.longest.unwrap_or(LONGEST))?;
    let kept = strip::store_cases(&text, &vectors)?;
    let longest = cases.iter().chain(&kept).map(|c| c.ids.len()).max();
    let positions = longest.unwrap_or_default() + strip::STEPS + 1;

    let seen = list_cards()?;
    let (main, peer) = pick_cards(&seen, &given(&args.main), &given(&args.peer))?;
    println!(
        "STRIP CARDS main={} ({}) peer={} ({})",
        main.uuid, main.name, peer.uuid, peer.name
    );
    let options = KvOptions {
        format: KvFormat::from_env()?,
        ..Default::default()
    };
    let limits = limits_for(1, positions);
    let began = Instant::now();
    // The band first, as the server loads it.
    let front = Front::open(
        ckpt.into(),
        manifest.clone().into(),
        k,
        peer.ordinal,
        limits,
        options,
        BAND_READY,
    )?;
    let ctx = CudaContext::new(main.ordinal)?;
    let mut model = Model::open_on(ctx, ckpt, Path::new(&manifest), true, limits, options)?;
    model.attach_front(front)?;
    model.front_mut().expect("attached").set_timeout(BAND_WAIT);
    println!(
        "STRIP LOADED k={k} positions={positions} in {:.1} s",
        began.elapsed().as_secs_f64()
    );
    let mut tally = Tally::default();
    strip::both(&mut model, &cases, &kept, &vectors, KEPT_BYTES, &mut tally)?;
    let front = model.front().expect("attached");
    if let Some(why) = front.error() {
        return Err(RuntimeError::Invalid(format!("the strip died: {why}")));
    }
    println!(
        "PEAK main workspace,state,kv={:?} peer={:?} in {:.1} s",
        model.peak_bytes(),
        front.band_peak_bytes(),
        began.elapsed().as_secs_f64()
    );
    // The most that was resident, the mapped n-gram table with it, and what is the process's own now.
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in status.lines() {
        if line.starts_with("VmHWM:") || line.starts_with("RssAnon:") {
            println!("HOST {}", line.replace('\t', " "));
        }
    }
    Ok(tally.verdict())
}

fn main() -> Result<()> {
    let (mut summary, args) = Summary::arguments()?;
    let args = parse(&args).ok_or_else(|| RuntimeError::Invalid(USAGE.into()))?;
    if args.paths[0] == "strip" {
        match strip(&args)? {
            Verdict::Ok(what) => println!("REPLAY_OK strip: {what}"),
            Verdict::Missed(what) => {
                println!("REPLAY_MISSED strip: {what}");
                std::process::exit(3);
            }
            Verdict::NotJudged(what) => {
                println!("REPLAY_NOT_JUDGED strip: {what}");
                std::process::exit(4);
            }
        }
        return Ok(());
    }
    let options = ReplayOptions {
        card: args.card.as_deref().map(Path::new),
        mistake: args.mistake,
        prompt: args.prompt.as_deref(),
        layers: args.layers.clone(),
        chunk: args.chunk,
    };
    let part = args.paths[0].as_str();
    let [ckpt, reference] = [1, 2].map(|i| Path::new(&args.paths[i]));
    let (o, s) = (&options, &mut summary);
    let held = match part {
        "text" => replay_text_with(ckpt, reference, 0, o, s),
        "decoder" => replay_decoder_with(ckpt, reference, 0, o, s),
        "attention" => replay_attention_with(ckpt, reference, 0, o, s),
        "ple" => replay_ple_with(ckpt, reference, 0, o, s),
        _ => {
            let manifest = args.manifest.as_deref().expect("parse saw it");
            live(ckpt, reference, Path::new(manifest), o)
        }
    };
    match held {
        Ok(()) => {
            summary.write()?;
            println!("REPLAY_OK {part}");
            Ok(())
        }
        Err(RuntimeError::Verification(what)) => {
            println!("REPLAY_MISSED {part}: {what}");
            std::process::exit(3);
        }
        Err(e) => Err(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arguments_are_read_or_refused() {
        let read = |line: &str| {
            let args: Vec<_> = line.split_whitespace().map(String::from).collect();
            parse(&args)
        };
        let a = read("attention c r --images k --prompt p --layers 0..4 --chunk 2048").unwrap();
        assert_eq!(a.paths, ["attention", "c", "r"]);
        assert_eq!(
            (a.card.as_deref(), a.prompt.as_deref()),
            (Some("k"), Some("p"))
        );
        assert_eq!((a.layers, a.chunk), (Some(0..4), Some(2048)));
        for good in [
            "text c r",
            "decoder c r --layers 0..4",
            "ple c r --images k",
            "live c r --manifest m",
            "live c r --manifest m --images k --mistake index-positions",
            "live c r --manifest m --images k --mistake vectors-one-row-off",
            "text c r --images k --mistake vectors-one-row-off",
            "attention c r --images k --mistake index-positions",
            "strip c p --images k --manifest m --main a --peer b",
            "strip c p --images k --manifest m --main a --peer b --front-layers 8 --longest 9000",
        ] {
            assert!(read(good).is_some(), "{good}");
        }
        for bad in [
            "",
            "text c",
            "text c r x",
            "other c r",
            "text c r --what 1",
            "text c r --images",
            "text c r --chunk 8",
            "text c r --manifest m",
            "attention c r --chunk 0",
            "attention c r --layers 4",
            "ple c r --layers 0..4",
            "live c r",
            "live c r --manifest m --layers 0..4",
            "live c r --manifest m --mistake none",
            // A mistake that the part cannot see would pass, and look like a replay that is blind.
            "decoder c r --images k --mistake index-positions",
            "text c r --images k --mistake index-positions",
            "attention c r --images k --mistake vectors-one-row-off",
            "strip c p --images k --manifest m --main a",
            "strip c p --manifest m --main a --peer b",
            "strip c p --images k --main a --peer b",
            // It puts in its own mistakes, and reads whole prompts.
            "strip c p --images k --manifest m --main a --peer b --mistake index-positions",
            "strip c p --images k --manifest m --main a --peer b --chunk 8",
            "live c r --manifest m --main a --peer b",
            "text c r --longest 9000",
        ] {
            assert!(read(bad).is_none(), "{bad}");
        }
    }
}
