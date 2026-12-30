//! For the measurement of `rllm-mtp-round` only. No draft state belongs to a service model or
//! session.
use super::*;
use crate::{attention::RopeViews, gemm::Fp8BlockGemm, kv_format::FP8, workspace::uninit};
use cudarc::driver::{CudaFunction, CudaSlice, LaunchConfig, PushKernelArg};
use serde_json::{Value, json};

mod draft;
mod link;
mod verify;

const PAST: [usize; 2] = [16_000, 88_000];
const POSITIONS: usize = 88_000 + PREFILL_CHUNK;
const STEPS: usize = 64;
const SAMPLES: usize = 5;
const MAX_VERIFY_TOKENS: usize = 8;
const WIDTH: usize = 8192;
const H: usize = 2048;
const MIB: usize = 1 << 20;
const LAYER: usize = 3;

fn invalid(reason: &str) -> RuntimeError {
    RuntimeError::Invalid(reason.into())
}

fn elapsed(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.
}

fn next(seed: &mut u64) -> usize {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    (*seed >> 32) as usize
}

fn ids(n: usize, row: usize) -> Vec<u32> {
    let mut seed = 100 + row as u64;
    (0..n).map(|_| (next(&mut seed) % VOCAB) as u32).collect()
}

fn order(n: usize, pass: usize) -> Vec<usize> {
    let mut seed = 10 + pass as u64;
    let mut cells: Vec<_> = (0..n).collect();
    for i in (1..n).rev() {
        cells.swap(i, next(&mut seed) % (i + 1));
    }
    cells
}

fn median_steps(n: usize, mut step: impl FnMut() -> Result<f64>) -> Result<f64> {
    step()?;
    step()?;
    let mut times = (0..n).map(|_| step()).collect::<Result<Vec<_>>>()?;
    times.sort_by(f64::total_cmp);
    Ok(times[n / 2])
}

fn sample(mut cell: Value, times: &mut Vec<f64>, ms: f64, steps: usize) -> f64 {
    let median = summarize(&mut cell, times, ms, "ms");
    cell["steps"] = json!(steps);
    cell["sample"] = json!(times.len());
    cell["ms"] = json!(ms);
    println!("{cell}");
    median
}

fn summarize(cell: &mut Value, times: &mut Vec<f64>, ms: f64, field: &str) -> f64 {
    times.push(ms);
    times.sort_by(f64::total_cmp);
    let median = times[times.len() / 2];
    if times.len() == SAMPLES {
        cell[format!("median_{field}")] = json!(median);
        cell[format!("range_{field}")] = json!([times[0], times[SAMPLES - 1]]);
    }
    median
}

fn table(report: &mut Value, past: usize) -> &mut Value {
    if past == PAST[0] {
        &mut report["at_16k"]
    } else {
        report
    }
}

fn room(ctx: &CudaContext, need: usize) -> Result<usize> {
    let (free, _) = ctx.mem_get_info()?;
    if free < need {
        return Err(RuntimeError::Invalid(format!(
            "memory miss on device {}: free {free} bytes, need {need}",
            ctx.ordinal()
        )));
    }
    Ok(free)
}

const MTP_BYTES: usize = 912_139_776;

struct Reading {
    before: usize,
    low: usize,
    #[cfg(test)]
    device: usize,
    #[cfg(test)]
    context: usize,
}

fn monitor(device: usize, f: impl FnOnce() -> Result<()>) -> Result<Reading> {
    let (ready, start) = std::sync::mpsc::channel();
    let (stop, rx) = std::sync::mpsc::channel::<()>();
    let (send, done) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let poll = || -> Result<Reading> {
            let ctx = CudaContext::new_non_primary(device, 0)?;
            rllm_cuda::context::bind(&ctx)?;
            // Take the baseline with the poller's own context already resident.
            let before = ctx.mem_get_info()?.0;
            let _ = ready.send(());
            let mut low = before;
            loop {
                low = low.min(ctx.mem_get_info()?.0);
                if !matches!(
                    rx.recv_timeout(Duration::from_millis(2)),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                ) {
                    return Ok(Reading {
                        before,
                        low,
                        #[cfg(test)]
                        device: ctx.ordinal(),
                        #[cfg(test)]
                        context: ctx.cu_ctx() as usize,
                    });
                }
            }
        };
        let _ = send.send(poll());
    });
    let result = if link::wait(&start).is_some() {
        f()
    } else {
        Ok(())
    };
    drop(stop);
    let minimum = link::wait(&done).ok_or_else(|| invalid("memory poll failed"))?;
    result?;
    minimum
}

fn description() -> Value {
    json!({
        "layer": LAYER, "checkpoint_bytes":MTP_BYTES,
        "header_shapes":{
            "mtp.fc_embedding.weight":[H,H],"mtp.fc_hidden.weight":[H,H],
            "mtp.pre_fc_norm_embedding":[H],"mtp.pre_fc_norm_hidden":[WIDTH],
            "mtp.hyper_connection_mixer":{"hc_norm":[WIDTH],"input_mix_weight_down":[256,WIDTH],"input_mix_weight_up":[WIDTH,256]},
            "mtp.layers.0":{"q_proj":[8192,H],"k_proj":[512,H],"v_proj":[512,H],"o_proj":[H,4096],"index_qk_proj":[640,H],
              "fp8_experts":256,"expert_shape":[512,H],"shared_expert":true,"hyper_connections":2}
        },
        "projection":"BF16 once per token and once per hidden branch, broadcast and add. No PLE.",
        "differences":[
            ["unknown","Checkpoint layer 3 supplies attention, hyper connections and experts. No mtp weights loaded."],
            ["unknown","Embedding slices supply the two projections. Addition and per-branch RMS groups are assumed."],
            ["unknown","BF16 norm parameters are one (kernel uses 1+w). Private mixer matrices use seeded noise."],
            ["unknown","Synthetic hidden states and tokens, aligned starts up to 252 positions before the prompt end, rotating draft sessions. Verification advances its own full prompt."],
            ["unknown","Greedy drafts without acceptance or rollback. Catch-up uses independent inputs and fresh selection per missing position, without a head."],
            ["cheaper","Draft prefix restoration outside the clock. Prompt timing repeats a prepared 2048-token chunk."],
            ["unknown","Peer prompt timing includes pinned staging at both lengths. Separate peer draft returns to a device buffer, rounds use the verification upload."],
            ["dearer","Separate broadcast and add, router input snapshot, full verification logits returned in addition to sampled rows."],
            ["cheaper","Draft metadata and main hidden inputs staged before timing. No scheduling or concurrent service load."],
            ["unknown","FP8 experiment packs the shared BF16 head. Four rows read four matrices versus one BF16 matrix."],
            ["unknown","Peer capacity reserves 852 MiB for vision. Additional vision workspace is unmeasured."]
        ],
        "traffic":"Logical weight bytes before caching. Routed gate, up and down for eight choices per row, shared BF16 gate, up and logit per row, shared down and router once per depth. Distinct counts exclude shared.",
        "clock":"The verify cells use step_ms (verify_ms), default sampling through Model::step. logits_ms replays the same inputs with greedy draws and one full BF16 download. Rounds and their sums use logits_ms for a verifier that needs all rows on CPU. The round also includes handoff.",
        "catch_up":"Full acceptance: lower bound corrects the last position only. Upper bound also replaces every intermediate draft hidden input with the main hidden input. Which positions need correction is unknown.",
        "memory":"Free memory sampled every 2 ms in a separate CUDA context on the placement device. Minimum free includes that context. Peak delta excludes its startup cost. Short allocations can escape observation.",
        "seed":924
    })
}

fn compare(report: &mut Value) {
    for past in PAST {
        let t = table(report, past);
        for n in [1, 4] {
            let suffix = if n == 1 { "" } else { "_4" };
            for d in 1..=3 {
                let verify = t["logits_ms"][format!("{n}x{}", d + 1)].as_f64();
                for card in [Card::Main, Card::Fp8, Card::Peer] {
                    let name = card.name();
                    let c = &t["card"][name];
                    let get = |kind: &str, i: usize| {
                        c[format!("{kind}_ms{suffix}")][i.to_string()].as_f64()
                    };
                    let (Some(round), Some(one), Some(two)) =
                        (get("round", d), get("catch_up", 1), get("catch_up", 2))
                    else {
                        continue;
                    };
                    let sum = get("draft", d).zip(verify).map(|(a, b)| a + b);
                    let upper = get("catch_up", d).map(|ms| round + ms);
                    t["card"][name]["comparison"][format!("{n}x{d}")] = json!({
                        "round_ms":round,"sum_ms":sum,"round_minus_sum_ms":sum.map(|s| round-s),
                        "lower_bound_ms":round+one,"upper_bound_ms":upper,
                        "lower_bound_corrections":1,"upper_bound_corrections":d,
                        "with_one_ms":round+one,"with_two_ms":round+two
                    });
                }
            }
        }
    }
}

static REPORT: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn save(path: &Path, report: &Value) -> Result<()> {
    let _guard = REPORT.lock().unwrap();
    write_report(path, report)
}

fn write_report(path: &Path, report: &Value) -> Result<()> {
    let mut name = path.as_os_str().to_owned();
    name.push(".tmp");
    std::fs::write(&name, serde_json::to_vec_pretty(report)?)?;
    std::fs::rename(name, path)?;
    Ok(())
}

/// Stop even if the measuring thread is stuck in a device call.
pub fn deadline(path: &Path) {
    finish_at_deadline(path, |code| std::process::exit(code));
}

fn finish_at_deadline(path: &Path, finish: impl FnOnce(i32)) {
    // Hold the lock from the read through exit. No save can pass the timer.
    let _guard = REPORT.lock().unwrap();
    let mut report = std::fs::read(path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .unwrap_or_else(|| json!({"complete":false}));
    let progress = report["progress"].clone();
    let order = progress["order"].as_str().unwrap_or("forward");
    let part = progress["part"].as_str().unwrap_or("unknown");
    let pass = if order == "forward" {
        &mut report
    } else {
        &mut report["reverse"]
    };
    if pass["parts"][part].is_null() {
        pass["parts"][part] = json!({"status":"miss","reason":"deadline"});
        if part == "verify" {
            pass["verify_incomplete"] = json!(true);
        }
        if let Err(error) = write_report(path, &report) {
            eprintln!("rllm-mtp-round cannot save deadline: {error}");
        }
    }
    eprintln!("rllm-mtp-round exceeded its time budget at part={part} order={order}");
    finish(i32::from(report["complete"] != true));
}

fn run_schedule(
    output: &Path,
    mut run: impl FnMut(Option<Card>, &mut Value) -> Result<()>,
) -> Result<()> {
    let mut report = json!({"stand_in":description(),"complete":false});
    let mut missing = false;
    let mut parts = [Some(Card::Main), Some(Card::Fp8), Some(Card::Peer), None];
    for reverse in [false, true] {
        let mut pass = json!({"card":{},"verify_ms":{},"at_16k":{"card":{},"verify_ms":{}}});
        if reverse {
            report["reverse"] = pass.clone();
        }
        for part in parts.into_iter().chain([Some(Card::VerifyWide)]) {
            let name = part.map_or("verify", Card::name);
            let wide = part == Some(Card::VerifyWide);
            // Publish the previous result and the next part together. The
            // last wide measurement starts with the main table complete.
            report["progress"] =
                json!({"part":name,"order":if reverse { "reverse" } else { "forward" }});
            report["complete"] = json!(reverse && wide && !missing);
            save(output, &report)?;
            println!("{}", json!({"kind":"part","part":name,"reverse":reverse}));
            let status = match run(part, &mut pass) {
                Ok(()) => json!({"status":"ok"}),
                Err(e) => {
                    missing |= !wide;
                    if part.is_none() {
                        pass["verify_incomplete"] = json!(true);
                    }
                    json!({"status":"miss","reason":e.to_string()})
                }
            };
            println!(
                "{}",
                json!({"kind":"result","part":name,"reverse":reverse,"result":status})
            );
            pass["parts"][name] = status;
            if !wide {
                compare(&mut pass);
            }
            if reverse {
                report["reverse"] = pass.clone();
            } else {
                for (key, value) in pass.as_object().unwrap() {
                    report[key] = value.clone();
                }
            }
        }
        parts.reverse();
    }
    if let Err(error) = save(output, &report) {
        // The last save adds only the optional result.
        eprintln!("rllm-mtp-round cannot save reverse verify_wide: {error}");
    }
    if missing {
        Err(invalid("incomplete measurement, see parts in report"))
    } else {
        Ok(())
    }
}

/// Main card 0, peer 1. The front shares its embedding and scratch with the draft.
pub fn run(checkpoint: &Path, manifest: &Path, output: &Path) -> Result<()> {
    match std::fs::remove_file(output) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
        _ => {}
    }
    let result = measure(checkpoint, manifest, output);
    if let Err(error) = &result
        && !output.try_exists()?
    {
        save(
            output,
            &json!({"complete":false,"status":"miss","reason":error.to_string(),"stand_in":description()}),
        )?;
    }
    result
}

fn measure(checkpoint: &Path, manifest: &Path, output: &Path) -> Result<()> {
    let ctx = CudaContext::new(0)?;
    room(&ctx, 36_116 * MIB)?;
    let config =
        rllm_checkpoint::qwen4::Config::parse(&std::fs::read(checkpoint.join("config.json"))?)?;
    let layout = kv::layout(&config.text_config, POSITIONS as u64, &FP8)?;
    // The front forgets the layers past its cut. Count the whole model here.
    let pools = draft::Pools::new(&config.text_config)?;
    let pages = PAST
        .iter()
        .map(|&p| 4 * layout.pages((p + (STEPS + 2) * MAX_VERIFY_TOKENS) as u64))
        .sum();
    let mut model = Model::open_on(
        ctx,
        checkpoint,
        manifest,
        true,
        limits_for(8, POSITIONS),
        KvOptions {
            pages: Some(pages),
            format: &FP8,
            ..Default::default()
        },
    )?;
    let mut prompts = None;
    run_schedule(output, |part, report| {
        if part == Some(Card::VerifyWide) {
            if prompts.is_none() {
                return Err(invalid("no prompts for wide verify"));
            }
            report["wide"] = json!({
                "at_16k":{"card":{},"verify_ms":{},"step_ms":{},"logits_ms":{}},
                "at_88k":{"card":{},"verify_ms":{},"step_ms":{},"logits_ms":{}}
            });
            return verify::measure_wide(&mut model, prompts.as_mut().unwrap(), report);
        }
        if prompts.is_none() {
            match verify::Bank::new(&mut model) {
                Ok(bank) => prompts = Some(bank),
                Err(e) if part.is_none() => return Err(e),
                Err(e) => report["round_error"] = json!(e.to_string()),
            }
        }
        let rounds = prompts.is_some();
        match part {
            None => {
                let low = monitor(model.stream.context().ordinal(), || {
                    verify::measure(&mut model, prompts.as_mut().unwrap(), report)
                })?;
                report["verify_minimum_free_bytes"] = json!(low.low);
            }
            Some(Card::Peer) => {
                let head = draft::HostHead::read(&model)?;
                let band = BandBudget::of(&model.manifest, 10, DEFAULT_POSITIONS, &FP8)?;
                link::peer(&mut model, prompts.as_mut(), move |link| {
                    let ctx = CudaContext::new(1)?;
                    room(&ctx, (band.total() - CONTEXT_BYTES) as usize)?;
                    let mut front = Model::open_front_on(
                        ctx,
                        checkpoint,
                        manifest,
                        10,
                        limits_for(1, DEFAULT_POSITIONS),
                        KvOptions {
                            pages: Some(band.kv_pages),
                            format: &FP8,
                            ..Default::default()
                        },
                    )?;
                    draft::measure(
                        &mut front,
                        Card::Peer,
                        Some((head, link)),
                        None,
                        rounds,
                        pools,
                        report,
                    )
                })?;
            }
            Some(card) => draft::measure(
                &mut model,
                card,
                None,
                prompts.as_mut(),
                rounds,
                pools,
                report,
            )?,
        }
        if rounds {
            Ok(())
        } else {
            Err(invalid("no prompts for round"))
        }
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Card {
    Main,
    Peer,
    Fp8,
    VerifyWide,
}

impl Card {
    fn name(self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Peer => "peer",
            Self::Fp8 => "main_fp8_head",
            Self::VerifyWide => "verify_wide",
        }
    }
}

#[test]
fn deadline_and_saves_share_the_lock() -> Result<()> {
    let directory = std::env::temp_dir().join(format!("mtp-lock-{}", std::process::id()));
    std::fs::create_dir(&directory)?;
    let dir = testing::TempDir(directory);
    let path = dir.0.join("round.json");
    let done = json!({"complete":true, "progress":{"order":"reverse","part":"verify_wide"},
                      "reverse":{"parts":{"verify_wide":{"status":"ok"}}}});
    save(&path, &done)?;
    let mut locked = false;
    let mut code = None;
    finish_at_deadline(&path, |status| {
        locked = REPORT.try_lock().is_err();
        code = Some(status);
    });
    assert!(locked);
    assert_eq!(code, Some(0));
    assert_eq!(
        serde_json::from_slice::<Value>(&std::fs::read(&path)?)?,
        done
    );
    Ok(())
}

#[test]
fn wide_errors_and_deadlines() -> Result<()> {
    let directory = std::env::temp_dir().join(format!("mtp-wide-{}", std::process::id()));
    std::fs::create_dir(&directory)?;
    let dir = testing::TempDir(directory);
    let path = dir.0.join("round.json");
    let cut = dir.0.join("cut.json");
    let mut seen = Vec::new();
    run_schedule(&path, |part, _| {
        let name = part.map_or("verify", Card::name);
        seen.push(name);
        // Stop a copy at each part, leaving the real schedule running.
        std::fs::copy(&path, &cut)?;
        let mut code = None;
        finish_at_deadline(&cut, |status| code = Some(status));
        let report: Value = serde_json::from_slice(&std::fs::read(&cut)?)?;
        let reverse = seen.len() > 5;
        let pass = if reverse { &report["reverse"] } else { &report };
        assert_eq!(pass["parts"][name]["reason"], "deadline");
        assert_eq!(pass.get("wide"), None);
        assert_eq!(report["complete"], seen.len() == 10);
        assert_eq!(code, Some(i32::from(seen.len() != 10)));
        if part == Some(Card::VerifyWide) {
            for required in ["main", "main_fp8_head", "peer", "verify"] {
                assert_eq!(pass["parts"][required]["status"], "ok");
            }
            return Err(invalid("wide failed"));
        }
        Ok(())
    })?;
    assert_eq!(
        seen,
        [
            "main",
            "main_fp8_head",
            "peer",
            "verify",
            "verify_wide",
            "verify",
            "peer",
            "main_fp8_head",
            "main",
            "verify_wide"
        ]
    );
    let report: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    assert_eq!(report["complete"], true);
    for pass in [&report, &report["reverse"]] {
        assert_eq!(pass["parts"]["verify_wide"]["status"], "miss");
    }
    Ok(())
}

// Both old fixtures supply timings for the main table. Supply the wide
// timings here and check that the scheduler requests them in both orders.
#[cfg(test)]
fn schedule(
    output: &Path,
    mut main: impl FnMut(Option<Card>, &mut Value) -> Result<()>,
) -> Result<()> {
    let mut calls = 0;
    let mut wide = Vec::new();
    let result = run_schedule(output, |part, pass| {
        calls += 1;
        if part == Some(Card::VerifyWide) {
            wide.push(calls);
            pass["wide"] = json!({"at_16k":{"step_ms":{"1x5":5}}, "at_88k":{"step_ms":{"2x8":8}}});
            Ok(())
        } else {
            main(part, pass)
        }
    });
    assert_eq!(calls, 10);
    assert_eq!(wide, [5, 10]);
    result
}

// Keep the Python reader's example in sync with schedule, compare and save.
#[test]
fn python_round_fixture() -> Result<()> {
    let directory = std::env::temp_dir().join(format!("mtp-fixture-{}", std::process::id()));
    std::fs::create_dir(&directory)?;
    let dir = testing::TempDir(directory);
    let path = dir.0.join("round.json");
    let mut reverse = false;
    schedule(&path, |part, pass| {
        for past in PAST {
            let t = table(pass, past);
            let base = if past == PAST[0] { 4 } else { 6 };
            for n in 1..=4 {
                if let Some(card) = part {
                    if !matches!(n, 1 | 4) {
                        continue;
                    }
                    let suffix = if n == 1 { "" } else { "_4" };
                    let c = &mut t["card"][card.name()];
                    for d in 1..=3 {
                        let round = base + n + d + usize::from(reverse);
                        c[format!("draft_ms{suffix}")][d.to_string()] = json!(d);
                        c[format!("catch_up_ms{suffix}")][d.to_string()] = json!(d);
                        c[format!("round_ms{suffix}")][d.to_string()] = json!(round);
                    }
                } else {
                    for d in 1..=4 {
                        let key = format!("{n}x{d}");
                        t["step_ms"][&key] = json!(base);
                        t["verify_ms"][&key] = json!(base);
                        t["logits_ms"][&key] = json!(base + n + 2);
                    }
                }
            }
        }
        if let Some(card) = part {
            let fit = match card {
                Card::Main => "fit",
                Card::Fp8 => "miss",
                Card::Peer => "unknown",
                Card::VerifyWide => "unknown",
            };
            pass["card"][card.name()]["memory"] =
                json!({"p12_status":fit,"required_pool":{"joint_status":fit}});
        } else {
            reverse = true;
        }
        Ok(())
    })?;
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/target/ref/fixtures/round.json");
    let actual: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let mut actual = actual;
    actual.as_object_mut().unwrap().remove("progress");
    // The checked-in example predates wide verification.
    for order in ["forward", "reverse"] {
        let pass = if order == "forward" {
            &mut actual
        } else {
            &mut actual["reverse"]
        };
        assert_eq!(
            pass["parts"].as_object_mut().unwrap().remove("verify_wide"),
            Some(json!({"status":"ok"}))
        );
        assert_eq!(
            pass.as_object_mut().unwrap().remove("wide"),
            Some(json!({"at_16k":{"step_ms":{"1x5":5}}, "at_88k":{"step_ms":{"2x8":8}}}))
        );
    }
    if std::env::var_os("RLLM_WRITE_FIXTURE").is_some() {
        std::fs::create_dir_all(fixture.parent().unwrap())?;
        save(&fixture, &actual)?;
    }
    let expected: Value = serde_json::from_slice(&std::fs::read(fixture)?)?;
    assert_eq!(actual, expected);
    Ok(())
}
