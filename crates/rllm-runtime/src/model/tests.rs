//! The path of the service on a model of the real shape with made-up weights, for a card that
//! cannot hold the checkpoint.
use super::{testing::*, *};
use crate::{
    attention,
    decoder::testing::ExpertBytes,
    kv_format::{FORMATS, FP4, FP4B, FP8},
    step::testing::noise,
};
use rllm_checkpoint::qwen4::{Config, TextConfig};
#[cfg(feature = "profile-live")]
use serde_json::{Value, json};
#[cfg(feature = "profile-live")]
use std::collections::BTreeMap;

mod between;
mod budget;
mod draft;
mod drafting;
mod front;
mod front_prefixes;
mod front_revive;
mod head;
mod images;
mod live_replay;
mod mtp;
mod reuse;
mod round;
mod sees;
mod steer;
mod strip;
mod window;

/// The weights, workspace and recurrent state of the small checkpoint, for 40 layers.
fn pool(
    dir: &Path,
    config: &Config,
    manifest: &Manifest,
    stream: &Arc<CudaStream>,
    positions: usize,
) -> Result<Weights> {
    pool_for(dir, config, manifest, stream, 40, positions)
}

/// What `Model::open_with_kv` gives for a resident model, for one session of `positions` tokens.
fn model<'a>(
    format: &'static KvFormat,
    dir: &'a Path,
    config: &Config,
    manifest: &Manifest,
    real: &TextConfig,
    experts: &mut Option<ExpertBytes>,
    positions: usize,
) -> Result<Model<'a>> {
    let (_, stream) = device()?;
    let pool = pool(dir, config, manifest, &stream, positions)?;
    let layout = kv::layout(real, positions as u64, format)?;
    let pages = layout.pages(positions as u64);
    let kv = PagedKv::new(&stream, format, layout, 1, pages)?;
    model_on(dir, manifest, real, experts, pool, format, Some(kv))
}

/// The cut hash of every chunk and the band digest of layers `0..k`, after a probed read of
/// `prompt`. With `poke` one byte of what lies beside the keys of layer 3 changes after so many
/// chunks.
fn band_read(model: &mut Model<'_>, prompt: &[u32], k: usize, poke: Option<usize>) -> Result<Band> {
    model.poison_kv(Some(0x4640_4640));
    model.probe(true);
    let (sampling, mut random) = (Sampling::default(), Random::new(0));
    let mut session = model.session(prompt.len())?;
    let poke_at = |model: &Model<'_>, session: &mut Session, read: usize| -> Result<()> {
        if poke != Some(read) {
            return Ok(());
        }
        let State::Qsa(c) = &mut session.layers[3] else {
            panic!("layer 3 is a QSA layer");
        };
        let beside = c.beside.as_mut().expect("a format with scales");
        let word = model.stream.clone_dtoh(&beside.slice(0..1))?[0] ^ 1;
        let at = &mut beside.write().slice_mut(0..1);
        Ok(model.stream.memcpy_htod(&[word], at)?)
    };
    // A band reads the last chunk too without drawing; the whole model draws after it.
    let band = model.head.is_none();
    let (mut rest, mut read) = (prompt, 0);
    while !rest.is_empty() {
        match model.read(rest, &mut session, &sampling, &mut random)? {
            Progress::Read(n) => rest = &rest[n..],
            Progress::Drawn(_) => {
                assert!(!band, "a band drew a token");
                rest = &[];
            }
        }
        read += 1;
        poke_at(model, &mut session, read)?;
    }
    let cuts = model.take_probe().into_iter().map(|p| p.cut).collect();
    let digest = model.band_digest(&session, k)?;
    model.probe(false);
    Ok(Band { cuts, digest })
}

#[derive(Debug, PartialEq, Eq)]
struct Band {
    cuts: Vec<String>,
    digest: String,
}

/// A band that a second card could not read alone is refused before anything is read. The files do
/// not exist, so any other answer would be an error about them.
#[test]
fn a_band_without_layer_0_and_1_or_with_the_last_layer_is_refused_first() {
    let nowhere = Path::new("no-such-checkpoint");
    for k in [0, 1, 40, 41] {
        let err = Model::open_front(nowhere, nowhere, k, LIMITS, KvOptions::default())
            .err()
            .expect("refused");
        assert!(
            err.to_string().contains("a band holds layers 0..k"),
            "{k}: {err}"
        );
    }
    for k in [2, 39] {
        let err = Model::open_front(nowhere, nowhere, k, LIMITS, KvOptions::default())
            .err()
            .expect("no files");
        assert!(!err.to_string().contains("a band holds"), "{k}: {err}");
    }
}

/// A model of layers `0..k` alone reads every chunk of a prompt to the same hidden rows as the
/// whole model cut before layer `k`, and leaves the same state in those layers. Then one changed
/// byte of a scale in layer 3 must show, in every format that has them.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_a_band_of_layers_reads_as_the_whole_model_up_to_the_cut() -> Result<()> {
    const BANDS: [usize; 3] = [2, 8, 10];
    let prompt: Vec<u32> = (0..2 * PREFILL_CHUNK as u64 + 701)
        .map(|i| (i * i * 7919 % VOCAB as u64) as u32)
        .collect();
    let (dir, config, manifest) = checkpoint()?;
    let real = attention::testing::config()?;
    let positions = prompt.len();
    for format in FORMATS {
        // One model of the real shape at a time: two do not fit 16 GB.
        let mut whole = Vec::new();
        {
            let mut experts = None;
            let mut model = model(
                format,
                &dir.0,
                &config,
                &manifest,
                &real,
                &mut experts,
                positions,
            )?;
            for k in BANDS {
                model.set_cut(k)?;
                whole.push(band_read(&mut model, &prompt, k, None)?);
            }
            model.stream.context().check_err()?;
        }
        for (k, whole) in BANDS.into_iter().zip(whole) {
            let mut experts = None;
            let mut model = front(
                &device()?.1,
                format,
                &dir.0,
                &config,
                &manifest,
                &real,
                &mut experts,
                positions,
                k,
            )?;
            let band = band_read(&mut model, &prompt, k, None)?;
            assert_eq!(band.cuts.len(), 3);
            assert_eq!(band, whole, "{format}, layers 0..{k}");
            println!("BAND OK {format} k={k} {band:?}");
            // Nothing to draw with, and it says so before it reads.
            {
                let mut session = model.session(8)?;
                let (sampling, mut random) = (Sampling::default(), Random::new(0));
                let short =
                    model.prefill_and_draw(&prompt[..8], &mut session, &sampling, &mut random);
                let err = short.expect_err("a band draws no token");
                assert!(err.to_string().contains("has no head"), "{err}");
                assert_eq!(session.len(), 0);
            }
            if format.beside_bytes > 0 && k == 8 {
                // After the first chunk, the next ones read it.
                let poked = band_read(&mut model, &prompt, k, Some(1))?;
                assert_eq!(poked.cuts[0], whole.cuts[0]);
                assert_ne!(poked.cuts[1..], whole.cuts[1..], "the cut hashes missed it");
                assert_ne!(poked.digest, whole.digest, "the band digest missed it");
                println!("BAND POKED {format} k={k} {poked:?}");
                // After the last chunk, only the digest can see it.
                let poked = band_read(&mut model, &prompt, k, Some(3))?;
                assert_eq!(poked.cuts, whole.cuts);
                assert_ne!(
                    poked.digest, whole.digest,
                    "the band digest missed the scales"
                );
                println!("BAND POKED LAST {format} k={k} {}", poked.digest);
            }
            model.stream.context().check_err()?;
        }
    }
    Ok(())
}

/// A question with an answer to print: do the whole made-up model on the primary context of card 0
/// and a band of `k` layers, built on another thread on a context of its own, fit this card
/// together? Both read the longest prompt of the tests of the front while the other is alive, and
/// the whole model decodes after it. A case that fails or leaves almost nothing free prints `FIT
/// NO`: on Windows the driver may move memory to the host rather than fail.
#[test]
#[ignore = "a measurement: requires CUDA with 9 GB free, and NVRTC"]
fn gpu_a_band_on_a_context_of_its_own_fits_beside_the_whole_model() -> Result<()> {
    use std::sync::mpsc::channel;
    const STEPS: usize = 3;
    const NEAR_ZERO_MIB: usize = 256;
    let prompt: Vec<u32> = (0..4 * PREFILL_CHUNK as u64)
        .map(|i| (i * i * 7919 % VOCAB as u64) as u32)
        .collect();
    let positions = prompt.len() + STEPS;
    let (dir, config, manifest) = checkpoint()?;
    let real = attention::testing::config()?;
    let free_mib = || -> Result<usize> { Ok(cudarc::driver::result::mem_get_info()?.0 >> 20) };
    // Reads, decodes and returns the milliseconds it took. Its buffers stay for the next time.
    let read_whole = |whole: &mut Model<'_>| -> Result<f64> {
        let started = Instant::now();
        let (sampling, mut random) = (Sampling::default(), Random::new(0));
        let mut session = whole.session(positions)?;
        let mut token = whole.prefill_and_draw(&prompt, &mut session, &sampling, &mut random)?;
        for _ in 0..STEPS {
            let feed = Feed {
                session: &mut session,
                tokens: &[token],
                sampling: &sampling,
                random: &mut random,
            };
            token = whole.step(&mut [feed]).remove(0)?[0];
        }
        whole.synchronize()?;
        Ok(started.elapsed().as_secs_f64() * 1e3)
    };
    // Builds the band on the calling thread, on a context of its own, and reads the prompt.
    let build_band = |experts: &mut Option<ExpertBytes>,
                      format: &'static KvFormat,
                      k: usize|
     -> Result<Model<'_>> {
        let (_, stream) = device_of_its_own()?;
        let (dir, real) = (&dir.0, &real);
        let mut band = front(
            &stream, format, dir, &config, &manifest, real, experts, positions, k,
        )?;
        band_read(&mut band, &prompt, k, None)?;
        band.synchronize()?;
        Ok(band)
    };
    let (mut answers, mut left_behind) = (Vec::new(), Vec::new());
    for format in FORMATS {
        // Outlives the model, whose experts are addresses in there.
        let mut experts = None;
        let mut whole = model(
            format,
            &dir.0,
            &config,
            &manifest,
            &real,
            &mut experts,
            positions,
        )?;
        let alone_ms = read_whole(&mut whole)?;
        let alone_mib = free_mib()?;
        for k in [2, 8, 10] {
            let (ready, band_ready) = channel::<std::result::Result<usize, String>>();
            let (done, band_done) = channel::<()>();
            let (beside, both_mib) = std::thread::scope(|s| {
                let band = s.spawn(move || -> std::result::Result<(), String> {
                    let mut experts = None;
                    let band = match build_band(&mut experts, format, k) {
                        Ok(band) => band,
                        Err(e) => {
                            let _ = ready.send(Err(e.to_string()));
                            return Ok(());
                        }
                    };
                    let _ = ready.send(free_mib().map_err(|e| e.to_string()));
                    // Alive until the whole model has read beside it.
                    let _ = band_done.recv();
                    let checked = band.stream.context().check_err();
                    drop(band);
                    checked.map_err(|e| e.to_string())
                });
                let beside = match band_ready.recv() {
                    Ok(Ok(_)) => read_whole(&mut whole).map_err(|e| e.to_string()),
                    Ok(Err(e)) => Err(format!("the band: {e}")),
                    Err(_) => Err("the band thread ended without a word".into()),
                };
                let both = free_mib().map_err(|e| e.to_string());
                let _ = done.send(());
                let ended = match band.join() {
                    Ok(ended) => ended.map_err(|e| format!("the band: {e}")),
                    Err(_) => Err("the band thread panicked".into()),
                };
                (beside.and_then(|ms| ended.map(|()| ms)), both)
            });
            let after_mib = free_mib()?;
            let line = match (beside, both_mib) {
                (Ok(ms), Ok(mib)) if mib >= NEAR_ZERO_MIB => format!(
                    "FIT OK {format} k={k} positions={positions} free_mib={mib} \
                     whole_alone_free_mib={alone_mib} after_band_free_mib={after_mib} \
                     whole_ms_alone={alone_ms:.0} whole_ms_beside={ms:.0}"
                ),
                (Ok(ms), Ok(mib)) => format!(
                    "FIT NO {format} k={k} positions={positions} free_mib={mib}, below \
                     {NEAR_ZERO_MIB}: memory may have moved to the host; \
                     whole_ms_alone={alone_ms:.0} whole_ms_beside={ms:.0}"
                ),
                (Err(e), _) | (_, Err(e)) => format!(
                    "FIT NO {format} k={k} positions={positions} \
                     after_band_free_mib={after_mib} error={e}"
                ),
            };
            println!("{line}");
            answers.push(line);
            whole.stream.context().check_err()?;
            // Whatever the band did, the next case starts from the same card.
            if after_mib + 64 < alone_mib {
                left_behind.push(format!("{format} k={k}: {} MiB", alone_mib - after_mib));
            }
        }
    }
    println!("FIT SUMMARY");
    for line in &answers {
        println!("{line}");
    }
    assert!(
        left_behind.is_empty(),
        "bands left memory behind: {left_behind:?}"
    );
    Ok(())
}

/// Reads a prompt of three chunks past the attention budget, then decodes a few tokens. Builds
/// with and without `profile-live` print the same digests, and within a `profile-live` build the
/// marks change nothing, although a step that is timed runs no recorded graph. What lay in the KV
/// pages before changes nothing either.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_service_path_is_the_same_when_it_is_timed() -> Result<()> {
    service_path(&BF16)
}

#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_service_path_in_fp8_is_the_same_when_it_is_timed() -> Result<()> {
    service_path(&FP8)
}

fn service_path(format: &'static KvFormat) -> Result<()> {
    const STEPS: usize = 4;
    let prompt: Vec<u32> = (0..2 * PREFILL_CHUNK as u64 + 701)
        .map(|i| (i * i * 7919 % VOCAB as u64) as u32)
        .collect();
    let (dir, config, manifest) = checkpoint()?;
    let real = attention::testing::config()?;
    let positions = prompt.len() + STEPS;
    // Outlives the model, whose experts are addresses in there.
    let mut experts = None;
    let experts = &mut experts;
    let mut model = model(
        format, &dir.0, &config, &manifest, &real, experts, positions,
    )?;
    let mut run = |pattern: u32| -> Result<(String, String, Vec<u32>)> {
        model.poison_kv(Some(pattern));
        let (sampling, mut random) = (Sampling::default(), Random::new(0));
        let mut session = model.session(positions)?;
        let mut tokens =
            vec![model.prefill_and_draw(&prompt, &mut session, &sampling, &mut random)?];
        let read = model.digest(&session)?;
        for i in 0..STEPS {
            let feed = Feed {
                session: &mut session,
                tokens: &[tokens[i]],
                sampling: &sampling,
                random: &mut random,
            };
            tokens.extend(model.step(&mut [feed]).remove(0)?);
        }
        Ok((read, model.digest(&session)?, tokens))
    };

    let first = run(0)?;
    println!("SERVICE PATH {format} {first:?}");
    assert_ne!(first.0, first.1);
    // 12288 in BF16, twice.
    let second = run(0x4640_4640)?;
    assert_eq!(second, first, "a second session differs");
    #[cfg(feature = "profile-live")]
    {
        use crate::profile_live::{reports, without};
        let frames = reports();
        assert_eq!(without(|| run(0))?, first, "the marks changed something");
        assert!(reports().is_empty());

        let rows: Vec<usize> = frames.iter().map(|(rows, _)| *rows).collect();
        let one = [[PREFILL_CHUNK, PREFILL_CHUNK, 701].as_slice(), &[1; STEPS]].concat();
        assert_eq!(rows, [one.clone(), one].concat());
        let labels = |frame: &Value, side: &str| -> Vec<String> {
            let side = frame[side].as_object().expect("a table");
            assert!(side.values().all(|ms| ms.as_f64().is_some_and(|v| v >= 0.)));
            side.keys().cloned().collect()
        };
        let aux = "delta_abz hyper_inject moe_shared ple qsa_index qsa_k_v wait_main_delta \
                   wait_main_hyper wait_main_moe wait_main_ple wait_main_qsa";
        let main = "delta_conv delta_norm delta_out delta_qkv delta_scan embed hyper_down_up \
                    hyper_mix hyper_norm moe_merge moe_routed moe_router ple qsa_attention \
                    qsa_out qsa_q qsa_score qsa_select qsa_write_kv residual wait_aux_delta \
                    wait_aux_hyper wait_aux_moe wait_aux_qsa";
        for (i, (rows, frame)) in frames.iter().enumerate() {
            let last = i % (3 + STEPS) >= 2;
            let mut want: Vec<_> = main.split_whitespace().collect();
            if *rows == 1 {
                want.extend(["upload", "qsa_reduce"]);
            } else {
                want.push("wait_upload");
            }
            want.extend(last.then_some("head"));
            // The first chunk is within the budget of the attention and scores nothing.
            want.retain(|l| i % (3 + STEPS) != 0 || *l != "qsa_score");
            want.sort_unstable();
            assert_eq!(labels(frame, "main"), want, "frame {i}");
            let want: Vec<_> = aux.split_whitespace().collect();
            assert_eq!(labels(frame, "aux"), want, "frame {i}");
        }
    }
    drop(run);
    model.stream.context().check_err()?;
    Ok(())
}

/// A chunk of a prompt that changes cards between two layers arrives as hidden rows, so the layer
/// before the cut cannot run the first norm of the layer after it, as every layer but the one
/// before the PLE does today. The state that the read leaves, the state after a few steps and the
/// tokens must not depend on where the cut is, in either KV format. The cuts are before a DeltaNet
/// layer and before a QSA layer, after either.
#[test]
#[ignore = "requires CUDA with 9 GB free, and NVRTC"]
fn gpu_a_cut_between_two_layers_changes_no_bit() -> Result<()> {
    const STEPS: usize = 3;
    let prompt: Vec<u32> = (0..2 * PREFILL_CHUNK as u64 + 701)
        .map(|i| (i * i * 7919 % VOCAB as u64) as u32)
        .collect();
    let (dir, config, manifest) = checkpoint()?;
    let real = attention::testing::config()?;
    let positions = prompt.len() + STEPS;
    for format in FORMATS {
        let mut experts = None;
        let experts = &mut experts;
        let mut model = model(
            format, &dir.0, &config, &manifest, &real, experts, positions,
        )?;
        let mut run = |cut: usize| -> Result<(String, String, Vec<u32>)> {
            model.cut = cut;
            model.poison_kv(Some(0x4640_4640));
            let (sampling, mut random) = (Sampling::default(), Random::new(0));
            let mut session = model.session(positions)?;
            let mut tokens =
                vec![model.prefill_and_draw(&prompt, &mut session, &sampling, &mut random)?];
            let read = model.digest(&session)?;
            for i in 0..STEPS {
                let feed = Feed {
                    session: &mut session,
                    tokens: &[tokens[i]],
                    sampling: &sampling,
                    random: &mut random,
                };
                tokens.extend(model.step(&mut [feed]).remove(0)?);
            }
            Ok((read, model.digest(&session)?, tokens))
        };
        let whole = run(0)?;
        assert_ne!(whole.0, whole.1);
        for cut in [2, 3, 4, 8, 10, 12, 39] {
            assert_eq!(run(cut)?, whole, "{format}, cut before layer {cut}");
        }
        println!("CUT OK {format} {whole:?}");
        drop(run);
        model.stream.context().check_err()?;
    }
    Ok(())
}

/// The attention layers of a decode step, recorded as the service records them. Every layer has
/// its own weights and compressed keys, so that none finds them in the cache of the card. The
/// last position stays within the budget and neither scores nor selects: the others minus this
/// one is what a long context costs. The digest is that of what the layers return: compare it
/// between two versions of the kernels. Run it alone, with `--release --nocapture`, and with
/// `RLLM_KV_FORMAT` for another format.
#[test]
#[ignore = "a measurement: requires CUDA with 5 GB free, and NVRTC"]
fn gpu_time_attention_of_long_steps() -> Result<()> {
    use cudarc::driver::{CudaSlice, sys::CUevent_flags};
    const LAYERS: usize = 10;
    const SESSIONS: usize = 4;
    const LAUNCHES: usize = 100;
    let (dir, narrow, manifest) = checkpoint()?;
    let (ctx, s) = device()?;
    let format = KvFormat::from_env()?;
    // What lies beside the blocks follows the keys.
    let (words, beside) = attention::token_words(format);
    let far = (DEFAULT_POSITIONS * words * 2) as u64;
    let config = attention::testing::config()?;
    let mut ops = AttentionOps::with_kv(s.clone(), &config, format, far)?;
    let mut aux = AuxBranch::new(&ctx)?;
    let weights: Vec<_> = (0..LAYERS as u64)
        .map(|i| attention::testing::qsa(&s, 100 * i))
        .collect::<Result<_>>()?;
    let keys = noise(&s, DEFAULT_POSITIONS * (words + beside), 1)?;
    let values = noise(&s, DEFAULT_POSITIONS * words, 2)?;
    let compressed: Vec<_> = (0..(LAYERS * SESSIONS) as u64)
        .map(|i| noise(&s, DEFAULT_POSITIONS / 4 * 128, 1000 + i))
        .collect::<Result<_>>()?;
    let tails = s.alloc_zeros::<u16>(1024 * LAYERS * MAX_ROWS)?;
    let at = |a: &CudaSlice<u16>| a.device_ptr(&s).0;
    let workspace = Workspace::new(&pool(&dir.0, &narrow, &manifest, &s, DEFAULT_POSITIONS)?)?;
    // The step at 4,090 has rows on both sides of 1,024 groups.
    for past in [
        87_893, 220_000, 255_000, 2_000, 2_040, 3_000, 4_090, 16_000, 32_760, 40_000, 131_068,
    ] {
        for rows in [1, 4, MAX_ROWS] {
            let x = noise(&s, rows * 2048, 7)?;
            let input = crate::step::testing::upload(&s, |d| {
                for g in 0..rows {
                    d.group(g, g, 1);
                    d.past[g] = (past + g) as i32;
                    for layer in 0..LAYERS {
                        let tail = at(&tails) + (2048 * (layer * MAX_ROWS + g)) as u64;
                        let packed = at(&compressed[layer * SESSIONS + g % SESSIONS]);
                        d.state(layer, g, &[at(&keys), at(&values), packed, tail]);
                    }
                    let (cos, sin) = ops.rotary_step(past + g);
                    d.cos[g].copy_from_slice(&cos);
                    d.sin[g].copy_from_slice(&sin);
                }
            })?;
            let step = Step::new(&input, rows, ops.regime((0..rows).map(|g| past + g)));
            let _guard = workspace.enter();
            let graph = CuGraphExec::capture(&s, || {
                for (layer, w) in weights.iter().enumerate() {
                    ops.qsa_rows(&x, w, &step, layer, &mut aux)?;
                }
                Ok(())
            })?;
            let mut out = s.alloc_zeros::<u16>(LAYERS * rows * 2048)?;
            let copies = CuGraphExec::capture(&s, || {
                for (layer, w) in weights.iter().enumerate() {
                    let y = ops.qsa_rows(&x, w, &step, layer, &mut aux)?;
                    let at = layer * rows * 2048;
                    s.memcpy_dtod(&*y, &mut out.slice_mut(at..at + rows * 2048))?;
                }
                Ok(())
            })?;
            copies.launch(&s)?;
            let mut hash = sha2::Sha256::new();
            for v in s.clone_dtoh(&out)? {
                hash.update(v.to_le_bytes());
            }
            let digest = format!("{:x}", hash.finalize());
            let events: Vec<_> = (0..=LAUNCHES)
                .map(|_| ctx.new_event(Some(CUevent_flags::CU_EVENT_DEFAULT)))
                .collect::<std::result::Result<_, _>>()?;
            for _ in 0..5 {
                graph.launch(&s)?;
            }
            events[0].record(&s)?;
            for event in &events[1..] {
                graph.launch(&s)?;
                event.record(&s)?;
            }
            s.synchronize()?;
            ctx.check_err()?;
            let mut ms = events
                .windows(2)
                .map(|w| w[0].elapsed_ms(&w[1]))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            ms.sort_by(f32::total_cmp);
            let part = |of: usize| ms[LAUNCHES * of / 10];
            println!(
                "ATTENTION past={past} rows={rows} median_ms={:.3} p10={:.3} p90={:.3} workspace={} digest={}",
                part(5),
                part(1),
                part(9),
                workspace.peak_bytes()[0],
                &digest[..16]
            );
        }
    }
    Ok(())
}

/// A recorded step serves other positions and other sessions of the same shape: what the graph
/// fixed may only depend on the rows and on the regime. Past 8,192 groups it also fixes the slices
/// of the selection.
#[test]
#[ignore = "requires CUDA with 3 GB free, and NVRTC"]
fn gpu_recorded_attention_serves_other_steps() -> Result<()> {
    FORMATS.into_iter().try_for_each(recorded_steps)
}

fn recorded_steps(format: &'static KvFormat) -> Result<()> {
    use cudarc::driver::CudaSlice;
    const CAPACITY: usize = 140_000;
    const ROWS: usize = 3;
    const LAYER: usize = 2;
    // A session, the tokens that it has read, and its rows.
    type Group = (usize, usize, usize);
    let (dir, config, manifest) = checkpoint()?;
    let (ctx, s) = device()?;
    let (words, beside) = attention::token_words(format);
    let far = (CAPACITY * words * 2) as u64;
    let t = attention::testing::config()?;
    let mut ops = AttentionOps::with_kv(s.clone(), &t, format, far)?;
    let mut aux = AuxBranch::new(&ctx)?;
    let w = attention::testing::qsa(&s, 0)?;
    // Keys, values, compressed keys and the tail, as `StepInput::state` takes them.
    let sessions = (0..3u64)
        .map(|g| {
            Ok([
                // What lies beside the blocks follows the keys.
                noise(&s, CAPACITY * (words + beside), 10 * g + 1)?,
                noise(&s, CAPACITY * words, 10 * g + 2)?,
                noise(&s, CAPACITY / 4 * 128, 10 * g + 3)?,
                noise(&s, 1024, 10 * g + 4)?,
            ])
        })
        .collect::<Result<Vec<_>>>()?;
    let tails = (sessions.iter())
        .map(|[.., tail]| Ok(s.clone_dtoh(tail)?))
        .collect::<Result<Vec<_>>>()?;
    let mut sessions = sessions;
    let input = |sessions: &[[CudaSlice<u16>; 4]], groups: &[Group]| {
        crate::step::testing::upload(&s, |d| {
            let mut row = 0;
            for (g, &(session, past, n)) in groups.iter().enumerate() {
                d.group(g, row, n);
                let state = sessions[session].each_ref().map(|a| a.device_ptr(&s).0);
                d.state(LAYER, g, &state);
                for past in past..past + n {
                    let (cos, sin) = attention::rotary(past, 1, 1e7);
                    d.past[row] = past as i32;
                    d.cos[row].copy_from_slice(&cos);
                    d.sin[row].copy_from_slice(&sin);
                    row += 1;
                }
            }
            assert!(row == ROWS || row == 1);
        })
    };
    let workspace = Workspace::new(&pool(&dir.0, &config, &manifest, &s, DEFAULT_POSITIONS)?)?;
    let _guard = workspace.enter();
    // Each has a row for the scalar scores and one that fixes the stride.
    let steps: [(usize, &[&[Group]]); 2] = [
        (
            16_384,
            &[
                &[(0, 32_771, 1), (1, 50_000, 1), (2, 3_000, 1)],
                &[(1, 65_000, 1), (2, 33_000, 1), (0, 3_500, 1)],
                &[(2, 2_998, 1), (0, 40_001, 2)],
                &[(0, 2_500, 2), (1, 32_790, 1)],
            ],
        ),
        (
            65_536,
            &[
                &[(0, 131_075, 1), (1, 50_000, 1), (2, 3_000, 1)],
                &[(1, 139_000, 2), (2, 3_100, 1)],
                &[(2, 2_100, 1), (0, 9_000, 1), (1, 136_001, 1)],
            ],
        ),
    ];
    for (stride, steps) in steps {
        let inputs = (steps.iter())
            .map(|groups| input(&sessions, groups))
            .collect::<Result<Vec<_>>>()?;
        let xs = (0..steps.len() as u64)
            .map(|i| noise(&s, ROWS * 2048, 70 + i))
            .collect::<Result<Vec<_>>>()?;
        let regime =
            |groups: &[Group]| Regime::of(groups.iter().flat_map(|g| g.1..g.1 + g.2), 2048, true);
        // Where the graph finds its rows. Recording runs nothing.
        let mut x = s.alloc_zeros::<u16>(ROWS * 2048)?;
        let mut held = s.alloc_zeros::<u8>(inputs[0].len())?;
        let mut out = s.alloc_zeros::<u16>(ROWS * 2048)?;
        assert_eq!(regime(steps[0]).stride, stride);
        let graph = {
            let step = Step::new(&held, ROWS, regime(steps[0]));
            CuGraphExec::capture(&s, || {
                let y = ops.qsa_rows(&x, &w, &step, LAYER, &mut aux)?;
                s.memcpy_dtod(&*y, &mut out)?;
                Ok(())
            })?
        };
        for (i, groups) in steps.iter().enumerate() {
            assert_eq!(regime(groups), regime(steps[0]), "step {i} of {stride}");
            s.memcpy_dtod(&xs[i], &mut x)?;
            s.memcpy_dtod(&inputs[i], &mut held)?;
            s.memset_zeros(&mut out)?;
            graph.launch(&s)?;
            let got = s.clone_dtoh(&out)?;
            for (session, tail) in sessions.iter_mut().zip(&tails) {
                s.memcpy_htod(tail, &mut session[3])?;
            }
            // A step per row, without a graph.
            let rows =
                (groups.iter()).flat_map(|&(g, past, n)| (past..past + n).map(move |p| (g, p)));
            for (row, (session, past)) in rows.enumerate() {
                let alone = [(session, past, 1)];
                let input = input(&sessions, &alone)?;
                let step = Step::new(&input, 1, regime(&alone));
                let mut one = s.alloc_zeros::<u16>(2048)?;
                s.memcpy_dtod(&xs[i].slice(row * 2048..(row + 1) * 2048), &mut one)?;
                let want = s.clone_dtoh(&*ops.qsa_rows(&one, &w, &step, LAYER, &mut aux)?)?;
                assert!(want.iter().any(|v| v & 0x7fff != 0), "all zero");
                assert!(
                    got[row * 2048..][..2048] == want,
                    "step {i} of {stride}, row {row}"
                );
            }
            for (session, tail) in sessions.iter_mut().zip(&tails) {
                s.memcpy_htod(tail, &mut session[3])?;
            }
        }
    }
    ctx.check_err()?;
    Ok(())
}

/// Reads a prompt as long as the longest of `speed.py` the way the service does. The weights are
/// made up and all experts share their bytes, but every kernel has the grid of the real model. With
/// `profile-live` it also prints what every label took. Run it alone, with `--release --nocapture`.
#[test]
#[ignore = "a measurement: requires CUDA with 11 GB free, and NVRTC"]
fn gpu_time_reading_a_prompt() -> Result<()> {
    const TOKENS: usize = 87_893;
    let prompt: Vec<u32> = (0..TOKENS as u64)
        .map(|i| (i * i * 7919 % VOCAB as u64) as u32)
        .collect();
    let (dir, config, manifest) = checkpoint()?;
    let real = attention::testing::config()?;
    let mut experts = None;
    let format = KvFormat::from_env()?;
    let experts = &mut experts;
    let mut model = model(format, &dir.0, &config, &manifest, &real, experts, TOKENS)?;
    let (sampling, mut random) = (Sampling::default(), Random::new(0));
    for run in 0..3 {
        let started = std::time::Instant::now();
        let mut session = model.session(TOKENS)?;
        let opened = started.elapsed().as_secs_f64() * 1e3;
        model.prefill_and_draw(&prompt, &mut session, &sampling, &mut random)?;
        let seconds = started.elapsed().as_secs_f64();
        println!(
            "PROMPT run={run} seconds={seconds:.3} of which session_ms={opened:.1} digest={}",
            model.digest(&session)?
        );
        #[cfg(feature = "profile-live")]
        let frames = crate::profile_live::reports();
        #[cfg(feature = "profile-live")]
        for side in ["main", "aux"] {
            let mut sums = BTreeMap::new();
            for (_, frame) in &frames {
                for (label, ms) in frame[side].as_object().expect("a table") {
                    *sums.entry(label.clone()).or_insert(0.) += ms.as_f64().expect("a number");
                }
            }
            println!("{side} {}", json!(sums));
        }
    }
    println!("PEAK {:?}", model.peak_bytes());
    Ok(())
}
