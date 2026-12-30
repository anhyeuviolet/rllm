use super::*;

fn control(model: &mut Model<'_>) -> Result<(String, Vec<u32>, Vec<u16>)> {
    let mut session = model.session(4096)?;
    let sampling = Sampling::default();
    let mut random = Random::new(37);
    let first = model.prefill_and_draw(&ids(2100, 2), &mut session, &sampling, &mut random)?;
    let drawn = model
        .step(&mut [Feed {
            session: &mut session,
            tokens: &[first],
            sampling: &sampling,
            random: &mut random,
        }])
        .remove(0)?;
    Ok((model.digest(&session)?, drawn, model.step_logits(0)?))
}

fn exercise(
    model: &mut Model<'_>,
    card: Card,
    mut peer: Option<&mut link::Link>,
) -> Result<Vec<u32>> {
    let host = if peer.is_some() {
        Some(HostHead::read(model)?)
    } else {
        None
    };
    let mut draft = Draft::new(model, card, host, POSITIONS)?;
    let _guard = model.workspace.enter();
    fill(model, &mut draft)?;
    let chunk = Chunk::new(model, PAST[0], PREFILL_CHUNK, 0)?;
    let s = model.stream.clone();
    if let Some(link) = &mut peer {
        link.ready()?;
        link.hidden(&s, &chunk.hidden)?;
        assert_eq!(
            s.clone_dtoh(&chunk.hidden)?,
            link::seed(PREFILL_CHUNK * WIDTH)
        );
        assert_eq!(link.bytes, [32 * MIB, 0]);
    }
    let mut work = Work::default();
    let out = draft.chunk(model, 0, &chunk, &mut work)?;
    let n = PREFILL_CHUNK;
    assert_eq!(
        work,
        Work {
            embedded: n,
            mixed: n * WIDTH,
            selected: n,
            attended: n,
            experts: n,
            residual: n * WIDTH,
            ..Work::default()
        }
    );
    assert_eq!(draft.cache[0].past, PAST[0] + n);
    assert!(s.clone_dtoh(&*out)?.iter().any(|&v| v != 0));
    drop(out);
    let mut all = Vec::new();
    for past in PAST {
        for sessions in [1, 4] {
            let mut selected = Vec::new();
            for depth in 1..=3 {
                let mut round = Round::new(model, &draft, past, sessions, depth)?;
                // A short head or a missing step leaves NaNs in the unwritten logits.
                let poison = vec![0x7fc0u16; sessions * VOCAB];
                for logits in &mut round.logits {
                    s.memcpy_htod(&poison, logits)?;
                }
                let before = peer.as_ref().map(|p| p.bytes);
                let (_, work) = round.measure(model, &mut draft, peer.as_deref_mut(), 1)?;
                let n = sessions * depth;
                let fp8 = card == Card::Fp8;
                assert_eq!(
                    work,
                    Work {
                        embedded: n,
                        mixed: n * WIDTH,
                        selected: sessions,
                        attended: n,
                        experts: n,
                        residual: n * WIDTH,
                        final_rows: n,
                        head: depth * if fp8 { 485 * MIB } else { 970 * MIB },
                        scales: if fp8 { depth * 1940 * 16 * 4 } else { 0 },
                        drawn: n,
                    }
                );
                if let (Some(link), Some([h, t])) = (&peer, before) {
                    assert_eq!(link.bytes, [h + 3 * sessions * WIDTH * 2, t + 3 * n * 4]);
                }
                let picks = s.clone_dtoh(&round.picks)?;
                let mut full = Vec::new();
                for row in picks.as_chunks::<2051>().0 {
                    full.extend_from_slice(&row[..2048]);
                    assert!(row[..2048].iter().all(|&p| (0..past as i32).contains(&p)));
                    let mut positions = row[..2048].to_vec();
                    positions.sort_unstable();
                    assert!(positions.windows(2).all(|pair| pair[0] != pair[1]));
                    for i in 0..depth {
                        assert_eq!(row[2048 + i], (past + i) as i32);
                    }
                }
                if depth == 1 {
                    selected = full;
                } else {
                    assert_eq!(full, selected);
                }
                let tokens = s.clone_dtoh(&round.tokens)?;
                for (i, logits) in round.logits.iter().enumerate() {
                    let values = s.clone_dtoh(logits)?;
                    for (r, row) in values.as_chunks::<VOCAB>().0.iter().enumerate() {
                        let best = bf16_to_f32(row[tokens[i * sessions + r] as usize]);
                        assert!(
                            row.iter()
                                .all(|&v| bf16_to_f32(v).is_finite() && bf16_to_f32(v) <= best)
                        );
                        assert!(row.iter().any(|&v| bf16_to_f32(v) < best));
                    }
                }
                all.extend(tokens);
            }
        }
    }
    println!(
        "{}: prompt, 16K/88K depths 1..3 x sessions 1,4, {} choices",
        card.name(),
        all.len()
    );
    Ok(all)
}

#[test]
#[ignore = "requires CUDA with 13 GB free and NVRTC"]
fn gpu_mtp_round() -> Result<()> {
    testing::Fixture::new()?.with_kv(&FP8, 1, POSITIONS, 4096, |model| {
        let before = control(model)?;
        verify::check_restore(model)?;
        let main = exercise(model, Card::Main, None)?;
        let ctx = model.stream.context().clone();
        let peer = link::with(ctx, |p| exercise(model, Card::Peer, Some(p)))?;
        assert_eq!(main, peer);
        exercise(model, Card::Fp8, None)?;
        let after = control(model)?;
        println!("service {} -> {}", before.0, after.0);
        assert_eq!(before.0, after.0);
        assert_eq!(before.1, after.1);
        assert_eq!(before.2, after.2);
        Ok(())
    })
}

#[test]
#[ignore = "requires CUDA"]
fn gpu_handoff() -> Result<()> {
    let (ctx, s) = testing::device()?;
    link::with(ctx, |link| {
        link.ready()?;
        let hidden = s.alloc_zeros::<u16>(WIDTH)?;
        link.hidden_at(&s, &hidden, WIDTH)?;
        assert_eq!(s.clone_dtoh(&hidden)?, link::seed(2 * WIDTH)[WIDTH..]);
        for i in 0..2 {
            let tokens = s.clone_htod(&ids(12, i))?;
            link.tokens(&s, &tokens, None)?;
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires CUDA"]
fn gpu_peer_load() -> Result<()> {
    let (ctx, s) = testing::device()?;
    link::with(ctx, |link| {
        // Loading can take longer than one exchange.
        std::thread::sleep(Duration::from_secs(31));
        link.ready()?;
        let hidden = s.alloc_zeros::<u16>(WIDTH)?;
        link.hidden(&s, &hidden)?;
        assert_eq!(s.clone_dtoh(&hidden)?, link::seed(WIDTH));
        Ok(())
    })
}

#[test]
#[ignore = "requires CUDA"]
fn gpu_memory_poll() -> Result<()> {
    let (ctx, _) = testing::device()?;
    let reading = monitor(ctx.ordinal(), || Ok(()))?;
    assert_eq!(reading.device, ctx.ordinal());
    assert_ne!(reading.context, ctx.cu_ctx() as usize);
    assert!(reading.low > 0 && reading.low <= reading.before);
    Ok(())
}

#[test]
#[ignore = "requires CUDA with 13 GB free and NVRTC"]
fn gpu_moe_and_round() -> Result<()> {
    testing::Fixture::new()?.with_kv(&FP8, 1, POSITIONS, 17000, |model| {
        let mut draft = Draft::new(model, Card::Main, None, POSITIONS)?;
        let _guard = model.workspace.enter();
        let past = PAST[0];
        for row in 0..4 {
            for start in (0..past).step_by(PREFILL_CHUNK) {
                let chunk = Chunk::new(model, start, (past - start).min(PREFILL_CHUNK), row)?;
                draft.chunk(model, row, &chunk, &mut Work::default())?;
            }
        }
        let mut round = Round::new(model, &draft, past, 1, 2)?;
        round.catch_up = true;
        let (_, work, traffic) = round.run(model, &mut draft, None, None, false, 2)?;
        assert_eq!((work.experts, work.head), (2, 0));
        assert_eq!(traffic.steps.len(), 2);
        let mut upper = Round::new(model, &draft, past, 4, 3)?;
        upper.catch_up = true;
        let (_, work, _) = upper.run(model, &mut draft, None, None, false, 2)?;
        assert_eq!((work.selected, work.experts, work.head), (12, 12, 0));
        round.catch_up = false;
        let mut bank = verify::Bank::single(model)?;
        let ctx = model.stream.context().clone();
        let before = ctx.mem_get_info()?.0;
        let low = monitor(ctx.ordinal(), || {
            let (_, work, traffic) =
                round.run(model, &mut draft, None, Some(&mut bank), true, STEPS)?;
            assert_eq!(work.experts, 2);
            assert_eq!(traffic.steps.len(), STEPS);
            assert!(traffic.experts.len() > 16);
            Ok(())
        })?
        .low;
        println!("round memory before={before} minimum={low}");
        assert!(low > 0 && low < usize::MAX);
        // Pass the same proposals through the peer's pinned handoff. Compare
        // the last row on the CPU after restoring the verifier both times.
        let first = round.draws.last().unwrap().first.clone();
        let proposed = model.stream.clone_dtoh(&round.tokens)?;
        bank.reset(model, past, 1)?;
        bank.verify(model, past, &first, &proposed)?;
        let expected = model.step_logits(2)?;
        bank.poison();
        assert_ne!(bank.cpu_logits(2), expected);
        link::peer(model, Some(&mut bank), move |peer| {
            let (_, stream) = testing::device_of_its_own()?;
            let tokens = stream.clone_htod(&proposed)?;
            peer.ready()?;
            peer.reset(past, 1)?;
            peer.tokens(&stream, &tokens, Some((past, &first)))
        })?;
        assert!(
            bank.cpu_logits(2) == expected,
            "peer verification logits differ"
        );
        Ok(())
    })
}

#[test]
fn capacity() -> Result<()> {
    let pages = page_counts(&crate::attention::testing::config()?)?;
    assert_eq!(pages, [99; 4]);
    let bytes = pages.iter().sum::<usize>() * kv::PAGE as usize;
    assert_eq!(bytes, 792 * MIB);
    assert_eq!(status(bytes, 785 * MIB, false), "miss");
    assert_eq!(status(bytes, 792 * MIB, false), "fit");
    assert_eq!(status(bytes, 792 * MIB, true), "unknown");
    Ok(())
}

#[test]
fn joint_projection() -> Result<()> {
    let pools = Pools::new(&crate::attention::testing::config()?)?;
    let m = pools.projection(false, 900 * MIB, 100 * MIB);
    assert_eq!(m["main_pages_per_session"], json!([990, 990, 990, 990]));
    assert_eq!(m["present_pool"]["pages"], 3888);
    assert_eq!(m["present_pool"]["first_refused_session"], 4);
    assert_eq!(m["present_pool"]["four_sessions_fit"], false);
    assert_eq!(m["required_pool"]["pages"], 3960);
    assert_eq!(m["required_pool"]["bytes"], 7920 * MIB);
    assert_eq!(m["required_pool"]["growth_bytes"], 144 * MIB);
    assert_eq!(m["increment_bytes"], 1936 * MIB);
    assert_eq!(m["p12_status"], "miss");
    let peer = pools.projection(true, 1800 * MIB, 100 * MIB);
    assert_eq!(peer["primary_increment_bytes"], 176 * MIB + 48);
    assert_eq!(peer["increment_bytes"], 2692 * MIB);
    assert_eq!(peer["joint_increment_bytes"], 2868 * MIB + 48);
    assert_eq!(peer["p12_status"], "unknown");
    Ok(())
}

// Plan the real layer from tensor sizes, without loading a checkpoint.
fn window_plan(limits: Limits) -> Result<rllm_checkpoint::placement::Placement> {
    use rllm_checkpoint::{
        manifest::Entry,
        qwen4::{Config, PleTable, Role},
        safetensors::tensor_bytes,
    };

    let config = Config::parse(include_bytes!(
        "../../../../../rllm-checkpoint/tests/qwen4-35b-a3b.config.json"
    ))?;
    let tensors = config
        .text_tensors(1 << 20)
        .into_iter()
        .filter(|t| t.layer == Some(LAYER) || t.role == Role::PleTableScale)
        .map(|t| Entry {
            bytes: tensor_bytes(t.dtype, &t.shape).expect("a tensor size"),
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
        })
        .collect();
    let manifest = Manifest {
        schema: 1,
        repo: None,
        shards_hashed: false,
        files: Vec::new(),
        ple_table: PleTable::new(
            &config.text_config,
            vec![3, 5, 7],
            &[1; 16],
            &(0..16).collect::<Vec<_>>(),
        )?,
        config,
        totals: Default::default(),
        tensors,
    };
    let topology = rllm_pool::TopologyProfile::reference_blackwell_48_16_64();
    let (_, plan) = crate::loader::plan_layer_window_with_workspace(
        &manifest,
        limits,
        &topology,
        LAYER..LAYER + 1,
    )?;
    Ok(plan)
}

#[test]
fn window_does_not_push_main_over_budget() -> Result<()> {
    let pools = Pools::new(&crate::attention::testing::config()?)?;
    let mut stand_in = StandIn::window(&window_plan(WINDOW_LIMITS)?)?;
    stand_in.page_bytes = 480 * MIB;
    let measured = stand_in.weights + (480 + 68 + 50) * MIB;
    let m = stand_in.projection(pools, false, MTP_BYTES, measured, 40 * MIB);
    assert_eq!(m["window_recurrent_state_bytes"], 64 * MIB);
    assert_eq!(m["window_workspace_bytes"], 2 * MIB);
    assert_eq!(m["window_kv_bytes"], 2 * MIB);
    assert_eq!(
        m["primary_increment_bytes"],
        MTP_BYTES + (144 + 792 + 50) * MIB
    );
    assert_eq!(m["extra_workspace_bytes"], 50 * MIB);
    assert_eq!(m["p12_budget_bytes"], 1920 * MIB);
    assert_eq!(m["p12_status"], "fit");
    Ok(())
}

#[test]
fn window_parts_add_up_to_measured_bytes() -> Result<()> {
    // Change all three regions. The planner checks used_bytes against the mock pool.
    let plan = window_plan(Limits {
        batch: 2,
        max_input_tokens: 16,
        max_new_tokens: 512,
    })?;
    let layout = plan.chosen().unwrap();
    let mut stand_in = StandIn::window(&plan)?;
    stand_in.page_bytes = 8 * MIB;
    let committed = layout.tiers[0].used_bytes as usize;
    let measured = committed + stand_in.page_bytes;
    let pools = Pools::new(&crate::attention::testing::config()?)?;
    let m = stand_in.projection(pools, false, MTP_BYTES, measured, 32 * MIB);
    let bytes = |key: &str| m[key].as_u64().unwrap() as usize;
    let region = |name: &str| {
        let r = plan.regions.iter().find(|r| r.name == name).unwrap();
        r.bytes.next_multiple_of(layout.page_bytes) as usize
    };
    assert_eq!(
        bytes("stand_in_weights_bytes"),
        plan.copies.iter().map(|c| c.bytes as usize).sum::<usize>()
    );
    assert_eq!(
        bytes("window_recurrent_state_bytes"),
        region("state.recurrent")
    );
    assert_eq!(bytes("window_workspace_bytes"), region("workspace"));
    assert_eq!(bytes("window_kv_bytes"), region("cache.kv"));
    assert_eq!(bytes("kv_pages_bytes_in_run"), 8 * MIB);
    assert_eq!(bytes("peak_delta_bytes"), measured);
    assert_eq!(
        bytes("stand_in_weights_bytes")
            + bytes("kv_pages_bytes_in_run")
            + bytes("window_recurrent_state_bytes")
            + bytes("window_workspace_bytes")
            + bytes("window_kv_bytes")
            + bytes("measured_extra_bytes"),
        measured
    );
    assert_eq!(bytes("extra_workspace_bytes"), 32 * MIB);
    Ok(())
}

#[test]
fn draft_need_includes_kv() -> Result<()> {
    let pools = Pools::new(&crate::attention::testing::config()?)?;
    let m = pools.projection(false, MTP_BYTES, 80 * MIB);
    assert_eq!(m["draft_increment_bytes"], MTP_BYTES + (792 + 80) * MIB);
    assert_eq!(m["p12_status"], "fit");
    Ok(())
}

#[test]
fn correction_bounds() {
    let mut report = json!({});
    for past in PAST {
        table(&mut report, past)["card"]["main"] = json!({
            "round_ms_4":{"3":11.},"catch_up_ms_4":{"1":2.,"2":3.,"3":5.}
        });
    }
    compare(&mut report);
    for past in PAST {
        let c = &table(&mut report, past)["card"]["main"]["comparison"]["4x3"];
        assert_eq!(c["lower_bound_ms"], 13.);
        assert_eq!(c["upper_bound_ms"], 16.);
        assert_eq!(c["upper_bound_corrections"], 3);
    }
}

#[test]
fn projection_and_inputs() {
    assert_eq!(branch_rows(2), [0, 0, 0, 0, 1, 1, 1, 1]);
    let sets = draws(PAST[0]);
    assert_eq!(sets, draws(PAST[0]));
    let positions: std::collections::HashSet<_> = sets.iter().map(|s| s.0).collect();
    let tokens: std::collections::HashSet<_> = sets.iter().map(|s| s.1[0]).collect();
    let states = link::seed(STEPS * 4 * WIDTH);
    let distinct: std::collections::HashSet<_> = states.chunks(4 * WIDTH).collect();
    assert_eq!(
        (positions.len(), tokens.len(), distinct.len()),
        (64, 64, 64)
    );
    assert_eq!(
        verify::feeds(&[1, 2], &[3, 4, 5, 6]),
        [vec![1, 3, 5], vec![2, 4, 6]]
    );
}

#[test]
fn aggregation() -> Result<()> {
    let mut times = Vec::new();
    for (value, expected) in [(8, 8.), (9, 9.), (3, 8.), (2, 8.), (1, 3.)] {
        let mut values = [100, 200, 1, value, 0, 99].into_iter();
        let ms = median_steps(4, || Ok(values.next().unwrap() as f64))?;
        assert_eq!(ms, value as f64);
        assert_eq!(sample(json!({}), &mut times, ms, 4), expected);
    }
    assert_eq!(times[2], 3.);
    let mut traffic = Traffic::default();
    traffic.add(&[1, 1, 2]);
    traffic.add(&[1, 3, 4]);
    assert_eq!(traffic.steps, [2, 3]);
    assert_eq!(traffic.experts.len(), 4);
    Ok(())
}

#[test]
fn placements_and_report() -> Result<()> {
    let directory = std::env::temp_dir().join(format!("mtp-report-{}", std::process::id()));
    std::fs::create_dir(&directory)?;
    let dir = testing::TempDir(directory);
    let path = dir.0.join("report.json");
    let mut seen = Vec::new();
    let read = || -> Result<Value> { Ok(serde_json::from_slice(&std::fs::read(&path)?)?) };
    let result = schedule(&path, |part, report| {
        if !seen.is_empty() {
            assert!(read()?["parts"].is_object());
        }
        seen.push(part.map_or("verify", Card::name));
        match part {
            Some(Card::Fp8) => return Err(invalid("out of room")),
            Some(card) => {
                report["card"][card.name()] = json!({"draft_ms":{"1":2.},"round_ms":{"1":6.},
                "catch_up_ms":{"1":0.5,"2":1.}})
            }
            None => {
                report["verify_ms"]["1x2"] = json!(2.);
                report["logits_ms"]["1x2"] = json!(3.);
            }
        }
        Ok(())
    });
    assert!(result.is_err());
    assert_eq!(
        seen,
        [
            "main",
            "main_fp8_head",
            "peer",
            "verify",
            "verify",
            "peer",
            "main_fp8_head",
            "main"
        ]
    );
    let report = read()?;
    for run in [&report, &report["reverse"]] {
        assert_eq!(run["parts"]["main_fp8_head"]["status"], "miss");
        assert_eq!(run["parts"]["verify"]["status"], "ok");
        let c = &run["card"]["peer"]["comparison"]["1x1"];
        assert_eq!(c["round_minus_sum_ms"], 1.);
        assert_eq!(c["with_one_ms"], 6.5);
        assert_eq!(c["with_two_ms"], 7.);
    }
    Ok(())
}

// A timeout must terminate even when the other thread cannot be joined.
#[test]
fn thread_deadline() -> Result<()> {
    const CHILD: &str = "RLLM_MTP_ROUND_STALLED_PEER";
    if std::env::var_os(CHILD).is_some() {
        let (_sender, rx) = std::sync::mpsc::channel::<()>();
        link::wait(&rx);
        return Ok(());
    }
    let started = Instant::now();
    let child = std::process::Command::new(std::env::current_exe()?)
        .args([
            "--exact",
            concat!(module_path!(), "::thread_deadline")
                .split_once("::")
                .unwrap()
                .1,
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()?;
    assert_eq!(child.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&child.stderr).contains("timed out after 30 s"));
    assert!(started.elapsed() >= Duration::from_secs(30));
    Ok(())
}
