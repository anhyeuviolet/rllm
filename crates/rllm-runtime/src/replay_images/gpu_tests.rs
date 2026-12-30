//! The four block replays on a made-up checkpoint of four layers of the real shape (with narrow
//! experts and a small vocabulary) and a reference that the same blocks wrote, read in one piece.
//! It cannot say whether the blocks are right. It says that the replays read a reference with
//! images, that a prompt longer than a chunk fits them, and that they notice what is wrong.
use super::{
    testing::{Folder, Prompt, Saved, write_run},
    *,
};
use crate::{
    attention::{AttentionOps, AttentionWeights, kv_new, replay_attention_with},
    decoder::{DecoderLayer, DecoderOps, replay_decoder_with},
    first_token::{TextOps, replay_text_with, room_for},
    model::testing::made_up,
    ple::{PleOps, replay_ple_with},
    step::testing::noise,
    summary::Summary,
    weights::ReplayWindows,
    workspace::Workspace,
};
use cudarc::driver::CudaContext;
use rllm_checkpoint::{manifest::Manifest, ngram::NgramHistory, qwen4::Config};
use serde_json::json;
use std::fs;

const H: usize = 2048;
const VOCAB: usize = 256;
const LAYERS: usize = 4;

fn config() -> Result<serde_json::Value> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../rllm-checkpoint/tests/qwen4-35b-a3b.config.json"
    );
    let mut config: serde_json::Value = serde_json::from_slice(&fs::read(path)?)?;
    let t = &mut config["text_config"];
    t["layer_types"] = t["layer_types"].as_array().expect("a list")[..LAYERS].into();
    for (key, value) in [
        ("num_hidden_layers", json!(LAYERS)),
        ("vocab_size", json!(VOCAB)),
        ("moe_intermediate_size", json!(128)),
        ("make_ngram_vocab_size_divisible_by", json!(8)),
        ("split_ngram_parts", json!(4)),
        ("indexer_budget", json!(2048)),
        ("output_gate_type", json!("sigmoid")),
        ("hidden_act", json!("silu")),
        ("rms_norm_eps", json!(1e-6)),
    ] {
        t[key] = value;
    }
    t["rope_parameters"]["rope_theta"] = json!(1e7);
    Ok(config)
}

/// The first of several best values.
fn argmax(row: &[u16]) -> i64 {
    let of = |i: usize| rllm_checkpoint::fp8::bf16_to_f32(row[i]);
    (1..row.len()).fold(0, |best, i| if of(i) > of(best) { i } else { best }) as i64
}

/// Heads first, as the reference saves keys and values.
fn heads_first(all: &[u16], n: usize) -> Vec<u16> {
    kv_new(all, 0, n)
}

/// Writes what the replays read, computed by the blocks that they replay.
fn write_reference(
    dir: &Path,
    manifest: &Manifest,
    config: &Config,
    to: &Path,
    prompts: &[Prompt],
    vector: impl Fn(usize) -> Vec<u16>,
) -> Result<()> {
    let ctx = CudaContext::new(0)?;
    let s = ctx.new_stream()?;
    let t = &config.text_config;
    let (mut text, mut decoder) = (TextOps::new(s.clone())?, DecoderOps::new(s.clone(), t)?);
    let mut attention = AttentionOps::new(s.clone(), t)?;
    let mut windows = ReplayWindows::new(dir, manifest, &s);
    let mut tokens = Vec::new();
    for i in 0..LAYERS {
        let pool = windows.layer(i)?;
        let workspace = Workspace::new(&pool)?;
        let _guard = workspace.enter();
        let _room = room_for(usize::MAX);
        let table = pool.bf16("model.language_model.embed_tokens.weight")?;
        let table = s.clone_dtoh(&*table)?;
        let layer = DecoderLayer::load(&pool, i)?;
        let weights = AttentionWeights::load(&pool, i)?;
        let mut ple = (i == 1).then(|| PleOps::load(&pool)).transpose()?;
        let prefix = format!("model.language_model.layers.{i}.");
        let norms: Vec<_> = manifest
            .text()
            .filter(|e| e.layer == Some(i) && e.name.contains("norm"))
            .filter(|e| e.name.ends_with(".weight"))
            .collect();
        for prompt in prompts {
            let long = prompt.ids.len();
            let mut delta = attention.delta_cache()?;
            let mut qsa = attention.qsa_cache(long + 1)?;
            let mut history = NgramHistory::from_table(1, &manifest.ple_table, 248_044)?;
            let mut convolution = ple.as_ref().map(PleOps::cache).transpose()?;
            for (step, past, ids) in [
                ("prefill", 0, prompt.ids.clone()),
                ("decode", long, vec![3]),
            ] {
                let n = ids.len();
                let path = to.join(prompt.name).join(step);
                if i == 0 {
                    let row = |id: i64| table[id as usize * H..][..H].to_vec();
                    let inputs = path.join("inputs.safetensors");
                    prompt.write_inputs(&inputs, (past, &ids), row, &vector)?;
                }
                let mut f = Saved::default();
                let at = format!("layers.{i}.");
                let seed = (i * 100 + past) as u64;

                // The decoder, with the attention between its halves.
                let x = noise(&s, n * 4 * H, seed + 1)?;
                f.bf16(
                    &format!("{at}attn_hyper_connection.in.0"),
                    &[1, n, 4 * H],
                    &s.clone_dtoh(&x)?,
                );
                let a = decoder.hyper(&x, &layer.attn)?;
                let mixed = s.clone_dtoh(&*a.mixed)?;
                f.bf16(
                    &format!("{at}attn_hyper_connection.out.0"),
                    &[1, n, H],
                    &mixed,
                );
                f.bf16(
                    &format!("{at}attn_hyper_connection.out.2"),
                    &[1, n, 4],
                    &s.clone_dtoh(&*a.injection)?,
                );
                let block = match &weights {
                    AttentionWeights::Delta(w) => {
                        let y = attention.delta(&a.mixed, w, &mut delta)?;
                        let name = format!("{at}linear_attn");
                        f.bf16(&format!("{name}.in.0"), &[1, n, H], &mixed);
                        f.bf16(&format!("{name}.out"), &[1, n, H], &s.clone_dtoh(&*y)?);
                        let conv = s.clone_dtoh(&*delta.conv)?;
                        f.bf16("cache.conv_states.0", &[1, conv.len()], &conv);
                        let state = s.clone_dtoh(&*delta.state)?;
                        f.f32("cache.recurrent_states.0", &[1, state.len()], &state);
                        y
                    }
                    AttentionWeights::Qsa(w) => {
                        let positions = &prompt.positions()[past..past + n];
                        let rope = attention.upload_rope_at(past, positions)?;
                        let (y, picks) = attention.qsa_with_rope(&a.mixed, w, &mut qsa, &rope)?;
                        let name = format!("{at}self_attn");
                        f.bf16(&format!("{name}.in.0"), &[1, n, H], &mixed);
                        f.bf16(&format!("{name}.out.0"), &[1, n, H], &s.clone_dtoh(&*y)?);
                        let picks = s.clone_dtoh(&*picks)?;
                        f.i32(&format!("{name}.indexer.out"), &[1, n, 2051], &picks);
                        let all = past + n;
                        for (key, kept) in [("keys", &qsa.keys), ("values", &qsa.values)] {
                            let kept = heads_first(&s.clone_dtoh(&**kept)?, all);
                            f.bf16(&format!("cache.{key}"), &[1, 2, all, 256], &kept);
                        }
                        let tail = s.clone_dtoh(&*qsa.tail)?;
                        f.bf16("cache.compression_tails.indexer", &[1, 4, 256], &tail);
                        let groups = all.div_ceil(4);
                        let means = s.clone_dtoh(&qsa.compressed.slice(..groups * 128))?;
                        f.bf16("cache.compressed_states.indexer", &[1, groups, 128], &means);
                        y
                    }
                };
                let middle = decoder.residual(&x, &block, &a.injection)?;
                let name = format!("{at}mlp_hyper_connection");
                f.bf16(
                    &format!("{name}.in.0"),
                    &[1, n, 4 * H],
                    &s.clone_dtoh(&*middle)?,
                );
                let m = decoder.hyper(&middle, &layer.mlp)?;
                f.bf16(
                    &format!("{name}.out.0"),
                    &[1, n, H],
                    &s.clone_dtoh(&*m.mixed)?,
                );
                f.bf16(
                    &format!("{name}.out.2"),
                    &[1, n, 4],
                    &s.clone_dtoh(&*m.injection)?,
                );
                let moe = decoder.sparse_moe(&m.mixed, &layer)?;
                f.bf16(
                    &format!("{at}mlp.gate.in.0"),
                    &[n, H],
                    &s.clone_dtoh(&*m.mixed)?,
                );
                f.bf16(
                    &format!("{at}mlp.gate.out.0"),
                    &[n, 256],
                    &s.clone_dtoh(&*moe.routing.logits)?,
                );
                f.bf16(
                    &format!("{at}mlp.gate.out.1"),
                    &[n, 8],
                    &s.clone_dtoh(&*moe.routing.scores)?,
                );
                let experts = s.clone_dtoh(&*moe.routing.ids)?;
                f.i64(
                    &format!("{at}mlp.gate.out.2"),
                    &[n, 8],
                    experts.into_iter().map(i64::from),
                );
                f.bf16(
                    &format!("{at}mlp.experts.out"),
                    &[n, H],
                    &s.clone_dtoh(&*moe.routed)?,
                );
                f.bf16(
                    &format!("{at}mlp.shared_expert.out"),
                    &[n, H],
                    &s.clone_dtoh(&*moe.shared)?,
                );
                f.bf16(
                    &format!("{at}mlp.shared_expert_gate.out"),
                    &[n, 1],
                    &s.clone_dtoh(&*moe.gate)?,
                );
                f.bf16(
                    &format!("{at}mlp.out"),
                    &[1, n, H],
                    &s.clone_dtoh(&*moe.output)?,
                );
                let out = decoder.residual(&middle, &moe.output, &m.injection)?;
                f.bf16(&format!("{at}out"), &[1, n, 4 * H], &s.clone_dtoh(&*out)?);

                // Every norm on rows of its own.
                for (k, entry) in norms.iter().enumerate() {
                    let key = entry.name.strip_prefix(&prefix).expect("of this layer");
                    let key = key.strip_suffix(".weight").expect("a weight");
                    let w = pool.bf16(&entry.name)?;
                    let rows = noise(&s, n * w.len(), seed + 10 + k as u64)?;
                    let group = match key.ends_with(".hc_norm") || key.contains("ple.") {
                        true => H,
                        false => w.len(),
                    };
                    let name = format!("{at}{key}");
                    let shape = [n, w.len()];
                    f.bf16(&format!("{name}.in.0"), &shape, &s.clone_dtoh(&rows)?);
                    let gate = key.ends_with("linear_attn.norm").then_some(&rows);
                    if let Some(gate) = gate {
                        f.bf16(&format!("{name}.in.1"), &shape, &s.clone_dtoh(gate)?);
                    }
                    let y = text.rms_norm(&rows, &w, group, 1e-6, gate)?;
                    f.bf16(&format!("{name}.out"), &shape, &s.clone_dtoh(&*y)?);
                    if key == "ple.norm_query" {
                        let (ple, cache) = (ple.as_mut().unwrap(), convolution.as_mut().unwrap());
                        let entered = noise(&s, n * H, seed + 9)?;
                        f.bf16(
                            "layers.1.ple.ple_embedding.out",
                            &[1, n, H],
                            &s.clone_dtoh(&entered)?,
                        );
                        let y = ple.forward(&entered, &rows, cache)?;
                        f.bf16("layers.1.ple.out", &[1, n, 4 * H], &s.clone_dtoh(&*y)?);
                        let kept = s.clone_dtoh(&*cache.history)?;
                        f.bf16("cache.conv_states.1", &[1, 8192, 9], &kept);
                        let rows = history.step(0, &manifest.ple_table, &ids)?;
                        f.i64(
                            "layers.1.ple.ple_embedding.ngram_embedding.in.0",
                            &[1, n, 16],
                            rows.into_iter().map(|row| row as i64),
                        );
                    }
                }
                f.write(&path.join(format!("layer_{i:02}.safetensors")))?;

                if i + 1 == LAYERS {
                    let mixer = |name: &str| {
                        let name = format!("model.language_model.hyper_connection_mixer.{name}");
                        pool.bf16(&format!("{name}.weight"))
                    };
                    let norm = text.rms_norm(&out, &*mixer("hc_norm")?, H, 1e-6, None)?;
                    let (down, up) = (
                        mixer("input_mix_weight_down")?,
                        mixer("input_mix_weight_up")?,
                    );
                    let last = text.final_mixer(&norm, &down, &up, H, 4)?;
                    let logits = text.lm_head(&last, &*pool.bf16("lm_head.weight")?, H)?;
                    let logits = s.clone_dtoh(&*logits)?;
                    let mut f = Saved::default();
                    f.bf16(
                        "hyper_connection_mixer.hc_norm.out",
                        &[1, n, 4 * H],
                        &s.clone_dtoh(&*norm)?,
                    );
                    f.bf16("last_hidden", &[1, n, H], &s.clone_dtoh(&*last)?);
                    f.bf16("logits", &[n, VOCAB], &logits);
                    f.write(&path.join("final.safetensors"))?;
                    let token = argmax(&logits[logits.len() - VOCAB..]);
                    tokens.push((prompt.name, step, token, true));
                }
            }
        }
    }
    ctx.check_err()?;
    write_run(to, LAYERS, prompts, &tokens)?;
    // Limits of about the size of the real ones, for the replay in other pieces.
    let limit = json!({"limit": {"rel_l2": 0.02, "max_abs_over_max_ref": 0.05}});
    let none = json!({"limit": {"rel_l2": 0.0, "max_abs_over_max_ref": 0.0}});
    let mut blocks = serde_json::Map::new();
    for key in [
        "experts.out",
        "shared_expert.out",
        "hyper_connection.mixed",
        "hyper_connection.injection",
        "linear_attn.out",
        "linear_attn.state",
        "linear_attn.conv_state",
        "self_attn.out",
        "self_attn.keys",
        "self_attn.values",
        "ple.out",
        "ple.conv_state",
        "router.logits",
        "router.scores",
        "final_mixer.out",
        "lm_head.out",
    ] {
        blocks.insert(key.into(), limit.clone());
    }
    blocks.insert("shared_expert.gate".into(), none);
    let tolerance = json!({"router_logit_limit": 0.1, "blocks": blocks});
    Ok(fs::write(to.join("tolerance.json"), tolerance.to_string())?)
}

/// `Verification`, with `what` in it.
fn missed(held: Result<()>, what: &str) {
    match held {
        Err(RuntimeError::Verification(e)) if e.contains(what) => {
            println!("missed as it should: {e}")
        }
        other => panic!("{other:?} instead of a miss of {what}"),
    }
}

#[test]
#[ignore = "requires CUDA with 6 GB free, NVRTC and 3 GB of disk"]
fn gpu_the_block_replays_read_prompts_with_images_and_notice_mistakes() -> Result<()> {
    let (dir, config, manifest) = made_up(config()?)?;
    let folder = Folder::new("blocks")?;
    let (card, reference) = (folder.0.join("card"), folder.0.join("ref"));
    let vocab = VOCAB as i64;
    let prompts = [
        Prompt::new("image_first", vocab, 21, &[(4, [2, 3])]),
        // The end of a chunk is inside a row of the image, and the prompt is over the budget.
        Prompt::new("image_straddle", vocab, 2310, &[(1925, [12, 20])]),
        Prompt::new("image_two", vocab, 90, &[(1, [2, 6]), (30, [6, 4])]),
    ];
    let vector = |k: usize| -> Vec<u16> {
        let of = |i: usize| ((k * 37 + i * 11) % 61) as f32 / 16. - 2.;
        (0..H)
            .map(|i| rllm_checkpoint::fp8::f32_to_bf16_rne(of(i)))
            .collect()
    };
    for prompt in &prompts {
        prompt.write_card(&card, vector)?;
    }
    write_reference(&dir.0, &manifest, &config, &reference, &prompts, vector)?;
    let plain = folder.0.join("text");
    let words = [Prompt::new("text", vocab, 21, &[])];
    write_reference(&dir.0, &manifest, &config, &plain, &words, vector)?;

    let (ckpt, reference) = (dir.0.as_path(), reference.as_path());
    let mut summary = Summary::default();
    let s = &mut summary;
    let all = ReplayOptions {
        card: Some(&card),
        ..Default::default()
    };
    replay_text_with(ckpt, reference, 0, &all, s)?;
    replay_decoder_with(ckpt, reference, 0, &all, s)?;
    replay_attention_with(ckpt, reference, 0, &all, s)?;
    replay_ple_with(ckpt, reference, 0, &all, s)?;
    let pieces = ReplayOptions {
        chunk: Some(2048),
        ..all.clone()
    };
    replay_attention_with(ckpt, reference, 0, &pieces, s)?;

    let with = |mistake| ReplayOptions {
        mistake: Some(mistake),
        layers: Some(0..4),
        prompt: Some("image_two"),
        ..all.clone()
    };
    let vectors = with(Mistake::VectorsOneRowOff);
    missed(
        replay_text_with(ckpt, reference, 0, &vectors, s),
        "image_two prefill embedding",
    );
    let index = with(Mistake::IndexPositions);
    missed(
        replay_attention_with(ckpt, reference, 0, &index, s),
        "image_two prefill positions",
    );
    // Without the card there is no verdict, and a reference of text needs none.
    let bare = ReplayOptions::default();
    let no_card = replay_text_with(ckpt, reference, 0, &bare, s);
    assert!(matches!(no_card, Err(RuntimeError::Invalid(_))));
    replay_text_with(ckpt, &plain, 0, &bare, s)?;
    replay_decoder_with(ckpt, &plain, 0, &bare, s)?;
    replay_attention_with(ckpt, &plain, 0, &bare, s)?;

    // Saved inputs that stand at the index: the positions and tables of the reference are wrong
    // then, and what its blocks gave is still right.
    let inputs = reference.join("image_two/prefill/inputs.safetensors");
    let by_index = Prompt::new("image_two", vocab, 90, &[]);
    let kept = fs::read(&inputs)?;
    by_index.write_inputs(&inputs, (0, &prompts[2].ids), |_| vec![0; H], vector)?;
    let two = ReplayOptions {
        prompt: Some("image_two"),
        ..all.clone()
    };
    // The right positions miss at the comparison of the positions, before any table or block.
    missed(
        replay_attention_with(ckpt, reference, 0, &two, s),
        "image_two prefill positions",
    );
    // The wrong ones agree with these positions, cos and sin, and a block misses by its limit: so
    // the blocks see a wrong position by themselves.
    missed(
        replay_attention_with(ckpt, reference, 0, &index, s),
        "image_two prefill self_attn.keys",
    );
    fs::write(&inputs, kept)?;

    // A reference that lost a prompt is missed by every part, also where another one is asked for.
    write_run(reference, LAYERS, &prompts[..2], &[])?;
    let first = ReplayOptions {
        prompt: Some("image_first"),
        ..all.clone()
    };
    for options in [&all, &first] {
        let lost = "the reference has";
        missed(replay_text_with(ckpt, reference, 0, options, s), lost);
        missed(replay_decoder_with(ckpt, reference, 0, options, s), lost);
        missed(replay_attention_with(ckpt, reference, 0, options, s), lost);
        missed(replay_ple_with(ckpt, reference, 0, options, s), lost);
    }
    write_run(reference, LAYERS, &prompts, &[])?;
    replay_attention_with(ckpt, reference, 0, &two, s)
}

/// The largest thing of the real replay that the test above has too small: the logits of a prompt
/// of 2,310 rows over the real vocabulary.
#[test]
#[ignore = "requires CUDA with 4 GB free, and NVRTC"]
fn gpu_the_logits_of_a_long_prompt_fit_one_product() -> Result<()> {
    let s = CudaContext::new(0)?.new_stream()?;
    let mut text = TextOps::new(s.clone())?;
    let (x, head) = (noise(&s, 2310 * H, 1)?, noise(&s, 248_320 * H, 2)?);
    let logits = text.lm_head(&x, &head, H)?;
    assert_eq!(logits.len(), 2310 * 248_320);
    let last = s.clone_dtoh(&logits.slice(2309 * 248_320..))?;
    let mut row = s.alloc_zeros::<u16>(H)?;
    s.memcpy_dtod(&x.slice(2309 * H..), &mut row)?;
    let alone = s.clone_dtoh(&*text.lm_head(&row, &head, H)?)?;
    let d = crate::replay::diff_bf16(&last, &alone)?;
    assert!(d.rel_l2 < 2e-3, "{d:?}");
    Ok(())
}
