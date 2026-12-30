//! The MTP layer on a made-up model: against the CPU, against itself row by row, and from a file.
use super::*;
use crate::{
    attention::mtp::Sees,
    model::mtp::{DraftHead, MTP_ROWS, Mtp, MtpFeed, MtpSession, MtpStep, MtpWeights},
    step::testing::{floats, times},
};
use cudarc::driver::CudaSlice;
use rllm_checkpoint::{
    fp8::{bf16_to_f32, f32_to_bf16_rne as bf},
    qwen4::Expected,
    safetensors::{Dtype, tensor_bytes},
};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufWriter, Read, Seek, SeekFrom, Write},
};

const H: usize = 2048;
const W: usize = 4 * H;
const CAPACITY: usize = 2_400;

/// What stands in for the streams of the model at `rows` positions.
fn hidden(model: &Model<'_>, rows: usize, seed: u64) -> Result<CudaSlice<u16>> {
    noise(&model.stream, rows * W, seed)
}

fn ids(first: usize, n: usize) -> Vec<u32> {
    let id = |i: usize| (i as u32).wrapping_mul(7919).wrapping_add(17) % VOCAB as u32;
    (first..first + n).map(id).collect()
}

/// Rows `at..at + n` of `x`, each of `width` values.
fn part(
    model: &Model<'_>,
    x: &CudaSlice<u16>,
    width: usize,
    at: usize,
    n: usize,
) -> Result<CudaSlice<u16>> {
    let rows = x.slice(at * width..(at + n) * width);
    Ok(model.stream.clone_dtod(&rows)?)
}

/// `||got - want|| / ||want||`.
fn error(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().chain(want).all(|v| v.is_finite()), "not finite");
    let square = |x: &mut dyn Iterator<Item = f32>| x.map(|v| v * v).sum::<f32>();
    let off = square(&mut got.iter().zip(want).map(|(a, b)| a - b));
    let all = square(&mut want.iter().copied());
    assert!(all > 0., "all zero");
    (off / all).sqrt()
}

/// Keys, values, index and open group of the settled positions.
fn digest(model: &Model<'_>, session: &MtpSession) -> Result<String> {
    let mut sum = Sha256::new();
    session.cache.digest(&model.stream, &mut sum)?;
    Ok(hex(&sum.finalize()))
}

/// Reads positions `from..to` of `hidden` in rows of the sizes `groups`, over and over, and gives
/// `multi_out` of all of them.
fn read_rows(
    mtp: &mut Mtp,
    model: &mut Model<'_>,
    session: &mut MtpSession,
    x: &CudaSlice<u16>,
    (from, to): (usize, usize),
    groups: &[usize],
) -> Result<Vec<f32>> {
    let (mut at, mut out) = (from, Vec::new());
    for &n in groups.iter().cycle() {
        let n = n.min(to - at);
        if n == 0 {
            break;
        }
        let rows = part(model, x, W, at, n)?;
        let step = mtp.read_step(model, session, &ids(at, n), &rows, false)?;
        out.extend(floats(&model.stream, &*step.multi_out)?);
        at += n;
    }
    assert_eq!(session.cache.past(), to);
    Ok(out)
}

/// Reads positions `0..to` in chunks, and gives what the last one kept.
fn read_chunks(
    mtp: &mut Mtp,
    model: &mut Model<'_>,
    session: &mut MtpSession,
    x: &CudaSlice<u16>,
    to: usize,
) -> Result<MtpStep> {
    let last = (to - 1) / PREFILL_CHUNK * PREFILL_CHUNK;
    for at in (0..last).step_by(PREFILL_CHUNK) {
        let rows = part(model, x, W, at, PREFILL_CHUNK)?;
        mtp.read_chunk(model, session, &ids(at, PREFILL_CHUNK), &rows, at)?;
    }
    let rows = part(model, x, W, last, to - last)?;
    let step = mtp.read_step(model, session, &ids(last, to - last), &rows, true)?;
    assert_eq!(session.cache.past(), to);
    Ok(step)
}

/// Every block of a chunk that ends the settled positions of `session` against other kernels, or the
/// CPU, on the input that the block had in the chunk. Made-up weights are far from the
/// smooth ones of a real layer: they turn a rounding in one block into another choice of experts in
/// the next, so the blocks have to be held against each other one at a time.
fn check_blocks(
    mtp: &Mtp,
    model: &mut Model<'_>,
    session: &MtpSession,
    step: &MtpStep,
    label: &str,
) -> Result<()> {
    const ROWS: usize = 12;
    let stream = model.stream.clone();
    let rows = step.multi_out.len() / W;
    let last = |block: &CudaSlice<u16>| -> Result<CudaSlice<u16>> {
        let width = block.len() / rows;
        Ok(stream.clone_dtod(&block.slice((rows - ROWS) * width..))?)
    };
    let kept = |block: &Option<Scratch<u16>>| last(block.as_ref().expect("kept"));
    let against = |what: &str, got: &CudaSlice<u16>, want: &CudaSlice<u16>| -> Result<()> {
        let off = error(&floats(&stream, got)?, &floats(&stream, want)?);
        println!("{label}: {what} of the chunk against rows on the same input: {off:.5}");
        assert!(off < 0.02);
        Ok(())
    };
    let (layer, w) = (&mtp.weights.layer, &mtp.weights.attention);
    let aux = &mut model.accel.as_mut().expect("resident").aux_branch;
    let ops = &mut model.decoder;

    let mut x = kept(&step.fused)?;
    let attn_in = kept(&step.attn_in)?;
    let a = ops.hyper_rows(&x, &layer.attn, aux)?;
    against("attention input", &attn_in, &a.mixed)?;

    let attn_out = kept(&step.attn_out)?;
    let past = session.cache.past();
    let float = |x: Vec<u16>| x.into_iter().map(bf16_to_f32).collect::<Vec<_>>();
    let keys = float(session.cache.read(&stream, 0, past)?);
    let values = float(session.cache.read(&stream, 1, past)?);
    let picks = stream.clone_dtoh(&**step.picks.as_ref().expect("kept"))?;
    let stride = picks.len() / rows;
    for row in [rows - ROWS, rows - 1] {
        let seen = picks[row * stride..][..stride].iter().filter(|&&t| t >= 0);
        let seen: Vec<usize> = seen.map(|&t| t as usize).collect();
        let at = past - rows + row;
        assert_eq!(seen.len(), ((at + 1) / 4).min(512) * 4 + (at + 1) % 4);
        let of = |x: &CudaSlice<u16>| -> Result<Vec<f32>> {
            let all = floats(&stream, x)?;
            Ok(all[(row + ROWS - rows) * H..][..H].to_vec())
        };
        let (input, kv) = (of(&attn_in)?, [&keys[..], &values[..]]);
        let want = attention::testing::attend(&stream, w, &input, at, kv, &seen)?;
        let off = error(&of(&attn_out)?, &want);
        println!("{label}: attention of the chunk at {at} against the CPU: {off:.5}");
        assert!(off < 0.02);
    }

    let mlp_in = kept(&step.mlp_in)?;
    let (weights, next) = (&a.injection, &layer.mlp);
    let m = ops.residual_and_hyper_prequant_rows(&mut x, &attn_out, weights, next, aux)?;
    against("expert input", &mlp_in, &m.mixed)?;

    // Not against the kernels of rows: the exponentials of the router and of the gate would make
    // much of a rounding. The same kernels without the second stream, over the whole chunk.
    let all = |block: &Option<Scratch<u16>>| floats(&stream, &**block.as_ref().expect("kept"));
    let experts = ops.sparse_moe_output(step.mlp_in.as_ref().expect("kept"), layer)?;
    let off = error(&all(&step.mlp_out)?, &floats(&stream, &*experts)?);
    println!("{label}: experts of the chunk against those of one stream: {off:.6}");
    assert!(off < 1e-3);

    let mlp_out = kept(&step.mlp_out)?;
    ops.residual_in_place(&mut x, &mlp_out, &m.injection)?;
    against("output", &last(&step.multi_out)?, &x)
}

/// Rows of a round give the bits of single rows, and those of a chunk up to rounding: below and
/// past the budget of the selection, over the step of the attention kernels at 256 tokens.
#[test]
#[ignore = "requires CUDA with 9 GB free and NVRTC"]
fn gpu_mtp_chunks_match_rows() -> Result<()> {
    let fixture = Fixture::new()?;
    // Keys and values of a chunk and of rows in BF16, for each length.
    let mut plain: Vec<[Vec<u16>; 4]> = Vec::new();
    for format in FORMATS {
        fixture.with_kv(format, 1, CAPACITY, CAPACITY, |model| {
            let mut mtp = testing::mtp(model, CAPACITY, 3, format)?;
            for (case, (from, to)) in [(240, 301), (2_030, 2_060)].into_iter().enumerate() {
                let x = hidden(model, to, 1000 + to as u64)?;
                let open = || mtp.session(model, CAPACITY);
                let (mut a, mut b, mut c) = (open()?, open()?, open()?);
                let chunk = read_chunks(&mut mtp, model, &mut a, &x, to)?;
                read_chunks(&mut mtp, model, &mut b, &x, from)?;
                read_chunks(&mut mtp, model, &mut c, &x, from)?;
                let range = (from, to);
                let groups = read_rows(&mut mtp, model, &mut b, &x, range, &[1, 2, 3, 4])?;
                let single = read_rows(&mut mtp, model, &mut c, &x, range, &[1])?;
                assert_eq!(single.len(), (to - from) * W);
                assert!(groups == single, "{format} {to}: other rows out");
                let (grouped, alone) = (digest(model, &b)?, digest(model, &c)?);
                println!("{format} {to}: rows in groups {grouped:.16}, one by one {alone:.16}");
                assert_eq!(grouped, alone);

                let kv = |s: &MtpSession, array| s.cache.read(&model.stream, array, to);
                let read = [kv(&a, 0)?, kv(&a, 1)?, kv(&c, 0)?, kv(&c, 1)?];
                // Only what the rows wrote. The chunks before them are the same.
                let float = |x: &[u16]| x.iter().map(|&v| bf16_to_f32(v)).collect::<Vec<_>>();
                let off = |i: usize| {
                    let written = |x: &[u16]| float(&x[from * 512..]);
                    error(&written(&read[i]), &written(&read[i + 2]))
                };
                let (keys, values) = (off(0), off(1));
                println!("{format} {to}: chunk against rows, keys {keys:.5}, values {values:.5}");
                if format == &BF16 {
                    assert!(keys < 0.02 && values < 0.02);
                    plain.push(read);
                } else {
                    // FP8 keeps three bits after the point and the 4-bit formats one: a rounding
                    // apart is up to an eighth, or a third.
                    // It has to be the rounding of the same numbers, and nothing else.
                    for (stored, plain) in read.iter().zip(&plain[case]) {
                        let (data, beside) = format.encode_all(plain);
                        assert!(*stored == format.decode_all(&data, &beside), "{to}");
                    }
                }
                let index = |s: &MtpSession| {
                    let groups = from / 4 * 128..to.div_ceil(4) * 128;
                    floats(&model.stream, &s.cache.compressed.slice(groups))
                };
                let off = error(&index(&a)?, &index(&c)?);
                println!("{format} {to}: chunk against rows, index {off:.5}");
                assert!(off < 0.02);
                let open = |s: &MtpSession| floats(&model.stream, &*s.cache.tail);
                let (by_chunk, by_row) = (open(&a)?, open(&c)?);
                // 301 leaves a group open, 2,060 does not.
                if to % 4 != 0 {
                    let off = error(&by_chunk, &by_row);
                    println!("{format} {to}: chunk against rows, open group {off:.5}");
                    assert!(off < 0.02);
                } else {
                    assert!(by_chunk.iter().chain(&by_row).all(|&v| v == 0.));
                }
                check_blocks(&mtp, model, &a, &chunk, &format!("{format} {to}"))?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Three guesses a round leave the state that one guess leaves, bit for bit, and the next round
/// guesses the same.
#[test]
#[ignore = "requires CUDA with 9 GB free and NVRTC"]
fn gpu_mtp_drafts_leave_no_trace() -> Result<()> {
    let fixture = Fixture::new()?;
    for format in FORMATS {
        fixture.with_kv(format, 1, CAPACITY, CAPACITY, |model| {
            let mut mtp = testing::mtp(model, CAPACITY, 2, format)?;
            for start in [40, 250, 2_040] {
                let x = hidden(model, start, 1100 + start as u64)?;
                let (mut a, mut b) = (mtp.session(model, CAPACITY)?, mtp.session(model, CAPACITY)?);
                read_chunks(&mut mtp, model, &mut a, &x, start)?;
                read_chunks(&mut mtp, model, &mut b, &x, start)?;
                let (mut past, mut firsts) = (start, Vec::new());
                for round in 0..12 {
                    let n = round % MTP_ROWS + 1;
                    let (tokens, x) = (ids(past, n), hidden(model, n, 1200 + round as u64)?);
                    let mut draft = |session: &mut MtpSession, depth| -> Result<Vec<u32>> {
                        let feed = MtpFeed {
                            session,
                            tokens: &tokens,
                            hidden: &x,
                        };
                        let mut drafts = mtp.draft(model, &mut [feed], depth)?;
                        assert_eq!((drafts.len(), drafts[0].len()), (1, depth));
                        Ok(drafts.remove(0))
                    };
                    let (deep, flat) = (draft(&mut a, 3)?, draft(&mut b, 1)?);
                    past += n;
                    assert_eq!((a.cache.past(), b.cache.past()), (past, past));
                    assert_eq!(deep[0], flat[0], "{format} {start} round {round}");
                    assert_eq!(
                        digest(model, &a)?,
                        digest(model, &b)?,
                        "{format} {start} round {round}"
                    );
                    firsts.push(flat[0]);
                }
                println!("{format} {start}..{past}: same state after 12 rounds, first {firsts:?}");
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// The second step of a draft, put together from the pieces, for a session that read its rows one
/// by one: the guessed token, the streams of the row at `past - 1`, its picks, position `past`.
fn second_step(
    mtp: &Mtp,
    model: &mut Model<'_>,
    session: &MtpSession,
    (token, x, picks): (u32, &CudaSlice<u16>, &CudaSlice<i32>),
) -> Result<[Vec<u16>; 2]> {
    let past = session.cache.past();
    session.pages.grow(past + 1)?;
    let mut x = mtp.fuse(model, &[token], x, true, &[])?;
    let at = Mtp::upload(model, session, past, 1)?;
    let seen = Mtp::upload(model, session, past - 1, 1)?;
    let at = Step::new(&at, 1, model.attention.regime([past]));
    let seen = Step::new(&seen, 1, model.attention.regime([past - 1]));
    let aux = &mut model.accel.as_mut().expect("resident").aux_branch;
    let (layer, w) = (&mtp.weights.layer, &mtp.weights.attention);
    let a = model.decoder.hyper_rows(&x, &layer.attn, aux)?;
    let sees = Sees::Earlier(&seen, picks.slice(..));
    let block = model.attention.mtp_rows(&a.mixed, w, &at, sees, aux)?;
    let m = model.decoder.residual_and_hyper_prequant_rows(
        x.write(),
        &block,
        &a.injection,
        &layer.mlp,
        aux,
    )?;
    let moe = model.decoder.sparse_moe_rows(&m, layer, aux)?;
    let ops = &model.decoder;
    ops.residual_in_place(x.write(), &moe, &m.injection)?;
    let host = |x: &CudaSlice<u16>| model.stream.clone_dtoh(x);
    Ok([host(&block)?, host(&x)?])
}

/// After three rows the second step goes on from the third. From 253 it stands at 256, where a
/// row of its own would take the next attention kernel, and from 2,100 the picks are a selection.
#[test]
#[ignore = "requires CUDA with 9 GB free and NVRTC"]
fn gpu_mtp_step_two_follows_the_last_row() -> Result<()> {
    let fixture = Fixture::new()?;
    for format in FORMATS {
        fixture.with_kv(format, 1, CAPACITY, CAPACITY, |model| {
            let mut mtp = testing::mtp(model, CAPACITY, 3, format)?;
            for past in [100, 253, 2_100] {
                let x = hidden(model, past + 3, 1300 + past as u64)?;
                let open = || mtp.session(model, CAPACITY);
                let (mut a, mut b, mut c) = (open()?, open()?, open()?);
                for session in [&mut a, &mut b, &mut c] {
                    read_chunks(&mut mtp, model, session, &x, past)?;
                }
                let (tokens, rows) = (ids(past, 3), part(model, &x, W, past, 3)?);
                let feed = MtpFeed {
                    session: &mut a,
                    tokens: &tokens,
                    hidden: &rows,
                };
                let drafted = mtp.draft(model, &mut [feed], 2)?.remove(0);

                // The two steps of that draft, for their values.
                let step = mtp.read_step(model, &mut b, &tokens, &rows, false)?;
                let row = mtp.last_row(model, step.multi_out)?;
                let step = mtp.draft_step(model, &mut b, drafted[0], &row, true)?;
                let host = |x: &CudaSlice<u16>| model.stream.clone_dtoh(x);
                let got = [
                    host(step.attn_out.as_ref().expect("kept"))?,
                    host(&step.multi_out)?,
                ];

                // By hand: the third row alone, whose picks are then the only ones.
                let two = part(model, &x, W, past, 2)?;
                mtp.read_step(model, &mut c, &tokens[..2], &two, false)?;
                let third = part(model, &x, W, past + 2, 1)?;
                let step = mtp.read_step(model, &mut c, &tokens[2..], &third, true)?;
                let picks = step.picks.expect("kept");
                let logits = mtp.head(model, &step.multi_out)?.1;
                let first = greedy(model, &logits)?;
                assert_eq!(first, drafted[0]);
                let from = (first, &*step.multi_out, &*picks);
                let want = second_step(&mtp, model, &c, from)?;
                assert!(got == want, "{format} {past}: the second step differs");
                let row = model.stream.clone_htod(&want[1])?;
                let logits = mtp.head(model, &row)?.1;
                assert_eq!(greedy(model, &logits)?, drafted[1]);
                println!("{format} {past}: step two at {} as by hand", past + 3);
                println!("{format} {past}: drafted {drafted:?}");
            }
            Ok(())
        })?;
    }
    Ok(())
}

fn greedy(model: &Model<'_>, logits: &CudaSlice<u16>) -> Result<u32> {
    let x = floats(&model.stream, logits)?;
    let best = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let at = x.iter().position(|&v| v == best);
    Ok(at.expect("some logits") as u32)
}

/// The second and the third step attend to exactly the tokens that the first one saw: not to the
/// position before them, nor to themselves.
#[test]
#[ignore = "requires CUDA with 9 GB free and NVRTC"]
fn gpu_mtp_later_steps_see_only_step_one() -> Result<()> {
    let fixture = Fixture::new()?;
    for format in FORMATS {
        fixture.with_kv(format, 1, CAPACITY, CAPACITY, |model| {
            let mut mtp = testing::mtp(model, CAPACITY, 1, format)?;
            for (past, n) in [(9, 3), (30, 2), (2_100, 3)] {
                let x = hidden(model, past + n, 1500 + past as u64)?;
                let mut session = mtp.session(model, CAPACITY)?;
                read_chunks(&mut mtp, model, &mut session, &x, past)?;
                let rows = part(model, &x, W, past, n)?;
                let step = mtp.read_step(model, &mut session, &ids(past, n), &rows, true)?;
                let picks = model.stream.clone_dtoh(&**step.picks.as_ref().expect("kept"))?;
                let last = &picks[picks.len() / n * (n - 1)..];
                let mut seen: Vec<usize> = last
                    .iter()
                    .filter(|&&t| t >= 0)
                    .map(|&t| t as usize)
                    .collect();
                seen.sort_unstable();
                // Position `p` of the last row. It sees itself, and all before it that fit.
                let p = past + n - 1;
                let groups = (p + 1) / 4;
                assert_eq!(seen.len(), groups.min(512) * 4 + (p + 1) % 4);
                assert_eq!(*seen.last().expect("tokens"), p);
                let mut row = mtp.last_row(model, step.multi_out)?;
                for ahead in 1..=2 {
                    let step = mtp.draft_step(model, &mut session, 7, &row, true)?;
                    let at = p + ahead;
                    let read = |array| session.cache.read(&model.stream, array, at + 1);
                    let float = |x: Vec<u16>| x.into_iter().map(bf16_to_f32).collect::<Vec<_>>();
                    let (keys, values) = (float(read(0)?), float(read(1)?));
                    let kept = |x: &Option<Scratch<u16>>| -> Result<Vec<f32>> {
                        floats(&model.stream, &**x.as_ref().expect("kept"))
                    };
                    let (input, got) = (kept(&step.attn_in)?, kept(&step.attn_out)?);
                    let w = &mtp.weights.attention;
                    let on_cpu = |tokens: &[usize]| {
                        let kv = [&keys[..], &values[..]];
                        attention::testing::attend(&model.stream, w, &input, at, kv, tokens)
                    };
                    let right = error(&got, &on_cpu(&seen)?);
                    let more = [&seen[..], &[p + 1]].concat();
                    let wrong = error(&got, &on_cpu(&more)?);
                    println!(
                        "{format} {past}+{n}, step {} at {at}: {right:.5} against the CPU, {wrong:.5} with {}",
                        ahead + 1,
                        p + 1
                    );
                    assert!(right < 0.02);
                    // One token among two thousand does not stand out of the rounding.
                    if seen.len() < 256 {
                        assert!(wrong > 5. * right);
                    }
                    row = step.multi_out;
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// `x` in groups of `group` through RMSNorm, with the weights `w` over and over.
fn normed(x: &[f32], w: &[f32], group: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for (i, x) in x.chunks(group).enumerate() {
        let mean = x.iter().map(|v| v * v).sum::<f32>() / group as f32;
        let scale = 1. / (mean + 1e-6).sqrt();
        let w = &w[i * group % w.len()..][..group];
        out.extend(x.iter().zip(w).map(|(x, w)| x * scale * (1. + w)));
    }
    out
}

/// The norm in front of `fc_hidden` is one over all four streams, that of the final mixer one per
/// stream. The streams here differ in size, or both ways would give the same.
#[test]
#[ignore = "requires CUDA with 9 GB free and NVRTC"]
fn gpu_mtp_norms() -> Result<()> {
    // No keys and values take part, so one format does.
    Fixture::new()?.with_kv(&BF16, 1, CAPACITY, CAPACITY, |model| {
        let mut mtp = testing::mtp(model, CAPACITY, 1, &BF16)?;
        let s = model.stream.clone();
        let mut session = mtp.session(model, CAPACITY)?;
        let host = |x: &CudaSlice<u16>| floats(&s, x);
        let [fc_embed, fc_hidden] = [host(&mtp.weights.fc[0])?, host(&mtp.weights.fc[1])?];
        let norms = [host(&mtp.weights.norms[0])?, host(&mtp.weights.norms[1])?];
        // Rows of a step, then a chunk.
        let mut past = 0;
        for n in [3, 6] {
            let x: Vec<f32> = host(&hidden(model, n, 1600)?)?;
            let sizes = [1., 0.25, 4., 2.];
            let x = x.iter().enumerate().map(|(i, v)| v * sizes[i / H % 4]);
            let x: Vec<u16> = x.map(bf).collect();
            let device = s.clone_htod(&x)?;
            let x: Vec<f32> = x.iter().map(|&v| bf16_to_f32(v)).collect();
            let tokens = ids(past, n);
            let step = mtp.read_step(model, &mut session, &tokens, &device, true)?;
            past += n;
            let got = host(step.fused.as_ref().expect("kept"))?;
            let mut embed = Vec::new();
            for &id in &tokens {
                let id = id as usize;
                embed.extend(floats(&s, &model.embed.slice(id * H..(id + 1) * H))?);
            }
            let e = times(&normed(&embed, &norms[0], H), &fc_embed, H);
            let fused = |group: usize| -> Vec<f32> {
                let h = times(&normed(&x, &norms[1], group), &fc_hidden, H);
                let e = |i: usize| e[i / W * H + i % H];
                h.iter().enumerate().map(|(i, h)| h + e(i)).collect()
            };
            let (right, wrong) = (error(&got, &fused(W)), error(&got, &fused(H)));
            println!(
                "fuse of {n} rows: {right:.5} against the CPU, {wrong:.5} with a norm per stream"
            );
            assert!(right < 0.02 && wrong > 0.2);

            let row = s.clone_htod(&x[x.len() - W..].iter().map(|&v| bf(v)).collect::<Vec<_>>())?;
            let (single, logits) = mtp.head(model, &row)?;
            let (single, logits) = (host(&single)?, host(&logits)?);
            let [norm, down, up] = &mtp.weights.mixer;
            let (norm, down, up) = (host(norm)?, host(down)?, host(up)?);
            let mixed = |group: usize| -> Vec<f32> {
                let x = normed(&x[x.len() - W..], &norm, group);
                let low = times(&x, &down, W).into_iter().map(|v| v / 4.);
                let low: Vec<f32> = low.map(|v| v / (1. + (-v).exp())).collect();
                let gate = times(&low, &up, 256);
                let one = |j: usize| -> f32 {
                    let of = |i: usize| x[i * H + j] / (1. + (-gate[i * H + j]).exp());
                    (0..4).map(of).sum::<f32>() / 4.
                };
                (0..H).map(one).collect()
            };
            let (right, wrong) = (error(&single, &mixed(H)), error(&single, &mixed(W)));
            println!("final mixer: {right:.5} against the CPU, {wrong:.5} with one norm for all");
            assert!(right < 0.02 && wrong > 0.2);
            const SOME: usize = 512;
            let lm_head = &model.head.as_ref().expect("a head").lm_head;
            let lm_head = floats(&s, &lm_head.slice(..SOME * H))?;
            let off = error(&logits[..SOME], &times(&mixed(H), &lm_head, H));
            println!("{SOME} logits: {off:.5} against the CPU");
            assert!(logits.len() == VOCAB && off < 0.02);
        }
        Ok(())
    })
}

/// Calls that cannot be served are refused before they change anything.
#[test]
#[ignore = "requires CUDA with 9 GB free and NVRTC"]
fn gpu_mtp_refuses_what_it_cannot_read() -> Result<()> {
    const ROOM: usize = 12;
    Fixture::new()?.with_kv(&FP8, 1, CAPACITY, CAPACITY, |model| {
        let mut mtp = testing::mtp(model, CAPACITY, 1, &FP8)?;
        let mut session = mtp.session(model, ROOM)?;
        let x = hidden(model, 9, 1700)?;
        read_chunks(&mut mtp, model, &mut session, &x, 8)?;
        let before = digest(model, &session)?;
        let mut refused =
            |tokens: &[u32], rows: usize, depth: usize, message: &str| -> Result<()> {
                let hidden = hidden(model, rows, 1701)?;
                let feed = MtpFeed {
                    session: &mut session,
                    tokens,
                    hidden: &hidden,
                };
                let err = mtp.draft(model, &mut [feed], depth).expect_err(message);
                assert!(err.to_string().contains(message), "{err}");
                assert_eq!(digest(model, &session)?, before);
                Ok(())
            };
        refused(&[], 1, 1, "no rows")?;
        refused(&[1, 2], 3, 1, "no rows")?;
        refused(&[1; 5], 5, 1, "at once")?;
        refused(&[1], 1, 0, "a draft of 0")?;
        refused(&[1], 1, 4, "a draft of 4")?;
        refused(&[VOCAB as u32], 1, 1, "vocabulary")?;
        // Positions 8 to 11 are free: three rows and two drafts after them do not fit.
        refused(&[1, 2, 3], 3, 3, "no room for 3 and 2 more after 8")?;
        // A draft goes on from picks, and a chunk of a prompt keeps none.
        let row = part(model, &x, W, 8, 1)?;
        let err = mtp.draft_step(model, &mut session, 1, &row, false).err();
        assert!(err.expect("refused").to_string().contains("goes on from"));
        let feed = MtpFeed {
            session: &mut session,
            tokens: &[1, 2],
            hidden: &hidden(model, 2, 1702)?,
        };
        assert_eq!(mtp.draft(model, &mut [feed], 3)?[0].len(), 3);
        Ok(())
    })
}

/// A checkpoint of the real shape in two files: one layer of a text model, whose weights nobody
/// reads and which are zeros, and an MTP layer of noise.
fn real_checkpoint() -> Result<(TempDir, Manifest)> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../rllm-checkpoint/tests/qwen4-35b-a3b.config.json"
    );
    let mut config = Config::parse(&fs::read(path)?)?;
    let t = &mut config.text_config;
    (t.num_hidden_layers, t.vocab_size) = (1, 256);
    (t.layer_types, t.ple_layer_ids) = (vec![LayerType::LinearAttention], vec![1]);
    let dir = TempDir(std::env::temp_dir().join(format!("rllm-mtp-{}", std::process::id())));
    fs::create_dir(&dir.0)?;
    fs::write(dir.0.join("config.json"), serde_json::to_vec(&config)?)?;

    let bytes = |t: &Expected| tensor_bytes(t.dtype, &t.shape).expect("a real size");
    let (mut total, mut files) = (0, BTreeMap::new());
    // The header of a file of `tensors` one after the other, and where the first one starts.
    let mut start = |file: &str, tensors: &[Expected]| -> Result<(File, u64)> {
        let (mut header, mut end) = (BTreeMap::new(), 0);
        for t in tensors {
            let offsets = [end, end + bytes(t)];
            end = offsets[1];
            let entry = json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": offsets});
            header.insert(&t.name, entry);
            files.insert(t.name.clone(), file.to_owned());
        }
        total += end;
        let header = serde_json::to_vec(&header)?;
        let mut out = File::create(dir.0.join(file))?;
        let at = 8 + header.len() as u64;
        out.set_len(at + end)?;
        out.write_all(&(header.len() as u64).to_le_bytes())?;
        out.write_all(&header)?;
        Ok((out, at))
    };
    // 16 hash heads of 32 rows each, in 128 parts.
    let text = config.text_tensors(4);
    let (mut out, mut at) = start("model-0.safetensors", &text)?;
    let prefix = config.ple_prefix();
    for t in &text {
        let words: Option<Vec<i64>> = match t.name.strip_prefix(&prefix) {
            Some("layer_multipliers") => Some(vec![3, 5, 7]),
            Some("ngram_heads_vocab_sizes") => Some(vec![32; 16]),
            Some("ngram_heads_offsets") => Some((0..16).map(|i| i * 32).collect()),
            _ => None,
        };
        if let Some(words) = words {
            out.seek(SeekFrom::Start(at))?;
            for word in words {
                out.write_all(&word.to_le_bytes())?;
            }
        }
        at += bytes(t);
    }
    // Every tensor starts somewhere else in the noise, so no two are alike.
    let mut x = 77u64;
    let mut draw = || {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        x >> 40
    };
    let unit = |v: u64| bf(v as f32 / (1u32 << 23) as f32 - 1.);
    let floats: Vec<u8> = (0..3_000_017)
        .flat_map(|_| unit(draw()).to_le_bytes())
        .collect();
    let fp8: Vec<u8> = (0..3_000_017).map(|_| draw() as u8 & 0xf7).collect();
    let mtp = config.mtp_tensors();
    let (out, _) = start("model-1.safetensors", &mtp)?;
    let mut out = BufWriter::with_capacity(1 << 20, out);
    for (i, t) in mtp.iter().enumerate() {
        let mut left = bytes(t) as usize;
        if t.dtype == Dtype::F32 {
            out.write_all(&0.01f32.to_le_bytes().repeat(left / 4))?;
            continue;
        }
        let from = if t.dtype == Dtype::Bf16 {
            &floats
        } else {
            &fp8
        };
        let mut at = i * 1_922 % from.len() / 2 * 2;
        while left > 0 {
            let n = left.min(from.len() - at);
            out.write_all(&from[at..at + n])?;
            (left, at) = (left - n, 0);
        }
    }
    out.flush()?;
    let index = json!({"metadata": {"total_size": total}, "weight_map": files});
    let name = "model.safetensors.index.json";
    fs::write(dir.0.join(name), index.to_string())?;
    let (_, manifest) = Manifest::read(&dir.0, Identity::default())?;
    Ok((dir, manifest))
}

/// `Weights::mtp` puts the tensors of the file on the card and little else, and a layer made of
/// them reads and drafts.
#[test]
#[ignore = "requires CUDA with 10 GB free and NVRTC"]
fn gpu_mtp_loads_its_layer_from_a_checkpoint() -> Result<()> {
    let (dir, manifest) = real_checkpoint()?;
    let fixture = Fixture::new()?;
    fixture.with_kv(&FP8, 1, CAPACITY, CAPACITY, |model| {
        let stream = model.stream.clone();
        // The checkpoint behind the model has no such layer, and the model did not mind.
        let err = Weights::mtp(&fixture.dir.0, &fixture.manifest, &stream).err();
        let err = err.expect("no MTP layer there").to_string();
        assert!(err.contains("the checkpoint has no MTP layer"), "{err}");
        let mut other = manifest.clone();
        let fc = other
            .tensors
            .iter_mut()
            .find(|t| t.name == "mtp.fc_hidden.weight");
        fc.expect("is there").shape = vec![1024, 4096];
        let err = Weights::mtp(&dir.0, &other, &stream).err();
        let err = err.expect("a wrong shape").to_string();
        assert!(
            err.contains("mtp.fc_hidden.weight: Bf16 [1024, 4096]"),
            "{err}"
        );

        // Its text layer finds its own tensors, and an MTP layer in the files is no matter to it.
        let text = Weights::window(&dir.0, &manifest, &stream, 0..1)?;
        let layer = Layer::load(&text, 0)?;
        assert!(matches!(layer.attention, AttentionWeights::Delta(_)));
        drop((layer, text));

        let free = || -> Result<u64> {
            stream.synchronize()?;
            Ok(stream.context().mem_get_info()?.0 as u64)
        };
        // It takes what is free: on a card with 100 MiB more than it needs it loads, as a server
        // does whose plan has counted all that comes after it, and with less it says so.
        let hold = |left: u64| -> Result<CudaSlice<u8>> {
            // SAFETY: nobody reads it.
            Ok(unsafe { stream.alloc(free()?.saturating_sub(left << 20) as usize) }?)
        };
        let ballast = hold(800)?;
        let err = Weights::mtp(&dir.0, &manifest, &stream).err();
        let err = err.expect("no room").to_string();
        assert!(err.contains(crate::model::NO_ROOM), "{err}");
        drop(ballast);
        let ballast = hold(970)?;
        drop(Weights::mtp(&dir.0, &manifest, &stream)?);
        drop(ballast);

        let before = free()?;
        let pool = Weights::mtp(&dir.0, &manifest, &stream)?;
        let taken = before - free()?;
        let [tensors, card] = pool.card_bytes();
        println!(
            "MTP pool: {tensors} bytes of tensors, {card} in pages, {taken} gone from the card"
        );
        // The scale of the PLE table, two bytes, comes along with any pool.
        assert_eq!(tensors, 912_139_776 + 2);
        assert!(card - tensors <= 16 << 20 && taken <= card + (16 << 20));

        let weights = MtpWeights::load(&pool)?;
        let stored = |name: &str| -> Result<Vec<u16>> {
            let t = manifest.tensors.iter().find(|t| t.name == name);
            let t = t.expect("a tensor of the file");
            let mut file = File::open(dir.0.join(&t.file))?;
            file.seek(SeekFrom::Start(t.file_offset))?;
            let mut raw = vec![0; t.bytes as usize];
            file.read_exact(&mut raw)?;
            let words = raw.as_chunks::<2>().0;
            Ok(words.iter().map(|&w| u16::from_le_bytes(w)).collect())
        };
        for (at, name) in [
            (&weights.fc[0], "fc_embedding"),
            (&weights.fc[1], "fc_hidden"),
            (&weights.norms[0], "pre_fc_norm_embedding"),
            (&weights.norms[1], "pre_fc_norm_hidden"),
            (&weights.mixer[0], "hyper_connection_mixer.hc_norm"),
            (
                &weights.mixer[1],
                "hyper_connection_mixer.input_mix_weight_down",
            ),
            (
                &weights.mixer[2],
                "hyper_connection_mixer.input_mix_weight_up",
            ),
        ] {
            let want = stored(&format!("mtp.{name}.weight"))?;
            assert!(stream.clone_dtoh(&**at)? == want, "{name}");
        }
        // The layer keeps the pool.
        drop(pool);
        let t = &model.manifest.config.text_config;
        let t = TextConfig {
            layer_types: vec![LayerType::FullAttention],
            ..t.clone()
        };
        let pages = kv::layout(&t, CAPACITY as u64, &FP8)?.pages(CAPACITY as u64);
        let mut mtp = Mtp::new(
            model,
            weights,
            &FP8,
            CAPACITY,
            2,
            2 * pages,
            DraftHead::Bf16,
        )?;
        let (mut a, mut b) = (mtp.session(model, CAPACITY)?, mtp.session(model, CAPACITY)?);
        let x = hidden(model, 304, 1800)?;
        read_chunks(&mut mtp, model, &mut a, &x, 300)?;
        read_chunks(&mut mtp, model, &mut b, &x, 300)?;
        let rows = part(model, &x, W, 300, 4)?;
        let step: MtpStep = mtp.read_step(model, &mut b, &ids(300, 4), &rows, false)?;
        let row = mtp.last_row(model, step.multi_out)?;
        let logits = mtp.head(model, &row)?.1;
        let first = greedy(model, &logits)?;
        let feed = MtpFeed {
            session: &mut a,
            tokens: &ids(300, 4),
            hidden: &rows,
        };
        let drafted = mtp.draft(model, &mut [feed], 3)?;
        println!("drafted {drafted:?} with the loaded layer");
        assert_eq!((drafted[0].len(), drafted[0][0]), (3, first));
        Ok(())
    })
}
