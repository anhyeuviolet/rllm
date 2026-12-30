//! The copies of the `lm_head` that draft against a computation on the host from the same codes,
//! against the BF16 `lm_head`, and in drafts.
use super::{
    super::mtp::{
        DraftHead, Guess, MTP_DEPTH, Mtp,
        head::{GROUP, SmallHead},
    },
    draft::{assert_same, ids},
    *,
};
use crate::{
    first_token::{BEST_WORDS, TextOps},
    gemm::Fp8BlockGemm,
};
use cudarc::driver::CudaSlice;
use rllm_checkpoint::fp8::{bf16_to_f32, f32_to_bf16_rne, f32_to_fp8_e4m3_rne, fp8_e4m3_to_f32};

const H: usize = 2048;
const W: usize = 8192;
const SMALL: [DraftHead; 2] = [DraftHead::Fp8, DraftHead::TwoBit];
const MIB: f64 = (1 << 20) as f64;

/// The tree in which 256 threads add up, or 32 lanes.
fn tree(mut v: Vec<f32>) -> f32 {
    let mut half = v.len() / 2;
    while half > 0 {
        for i in 0..half {
            v[i] += v[i + half];
        }
        half /= 2;
    }
    v[0]
}

/// Random signs and a Hadamard transform, as `turn` in head.cu.
fn turn(mut v: Vec<f32>) -> Vec<f32> {
    for (i, v) in v.iter_mut().enumerate() {
        if (i as u32).wrapping_mul(2_654_435_761) >> 16 & 1 == 1 {
            *v = -*v;
        }
    }
    let mut half = H / 2;
    while half > 0 {
        for pair in v.chunks_exact_mut(2 * half) {
            let (a, b) = pair.split_at_mut(half);
            for (a, b) in a.iter_mut().zip(b) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half /= 2;
    }
    v
}

fn numbers(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&v| bf16_to_f32(v)).collect()
}

/// What `head_pack_fp8` makes of a row.
fn pack_fp8(row: &[u16]) -> (Vec<u8>, f32) {
    let row = numbers(row);
    let top = row.iter().fold(0f32, |top, v| top.max(v.abs()));
    let scale = if top == 0. { 1. } else { top / 448. };
    let code = |v: &f32| f32_to_fp8_e4m3_rne(v / scale);
    (row.iter().map(code).collect(), scale)
}

/// The levels and the scale that `head_pack_two` makes of a row.
fn pack_two(row: &[u16]) -> (Vec<i32>, f32) {
    let v = turn(numbers(row));
    let sum = |with: &dyn Fn(usize) -> f32| {
        let thread = |t| {
            (t..H)
                .step_by(256)
                .fold(0f32, |sum, i| v[i].mul_add(with(i), sum))
        };
        tree((0..256).map(thread).collect())
    };
    let square = sum(&|i| v[i]);
    let width = (square / 2048.).sqrt() * 0.9957;
    let level = |v: f32| match v {
        v if v >= width => 3,
        v if v >= 0. => 1,
        v if v >= -width => -1,
        _ => -3,
    };
    let levels: Vec<i32> = v.iter().map(|&v| level(v)).collect();
    let along = sum(&|i| levels[i] as f32);
    let scale = if square == 0. { 0. } else { square / along };
    (levels, scale)
}

/// The levels in the 512 bytes of a row.
fn levels(codes: &[u8]) -> Vec<i32> {
    let level = |i: usize| (codes[i / 16 * 4 + i % 4] >> (2 * (i / 4 % 4)) & 3) as i32 * 2 - 3;
    (0..H).map(level).collect()
}

/// The logit that `head_fp8_impl` takes from a row of codes, in BF16.
fn fp8_logit(x: &[u16], codes: &[u8], scale: f32) -> u16 {
    let x: Vec<f32> = x.iter().map(|&v| bf16_to_f32(v) * 2f32.powi(64)).collect();
    let lane = |lane: usize| {
        let mut sum = 0f32;
        for step in 0..4 {
            for i in (step * 32 + lane) * 16..(step * 32 + lane + 1) * 16 {
                let v = fp8_e4m3_to_f32(codes[i]) * 2f32.powi(-120);
                sum = x[i].mul_add(v, sum);
            }
        }
        sum
    };
    let dot = tree((0..32).map(lane).collect());
    f32_to_bf16_rne(dot * (scale * 2f32.powi(56)))
}

/// The best of some tokens and their logits, the lowest of equals.
fn best(of: impl Iterator<Item = (usize, u16)>) -> [u32; 2] {
    let mut best = (f32::NEG_INFINITY, 0);
    for (id, bits) in of {
        let v = bf16_to_f32(bits);
        if v > best.0 || (v == best.0 && id < best.1) {
            best = (v, id);
        }
    }
    [best.0.to_bits(), best.1 as u32]
}

/// The four words that a copy gives for each row of `x`.
fn ask(
    stream: &Arc<CudaStream>,
    small: &SmallHead,
    lm_head: &CudaSlice<u16>,
    x: &CudaSlice<u16>,
) -> Result<Vec<[u32; 4]>> {
    let mut out = stream.alloc_zeros::<u32>(x.len() / H * BEST_WORDS)?;
    small.best_rows(stream, lm_head, x, &mut out.slice_mut(..))?;
    Ok(stream.clone_dtoh(&out)?.as_chunks::<4>().0.to_vec())
}

/// The BF16 logits of every row of `x`, and the four words for them.
fn exact(
    text: &mut TextOps,
    stream: &Arc<CudaStream>,
    lm_head: &CudaSlice<u16>,
    x: &CudaSlice<u16>,
) -> Result<(Vec<u16>, Vec<[u32; 4]>)> {
    let n = x.len() / H;
    let mut logits = stream.alloc_zeros::<u16>(n * (lm_head.len() / H))?;
    text.lm_head_rows(x, lm_head, H, &mut logits)?;
    let mut out = stream.alloc_zeros::<u32>(n * BEST_WORDS)?;
    text.best_rows(&logits.slice(..), n, BEST_WORDS, &mut out.slice_mut(..))?;
    let words = stream.clone_dtoh(&out)?.as_chunks::<4>().0.to_vec();
    Ok((stream.clone_dtoh(&logits)?, words))
}

/// The codes of every row are those of the host, and so is the best token of every row of `x`: with
/// equal rows, rows a bit apart, a row of zeros, and rows of `x` in any number. A row that is not
/// finite is refused, and none beside it.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_small_heads_take_the_best_of_their_codes() -> Result<()> {
    const ROWS: usize = 4096;
    let (_, stream) = device()?;
    let mut text = TextOps::new(stream.clone())?;
    let mut head = stream.clone_dtoh(&noise(&stream, ROWS * H, 31)?)?;
    let copy = |head: &mut Vec<u16>, from: usize, to: usize| {
        head.copy_within(from * H..(from + 1) * H, to * H);
    };
    // The same row in one warp, in another warp of the block, in another block and in the last
    // one, first at a place that is not the first of anything.
    for to in [1003, 1100, 1700, ROWS - 1] {
        copy(&mut head, 1001, to);
    }
    // A bit less, with a lower number, and a bit more, with a higher one.
    copy(&mut head, 2500, 2400);
    copy(&mut head, 2500, 2600);
    let (at, _) = (head[2500 * H..2501 * H].iter().enumerate())
        .max_by_key(|(_, v)| *v & 0x7fff)
        .expect("a row");
    head[2400 * H + at] -= 1;
    head[2600 * H + at] += 1;
    head[77 * H..78 * H].fill(0);
    // The best row of the last warp of all.
    let rows = [1001, 2500, 77, ROWS - 1, 3333];
    let mut x = stream.clone_dtoh(&noise(&stream, 7 * H, 32)?)?;
    for row in rows {
        x.extend_from_slice(&head[row * H..(row + 1) * H]);
    }
    // The first number of a row is the sum of the turned row, which must not count.
    x.extend_from_within(..H);
    let first = x.len() - H;
    x[first] = f32_to_bf16_rne(100.);
    let lm_head = stream.clone_htod(&head)?;
    let n = x.len() / H;
    let x_card = stream.clone_htod(&x)?;
    let (logits, _) = exact(&mut text, &stream, &lm_head, &x_card)?;
    for kind in SMALL {
        let small = SmallHead::new(&stream, &lm_head, kind)?;
        let codes = stream.clone_dtoh(&small.codes)?;
        let scales = stream.clone_dtoh(&small.scales)?;
        let width = codes.len() / ROWS;
        // The place of a token among the codes.
        let place = |token: usize| match kind {
            DraftHead::Fp8 => token,
            _ => token % (ROWS / GROUP) * GROUP + token / (ROWS / GROUP),
        };
        for (i, row) in head.as_chunks::<H>().0.iter().enumerate() {
            let at = place(i);
            let got = &codes[at * width..(at + 1) * width];
            let scale = if kind == DraftHead::Fp8 {
                let (want, scale) = pack_fp8(row);
                assert!(got == want, "{kind}: codes of row {i}");
                scale
            } else {
                let (want, scale) = pack_two(row);
                assert!(levels(got) == want, "{kind}: codes of row {i}");
                scale
            };
            assert_eq!(scales[at].to_bits(), scale.to_bits(), "{kind}: row {i}");
        }
        let want: Vec<[u32; 2]> = (x.as_chunks::<H>().0.iter().enumerate())
            .map(|(q, x)| {
                let logits = &logits[q * ROWS..(q + 1) * ROWS];
                if kind == DraftHead::Fp8 {
                    let row = |i: usize| fp8_logit(x, &codes[i * H..(i + 1) * H], scales[i]);
                    return best((0..ROWS).map(|i| (i, row(i))));
                }
                let turned = turn(numbers(x));
                let top = turned.iter().fold(0f32, |top, v| top.max(v.abs()));
                let to = 127. / top;
                let x: Vec<i32> = (turned.iter())
                    .map(|v| (v * to).round_ties_even() as i32)
                    .collect();
                let coarse = |i: usize| {
                    let row = levels(&codes[place(i) * width..(place(i) + 1) * width]);
                    let dot: i32 = row.iter().zip(&x).map(|(a, b)| a * b).sum();
                    scales[place(i)] * dot as f32
                };
                best((0..ROWS / GROUP).map(|first| {
                    let mut best = (f32::NEG_INFINITY, first);
                    for i in (first..ROWS).step_by(ROWS / GROUP) {
                        let v = coarse(i);
                        if v > best.0 {
                            best = (v, i);
                        }
                    }
                    (best.1, logits[best.1])
                }))
            })
            .collect();
        for rows in 1..=n {
            // The first rows, and the last ones.
            for from in [0, n - rows] {
                let part = stream.clone_dtod(&x_card.slice(from * H..(from + rows) * H))?;
                let got = ask(&stream, &small, &lm_head, &part)?;
                for (q, got) in got.iter().enumerate() {
                    let [value, id] = want[from + q];
                    let what = format!("{kind}: row {} of {rows} from {from}", from + q);
                    assert_eq!(*got, [value, id, 0, 0], "{what}");
                }
            }
        }
        // Of the five equal rows the first one, and of the three close ones the largest that BF16
        // or the codes tell apart, of which the host has the truth above.
        assert_eq!(want[7][1], 1001, "{kind}");
        assert!([2400, 2500, 2600].contains(&want[8][1]), "{kind}");
        assert_eq!(want[10][1], 1001, "{kind}: the last row is a copy");
        println!(
            "CODES {kind}: {ROWS} rows and {n} products as on the host, tokens {:?}",
            want.iter().map(|w| w[1]).collect::<Vec<_>>()
        );

        for bad in [0x7fc0, 0x7f80, 0xff80] {
            let mut x = x[..4 * H].to_vec();
            x[2 * H + 700] = bad;
            let got = ask(&stream, &small, &lm_head, &stream.clone_htod(&x)?)?;
            for (q, got) in got.iter().enumerate() {
                let clean = [want[q][0], want[q][1], 0, 0];
                assert!(
                    if q == 2 { got[2] > 0 } else { *got == clean },
                    "{kind}: {got:?} for row {q} beside one with {bad:x}"
                );
            }
            let mut head = head.clone();
            head[100 * H + 5] = bad;
            let refused = SmallHead::new(&stream, &stream.clone_htod(&head)?, kind);
            let refused = refused.err().expect("refused").to_string();
            assert!(refused.contains("row 100 "), "{refused}");
        }
    }
    Ok(())
}

/// Copies of a head of the real size: their bytes, and the least free memory while they are made.
/// Then how often they have the token of BF16, for rows of noise and for rows that lean to one row
/// of the head by a tenth of their length, as those of a model do and more.
#[test]
#[ignore = "requires CUDA with 2 GB free and NVRTC"]
fn gpu_small_heads_take_the_memory_they_claim() -> Result<()> {
    const ROWS: usize = 64;
    use std::sync::atomic::{AtomicBool, Ordering};
    let (ctx, stream) = device()?;
    let lm_head = noise(&stream, VOCAB * H, 2)?;
    stream.synchronize()?;
    let mut copies = Vec::new();
    // Before anything is freed, which the card may give again without a change of its free memory.
    for (kind, bytes) in [
        (DraftHead::TwoBit, VOCAB * (H / 4 + 4)),
        (DraftHead::Fp8, VOCAB * (H + 4)),
    ] {
        let before = ctx.mem_get_info()?.0;
        let done = AtomicBool::new(false);
        let (small, least) = std::thread::scope(|scope| -> Result<_> {
            let watch = scope.spawn(|| -> Result<(usize, usize)> {
                rllm_cuda::context::bind(&ctx)?;
                let (mut least, mut looks) = (usize::MAX, 0);
                while !done.load(Ordering::Relaxed) {
                    least = least.min(ctx.mem_get_info()?.0);
                    looks += 1;
                }
                Ok((least, looks))
            });
            let small = SmallHead::new(&stream, &lm_head, kind);
            done.store(true, Ordering::Relaxed);
            let least = watch.join().expect("the watch ends")?;
            Ok((small?, least))
        })?;
        let (least, looks) = least;
        let mib = |free: usize| (before as f64 - free as f64) / MIB;
        let (taken, peak, claimed) = (mib(ctx.mem_get_info()?.0), mib(least), bytes as f64 / MIB);
        println!(
            "MEMORY {kind}: {claimed:.1} MiB claimed, {taken:.1} taken, {peak:.1} at the peak of \
             making it ({looks} looks)"
        );
        assert_eq!(small.device_bytes(), bytes);
        // The card gives memory in pieces of 2 MiB, and the kernels lie there too.
        assert!((taken - claimed).abs() <= 12., "{kind}");
        assert!(peak <= claimed + 12., "{kind}");
        copies.push(small);
    }

    let mut text = TextOps::new(stream.clone())?;
    let mut x = numbers(&stream.clone_dtoh(&noise(&stream, 2 * ROWS * H, 33)?)?);
    for (q, x) in x.as_chunks_mut::<H>().0.iter_mut().enumerate().skip(ROWS) {
        let id = ids(q, 1)[0] as usize;
        let row = numbers(&stream.clone_dtoh(&lm_head.slice(id * H..(id + 1) * H))?);
        for (x, w) in x.iter_mut().zip(row) {
            *x += 0.1 * w;
        }
    }
    let x: Vec<u16> = x.into_iter().map(f32_to_bf16_rne).collect();
    let x = stream.clone_htod(&x)?;
    let (_, truth) = exact(&mut text, &stream, &lm_head, &x)?;
    for small in &copies {
        let kind = small.kind;
        let got = ask(&stream, small, &lm_head, &x)?;
        for (what, from) in [("noise", 0), ("a leaning row", ROWS)] {
            let same = |q: &usize| got[*q][1] == truth[*q][1];
            let same = (from..from + ROWS).filter(same).count();
            println!("AGREE {kind}: {same} of {ROWS} tokens of BF16 for {what}");
            assert!(same * 10 >= ROWS * 8, "{kind}: {what}");
        }
        for (got, want) in got.iter().zip(&truth) {
            // The same token has the same logit to the bit, and another one no better one.
            let [a, b] = [got[0], want[0]].map(f32::from_bits);
            let fine = if got[1] == want[1] {
                got == want
            } else {
                a <= b
            };
            assert!(fine || kind == DraftHead::Fp8, "{got:?} for {want:?}");
        }
    }
    Ok(())
}

/// Recorded drafts guess with the copy: every id is what the copy gives for the streams of its step,
/// for one and more sessions at any depth. The settled rows leave the state that they leave with the
/// BF16 head.
#[test]
#[ignore = "requires CUDA with 10 GB free and NVRTC"]
fn gpu_mtp_drafts_with_small_heads() -> Result<()> {
    const CAPACITY: usize = 600;
    const PAST: usize = 254;
    let fixture = Fixture::new()?;
    fixture.with_kv(&FP8, 1, CAPACITY, CAPACITY, |model| {
        let mut mtp = testing::mtp(model, CAPACITY, 8, &FP8)?;
        let x = noise(&model.stream, CAPACITY * W, 2400)?;
        let stream = model.stream.clone();
        let open = |mtp: &mut Mtp, model: &mut Model<'_>, rows: usize| -> Result<_> {
            let mut session = mtp.session(model, CAPACITY)?;
            for at in (0..PAST).step_by(16) {
                let to = (at + 16).min(PAST);
                mtp.keep(
                    model,
                    &mut session,
                    &x.slice(at * W..to * W),
                    &ids(at, to - at),
                )?;
                mtp.catch_up(model, &mut [&mut session], 0)?;
            }
            let hidden = x.slice(PAST * W..(PAST + rows) * W);
            mtp.keep(model, &mut session, &hidden, &ids(PAST, rows))?;
            Ok(session)
        };
        let mut settled = Vec::new();
        for rows in 1..=4 {
            let mut session = open(&mut mtp, model, rows)?;
            let guess = Guess {
                session: &mut session,
                depth: MTP_DEPTH,
            };
            mtp.guess(model, &mut [guess]).remove(0)?;
            settled.push(session);
        }
        for kind in SMALL {
            mtp.use_head(model, kind)?;
            // The made-up weights count for nothing.
            let small = mtp.small.as_ref().expect("a copy").device_bytes();
            assert_eq!([mtp.head_bytes(), mtp.card_bytes()[0]], [small; 2]);
            for depths in [&[1][..], &[2], &[3], &[3, 1], &[3, 3, 2], &[3, 3, 3, 3]] {
                let mut sessions = Vec::new();
                for g in 0..depths.len() {
                    sessions.push(open(&mut mtp, model, 1 + g)?);
                }
                let mut feeds: Vec<_> = (sessions.iter_mut().zip(depths))
                    .map(|(session, &depth)| Guess { session, depth })
                    .collect();
                let got = mtp.guess(model, &mut feeds);
                drop(feeds);
                for (g, (got, &depth)) in got.into_iter().zip(depths).enumerate() {
                    let got = got?;
                    assert_eq!(got.len(), depth);
                    for (step, id) in got.into_iter().enumerate() {
                        let streams = stream.clone_htod(&mtp.last_streams(model, step, g)?)?;
                        let (single, _) = mtp.head(model, &streams)?;
                        let small = mtp.small.as_ref().expect("a copy");
                        let lm_head = &Head::of(&model.head)?.lm_head;
                        let want = ask(&stream, small, lm_head, &single)?[0];
                        let what = format!("{kind} {depths:?}: session {g}, step {step}");
                        // The logit too: the BF16 head often has the same token.
                        assert_eq!(want, mtp.last_best(step, g), "{what}");
                        assert_eq!([want[1], want[2]], [id, 0], "{what}");
                    }
                    let what = format!("{kind} {depths:?}: session {g}");
                    assert_same(model, &sessions[g], &settled[g], &what)?;
                }
            }
            println!("DRAFTS {kind}: as the copy gives them alone");
            // What is not finite ends the draft it belongs to.
            let (mut good, mut bad) = (open(&mut mtp, model, 1)?, open(&mut mtp, model, 1)?);
            mtp.spoil(model, &bad)?;
            let guess = |session, depth| Guess { session, depth };
            let feeds = &mut [guess(&mut bad, 2), guess(&mut good, 2)];
            let got = mtp.guess(model, feeds);
            let refused = got[0].as_ref().expect_err("no numbers").to_string();
            assert!(
                refused.contains("not finite") && got[1].is_ok(),
                "{refused}"
            );
        }
        Ok(())
    })
}

/// Prints what the product of a draft step costs by itself, beside the time that the card needs to
/// read what it reads. Run it alone, with `--release --nocapture`.
#[test]
#[ignore = "a measurement: requires CUDA with 3 GB free, and NVRTC"]
fn gpu_small_head_times() -> Result<()> {
    const LAUNCHES: usize = 30;
    // Of the RTX 4060 Ti.
    const GB_PER_S: f64 = 288.;
    let (ctx, stream) = device()?;
    let mut text = TextOps::new(stream.clone())?;
    let lm_head = noise(&stream, VOCAB * H, 2)?;
    let x = noise(&stream, 4 * H, 34)?;
    let mut out = stream.alloc_zeros::<u32>(4 * BEST_WORDS)?;
    let mut logits = stream.alloc_zeros::<u16>(4 * VOCAB)?;
    let time = |what: &str, bytes: usize, run: &mut dyn FnMut() -> Result<()>| -> Result<()> {
        let mut times = Vec::new();
        for _ in 0..7 {
            stream.synchronize()?;
            let started = Instant::now();
            for _ in 0..LAUNCHES {
                run()?;
            }
            stream.synchronize()?;
            times.push(started.elapsed().as_secs_f64() * 1e3 / LAUNCHES as f64);
        }
        times.sort_unstable_by(f64::total_cmp);
        let floor = bytes as f64 / GB_PER_S / 1e6;
        println!(
            "HEAD {what}: {:.3} ms ({:.3} to {:.3}), {:.1} MiB in {floor:.3} ms at best",
            times[3],
            times[0],
            times[6],
            bytes as f64 / MIB
        );
        Ok(())
    };
    let small = SMALL.map(|kind| SmallHead::new(&stream, &lm_head, kind));
    let [fp8, two] = small;
    let (fp8, two) = (fp8?, two?);
    // The codes serve the kernel of the experts too. Their scales matter to no time.
    let gemm = Fp8BlockGemm::new(&ctx, stream.clone())?;
    let tiles = stream.clone_htod(&vec![1f32; VOCAB / 128 * 16])?;
    // Two pieces of the head that stay in the L2 cache. What one takes more than the other is the
    // time of the instructions, without the memory and without what a launch costs.
    let piece = |blocks: usize, kind| -> Result<_> {
        let part = stream.clone_dtod(&lm_head.slice(..34 * blocks * 256 * H))?;
        let small = SmallHead::new(&stream, &part, kind)?;
        Ok((part, small))
    };
    let pieces = [
        piece(1, DraftHead::TwoBit)?,
        piece(4, DraftHead::TwoBit)?,
        piece(1, DraftHead::Fp8)?,
    ];
    for rows in [1, 2, 4] {
        let x = stream.clone_dtod(&x.slice(..rows * H))?;
        time(&format!("bf16 x{rows}"), VOCAB * H * 2, &mut || {
            text.lm_head_rows(&x, &lm_head, H, &mut logits)?;
            let logits = logits.slice(..rows * VOCAB);
            text.best_rows(&logits, rows, BEST_WORDS, &mut out.slice_mut(..))
        })?;
        time(
            &format!("fp8 as experts x{rows}"),
            VOCAB * H * rows,
            &mut || {
                gemm.matmul_bf16(&x, &fp8.codes, &tiles, &mut logits, rows, VOCAB, H)?;
                let logits = logits.slice(..rows * VOCAB);
                text.best_rows(&logits, rows, BEST_WORDS, &mut out.slice_mut(..))
            },
        )?;
        time(&format!("fp8 x{rows}"), fp8.device_bytes(), &mut || {
            fp8.best_rows(&stream, &lm_head, &x, &mut out.slice_mut(..))
        })?;
        let exact = VOCAB / GROUP * H * 2 * rows;
        time(
            &format!("2bit x{rows}"),
            two.device_bytes() + exact,
            &mut || two.best_rows(&stream, &lm_head, &x, &mut out.slice_mut(..)),
        )?;
        for (part, small) in &pieces {
            let count = part.len() / H;
            let two = small.kind == DraftHead::TwoBit;
            let exact = if two { count / GROUP * H * 2 * rows } else { 0 };
            let what = format!("{} x{rows}, {count} rows in the cache", small.kind);
            time(&what, small.device_bytes() + exact, &mut || {
                small.best_rows(&stream, part, &x, &mut out.slice_mut(..))
            })?;
        }
    }
    Ok(())
}

/// Prints what whole drafts cost with each head. Run it alone, with `--release --nocapture`.
#[test]
#[ignore = "a measurement: requires CUDA with 10 GB free, and NVRTC"]
fn gpu_mtp_draft_times_by_head() -> Result<()> {
    const TIMES: usize = 24;
    const PAST: usize = 256;
    let capacity = PAST + 3 * 3 * TIMES + 1;
    let fixture = Fixture::new()?;
    fixture.with_kv(&FP8, 1, capacity, capacity, |model| {
        let mut mtp = testing::mtp(model, capacity, 4, &FP8)?;
        let x = noise(&model.stream, W, 2500)?;
        for sessions in [1, 2, 4] {
            for head in [DraftHead::Bf16, DraftHead::Fp8, DraftHead::TwoBit] {
                mtp.use_head(model, head)?;
                let mut all = Vec::new();
                for _ in 0..sessions {
                    let mut session = mtp.session(model, capacity)?;
                    for at in 0..PAST {
                        mtp.keep(model, &mut session, &x.slice(..), &ids(at, 1))?;
                        mtp.catch_up(model, &mut [&mut session], 0)?;
                    }
                    all.push(session);
                }
                let mut line = format!("DRAFT {head} {sessions} sessions, ms:");
                for depth in 1..=MTP_DEPTH {
                    let mut times = Vec::new();
                    for i in 0..TIMES {
                        for session in &mut all {
                            let next = ids(session.settled(), 1);
                            mtp.keep(model, session, &x.slice(..), &next)?;
                        }
                        model.synchronize()?;
                        let started = Instant::now();
                        let mut feeds: Vec<_> = (all.iter_mut())
                            .map(|session| Guess { session, depth })
                            .collect();
                        for guess in mtp.guess(model, &mut feeds) {
                            guess?;
                        }
                        if i > 2 {
                            times.push(started.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                    times.sort_unstable_by(f64::total_cmp);
                    line += &format!(" depth {depth}: {:.3}", times[times.len() / 2]);
                }
                println!("{line}");
            }
        }
        Ok(())
    })
}
