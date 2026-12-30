//! Prompts with images through the strip, on the made-up model of the real shape. The strip is the
//! front (`model/front.rs`) on the second card. As in `front.rs`, the band runs on a context of its
//! own of the one card of this machine: these tests show the logic and the bits, not the speed.
//!
//! A prompt with images read through the strip leaves the session of the main card as a read on one
//! card does, bit for bit, and the same tokens follow. The order of each chunk carries its
//! positions and its part of the vectors; the band writes them as the main card does.
use super::front::{ALONE, CH, Files, PIPED, greedy, prompt};
use super::images::picture;
use super::*;
use crate::{
    model::front::{PassedBy, Poke},
    prompt_image::PromptImage,
};
use std::sync::mpsc;

/// Tokens drawn after the first one.
const STEPS: usize = 3;
/// Layers of the band, as in most tests of the front.
const K: usize = 8;

/// What a prompt leaves: the digest after it, the first token and the greedy steps after it, and
/// the digest after those.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Answer {
    read: String,
    tokens: Vec<u32>,
    decoded: String,
}

/// What one read did.
struct Read {
    answer: Answer,
    report: ReadReport,
    /// Tokens restored from the kept prefixes.
    cached: usize,
    /// What each call of [`Model::read`] said it read.
    said: Vec<usize>,
}

/// Reads `prompt` with `images` in a new session, through the kept prefixes if the model keeps
/// them, chunk by chunk, then draws [`STEPS`] tokens greedily, and closes the session.
fn read(
    model: &mut Model<'_>,
    prompt: &[u32],
    images: &[PromptImage],
    pattern: u32,
) -> Result<Read> {
    model.poison_kv(Some(pattern));
    let (sampling, mut random) = (greedy(), Random::new(0));
    let capacity = prompt.len() + STEPS + 1;
    let kept = model.reuse.is_some();
    let (mut session, cached) = if kept {
        let opened = model.open_prompt_images(prompt, None, capacity, false, images.to_vec())?;
        (opened.session, opened.cached)
    } else {
        let mut session = model.session(capacity)?;
        session.set_images(images.to_vec())?;
        (session, 0)
    };
    let mut said = Vec::new();
    let mut rest = prompt;
    let first = loop {
        match model.read(rest, &mut session, &sampling, &mut random)? {
            Progress::Drawn(id) => break id,
            Progress::Read(n) => {
                said.push(n);
                rest = &rest[n..];
            }
        }
    };
    let report = session.read_report().clone();
    let read = model.digest(&session)?;
    let mut tokens = vec![first];
    for i in 0..STEPS {
        let feed = Feed {
            session: &mut session,
            tokens: &[tokens[i]],
            sampling: &sampling,
            random: &mut random,
        };
        tokens.extend(model.step(&mut [feed]).remove(0)?);
    }
    let decoded = model.digest(&session)?;
    model.close(session);
    if kept {
        model.settle_prefixes();
    }
    let answer = Answer {
        read,
        tokens,
        decoded,
    };
    Ok(Read {
        answer,
        report,
        cached,
        said,
    })
}

/// A prompt of the cases below: its length and its images, each where it starts and its rows and
/// columns of tokens.
struct Case {
    name: &'static str,
    len: usize,
    images: &'static [(usize, (u32, u32))],
}

/// An image at the start, one across 2,048, two images (the second across 2,048), a chunk that only
/// an image fills, chunks of text after an image whose positions lag, and two images far apart.
const CASES: [Case; 6] = [
    Case {
        name: "image_first",
        len: 3 * CH + 3,
        images: &[(1, (8, 8))],
    },
    Case {
        name: "image_straddle",
        len: 3 * CH + 3,
        images: &[(1900, (16, 22))],
    },
    Case {
        name: "image_two",
        len: 3 * CH + 701,
        images: &[(10, (8, 8)), (90, (34, 60))],
    },
    Case {
        name: "image_only_chunk",
        len: 4 * CH,
        images: &[(2040, (48, 48))],
    },
    Case {
        name: "text_after_image",
        len: 4 * CH,
        images: &[(100, (20, 30))],
    },
    Case {
        name: "two_apart",
        len: 4 * CH,
        images: &[(500, (8, 8)), (5000, (10, 12))],
    },
];

/// Positions of every session here.
const POSITIONS: usize = 4 * CH + STEPS + 1;

/// The prompt of `case` and its images, whose vectors are the embedding rows of other tokens.
fn case_of(model: &Model<'_>, case: &Case) -> Result<(Vec<u32>, Vec<PromptImage>)> {
    let mut ids = prompt(case.len);
    let mut images = Vec::new();
    for (nth, &(start, grid)) in case.images.iter().enumerate() {
        images.push(picture(model, &mut ids, start, grid, nth as u8 + 1)?);
    }
    Ok((ids, images))
}

/// Image tokens of a prompt.
fn image_tokens(images: &[PromptImage]) -> usize {
    images.iter().map(PromptImage::tokens).sum()
}

/// The one-card answers of every case: of its text alone (the same ids, no vectors) and with its
/// images. The images must change the answer, or the comparisons below would prove nothing.
fn alone(model: &mut Model<'_>, cases: &[&Case]) -> Result<Vec<(Read, Read)>> {
    let mut out = Vec::new();
    for case in cases {
        let (ids, images) = case_of(model, case)?;
        let text = read(model, &ids, &[], ALONE)?;
        let with = read(model, &ids, &images, ALONE)?;
        assert_eq!((text.report.piped, with.report.piped), (0, 0));
        assert_ne!(
            with.answer.read, text.answer.read,
            "{}: images unread",
            case.name
        );
        out.push((text, with));
    }
    Ok(out)
}

/// Every case of [`CASES`] in `format`, with a band of `k` layers: through the strip, with and
/// without probing, the bits of one card; every chunk went through the strip, its order carried
/// positions and as many image rows as the prompt has image tokens. The same ids without images go
/// through it too, their orders carrying nothing.
fn through_the_strip(format: &'static KvFormat, k: usize, cases: &[&Case]) -> Result<()> {
    let files = Files::new()?;
    let mut experts = None;
    let mut model = files.whole_at(format, &mut experts, POSITIONS)?;
    let want = alone(&mut model, cases)?;
    model.attach_front(files.front_at(format, k, None, POSITIONS)?)?;
    // Text first: the peak of the band without images, then with them.
    for (case, (text, _)) in cases.iter().zip(&want) {
        let (ids, _) = case_of(&model, case)?;
        model.probe(true);
        let got = read(&mut model, &ids, &[], PIPED)?;
        model.probe(false);
        let chunks = ids.len().div_ceil(CH);
        let what = format!("{format} k={k} {} as text", case.name);
        assert_eq!(got.answer, text.answer, "{what}");
        assert_eq!(
            (got.report.piped, got.report.chunks.len()),
            (chunks, chunks)
        );
        for p in &got.report.chunks {
            let carried = (p.reader.positions, p.reader.image_rows);
            assert_eq!(carried, (false, 0), "{what}: chunk {}", p.chunk);
        }
    }
    let peak_text = model.front().expect("attached").band_peak_bytes();
    for (case, (_, alone)) in cases.iter().zip(&want) {
        let (ids, images) = case_of(&model, case)?;
        let chunks = ids.len().div_ceil(CH);
        let what = format!("{format} k={k} {}", case.name);
        let got = read(&mut model, &ids, &images, PIPED)?;
        assert_eq!(got.answer, alone.answer, "{what}");
        assert_eq!(got.report.piped, chunks, "{what}");
        assert!(!got.report.fell_back, "{what}");
        assert_eq!(got.said, alone.said, "{what}");
        // Probing waits for the card in places and changes no bit.
        model.probe(true);
        let probed = read(&mut model, &ids, &images, PIPED)?;
        model.probe(false);
        assert_eq!(probed.answer, alone.answer, "{what} probed");
        assert_eq!(probed.report.chunks.len(), chunks, "{what} probed");
        let rows: Vec<usize> = probed
            .report
            .chunks
            .iter()
            .map(|p| p.reader.image_rows)
            .collect();
        assert!(probed.report.chunks.iter().all(|p| p.reader.positions));
        assert_eq!(rows.iter().sum::<usize>(), image_tokens(&images), "{what}");
        println!(
            "STRIP OK {what} tokens={} chunks={chunks} image_tokens={} rows_by_chunk={rows:?}",
            ids.len(),
            image_tokens(&images)
        );
    }
    let front = model.detach_front().expect("attached");
    assert_eq!(front.error(), None);
    let peak = front.band_peak_bytes();
    println!("STRIP BAND PEAK {format} k={k} text={peak_text:?} with_images={peak:?}");
    drop(front);
    model.stream.context().check_err()?;
    Ok(())
}

/// Every case of [`CASES`] through the strip in FP8 with a band of 8 layers, and two of them in
/// BF16 with a band of 2, which holds no KV.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_prompts_with_images_through_the_strip_read_as_on_one_card() -> Result<()> {
    through_the_strip(&FP8, K, &CASES.iter().collect::<Vec<_>>())?;
    through_the_strip(&BF16, 2, &[&CASES[1], &CASES[2]])
}

/// The same in FP4, whose scales are the largest array beside the blocks of any format.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_prompts_with_images_through_the_strip_in_fp4() -> Result<()> {
    through_the_strip(&FP4, K, &CASES.iter().collect::<Vec<_>>())
}

/// The orders of a prompt of text carry nothing new, neither positions nor rows, and it reads
/// through the strip as on one card. The existing suites of the front hold the rest of its bits.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_the_orders_of_a_prompt_of_text_carry_no_image_payload() -> Result<()> {
    let files = Files::new()?;
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, POSITIONS)?;
    let lengths = [3 * CH + 1, 3 * CH + 701, 4 * CH];
    let mut want = Vec::new();
    for &len in &lengths {
        want.push(read(&mut model, &prompt(len), &[], ALONE)?.answer);
    }
    model.attach_front(files.front_at(&FP8, K, None, POSITIONS)?)?;
    model.probe(true);
    for (&len, want) in lengths.iter().zip(&want) {
        let got = read(&mut model, &prompt(len), &[], PIPED)?;
        let chunks = len.div_ceil(CH);
        assert_eq!(got.answer, *want, "{len}");
        assert_eq!(
            (got.report.piped, got.report.chunks.len()),
            (chunks, chunks)
        );
        let carried: Vec<_> = got.report.chunks.iter().map(|p| p.reader).collect();
        assert!(
            carried.iter().all(|r| !r.positions && r.image_rows == 0),
            "{carried:?}"
        );
        println!("TEXT ORDERS CARRY NOTHING tokens={len} chunks={chunks}");
    }
    model.probe(false);
    model.stream.context().check_err()?;
    Ok(())
}

/// Turns the attached front on or off.
fn front_on(model: &mut Model<'_>, on: bool) {
    model.front_mut().expect("attached").set_on(on);
}

/// Empties the kept prefixes, so that the next prompt reads from its start.
fn forget(model: &mut Model<'_>) {
    model.settle_prefixes();
    model.reuse.as_mut().expect("kept").store.clear();
}

/// With the kept prefixes on: prompts with images through the strip read as on one card without
/// them, the first time and when they find their own start again; and a prompt restored from the
/// kept prefixes, an image inside the restored part and another cut by its end, reads the rest
/// through a seeded band, chunks of images among it, as on one card.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_prompts_with_images_through_the_strip_with_kept_prefixes() -> Result<()> {
    let files = Files::new()?;
    let positions = 2 * CH + 3 * CH + 3 + STEPS + 1;
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, positions)?;
    let cases = [&CASES[1], &CASES[2], &CASES[4]];
    let want = alone(&mut model, &cases)?;
    // The restored prompt: 2 blocks of `first` are kept, and `later` goes on from there with 3
    // chunks and 3 tokens. Image A lies in block 0, image B from 3,900 to 4,252, across the end of
    // what is restored.
    let mut base = prompt(2 * CH + 3 * CH + 3);
    let a = picture(&model, &mut base, 1000, (10, 12), 7)?;
    let b = picture(&model, &mut base, 3900, (16, 22), 8)?;
    let (first, later) = (base[..2 * CH + 300].to_vec(), base.clone());
    let both = vec![a, b];
    let want_later = read(&mut model, &later, &both, ALONE)?;
    let text_later = read(&mut model, &later, &[], ALONE)?;
    assert_ne!(want_later.answer.read, text_later.answer.read);
    model.keep_prefixes(None)?;
    model.attach_front(files.front_at(&FP8, K, None, positions)?)?;
    for (case, (_, alone)) in cases.iter().zip(&want) {
        let (ids, images) = case_of(&model, case)?;
        let chunks = ids.len().div_ceil(CH);
        forget(&mut model);
        let got = read(&mut model, &ids, &images, PIPED)?;
        let what = format!("{} kept", case.name);
        assert_eq!((got.cached, got.report.piped), (0, chunks), "{what}");
        assert_eq!(got.answer, alone.answer, "{what}");
        // Again: its own start found, the rest too short for the strip.
        let again = read(&mut model, &ids, &images, PIPED)?;
        assert!(again.cached >= CH, "{what} again: {}", again.cached);
        assert_eq!(again.answer, alone.answer, "{what} again");
        println!(
            "STRIP KEPT OK {} chunks={chunks} then cached={} piped={}",
            case.name, again.cached, again.report.piped
        );
    }
    for (store, piped) in [("one card", false), ("the strip", true)] {
        forget(&mut model);
        front_on(&mut model, piped);
        let kept = read(&mut model, &first, &both, PIPED)?;
        front_on(&mut model, true);
        let chunks = first.len().div_ceil(CH);
        assert_eq!(kept.cached, 0);
        assert_eq!(kept.report.piped, if piped { chunks } else { 0 }, "{store}");
        model.probe(true);
        let got = read(&mut model, &later, &both, PIPED)?;
        model.probe(false);
        let what = format!("restored, kept through {store}");
        assert_eq!(got.cached, 2 * CH, "{what}");
        assert_eq!((got.report.piped, got.report.seeded), (4, 2 * CH), "{what}");
        assert_eq!(got.answer, want_later.answer, "{what}");
        // The rest of image B goes with the first chunk after the restore, and nothing else of
        // the images: what lies inside the restored part comes from the kept blocks.
        let rows: Vec<usize> = got
            .report
            .chunks
            .iter()
            .map(|p| p.reader.image_rows)
            .collect();
        assert_eq!(rows, [4252 - 2 * CH, 0, 0, 0], "{what}");
        println!("STRIP RESTORED OK {what} rows_by_chunk={rows:?}");
        // The text of the same ids finds none of it.
        let text = read(&mut model, &later, &[], PIPED)?;
        assert_eq!(text.answer, text_later.answer, "{what}: text");
    }
    let front = model.detach_front().expect("attached");
    assert_eq!(front.error(), None);
    model.stream.context().check_err()?;
    Ok(())
}

/// The strip fails, hangs past its deadline or refuses in the middle of a prompt with images. The
/// main card reads on from the vectors in host RAM, bit for bit as if it had read alone, nothing of
/// an image lost or read twice; the next prompt reads on one card if the strip is dead, through it
/// if it lives. The pokes are those of the faults of the front.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_a_strip_that_fails_hangs_or_refuses_leaves_a_prompt_with_images_to_one_card() -> Result<()> {
    const DEADLINE: Duration = Duration::from_secs(2);
    let files = Files::new()?;
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, POSITIONS)?;
    // An image across chunks 0 and 1, and one that fills chunk 1 and goes on into chunk 2.
    let cases = [&CASES[1], &CASES[3]];
    let want = alone(&mut model, &cases)?;
    for (case, (_, alone)) in cases.iter().zip(&want) {
        let (ids, images) = case_of(&model, case)?;
        let chunks = ids.len().div_ceil(CH);
        // The poke, how many chunks go through the strip before it, and whether the strip lives.
        type Make = Box<dyn Fn() -> (Poke, Option<mpsc::Sender<()>>)>;
        let plain = |poke: fn() -> Poke| -> Make { Box::new(move || (poke(), None)) };
        let hold_at = |chunk: usize| -> Make {
            Box::new(move || {
                let (release, hold) = mpsc::channel();
                let (reached, _) = mpsc::channel();
                let poke = Poke::Reply {
                    chunk: Some(chunk),
                    reached,
                    hold: Some(hold),
                };
                (poke, Some(release))
            })
        };
        let never = || -> Make {
            Box::new(|| {
                let (release, hold) = mpsc::channel();
                (Poke::NeverAnswer(hold), Some(release))
            })
        };
        let pokes: Vec<(&str, Make, usize, bool)> = vec![
            ("fail.second_half", plain(|| Poke::FailAt(1)), 1, false),
            ("fail.after", plain(|| Poke::FailAt(2)), 2, false),
            ("order.first", plain(|| Poke::OrderFailsAfter(0)), 1, false),
            ("hang.chunk1", hold_at(1), 1, false),
            ("hang.chunk2", hold_at(2), 2, false),
            ("never", never(), 0, false),
            ("refuse", plain(|| Poke::Refuse), 0, true),
        ];
        for (name, make, piped, lives) in pokes {
            let what = format!("{} {name}", case.name);
            let mut front = files.front_at(&FP8, K, None, POSITIONS)?;
            front.set_timeout(DEADLINE);
            let (poke, release) = make();
            front.poke(Some(poke));
            model.attach_front(front)?;
            let got = read(&mut model, &ids, &images, PIPED)?;
            assert_eq!(got.answer, alone.answer, "{what}");
            assert_eq!(got.report.piped, piped, "{what}");
            let hung = name.starts_with("hang") || name == "never";
            if hung {
                // The call that waited past the deadline read nothing; the next one read the
                // chunk on one card.
                assert!(got.said.contains(&0), "{what}: {:?}", got.said);
                // Every chunk but the last, which draws, once.
                let last = ids.len() - (chunks - 1) * CH;
                let read: usize = got.said.iter().sum();
                assert_eq!(read, ids.len() - last, "{what}: {:?}", got.said);
            } else {
                assert_eq!(got.said, alone.said, "{what}");
            }
            let front = model.front_mut().expect("attached");
            front.poke(None);
            let error = front.error().map(str::to_owned);
            assert_eq!(error.is_none(), lives, "{what}: {error:?}");
            assert_eq!(got.report.fell_back, !lives, "{what}");
            // The next prompt: through the strip if it lives, else on one card.
            let next = read(&mut model, &ids, &images, PIPED)?;
            let want_next = if lives { chunks } else { 0 };
            assert_eq!(
                (next.report.piped, &next.answer),
                (want_next, &alone.answer),
                "{what}: next"
            );
            if !lives {
                let c = model.front_counters().expect("attached");
                assert_eq!(c.passed_by[PassedBy::Dead as usize], 1, "{what}");
            }
            println!(
                "STRIP FAULT OK {what} piped={piped} said={:?} error={error:?}",
                got.said
            );
            drop(release);
            drop(model.detach_front());
        }
    }
    model.stream.context().check_err()?;
    Ok(())
}

const EDGES: [Case; 6] = [
    Case {
        name: "starts_on_border",
        len: 3 * CH + 3,
        images: &[(CH, (16, 22))],
    },
    Case {
        name: "ends_on_border",
        len: 3 * CH + 3,
        images: &[(CH - 64, (8, 8))],
    },
    Case {
        name: "fills_chunk",
        len: 3 * CH + 3,
        images: &[(CH, (32, 64))],
    },
    Case {
        name: "at_zero_and_very_end",
        len: 3 * CH + 64,
        images: &[(0, (4, 4)), (3 * CH, (8, 8))],
    },
    Case {
        name: "last_token_alone",
        len: 2 * CH + 1,
        images: &[(2 * CH - 63, (8, 8))],
    },
    Case {
        name: "adjacent",
        len: 3 * CH + 3,
        images: &[(CH - 30, (5, 6)), (CH, (6, 7)), (CH + 42, (40, 50))],
    },
];

#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_images_at_the_edges_of_prompts_and_chunks_through_the_strip() -> Result<()> {
    through_the_strip(&FP8, K, &EDGES.iter().collect::<Vec<_>>())
}

/// Cancel after n calls of read, then text, then images through the strip.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_a_prompt_with_images_let_go_part_way_leaves_nothing_behind() -> Result<()> {
    let files = Files::new()?;
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, POSITIONS)?;
    let cases = [&CASES[1], &CASES[3]];
    let want = alone(&mut model, &cases)?;
    model.keep_prefixes(None)?;
    model.attach_front(files.front_at(&FP8, K, None, POSITIONS)?)?;
    for (case, (text, with)) in cases.iter().zip(&want) {
        let (ids, images) = case_of(&model, case)?;
        let chunks = ids.len().div_ceil(CH);
        for n in 0..chunks {
            forget(&mut model);
            let opened = model.open_prompt_images(
                &ids,
                None,
                ids.len() + STEPS + 1,
                false,
                images.clone(),
            )?;
            let mut session = opened.session;
            let (sampling, mut random) = (greedy(), Random::new(0));
            for i in 0..n {
                let got = model.read(&ids[i * CH..], &mut session, &sampling, &mut random)?;
                assert_eq!(got, Progress::Read(CH));
            }
            model.close(session);
            let got = read(&mut model, &ids, &[], PIPED)?;
            assert_eq!(
                got.answer, text.answer,
                "{} text after cancel {n}",
                case.name
            );
            assert_eq!(got.report.piped, chunks);
            let got = read(&mut model, &ids, &images, PIPED)?;
            assert_eq!(got.answer, with.answer, "{} after cancel {n}", case.name);
            println!(
                "CANCEL OK {} n={n} cached={} piped={}",
                case.name, got.cached, got.report.piped
            );
        }
    }
    let front = model.detach_front().expect("attached");
    assert_eq!(front.error(), None);
    // The vectors are let go: nothing of the front holds them once it is gone.
    Ok(())
}

/// What `rllm-replay-images strip` runs on the reference machine, here on the made-up model: every
/// case holds and every mistake that it puts in is seen. Then with a strip that really is wrong,
/// without a KV array, without a convolution or with a hidden row changed: MISSED. And with a strip
/// that refuses the prompts: NOT JUDGED, although every answer is right.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_the_replay_of_the_strip_holds_and_notices_a_strip_that_is_wrong() -> Result<()> {
    use crate::replay_images::strip::{self, Tally, Verdict};
    let files = Files::new()?;
    let positions = 4 * CH + strip::STEPS + 1;
    let mut experts = None;
    let mut model = files.whole_at(&FP8, &mut experts, positions)?;
    let text = prompt(4 * CH);
    let rows: Vec<u32> = (0..352).map(|i| i * 7 + 1012).collect();
    let vectors = super::images::rows_of(&model, &rows)?;
    let cases = strip::strip_cases(&text, &vectors, 4 * CH)?;
    model.attach_front(files.front_at(&FP8, K, None, positions)?)?;

    for (name, poke) in [
        ("kv", Poke::KvOf(3)),
        ("conv", Poke::LeaveOut(crate::model::front::Piece::Conv(0))),
        ("hidden", Poke::HiddenRow),
    ] {
        model.front_mut().expect("attached").poke(Some(poke));
        let mut tally = Tally::default();
        strip::strip(&mut model, &cases[1..2], &mut tally)?;
        model.front_mut().expect("attached").poke(None);
        assert!(matches!(tally.verdict(), Verdict::Missed(_)), "{name}");
        println!("STRIP REPLAY sees {name}: {:?}", tally.missed);
    }
    model
        .front_mut()
        .expect("attached")
        .poke(Some(Poke::Refuse));
    let mut tally = Tally::default();
    strip::strip(&mut model, &cases[1..2], &mut tally)?;
    model.front_mut().expect("attached").poke(None);
    assert_eq!((tally.ok, tally.not_judged.len()), (0, 3), "{tally:?}");

    let mut tally = Tally::default();
    let kept = strip::store_cases(&text, &vectors)?;
    strip::both(&mut model, &cases, &kept, &vectors, 4 << 30, &mut tally)?;
    // Five prompts and two mistakes through the strip, three prompts and as many mistakes kept.
    assert!(matches!(tally.verdict(), Verdict::Ok(_)), "{tally:?}");
    assert_eq!(tally.ok, 5 + 2 + 3 + 3);
    // Reads with the store that break off, here for want of room, leave the verdict of the strip.
    let mut long = kept[0].clone();
    long.ids.extend(prompt(2 * CH));
    let mut tally = Tally::default();
    strip::both(
        &mut model,
        &cases[1..2],
        &[long],
        &vectors,
        4 << 30,
        &mut tally,
    )?;
    assert_eq!((tally.ok, tally.not_judged.len()), (3, 1), "{tally:?}");
    assert!(
        tally.not_judged[0].starts_with("store reads: "),
        "{tally:?}"
    );
    let front = model.detach_front().expect("attached");
    assert_eq!(front.error(), None);
    model.stream.context().check_err()?;
    Ok(())
}

/// A session with images decodes between the chunks of another prompt with images on the strip.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_a_session_with_images_decodes_while_another_reads_through_the_strip() -> Result<()> {
    let files = Files::new()?;
    let mut experts = None;
    let mut model = files.whole_for_two(&FP8, &mut experts)?;
    let (a_ids, a_images) = case_of(&model, &CASES[0])?;
    let (b_ids, b_images) = case_of(&model, &CASES[2])?;
    let (sampling, mut random) = (greedy(), Random::new(0));
    const N: usize = 8;
    let run = |model: &mut Model<'_>,
               ids: &[u32],
               images: &[PromptImage],
               random: &mut Random|
     -> Result<(String, Vec<u32>, String)> {
        let mut s = model.session(ids.len() + N + 1)?;
        s.set_images(images.to_vec())?;
        let mut t = vec![model.prefill_and_draw(ids, &mut s, &greedy(), random)?];
        let read = model.digest(&s)?;
        for i in 0..N {
            let feed = Feed {
                session: &mut s,
                tokens: &[t[i]],
                sampling: &greedy(),
                random,
            };
            t.extend(model.step(&mut [feed]).remove(0)?);
        }
        let end = model.digest(&s)?;
        model.close(s);
        Ok((read, t, end))
    };
    let want_a = run(&mut model, &a_ids, &a_images, &mut random)?;
    let want_b = run(&mut model, &b_ids, &b_images, &mut random)?;
    model.attach_front(files.front_at(&FP8, K, None, 4 * CH + 16)?)?;
    let mut a = model.session(a_ids.len() + N + 1)?;
    a.set_images(a_images.clone())?;
    let mut ta = vec![model.prefill_and_draw(&a_ids, &mut a, &sampling, &mut random)?];
    assert_eq!(model.last_read().piped, a_ids.len().div_ceil(CH));
    let mut b = model.session(b_ids.len() + N + 1)?;
    b.set_images(b_images.clone())?;
    let mut rest = &b_ids[..];
    let first = loop {
        match model.read(rest, &mut b, &sampling, &mut random)? {
            Progress::Drawn(id) => break id,
            Progress::Read(n) => rest = &rest[n..],
        }
        let t = [*ta.last().unwrap()];
        let feed = Feed {
            session: &mut a,
            tokens: &t,
            sampling: &sampling,
            random: &mut random,
        };
        ta.extend(model.step(&mut [feed]).remove(0)?);
    };
    assert_eq!(model.last_read().piped, b_ids.len().div_ceil(CH));
    assert_eq!(model.digest(&b)?, want_b.0);
    let mut tb = vec![first];
    while tb.len() <= N || ta.len() <= N {
        let (la, lb) = ([*ta.last().unwrap()], [*tb.last().unwrap()]);
        let (mut ra, mut rb) = (Random::new(0), Random::new(0));
        let (do_a, do_b) = (ta.len() <= N, tb.len() <= N);
        let mut feeds = Vec::new();
        if do_a {
            feeds.push(Feed {
                session: &mut a,
                tokens: &la,
                sampling: &sampling,
                random: &mut ra,
            });
        }
        if do_b {
            feeds.push(Feed {
                session: &mut b,
                tokens: &lb,
                sampling: &sampling,
                random: &mut rb,
            });
        }
        let mut out = model.step(&mut feeds).into_iter();
        drop(feeds);
        if do_a {
            ta.extend(out.next().unwrap()?);
        }
        if do_b {
            tb.extend(out.next().unwrap()?);
        }
    }
    assert_eq!((&ta, &model.digest(&a)?), (&want_a.1, &want_a.2), "a");
    assert_eq!((&tb, &model.digest(&b)?), (&want_b.1, &want_b.2), "b");
    println!("TWO SESSIONS OK");
    model.close(a);
    model.close(b);
    drop(model.detach_front());
    Ok(())
}
