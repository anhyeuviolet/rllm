//! Prompts with images on the made-up model of the real shape: the vectors of an image in place of
//! the embedding, across chunks and with two images, and the kept prefixes, which must never give
//! the start of one image to another of the same grid.
use super::{draft::state, *};
use crate::{
    engine::{Engine, Event, Job, RequestFlags, Taken},
    prefix::BLOCK,
    prompt_image::{IMAGE_VECTOR_WIDTH, PromptImage},
};
use std::{cell::RefCell, rc::Rc};

const IMAGE_PAD: u32 = 248_056;
/// Tokens drawn after each prompt.
const COUNT: usize = 24;

pub(super) fn tokens(seed: u64, len: usize) -> Vec<u32> {
    (0..len as u64)
        .map(|i| ((i * i * 7919 + seed * 104_729 + i * seed) % 200_000) as u32)
        .collect()
}

/// The embedding rows of `ids`, as the model has them.
pub(super) fn rows_of(model: &Model<'_>, ids: &[u32]) -> Result<Vec<u16>> {
    const W: usize = IMAGE_VECTOR_WIDTH;
    let mut out = Vec::with_capacity(ids.len() * W);
    for &id in ids {
        let at = id as usize * W;
        out.extend(model.stream.clone_dtoh(&model.embed.slice(at..at + W))?);
    }
    Ok(out)
}

/// An image of `rows` x `cols` tokens at `start` of `prompt`, whose tokens become `<|image_pad|>`.
/// Its vectors are the embedding rows of other tokens, so of the size of those the model knows.
pub(super) fn picture(
    model: &Model<'_>,
    prompt: &mut [u32],
    start: usize,
    (rows, cols): (u32, u32),
    seed: u8,
) -> Result<PromptImage> {
    let n = rows as usize * cols as usize;
    let ids: Vec<u32> = (0..n as u32)
        .map(|k| (k * 7 + u32::from(seed) * 1009 + 3) % 200_000)
        .collect();
    if start > 0 {
        prompt[start - 1] = 248_053;
    }
    prompt[start..start + n].fill(IMAGE_PAD);
    if start + n < prompt.len() {
        prompt[start + n] = 248_054;
    }
    Ok(PromptImage {
        start,
        rows,
        cols,
        id: [seed; 32],
        vectors: rows_of(model, &ids)?.into(),
    })
}

/// The digest after the prompt, the tokens drawn, and the digest after them.
#[derive(Debug, Clone, PartialEq)]
struct Answer {
    read: String,
    tokens: Vec<u32>,
    decoded: String,
}

/// Reads what is left of the prompt of `session` and draws [`COUNT`] tokens, one a step.
fn finish(model: &mut Model<'_>, mut session: Session, prompt: &[u32]) -> Result<Answer> {
    let (sampling, mut random) = (Sampling::default(), Random::new(3));
    let rest = &prompt[session.len()..];
    let mut tokens = vec![model.prefill_and_draw(rest, &mut session, &sampling, &mut random)?];
    let read = model.digest(&session)?;
    while tokens.len() < COUNT {
        let feed = Feed {
            session: &mut session,
            tokens: &tokens[tokens.len() - 1..],
            sampling: &sampling,
            random: &mut random,
        };
        let next = model.step(&mut [feed]).remove(0)?;
        tokens.extend(next);
    }
    let decoded = model.digest(&session)?;
    model.close(session);
    Ok(Answer {
        read,
        tokens,
        decoded,
    })
}

/// Without kept prefixes.
fn plain(model: &mut Model<'_>, prompt: &[u32], images: &[PromptImage]) -> Result<Answer> {
    let mut session = model.session(prompt.len() + COUNT)?;
    session.set_images(images.to_vec())?;
    finish(model, session, prompt)
}

/// Through the kept prefixes, and the tokens that came from there.
fn kept(model: &mut Model<'_>, prompt: &[u32], images: &[PromptImage]) -> Result<(usize, Answer)> {
    let capacity = prompt.len() + COUNT;
    let opened = model.open_prompt_images(prompt, None, capacity, true, images.to_vec())?;
    let cached = opened.cached;
    let answer = finish(model, opened.session, prompt)?;
    model.settle_prefixes();
    Ok((cached, answer))
}

/// 1 x 1 images whose vectors are the embedding rows of the tokens they stand for are no images
/// at all: their positions are the indices, and they read what the text reads, bit for bit, on
/// every way a prompt reads: alone up to a chunk, staged across chunks, after a restore, and for
/// the MTP layer behind the model.
#[test]
#[ignore = "requires CUDA with 10 GB free, and NVRTC"]
fn gpu_images_of_the_rows_of_their_tokens_read_as_the_text() -> Result<()> {
    Fixture::new()?.with(1, 3 * BLOCK, 3 * BLOCK, |model| {
        let text = |len| tokens(5, len);
        // Images over the first token, on both sides of the end of a chunk, and over the last.
        let as_images = |model: &Model<'_>, prompt: &[u32], at: &[usize]| -> Result<Vec<_>> {
            let image = |&start: &usize| -> Result<PromptImage> {
                Ok(PromptImage {
                    start,
                    rows: 1,
                    cols: 1,
                    id: [start as u8; 32],
                    vectors: rows_of(model, &prompt[start..=start])?.into(),
                })
            };
            at.iter().map(image).collect()
        };
        let cases: [(usize, &[usize]); 3] = [
            (300, &[0, 1, 2, 77, 150, 298]),
            (
                2 * BLOCK + 100,
                &[5, 2046, 2047, 2048, 2049, 4095, 4096, 4100],
            ),
            (BLOCK, &[2047]),
        ];
        for (len, at) in cases {
            let prompt = text(len);
            let images = as_images(model, &prompt, at)?;
            let want = plain(model, &prompt, &[])?;
            assert_eq!(plain(model, &prompt, &images)?, want, "{len} tokens");
        }
        // Kept and restored: the image keys are other keys, and what they find reads the same.
        model.keep_prefixes(None)?;
        let prompt = text(2 * BLOCK + 100);
        let images = as_images(model, &prompt, &[100, 2047, 2048, 3000])?;
        let want = plain(model, &prompt, &[])?;
        assert_eq!(kept(model, &prompt, &images)?, (0, want.clone()));
        assert_eq!(kept(model, &prompt, &images)?, (2 * BLOCK, want.clone()));
        assert_eq!(kept(model, &prompt, &[])?, (0, want.clone()));
        // Another image in the second block: the first block is the same, but nothing was kept
        // at its end.
        let other = as_images(model, &prompt, &[100, 2047, 2048, 3001])?;
        assert_eq!(kept(model, &prompt, &other)?, (0, want.clone()));
        assert_eq!(kept(model, &prompt, &other)?, (2 * BLOCK, want));
        // A last token that is of an image reads with the layers of a prompt, not with a step.
        let prompt = text(BLOCK + 1);
        let images = as_images(model, &prompt, &[BLOCK])?;
        let once = plain(model, &prompt, &images)?;
        assert_eq!(plain(model, &prompt, &images)?, once);
        Ok(())
    })
}

/// The tables that the prompt read stages and that a step fills turn by the positions of the
/// session, not by the indices: an image across the end of the first chunk, and the step after
/// the prompt, which lags behind its index.
#[test]
#[ignore = "requires CUDA with 10 GB free, and NVRTC"]
fn gpu_the_tables_of_a_session_with_images_turn_by_its_positions() -> Result<()> {
    const LEN: usize = 2 * BLOCK + 300;
    Fixture::new()?.with(1, LEN + COUNT, LEN + COUNT, |model| {
        let mut prompt = tokens(10, LEN);
        let images = vec![
            picture(model, &mut prompt, 1900, (16, 22), 1)?,
            picture(model, &mut prompt, 2400, (3, 5), 2)?,
        ];
        let positions = |from, n| crate::prompt_image::positions(&images, from, n);
        let theta = model.attention.theta;
        let bytes = |at: &[[usize; 3]]| -> Vec<u8> {
            let (cos, sin) = crate::attention::rotary_at(at, theta);
            [cos, sin]
                .concat()
                .iter()
                .flat_map(|w| w.to_ne_bytes())
                .collect()
        };
        // The rows that the embedding leaves of the chunks around the end of the first, in all four
        // streams of each token: those of the images where they are, those of the ids elsewhere.
        const W: usize = IMAGE_VECTOR_WIDTH;
        for (from, n) in [(1800, 248), (2048, 400), (2250, 3), (0, 2048)] {
            let _guard = model.workspace.enter();
            let ids: Vec<i64> = prompt[from..from + n]
                .iter()
                .flat_map(|&id| [i64::from(id); 4])
                .collect();
            let mut x = model.text.embedding(&model.embed, &ids, W)?;
            model.put_images(&images, from, n, &mut x)?;
            let got = model.stream.clone_dtoh(&*x)?;
            let text = rows_of(model, &prompt[from..from + n])?;
            for t in 0..n {
                let image = images.iter().find_map(|image| image.row(from + t));
                let want = image.unwrap_or(&text[t * W..(t + 1) * W]);
                for stream in 0..4 {
                    let row = &got[(4 * t + stream) * W..(4 * t + stream + 1) * W];
                    assert_eq!(row, want, "token {} stream {stream}", from + t);
                }
            }
        }
        let mut session = model.session(LEN + COUNT)?;
        session.set_images(images.clone())?;
        let (sampling, mut random) = (Sampling::default(), Random::new(3));
        let read = model.read(&prompt, &mut session, &sampling, &mut random)?;
        assert_eq!(read, Progress::Read(BLOCK));
        // The second chunk is staged: its tables are those of its positions.
        let accel = model.accel.as_ref().expect("resident");
        let staged = accel.staged.of(session.serial).expect("the next chunk");
        assert_eq!(staged.tokens, BLOCK);
        let rope = &accel.stage_pinned[staged.slot].as_slice()[STAGE_IDS_BYTES..][..BLOCK * 256];
        let want = bytes(&positions(BLOCK, BLOCK));
        assert_eq!(rope, &want[..]);
        assert_ne!(
            want,
            bytes(&crate::prompt_image::positions(&[], BLOCK, BLOCK))
        );
        let mut rest = &prompt[BLOCK..];
        let first = loop {
            match model.read(rest, &mut session, &sampling, &mut random)? {
                Progress::Read(n) => rest = &rest[n..],
                Progress::Drawn(id) => break id,
            }
        };
        // 352 - 22 + 15 - 5 tokens behind its index.
        let at = positions(LEN, 1)[0];
        assert_eq!(at, [LEN - 340; 3]);
        let mut words = vec![0u64; STEP_BYTES / 8];
        // SAFETY: plain integers of the same total size.
        let step =
            unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), STEP_BYTES) };
        let input = StepInput::new(step);
        let mut feed = Feed {
            session: &mut session,
            tokens: &[first],
            sampling: &sampling,
            random: &mut random,
        };
        model.fill(input, 0, 0, &mut feed)?;
        assert_eq!(input.past[0], LEN as i32);
        let (cos, sin) = model.attention.rotary_step_at(at);
        assert_eq!((&input.cos[0][..], &input.sin[0][..]), (&cos[..], &sin[..]));
        assert_ne!(cos, model.attention.rotary_step(LEN).0);
        model.close(session);
        Ok(())
    })
}

/// The same for the MTP layer: what it read behind the model of a prompt of such images is what
/// it read of the text.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_the_mtp_layer_reads_images_of_the_rows_of_their_tokens_as_the_text() -> Result<()> {
    const LEN: usize = 2 * BLOCK + 100;
    Fixture::new()?.with(1, LEN + COUNT, LEN + COUNT, |model| {
        let mtp = testing::mtp(model, LEN + COUNT, 1, &BF16)?;
        model.attach_mtp(mtp)?;
        let prompt = tokens(6, LEN);
        let read = |model: &mut Model<'_>, images: Vec<PromptImage>| -> Result<_> {
            let mut session = model.session(LEN + COUNT)?;
            assert!(session.drafts());
            session.set_images(images)?;
            let (sampling, mut random) = (Sampling::default(), Random::new(3));
            let first = model.prefill_and_draw(&prompt, &mut session, &sampling, &mut random)?;
            let drafter = session.drafter.as_ref().expect("a drafter");
            let seen = (first, model.digest(&session)?, state(model, drafter)?);
            model.close(session);
            Ok(seen)
        };
        let want = read(model, Vec::new())?;
        let images = [3, 2047, 2048, 4000].map(|start| PromptImage {
            start,
            rows: 1,
            cols: 1,
            id: [1; 32],
            vectors: rows_of(model, &prompt[start..=start]).expect("rows").into(),
        });
        assert_eq!(read(model, images.to_vec())?, want);
        Ok(())
    })
}

/// Rounds with drafts after a prompt whose positions lag behind its indices: the window of the
/// model turns by (T, H, W) and the MTP layer by the index, and the answer is that of plain steps,
/// token for token, with the same digest at the end. The made-up layer never guesses right, so
/// some of its guesses are put right, as in `drafting`, for the window to take rows past its first.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_rounds_with_drafts_after_images_answer_as_plain_steps() -> Result<()> {
    use crate::model::drafting::DraftFeed;
    const LEN: usize = 2 * BLOCK + 300;
    const ROUNDS: usize = 16;
    const ROOM: usize = LEN + 4 * ROUNDS + 2;
    const WARM: Sampling = Sampling {
        temperature: 1.0,
        min_p: 0.05,
        top_k: 20,
        top_p: 0.95,
    };
    Fixture::new()?.with(1, ROOM, ROOM, |model| {
        let mtp = testing::mtp(model, ROOM, 1, &BF16)?;
        model.attach_mtp(mtp)?;
        let mut prompt = tokens(11, LEN);
        let images = vec![
            picture(model, &mut prompt, 1900, (16, 22), 1)?,
            picture(model, &mut prompt, 2400, (3, 5), 2)?,
        ];
        // The depth of each round, and how many of its drafts are made right.
        let pace = |i: usize| ([3, 2, 3, 0, 1, 3][i % 6], [3, 0, 1, 2, 3][i % 5]);
        let count = 1
            + (0..ROUNDS)
                .map(|i| pace(i).1.min(pace(i).0) + 1)
                .sum::<usize>();
        // Plain steps, in a session without the layer.
        let mut random = Random::new(3);
        let mut session = model.session_for(ROOM, false)?;
        session.set_images(images.clone())?;
        let first = model.prefill_and_draw(&prompt, &mut session, &WARM, &mut random)?;
        let read = model.digest(&session)?;
        let mut known = vec![first];
        while known.len() < count {
            let feed = Feed {
                session: &mut session,
                tokens: &known[known.len() - 1..],
                sampling: &WARM,
                random: &mut random,
            };
            known.extend(model.step(&mut [feed]).remove(0)?);
        }
        let end = model.digest(&session)?;
        model.close(session);

        let mut random = Random::new(3);
        let mut session = model.session(ROOM)?;
        assert!(session.drafts());
        session.set_images(images)?;
        let first = model.prefill_and_draw(&prompt, &mut session, &WARM, &mut random)?;
        assert_eq!(
            model.digest(&session)?,
            read,
            "the layer changed the reading"
        );
        let mut answer = vec![first];
        let mut taken = 0;
        for i in 0..ROUNDS {
            let (depth, hits) = pace(i);
            let right = known[answer.len()..].to_vec();
            model.mtp.as_mut().expect("attached").swap = Some(Box::new(move |_, drafts| {
                for (k, draft) in drafts.iter_mut().enumerate() {
                    let known = right.get(k).copied().unwrap_or(0);
                    *draft = (known + u32::from(k >= hits)) % VOCAB as u32;
                }
            }));
            let feed = DraftFeed {
                session: &mut session,
                token: *answer.last().expect("a first token"),
                depth,
                most: 99,
                end: &[],
                sampling: &WARM,
                random: &mut random,
            };
            let drawn = model.step_drafting(&mut [feed]).remove(0)?;
            model.mtp.as_mut().expect("attached").swap = None;
            assert!(drawn.fault.is_none(), "{:?}", drawn.fault);
            assert_eq!(drawn.drafted, depth);
            assert_eq!(drawn.tokens.len(), hits.min(depth) + 1, "round {i}");
            taken += drawn.tokens.len() - 1;
            answer.extend(drawn.tokens);
        }
        assert!(taken > ROUNDS, "{taken} drafts taken");
        assert!(session.drafts(), "the layer failed");
        assert_eq!((&answer, &model.digest(&session)?), (&known, &end));
        model.close(session);
        Ok(())
    })
}

/// Kept prefixes and images: one image across the end of a chunk, and two images of which the
/// second lies across it. With the kept prefixes on, each prompt reads as with them off, bit for
/// bit; another image of the same grid and the same tokens finds nothing of the first, and answers
/// as itself.
#[test]
#[ignore = "requires CUDA with 10 GB free, and NVRTC"]
fn gpu_images_read_the_same_with_kept_prefixes_and_never_another_image() -> Result<()> {
    const LEN: usize = 2 * BLOCK + 300;
    Fixture::new()?.with(1, LEN + COUNT, 2 * (LEN + COUNT), |model| {
        // As `over_a_chunk` of `vision.py`: 16 x 22 tokens from 1,900 on.
        let mut prompt = tokens(7, LEN);
        let a = picture(model, &mut prompt, 1900, (16, 22), 1)?;
        let mut same_tokens = prompt.clone();
        let b = picture(model, &mut same_tokens, 1900, (16, 22), 2)?;
        assert_eq!(prompt, same_tokens);
        // As `two`: 8 x 8 from 10 on, then 34 x 60 from 90 on, which ends at 2,130.
        let mut two_prompt = tokens(8, LEN);
        let two = vec![
            picture(model, &mut two_prompt, 10, (8, 8), 3)?,
            picture(model, &mut two_prompt, 90, (34, 60), 4)?,
        ];
        let text = plain(model, &prompt, &[])?;
        let want_a = plain(model, &prompt, std::slice::from_ref(&a))?;
        let want_b = plain(model, &prompt, std::slice::from_ref(&b))?;
        let want_two = plain(model, &two_prompt, &two)?;
        // The vectors are read: other vectors, other answers.
        assert_ne!(want_a.read, text.read);
        assert_ne!(want_a.read, want_b.read);
        model.keep_prefixes(None)?;
        assert_eq!(
            kept(model, &prompt, std::slice::from_ref(&a))?,
            (0, want_a.clone())
        );
        assert_eq!(
            kept(model, &prompt, std::slice::from_ref(&a))?,
            (2 * BLOCK, want_a.clone())
        );
        // Same tokens, same grid, another image: nothing found, its own answer, and then its own
        // prefix to find. The text alone finds none of them.
        assert_eq!(
            kept(model, &prompt, std::slice::from_ref(&b))?,
            (0, want_b.clone())
        );
        assert_eq!(
            kept(model, &prompt, std::slice::from_ref(&b))?,
            (2 * BLOCK, want_b.clone())
        );
        assert_eq!(
            kept(model, &prompt, std::slice::from_ref(&a))?,
            (2 * BLOCK, want_a)
        );
        assert_eq!(kept(model, &prompt, &[])?, (0, text));
        assert_eq!(kept(model, &two_prompt, &two)?, (0, want_two.clone()));
        assert_eq!(kept(model, &two_prompt, &two)?, (2 * BLOCK, want_two));
        Ok(())
    })
}

/// Through the engine: images go with their request to the model in its flags, as the server
/// sends them, with and without the kept prefixes, with and without drafts, and the answer is that
/// of a session read without the engine. The same prompt without its images answers otherwise.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_the_engine_reads_prompts_with_images() -> Result<()> {
    const LEN: usize = BLOCK + 500;
    Fixture::new()?.with(2, LEN + COUNT, 2 * (LEN + COUNT), |model| {
        let mut prompt = tokens(9, LEN);
        let images = vec![
            picture(model, &mut prompt, 20, (4, 6), 5)?,
            picture(model, &mut prompt, 2000, (8, 10), 6)?,
        ];
        let want = plain(model, &prompt, &images)?.tokens;
        assert_ne!(plain(model, &prompt, &[])?.tokens, want);
        let mtp = testing::mtp(model, LEN + COUNT, 2, &BF16)?;
        model.attach_mtp(mtp)?;
        model.keep_prefixes(None)?;
        let mut engine = Engine::new(&mut *model, 4);
        let logs: Vec<Rc<RefCell<Vec<u32>>>> = (0..4).map(|_| Rc::default()).collect();
        for (i, log) in logs.iter().enumerate() {
            let to = log.clone();
            let job = Job {
                prompt: prompt.clone(),
                shared: None,
                max_tokens: COUNT,
                end: Vec::new(),
                sampling: Sampling::default(),
                seed: 3,
                on_token: Box::new(move |slice| {
                    to.borrow_mut().extend_from_slice(slice);
                    Ok(Taken {
                        used: slice.len(),
                        finish: None,
                    })
                }),
            };
            let flags = RequestFlags {
                no_prefix: i == 1,
                no_drafts: i % 2 == 0,
                images: images.clone(),
                ..RequestFlags::default()
            };
            engine.submit_with(job, flags).expect("taken");
        }
        let mut failed = Vec::new();
        while !engine.idle() {
            for event in engine.step() {
                if let Event::Failed { id, error } = event {
                    failed.push((id, error.to_string()));
                }
            }
        }
        assert_eq!(failed, []);
        for log in &logs {
            assert_eq!(*log.borrow(), want);
        }
        Ok(())
    })
}
