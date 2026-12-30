//! The MTP layer of a prompt with images reads the text embedding of `<|image_pad|>` and turns by
//! the index, as that of vLLM (the default), or, behind the switch
//! [`Model::let_drafts_see_images`], the vectors of the images and the positions (T, H, W) of the
//! model. Either way the answer is that of plain steps, bit for bit: the switch changes drafts
//! only. The made-up layer guesses at random, so how many of its drafts are right says nothing of
//! the real one.
use super::{
    draft::{assert_same, follow, read_prompt, state},
    images::{picture, rows_of, tokens},
    *,
};
use crate::{model::drafting::DraftFeed, prefix::BLOCK, prompt_image::PromptImage};

const LEN: usize = 2 * BLOCK + 300;
const ROUNDS: usize = 16;
const ROOM: usize = LEN + 4 * ROUNDS + 2;
const WARM: Sampling = Sampling {
    temperature: 1.0,
    min_p: 0.05,
    top_k: 20,
    top_p: 0.95,
};

/// The depth of each round, and how many of its drafts are made right.
fn pace(i: usize) -> (usize, usize) {
    ([3, 2, 3, 0, 1, 3][i % 6], [3, 0, 1, 2, 3][i % 5])
}

/// The tokens of plain steps after `prompt`, in a session without the layer, and the digests after
/// the prompt and at the end.
fn plain(
    model: &mut Model<'_>,
    prompt: &[u32],
    images: &[PromptImage],
    count: usize,
) -> Result<(Vec<u32>, String, String)> {
    let mut random = Random::new(3);
    let mut session = model.session_for(ROOM, false)?;
    session.set_images(images.to_vec())?;
    let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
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
    Ok((known, read, end))
}

/// What a session with the layer gave: the answer, the digests after the prompt and at the end,
/// what the layer read of the prompt, and how many drafts were taken.
struct Rounds {
    answer: Vec<u32>,
    read: String,
    end: String,
    drafter: Vec<(&'static str, Vec<u8>)>,
    taken: usize,
}

/// Rounds with drafts, some of which are made right from `known`, as in `drafting`, for the window
/// to take rows past its first.
fn rounds(
    model: &mut Model<'_>,
    prompt: &[u32],
    images: &[PromptImage],
    known: &[u32],
) -> Result<Rounds> {
    let mut random = Random::new(3);
    let mut session = model.session(ROOM)?;
    assert!(session.drafts());
    session.set_images(images.to_vec())?;
    let first = model.prefill_and_draw(prompt, &mut session, &WARM, &mut random)?;
    let read = model.digest(&session)?;
    let drafter = state(model, session.drafter.as_ref().expect("a drafter"))?;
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
    assert!(session.drafts(), "the layer failed");
    let end = model.digest(&session)?;
    model.close(session);
    Ok(Rounds {
        answer,
        read,
        end,
        drafter,
        taken,
    })
}

/// What the layer read behind the model of `prompt`.
fn drafter_after(
    model: &mut Model<'_>,
    prompt: &[u32],
    images: &[PromptImage],
) -> Result<Vec<(&'static str, Vec<u8>)>> {
    let mut session = model.session(prompt.len() + 1)?;
    assert!(session.drafts());
    session.set_images(images.to_vec())?;
    let (sampling, mut random) = (Sampling::default(), Random::new(3));
    model.prefill_and_draw(prompt, &mut session, &sampling, &mut random)?;
    let seen = state(model, session.drafter.as_ref().expect("a drafter"))?;
    model.close(session);
    Ok(seen)
}

/// Both choices answer as plain steps, token for token, with the same digests, after a prompt of
/// two images whose positions lag behind the indices. The layer that sees the images read other
/// keys and values than the one that does not; a prompt of text, or of 1 x 1 images whose vectors
/// are the rows of their own tokens (no images at all), it reads the same either way, which also
/// says that the vectors go to the rows of the tokens they stand for, not one before or after.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_drafts_that_see_images_or_not_answer_as_plain_steps() -> Result<()> {
    Fixture::new()?.with(1, ROOM, ROOM, |model| {
        let mtp = testing::mtp(model, ROOM, 1, &BF16)?;
        model.attach_mtp(mtp)?;
        assert!(!model.mtp().expect("attached").drafts_see_images());
        let mut prompt = tokens(11, LEN);
        let images = vec![
            picture(model, &mut prompt, 1900, (16, 22), 1)?,
            picture(model, &mut prompt, 2400, (3, 5), 2)?,
        ];
        let count = 1
            + (0..ROUNDS)
                .map(|i| pace(i).1.min(pace(i).0) + 1)
                .sum::<usize>();
        let (known, read, end) = plain(model, &prompt, &images, count)?;
        let mut drafters = Vec::new();
        for sees in [false, true] {
            model.let_drafts_see_images(sees)?;
            let got = rounds(model, &prompt, &images, &known)?;
            assert_eq!(
                got.read, read,
                "the layer changed the reading (sees {sees})"
            );
            assert!(
                got.taken > ROUNDS,
                "{} drafts taken (sees {sees})",
                got.taken
            );
            assert_eq!((&got.answer, &got.end), (&known, &end), "sees {sees}");
            println!(
                "SEES IMAGES {sees}: {} tokens as plain steps, {} drafts taken",
                known.len(),
                got.taken
            );
            drafters.push(got.drafter);
        }
        assert_ne!(
            drafters[0], drafters[1],
            "the switch changed nothing that the layer read"
        );

        let text = tokens(12, LEN);
        let alike = [3, 2047, 2048, 4000].map(|start| PromptImage {
            start,
            rows: 1,
            cols: 1,
            id: [1; 32],
            vectors: rows_of(model, &text[start..=start]).expect("rows").into(),
        });
        let mut seen = Vec::new();
        for sees in [false, true] {
            model.let_drafts_see_images(sees)?;
            seen.push(drafter_after(model, &text, &[])?);
            seen.push(drafter_after(model, &text, &alike)?);
        }
        model.let_drafts_see_images(false)?;
        for (i, other) in seen.iter().enumerate().skip(1) {
            assert!(*other == seen[0], "read {i} of the text differs");
        }
        println!("SEES IMAGES: text and images of their own rows read the same either way");
        Ok(())
    })
}

/// How many drafts are right with each choice, greedy, after prompts with images: printed, not
/// judged. The made-up layer guesses at random, so these numbers mean nothing; on the reference
/// machine with the real checkpoint, see `rllm-mtp-images`. The answers are the same either way.
#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_the_share_of_right_drafts_with_images_seen_or_not() -> Result<()> {
    const STEPS: usize = 48;
    Fixture::new()?.with(1, ROOM, ROOM, |model| {
        let mtp = testing::mtp(model, ROOM, 1, &BF16)?;
        model.attach_mtp(mtp)?;
        let mut prompt = tokens(13, LEN);
        let images = vec![
            picture(model, &mut prompt, 1900, (16, 22), 1)?,
            picture(model, &mut prompt, 2400, (3, 5), 2)?,
        ];
        let greedy = Sampling::default();
        let mut answers = Vec::new();
        for sees in [false, true] {
            model.let_drafts_see_images(sees)?;
            let mut random = Random::new(3);
            let mut session = model.session(ROOM)?;
            session.set_images(images.clone())?;
            let mut answer =
                vec![model.prefill_and_draw(&prompt, &mut session, &greedy, &mut random)?];
            let (mut drafted, mut right) = (0, 0);
            while answer.len() < STEPS {
                let feed = DraftFeed {
                    session: &mut session,
                    token: *answer.last().expect("a first token"),
                    depth: 3,
                    most: STEPS - answer.len(),
                    end: &[],
                    sampling: &greedy,
                    random: &mut random,
                };
                let drawn = model.step_drafting(&mut [feed]).remove(0)?;
                assert!(drawn.fault.is_none(), "{:?}", drawn.fault);
                drafted += drawn.drafted;
                right += drawn.tokens.len() - 1;
                answer.extend(drawn.tokens);
            }
            model.close(session);
            let share = right as f64 / drafted.max(1) as f64;
            println!(
                "RIGHT DRAFTS sees_images={sees} drafted={drafted} right={right} share={share:.3} \
                 (the made-up model: these numbers mean nothing)"
            );
            answers.push(answer);
        }
        model.let_drafts_see_images(false)?;
        assert_eq!(answers[0], answers[1]);
        Ok(())
    })
}

/// What the layer reads behind the model of a prompt with images is what its kernels read one by
/// one from the same hidden rows ([`Mtp::read_step`], which turns by [`MtpSession::positions`] and
/// takes the vectors in [`Mtp::fuse`]), with either choice. With the images seen the follower turns
/// by the tables of the model, so this holds them to the positions (T, H, W) of the layer, and the
/// rows of vectors to the tokens they stand for, across 2,048 and after an image whose positions lag.
#[test]
#[ignore = "requires CUDA with 10 GB free and NVRTC"]
fn gpu_the_layer_that_sees_images_or_not_follows_a_prompt_as_its_kernels_read_it() -> Result<()> {
    const CAPACITY: usize = LEN + 8;
    Fixture::new()?.with_kv(&FP8, 1, CAPACITY, CAPACITY, |model| {
        // The follower and the reader by kernels side by side.
        let mut mtp = testing::mtp(model, CAPACITY, 2, &FP8)?;
        let mut prompt = tokens(14, LEN);
        let images = vec![
            picture(model, &mut prompt, 1900, (16, 22), 1)?,
            picture(model, &mut prompt, 2400, (3, 5), 2)?,
            picture(model, &mut prompt, 4100, (6, 8), 3)?,
        ];
        let sampling = Sampling::default();
        let mut read = Vec::new();
        for sees in [false, true] {
            mtp.let_drafts_see_images(sees);
            let mut random = Random::new(3);
            let mut session = model.session(CAPACITY)?;
            session.set_images(images.clone())?;
            let mut drafter = mtp.session(model, CAPACITY)?;
            mtp.log = Some(Vec::new());
            let both = (&mut session, &mut drafter);
            follow(&mut mtp, model, both, &prompt, &sampling, &mut random)?;
            let hidden = mtp.log.take().expect("logged");
            assert!(!drafter.is_broken(), "the layer failed (sees {sees})");
            assert_eq!(drafter.images.len(), if sees { 3 } else { 0 });
            mtp.catch_up(model, &mut [&mut drafter], 0)?;
            let mut slow = mtp.session(model, CAPACITY)?;
            slow.images = drafter.images.clone();
            read_prompt(&mut mtp, model, &mut slow, &prompt, &hidden)?;
            assert_same(model, &drafter, &slow, &format!("sees {sees}"))?;
            read.push(state(model, &drafter)?);
            drop((slow, drafter));
            model.close(session);
            println!("SEES IMAGES {sees}: followed as the kernels read it");
        }
        mtp.let_drafts_see_images(false);
        assert!(
            read[0] != read[1],
            "the switch changed nothing that the layer read"
        );
        Ok(())
    })
}
