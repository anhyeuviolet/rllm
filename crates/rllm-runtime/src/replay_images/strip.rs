//! Two checks on a whole model, by the names in their lines. `strip`: a prompt with images read
//! through the strip on the second card leaves the session that a read on one card leaves. `store`:
//! the kept prefixes never give the start of one image to another of the same grid. Both by the
//! digest of the session (every recurrent state, every key and value, the n-gram history), the
//! logits of the first token, the tokens drawn after it and the digest after those.
//!
//! The prompts of the image reference are of no use here: two are shorter than a chunk and one has
//! 2,300 tokens, and a prompt of two chunks or less never goes through the strip. So these are cut
//! from a long text, with the vectors that the encoder of the reference gave a real image.
//!
//! A check gives OK or MISSED only when its case happened: every chunk went through the strip
//! with the positions and the rows of its images, the images changed the state, the store held the
//! first image. Otherwise it is NOT JUDGED. And every check sees a mistake put in on purpose in the
//! same run, or it is MISSED: a comparison that cannot fail says nothing.
use super::{IMAGE_VECTOR_WIDTH, Mistake};
use crate::{
    Result, RuntimeError,
    model::{Feed, Model, PREFILL_CHUNK, Progress, Session},
    prompt_image::{PromptImage, check_images},
};
use rllm_checkpoint::safetensors::SavedTensors;
use rllm_text::sampler::{Random, Sampling};
use sha2::{Digest, Sha256};
use std::{path::Path, time::Instant};

const CH: usize = PREFILL_CHUNK;
const W: usize = IMAGE_VECTOR_WIDTH;
/// As `image_prompts.py` has them: what stands around an image and in its place.
const IMAGE_PAD: u32 = 248_056;
const VISION_START: u32 = 248_053;
const VISION_END: u32 = 248_054;
/// Tokens drawn after the first one.
pub const STEPS: usize = 8;
/// The image of the card whose vectors are used: the one that is not square.
const IMAGE: &str = "text";
/// Rows between the first vector of one picture and that of the next.
const APART: usize = 101;

/// Where an image starts, its rows and columns of tokens, and which picture it is.
type Place = (usize, (u32, u32), usize);

/// A prompt with images.
#[derive(Debug, Clone)]
pub struct Case {
    pub name: String,
    pub ids: Vec<u32>,
    pub images: Vec<PromptImage>,
}

impl Case {
    fn chunks(&self) -> usize {
        self.ids.len().div_ceil(CH)
    }
    fn image_tokens(&self) -> usize {
        self.images.iter().map(PromptImage::tokens).sum()
    }
    /// The same tokens and grids with other pictures.
    fn other(&self, vectors: &[u16]) -> Vec<PromptImage> {
        let other = |(nth, image): (usize, &PromptImage)| {
            let grid = (image.rows, image.cols);
            picture(vectors, image.start, grid, nth + self.images.len() + 1)
        };
        self.images.iter().enumerate().map(other).collect()
    }
}

/// The picture `which` of `rows` x `cols` tokens: rows of `vectors` one after the other, from
/// another one on for each picture, around as often as it takes.
fn picture(vectors: &[u16], start: usize, (rows, cols): (u32, u32), which: usize) -> PromptImage {
    let (n, have) = (rows as usize * cols as usize, vectors.len() / W);
    let row = |i: usize| {
        let at = (which * APART + i) % have * W;
        &vectors[at..at + W]
    };
    let vectors: Vec<u16> = (0..n).flat_map(row).copied().collect();
    PromptImage {
        start,
        rows,
        cols,
        id: id_of(&vectors),
        vectors: vectors.into(),
    }
}

fn id_of(vectors: &[u16]) -> [u8; 32] {
    let bytes: Vec<u8> = vectors.iter().flat_map(|v| v.to_le_bytes()).collect();
    Sha256::digest(&bytes).into()
}

fn case(name: &str, text: &[u32], len: usize, vectors: &[u16], places: &[Place]) -> Result<Case> {
    let mut ids = text[..len].to_vec();
    let mut images = Vec::new();
    for &(start, grid, which) in places {
        let image = picture(vectors, start, grid, which);
        images.push(image);
    }
    check_images(&images, len).map_err(RuntimeError::Invalid)?;
    for image in &images {
        if let Some(before) = image.start.checked_sub(1) {
            ids[before] = VISION_START;
        }
        if let Some(after) = ids.get_mut(image.end()) {
            *after = VISION_END;
        }
        ids[image.start..image.end()].fill(IMAGE_PAD);
    }
    Ok(Case {
        name: name.into(),
        ids,
        images,
    })
}

/// The prompts of [`strip`], cut from `text`: an image at the start, one across the end of a chunk,
/// two of which the second fills most of a chunk, one that a chunk is full of, text whose positions
/// lag after an image. And, where `longest` tokens are enough, a prompt as an agent sends it: all of
/// `longest`, with the largest image and one of a screen.
pub fn strip_cases(text: &[u32], vectors: &[u16], longest: usize) -> Result<Vec<Case>> {
    let longest = longest.min(text.len());
    if longest < 4 * CH || vectors.len() < W || !vectors.len().is_multiple_of(W) {
        return Err(RuntimeError::Invalid(format!(
            "{longest} tokens of text and {} values of vectors are too few",
            vectors.len()
        )));
    }
    let short: [(&str, usize, &[Place]); 5] = [
        ("image_first", 3 * CH + 3, &[(1, (16, 22), 0)]),
        ("image_straddle", 3 * CH + 3, &[(1900, (16, 22), 0)]),
        (
            "image_two",
            3 * CH + 701,
            &[(10, (8, 8), 0), (90, (34, 60), 1)],
        ),
        ("image_only_chunk", 4 * CH, &[(2040, (48, 48), 0)]),
        ("text_after_image", 4 * CH, &[(100, (20, 30), 0)]),
    ];
    let mut cases = short
        .into_iter()
        .map(|(name, len, places)| case(name, text, len, vectors, places))
        .collect::<Result<Vec<_>>>()?;
    // The largest image takes 16,384 tokens, a screen of 1920 x 1080 takes 2,040.
    if longest >= 32 * CH {
        let places = [(longest / 8, (128, 128), 0), (longest * 5 / 8, (34, 60), 1)];
        cases.push(case("agent_long", text, longest, vectors, &places)?);
    }
    Ok(cases)
}

/// The prompts of [`store`]: the image after a block of text, one across the end of a block, and one
/// at the start. Blocks are of [`crate::prefix::BLOCK`] tokens, as chunks are.
pub fn store_cases(text: &[u32], vectors: &[u16]) -> Result<Vec<Case>> {
    let len = 3 * CH + 3;
    if text.len() < len || vectors.len() < W {
        return Err(RuntimeError::Invalid("too little text or vectors".into()));
    }
    let places: [(&str, Place); 3] = [
        ("after_a_block", (CH + 200, (16, 22), 0)),
        ("across_blocks", (CH - 100, (16, 22), 0)),
        ("at_the_start", (1, (16, 22), 0)),
    ];
    let of = |(name, place)| case(name, text, len, vectors, &[place]);
    places.into_iter().map(of).collect()
}

/// The vectors of the encoder for one image of the card of `vision.py make`.
pub fn card_vectors(card: &Path) -> Result<Vec<u16>> {
    let path = card.join(IMAGE).join("merger.safetensors");
    Ok(SavedTensors::open(&path)?.read_bf16("out")?.1)
}

/// What a read leaves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Answer {
    /// The digest after the prompt.
    pub read: String,
    /// SHA-256 of the logits that drew the first token.
    pub logits: [u8; 32],
    pub tokens: Vec<u32>,
    /// The digest after the tokens.
    pub decoded: String,
}

impl Answer {
    /// What differs from `want`.
    fn differs(&self, want: &Self) -> Vec<&'static str> {
        let parts = [
            ("the state after the prompt", self.read != want.read),
            ("the logits of the first token", self.logits != want.logits),
            ("the tokens", self.tokens != want.tokens),
            ("the state after the tokens", self.decoded != want.decoded),
        ];
        parts.into_iter().filter(|p| p.1).map(|p| p.0).collect()
    }
}

/// What a read left, and the way it went.
#[derive(Debug, Clone)]
pub struct Seen {
    pub answer: Answer,
    /// Chunks that went through the strip, and whether the rest was read on one card after a fault.
    pub piped: usize,
    pub fell_back: bool,
    /// Tokens that came from the kept prefixes.
    pub cached: usize,
    /// Chunks whose order carried positions, and rows of vectors in all orders, while probing.
    pub placed: usize,
    pub image_rows: usize,
    pub ms: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    Ok(String),
    Missed(String),
    /// The case did not happen.
    NotJudged(String),
}

/// `strip` for one case. `text`: the same tokens without images, on one card. `probed`: through the
/// strip once more, which counts what the orders carried.
pub fn judge_strip(case: &Case, text: &Seen, one: &Seen, strip: &Seen, probed: &Seen) -> Verdict {
    let (chunks, rows) = (case.chunks(), case.image_tokens());
    if one.piped != 0 || text.piped != 0 {
        return Verdict::NotJudged("a read on one card went through the strip".into());
    }
    for (name, read) in [("the read", strip), ("the probed read", probed)] {
        if read.piped != chunks || read.fell_back {
            return Verdict::NotJudged(format!(
                "{name} went through the strip for {} of {chunks} chunks, fell back: {}",
                read.piped, read.fell_back
            ));
        }
    }
    if (probed.placed, probed.image_rows) != (chunks, rows) {
        return Verdict::NotJudged(format!(
            "{} of {chunks} orders carried positions, and all of them {} of {rows} rows of vectors",
            probed.placed, probed.image_rows
        ));
    }
    if one.answer.read == text.answer.read {
        return Verdict::NotJudged("the images change nothing on one card".into());
    }
    if one.answer.tokens.len() != STEPS + 1 {
        return Verdict::NotJudged(format!("on one card, {}", one.answer.decoded));
    }
    for (name, read) in [
        ("through the strip", strip),
        ("through the strip, probed", probed),
    ] {
        let other = read.answer.differs(&one.answer);
        if !other.is_empty() {
            return Verdict::Missed(format!("{name}, other than one card: {}", other.join(", ")));
        }
    }
    Verdict::Ok(format!(
        "{} tokens, {chunks} chunks, {rows} of images: state {}, {} tokens drawn, the same through \
         the strip and on one card ({:.0} and {:.0} ms)",
        case.ids.len(),
        &one.answer.read[..12.min(one.answer.read.len())],
        one.answer.tokens.len(),
        strip.ms,
        one.ms
    ))
}

/// The reads of one case of [`store`]: `a` and `b` are two pictures of one grid in the same prompt.
#[derive(Debug, Clone)]
pub struct StoreReads {
    /// Without the store.
    pub alone_a: Seen,
    pub alone_b: Seen,
    /// With it, in this order.
    pub again_a: Seen,
    pub kept_b: Seen,
    pub again_b: Seen,
    pub last_a: Seen,
}

/// `store` for one case.
pub fn judge_store(case: &Case, reads: &StoreReads) -> Verdict {
    let first = case.images.first().map_or(0, |i| i.start);
    let end = case.images.first().map_or(0, PromptImage::end);
    // Whole blocks before the first image: all that `b` may have of `a`.
    let common = first / CH * CH;
    let (a, b) = (&reads.alone_a.answer, &reads.alone_b.answer);
    if a.read == b.read {
        return Verdict::NotJudged(
            "the two pictures leave the same state without the store".into(),
        );
    }
    if [a, b].iter().any(|x| x.tokens.len() != STEPS + 1) {
        return Verdict::NotJudged("without the store no whole answer could be drawn".into());
    }
    if reads.again_a.cached < end {
        return Verdict::NotJudged(format!(
            "the store gave {} tokens of the first picture sent again, not past its end at {end}",
            reads.again_a.cached
        ));
    }
    if reads.kept_b.cached > common {
        return Verdict::Missed(format!(
            "the store gave the second picture {} tokens of the first, which starts at {first}",
            reads.kept_b.cached
        ));
    }
    for (name, read, want, other) in [
        ("the first picture again", &reads.again_a, a, b),
        ("the second picture", &reads.kept_b, b, a),
        ("the second picture again", &reads.again_b, b, a),
        ("the first picture after the second", &reads.last_a, a, b),
    ] {
        let differs = read.answer.differs(want);
        if !differs.is_empty() {
            let whose = match read.answer.read == other.read {
                true => ": it is the state of the other picture",
                false => "",
            };
            let what = differs.join(", ");
            return Verdict::Missed(format!(
                "{name}, other than without the store: {what}{whose}"
            ));
        }
    }
    Verdict::Ok(format!(
        "{} tokens, a picture of {} at {first}: with the store the bits of without it; cached {} for \
         the first picture again, {} for the second, {} for the second again",
        case.ids.len(),
        case.image_tokens(),
        reads.again_a.cached,
        reads.kept_b.cached,
        reads.again_b.cached
    ))
}

/// The lines of a run.
#[derive(Debug, Default)]
pub struct Tally {
    pub ok: usize,
    pub missed: Vec<String>,
    pub not_judged: Vec<String>,
}

impl Tally {
    fn add(&mut self, id: &str, name: &str, verdict: Verdict) {
        match verdict {
            Verdict::Ok(what) => {
                self.ok += 1;
                println!("OK {id} {name}: {what}");
            }
            Verdict::Missed(what) => {
                println!("MISSED {id} {name}: {what}");
                self.missed.push(format!("{id} {name}: {what}"));
            }
            Verdict::NotJudged(what) => {
                println!("NOT JUDGED {id} {name}: {what}");
                self.not_judged.push(format!("{id} {name}: {what}"));
            }
        }
    }

    /// A mistake put in on purpose has to be MISSED by the check that judges the run. Where the case
    /// did not happen, nothing is known of the check either.
    fn planted(&mut self, id: &str, name: &str, verdict: Verdict) {
        let seen = match verdict {
            Verdict::Missed(what) => Verdict::Ok(format!("a mistake put in is seen: {what}")),
            Verdict::Ok(what) => Verdict::Missed(format!("a mistake put in is NOT seen: {what}")),
            not => not,
        };
        self.add(id, name, seen);
    }

    /// The end of a run: every line held and there were some.
    pub fn verdict(&self) -> Verdict {
        let (ok, missed, not) = (self.ok, self.missed.len(), self.not_judged.len());
        let what = format!("ok {ok}, missed {missed}, not judged {not}");
        match (ok, missed, not) {
            (_, 1.., _) => Verdict::Missed(what),
            (1.., 0, 0) => Verdict::Ok(what),
            _ => Verdict::NotJudged(what),
        }
    }
}

/// What [`Model::read`] and [`Model::step`] say when no token can be drawn from the logits. A state
/// that the strip left wrong can come to that: it is an answer to judge, not the end of the run.
const NO_DRAW: &str = "logits are empty or not finite";

/// `drawn`, or None for [`NO_DRAW`]. Any other error ends the run.
fn or_no_draw<T>(drawn: Result<T>) -> Result<Option<T>> {
    match drawn {
        Ok(drawn) => Ok(Some(drawn)),
        Err(RuntimeError::Invalid(why)) if why == NO_DRAW => Ok(None),
        Err(e) => Err(e),
    }
}

/// Reads what `session` has not of the prompt `ids` and draws [`STEPS`] tokens after the first, or as
/// many as can be drawn.
fn finish(model: &mut Model<'_>, mut session: Session, ids: &[u32]) -> Result<Seen> {
    let (sampling, mut random) = (Sampling::GREEDY, Random::new(0));
    let cached = session.len();
    model.keep_read_logits(true);
    let began = Instant::now();
    let mut rest = &ids[cached..];
    let mut token = loop {
        match or_no_draw(model.read(rest, &mut session, &sampling, &mut random))? {
            Some(Progress::Drawn(id)) => break Some(id),
            Some(Progress::Read(n)) => rest = &rest[n..],
            None => break None,
        }
    };
    model.synchronize()?;
    let ms = began.elapsed().as_secs_f64() * 1e3;
    let logits = match token {
        Some(_) => id_of(&model.read_logits()?),
        None => [0; 32],
    };
    model.keep_read_logits(false);
    let report = session.read_report().clone();
    let read = model.digest(&session)?;
    let mut tokens = Vec::new();
    while let Some(id) = token {
        tokens.push(id);
        if tokens.len() > STEPS {
            break;
        }
        let feed = Feed {
            session: &mut session,
            tokens: &[id],
            sampling: &sampling,
            random: &mut random,
        };
        token = or_no_draw(model.step(&mut [feed]).remove(0))?.map(|next| next[0]);
    }
    let decoded = match token {
        Some(_) => model.digest(&session)?,
        None => format!("no token could be drawn after {}", tokens.len()),
    };
    model.close(session);
    Ok(Seen {
        answer: Answer {
            read,
            logits,
            tokens,
            decoded,
        },
        piped: report.piped,
        fell_back: report.fell_back,
        cached,
        placed: report.chunks.iter().filter(|c| c.reader.positions).count(),
        image_rows: report.chunks.iter().map(|c| c.reader.image_rows).sum(),
        ms,
    })
}

/// A read that takes nothing from the kept prefixes and leaves nothing there.
fn alone(model: &mut Model<'_>, ids: &[u32], images: &[PromptImage]) -> Result<Seen> {
    let mut session = model.session_for(ids.len() + STEPS + 1, false)?;
    session.set_images(images.to_vec())?;
    finish(model, session, ids)
}

/// A read through the kept prefixes, as the service reads.
fn kept(model: &mut Model<'_>, ids: &[u32], images: &[PromptImage]) -> Result<Seen> {
    let room = ids.len() + STEPS + 1;
    let opened = model.open_prompt_images(ids, None, room, false, images.to_vec())?;
    let cached = opened.cached;
    // The session is empty until the first read brings back what is kept.
    let mut seen = finish(model, opened.session, ids)?;
    seen.cached = cached;
    model.settle_prefixes();
    Ok(seen)
}

fn through(model: &mut Model<'_>, on: bool) -> Result<()> {
    let front = model.front_mut();
    let front = front.ok_or_else(|| RuntimeError::Invalid("the model has no strip".into()))?;
    if let Some(why) = front.error() {
        return Err(RuntimeError::Invalid(format!("the strip died: {why}")));
    }
    front.set_on(on);
    Ok(())
}

/// Every case on one card and through the strip of `model`, then the last one with each [`Mistake`]
/// in what goes through the strip, which must be seen.
pub fn strip(model: &mut Model<'_>, cases: &[Case], tally: &mut Tally) -> Result<()> {
    for (nth, case) in cases.iter().enumerate() {
        through(model, false)?;
        let text = alone(model, &case.ids, &[])?;
        let one = alone(model, &case.ids, &case.images)?;
        through(model, true)?;
        let piped = alone(model, &case.ids, &case.images)?;
        model.probe(true);
        let probed = alone(model, &case.ids, &case.images);
        model.probe(false);
        let probed = probed?;
        let verdict = judge_strip(case, &text, &one, &piped, &probed);
        tally.add("strip", &case.name, verdict);
        if nth > 0 {
            continue;
        }
        for (name, mistake) in [
            ("vectors-one-row-off", Mistake::VectorsOneRowOff),
            ("index-positions", Mistake::IndexPositions),
        ] {
            let wrong = mistake.put_in(case.images.clone());
            let spoiled = alone(model, &case.ids, &wrong)?;
            let verdict = judge_strip(case, &text, &one, &spoiled, &probed);
            tally.planted("strip", &format!("{} with {name}", case.name), verdict);
        }
    }
    through(model, true)
}

/// Everything that `rllm-replay-images strip` judges: [`strip`], then [`store`] with prefixes kept
/// in up to `cap` bytes. What breaks in the second is NOT JUDGED: the first has its verdict.
pub fn both(
    model: &mut Model<'_>,
    cases: &[Case],
    kept: &[Case],
    vectors: &[u16],
    cap: usize,
    tally: &mut Tally,
) -> Result<()> {
    strip(model, cases, tally)?;
    let stored = model
        .keep_prefixes(Some(cap))
        .and_then(|()| store(model, kept, vectors, tally));
    if let Err(e) = stored {
        let what = Verdict::NotJudged(format!("the reads with the store broke off: {e}"));
        tally.add("store", "reads", what);
    }
    Ok(())
}

/// `store`: a prompt with a picture, then the same prompt with another picture of the same grid,
/// with the store of `model` on ([`Model::keep_prefixes`]). Then the second picture under the id of
/// the first, as a server would have it that trusts what a file says of itself: that must be seen.
pub fn store(
    model: &mut Model<'_>,
    cases: &[Case],
    vectors: &[u16],
    tally: &mut Tally,
) -> Result<()> {
    for case in cases {
        let (ids, a, b) = (&case.ids, &case.images, case.other(vectors));
        let alone_a = alone(model, ids, a)?;
        let alone_b = alone(model, ids, &b)?;
        kept(model, ids, a)?;
        let mut reads = StoreReads {
            alone_a,
            alone_b,
            again_a: kept(model, ids, a)?,
            kept_b: kept(model, ids, &b)?,
            again_b: kept(model, ids, &b)?,
            last_a: kept(model, ids, a)?,
        };
        tally.add("store", &case.name, judge_store(case, &reads));
        let named = |(b, a): (PromptImage, &PromptImage)| PromptImage { id: a.id, ..b };
        let same_id: Vec<_> = b.into_iter().zip(a).map(named).collect();
        reads.kept_b = kept(model, ids, &same_id)?;
        // The count alone would give it away: the state has to.
        reads.kept_b.cached = 0;
        let name = format!("{} with the id of the first picture", case.name);
        tally.planted("store", &name, judge_store(case, &reads));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seen(state: &str, piped: usize) -> Seen {
        Seen {
            answer: Answer {
                read: state.into(),
                logits: [0; 32],
                tokens: vec![1; STEPS + 1],
                decoded: format!("{state} on"),
            },
            piped,
            fell_back: false,
            cached: 0,
            placed: 0,
            image_rows: 0,
            ms: 1.,
        }
    }
    fn text() -> Vec<u32> {
        (0..40 * CH as u32).map(|i| i % 1000).collect()
    }
    /// 352 rows, each of its own number.
    fn vectors() -> Vec<u16> {
        (0..352 * W).map(|i| (i / W) as u16 + 1).collect()
    }

    #[test]
    fn every_case_goes_through_the_strip_and_its_images_stand_where_they_say() {
        let cases = strip_cases(&text(), &vectors(), 40 * CH).unwrap();
        assert_eq!(cases.len(), 6);
        for case in cases
            .iter()
            .chain(&store_cases(&text(), &vectors()).unwrap())
        {
            assert!(case.chunks() >= 3, "{}", case.name);
            assert_eq!(check_images(&case.images, case.ids.len()), Ok(()));
            let pads = case.ids.iter().filter(|&&id| id == IMAGE_PAD).count();
            assert_eq!(pads, case.image_tokens(), "{}", case.name);
            for image in &case.images {
                assert_eq!(case.ids[image.start], IMAGE_PAD);
                assert_eq!(case.ids[image.start - 1], VISION_START, "{}", case.name);
                assert_eq!(case.ids[image.end()], VISION_END, "{}", case.name);
            }
            // Another picture: other vectors under another id, at the same place.
            let other = case.other(&vectors());
            for (a, b) in case.images.iter().zip(&other) {
                assert_eq!((a.start, a.rows, a.cols), (b.start, b.rows, b.cols));
                assert_ne!(a.id, b.id);
                assert_ne!(a.vectors, b.vectors);
            }
        }
        let long = cases.last().unwrap();
        assert_eq!((long.ids.len(), long.image_tokens()), (40 * CH, 18_424));
        // No room for the long one, and too little text for any.
        assert_eq!(strip_cases(&text(), &vectors(), 4 * CH).unwrap().len(), 5);
        assert!(strip_cases(&text(), &vectors(), 4 * CH - 1).is_err());
    }

    #[test]
    fn the_strip_is_judged_only_where_the_case_happened() {
        let case = &strip_cases(&text(), &vectors(), 4 * CH).unwrap()[1];
        let (text, one) = (seen("text", 0), seen("images", 0));
        let strip = seen("images", 4);
        let probed = Seen {
            placed: 4,
            image_rows: 352,
            ..seen("images", 4)
        };
        let judge = |text: &Seen, one: &Seen, strip: &Seen, probed: &Seen| {
            judge_strip(case, text, one, strip, probed)
        };
        assert!(matches!(
            judge(&text, &one, &strip, &probed),
            Verdict::Ok(_)
        ));
        // Another state, other logits alone, other tokens alone, a probed read alone.
        let other = seen("other", 4);
        let (mut logits, mut tokens) = (strip.clone(), strip.clone());
        logits.answer.logits[31] = 1;
        tokens.answer.tokens[1] = 3;
        for wrong in [&other, &logits, &tokens] {
            assert!(matches!(
                judge(&text, &one, wrong, &probed),
                Verdict::Missed(_)
            ));
        }
        let mut wrong = probed.clone();
        wrong.answer.decoded.push('x');
        assert!(matches!(
            judge(&text, &one, &strip, &wrong),
            Verdict::Missed(_)
        ));
        // It never happened: on one card, part of it, not one row, no use of the images. Even when
        // the states are the same, and even when they are not.
        for state in ["images", "other"] {
            let part = seen(state, 2);
            let back = Seen {
                fell_back: true,
                ..seen(state, 4)
            };
            for strip in [&seen(state, 0), &part, &back] {
                assert!(matches!(
                    judge(&text, &one, strip, &probed),
                    Verdict::NotJudged(_)
                ));
            }
        }
        let bare = seen("images", 4);
        assert!(matches!(
            judge(&text, &one, &strip, &bare),
            Verdict::NotJudged(_)
        ));
        let blind = seen("images", 0);
        assert!(matches!(
            judge(&blind, &one, &strip, &probed),
            Verdict::NotJudged(_)
        ));
        let mut mute = one.clone();
        mute.answer.tokens.clear();
        assert!(matches!(
            judge(&text, &mute, &strip, &probed),
            Verdict::NotJudged(_)
        ));
        let not_one = seen("images", 4);
        assert!(matches!(
            judge(&text, &not_one, &strip, &probed),
            Verdict::NotJudged(_)
        ));
    }

    #[test]
    fn the_store_is_judged_only_when_it_held_the_first_picture() {
        let cases = store_cases(&text(), &vectors()).unwrap();
        let cached = |state: &str, cached| Seen {
            cached,
            ..seen(state, 0)
        };
        let good = |common| StoreReads {
            alone_a: seen("a", 0),
            alone_b: seen("b", 0),
            again_a: cached("a", 3 * CH),
            kept_b: cached("b", common),
            again_b: cached("b", 3 * CH),
            last_a: cached("a", 3 * CH),
        };
        for (case, common) in cases.iter().zip([CH, 0, 0]) {
            assert!(
                matches!(judge_store(case, &good(common)), Verdict::Ok(_)),
                "{}",
                case.name
            );
            // More of the first picture than the text before it, though the answer is right.
            let more = good(common + CH);
            assert!(matches!(judge_store(case, &more), Verdict::Missed(_)));
        }
        let case = &cases[0];
        // The state of the first picture, with nothing of it counted as cached.
        let mut wrong = good(CH);
        wrong.kept_b = cached("a", 0);
        let Verdict::Missed(why) = judge_store(case, &wrong) else {
            panic!("not seen")
        };
        assert!(why.contains("the state of the other picture"), "{why}");
        for change in [
            |r: &mut StoreReads| r.again_a.answer.read = "x".into(),
            |r: &mut StoreReads| r.again_b.answer.tokens[0] = 9,
            |r: &mut StoreReads| r.last_a.answer.read = "b".into(),
        ] {
            let mut reads = good(CH);
            change(&mut reads);
            assert!(matches!(judge_store(case, &reads), Verdict::Missed(_)));
        }
        // A store that keeps nothing, or two pictures that read alike, tell nothing.
        let mut empty = good(0);
        empty.again_a.cached = 0;
        assert!(matches!(judge_store(case, &empty), Verdict::NotJudged(_)));
        let mut alike = good(0);
        alike.alone_b = seen("a", 0);
        assert!(matches!(judge_store(case, &alike), Verdict::NotJudged(_)));
    }

    #[test]
    fn a_mistake_that_is_not_seen_is_missed_and_nothing_judged_is_not_ok() {
        let mut tally = Tally::default();
        assert!(matches!(tally.verdict(), Verdict::NotJudged(_)));
        tally.planted("C", "seen", Verdict::Missed("x".into()));
        assert!(matches!(tally.verdict(), Verdict::Ok(_)));
        tally.add("C", "none", Verdict::NotJudged("x".into()));
        assert!(matches!(tally.verdict(), Verdict::NotJudged(_)));
        tally.planted("C", "blind", Verdict::Ok("x".into()));
        assert!(matches!(tally.verdict(), Verdict::Missed(_)));
        let mut tally = Tally::default();
        tally.planted("C", "never happened", Verdict::NotJudged("x".into()));
        assert!(matches!(tally.verdict(), Verdict::NotJudged(_)));
    }
}
