//! The front on the made-up model of the real shape. The band runs on a thread of its own, on a
//! context of its own of the same card: this machine's stand-in for a second card. Both share one
//! GPU, so these tests show the logic and the bits, not the speed.
use super::*;
use crate::model::front::{Front, Piece, Poke};
use std::{path::PathBuf, sync::mpsc};

const STEPS: usize = 3;
pub(super) const CH: usize = PREFILL_CHUNK;
/// The prompts of most tests here: a last chunk of 1, 3 and 701 tokens, and one that ends a chunk.
const LENGTHS: [usize; 4] = [3 * CH + 1, 3 * CH + 3, 3 * CH + 701, 4 * CH];
const POSITIONS: usize = 4 * CH + STEPS;
/// What lies in fresh KV pages: another pattern for every kind of read, so that bytes that one
/// read left in a page cannot pass for those of another.
pub(super) const ALONE: u32 = 0x4640_4640;
pub(super) const PIPED: u32 = 0x3f80_3f80;
const BAND: u32 = 0x5a5a_5a5a;

pub(super) fn prompt(len: usize) -> Vec<u32> {
    (0..len as u64)
        .map(|i| (i * i * 7919 % VOCAB as u64) as u32)
        .collect()
}

pub(super) fn greedy() -> Sampling {
    Sampling {
        temperature: 0.,
        ..Sampling::default()
    }
}

/// What a prompt leaves: the digest after it, the first token and the greedy steps after it, and
/// the digest after those.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Answer {
    read: String,
    tokens: Vec<u32>,
    decoded: String,
}

/// Reads `prompt` in a new session and decodes after it. Also how many chunks were piped.
fn answer(model: &mut Model<'_>, prompt: &[u32], pattern: u32) -> Result<(Answer, usize)> {
    model.poison_kv(Some(pattern));
    let (sampling, mut random) = (greedy(), Random::new(0));
    let mut session = model.session(prompt.len() + STEPS)?;
    let first = model.prefill_and_draw(prompt, &mut session, &sampling, &mut random)?;
    let piped = model.last_read().piped;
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
    let answer = Answer {
        read,
        tokens,
        decoded,
    };
    Ok((answer, piped))
}

/// What a poked read left, as far as it went: the draw or a step may fail on bytes that do not
/// belong where they land.
struct Poked {
    read: String,
    tokens: Vec<u32>,
    decoded: Option<String>,
    error: Option<String>,
}

impl Poked {
    /// Whether it differs from `want` anywhere that these tests compare.
    fn differs(&self, want: &Answer) -> bool {
        self.read != want.read
            || self.tokens != want.tokens
            || self.decoded.as_ref() != Some(&want.decoded)
    }
}

/// As [`answer`], for a read with a poke. The digest after the prompt is taken even when the draw
/// fails. Also how many chunks were piped.
fn poked(model: &mut Model<'_>, prompt: &[u32]) -> Result<(Poked, usize)> {
    model.poison_kv(Some(PIPED));
    let (sampling, mut random) = (greedy(), Random::new(0));
    let mut session = model.session(prompt.len() + STEPS)?;
    let drawn = model.prefill_and_draw(prompt, &mut session, &sampling, &mut random);
    let piped = model.last_read().piped;
    let read = model.digest(&session)?;
    let mut tokens = Vec::new();
    let error = match drawn {
        Err(e) => Some(format!("the draw: {e}")),
        Ok(first) => {
            tokens.push(first);
            let mut error = None;
            for i in 0..STEPS {
                let feed = Feed {
                    session: &mut session,
                    tokens: &[tokens[i]],
                    sampling: &sampling,
                    random: &mut random,
                };
                match model.step(&mut [feed]).remove(0) {
                    Ok(next) => tokens.extend(next),
                    Err(e) => {
                        error = Some(format!("step {i}: {e}"));
                        break;
                    }
                }
            }
            error
        }
    };
    let decoded = match error {
        None => Some(model.digest(&session)?),
        Some(_) => None,
    };
    let poked = Poked {
        read,
        tokens,
        decoded,
        error,
    };
    Ok((poked, piped))
}

/// The files of the made-up model, to build a band from on another thread.
pub(super) struct Files {
    dir: TempDir,
    config: Config,
    manifest: Manifest,
    real: TextConfig,
}

impl Files {
    pub(super) fn new() -> Result<Self> {
        let (dir, config, manifest) = checkpoint()?;
        let real = attention::testing::config()?;
        Ok(Self {
            dir,
            config,
            manifest,
            real,
        })
    }

    /// Where its checkpoint is.
    pub(super) fn dir(&self) -> &Path {
        &self.dir.0
    }

    /// The whole model on the primary context of card 0.
    pub(super) fn whole<'a>(
        &'a self,
        format: &'static KvFormat,
        experts: &mut Option<ExpertBytes>,
    ) -> Result<Model<'a>> {
        self.whole_at(format, experts, POSITIONS)
    }

    /// As `whole`, for one session of `positions` tokens.
    pub(super) fn whole_at<'a>(
        &'a self,
        format: &'static KvFormat,
        experts: &mut Option<ExpertBytes>,
        positions: usize,
    ) -> Result<Model<'a>> {
        let (dir, config, manifest, real) = (&self.dir.0, &self.config, &self.manifest, &self.real);
        model(format, dir, config, manifest, real, experts, positions)
    }

    /// As `whole`, with room for two sessions and 16 steps after four chunks.
    pub(super) fn whole_for_two<'a>(
        &'a self,
        format: &'static KvFormat,
        experts: &mut Option<ExpertBytes>,
    ) -> Result<Model<'a>> {
        let (dir, config, manifest, real) = (&self.dir.0, &self.config, &self.manifest, &self.real);
        let (_, stream) = device()?;
        // The most that is allowed: room for the recurrent states of the 30 DeltaNet layers of each
        // session, where `pool_for` plans 40 for one.
        let positions = 4 * CH + 16;
        let limits = limits_for(64, positions);
        let pool = pool_within(dir, config, manifest, &stream, limits)?;
        let layout = kv::layout(real, positions as u64, format)?;
        let pages = 2 * layout.pages(positions as u64);
        let kv = PagedKv::new(&stream, format, layout, 2, pages)?;
        model_on(dir, manifest, real, experts, pool, format, Some(kv))
    }

    /// A front of layers `0..k` in `format`, built on its own thread on a context of its own. It
    /// says on `gone` once the band is gone.
    pub(super) fn front(
        &self,
        format: &'static KvFormat,
        k: usize,
        gone: Option<mpsc::Sender<()>>,
    ) -> Result<Front> {
        self.front_at(format, k, gone, POSITIONS)
    }

    /// As `front`, with KV pages for one session of `positions` tokens.
    pub(super) fn front_at(
        &self,
        format: &'static KvFormat,
        k: usize,
        gone: Option<mpsc::Sender<()>>,
        positions: usize,
    ) -> Result<Front> {
        let timeout = crate::model::front::timeout_from_env()?;
        self.opening_at(format, k, gone, positions, timeout)?
            .wait(Duration::from_secs(600))
    }

    /// As `front_at`, and returns once the thread of the band started, as a try to bring a front
    /// back loads it. Waits for chunks `timeout` at most.
    pub(super) fn opening_at(
        &self,
        format: &'static KvFormat,
        k: usize,
        gone: Option<mpsc::Sender<()>>,
        positions: usize,
        timeout: Duration,
    ) -> Result<crate::model::front::Opening> {
        self.band(format, k, positions).opening(gone, timeout)
    }

    /// What loads a band of layers `0..k` as `opening_at` does, for [`Model::make_fronts_with`].
    pub(super) fn maker(
        &self,
        format: &'static KvFormat,
        k: usize,
        positions: usize,
        timeout: Duration,
    ) -> crate::model::front::Maker {
        let band = self.band(format, k, positions);
        Arc::new(move || band.clone().opening(None, timeout))
    }

    fn band(&self, format: &'static KvFormat, k: usize, positions: usize) -> Band {
        Band {
            dir: self.dir.0.clone(),
            config: self.config.clone(),
            manifest: self.manifest.clone(),
            real: self.real.clone(),
            format,
            k,
            positions,
        }
    }
}

/// What a band of the made-up checkpoint is made of, owned.
#[derive(Clone)]
struct Band {
    dir: PathBuf,
    config: Config,
    manifest: Manifest,
    real: TextConfig,
    format: &'static KvFormat,
    k: usize,
    positions: usize,
}

impl Band {
    /// Starts its thread, which builds it on a context of its own and serves it.
    fn opening(
        self,
        gone: Option<mpsc::Sender<()>>,
        timeout: Duration,
    ) -> Result<crate::model::front::Opening> {
        let build = move |reader: Reader| {
            let Self {
                dir,
                config,
                manifest,
                real,
                format,
                k,
                positions,
            } = self;
            // Outlives the band, whose experts are addresses in there.
            let mut experts = None;
            let built = device_of_its_own().and_then(|(_, stream)| {
                let experts = &mut experts;
                front(
                    &stream, format, &dir, &config, &manifest, &real, experts, positions, k,
                )
            });
            match built {
                Ok(mut band) => {
                    band.poison_kv(Some(BAND));
                    reader.serve(&mut band);
                }
                Err(e) => reader.fail(e),
            }
            if let Some(gone) = gone {
                let _ = gone.send(());
            }
        };
        Front::opening(build, timeout)
    }
}

/// Prints the bytes that a full chunk hands over, by its three parts.
fn print_hand_over(format: &KvFormat, front: &Front) {
    let (mut hidden, mut kv, mut recurrent) = (0, 0, 0);
    for &(piece, bytes) in &front.band().hand_over {
        match piece {
            Piece::Hidden => hidden += bytes,
            Piece::Kv { .. } => kv += bytes,
            _ => recurrent += bytes,
        }
    }
    println!(
        "HAND OVER {format} k={} hidden={hidden} kv={kv} recurrent={recurrent} total={} \
         pieces={}",
        front.layers(),
        hidden + kv + recurrent,
        front.band().hand_over.len()
    );
}

/// [`PROMPTS`] through the front and on one card, for every format of `formats` and band of
/// `bands`.
fn through_the_front(
    formats: &[&'static KvFormat],
    bands: &[usize],
    lengths: &[usize],
) -> Result<()> {
    let files = Files::new()?;
    let prompts: Vec<Vec<u32>> = lengths.iter().map(|&len| prompt(len)).collect();
    for &format in formats {
        let mut experts = None;
        let mut model = files.whole(format, &mut experts)?;
        let mut alone = Vec::new();
        for prompt in &prompts {
            let (got, piped) = answer(&mut model, prompt, ALONE)?;
            assert_eq!(piped, 0);
            println!("ALONE {format} tokens={} {got:?}", prompt.len());
            alone.push(got);
        }
        for &k in bands {
            let started = Instant::now();
            let front = files.front(format, k, None)?;
            print_hand_over(format, &front);
            println!(
                "FRONT {format} k={k} ready_seconds={:.1} hashes={} copies={}",
                started.elapsed().as_secs_f64(),
                front.band().verified_hashes,
                front.band().copies
            );
            model.attach_front(front)?;
            // Every prompt in a row through the same front.
            for (prompt, want) in prompts.iter().zip(&alone) {
                let started = Instant::now();
                let (got, piped) = answer(&mut model, prompt, PIPED)?;
                let chunks = prompt.len().div_ceil(CH);
                assert_eq!(got, *want, "{format} k={k} tokens={}", prompt.len());
                assert_eq!(piped, chunks, "{format} k={k} tokens={}", prompt.len());
                println!(
                    "PIPE OK {format} k={k} tokens={} chunks={piped} seconds={:.2}",
                    prompt.len(),
                    started.elapsed().as_secs_f64()
                );
            }
            // Probing waits for the card in places and changes no bit.
            model.probe(true);
            let (got, piped) = answer(&mut model, &prompts[0], PIPED)?;
            let report = model.last_read().clone();
            model.probe(false);
            assert_eq!(got, alone[0], "{format} k={k} probed");
            assert_eq!((report.piped, report.chunks.len()), (piped, piped));
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            for p in &report.chunks {
                println!(
                    "PIPE PROBE {format} k={k} chunk={} tokens={} wait_ms={:.3} copy_up_ms={:.3} \
                     back_ms={:.3} reader_stage_ms={:.3} reader_layers_ms={:.3} \
                     reader_copy_down_ms={:.3}",
                    p.chunk,
                    p.tokens,
                    ms(p.wait),
                    ms(p.copy_up),
                    ms(p.back),
                    ms(p.reader.stage),
                    ms(p.reader.layers),
                    ms(p.reader.copy_down)
                );
                assert!(p.back > Duration::ZERO && p.reader.layers > Duration::ZERO);
            }
            println!(
                "PIPE PROBE {format} k={k} stage_ms={:.3} head_ms={:.3} final_wait_ms={:.3}",
                ms(report.stage),
                ms(report.head),
                ms(report.final_wait)
            );
            // A prompt left after two chunks, with orders of it still on their way, and then
            // another one.
            {
                let (sampling, mut random) = (greedy(), Random::new(0));
                let left = prompts.last().expect("a prompt");
                let mut session = model.session(left.len())?;
                let Progress::Read(n) = model.read(left, &mut session, &sampling, &mut random)?
                else {
                    panic!("one chunk of four drew a token");
                };
                let second = model.read(&left[n..], &mut session, &sampling, &mut random)?;
                assert_eq!(second, Progress::Read(CH));
                assert_eq!(model.last_read().piped, 2);
            }
            let (got, piped) = answer(&mut model, &prompts[0], PIPED)?;
            assert_eq!(got, alone[0], "{format} k={k} after a prompt was left");
            assert_eq!(piped, prompts[0].len().div_ceil(CH));
            println!(
                "PIPE OK {format} k={k} tokens={} chunks={piped} after a prompt left at 2 of 4",
                prompts[0].len()
            );
            let front = model.detach_front().expect("attached");
            assert_eq!(front.error(), None);
            println!("BAND PEAK {format} k={k} {:?}", front.band_peak_bytes());
            drop(front);
        }
        model.stream.context().check_err()?;
    }
    Ok(())
}

/// A prompt read through the front leaves the session of the main model as a read on one card does,
/// bit for bit, and the same tokens come after it.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC. Takes minutes"]
fn gpu_a_prompt_through_the_front_reads_as_on_one_card() -> Result<()> {
    through_the_front(&FORMATS, &[2, 8, 10], &LENGTHS)
}

/// One such case, for a debug build, where a thread that binds a second context panics.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_one_prompt_through_the_front() -> Result<()> {
    through_the_front(&[&FP8], &[8], &[3 * CH + 3, 4 * CH])
}

/// Beside the prompt left at two chunks above: a prompt that the front lets go for another one
/// fails at its next chunk, before it reads anything on ids that are not its own, and stays failed.
/// Its tokens read right in a new session, through the front and on one card.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_prompt_that_the_front_let_go_fails() -> Result<()> {
    let files = Files::new()?;
    let a = prompt(3 * CH + 3);
    // Other ids in every chunk, so that what B leaves on the card cannot pass for A's.
    let b: Vec<u32> = prompt(4 * CH)
        .iter()
        .map(|&id| (id + 1) % VOCAB as u32)
        .collect();
    let mut experts = None;
    // Room for A, left in the middle, beside B.
    let mut model = files.whole_for_two(&FP8, &mut experts)?;
    let (want_a, _) = answer(&mut model, &a, ALONE)?;
    let (want_b, _) = answer(&mut model, &b, ALONE)?;
    model.attach_front(files.front(&FP8, 8, None)?)?;

    let (sampling, mut random) = (greedy(), Random::new(0));
    let mut left = model.session(a.len() + STEPS)?;
    let mut read = 0;
    for _ in 0..2 {
        let Progress::Read(n) = model.read(&a[read..], &mut left, &sampling, &mut random)? else {
            panic!("two chunks of four drew a token");
        };
        read += n;
    }
    assert_eq!((read, model.last_read().piped), (2 * CH, 2));

    let (got, piped) = answer(&mut model, &b, PIPED)?;
    assert_eq!(
        (piped, &got),
        (4, &want_b),
        "the prompt that took the front"
    );

    let err = model.read(&a[read..], &mut left, &sampling, &mut random);
    let err = err.expect_err("a prompt that the front let go");
    assert!(err.to_string().contains("no longer carries"), "{err}");
    assert_eq!(left.len(), 2 * CH, "nothing more was read");
    let again = model.read(&a[read..], &mut left, &sampling, &mut random);
    let again = again.expect_err("a session that failed");
    assert!(again.to_string().contains("failed before"), "{again}");
    drop(left);
    assert_eq!(model.front().expect("attached").error(), None);

    let (got, piped) = answer(&mut model, &a, PIPED)?;
    assert_eq!((piped, &got), (4, &want_a), "A again, through the front");
    model.front_mut().expect("attached").set_on(false);
    let (got, piped) = answer(&mut model, &a, ALONE)?;
    assert_eq!((piped, &got), (0, &want_a), "A again, on one card");
    println!(
        "PIPE LET GO OK fp8 k=8 a={} b={} error={err}",
        a.len(),
        b.len()
    );
    model.stream.context().check_err()?;
    Ok(())
}

/// Each thing left out of the hand-over, a changed hidden row and rule 2 broken must each show in
/// the comparison.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_the_pipe_notices_what_is_left_out_or_broken() -> Result<()> {
    let files = Files::new()?;
    let prompt = prompt(3 * CH + 3);
    let mut experts = None;
    let mut model = files.whole(&FP8, &mut experts)?;
    let (want, _) = answer(&mut model, &prompt, ALONE)?;
    model.attach_front(files.front(&FP8, 8, None)?)?;
    let pokes = [
        ("kv.layer3", Poke::KvOf(3)),
        ("tail.layer3", Poke::LeaveOut(Piece::Tail(3))),
        ("conv.layer0", Poke::LeaveOut(Piece::Conv(0))),
        ("ple.history", Poke::LeaveOut(Piece::PleHistory)),
        ("hidden.row", Poke::HiddenRow),
        ("rule2", Poke::BreakRule2),
    ];
    let mut missed = Vec::new();
    for (name, poke) in pokes {
        model.front_mut().expect("attached").poke(Some(poke));
        let (got, piped) = poked(&mut model, &prompt)?;
        let front = model.front_mut().expect("attached");
        front.poke(None);
        // Bytes that do not belong where they land may make the logits fail. That is not an
        // error of the front, and the digest after the prompt is compared all the same.
        assert_eq!(front.error(), None, "{name}");
        assert_eq!(piped, 4, "{name}");
        if !got.differs(&want) {
            missed.push(name);
        }
        println!(
            "PIPE POKED {name} chunks={piped} read_differs={} decoded_differs={} tokens={:?} \
             error={:?}",
            got.read != want.read,
            got.decoded.as_ref() != Some(&want.decoded),
            got.tokens,
            got.error
        );
    }
    let (got, piped) = answer(&mut model, &prompt, PIPED)?;
    assert_eq!(got, want, "without pokes");
    println!(
        "PIPE OK fp8 k=8 tokens={} chunks={piped} after the pokes",
        prompt.len()
    );
    assert!(missed.is_empty(), "the comparison missed {missed:?}");
    model.stream.context().check_err()?;
    Ok(())
}

/// A reader that fails, and one that never answers. The prompt reads on to its end on one card, bit
/// for bit, and the front is dead and names why; the same prompt then reads on one card in a new
/// session, and a model whose reader is stuck still goes within 5 s.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_front_that_fails_or_hangs_leaves_one_card() -> Result<()> {
    const DEADLINE: Duration = Duration::from_secs(2);
    let files = Files::new()?;
    let prompt = prompt(3 * CH + 3);
    let mut experts = None;
    let mut model = files.whole(&FP8, &mut experts)?;
    let (want, _) = answer(&mut model, &prompt, ALONE)?;

    let started = Instant::now();
    answer(&mut model, &prompt, ALONE)?;
    let alone = started.elapsed();

    // The prompt that meets the fault reads on one card from there, bit for bit, instead of
    // failing.
    let mut front = files.front(&FP8, 8, None)?;
    front.poke(Some(Poke::FailAt(2)));
    model.attach_front(front)?;
    let started = Instant::now();
    let (got, piped) = answer(&mut model, &prompt, PIPED)?;
    let took = started.elapsed();
    let timeout = model.front().expect("attached").timeout();
    assert_eq!((piped, &got), (2, &want), "the reader failed at chunk 2");
    assert!(model.last_read().fell_back);
    assert!(took < timeout + Duration::from_secs(1), "{took:?}");
    let err = model.front().expect("attached").error().map(str::to_owned);
    let err = err.expect("the front is dead");
    assert!(err.contains("the front"), "{err}");
    println!("FRONT FAILED in {:.3} s: {err}", took.as_secs_f64());
    let (got, piped) = answer(&mut model, &prompt, ALONE)?;
    assert_eq!((piped, &got), (0, &want), "one card after a failed front");
    println!("ONE CARD OK after a failed front {got:?}");

    // The failed front goes first, and its band with it: a card of 16 GB does not hold two beside
    // the model.
    drop(model.detach_front());
    let (release, hold) = mpsc::channel();
    let (gone, band_gone) = mpsc::channel();
    let mut front = files.front(&FP8, 8, Some(gone))?;
    front.set_timeout(DEADLINE);
    front.poke(Some(Poke::NeverAnswer(hold)));
    model.attach_front(front)?;
    let started = Instant::now();
    let (got, piped) = answer(&mut model, &prompt, PIPED)?;
    let took = started.elapsed();
    assert_eq!((piped, &got), (0, &want), "the reader never answered");
    let err = model.front().expect("attached").error().map(str::to_owned);
    let err = err.expect("the front is dead");
    assert!(err.contains("the front"), "{err}");
    // The deadline, then the prompt on one card.
    let most = DEADLINE + alone + Duration::from_secs(1);
    assert!(took >= DEADLINE && took < most, "{took:?}, alone {alone:?}");
    println!(
        "FRONT SILENT in {:.3} s (alone {:.3} s): {err}",
        took.as_secs_f64(),
        alone.as_secs_f64()
    );
    let (got, piped) = answer(&mut model, &prompt, ALONE)?;
    assert_eq!((piped, &got), (0, &want), "one card after a silent front");
    println!("ONE CARD OK after a silent front");
    model.stream.context().check_err()?;
    let started = Instant::now();
    drop(model);
    let took = started.elapsed();
    println!(
        "MODEL DROPPED in {:.3} s beside a stuck reader",
        took.as_secs_f64()
    );
    assert!(took < Duration::from_secs(5), "{took:?}");
    // The reader goes once it is let go, and its band with it.
    drop(release);
    band_gone
        .recv_timeout(Duration::from_secs(60))
        .expect("the band went");
    Ok(())
}

/// A band in another KV format is refused before anything is read, a prompt of two chunks reads on
/// one card, and so does a long one while prefixes are kept.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_the_front_is_refused_or_passed_by() -> Result<()> {
    let files = Files::new()?;
    let long = prompt(3 * CH + 3);
    let short = prompt(CH + 5);
    let mut experts = None;
    let mut model = files.whole(&FP8, &mut experts)?;
    let (want_long, _) = answer(&mut model, &long, ALONE)?;
    let (want_short, _) = answer(&mut model, &short, ALONE)?;

    // The sizes are compared once, when the front is attached, and a band that does not fit is
    // refused there for good.
    let err = model.attach_front(files.front(&BF16, 8, None)?);
    let err = err.expect_err("another KV format");
    assert!(err.to_string().contains("hands over"), "{err}");
    assert!(model.front().is_none());
    println!("FRONT REFUSED: {err}");
    let (got, piped) = answer(&mut model, &long, ALONE)?;
    assert_eq!((piped, &got), (0, &want_long), "one card after a refusal");
    drop(model.detach_front());

    model.attach_front(files.front(&FP8, 8, None)?)?;
    let (got, piped) = answer(&mut model, &short, PIPED)?;
    assert_eq!((piped, &got), (0, &want_short));
    println!("ONE CARD OK tokens={} chunks=2 piped={piped}", short.len());
    let (got, piped) = answer(&mut model, &long, PIPED)?;
    assert_eq!((piped, &got), (4, &want_long));
    println!("PIPE OK fp8 k=8 tokens={} chunks={piped}", long.len());

    // A front that goes between two chunks: the chunk staged for it does not read on one card.
    {
        let (sampling, mut random) = (greedy(), Random::new(0));
        let mut session = model.session(long.len() + STEPS)?;
        let first = model.read(&long, &mut session, &sampling, &mut random)?;
        assert_eq!((first, model.last_read().piped), (Progress::Read(CH), 1));
        drop(model.detach_front());
        let err = model.read(&long[CH..], &mut session, &sampling, &mut random);
        let err = err.expect_err("a chunk staged for the front");
        assert!(err.to_string().contains("no longer carries"), "{err}");
        assert_eq!(session.len(), CH, "nothing more was read");
        println!("FRONT GONE MID-PROMPT: {err}");
    }
    let (got, piped) = answer(&mut model, &long, PIPED)?;
    assert_eq!(
        (piped, &got),
        (0, &want_long),
        "one card after the front went"
    );

    // Kept prefixes do not stand in the way of a prompt that restores nothing: it goes through the
    // front.
    model.attach_front(files.front(&FP8, 8, None)?)?;
    model.keep_prefixes(None)?;
    assert!(model.front().is_some_and(Front::live));
    let opened = model.open_prompt(&long, None, long.len() + STEPS)?;
    let mut session = opened.session;
    let (sampling, mut random) = (greedy(), Random::new(0));
    model.prefill_and_draw(&long, &mut session, &sampling, &mut random)?;
    assert_eq!(model.last_read().piped, 4);
    assert_eq!(model.digest(&session)?, want_long.read);
    println!("PIPED WITH KEPT PREFIXES OK tokens={} piped=4", long.len());
    model.close(session);
    model.stream.context().check_err()?;
    Ok(())
}

/// The rows that a front hands over hold no image vectors and positions of one axis, so a chunk of
/// a session with images never reads from them, even one that got past the choice of the path
/// (here: images given to the session after its first chunk went through the front, which
/// `set_images` refuses). The check is where the rows are taken (`Start::At` in `read_layers`), and
/// only there.
#[test]
#[ignore = "requires CUDA with 12 GB free, and NVRTC"]
fn gpu_a_chunk_of_a_session_with_images_never_reads_the_rows_of_a_front() -> Result<()> {
    let files = Files::new()?;
    let long = prompt(3 * CH + 3);
    let mut experts = None;
    let mut model = files.whole(&FP8, &mut experts)?;
    model.attach_front(files.front(&FP8, 8, None)?)?;
    let (sampling, mut random) = (greedy(), Random::new(0));
    let mut session = model.session(long.len() + STEPS)?;
    let first = model.read(&long, &mut session, &sampling, &mut random)?;
    assert_eq!((first, model.last_read().piped), (Progress::Read(CH), 1));
    // An image in the third chunk: the second, piped, holds only text, and its rows would still
    // be of the wrong positions after it.
    let (rows, cols) = (2u32, 3u32);
    let n = (rows * cols) as usize;
    session.images = vec![PromptImage {
        start: 2 * CH + 10,
        rows,
        cols,
        id: [7; 32],
        vectors: vec![0u16; n * crate::prompt_image::IMAGE_VECTOR_WIDTH].into(),
    }];
    let err = model.read(&long[CH..], &mut session, &sampling, &mut random);
    let err = err.expect_err("a chunk with images through the front");
    assert!(
        err.to_string()
            .contains("a chunk of a prompt with 1 image(s) came from a front"),
        "{err}"
    );
    assert_eq!(session.len(), CH, "nothing more was read");
    println!("FRONT ROWS REFUSED WITH IMAGES: {err}");
    drop(session);
    drop(model.detach_front());
    model.stream.context().check_err()?;
    Ok(())
}
