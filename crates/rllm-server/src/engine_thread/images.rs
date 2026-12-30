//! The thread of the image encoder. It takes the images of one request at a time, in order, and
//! tells the engine thread through its channel of commands when their vectors are there, so the
//! engine loop never waits for it. A request whose client left has its flag set, and the encoder
//! stops between two of its steps.
//!
//! It loads the encoder when its gate says so ([`Gate`]): at once, or while the front on the
//! second card is live. When the front dies it lets go of the encoder, and with it of the card, so
//! that the band has the room to come back; when the front is back it loads it again. An encoder
//! that failed, panicked or took too long on an image is not used again: it is dropped and loaded
//! anew. A load that fails is tried again after [`RETRY`].
use super::Command;
use crate::{
    metrics::ImageFailure,
    vision::{Gate, ImageEncoder, MakeEncoder, Prepared, Status, Vision, fake},
};
use rllm_runtime::{prompt_image::IMAGE_VECTOR_WIDTH, vision::Encoded};
use std::{
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering::Relaxed},
        mpsc::{self, RecvTimeoutError},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// How long the thread waits for a job before it looks at its gate again.
const LOOK: Duration = Duration::from_millis(100);
/// After a load that failed, the next try.
pub const RETRY: Duration = Duration::from_secs(30);

/// The images of one request.
pub(super) struct Job {
    pub ticket: u64,
    /// Every image of the prompt, in order.
    pub images: Vec<Item>,
    pub cancel: Arc<AtomicBool>,
    /// Where to say that it is done. Held only while the job is, so that the channel of commands
    /// still closes when every other sender is gone.
    pub back: mpsc::Sender<Command>,
}

pub(super) enum Item {
    /// Its vectors were known when the request was read.
    Ready(Arc<[u16]>),
    /// The only holder of its patches once the request is on the engine thread: they go, and
    /// their share of the memory of images with them, as soon as its vectors exist.
    Encode(Arc<Prepared>),
    /// Taken.
    Gone,
}

/// What the engine thread hears of a job: the vectors of every image of the request, in order.
pub(super) type Vectors = Result<Vec<Arc<[u16]>>, String>;

/// Starts the thread. It ends once the returned sender is dropped, with the engine thread. None
/// for a thread that did not start: every request with images is refused.
pub(super) fn spawn(
    make: MakeEncoder,
    vision: Arc<Vision>,
) -> (mpsc::Sender<Job>, Option<JoinHandle<()>>) {
    let (jobs, inbox) = mpsc::channel();
    let thread = std::thread::Builder::new().name("rllm-images".into());
    let shared = vision.clone();
    match thread.spawn(move || run(make, &shared, inbox)) {
        Ok(thread) => (jobs, Some(thread)),
        Err(e) => {
            let why = format!("the thread of the image encoder did not start: {e}");
            eprintln!("{why}");
            vision.set_status(Status::Down(why));
            (jobs, None)
        }
    }
}

fn load(make: &mut MakeEncoder) -> Result<Box<dyn ImageEncoder>, String> {
    match catch_unwind(AssertUnwindSafe(make)) {
        Ok(made) => made,
        Err(_) => Err("it panicked".into()),
    }
}

/// Why there is no encoder while its gate keeps it unloaded.
fn closed(vision: &Vision) -> Status {
    match vision.gate() {
        Gate::Wait | Gate::Always => Status::Loading,
        Gate::Front => Status::Down(format!(
            "the second card that reads them is {}, text goes on",
            vision.front().name()
        )),
    }
}

/// While the gate is closed: no encoder. Its memory goes back to the card before the front comes
/// back there.
fn settle(encoder: &mut Option<Box<dyn ImageEncoder>>, vision: &Vision) {
    let status = closed(vision);
    if vision.status() != status {
        vision.set_status(status.clone());
    }
    // The status first: the drop waits for the stream of the card, and images get their 503
    // meanwhile. One that never returns leaves the memory there.
    if let Some(gone) = encoder.take() {
        if let Status::Down(why) = &status {
            eprintln!("images: the image encoder lets go of its card: {why}");
        }
        drop(gone);
    }
}

fn run(mut make: MakeEncoder, vision: &Vision, jobs: mpsc::Receiver<Job>) {
    let mut encoder: Option<Box<dyn ImageEncoder>> = None;
    let mut failed_at: Option<Instant> = None;
    loop {
        match (encoder.is_some(), vision.wanted()) {
            (false, true) if failed_at.is_none_or(|at| at.elapsed() >= RETRY) => {
                vision.set_status(Status::Loading);
                vision.load_begins();
                let made = load(&mut make);
                vision.load_ends();
                vision.tried();
                match made {
                    Ok(made) => {
                        encoder = Some(made);
                        failed_at = None;
                        vision.counts.loads.fetch_add(1, Relaxed);
                        vision.set_status(Status::Up);
                    }
                    Err(why) => {
                        let why = format!("the image encoder did not load: {why}");
                        eprintln!("images: {why}; the next try in {} s", RETRY.as_secs());
                        failed_at = Some(Instant::now());
                        vision.set_status(Status::Down(why));
                    }
                }
            }
            (_, false) => settle(&mut encoder, vision),
            _ => {}
        }
        let mut job = match jobs.recv_timeout(LOOK) {
            Ok(job) => job,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => break,
        };
        if job.cancel.load(Relaxed) {
            continue;
        }
        if !vision.wanted() {
            settle(&mut encoder, vision);
        }
        let (vectors, broken) = match &mut encoder {
            None => {
                vision.counts.failed(ImageFailure::Down);
                let why = match vision.status() {
                    Status::Down(why) => format!("this server reads no images now: {why}"),
                    _ => "the image encoder is loading; try again later".into(),
                };
                (Some(Err(why)), false)
            }
            Some(loaded) => encode(loaded.as_mut(), vision, &mut job),
        };
        if let Some(vectors) = vectors {
            let ticket = job.ticket;
            let _ = job.back.send(Command::Encoded { ticket, vectors });
        }
        // After the answer: the drop waits for the stream of the card, which a card that failed may
        // make long.
        if broken {
            eprintln!("images: the image encoder is loaded again after it failed");
            drop(encoder.take());
        }
    }
}

/// None when the job was cancelled: the engine thread has forgotten it. True when the encoder is
/// not to be used again.
fn encode(
    encoder: &mut dyn ImageEncoder,
    vision: &Vision,
    job: &mut Job,
) -> (Option<Vectors>, bool) {
    let counts = &vision.counts;
    let mut out = Vec::with_capacity(job.images.len());
    for item in &mut job.images {
        let image = match std::mem::replace(item, Item::Gone) {
            Item::Ready(vectors) => {
                out.push(vectors);
                continue;
            }
            Item::Encode(image) => image,
            Item::Gone => continue,
        };
        if job.cancel.load(Relaxed) {
            return (None, false);
        }
        // An image twice in a request, or one that another request brought meanwhile.
        if let Some(vectors) = vision.cached(&image.id) {
            out.push(vectors);
            continue;
        }
        let id = image.id;
        let mut vectors = vec![0u16; image.tokens() * IMAGE_VECTOR_WIDTH];
        vision.begin(&job.cancel);
        let began = Instant::now();
        let done = catch_unwind(AssertUnwindSafe(|| {
            encoder.encode(&image.image, &mut vectors, &job.cancel)
        }));
        // One that the engine thread found overdue: it failed its requests meanwhile, and what
        // this encoder gave is not trusted.
        let late = vision.end();
        let took = began.elapsed();
        // Its patches are of no more use, whatever happened.
        drop(image);
        let done = match done {
            Err(panic) if panic.is::<fake::EndThread>() => resume_unwind(panic),
            done => done,
        };
        if late {
            return (None, true);
        }
        match done {
            Ok(Ok(Encoded::Done)) => {
                counts.encoded.fetch_add(1, Relaxed);
                let nanos = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX);
                counts.encode_nanos.fetch_add(nanos, Relaxed);
                let vectors: Arc<[u16]> = vectors.into();
                vision.keep(id, vectors.clone());
                out.push(vectors);
            }
            Ok(Ok(Encoded::Cancelled)) if !vision.wanted() => {
                counts.failed(ImageFailure::Down);
                let why = "this server reads no images now: the second card that reads them went \
                           down while it read this one";
                return (Some(Err(why.into())), false);
            }
            Ok(Ok(Encoded::Cancelled)) => {
                counts.cancelled.fetch_add(1, Relaxed);
                return (None, false);
            }
            Ok(Err(e)) => {
                counts.failed(ImageFailure::Encoder);
                return (Some(Err(format!("the image encoder failed: {e}"))), true);
            }
            Err(_) => {
                counts.failed(ImageFailure::Encoder);
                let why = "the image encoder failed: it panicked";
                return (Some(Err(why.into())), true);
            }
        }
    }
    (Some(Ok(out)), false)
}

#[cfg(test)]
mod tests {
    //! What start-up waits for (`main.rs`): on the second card, the first load once the front is
    //! live, whose fault is said, not the closed gate of before; on the main card, nothing until
    //! start-up opens the gate.
    use super::*;
    use crate::{metrics::Metrics, vision::Limits};
    use rllm_runtime::model::FrontState;

    type Started = (Arc<Vision>, Arc<Metrics>, mpsc::Sender<Job>);

    fn started(gate: Gate, encoder: &fake::FakeEncoder) -> Started {
        let metrics = Arc::new(Metrics::default());
        let vision = Arc::new(Vision::new(Limits::default(), gate, metrics.clone(), 8));
        let (jobs, thread) = spawn(encoder.factory(), vision.clone());
        assert!(thread.is_some());
        (vision, metrics, jobs)
    }

    #[test]
    fn on_the_second_card_start_up_waits_for_the_first_load_beside_the_live_front() {
        let encoder = fake::FakeEncoder::default();
        let (vision, metrics, _jobs) = started(Gate::Front, &encoder);
        // The front is off while the model loads: the gate is closed, no encoder.
        std::thread::sleep(3 * LOOK);
        assert_eq!(encoder.made.load(Relaxed), 0);
        metrics.front.set_state(FrontState::Live);
        assert_eq!(vision.wait_loaded(Duration::from_secs(10)), Status::Up);
        assert_eq!(encoder.made.load(Relaxed), 1);

        // One that does not load: start-up hears why, not that the gate was closed.
        let encoder = fake::FakeEncoder::default();
        encoder.fail_load.store(true, Relaxed);
        let (vision, metrics, _jobs) = started(Gate::Front, &encoder);
        std::thread::sleep(3 * LOOK);
        assert!(
            matches!(vision.status(), Status::Down(why) if why.starts_with("the second card that reads them is "))
        );
        metrics.front.set_state(FrontState::Live);
        let status = vision.wait_loaded(Duration::from_secs(10));
        let Status::Down(why) = status else {
            panic!("{status:?}")
        };
        assert_eq!(
            why,
            "the image encoder did not load: the fake encoder was told not to load"
        );
    }

    #[test]
    fn on_the_main_card_the_encoder_loads_only_once_start_up_opens_its_gate() {
        let encoder = fake::FakeEncoder::default();
        let (vision, _metrics, _jobs) = started(Gate::Wait, &encoder);
        std::thread::sleep(3 * LOOK);
        assert_eq!(encoder.made.load(Relaxed), 0);
        assert_eq!(vision.status(), Status::Loading);
        vision.set_gate(Gate::Always);
        assert_eq!(vision.wait_loaded(Duration::from_secs(10)), Status::Up);
        assert_eq!(encoder.made.load(Relaxed), 1);
    }
}
