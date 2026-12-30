//! An encoder for tests: vectors made from the image id, after a delay that a test sets, and that
//! it can hold for as long as it likes. `--fake` does not use it (yet): it has no encoder.
use super::{ImageEncoder, MakeEncoder};
use rllm_image::PreparedImage;
use rllm_runtime::{RuntimeError, prompt_image::IMAGE_VECTOR_WIDTH, vision::Encoded};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};

/// What [`FakeEncoder`] panics with when told to end the thread of the encoder: the thread lets
/// this one through, so that a test sees what the engine does once that thread has ended.
pub struct EndThread;

/// Clones share their settings and counts, so a test keeps one and gives the server another.
#[derive(Clone, Default)]
pub struct FakeEncoder {
    /// How long each image takes, in milliseconds.
    pub delay_ms: Arc<AtomicU64>,
    /// While set, an image being encoded waits (and still sees its cancel flag).
    pub hold: Arc<AtomicBool>,
    /// While set, an image being encoded waits and does not see its cancel flag: a hung card.
    pub hang: Arc<AtomicBool>,
    /// Images it began, finished, and was told to stop.
    pub begun: Arc<AtomicUsize>,
    pub done: Arc<AtomicUsize>,
    pub cancelled: Arc<AtomicUsize>,
    /// Fails (`Some(false)`) or panics (`Some(true)`) on every image while set.
    pub fault: Arc<std::sync::Mutex<Option<bool>>>,
    /// Ends the thread of the encoder at the next image.
    pub end_thread: Arc<AtomicBool>,
    /// Encoders that [`Self::factory`] made, and whether the next ones fail to load.
    pub made: Arc<AtomicUsize>,
    pub fail_load: Arc<AtomicBool>,
    /// While set, a load does not return: a card that hangs in its first call.
    pub hang_load: Arc<AtomicBool>,
}

impl FakeEncoder {
    /// The vectors it gives an image of this id and so many tokens: every value of token `t` is
    /// made of the first two bytes of the id and `t`, so that two images and two tokens differ.
    pub fn vectors(id: &[u8; 32], tokens: usize) -> Vec<u16> {
        let base = u16::from_le_bytes([id[0], id[1]]);
        (0..tokens * IMAGE_VECTOR_WIDTH)
            .map(|i| base.wrapping_add((i / IMAGE_VECTOR_WIDTH) as u16))
            .collect()
    }

    pub fn delay(&self, delay: Duration) {
        self.delay_ms.store(delay.as_millis() as u64, Relaxed);
    }

    /// Makes a clone of this encoder each time the server loads one.
    pub fn factory(&self) -> MakeEncoder {
        let encoder = self.clone();
        Box::new(move || {
            while encoder.hang_load.load(Relaxed) {
                std::thread::sleep(Duration::from_millis(1));
            }
            if encoder.fail_load.load(Relaxed) {
                return Err("the fake encoder was told not to load".into());
            }
            encoder.made.fetch_add(1, Relaxed);
            Ok(Box::new(encoder.clone()) as Box<dyn ImageEncoder>)
        })
    }
}

impl ImageEncoder for FakeEncoder {
    fn encode(
        &mut self,
        image: &PreparedImage,
        out: &mut [u16],
        cancel: &AtomicBool,
    ) -> rllm_runtime::Result<Encoded> {
        if out.len() != image.tokens() * IMAGE_VECTOR_WIDTH {
            return Err(RuntimeError::Invalid(format!(
                "vision output of {} values for {} tokens",
                out.len(),
                image.tokens()
            )));
        }
        self.begun.fetch_add(1, Relaxed);
        if self.end_thread.load(Relaxed) {
            std::panic::resume_unwind(Box::new(EndThread));
        }
        let began = Instant::now();
        let delay = Duration::from_millis(self.delay_ms.load(Relaxed));
        while self.hang.load(Relaxed) {
            std::thread::sleep(Duration::from_millis(1));
        }
        while began.elapsed() < delay || self.hold.load(Relaxed) {
            if self.end_thread.load(Relaxed) {
                std::panic::resume_unwind(Box::new(EndThread));
            }
            if cancel.load(Relaxed) {
                self.cancelled.fetch_add(1, Relaxed);
                return Ok(Encoded::Cancelled);
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        // Read before it panics, so that the lock is not poisoned.
        let fault = *self.fault.lock().unwrap();
        match fault {
            Some(true) => panic!("the fake encoder was told to panic"),
            Some(false) => {
                return Err(RuntimeError::Invalid(
                    "the fake encoder was told to fail".into(),
                ));
            }
            None => {}
        }
        out.copy_from_slice(&Self::vectors(&image.id, image.tokens()));
        self.done.fetch_add(1, Relaxed);
        Ok(Encoded::Done)
    }
}
