//! Requests that arrive without pause must not keep the running ones from their steps, and a cancel
//! must not wait behind them.
#[allow(dead_code)]
mod common;

use common::*;
use rllm_runtime::engine::RequestFlags;
use rllm_server::{
    engine_thread::{EngineHandle, Generation},
    request::{Prompt, Request, Timing},
};
use rllm_text::sampler::Sampling;
use std::{
    sync::{
        Arc,
        atomic::{
            AtomicBool, AtomicU64,
            Ordering::{Relaxed, SeqCst},
        },
    },
    time::{Duration, Instant},
};

/// One step of the made-up model.
const STEP: Duration = Duration::from_millis(5);
/// Clients that ask again as soon as they are refused.
const CLIENTS: usize = 256;

fn request(tokens: usize, max_tokens: usize) -> Request {
    Request {
        prompt: Prompt {
            tokens: vec![65; tokens],
            shared: None,
            thinking: false,
            flags: RequestFlags::default(),
            timing: Timing::default(),
            images: Vec::new(),
            holds: Vec::new(),
            place: None,
        },
        max_tokens,
        sampling: Sampling::default(),
        seed: 1,
        stop: Vec::new(),
        ignore_eos: true,
        min_tokens: 0,
        form: None,
        one_call: false,
        extras: Default::default(),
        penalties: None,
    }
}

struct Flood {
    stop: Arc<AtomicBool>,
    /// Requests answered so far, most of them with "too many are waiting".
    asked: Arc<AtomicU64>,
    clients: Vec<tokio::task::JoinHandle<()>>,
}

impl Flood {
    fn start(engine: &EngineHandle) -> Self {
        let (stop, asked) = (Arc::<AtomicBool>::default(), Arc::<AtomicU64>::default());
        let client = |_| {
            let (engine, stop, asked) = (engine.clone(), stop.clone(), asked.clone());
            tokio::spawn(async move {
                while !stop.load(Relaxed) {
                    // One that is taken is dropped at once, which sends a cancel.
                    drop(engine.submit(request(4, 4)).await);
                    asked.fetch_add(1, Relaxed);
                }
            })
        };
        let clients = (0..CLIENTS).map(client).collect();
        Self {
            stop,
            asked,
            clients,
        }
    }
    async fn end(self) -> u64 {
        self.stop.store(true, SeqCst);
        for client in self.clients {
            client.await.unwrap();
        }
        self.asked.load(SeqCst)
    }
}

/// Slices that `running` gets in `time`.
async fn slices(running: &mut Generation, time: Duration) -> usize {
    let until = tokio::time::Instant::now() + time;
    let mut count = 0;
    while let Ok(slice) = tokio::time::timeout_at(until, running.next()).await {
        slice.unwrap();
        count += 1;
    }
    count
}

#[test]
fn requests_without_pause_stop_neither_the_steps_nor_a_cancel() {
    let mut setup = Setup {
        sessions: 1,
        context: 100_000,
        queue: 1,
        ..Setup::default()
    };
    let engine = engine(&mut setup, |model| model.draw_time = STEP);
    let handle = engine.handle.clone();
    let metrics = engine.metrics.clone();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let time = Duration::from_secs(1);
    runtime.block_on(async {
        while handle.check().is_err() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
        let mut running = handle.submit(request(4, 50_000)).await.unwrap();
        let alone = slices(&mut running, time).await;

        let flood = Flood::start(&handle);
        tokio::time::sleep(Duration::from_millis(100)).await;
        let _ = slices(&mut running, Duration::from_millis(1)).await;
        // The running request holds one page more after each step, and each refused one counts.
        let held = || metrics.kv_pages[0].load(SeqCst);
        let refused = || metrics.rejected.load(SeqCst);
        let before = (held(), refused());
        let beside = slices(&mut running, time).await;
        let (steps, commands) = (held() - before.0, refused() - before.1);

        // How long the engine works on for a client that left.
        assert!(held() > 0);
        let left = Instant::now();
        drop(running);
        while held() > 8 && left.elapsed() < Duration::from_secs(5) {
            tokio::time::sleep(Duration::from_micros(200)).await;
        }
        let cancel = left.elapsed();
        let asked = flood.end().await;
        println!(
            "FLOOD clients={CLIENTS} step_ms={} slices alone={alone} beside={beside} \
             steps={steps} refused={commands} cancel_ms={:.2} asked={asked}",
            STEP.as_millis(),
            cancel.as_secs_f64() * 1e3
        );
        // How many slices come in a second hangs on the machine. How many requests come between
        // two steps does not: at most those of the limit, and one that waited before it.
        assert!(steps > 0 && beside > 0, "no step beside the requests");
        assert!(
            commands <= 33 * steps,
            "{commands} requests in {steps} steps"
        );
        // Two steps, and the time of a busy machine.
        assert!(cancel < STEP * 40, "a cancel took {cancel:?}");
    });
    drop(runtime);
    handle.shutdown();
    handle.join(engine.thread).unwrap();
    assert_eq!(engine.left.recv().unwrap(), (0, 0));
}
