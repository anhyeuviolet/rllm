//! Times the path of the service on both of its streams. Compiled out of production and acceptance
//! builds.
//!
//! The `live!` marks end a labelled piece of work on one stream. They count between [`begin`] and
//! [`end`], one frame per prompt chunk or decode step, so the same code can also run without them.
//! A label `wait_aux_*` on the main stream is the time it stood at a join. A label `wait_main_*` on
//! the auxiliary stream is the time it had nothing to do until the next fork. The block of the PLE
//! is one label on either stream, its join included. A prompt of one chunk takes another path
//! and has no frame.
//!
//! A decode step runs its kernels one by one here: a mark inside a recorded graph would be recorded
//! once and never again. Its kernels are small, so compare `host_ms`, the time the host took to
//! launch a step, with the sum of the main stream. Where they are close the card waited for
//! launches. That says nothing about a chunk of a prompt: there the queue of commands is full, so
//! the host is the one that waits, and `host_ms` follows the card.
//!
//! The labels only pick what is worth working on. A gain counts when `step_ms` of a build without
//! this feature shows it.
use crate::{Result, exec::AuxBranch};
use cudarc::driver::{CudaEvent, CudaStream, sys::CUevent_flags};
use serde_json::{Value, json};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, VecDeque},
    time::{Duration, Instant},
};

const MAIN: usize = 0;
const AUX: usize = 1;

struct Frame {
    rows: usize,
    started: Instant,
    host_ms: f64,
    /// What the host did for the step before it launched the first kernel.
    fill_ms: f64,
    marks: [Vec<(&'static str, CudaEvent)>; 2],
}

#[derive(Default)]
struct Recorder {
    /// Events of frames that were read. A chunk needs more than a thousand.
    free: Vec<CudaEvent>,
    open: Option<Frame>,
    closed: VecDeque<Frame>,
}

thread_local! {
    static ON: Cell<bool> = const { Cell::new(true) };
    static FILL_MS: Cell<f64> = const { Cell::new(0.) };
    static RECORDER: RefCell<Recorder> = RefCell::default();
    #[cfg(test)]
    static REPORTS: RefCell<Vec<(usize, Value)>> = const { RefCell::new(Vec::new()) };
}

impl Recorder {
    fn mark(&mut self, side: usize, stream: &CudaStream, label: &'static str) -> Result<()> {
        let Some(frame) = &mut self.open else {
            return Ok(());
        };
        let event = match self.free.pop() {
            Some(event) => event,
            None => (stream.context()).new_event(Some(CUevent_flags::CU_EVENT_DEFAULT))?,
        };
        event.record(stream)?;
        frame.marks[side].push((label, event));
        Ok(())
    }

    fn reuse(&mut self, frame: Frame) {
        let events = frame.marks.into_iter().flatten().map(|(_, event)| event);
        self.free.extend(events);
    }

    /// Milliseconds per label and stream.
    fn read(&mut self, frame: Frame) -> Result<(usize, Value)> {
        let start = Instant::now();
        let mut sums = [BTreeMap::new(), BTreeMap::new()];
        for (sums, marks) in sums.iter_mut().zip(&frame.marks) {
            for pair in marks.windows(2) {
                *sums.entry(pair[1].0).or_insert(0.) += pair[0].1.elapsed_ms(&pair[1].1)?;
            }
        }
        let (rows, host_ms, fill_ms) = (frame.rows, frame.host_ms, frame.fill_ms);
        self.reuse(frame);
        // Reading thousands of events takes the host a while, which is not part of a step.
        let read_ms = start.elapsed().as_secs_f64() * 1e3;
        let [main, aux] = sums;
        let report = json!({
            "fill_ms": fill_ms, "host_ms": host_ms, "read_ms": read_ms, "main": main, "aux": aux
        });
        Ok((rows, report))
    }
}

/// Whether frames are taken on this thread.
pub(crate) fn on() -> bool {
    ON.get()
}

pub(crate) fn main(stream: &CudaStream, label: &'static str) -> Result<()> {
    RECORDER.with_borrow_mut(|r| r.mark(MAIN, stream, label))
}
pub(crate) fn aux(stream: &CudaStream, label: &'static str) -> Result<()> {
    RECORDER.with_borrow_mut(|r| r.mark(AUX, stream, label))
}

/// Makes the auxiliary stream wait for a block that forks by itself and has no marks, so that the
/// time until the main stream gets there counts as a wait and not as work of the block.
pub(crate) fn line_up(branch: &AuxBranch, stream: &CudaStream, label: &'static str) -> Result<()> {
    if RECORDER.with_borrow(|r| r.open.is_none()) {
        return Ok(());
    }
    branch.fork(stream)?;
    aux(&branch.stream, label)
}

/// The time the host took to fill the input of the next frame. Only a window says it.
pub(crate) fn filled(took: Duration) {
    if on() {
        FILL_MS.set(took.as_secs_f64() * 1e3);
    }
}

/// Opens a frame of `rows` tokens. One that a failed call left open is dropped.
pub(crate) fn begin(stream: &CudaStream, branch: &AuxBranch, rows: usize) -> Result<()> {
    let fill_ms = FILL_MS.take();
    RECORDER.with_borrow_mut(|r| {
        if let Some(stale) = r.open.take() {
            r.reuse(stale);
        }
        r.open = on().then(|| Frame {
            rows,
            started: Instant::now(),
            host_ms: 0.,
            fill_ms,
            marks: Default::default(),
        });
    });
    main(stream, "start")?;
    aux(&branch.stream, "start")
}

/// Closes the frame. Its events are read later, so that chunks of a prompt still overlap.
pub(crate) fn end() {
    RECORDER.with_borrow_mut(|r| {
        if let Some(mut frame) = r.open.take() {
            frame.host_ms = frame.started.elapsed().as_secs_f64() * 1e3;
            r.closed.push_back(frame);
        }
    });
}

/// Prints the frames that the card is done with, or with `wait` all of them.
pub(crate) fn drain(wait: bool) -> Result<()> {
    RECORDER.with_borrow_mut(|r| {
        while let Some(frame) = r.closed.front() {
            if !wait {
                for marks in &frame.marks {
                    if let Some((_, last)) = marks.last()
                        && !last.try_is_complete()?
                    {
                        return Ok(());
                    }
                }
            }
            let frame = r.closed.pop_front().expect("a frame is there");
            let (rows, report) = r.read(frame)?;
            // Not to stderr: docker does not keep the order between the two.
            println!("LIVE {rows} {report}");
            #[cfg(test)]
            REPORTS.with_borrow_mut(|all| all.push((rows, report)));
        }
        Ok(())
    })
}

/// Gives back every event. The next model may live in another context.
pub(crate) fn clear() {
    RECORDER.take();
}

/// Runs `f` without taking frames: decode steps are recorded graphs again.
#[cfg(test)]
pub(crate) fn without<T>(f: impl FnOnce() -> T) -> T {
    ON.set(false);
    let out = f();
    ON.set(true);
    out
}

/// The frames printed since the last call.
#[cfg(test)]
pub(crate) fn reports() -> Vec<(usize, Value)> {
    REPORTS.take()
}
