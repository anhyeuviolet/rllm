//! Time the service step, then replay its inputs for a verifier that reads every logit.
use super::*;

struct Prompt {
    session: Session,
    past: usize,
    first: u32,
    history: NgramHistory,
    random: Random,
    saved: PinnedHostBuf,
}

impl Prompt {
    fn new(model: &mut Model<'_>, past: usize, row: usize) -> Result<Self> {
        let mut session = model.session(past + (STEPS + 2) * MAX_VERIFY_TOKENS)?;
        let mut random = Random::new(row as u64);
        let prompt = ids(past, row);
        let first =
            model.prefill_and_draw(&prompt, &mut session, &Sampling::default(), &mut random)?;
        let stream = &model.stream;
        let parts = session.recurrent_parts(stream);
        let bytes = parts.iter().map(|(_, (_, len))| len).sum();
        let mut saved = PinnedHostBuf::new(stream.context(), bytes)?;
        let mut offset = 0;
        for (_, (addr, len)) in parts {
            memcpy_dtoh_async(
                saved.as_mut_slice()[offset..offset + len]
                    .as_mut_ptr()
                    .cast(),
                addr,
                len,
                stream,
            )?;
            offset += len;
        }
        stream.synchronize()?;
        let history = session.history.clone();
        Ok(Self {
            session,
            past,
            first,
            random,
            history,
            saved,
        })
    }

    fn restore(&mut self, stream: &CudaStream) -> Result<()> {
        // Full groups only. Later index entries, keys and values are outside the
        // visible prefix and the step overwrites each before it becomes visible.
        assert!(self.past.is_multiple_of(4));
        let mut offset = 0;
        for (_, (addr, len)) in self.session.recurrent_parts(stream) {
            memcpy_htod_async(
                addr,
                self.saved.as_slice()[offset..offset + len].as_ptr().cast(),
                len,
                stream,
            )?;
            offset += len;
        }
        self.session.history = self.history.clone();
        self.session.remaining = self.session.capacity - self.past;
        self.session.advance(0);
        Ok(())
    }
}

// Model::draw can download a full row and discard it on sampling fallback.
// Greedy never takes that path. The verifier gets all rows in one copy.
const LOGIT_SAMPLING: Sampling = Sampling::GREEDY;

fn logits(model: &Model<'_>, rows: usize, host: &mut PinnedHostBuf) -> Result<()> {
    let held = model
        .accel
        .as_ref()
        .and_then(|a| a.held.as_ref())
        .ok_or_else(|| invalid("no verification logits"))?;
    let bytes = rows * VOCAB * 2;
    assert!(bytes <= host.len() && rows <= MAX_ROWS);
    memcpy_dtoh_async(
        host.as_mut_ptr(),
        held.logits.device_ptr(&model.stream).0,
        bytes,
        &model.stream,
    )?;
    model.synchronize()
}

pub(super) struct Bank {
    prompts: Vec<Prompt>,
    out: PinnedHostBuf,
}

impl Bank {
    pub(super) fn new(model: &mut Model<'_>) -> Result<Self> {
        let mut prompts = Vec::new();
        for past in PAST {
            for row in 0..4 {
                prompts.push(Prompt::new(model, past, row)?);
            }
        }
        let out = PinnedHostBuf::new(model.stream.context(), MAX_ROWS * VOCAB * 2)?;
        Ok(Self { prompts, out })
    }

    #[cfg(test)]
    pub(super) fn poison(&mut self) {
        self.out.as_mut_slice().fill(0xff);
    }

    #[cfg(test)]
    pub(super) fn cpu_logits(&self, row: usize) -> Vec<u16> {
        self.out.as_slice()[row * VOCAB * 2..(row + 1) * VOCAB * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| u16::from_ne_bytes(b))
            .collect()
    }

    #[cfg(test)]
    pub(super) fn single(model: &mut Model<'_>) -> Result<Self> {
        Ok(Self {
            prompts: vec![Prompt::new(model, PAST[0], 0)?],
            out: PinnedHostBuf::new(model.stream.context(), MAX_ROWS * VOCAB * 2)?,
        })
    }

    pub(super) fn reset(&mut self, model: &Model<'_>, past: usize, n: usize) -> Result<()> {
        let base = usize::from(past == PAST[1]) * 4;
        for p in &mut self.prompts[base..base + n] {
            p.restore(&model.stream)?;
        }
        model.synchronize()
    }

    pub(super) fn verify(
        &mut self,
        model: &mut Model<'_>,
        past: usize,
        first: &[u32],
        tokens: &[u32],
    ) -> Result<()> {
        let base = usize::from(past == PAST[1]) * 4;
        let rows = feeds(first, tokens);
        let sampling = LOGIT_SAMPLING;
        let mut feeds: Vec<_> = self.prompts[base..base + first.len()]
            .iter_mut()
            .zip(&rows)
            .map(|(p, tokens)| Feed {
                session: &mut p.session,
                random: &mut p.random,
                sampling: &sampling,
                tokens,
            })
            .collect();
        for draw in model.step(&mut feeds) {
            draw?;
        }
        #[cfg(test)]
        {
            let held = model.accel.as_ref().unwrap().held.as_ref().unwrap();
            let count = first.len() + tokens.len();
            let bytes = model.stream.clone_dtoh(&held.input.slice(..count * 4))?;
            let uploaded: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| u32::from_ne_bytes(b))
                .collect();
            assert_eq!(uploaded, rows.concat());
        }
        logits(model, first.len() + tokens.len(), &mut self.out)
    }
}

// The graph emits one batch per depth. The server takes a chain per session.
pub(super) fn feeds(first: &[u32], tokens: &[u32]) -> Vec<Vec<u32>> {
    let n = first.len();
    assert!(tokens.len().is_multiple_of(n));
    first
        .iter()
        .enumerate()
        .map(|(row, &id)| {
            std::iter::once(id)
                .chain(tokens.iter().skip(row).step_by(n).copied())
                .collect()
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Times {
    step_ms: f64,
    logits_ms: f64,
}

fn steps(
    model: &mut Model<'_>,
    prompts: &mut [Prompt],
    tokens: usize,
    count: usize,
    host: &mut PinnedHostBuf,
) -> Result<Times> {
    let sampling = Sampling::default();
    for p in &mut *prompts {
        p.restore(&model.stream)?;
    }
    model.synchronize()?;
    let mut open: Vec<_> = prompts
        .iter_mut()
        .map(|p| (&mut p.session, p.random.clone(), vec![p.first; tokens]))
        .collect();
    let mut replay = Vec::with_capacity(count + 2);
    let step_ms = median_steps(count, || {
        let start = Instant::now();
        let mut feeds: Vec<_> = open
            .iter_mut()
            .map(|(session, random, tokens)| Feed {
                session,
                random,
                tokens,
                sampling: &sampling,
            })
            .collect();
        let drawn = model.step(&mut feeds);
        let ms = elapsed(start);
        replay.push(
            open.iter()
                .map(|(_, _, ids)| ids.clone())
                .collect::<Vec<_>>(),
        );
        for ((_, _, tokens), drawn) in open.iter_mut().zip(drawn) {
            *tokens = drawn?;
        }
        Ok(ms)
    })?;

    // Preserve the default sampler and token sequence of rllm-batch-speed.
    // The replay changes only how we collect the output of each step.
    for p in &mut *prompts {
        p.restore(&model.stream)?;
    }
    model.synchronize()?;
    let rows = prompts.len() * tokens;
    let mut replay = replay.iter();
    let logits_ms = median_steps(count, || {
        let ids = replay.next().unwrap();
        let start = Instant::now();
        let mut feeds: Vec<_> = prompts
            .iter_mut()
            .zip(ids)
            .map(|(p, tokens)| Feed {
                session: &mut p.session,
                random: &mut p.random,
                tokens,
                sampling: &LOGIT_SAMPLING,
            })
            .collect();
        let drawn = model.step(&mut feeds);
        logits(model, rows, host)?;
        let ms = elapsed(start);
        for result in drawn {
            result?;
        }
        Ok(ms)
    })?;
    Ok(Times { step_ms, logits_ms })
}

#[cfg(test)]
pub(super) fn check_restore(model: &mut Model<'_>) -> Result<()> {
    let mut prompts = [Prompt::new(model, 2100, 2)?];
    let mut host = PinnedHostBuf::new(model.stream.context(), 4 * VOCAB * 2)?;
    host.as_mut_slice().fill(0xff);
    steps(model, &mut prompts, 3, 2, &mut host)?;
    for row in 0..3 {
        let bytes = &host.as_slice()[row * VOCAB * 2..(row + 1) * VOCAB * 2];
        let expected = model.step_logits(row)?;
        assert!(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| u16::from_ne_bytes(b))
                .eq(expected),
            "logits replay missed row {row}"
        );
    }
    let expected = model.digest(&prompts[0].session)?;
    steps(model, &mut prompts, 4, 2, &mut host)?;
    steps(model, &mut prompts, 3, 2, &mut host)?;
    assert_eq!(model.digest(&prompts[0].session)?, expected);
    Ok(())
}

#[derive(Clone, Default)]
struct Samples {
    steps: Vec<f64>,
    logits: Vec<f64>,
}

impl Samples {
    fn record(
        &mut self,
        report: &mut Value,
        past: usize,
        sessions: usize,
        tokens: usize,
        times: Times,
    ) {
        self.record_in(table(report, past), past, sessions, tokens, times, "verify");
    }

    fn record_in(
        &mut self,
        dest: &mut Value,
        past: usize,
        sessions: usize,
        tokens: usize,
        times: Times,
        kind: &str,
    ) {
        let key = format!("{sessions}x{tokens}");
        let mut cell = json!({"kind":kind, "past":past,"sessions":sessions,"tokens":tokens,
            "step_ms":times.step_ms,"logits_ms":times.logits_ms});
        let logits = summarize(&mut cell, &mut self.logits, times.logits_ms, "logits_ms");
        let step = summarize(&mut cell, &mut self.steps, times.step_ms, "step_ms");
        cell["sample"] = json!(self.steps.len());
        cell["steps"] = json!(STEPS);
        cell["ms"] = json!(times.step_ms);
        if self.steps.len() == SAMPLES {
            cell["median_ms"] = json!(step);
            cell["range_ms"] = cell["range_step_ms"].clone();
        }
        println!("{cell}");
        dest["step_ms"][&key] = json!(step);
        dest["verify_ms"][&key] = json!(step);
        dest["logits_ms"][&key] = json!(logits);
    }
}

pub(super) fn measure(model: &mut Model<'_>, bank: &mut Bank, report: &mut Value) -> Result<()> {
    let prompts = &mut bank.prompts;
    let mut samples = vec![Samples::default(); 32];
    for pass in 0..SAMPLES {
        for i in order(32, pass) {
            let (past, sessions, tokens) = (PAST[i / 16], i / 4 % 4 + 1, i % 4 + 1);
            let base = i / 16 * 4;
            let times = steps(
                model,
                &mut prompts[base..base + sessions],
                tokens,
                STEPS,
                &mut bank.out,
            )?;
            samples[i].record(report, past, sessions, tokens, times);
        }
    }
    Ok(())
}

pub(super) fn measure_wide(
    model: &mut Model<'_>,
    bank: &mut Bank,
    report: &mut Value,
) -> Result<()> {
    let mut samples = vec![Samples::default(); 16];
    let cells: Vec<_> = PAST
        .into_iter()
        .flat_map(|past| {
            (1..=2).flat_map(move |sessions| (5..=8).map(move |tokens| (past, sessions, tokens)))
        })
        .collect();
    for pass in 0..SAMPLES {
        for i in order(cells.len(), pass) {
            let (past, sessions, tokens) = cells[i];
            let base = usize::from(past == PAST[1]) * 4;
            let times = steps(
                model,
                &mut bank.prompts[base..base + sessions],
                tokens,
                STEPS,
                &mut bank.out,
            )?;
            let wide = report["wide"].as_object_mut().unwrap();
            let dest = if past == PAST[0] {
                &mut wide["at_16k"]
            } else {
                &mut wide["at_88k"]
            };
            samples[i].record_in(dest, past, sessions, tokens, times, "verify_wide");
        }
    }
    Ok(())
}

#[test]
fn both_clocks() {
    let mut report = json!({});
    let mut samples = Samples::default();
    for (step_ms, logits_ms) in [(1., 9.), (4., 6.), (3., 8.), (2., 5.), (5., 7.)] {
        samples.record(&mut report, PAST[0], 4, 4, Times { step_ms, logits_ms });
    }
    let t = &report["at_16k"];
    assert_eq!(t["step_ms"]["4x4"], 3.);
    assert_eq!(t["verify_ms"]["4x4"], 3.);
    assert_eq!(t["logits_ms"]["4x4"], 7.);
}

#[test]
fn no_sampling_fallback() {
    assert_eq!(LOGIT_SAMPLING.temperature, 0.);
}
