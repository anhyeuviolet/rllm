//! Speculative decode: one step reads a token and the drafts after it, and the session keeps only
//! what plain steps would have read.
use super::*;
use crate::attention::{DELTA_JOURNAL_FLOATS_PER_ROW, JOURNAL_WORDS};
use crate::first_token::SAMPLE_KEPT;
use cudarc::driver::{CudaSlice, DeviceRepr, ValidAsZeroBits};

/// Tokens of one session in one window at most: the one that is settled, then the drafts.
pub const MAX_WINDOW: usize = 4;

/// What a test breaks in the next windows.
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Poke {
    Nothing,
    /// The commit leaves out one part of the state.
    Skip(Part),
    /// The commit applies every row to one part of the state.
    Over(Part),
    /// The window fails on the card.
    FailWindow,
    /// This row of the step gave no numbers.
    FailDraw(usize),
    /// The commit fails on the card.
    FailCommit,
    /// The session with this serial number cannot count its tokens.
    FailSettle(u64),
}

/// What a commit writes.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Part {
    Delta,
    Qsa,
    Ple,
}

/// Buffers that only windows use, made by the first one. They lie outside the workspace: recorded
/// plain steps write to the addresses there that were free when they were recorded.
pub(crate) struct WindowHeld {
    input: CudaSlice<u8>,
    commit_input: CudaSlice<u8>,
    accepted: CudaSlice<i32>,
    h_input: PinnedHostBuf,
    h_commit_input: PinnedHostBuf,
    h_accepted: PinnedHostBuf,
    /// By layer, for those of its kind: what a commit needs of every row.
    qkv: Vec<Option<Scratch<u16>>>,
    delta_journal: Vec<Option<CudaSlice<f32>>>,
    qsa_journal: Vec<Option<Scratch<u16>>>,
    ple_normed: Scratch<u16>,
    /// The hidden rows after the last layer.
    pub(super) hidden: CudaSlice<u16>,
    logits: CudaSlice<u16>,
    samples: CudaSlice<u32>,
    h_samples: PinnedHostBuf,
    /// As the graphs of [`Held`], with the free memory of the card that went while each was
    /// recorded. The card gives it in units of some MiB.
    graphs: HashMap<(usize, Regime), (CuGraphExec, u64, usize)>,
    /// By the number of rows, so there are at most [`MAX_ROWS`]. The same with the memory.
    commits: HashMap<usize, (CuGraphExec, usize)>,
    /// Graphs of windows kept at most. Beyond, the one that was not used for the longest time goes.
    pub(super) cap: usize,
    /// Graphs of windows recorded so far, and those that had to go for others or were let go.
    recorded: u64,
    evicted: u64,
    pub(super) steps: u64,
    /// Time spent on recording windows and commits, and of that on commits.
    pub(super) recording: Duration,
    commit_recording: Duration,
    /// Graphs of commits recorded so far, and let go (only in tests).
    commits_recorded: u64,
    commits_evicted: u64,
    /// The most memory that the graphs of windows, and of commits, held at once, as
    /// [`drafting::Graphs::most_bytes`].
    most: [usize; 2],
    #[cfg(test)]
    pub(super) poke: Poke,
    /// What the commit that is recorded now leaves out.
    #[cfg(test)]
    left_out: Vec<Part>,
    /// Time spent so far on the window, the draws and the commit.
    pub(super) times: [Duration; 3],
    /// The first row of every feed of the last window, none for a feed that was refused.
    pub(super) places: Vec<Option<usize>>,
    /// Whether the call waits for the commit.
    #[cfg(test)]
    pub(super) wait: bool,
}

impl WindowHeld {
    fn new(stream: &Arc<CudaStream>, layers: &[Layer]) -> Result<Self> {
        fn rows<T: DeviceRepr + ValidAsZeroBits>(
            stream: &Arc<CudaStream>,
            words: usize,
        ) -> Result<CudaSlice<T>> {
            Ok(stream.alloc_zeros(MAX_ROWS * words)?)
        }
        let ctx = stream.context();
        let (mut qkv, mut delta_journal, mut qsa_journal) = (Vec::new(), Vec::new(), Vec::new());
        for layer in layers {
            let delta = matches!(layer.attention, AttentionWeights::Delta(_));
            let some = |mine: bool, words: usize| -> Result<Option<Scratch<u16>>> {
                mine.then(|| rows(stream, words).map(Into::into))
                    .transpose()
            };
            qkv.push(some(delta, 8192)?);
            qsa_journal.push(some(!delta, JOURNAL_WORDS)?);
            let journal = delta.then(|| rows(stream, DELTA_JOURNAL_FLOATS_PER_ROW));
            delta_journal.push(journal.transpose()?);
        }
        Ok(Self {
            input: stream.alloc_zeros(STEP_BYTES)?,
            commit_input: stream.alloc_zeros(STEP_BYTES)?,
            accepted: rows(stream, 1)?,
            h_input: PinnedHostBuf::new(ctx, STEP_BYTES)?,
            h_commit_input: PinnedHostBuf::new(ctx, STEP_BYTES)?,
            h_accepted: PinnedHostBuf::new(ctx, MAX_ROWS * size_of::<i32>())?,
            qkv,
            delta_journal,
            qsa_journal,
            ple_normed: rows::<u16>(stream, 8192)?.into(),
            hidden: rows(stream, 8192)?,
            logits: rows(stream, VOCAB)?,
            samples: rows(stream, SAMPLE_WORDS)?,
            h_samples: PinnedHostBuf::new(ctx, MAX_ROWS * SAMPLE_WORDS * size_of::<u32>())?,
            graphs: HashMap::new(),
            commits: HashMap::new(),
            cap: MAX_GRAPHS,
            recorded: 0,
            evicted: 0,
            steps: 0,
            recording: Duration::ZERO,
            commit_recording: Duration::ZERO,
            commits_recorded: 0,
            commits_evicted: 0,
            most: [0; 2],
            #[cfg(test)]
            poke: Poke::Nothing,
            #[cfg(test)]
            left_out: Vec::new(),
            times: [Duration::ZERO; 3],
            places: Vec::new(),
            #[cfg(test)]
            wait: true,
        })
    }

    /// Writes the input of a commit. The one before it must be over.
    fn fill_commit(&mut self, input: &StepInput, accepted: [i32; MAX_ROWS]) {
        StepInput::new(self.h_commit_input.as_mut_slice()).commit_of(input, &accepted);
        let words = self.h_accepted.as_mut_slice().as_chunks_mut::<4>().0;
        for (word, k) in words.iter_mut().zip(accepted) {
            *word = k.to_ne_bytes();
        }
    }

    /// Lets the graphs that were not used for the longest time go until at most `most` are left.
    pub(super) fn keep_at_most(&mut self, most: usize) {
        while self.graphs.len() > most {
            let oldest = self.graphs.iter().min_by_key(|(_, (_, used, _))| *used);
            let oldest = *oldest.expect("more than none").0;
            self.graphs.remove(&oldest);
            self.evicted += 1;
        }
    }

    /// What the recorded graphs of windows are: held now, the memory that went for them, recorded
    /// so far and those that went for others.
    pub(super) fn graphs(&self) -> drafting::Graphs {
        drafting::Graphs {
            held: self.graphs.len(),
            bytes: drafting::held_bytes(&self.graphs),
            most_bytes: self.most[0],
            recorded: self.recorded,
            evicted: self.evicted,
            recording: self.recording.saturating_sub(self.commit_recording),
            unrecorded: 0,
        }
    }

    /// The same for the graphs of commits.
    pub(super) fn commit_graphs(&self) -> drafting::Graphs {
        drafting::Graphs {
            held: self.commits.len(),
            bytes: self.commit_bytes(),
            most_bytes: self.most[1],
            recorded: self.commits_recorded,
            evicted: self.commits_evicted,
            recording: self.commit_recording,
            unrecorded: 0,
        }
    }

    fn commit_bytes(&self) -> usize {
        self.commits.values().map(|(_, bytes)| bytes).sum()
    }

    /// What [`WindowHeld::device_bytes`] comes to for these layers, before it exists.
    pub(super) fn bytes_for(layers: &[Layer]) -> usize {
        let delta = layers
            .iter()
            .filter(|l| matches!(l.attention, AttentionWeights::Delta(_)))
            .count();
        let rows = |words: usize| MAX_ROWS * words;
        2 * STEP_BYTES
            + 4 * (rows(1) + rows(SAMPLE_WORDS) + delta * rows(DELTA_JOURNAL_FLOATS_PER_ROW))
            + 2 * (rows(8192) + rows(8192) + rows(VOCAB))
            + 2 * delta * rows(8192)
            + 2 * (layers.len() - delta) * rows(JOURNAL_WORDS)
    }

    /// Lets every recorded graph of windows and commits go.
    #[cfg(test)]
    pub(super) fn clear_graphs(&mut self) {
        self.evicted += self.graphs.len() as u64;
        self.commits_evicted += self.commits.len() as u64;
        self.graphs.clear();
        self.commits.clear();
    }

    /// Bytes on the card, without the recorded graphs.
    #[cfg(test)]
    pub(super) fn device_bytes(&self) -> usize {
        let words =
            |x: &[Option<Scratch<u16>>]| -> usize { x.iter().flatten().map(|x| 2 * x.len()).sum() };
        let journal: usize = self.delta_journal.iter().flatten().map(|x| x.len()).sum();
        self.input.len()
            + self.commit_input.len()
            + 4 * (self.accepted.len() + self.samples.len() + journal)
            + 2 * (self.ple_normed.len() + self.hidden.len() + self.logits.len())
            + words(&self.qkv)
            + words(&self.qsa_journal)
    }
}

/// Law A: draws after each row in turn until a token differs from the next draft, that one
/// included. So `random` moves as in plain steps, and the tokens are theirs.
pub(crate) fn draw_window_rows(
    tokens: &[u32],
    mut draw: impl FnMut(usize) -> Result<u32>,
) -> Result<Vec<u32>> {
    let mut drawn = Vec::new();
    for row in 0..tokens.len() {
        let id = draw(row)?;
        drawn.push(id);
        if tokens.get(row + 1) != Some(&id) {
            break;
        }
    }
    Ok(drawn)
}

/// The token drawn from what `TextOps::sample_rows` left of one row. `logits` reads all of them,
/// for the settings that need them.
pub(crate) fn draw_sample(
    words: &[u8],
    sampling: &Sampling,
    random: &mut Random,
    logits: impl FnOnce() -> Result<Vec<f32>>,
) -> Result<u32> {
    let words = words.as_chunks::<4>().0;
    let word = |i: usize| u32::from_ne_bytes(words[i]);
    if word(2) != 0 {
        return Err(RuntimeError::Invalid(
            "logits are empty or not finite".into(),
        ));
    }
    if sampling.temperature == 0. {
        return Ok(word(1));
    }
    let kept = word(3) as usize;
    let drawn = if sampling.min_p > 0. && kept <= SAMPLE_KEPT {
        let best = f32::from_bits(word(0)) / sampling.temperature.max(0.01);
        let kept = (0..kept)
            .map(|i| (word(4 + i), f32::from_bits(word(4 + SAMPLE_KEPT + i))))
            .collect();
        sampling.draw_from_scaled_candidates(best, kept, random)
    } else {
        sampling.draw(&logits()?, random)
    };
    drawn.map_err(|e| RuntimeError::Invalid(e.0))
}

impl Model<'_> {
    /// As [`Model::step`], but only the first token of a feed is settled. The others, at most
    /// `MAX_WINDOW - 1`, are drafts of the tokens after it. Returns the tokens that plain steps
    /// would draw one by one, up to the first that differs from its draft, or after the last draft.
    /// The session then holds as many of the fed tokens as were drawn. It and `random` are as after
    /// those plain steps, bit for bit. The last token drawn is the next one to feed.
    ///
    /// An error ends only the feed it belongs to, unless the card itself failed. A feed that is
    /// refused leaves its session as it was: one without a token, with too many or with one outside
    /// the vocabulary, and one that has not room for all of its tokens, whether or not the drafts
    /// are right. So near the end of a session the caller feeds fewer drafts. After any other error
    /// the session is broken, as in a plain step.
    ///
    /// The KV of all fed tokens is backed, so after wrong drafts [`Model::kv_pages`] can count more
    /// mapped pages than after plain steps. They come from those set aside for the session when it
    /// opened, its next tokens use them, and they go back when it is dropped.
    pub fn step_window(&mut self, feeds: &mut [Feed<'_>]) -> Vec<Result<Vec<u32>>> {
        let Some(mut accel) = self.accel.take() else {
            return feeds.iter_mut().map(|f| self.window_alone(f)).collect();
        };
        let drawn = self.step_window_on(&mut accel, feeds);
        self.accel = Some(accel);
        drawn
    }

    fn window_alone(&mut self, feed: &mut Feed<'_>) -> Result<Vec<u32>> {
        // All rows, before the first one changes the session: its token would be lost.
        self.check_window(feed)?;
        self.text.check_vocab(&self.embed, feed.tokens, 2048)?;
        let (session, random) = (&mut *feed.session, &mut *feed.random);
        draw_window_rows(feed.tokens, |row| {
            let token = [i64::from(feed.tokens[row])];
            self.forward_draw(&token, session, feed.sampling, random)
        })
    }

    fn check_window(&self, feed: &Feed<'_>) -> Result<()> {
        let (n, room) = (feed.tokens.len(), feed.session.remaining);
        if n == 0 || n > MAX_WINDOW || n > room {
            return Err(RuntimeError::Invalid(format!(
                "a window has 1 to {MAX_WINDOW} tokens and there is room for {room}, not {n}"
            )));
        }
        Ok(())
    }

    fn step_window_on(
        &mut self,
        accel: &mut ResidentAccel,
        feeds: &mut [Feed<'_>],
    ) -> Vec<Result<Vec<u32>>> {
        let mut window = match self.window_held(accel) {
            Ok(window) => window,
            Err(e) => {
                let what = format!("no buffers for a window: {e}");
                let refused = |_: &Feed<'_>| Err(RuntimeError::Invalid(what.clone()));
                return feeds.iter().map(refused).collect();
            }
        };
        let drawn = self.step_window_rows(accel, &mut window, feeds);
        accel.window = Some(window);
        drawn
    }

    /// The buffers of windows, made if there are none. Takes them out of `accel`.
    pub(super) fn window_held(&self, accel: &mut ResidentAccel) -> Result<WindowHeld> {
        if accel.held.is_none() {
            // These take their place in the workspace before any window is recorded. Else a window
            // would write over them, and so over a chunk that waits there for `Model::read`.
            let _guard = self.workspace.enter();
            accel.held = Some(Held::new(&self.stream)?);
        }
        match accel.window.take() {
            Some(window) => Ok(window),
            None => WindowHeld::new(&self.stream, &self.resident),
        }
    }

    fn step_window_rows(
        &mut self,
        accel: &mut ResidentAccel,
        window: &mut WindowHeld,
        feeds: &mut [Feed<'_>],
    ) -> Vec<Result<Vec<u32>>> {
        let _guard = self.workspace.enter();
        let started = Instant::now();
        // The group and the first row of every session that takes part.
        let (mut groups, mut past) = (0, Vec::new());
        let input = StepInput::new(window.h_input.as_mut_slice());
        let places: Vec<Result<(usize, usize)>> = feeds
            .iter_mut()
            .map(|feed| {
                self.check_window(feed)?;
                let (g, first) = (groups, past.len());
                // `fill` steps over the drafts too. `settle` steps over what is accepted.
                let history = feed.session.history.clone();
                let filled = self.fill(input, g, first, feed);
                feed.session.history = history;
                filled?;
                groups += 1;
                past.extend((0..feed.tokens.len()).map(|i| feed.session.len() + i));
                Ok((g, first))
            })
            .collect();
        let input = *input;
        let first = |place: &Result<(usize, usize)>| place.as_ref().ok().map(|(_, first)| *first);
        window.places = places.iter().map(first).collect();
        let rows = past.len();
        if rows == 0 {
            // Every feed was refused.
            let refused = |place: Result<_>| place.map(|_| Vec::new());
            return places.into_iter().map(refused).collect();
        }
        let regime = self.attention.regime(past);
        #[cfg(feature = "profile-live")]
        crate::profile_live::filled(started.elapsed());
        let failed = self
            .launch_window(accel, window, rows, regime)
            .err()
            .map(|e| format!("the window failed: {e}"));
        let launched = Instant::now();
        let mut accepted = [0i32; MAX_ROWS];
        let draw = |(feed, place): (&mut Feed<'_>, Result<(usize, usize)>)| {
            let (g, first) = place?;
            if let Some(what) = &failed {
                return Err(RuntimeError::Invalid(what.clone()));
            }
            let (sampling, random) = (feed.sampling, &mut *feed.random);
            let steer = &feed.session.steer;
            if !steer.is_none() {
                // One row, as `fill` saw to: beside sessions that draft it has a window too.
                let logits = window.logits.slice(first * VOCAB..(first + 1) * VOCAB);
                let id = self.draw_row(logits, steer, sampling, random)?;
                accepted[g] = 1;
                return Ok(vec![id]);
            }
            let drawn = draw_window_rows(feed.tokens, |i| {
                self.draw_window(window, first + i, sampling, random)
            })?;
            accepted[g] = drawn.len() as i32;
            Ok(drawn)
        };
        let mut drawn: Vec<_> = feeds.iter_mut().zip(places).map(draw).collect();
        let finished = Instant::now();
        if drawn.iter().any(Result::is_ok) {
            let failed = self
                .commit_window(window, &input, rows, regime, accepted)
                .err()
                .map(|e| format!("the commit of a window failed: {e}"));
            for (feed, drawn) in feeds.iter_mut().zip(&mut drawn) {
                let Ok(tokens) = drawn else { continue };
                #[cfg(test)]
                if window.poke == Poke::FailSettle(feed.session.serial) {
                    *drawn = Err(RuntimeError::Invalid("poked".into()));
                    continue;
                }
                let settled = match &failed {
                    Some(what) => Err(RuntimeError::Invalid(what.clone())),
                    None => self.settle(feed.session, &feed.tokens[..tokens.len()]),
                };
                if let Err(e) = settled {
                    *drawn = Err(e);
                }
            }
        }
        let parts = [launched - started, finished - launched, finished.elapsed()];
        for (sum, part) in window.times.iter_mut().zip(parts) {
            *sum += part;
        }
        drawn
    }

    /// Counts tokens that a window has committed on the card.
    fn settle(&self, session: &mut Session, tokens: &[u32]) -> Result<()> {
        let ids: Vec<i64> = tokens.iter().map(|&id| i64::from(id)).collect();
        session.history.step(0, &self.manifest.ple_table, &ids)?;
        session.advance(tokens.len());
        session.broken = false;
        Ok(())
    }

    fn launch_window(
        &mut self,
        accel: &mut ResidentAccel,
        window: &mut WindowHeld,
        rows: usize,
        regime: Regime,
    ) -> Result<()> {
        let stream = self.stream.clone();
        // As in `launch_step`: one by one, because a mark inside of a graph is recorded once.
        #[cfg(feature = "profile-live")]
        if crate::profile_live::on() {
            window.steps += 1;
            crate::profile_live::begin(&stream, &accel.aux_branch, rows)?;
            self.record_window_step(accel, window, rows, regime)?;
            crate::profile_live::end();
            stream.synchronize()?;
            #[cfg(test)]
            if window.poke == Poke::FailWindow {
                return Err(RuntimeError::Invalid("poked".into()));
            }
            stream.context().check_err()?;
            return crate::profile_live::drain(true);
        }
        let key = (rows, regime);
        if !window.graphs.contains_key(&key) {
            let started = Instant::now();
            stream.synchronize()?;
            accel.aux_branch.stream.synchronize()?;
            window.keep_at_most(window.cap.max(1) - 1);
            let free = stream.context().mem_get_info()?.0;
            let graph = CuGraphExec::capture(&stream, || {
                self.record_window_step(accel, window, rows, regime)
            })?;
            let bytes = free.saturating_sub(stream.context().mem_get_info()?.0);
            window.graphs.insert(key, (graph, 0, bytes));
            window.recording += started.elapsed();
            window.recorded += 1;
            window.most[0] = window.most[0].max(drafting::held_bytes(&window.graphs));
        }
        window.steps += 1;
        let (graph, used, _) = window.graphs.get_mut(&key).expect("recorded above");
        *used = window.steps;
        graph.launch(&stream)?;
        stream.synchronize()?;
        #[cfg(test)]
        if window.poke == Poke::FailWindow {
            return Err(RuntimeError::Invalid("poked".into()));
        }
        Ok(stream.context().check_err()?)
    }

    /// Applies the first `accepted[g]` rows of every group `g` of the window `input` to the state
    /// of its session.
    fn commit_window(
        &mut self,
        window: &mut WindowHeld,
        input: &StepInput,
        rows: usize,
        regime: Regime,
        accepted: [i32; MAX_ROWS],
    ) -> Result<()> {
        #[cfg(test)]
        match window.poke {
            Poke::FailCommit => return Err(RuntimeError::Invalid("poked".into())),
            Poke::Skip(part) | Poke::Over(part) => {
                let mut others = vec![Part::Delta, Part::Qsa, Part::Ple];
                others.retain(|&p| p != part);
                self.commit_without(window, input, rows, regime, accepted, vec![part])?;
                if window.poke == Poke::Over(part) {
                    self.commit_without(window, input, rows, regime, input.counts(), others)?;
                }
                return Ok(());
            }
            _ => {}
        }
        window.fill_commit(input, accepted);
        let stream = self.stream.clone();
        if !window.commits.contains_key(&rows) {
            let started = Instant::now();
            let free = stream.context().mem_get_info()?.0;
            let graph =
                CuGraphExec::capture(&stream, || self.record_window_commit(window, rows, regime))?;
            let bytes = free.saturating_sub(stream.context().mem_get_info()?.0);
            window.commits.insert(rows, (graph, bytes));
            // One reading for both, so that the part is never more than the whole.
            let took = started.elapsed();
            window.recording += took;
            window.commit_recording += took;
            window.commits_recorded += 1;
            window.most[1] = window.most[1].max(window.commit_bytes());
        }
        window.commits[&rows].0.launch(&stream)?;
        #[cfg(test)]
        if !window.wait {
            return Ok(());
        }
        stream.synchronize()?;
        Ok(stream.context().check_err()?)
    }

    /// A commit that is not recorded and leaves something out.
    #[cfg(test)]
    fn commit_without(
        &mut self,
        window: &mut WindowHeld,
        input: &StepInput,
        rows: usize,
        regime: Regime,
        accepted: [i32; MAX_ROWS],
        left_out: Vec<Part>,
    ) -> Result<()> {
        window.fill_commit(input, accepted);
        window.left_out = left_out;
        let done = self.record_window_commit(window, rows, regime);
        window.left_out.clear();
        done?;
        Ok(self.stream.synchronize()?)
    }

    /// As `record_step`, with the kernels that keep a journal instead of the recurrent state.
    fn record_window_step(
        &mut self,
        accel: &mut ResidentAccel,
        window: &mut WindowHeld,
        rows: usize,
        regime: Regime,
    ) -> Result<()> {
        memcpy_htod_async(
            window.input.device_ptr(&self.stream).0,
            window.h_input.as_ptr(),
            STEP_BYTES,
            &self.stream,
        )?;
        // Its own name: round_profile.py tells a window from a plain step by it.
        live!(main, self.stream, "window_upload");
        let step = Step::new(&window.input, rows, regime);
        let aux = &mut accel.aux_branch;
        let mut x = self.text.embedding_rows(&self.embed, &step, 2048)?;
        let ple = self
            .ple
            .scale_raw_view(step.ple(), self.pool.loaded().ple.weight_scale_bf16())?;
        live!(main, self.stream, "embed");
        let ple_layer = self.manifest.config.ple_layer();
        let mut next = None;
        for (i, pair) in self.resident.iter().enumerate() {
            if i == ple_layer {
                #[cfg(feature = "profile-live")]
                crate::profile_live::line_up(aux, &self.stream, "wait_main_ple")?;
                let (update, normed) = self.ple.forward_window_rows(&ple, &x, &step, aux)?;
                live!(aux, aux.stream, "ple");
                let mut kept = window.ple_normed.write().slice_mut(..rows * 8192);
                self.stream.memcpy_dtod(&*normed, &mut kept)?;
                x = self.decoder.add(&x, &update)?;
                live!(main, self.stream, "ple");
            }
            let layer = &pair.decoder;
            let a = match next.take() {
                Some(a) => a,
                None => self.decoder.hyper_rows(&x, &layer.attn, aux)?,
            };
            let block = match &pair.attention {
                AttentionWeights::Delta(w) => self.attention.delta_window(
                    &a.mixed,
                    w,
                    &step,
                    i,
                    aux,
                    window.qkv[i].as_mut().expect("a DeltaNet layer"),
                    window.delta_journal[i].as_mut().expect("a DeltaNet layer"),
                )?,
                AttentionWeights::Qsa(w) => self.attention.qsa_rows_window(
                    &a.mixed,
                    w,
                    &step,
                    i,
                    aux,
                    window.qsa_journal[i].as_mut().expect("a QSA layer"),
                )?,
            };
            let m = self.decoder.residual_and_hyper_prequant_rows(
                x.write(),
                &block,
                &a.injection,
                &layer.mlp,
                aux,
            )?;
            let moe = self.decoder.sparse_moe_rows(&m, layer, aux)?;
            match self.resident.get(i + 1) {
                Some(after) if i + 1 != ple_layer => {
                    next = Some(self.decoder.residual_and_hyper_rows(
                        x.write(),
                        &moe,
                        &m.injection,
                        &after.decoder.attn,
                        aux,
                    )?);
                }
                _ => {
                    self.decoder
                        .residual_in_place(x.write(), &moe, &m.injection)?;
                    live!(main, self.stream, "residual");
                }
            }
        }
        let mut hidden = window.hidden.slice_mut(..rows * 8192);
        self.stream.memcpy_dtod(&*x, &mut hidden)?;
        let head = Head::of(&self.head)?;
        let mut norm = crate::workspace::uninit::<u16>(&self.stream, rows * 8192)?;
        let (stream, out) = (&self.stream, norm.write());
        self.text
            .rms_norm_rows(stream, &x, &head.norm, out, 2048, self.eps, rows)?;
        let mixed = self.text.final_mixer_rows(&norm, &head.down, &head.up)?;
        self.text
            .lm_head_rows(&mixed, &head.lm_head, 2048, &mut window.logits)?;
        live!(main, self.stream, "head");
        let logits = window.logits.slice(..rows * VOCAB);
        self.text.sample_rows(logits, &step, &mut window.samples)?;
        live!(main, self.stream, "sample");
        memcpy_dtoh_async(
            window.h_samples.as_mut_ptr(),
            window.samples.device_ptr(&self.stream).0,
            rows * SAMPLE_WORDS * size_of::<u32>(),
            &self.stream,
        )
    }

    /// The commit of a window of `rows` rows. It is the same for every `regime`.
    fn record_window_commit(
        &mut self,
        window: &mut WindowHeld,
        rows: usize,
        regime: Regime,
    ) -> Result<()> {
        memcpy_htod_async(
            window.commit_input.device_ptr(&self.stream).0,
            window.h_commit_input.as_ptr(),
            STEP_BYTES,
            &self.stream,
        )?;
        memcpy_htod_async(
            window.accepted.device_ptr(&self.stream).0,
            window.h_accepted.as_ptr(),
            MAX_ROWS * size_of::<i32>(),
            &self.stream,
        )?;
        let step = Step::new(&window.commit_input, rows, regime);
        #[cfg(test)]
        let left_out = |part| window.left_out.contains(&part);
        for (i, pair) in self.resident.iter().enumerate() {
            #[cfg(test)]
            if left_out(match &pair.attention {
                AttentionWeights::Delta(_) => Part::Delta,
                AttentionWeights::Qsa(_) => Part::Qsa,
            }) {
                continue;
            }
            match &pair.attention {
                AttentionWeights::Delta(_) => self.attention.delta_commit(
                    window.qkv[i].as_ref().expect("a DeltaNet layer"),
                    &step,
                    i,
                    &window.accepted,
                    window.delta_journal[i].as_ref().expect("a DeltaNet layer"),
                )?,
                AttentionWeights::Qsa(_) => self.attention.qsa_commit_rows(
                    &step,
                    i,
                    window.qsa_journal[i].as_ref().expect("a QSA layer"),
                )?,
            }
        }
        #[cfg(test)]
        if left_out(Part::Ple) {
            return Ok(());
        }
        self.ple
            .conv_commit_rows(&window.ple_normed, &step, &window.accepted)
    }

    /// The token drawn after one row of the last window.
    fn draw_window(
        &self,
        held: &WindowHeld,
        row: usize,
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<u32> {
        #[cfg(test)]
        if held.poke == Poke::FailDraw(row) {
            return Err(RuntimeError::Invalid("poked".into()));
        }
        let bytes = SAMPLE_WORDS * size_of::<u32>();
        let words = &held.h_samples.as_slice()[row * bytes..(row + 1) * bytes];
        draw_sample(words, sampling, random, || {
            let logits = held.logits.slice(row * VOCAB..(row + 1) * VOCAB);
            let logits = self.stream.clone_dtoh(&logits)?;
            Ok(logits.iter().map(|&v| bf16_to_f32(v)).collect())
        })
    }
}
