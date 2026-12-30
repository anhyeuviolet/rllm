//! Whole drafts in one recorded graph, and prompts read for the MTP layer alone.
//!
//! The layer has no other after it. So of a settled position it needs the key, the value and the
//! index for later, and nothing else unless a guess goes on from that position. A prompt and all
//! but the last row of a draft are therefore read up to those three, without attention or experts.
//!
//! The model settles rows in one step and learns the token after the last of them only when it
//! draws. Until a draft or [`Mtp::catch_up`] reads them they wait in a buffer on the card.
use super::*;
use crate::{
    attention::mtp::Last,
    first_token::BEST_WORDS,
    step::{LAYER_STEP_BYTES, LayerInput},
};
use cudarc::driver::{CudaFunction, LaunchConfig, PushKernelArg};

/// Rows of one session that can wait at most.
pub(crate) const WAITING: usize = MAX_ROWS;
/// The rows of the first step, their last ones, then those of every later step.
const STEPS: usize = 2 + MTP_DEPTH - 1;
const IDS_BYTES: usize = MAX_ROWS * size_of::<u32>();
const FROM_AT: usize = STEPS * LAYER_STEP_BYTES;
const LAST_AT: usize = FROM_AT + IDS_BYTES;
const INPUT_BYTES: usize = LAST_AT + IDS_BYTES;

/// What a recorded graph is made for. Everything else is data on the card.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Shape {
    /// Settled rows of all sessions.
    rows: usize,
    /// Sessions that take part in each step. Those that draft deeper come first.
    steps: [usize; MTP_DEPTH],
    /// What the last rows of those sessions need, in every step.
    regime: Regime,
}

/// Rows of the model that a session has not read yet.
#[derive(Default)]
pub(crate) struct Waiting {
    /// The first of them, in the part of the buffer that belongs to the session.
    from: usize,
    pub(crate) rows: usize,
    /// The tokens after them. The one after the last row may not be known yet.
    tokens: Vec<u32>,
}

/// One session's part of [`Mtp::guess`].
pub struct Guess<'a> {
    pub session: &'a mut MtpSession,
    /// Tokens to guess, 1 to [`MTP_DEPTH`].
    pub depth: usize,
}

/// One session's part of a launch.
struct Part<'a> {
    session: &'a mut MtpSession,
    /// The next waiting rows, so many of them.
    rows: usize,
    depth: usize,
}

/// Buffers that only recorded drafts use. They lie outside the workspace of the model, as those of
/// windows do: recorded steps write to the addresses there that were free when they were recorded.
pub(crate) struct Drafts {
    input: CudaSlice<u8>,
    h_input: PinnedHostBuf,
    /// What `best_rows` gave after every step, [`MAX_ROWS`] rows each.
    best: CudaSlice<u32>,
    h_best: PinnedHostBuf,
    /// [`WAITING`] rows of the model for every session.
    waiting: CudaSlice<u16>,
    next_ids: CudaFunction,
    /// As the graphs of [`Held`], with the free memory of the card that went while each was
    /// recorded.
    graphs: HashMap<Shape, (CuGraphExec, u64, usize)>,
    launches: u64,
    recording: Duration,
    /// Graphs kept at most. Beyond, the one that was not used for the longest time goes.
    pub(crate) cap: usize,
    /// Graphs recorded so far, and those that had to go for others or were let go.
    recorded: u64,
    evicted: u64,
    /// The most memory that they held at once, as [`super::super::drafting::Graphs::most_bytes`].
    most: usize,
    /// Shapes that came once, and were launched without a graph then.
    seen: std::collections::HashSet<Shape>,
    unrecorded: u64,
    unrecorded_time: Duration,
    /// Shapes as before: of every number of rows and depths, each recorded the first time. For
    /// measurements against them.
    pub(crate) as_before: bool,
    /// Positions that the sessions hold at most.
    capacity: usize,
    /// Every shape that came, for tests.
    #[cfg(test)]
    all: std::collections::HashSet<Shape>,
    /// The streams after the layer, by step.
    #[cfg(test)]
    streams: Vec<CudaSlice<u16>>,
    /// Leaves out the head, to time the rest. The guesses are whatever was there.
    #[cfg(test)]
    headless: bool,
}

impl Drafts {
    fn new(stream: &Arc<CudaStream>, sessions: usize, capacity: usize) -> Result<Self> {
        let ctx = stream.context();
        let info = rllm_cuda::GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
        let ptx =
            rllm_cuda::compile_cuda_source(include_str!("draft.cu"), info.compute_capability)?;
        let best = MTP_DEPTH * MAX_ROWS * BEST_WORDS;
        Ok(Self {
            input: stream.alloc_zeros(INPUT_BYTES)?,
            h_input: PinnedHostBuf::new(ctx, INPUT_BYTES)?,
            best: stream.alloc_zeros(best)?,
            h_best: PinnedHostBuf::new(ctx, best * size_of::<u32>())?,
            waiting: stream.alloc_zeros(sessions * WAITING * WIDTH)?,
            next_ids: ctx.load_module(ptx)?.load_function("next_ids")?,
            graphs: HashMap::new(),
            launches: 0,
            recording: Duration::ZERO,
            cap: MAX_GRAPHS,
            recorded: 0,
            evicted: 0,
            most: 0,
            seen: Default::default(),
            unrecorded: 0,
            unrecorded_time: Duration::ZERO,
            as_before: false,
            capacity,
            #[cfg(test)]
            all: Default::default(),
            #[cfg(test)]
            streams: (0..MTP_DEPTH)
                .map(|_| stream.alloc_zeros(MAX_ROWS * WIDTH))
                .collect::<std::result::Result<_, _>>()?,
            #[cfg(test)]
            headless: false,
        })
    }

    /// Lets every recorded graph go, and counts them as gone. Only tests do.
    #[cfg(test)]
    fn let_go(&mut self) {
        self.evicted += self.graphs.len() as u64;
        self.graphs.clear();
    }

    /// Bytes on the card, without the recorded graphs.
    fn device_bytes(&self) -> usize {
        self.input.len() + 4 * self.best.len() + 2 * self.waiting.len()
    }

    /// The same before they exist, for `sessions` sessions.
    pub(crate) fn bytes_for(sessions: usize) -> usize {
        INPUT_BYTES + 4 * MTP_DEPTH * MAX_ROWS * BEST_WORDS + 2 * sessions * WAITING * WIDTH
    }

    /// The `i`-th step on the host.
    fn step(&mut self, i: usize) -> &mut LayerInput {
        let bytes = &mut self.h_input.as_mut_slice()[i * LAYER_STEP_BYTES..];
        LayerInput::of(&mut bytes[..LAYER_STEP_BYTES])
    }

    /// Writes word `i` of the array at `at` on the host.
    fn put(&mut self, at: usize, i: usize, word: usize) {
        let at = at + i * size_of::<u32>();
        let bytes = &mut self.h_input.as_mut_slice()[at..at + size_of::<u32>()];
        bytes.copy_from_slice(&(word as u32).to_ne_bytes());
    }

    /// Writes the rows of `parts`, which are sorted by depth, and backs their keys and values.
    fn fill(&mut self, model: &Model<'_>, parts: &[Part<'_>]) -> Result<Shape> {
        let mut shape = Shape {
            rows: 0,
            steps: [0; MTP_DEPTH],
            regime: model.attention.regime([]),
        };
        let steps = self.h_input.as_mut_slice();
        let steps = steps.as_chunks_mut::<LAYER_STEP_BYTES>().0.iter_mut();
        for step in steps.take(STEPS) {
            // Without the groups of the launch before.
            LayerInput::new(step);
        }
        let mut last = Vec::new();
        for (g, part) in parts.iter().enumerate() {
            let (session, first) = (&*part.session, shape.rows);
            let (cache, waiting) = (&session.cache, &session.waiting);
            session.grow(cache.past + part.rows)?;
            let state = cache.pointers(&model.stream);
            let place = session.pages.slot() * WAITING + waiting.from;
            for i in 0..part.rows {
                self.put(FROM_AT, first + i, place + i);
            }
            let input = self.step(0);
            input.group(g, first, part.rows);
            input.state(0, g, &state);
            for i in 0..part.rows {
                input.id[first + i] = waiting.tokens[i];
                let at = session.positions(cache.past + i, 1)[0];
                place_row(model, input, first + i, cache.past + i, at);
            }
            shape.rows += part.rows;
            if part.depth == 0 {
                continue;
            }
            // Every later step sees what the last row saw, from one position further on each.
            self.put(LAST_AT, g, first + part.rows - 1);
            let seen = cache.past + part.rows - 1;
            last.push(seen);
            for (ahead, sessions) in shape.steps.iter_mut().enumerate().take(part.depth) {
                let input = self.step(1 + ahead);
                input.group(g, g, 1);
                input.state(0, g, &state);
                let at = session.positions(seen + ahead, 1)[0];
                place_row(model, input, g, seen, at);
                *sessions += 1;
            }
        }
        // The kernels of every kind of row and the scores of the longest session: each kernel skips
        // the rows of the others, and a row scores alike with room for more groups. So the regime
        // stays one as the sessions grow, at the price of launches that skip all their rows.
        if !last.is_empty() && !self.as_before {
            let longest = self.capacity.saturating_sub(1);
            last.extend(
                [0, 256, 2_048, longest]
                    .into_iter()
                    .filter(|&p| p <= longest),
            );
        }
        shape.regime = model.attention.regime(last);
        Ok(shape)
    }

    /// The guesses of the session at place `g` in the last launch.
    fn guesses(&self, g: usize, depth: usize) -> Result<Vec<u32>> {
        let words = self.h_best.as_slice().as_chunks::<4>().0;
        let guess = |step: usize| {
            let row = &words[(step * MAX_ROWS + g) * BEST_WORDS..][..BEST_WORDS];
            let (id, bad) = (u32::from_ne_bytes(row[1]), u32::from_ne_bytes(row[2]));
            if bad != 0 || id as usize >= VOCAB {
                return Err(invalid("the logits of the MTP layer are not finite"));
            }
            Ok(id)
        };
        (0..depth).map(guess).collect()
    }
}

/// Words of the input on the card.
fn ids(input: &CudaSlice<u8>, at: usize, n: usize) -> CudaView<'_, u32> {
    let bytes = input.slice(at..at + IDS_BYTES);
    // SAFETY: any bytes are integers, and all of these arrays start at a multiple of four.
    unsafe { bytes.transmute::<u32>(n) }.expect("at most MAX_ROWS words")
}

#[cfg(test)]
impl Mtp {
    /// The streams after step `step` of the last draft, of the session at place `g` by depth.
    pub(crate) fn last_streams(
        &self,
        model: &Model<'_>,
        step: usize,
        g: usize,
    ) -> Result<Vec<u16>> {
        let drafts = self.drafts.as_ref().expect("a draft ran");
        let row = drafts.streams[step].slice(g * WIDTH..(g + 1) * WIDTH);
        Ok(model.stream.clone_dtoh(&row)?)
    }

    /// The four words of the best token after step `step` of the last draft, as above.
    pub(crate) fn last_best(&self, step: usize, g: usize) -> [u32; BEST_WORDS] {
        let drafts = self.drafts.as_ref().expect("a draft ran");
        let words = drafts.h_best.as_slice().as_chunks::<4>().0;
        let row = &words[(step * MAX_ROWS + g) * BEST_WORDS..];
        std::array::from_fn(|i| u32::from_ne_bytes(row[i]))
    }

    /// The rows of a session that wait.
    pub(crate) fn kept_rows(&self, model: &Model<'_>, session: &MtpSession) -> Result<Vec<u16>> {
        let drafts = self.drafts.as_ref().expect("rows were kept");
        let from = (session.pages.slot() * WAITING + session.waiting.from) * WIDTH;
        let rows = drafts
            .waiting
            .slice(from..from + session.waiting.rows * WIDTH);
        Ok(model.stream.clone_dtoh(&rows)?)
    }

    /// Makes the last waiting row of a session one without numbers.
    pub(crate) fn spoil(&mut self, model: &Model<'_>, session: &MtpSession) -> Result<()> {
        let drafts = self.drafts.as_mut().expect("rows were kept");
        let waiting = &session.waiting;
        let end = session.pages.slot() * WAITING + waiting.from + waiting.rows;
        let mut row = (drafts.waiting).slice_mut((end - 1) * WIDTH..end * WIDTH);
        Ok(model.stream.memcpy_htod(&[0x7fc0u16; WIDTH], &mut row)?)
    }

    /// Later drafts read another head.
    pub(crate) fn use_head(&mut self, model: &Model<'_>, head: DraftHead) -> Result<()> {
        if let Some(drafts) = &mut self.drafts {
            drafts.let_go();
        }
        self.small = None;
        self.small = Self::small_head(model, head)?;
        Ok(())
    }

    /// Lets every recorded draft go, and forgets every shape that came.
    pub(crate) fn clear_graphs(&mut self) {
        if let Some(drafts) = &mut self.drafts {
            drafts.let_go();
            drafts.seen.clear();
            drafts.all.clear();
        }
    }

    /// Drafts take the shapes of before from now on: every number of rows and every set of depths
    /// a shape of its own, recorded the first time.
    pub(crate) fn shapes_as_before(&mut self, model: &Model<'_>, on: bool) -> Result<()> {
        let mut drafts = self.take_drafts(model)?;
        drafts.as_before = on;
        self.drafts = Some(drafts);
        self.clear_graphs();
        Ok(())
    }

    /// The fields of every shape that came since the graphs were cleared: rows, the sessions of each
    /// step, and the regime.
    pub(crate) fn shapes(&self) -> Vec<(usize, [usize; MTP_DEPTH], String)> {
        let drafts = self.drafts.as_ref();
        let all = drafts.into_iter().flat_map(|d| d.all.iter());
        all.map(|s| (s.rows, s.steps, format!("{:?}", s.regime)))
            .collect()
    }

    /// Later drafts come without a head, to time the rest. Their guesses are what was there.
    pub(crate) fn leave_out_the_head(&mut self, out: bool) {
        let drafts = self.drafts.as_mut().expect("rows were kept");
        drafts.headless = out;
        drafts.let_go();
    }
}

/// Row `row` of a step sees what is up to `seen`, and turns by the position `at`
/// ([`MtpSession::positions`]).
fn place_row(model: &Model<'_>, input: &mut LayerInput, row: usize, seen: usize, at: [usize; 3]) {
    let (cos, sin) = model.attention.rotary_step_at(at);
    input.past[row] = seen as i32;
    input.cos[row].copy_from_slice(&cos);
    input.sin[row].copy_from_slice(&sin);
}

impl MtpSession {
    /// Settled positions that it knows of, those that it has read and those that wait.
    pub fn settled(&self) -> usize {
        self.cache.past + self.waiting.rows
    }

    /// Whether a read failed, and the session is of no use any more.
    pub fn is_broken(&self) -> bool {
        self.broken
    }

    pub(crate) fn fail(&mut self) {
        self.broken = true;
    }

    /// Refuses to go on for a session of the model with `len` positions if it did not follow it.
    pub(crate) fn check_behind(&self, len: usize) -> Result<()> {
        if self.broken {
            return Err(invalid("the MTP session failed before"));
        }
        if self.settled() != len {
            return Err(invalid(format!(
                "the MTP session followed {} positions, not the {len} of the session",
                self.settled()
            )));
        }
        Ok(())
    }

    /// Backs the keys and values of the first `positions` positions.
    fn grow(&self, positions: usize) -> Result<()> {
        #[cfg(test)]
        if self.starved {
            return Err(invalid("no page, as a test asked for"));
        }
        self.pages.grow(positions)
    }

    /// Refuses a session that has not the places, or cannot get the pages, for all the positions
    /// that it followed. So a launch for many sessions finds the pages of all of them there.
    pub(crate) fn check_places(&self) -> Result<()> {
        let capacity = self.cache.capacity;
        if self.settled() > capacity {
            return Err(invalid(format!(
                "an MTP session of {capacity} positions has no room for {}",
                self.settled()
            )));
        }
        self.grow(self.settled())
    }

    /// Positions that it can read at most.
    pub(crate) fn capacity(&self) -> usize {
        self.cache.capacity
    }

    /// Rows whose next token is known.
    fn ready(&self) -> usize {
        self.waiting.tokens.len()
    }

    /// Rows that can still wait before the others have to be read.
    pub(crate) fn room(&self) -> usize {
        WAITING - self.waiting.from - self.waiting.rows
    }

    /// Its cache holds the positions before `len` but for the last one, whose row waits.
    pub(crate) fn restored(&mut self, len: usize) {
        self.cache.past = len - 1;
        let rows = 1;
        self.waiting = Waiting {
            rows,
            ..Waiting::default()
        };
    }

    /// The next row waits at the place that [`Mtp::place`] gave.
    pub(crate) fn placed(&mut self) {
        self.waiting.rows += 1;
    }

    /// The token after the last settled position, which nobody knew until now.
    pub(crate) fn follow(&mut self, token: u32) {
        if self.waiting.tokens.len() < self.waiting.rows {
            self.waiting.tokens.push(token);
        }
    }
}

impl Mtp {
    fn take_drafts(&mut self, model: &Model<'_>) -> Result<Drafts> {
        match self.drafts.take() {
            Some(drafts) => Ok(drafts),
            None => Drafts::new(&model.stream, self.sessions, self.capacity),
        }
    }

    /// Time that rounds took so far.
    pub fn times(&self) -> RoundTimes {
        self.times
    }

    /// Time spent on recording drafts, which is part of the drafts that needed it.
    pub fn recording(&self) -> Duration {
        let drafts = self.drafts.as_ref();
        drafts.map_or(Duration::ZERO, |drafts| drafts.recording)
    }

    /// Recorded graphs held now, and the memory of the card that went while they were recorded. The
    /// card gives it in units of some MiB.
    pub fn graphs(&self) -> [usize; 2] {
        let graphs = self.draft_graphs();
        [graphs.held, graphs.bytes]
    }

    /// What the recorded graphs of drafts are, as [`super::super::drafting::Graphs`] says.
    pub(crate) fn draft_graphs(&self) -> super::super::drafting::Graphs {
        let drafts = self.drafts.as_ref();
        drafts.map_or_else(Default::default, |drafts| super::super::drafting::Graphs {
            held: drafts.graphs.len(),
            bytes: super::super::drafting::held_bytes(&drafts.graphs),
            most_bytes: drafts.most,
            recorded: drafts.recorded,
            evicted: drafts.evicted,
            recording: drafts.recording,
            unrecorded: drafts.unrecorded,
        })
    }

    /// Launches of drafts so far that ran without a graph, the first time their shape came.
    pub(crate) fn unrecorded(&self) -> u64 {
        self.drafts.as_ref().map_or(0, |drafts| drafts.unrecorded)
    }

    /// Keeps at most `cap` recorded drafts from now on, at least one.
    pub(crate) fn cap_graphs(&mut self, model: &Model<'_>, cap: usize) -> Result<()> {
        let mut drafts = self.take_drafts(model)?;
        drafts.cap = cap.max(1);
        while drafts.graphs.len() > drafts.cap {
            let oldest = drafts.graphs.iter().min_by_key(|(_, (_, used, _))| *used);
            let oldest = *oldest.expect("more than the cap").0;
            drafts.graphs.remove(&oldest);
            drafts.evicted += 1;
        }
        self.drafts = Some(drafts);
        Ok(())
    }

    /// Bytes on the card of the weights with the copy of the `lm_head`, of all pages, and of the
    /// buffers, without those of a session.
    pub fn card_bytes(&self) -> [usize; 3] {
        let pages = self.kv.pages()[3] * kv::PAGE as usize;
        let drafts = self.drafts.as_ref().map_or(0, Drafts::device_bytes);
        let buffers = 4 * self.streams.len() + drafts;
        [
            self.weight_bytes as usize + self.head_bytes(),
            pages,
            buffers,
        ]
    }

    /// Bytes on the card of the copy of the `lm_head`, if drafts read one.
    pub fn head_bytes(&self) -> usize {
        self.small.as_ref().map_or(0, SmallHead::device_bytes)
    }

    /// Keeps the next settled rows of the model, `[rows, 8192]`, for the next read. `tokens` are
    /// those after the rows. The one after the last row may be missing, and
    /// [`MtpSession::follow`] brings it.
    pub(crate) fn keep(
        &mut self,
        model: &Model<'_>,
        session: &mut MtpSession,
        hidden: &CudaView<'_, u16>,
        tokens: &[u32],
    ) -> Result<()> {
        let rows = hidden.len() / WIDTH;
        let waiting = &session.waiting;
        if session.broken
            || waiting.tokens.len() != waiting.rows
            || !(rows.saturating_sub(1)..=rows).contains(&tokens.len())
            || rows > session.room()
        {
            return Err(invalid(format!(
                "{rows} rows with {} tokens cannot wait after {} others with {}",
                tokens.len(),
                waiting.rows,
                waiting.tokens.len()
            )));
        }
        model.text.check_vocab(&model.embed, tokens, H)?;
        let at = (session.pages.slot() * WAITING + waiting.from + waiting.rows) * WIDTH;
        let mut drafts = self.take_drafts(model)?;
        let mut place = drafts.waiting.slice_mut(at..at + rows * WIDTH);
        let copied = model.stream.memcpy_dtod(hidden, &mut place);
        self.drafts = Some(drafts);
        copied?;
        session.waiting.rows += rows;
        session.waiting.tokens.extend_from_slice(tokens);
        Ok(())
    }

    /// Reads the waiting rows whose next token is known, but for the last `leave` of each session.
    pub(crate) fn catch_up(
        &mut self,
        model: &mut Model<'_>,
        sessions: &mut [&mut MtpSession],
        leave: usize,
    ) -> Result<()> {
        loop {
            let (mut parts, mut room) = (Vec::new(), MAX_ROWS);
            for session in &mut *sessions {
                let rows = session.ready().saturating_sub(leave).min(room);
                room -= rows;
                if rows > 0 {
                    let session = &mut **session;
                    let depth = 0;
                    parts.push(Part {
                        session,
                        rows,
                        depth,
                    });
                }
            }
            if parts.is_empty() {
                return Ok(());
            }
            let rows: usize = parts.iter().map(|part| part.rows).sum();
            self.launch(model, &mut parts)?;
            self.caught_up += rows as u64;
        }
    }

    /// Reads all waiting rows and guesses the next tokens of every session, in one launch with the
    /// ids, streams and state of [`Mtp::draft`], but for the ids if a copy of the `lm_head` guesses.
    /// The token after the last row must be known. An error ends only the guess it belongs to,
    /// unless the card itself failed.
    pub fn guess(
        &mut self,
        model: &mut Model<'_>,
        feeds: &mut [Guess<'_>],
    ) -> Vec<Result<Vec<u32>>> {
        let mut out: Vec<Result<Vec<u32>>> = feeds.iter().map(Self::check_guess).collect();
        let fine = feeds
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| out[*i].is_ok());
        let mut fine: Vec<(usize, &mut Guess<'_>)> = fine.collect();
        if fine.is_empty() {
            return out;
        }
        // Deeper ones first, the others in their order.
        fine.sort_by_key(|(_, feed)| std::cmp::Reverse(feed.depth));
        match self.guess_sorted(model, &mut fine) {
            Ok(guessed) => {
                for ((i, _), guess) in fine.into_iter().zip(guessed) {
                    out[i] = guess;
                }
            }
            Err(e) => {
                let what = format!("the draft failed: {e}");
                for (i, feed) in fine {
                    feed.session.broken = true;
                    out[i] = Err(invalid(what.clone()));
                }
            }
        }
        out
    }

    fn check_guess(feed: &Guess<'_>) -> Result<Vec<u32>> {
        let (session, depth) = (&*feed.session, feed.depth);
        if session.broken {
            return Err(invalid("the MTP session failed before"));
        }
        if !(1..=MTP_DEPTH).contains(&depth) {
            return Err(invalid(format!("a draft of {depth} tokens")));
        }
        let waiting = &session.waiting;
        if waiting.rows == 0 || waiting.tokens.len() != waiting.rows {
            return Err(invalid(format!(
                "a draft goes on from a settled row and the token after it, not from {} rows and {} tokens",
                waiting.rows,
                waiting.tokens.len()
            )));
        }
        session.check_places()?;
        Ok(Vec::new())
    }

    /// `guess` for feeds that were checked and are sorted by depth.
    fn guess_sorted(
        &mut self,
        model: &mut Model<'_>,
        feeds: &mut [(usize, &mut Guess<'_>)],
    ) -> Result<Vec<Result<Vec<u32>>>> {
        if feeds.len() > MAX_ROWS {
            return Err(invalid(format!("{} sessions in one draft", feeds.len())));
        }
        // No more rows than one round settles, which keeps the number of shapes small.
        let waiting = feeds.iter().map(|(_, feed)| feed.session.waiting.rows);
        let (sum, most) = waiting.fold((0, 0), |(sum, most), n| (sum + n, n.max(most)));
        // Several sessions read all their rows but the last apart, and all of them draft as deep
        // as the deepest: what one does not need of that it does not read. So a draft of several
        // sessions has the shape of their number and of one depth, and what differs from round to
        // round is data. A row reads alike in any launch, and a later step writes nothing.
        let as_before = self.drafts.as_ref().is_some_and(|d| d.as_before);
        let several = feeds.len() > 1 && !as_before;
        if most > MTP_ROWS || sum > MAX_ROWS || (several && most > 1) {
            let mut sessions: Vec<_> = feeds.iter_mut().map(|(_, f)| &mut *f.session).collect();
            self.catch_up(model, &mut sessions, 1)?;
        }
        let deepest = feeds.iter().map(|(_, feed)| feed.depth).max().unwrap_or(0);
        let own: Vec<usize> = feeds.iter().map(|(_, feed)| feed.depth).collect();
        let mut parts: Vec<_> = feeds
            .iter_mut()
            .map(|(_, feed)| Part {
                rows: feed.session.waiting.rows,
                depth: if several { deepest } else { feed.depth },
                session: &mut *feed.session,
            })
            .collect();
        self.launch(model, &mut parts)?;
        let drafts = self.drafts.as_ref().expect("a draft ran");
        Ok(own
            .into_iter()
            .enumerate()
            .map(|(g, depth)| drafts.guesses(g, depth))
            .collect())
    }

    /// Reads the rows of `parts`, which are sorted by depth, and drafts. Waits for the card.
    fn launch(&mut self, model: &mut Model<'_>, parts: &mut [Part<'_>]) -> Result<()> {
        let mut accel =
            (model.accel.take()).ok_or_else(|| invalid("the MTP layer needs a resident model"))?;
        let mut drafts = match self.take_drafts(model) {
            Ok(drafts) => drafts,
            Err(e) => {
                model.accel = Some(accel);
                return Err(e);
            }
        };
        for part in &mut *parts {
            let session = &mut *part.session;
            (session.broken, session.rows, session.ahead) = (true, 0, 0);
        }
        let launched = self.launch_on(model, &mut accel, &mut drafts, parts);
        model.accel = Some(accel);
        self.drafts = Some(drafts);
        launched?;
        for part in parts {
            let session = &mut *part.session;
            session.cache.past += part.rows;
            let waiting = &mut session.waiting;
            waiting.tokens.drain(..part.rows);
            waiting.rows -= part.rows;
            waiting.from = if waiting.rows == 0 {
                0
            } else {
                waiting.from + part.rows
            };
            session.broken = false;
        }
        Ok(())
    }

    fn launch_on(
        &self,
        model: &mut Model<'_>,
        accel: &mut ResidentAccel,
        drafts: &mut Drafts,
        parts: &[Part<'_>],
    ) -> Result<()> {
        let _guard = model.workspace.enter();
        let shape = drafts.fill(model, parts)?;
        #[cfg(test)]
        drafts.all.insert(shape);
        let stream = model.stream.clone();
        if !drafts.graphs.contains_key(&shape) {
            let started = Instant::now();
            if accel.held.is_none() {
                // They take their place in the workspace before any draft is recorded, as before
                // the first window.
                accel.held = Some(Held::new(&stream)?);
            }
            // A shape is recorded the second time it comes. The first time the same launches run
            // one by one: the same bits, a little slower, and no graph for one that never comes back.
            if !drafts.as_before && drafts.seen.insert(shape) {
                self.record(model, &mut accel.aux_branch, drafts, shape)?;
                stream.synchronize()?;
                accel.aux_branch.stream.synchronize()?;
                drafts.unrecorded += 1;
                drafts.unrecorded_time += started.elapsed();
                return Ok(stream.context().check_err()?);
            }
            stream.synchronize()?;
            accel.aux_branch.stream.synchronize()?;
            while drafts.graphs.len() >= drafts.cap.max(1) {
                let oldest = drafts.graphs.iter().min_by_key(|(_, (_, used, _))| *used);
                let oldest = *oldest.expect("the cache is full").0;
                drafts.graphs.remove(&oldest);
                drafts.evicted += 1;
            }
            let free = stream.context().mem_get_info()?.0;
            let graph = CuGraphExec::capture(&stream, || {
                self.record(model, &mut accel.aux_branch, drafts, shape)
            })?;
            let bytes = free.saturating_sub(stream.context().mem_get_info()?.0);
            drafts.graphs.insert(shape, (graph, 0, bytes));
            drafts.recording += started.elapsed();
            drafts.recorded += 1;
            let held = super::super::drafting::held_bytes(&drafts.graphs);
            drafts.most = drafts.most.max(held);
        }
        drafts.launches += 1;
        let (graph, used, _) = drafts.graphs.get_mut(&shape).expect("recorded above");
        *used = drafts.launches;
        graph.launch(&stream)?;
        stream.synchronize()?;
        Ok(stream.context().check_err()?)
    }

    /// Everything a draft does on the card, from the host buffers and back.
    fn record(
        &self,
        model: &mut Model<'_>,
        aux: &mut AuxBranch,
        drafts: &mut Drafts,
        shape: Shape,
    ) -> Result<()> {
        let stream = model.stream.clone();
        memcpy_htod_async(
            drafts.input.device_ptr(&stream).0,
            drafts.h_input.as_ptr(),
            INPUT_BYTES,
            &stream,
        )?;
        let (n, mut sessions) = (shape.rows, shape.steps[0]);
        let step = |i, rows| Step::of_layer(&drafts.input, i, rows, shape.regime);
        let (layer, w) = (&self.weights.layer, &self.weights.attention);
        let gather = |model: &Model<'_>, x: &CudaSlice<u16>, places: usize, rows, width| {
            let places = ids(&drafts.input, places, rows);
            model.text.embedding_device_ids(x, places, rows, width)
        };
        let hidden = gather(model, &drafts.waiting, FROM_AT, n, WIDTH)?;
        // The tokens after waiting rows read their embedding, also with a layer that sees images: a
        // stub, which changes drafts only (the vectors would have to be on the card for the graph).
        // Rows wait with their next token known when a read ends in a piece of at most MTP_ROWS + 1
        // tokens after a border of 2,048 (`read_behind`). The chat template puts at least
        // `<|vision_end|><|im_end|>\n<|im_start|>assistant\n` after the last image, so an image
        // token reaches here only in a read that ends that close to it: then those rows turn by (T,
        // H, W) and read the embedding of `<|image_pad|>`, as the default reads them.
        let mut x = self.fuse_ids(model, ids(&drafts.input, 0, n), &hidden, true, &[])?;
        drop(hidden);
        let mut a = model.decoder.hyper_rows(&x, &layer.attn, aux)?;
        if sessions == 0 {
            let all = step(0, n);
            model.attention.mtp_first(&a.mixed, w, &all, None, aux)?;
            return Ok(());
        }
        // From the last row of every session on. With one row each those are all rows.
        let mut mixed = None;
        if sessions < n {
            x = gather(model, &x, LAST_AT, sessions, WIDTH)?;
            a.injection = gather(model, &a.injection, LAST_AT, sessions, 4)?;
            mixed = Some(gather(model, &a.mixed, LAST_AT, sessions, H)?);
        }
        let stride = model.attention.budget() + 3;
        let mut picks = workspace::uninit::<i32>(&stream, sessions * stride)?;
        let last = Last {
            x: mixed.as_ref().unwrap_or(&a.mixed),
            step: &step(1, sessions),
            places: (mixed.as_ref()).map(|_| ids(&drafts.input, LAST_AT, sessions)),
        };
        let (all, last) = (step(0, n), Some((last, picks.write())));
        let block = model.attention.mtp_first(&a.mixed, w, &all, last, aux)?;
        let mut block = block.expect("some rows attend");
        drop(mixed);
        for i in 0..MTP_DEPTH {
            let m = model.decoder.residual_and_hyper_prequant_rows(
                x.write(),
                &block,
                &a.injection,
                &layer.mlp,
                aux,
            )?;
            let moe = model.decoder.sparse_moe_rows(&m, layer, aux)?;
            model
                .decoder
                .residual_in_place(x.write(), &moe, &m.injection)?;
            drop((m, moe));
            #[cfg(test)]
            stream.memcpy_dtod(&*x, &mut drafts.streams[i].slice_mut(..x.len()))?;
            let best = i * MAX_ROWS * BEST_WORDS;
            let mut best = drafts.best.slice_mut(best..best + sessions * BEST_WORDS);
            #[cfg(test)]
            let headless = drafts.headless;
            #[cfg(not(test))]
            let headless = false;
            if !headless {
                self.best_of(model, &x, &mut best)?;
            }
            let next = shape.steps.get(i + 1).copied().unwrap_or(0);
            if next == 0 {
                break;
            }
            let best = best.into_view();
            let mut guessed = workspace::uninit::<u32>(&stream, next)?;
            let vocab = VOCAB as u32;
            let mut launch = stream.launch_builder(&drafts.next_ids);
            launch.arg(&best).arg(guessed.write()).arg(&vocab);
            // SAFETY: a thread reads the four words of its row and writes its token.
            unsafe {
                launch.launch(LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (next as u32, 1, 1),
                    shared_mem_bytes: 0,
                })?;
            }
            if next < sessions {
                x = copy(&stream, &x.slice(..next * WIDTH))?;
                sessions = next;
            }
            x = self.fuse_ids(model, guessed.slice(..), &x, true, &[])?;
            a = model.decoder.hyper_rows(&x, &layer.attn, aux)?;
            let step = Step::of_layer(&drafts.input, 2 + i, sessions, shape.regime);
            block = model.attention.mtp_later(&a.mixed, w, &step, &picks)?;
        }
        memcpy_dtoh_async(
            drafts.h_best.as_mut_ptr(),
            drafts.best.device_ptr(&stream).0,
            drafts.best.len() * size_of::<u32>(),
            &stream,
        )
    }

    /// The best token after each row of streams, as `best_rows` writes it.
    fn best_of(
        &self,
        model: &mut Model<'_>,
        x: &CudaSlice<u16>,
        best: &mut cudarc::driver::CudaViewMut<'_, u32>,
    ) -> Result<()> {
        if let Some(small) = &self.small {
            let single = self.single(model, x)?;
            let lm_head = &Head::of(&model.head)?.lm_head;
            return small.best_rows(&model.stream, lm_head, &single, best);
        }
        let rows = x.len() / WIDTH;
        let (_, logits) = self.head(model, x)?;
        model
            .text
            .best_rows(&logits.slice(..), rows, BEST_WORDS, best)
    }

    /// Has the buffers of recorded drafts ready before anything needs them.
    pub(crate) fn prepare(&mut self, model: &Model<'_>) -> Result<()> {
        let drafts = self.take_drafts(model)?;
        self.drafts = Some(drafts);
        Ok(())
    }

    /// Where the next settled row of `session` is to wait, whose own next token is not known yet.
    /// Whoever writes it there says so with [`MtpSession::placed`].
    pub(crate) fn place(&mut self, model: &Model<'_>, session: &MtpSession) -> Result<u64> {
        let waiting = &session.waiting;
        if session.broken || waiting.tokens.len() != waiting.rows || session.room() == 0 {
            return Err(invalid(format!(
                "no row can wait after {} others with {}",
                waiting.rows,
                waiting.tokens.len()
            )));
        }
        self.prepare(model)?;
        let (first, bytes) = self.waiting_row(&model.stream, session)?;
        Ok(first + (waiting.rows * bytes) as u64)
    }

    /// Address and size of the first row of a session that waits, or of where it goes.
    pub(crate) fn waiting_row(
        &self,
        stream: &CudaStream,
        session: &MtpSession,
    ) -> Result<(u64, usize)> {
        let drafts = self.drafts.as_ref();
        let drafts = drafts.ok_or_else(|| invalid("no row of the MTP layer waits"))?;
        let at = (session.pages.slot() * WAITING + session.waiting.from) * WIDTH;
        let row = drafts.waiting.slice(at..at + WIDTH);
        Ok((row.device_ptr(stream).0, WIDTH * size_of::<u16>()))
    }

    /// Reads a chunk of a prompt behind the model, which gave the hidden rows `x` for it. `rope` are
    /// the cosines and the sines of the chunk. As in [`Mtp::read_step`], more than [`MTP_ROWS`]
    /// rows take the kernels of a prompt.
    ///
    /// The last row always waits, also when the token after the chunk is known: the next chunk
    /// reads it in front of its own rows. So what is read up to the end of a chunk depends on no
    /// later token, and can be kept for prompts that go on in another way.
    pub(crate) fn read_behind(
        &mut self,
        model: &mut Model<'_>,
        aux: &mut AuxBranch,
        session: &mut MtpSession,
        x: &CudaSlice<u16>,
        chunk: &[u32],
        (cos, sin): (CudaView<'_, u16>, CudaView<'_, u16>),
    ) -> Result<()> {
        #[cfg(test)]
        if let Some(log) = &mut self.log {
            log.push(model.stream.clone_dtoh(x)?);
        }
        let (n, ahead) = (chunk.len(), session.waiting.rows);
        // The rows whose next token is known.
        let read = ahead + n - 1;
        if read <= MTP_ROWS {
            return self.keep(model, session, &x.slice(..), &chunk[1..]);
        }
        let stream = model.stream.clone();
        // The rows of the chunk behind the one that waited.
        let behind = |from: CudaView<'_, u16>, width: usize| -> Result<Scratch<u16>> {
            let mut to = workspace::uninit::<u16>(&stream, read * width)?;
            let mut own = to.write().slice_mut(ahead * width..);
            stream.memcpy_dtod(&from.slice(..(n - 1) * width), &mut own)?;
            Ok(to)
        };
        let (mut hidden, mut cos, mut sin) = (
            behind(x.slice(..), WIDTH)?,
            behind(cos, 64)?,
            behind(sin, 64)?,
        );
        if ahead > 0 {
            let at = (session.pages.slot() * WAITING + session.waiting.from) * WIDTH;
            let drafts = self.drafts.as_ref().expect("a row waits there");
            stream.memcpy_dtod(
                &drafts.waiting.slice(at..at + ahead * WIDTH),
                &mut hidden.write().slice_mut(..ahead * WIDTH),
            )?;
            let at = session.positions(session.cache.past, ahead);
            let (c, s) = rotary_at(&at, model.attention.theta);
            stream.memcpy_htod(&c, &mut cos.write().slice_mut(..ahead * 64))?;
            stream.memcpy_htod(&s, &mut sin.write().slice_mut(..ahead * 64))?;
        }
        let rope = RopeViews {
            cos: cos.slice(..),
            sin: sin.slice(..),
            past: session.cache.past,
            len: read,
        };
        let mut tokens = std::mem::take(&mut session.waiting).tokens;
        tokens.extend_from_slice(&chunk[1..]);
        self.follow_chunk(model, aux, session, &tokens, &hidden, &rope)?;
        self.keep(model, session, &x.slice((n - 1) * WIDTH..), &[])
    }

    /// Reads a piece of a prompt as [`Mtp::read_chunk`] does, bit for bit, and gives nothing. The
    /// positions `rope` turns are those that the session reads next.
    pub(crate) fn follow_chunk(
        &self,
        model: &mut Model<'_>,
        aux: &mut AuxBranch,
        session: &mut MtpSession,
        tokens: &[u32],
        hidden: &CudaSlice<u16>,
        rope: &RopeViews<'_>,
    ) -> Result<()> {
        Self::check(model, session, tokens, hidden, 0)?;
        session.pages.grow(session.cache.past + tokens.len())?;
        session.broken = true;
        (session.rows, session.ahead) = (0, 0);
        let images = super::image_rows(session, session.cache.past + 1, tokens.len());
        let x = self.fuse(model, tokens, hidden, false, &images)?;
        let (attn, w) = (&self.weights.layer.attn, &self.weights.attention);
        let a = model.decoder.hyper_with_aux(&x, attn, Some(&mut *aux))?;
        let cache = &mut session.cache;
        model.attention.mtp_chunk(&a.mixed, w, cache, rope, aux)?;
        session.broken = false;
        Ok(())
    }
}
