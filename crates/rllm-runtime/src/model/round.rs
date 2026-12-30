//! Rounds of speculative decode: the MTP layer drafts, a window of the model checks the drafts, and
//! the rows that the window settled go back to the MTP layer.
use super::{
    drafting::Stage,
    mtp::{Guess, MTP_DEPTH, Mtp, MtpSession},
    *,
};
use crate::attention::rotary_at;
use cudarc::driver::CudaSlice;

const WIDTH: usize = 8192;

/// The MTP layer behind one read of a prompt. Whatever fails in it ends the following and nothing
/// else: the model reads on without it.
pub(super) struct Follower<'a> {
    mtp: &'a mut Mtp,
    session: &'a mut MtpSession,
    /// The first failure, and where it was.
    pub(super) fault: Option<(Stage, RuntimeError)>,
}

/// One session's part of a round.
pub struct Turn<'a> {
    pub session: &'a mut Session,
    /// What the MTP layer has of the session. Without, as at depth 0.
    pub drafter: Option<&'a mut MtpSession>,
    /// The token that was drawn last, which the session has not read.
    pub token: u32,
    /// Tokens to draft, at most [`MTP_DEPTH`]. At 0 the MTP layer reads nothing for now: it catches
    /// up in one go before the next draft, or when no more rows can wait.
    pub depth: usize,
    /// The answer takes no more tokens than these, at least one.
    pub most: usize,
    /// Tokens that end the answer.
    pub end: &'a [u32],
    pub sampling: &'a Sampling,
    pub random: &'a mut Random,
}

/// What a round gave one session.
#[derive(Debug)]
pub struct Drawn {
    /// The next tokens of the answer, those that plain steps would draw. All but the last were
    /// drafts, and the session has read them. The last one is the `token` of the next round.
    pub tokens: Vec<u32>,
    /// Drafts that the model checked.
    pub drafted: usize,
    /// Whether the last token is one of those that end the answer. The session is where plain steps
    /// leave it: a token that would end the answer is never fed.
    pub ended: bool,
    /// Why the MTP layer gave up on this session, once. The answer goes on without drafts.
    pub fault: Option<RuntimeError>,
}

/// Time that rounds took so far.
#[derive(Debug, Clone, Copy, Default)]
pub struct RoundTimes {
    /// The drafts, with the rows that the MTP layer read for them.
    pub draft: Duration,
    /// Everything.
    pub all: Duration,
}

/// What one round took, for who chooses the depths of the next one.
#[derive(Debug, Clone, Copy, Default)]
pub struct RoundReport {
    /// The reading of waiting rows by sessions that did not draft.
    pub catch_up: Duration,
    /// The drafts, with the rows that were read for them.
    pub draft: Duration,
    /// The window or the plain step, with the draws after it.
    pub model: Duration,
    /// The commit of a window. Zero after a plain step.
    pub commit: Duration,
    /// Everything, the rows that go back to the MTP layer and the rest on the host too.
    pub all: Duration,
    /// Whether it was a plain step, because no draft was left to check.
    pub plain: bool,
    /// Whether a graph was recorded in it, or a draft ran without one the first time its shape came.
    /// Then its times say nothing about other rounds.
    pub recorded: bool,
    /// Rows of the window or the step.
    pub rows: usize,
    /// The drafts that were launched: the steps of the deepest, and the tokens of all sessions.
    pub guessed: [usize; 2],
}

impl<'a> Follower<'a> {
    pub(super) fn new(mtp: &'a mut Mtp, session: &'a mut MtpSession) -> Self {
        let fault = None;
        Self {
            mtp,
            session,
            fault,
        }
    }

    /// Runs a part of the following, unless one has failed before.
    pub(super) fn run<T>(
        &mut self,
        at: Stage,
        part: impl FnOnce(&mut Mtp, &mut MtpSession) -> Result<T>,
    ) -> Option<T> {
        if self.session.is_broken() {
            return None;
        }
        match part(self.mtp, self.session) {
            Ok(done) => Some(done),
            Err(e) => {
                self.session.fail();
                self.fault.get_or_insert((at, e));
                None
            }
        }
    }

    /// Refuses what the MTP layer cannot follow, before the model reads a chunk that begins with
    /// `next`.
    fn check(own: &MtpSession, model: &Model<'_>, session: &Session, next: u32) -> Result<()> {
        let refuse = |what: &str| Err(RuntimeError::Invalid(format!("the MTP layer {what}")));
        if model.accel.is_none() {
            return refuse("needs a resident model");
        }
        own.check_behind(session.len())?;
        let (own, all) = (own.capacity(), session.capacity);
        if own < all {
            return refuse(&format!(
                "has a session of {own} positions, too few for one of {all}"
            ));
        }
        model.text.check_vocab(&model.embed, &[next], 2048)
    }

    /// Before the model reads the next chunk, which begins with `next`. Of the rows that waited for
    /// this token the last one stays, for the read of the chunk. The MTP session takes the images
    /// of the prompt here if its layer lets drafts see them ([`Mtp::let_drafts_see_images`]).
    pub(super) fn start(&mut self, model: &mut Model<'_>, session: &Session, next: u32) {
        self.run(Stage::Read, |mtp, own| {
            Self::check(own, model, session, next)?;
            own.images = match mtp.drafts_see_images() {
                true => session.images.clone(),
                false => Vec::new(),
            };
            own.follow(next);
            mtp.catch_up(model, &mut [own], 1)
        });
    }

    /// After the model read `chunk` to the hidden rows `x`.
    pub(super) fn read(
        &mut self,
        model: &mut Model<'_>,
        aux: &mut AuxBranch,
        x: &CudaSlice<u16>,
        chunk: &[u32],
        rope: (CudaView<'_, u16>, CudaView<'_, u16>),
    ) {
        self.run(Stage::Read, |mtp, own| {
            mtp.read_behind(model, aux, own, x, chunk, rope)?;
            mtp.poked(Stage::Read, own)
        });
    }

    /// Whether the MTP layer turns by the tables of the model, those of the positions (T, H, W) of
    /// the session: if the prompt has no images, or the layer sees them.
    pub(super) fn turns_as_the_model(&self, session: &Session) -> bool {
        session.images.is_empty() || self.mtp.drafts_see_images()
    }

    /// As `read`, for a chunk of a prompt with images, read after `past` tokens. The tables of the
    /// model turn by (T, H, W), and the MTP layer by the index ([`MtpSession::positions`]).
    pub(super) fn read_by_index(
        &mut self,
        model: &mut Model<'_>,
        aux: &mut AuxBranch,
        x: &CudaSlice<u16>,
        chunk: &[u32],
        past: usize,
    ) {
        let rope = self.run(Stage::Read, |_, own| {
            let at = own.positions(past, chunk.len());
            let (cos, sin) = rotary_at(&at, model.attention.theta);
            let upload = |x: &[u16]| crate::workspace::upload(&model.stream, x);
            Ok((upload(&cos)?, upload(&sin)?))
        });
        let Some((cos, sin)) = rope else { return };
        self.read(model, aux, x, chunk, (cos.slice(..), sin.slice(..)));
    }

    /// As `read`, for a prompt of one chunk that was read without staging.
    pub(super) fn read_alone(&mut self, model: &mut Model<'_>, x: &CudaSlice<u16>, tokens: &[i64]) {
        // The model has checked them.
        let tokens: Vec<u32> = tokens.iter().map(|&id| id as u32).collect();
        let rope = self.run(Stage::Read, |_, own| {
            let at = own.positions(own.settled(), tokens.len());
            let (cos, sin) = rotary_at(&at, model.attention.theta);
            let upload = |x: &[u16]| crate::workspace::upload(&model.stream, x);
            Ok((upload(&cos)?, upload(&sin)?))
        });
        let Some((cos, sin)) = rope else { return };
        let Some(mut accel) = model.accel.take() else {
            return;
        };
        let rope = (cos.slice(..), sin.slice(..));
        self.read(model, &mut accel.aux_branch, x, &tokens, rope);
        model.accel = Some(accel);
    }

    /// Where the hidden row of a step is to wait. 0, for nowhere, if the layer has failed.
    pub(super) fn place(&mut self, model: &Model<'_>) -> u64 {
        let place = self.run(Stage::Read, |mtp, own| mtp.place(model, own));
        place.unwrap_or(0)
    }

    /// Ends the following for `why`, if nothing ended it before.
    pub(super) fn fail(&mut self, at: Stage, why: RuntimeError) {
        self.run(at, |_, _| Err::<(), _>(why));
    }

    /// A step has left its row there.
    pub(super) fn placed(&mut self, _model: &Model<'_>) {
        self.run(Stage::Read, |_mtp, own| {
            own.placed();
            #[cfg(test)]
            if let Some(mut log) = _mtp.log.take() {
                let rows = _mtp.kept_rows(_model, own)?;
                log.push(rows[rows.len() - WIDTH..].to_vec());
                _mtp.log = Some(log);
            }
            Ok(())
        });
    }
}

impl Model<'_> {
    /// [`Model::read`] with an MTP layer that is not attached. It reads the same chunk for
    /// `drafter`, which must have followed the session from its start. If it cannot, that is
    /// refused before anything is read. After any other error both sessions are of no use.
    pub fn read_drafting(
        &mut self,
        mtp: &mut Mtp,
        drafter: &mut MtpSession,
        rest: &[u32],
        session: &mut Session,
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<Progress> {
        if let Some(&next) = rest.first()
            && session
                .plan
                .as_deref()
                .is_none_or(|plan| plan.hit.is_none())
        {
            Follower::check(drafter, self, session, next)?;
        }
        let mut follower = Follower::new(mtp, drafter);
        let read = self.read_followed(rest, session, sampling, random, Some(&mut follower))?;
        match follower.fault {
            Some((_, e)) => Err(e),
            None => Ok(read),
        }
    }

    /// [`Model::step_drafting`] with an MTP layer that is not attached.
    ///
    /// Drafts for every session with a depth, and settles the drafts that are right and one token
    /// more. Tokens, random numbers and sessions are as after as many plain steps, bit for bit.
    ///
    /// Near the end of a session, or of what the answer may take, fewer tokens are drafted. An
    /// error ends only the turn it belongs to, unless the card itself failed. If the MTP layer
    /// fails for a session, that session goes on without drafts.
    pub fn round(&mut self, mtp: &mut Mtp, turns: &mut [Turn<'_>]) -> Vec<Result<Drawn>> {
        self.round_with(Some(mtp), turns)
    }

    /// What the last round took.
    pub fn last_round(&self) -> RoundReport {
        self.round_report
    }

    /// Time spent on recording by the model and by `mtp`.
    fn recorded(&self, mtp: &Option<&mut Mtp>) -> Duration {
        self.recording() + mtp.as_ref().map_or(Duration::ZERO, |mtp| mtp.recording())
    }

    /// `round`. Without an MTP layer no turn may have a drafter.
    pub(super) fn round_with(
        &mut self,
        mut mtp: Option<&mut Mtp>,
        turns: &mut [Turn<'_>],
    ) -> Vec<Result<Drawn>> {
        let started = Instant::now();
        let unrecorded = |mtp: &Option<&mut Mtp>| mtp.as_ref().map_or(0, |mtp| mtp.unrecorded());
        let (recorded, first_seen) = (self.recorded(&mtp), unrecorded(&mtp));
        let mut report = RoundReport::default();
        let mut depths: Vec<Result<usize>> = turns.iter().map(|t| self.check_turn(t)).collect();
        // The sessions share the rows of one window.
        while depths
            .iter()
            .flatten()
            .map(|depth| depth + 1)
            .sum::<usize>()
            > MAX_ROWS
        {
            match depths.iter_mut().flatten().max_by_key(|depth| **depth) {
                Some(deepest) if *deepest > 0 => *deepest -= 1,
                _ => {
                    let what = format!("{} sessions do not fit one round", turns.len());
                    let refused = |_| Err(RuntimeError::Invalid(what.clone()));
                    return (0..turns.len()).map(refused).collect();
                }
            }
        }
        let mut faults: Vec<Option<RuntimeError>> = turns.iter().map(|_| None).collect();
        let mut drafts: Vec<Vec<u32>> = turns.iter().map(|_| Vec::new()).collect();
        if let Some(mtp) = mtp.as_deref_mut() {
            let drafted = self.draft_round(mtp, turns, &depths, &mut faults, &mut drafts);
            (report.catch_up, report.guessed) = drafted;
            let both = started.elapsed();
            report.draft = both - report.catch_up;
            mtp.times.draft += both;
        }

        let (mut tokens, mut feeds) = (Vec::with_capacity(turns.len()), Vec::new());
        for ((turn, drafts), depth) in turns.iter().zip(&mut drafts).zip(&depths) {
            if depth.is_ok() {
                // Were such a draft right, the answer would end there. The model draws it all the
                // same, after the token before it.
                let end = drafts.iter().position(|id| turn.end.contains(id));
                drafts.truncate(end.unwrap_or(drafts.len()));
                drafts.insert(0, turn.token);
                tokens.push(std::mem::take(drafts));
            }
        }
        report.rows = tokens.iter().map(Vec::len).sum();
        // With nothing to check, a step does: it writes the state at once and has no commit.
        report.plain = report.rows == tokens.len();
        if !report.plain
            && let Err(e) = self.window_ready()
        {
            // Without the buffers of a window the drafts go unchecked, and their drafters with them.
            let what = format!("no window to check the drafts in: {e}");
            let taking = turns.iter_mut().zip(&depths).zip(&mut faults);
            let taking = taking.filter(|((_, d), _)| d.is_ok());
            for (((turn, _), fault), tokens) in taking.zip(&mut tokens) {
                if tokens.len() > 1 {
                    tokens.truncate(1);
                    turn.drafter.as_deref_mut().map(MtpSession::fail);
                    *fault = Some(RuntimeError::Invalid(what.clone()));
                }
            }
            (report.rows, report.plain) = (tokens.len(), true);
        }
        // Where a plain step leaves its rows for the MTP layer, by turn.
        let mut places = Vec::new();
        if let Some(mtp) = mtp.as_deref_mut().filter(|_| report.plain) {
            let turns = turns.iter_mut().zip(&depths).zip(&mut faults).enumerate();
            for (i, ((turn, _), fault)) in turns.filter(|(_, ((_, d), _))| d.is_ok()) {
                let drafter = turn.drafter.as_deref_mut().filter(|d| !d.is_broken());
                let place = drafter.map_or(Ok(0), |drafter| {
                    let place = mtp.place(self, drafter);
                    place.inspect_err(|_| drafter.fail())
                });
                places.push((
                    i,
                    place.unwrap_or_else(|e| {
                        *fault = Some(e);
                        0
                    }),
                ));
            }
        }
        let taking = turns.iter_mut().zip(&depths).filter(|(_, d)| d.is_ok());
        for ((turn, _), tokens) in taking.zip(&tokens) {
            feeds.push(Feed {
                session: &mut *turn.session,
                tokens,
                sampling: turn.sampling,
                random: &mut *turn.random,
            });
        }
        let (stepping, commits) = (Instant::now(), self.window_times()[2]);
        let settled = if !report.plain {
            self.step_window(&mut feeds)
        } else if places.iter().any(|&(_, place)| place != 0) {
            let places: Vec<u64> = places.iter().map(|&(_, place)| place).collect();
            self.step_kept(&mut feeds, &places)
        } else {
            self.step(&mut feeds)
        };
        drop(feeds);
        if let Some(e) = self.take_kept_fault() {
            // A plain step it was: those that waited for their rows go on without drafts.
            let what = format!("the step could not keep its rows: {e}");
            for &(i, _) in places.iter().filter(|&&(_, place)| place != 0) {
                turns[i].drafter.as_deref_mut().map(MtpSession::fail);
                faults[i] = Some(RuntimeError::Invalid(what.clone()));
            }
        }
        report.commit = self.window_times()[2] - commits;
        report.model = stepping.elapsed().saturating_sub(report.commit);
        let mut settled = settled.into_iter().zip(&tokens).enumerate();
        let mut out = Vec::with_capacity(turns.len());
        for ((turn, depth), fault) in turns.iter_mut().zip(depths).zip(faults) {
            if let Err(e) = depth {
                out.push(Err(e));
                continue;
            }
            let (at, (drawn, fed)) = settled.next().expect("one result per feed");
            let mut back = |tokens: &[u32]| match (mtp.as_deref_mut(), &mut turn.drafter) {
                (Some(mtp), Some(drafter)) => {
                    let back = self.hand_back(mtp, drafter, at, tokens, report.plain);
                    back.err()
                }
                _ => None,
            };
            out.push(drawn.map(|tokens| Drawn {
                fault: fault.or_else(|| back(&tokens)),
                drafted: fed.len() - 1,
                ended: tokens.last().is_some_and(|id| turn.end.contains(id)),
                tokens,
            }));
            if !matches!(out.last(), Some(Ok(Drawn { fault: None, .. })))
                && let Some(drafter) = &mut turn.drafter
            {
                drafter.fail();
            }
        }
        report.recorded = self.recorded(&mtp) > recorded || unrecorded(&mtp) > first_seen;
        report.all = started.elapsed();
        if let Some(mtp) = mtp {
            mtp.times.all += report.all;
        }
        self.round_report = report;
        out
    }

    /// The depth that a turn can have, before anything changes its sessions.
    fn check_turn(&self, turn: &Turn<'_>) -> Result<usize> {
        let session = &*turn.session;
        turn.sampling
            .check()
            .map_err(|e| RuntimeError::Invalid(e.0))?;
        session.check()?;
        self.text.check_vocab(&self.embed, &[turn.token], 2048)?;
        if turn.depth > MTP_DEPTH {
            let what = format!("a draft of {} tokens", turn.depth);
            return Err(RuntimeError::Invalid(what));
        }
        let room = session.remaining.min(turn.most);
        if room == 0 {
            return Err(RuntimeError::Invalid(format!(
                "a round needs room for a token: the session has {}, the answer {}",
                session.remaining, turn.most
            )));
        }
        match &turn.drafter {
            Some(drafter) if !drafter.is_broken() => {
                drafter.check_behind(session.len())?;
                Ok(turn.depth.min(room - 1))
            }
            _ => Ok(0),
        }
    }

    /// Fills `drafts` for the turns with a depth. A turn whose draft fails gets a fault instead.
    /// Gives the time that went by before the first draft, in which the others read what waits,
    /// and the drafts that were launched as [`RoundReport::guessed`] has them.
    fn draft_round(
        &mut self,
        mtp: &mut Mtp,
        turns: &mut [Turn<'_>],
        depths: &[Result<usize>],
        faults: &mut [Option<RuntimeError>],
        drafts: &mut [Vec<u32>],
    ) -> (Duration, [usize; 2]) {
        let started = Instant::now();
        let (mut full, mut guesses, mut whose) = (Vec::new(), Vec::new(), Vec::new());
        for (i, (turn, depth)) in turns.iter_mut().zip(depths).enumerate() {
            let Ok(depth) = *depth else { continue };
            let Some(session) = turn.drafter.as_deref_mut().filter(|s| !s.is_broken()) else {
                continue;
            };
            session.follow(turn.token);
            if depth == 0 && session.room() >= MAX_WINDOW {
                continue;
            }
            // One that cannot read must not fail the launch of the others.
            if let Err(e) = session.check_places() {
                session.fail();
                faults[i] = Some(e);
            } else if depth > 0 {
                guesses.push(Guess { session, depth });
                whose.push(i);
            } else {
                full.push((i, session));
            }
        }
        let mut sessions: Vec<_> = full.iter_mut().map(|(_, session)| &mut **session).collect();
        if let Err(e) = mtp.catch_up(self, &mut sessions, 0) {
            let what = format!("the MTP layer could not catch up: {e}");
            for (i, session) in full {
                session.fail();
                faults[i] = Some(RuntimeError::Invalid(what.clone()));
            }
        }
        let caught_up = started.elapsed();
        if guesses.is_empty() {
            return (caught_up, [0, 0]);
        }
        let depths = guesses.iter().map(|guess| guess.depth);
        let shape = [depths.clone().max().unwrap_or(0), depths.sum()];
        let guessed = mtp.guess(self, &mut guesses);
        for ((i, guess), guessed) in whose.into_iter().zip(guesses).zip(guessed) {
            match guessed {
                Ok(ids) => drafts[i] = ids,
                Err(e) => {
                    guess.session.fail();
                    faults[i] = Some(e);
                }
            }
        }
        #[cfg(any(test, feature = "testing"))]
        if let Some(swap) = &mut mtp.swap {
            for (i, drafts) in drafts.iter_mut().enumerate() {
                swap(i, drafts);
            }
        }
        (caught_up, shape)
    }

    /// Gives the MTP layer the rows that the last window settled for its feed `at`, which drew
    /// `drawn`. Those of a `plain` step are there already.
    fn hand_back(
        &self,
        mtp: &mut Mtp,
        drafter: &mut MtpSession,
        at: usize,
        drawn: &[u32],
        plain: bool,
    ) -> Result<()> {
        if drafter.is_broken() {
            return Ok(());
        }
        if plain {
            drafter.placed();
            return Ok(());
        }
        let window = self.accel.as_ref().and_then(|a| a.window.as_ref());
        let first = window.and_then(|window| window.places[at]);
        let first = first.ok_or_else(|| {
            RuntimeError::Invalid("the last window has no rows of this session".into())
        })?;
        let rows = first * WIDTH..(first + drawn.len()) * WIDTH;
        let hidden = self.window_hidden()?.slice(rows);
        mtp.keep(self, drafter, &hidden, &drawn[..drawn.len() - 1])
    }
}
