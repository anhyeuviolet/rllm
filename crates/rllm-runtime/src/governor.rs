//! How many tokens the MTP layer drafts for every session in the next round. A depth never changes
//! a token, only the speed.
//!
//! [`Governor::plan`] takes the depths with the most expected tokens per second of all sessions
//! together. The tokens come from what [`Text`] learned of each session, the time from the measured
//! times below, scaled to what the rounds really take. If nobody should draft, the round is a plain
//! step.
//!
//! Beside the reading of a prompt ([`Governor::plan_reading`]) every round also costs the time of
//! that reading, so drafts pay more there; the reading slows by a set share at most. Those rounds
//! teach no time: what the card still read when they began is not theirs. The scales stay within
//! four times the tables, and after [`HOLD`] rounds in which nobody drafted who could, one session
//! drafts a token to look if the scales may be what holds them all back.
//!
//! No clock and no randomness: equal calls give equal plans. Nothing here touches the card.
use crate::{model::mtp::MTP_DEPTH, step::MAX_ROWS};
use std::time::Duration;

mod stall;
pub use stall::{SHARE_HIGH, SHARE_LOW, SHARE_WINDOW, STALL, Stall, StallKind, StallStart, Window};

/// Shares of right drafts that a text can have, from 0.1 to 0.9.
const LEVELS: usize = 8;
/// A draft after a right one is right with the chance of the first one to this power. Recorded
/// answers (governor/rounds.jsonl), first place and later ones: story 0.33 and 0.24, explain 0.64
/// and 0.52, code 0.79 and 0.76.
const LATER: f32 = 1.2;
/// How much a round tells: less than its full weight, for right drafts come in runs.
const TRUST: f32 = 0.6;
/// The chance that the text became another one since the last round, with drafts and without. Both
/// chosen in the simulation, as all numbers up to [`PLAIN_EVERY`] are.
const SWITCH: f32 = 0.02;
const SWITCH_UNSEEN: f32 = 0.001;
/// The share of the time that probes and the reading of waiting rows may take together, and what
/// is left to probes if the reading takes it all.
const SPARE: f32 = 0.0065;
const SPARE_LEAST: f32 = 0.002;
/// Plain steps' worth of time that can be saved up for probes.
const SAVED: f32 = 1.5;
/// No session is planned slower than this share of its speed in plain steps.
const FAIR: f32 = 2. / 3.;
/// After so many rounds with drafts comes one plain step, to keep its time known. The first ones
/// come sooner, each after twice as many rounds as the one before.
const PLAIN_EVERY: u32 = 256;
const PLAIN_AT_FIRST: u32 = 8;

/// Milliseconds of a plain step by sessions. Measured on the reference machine (RTX PRO 5000, KV in
/// FP8): 1 and 4 at 64K, 2 and 3 at 88K, 8 and 16 at 1,000 tokens, scaled by what 4 sessions take
/// more at 64K.
const PLAIN: [(usize, f32); 6] = [
    (1, 7.24),
    (2, 8.70),
    (3, 9.92),
    (4, 11.3),
    (8, 14.85),
    (16, 23.45),
];
/// Milliseconds of a round without its drafts, by rows of the window: 2, 3 and 4 rows from the
/// rounds of one session at 64K, and 8, 12 and 16 from those of four sessions, less [`SESSION`] for
/// each session after the first. One row is a guess.
const WINDOW: [(usize, f32); 7] = [
    (1, 7.6),
    (2, 8.49),
    (3, 9.53),
    (4, 10.24),
    (8, 14.0),
    (12, 18.4),
    (16, 22.15),
];
const SESSION: f32 = 0.3;
/// Milliseconds of a draft: for itself, for each step, and for each token of each session.
/// Measured: 1.16, 2.24 and 3.32 for one session. The part of each token is from a stand-in layer,
/// before there was a real one.
const DRAFT: [f32; 3] = [0.06, 1.04, 0.05];
/// Milliseconds to read waiting rows without a draft: the launch, and each row. A guess, below the
/// 0.21 and 0.04 of that stand-in layer, which also ran attention and experts.
///
/// Measured since on the RTX 4060 Ti with the made-up layer (`gpu_time_plain_steps_with_the_layer_
/// behind`): 0.52 to 0.81 ms for 13 rows of one session, 1.8 to 4.0 for 13 rows of each of four.
/// That card takes 2.9 times the plain step of the reference machine and 3.8 times its drafts
/// (`gpu_graphs_of_four_sessions_at_mixed_depths`), so on the reference machine 13 rows would take
/// about 0.14 to 0.28 ms and 52 about 0.47 to 1.4: this guess gives 0.23 and 0.62, the lower half.
/// 0.02 a row would be the upper half, but then the simulation of the tests (`governor/tests.rs`)
/// loses 1.3 to 1.6 % to plain steps on `story` with four sessions, over its 1 %, so it stays until
/// the reference machine measures it. Beside a plain step [`Governor::learn`] does not learn this
/// reading: it only learns the scale of drafts from rounds that draft.
const READ: [f32; 2] = [0.1, 0.01];
/// A draft reads so many waiting rows of a session itself, and more in a launch of their own.
const READ_ALONG: usize = 4;
/// With more rows than these, a session that does not draft reads them: 16 can wait, and a window
/// may settle four more.
const FULL: usize = 12;
/// While a prompt is read between the rounds, the share of a plain step and that reading together
/// that the drafts may add to a round, by default: the reading slows by as much at most, where the
/// card does not wait for a second one anyway. See [`Governor::set_read_share`].
pub const READ_SHARE: f32 = 0.03;
/// After so many rounds in a row in which nobody drafted who could, one of them drafts one token to
/// look, whatever probes may still lose, if the scales take windows and drafts for much dearer than
/// the tables and the tables would draft or probe: wrong scales hold them all at depth 0 no longer.
/// (Beliefs of a text are each session's own and probes look at them.) Each look that finds the
/// times about right lets the next one wait twice as long, up to [`HOLD_MOST`]; one that finds
/// drafts taken for far too dear brings it back to this.
pub const HOLD: u32 = 64;
pub const HOLD_MOST: u32 = 512;
/// How much such a look teaches of the scale of drafts, against 0.1 of any other round.
const LOOK: f32 = 0.5;
/// Looks come only where the scales take windows and drafts for so much dearer than the tables
/// against a plain step.
const DEAR: f32 = 1.5;
/// The scales of drafts and of plain steps stay within this factor of the tables, and the pace
/// within the square of it: no run of odd rounds can make a depth look many times dearer.
const SCALE: f32 = 4.;
/// A wait for the second card shorter than this, in milliseconds, is taken for none.
const FREE_LEAST: f32 = 0.5;
/// Beside a read, the first draft of a seat weighs as much again for every so many rounds in which
/// it has not drafted: see [`Governor::best`].
const TURN: u32 = 8;
/// A look that taught no time of drafts (it recorded a graph, or its draft was cut off) comes again
/// after so many rounds in which nobody drafted who could, not after a whole [`HOLD`].
const AGAIN: u32 = 8;

/// The straight line between the points around `x`.
fn between(points: &[(usize, f32)], x: usize) -> f32 {
    let i = points.iter().position(|p| p.0 >= x);
    let i = i.unwrap_or(points.len() - 1).max(1);
    let ((x0, y0), (x1, y1)) = (points[i - 1], points[i]);
    y0 + (y1 - y0) * (x as f32 - x0 as f32) / (x1 - x0) as f32
}

fn read_ms(rows: usize) -> f32 {
    match rows {
        0 => 0.,
        _ => READ[0] + READ[1] * rows as f32,
    }
}

/// What the drafts of one session showed about its text: how likely each level is. It lives as
/// long as the session.
#[derive(Debug, Clone, PartialEq)]
pub struct Text {
    share: [f32; LEVELS],
    /// Rounds since the last draft.
    idle: u32,
}

impl Default for Text {
    /// A new session can be anything.
    fn default() -> Self {
        Self {
            share: [1. / LEVELS as f32; LEVELS],
            idle: 0,
        }
    }
}

/// The chances of a first draft and of a later one at level `l`.
fn chances(l: usize) -> (f32, f32) {
    let first = 0.1 + 0.8 * l as f32 / (LEVELS - 1) as f32;
    (first, first.powf(LATER))
}

impl Text {
    /// One round in which `drafted` tokens were checked and the first `right` of them were right.
    pub(crate) fn learn(&mut self, drafted: usize, right: usize) {
        let switch = if drafted == 0 {
            self.idle = self.idle.saturating_add(1);
            SWITCH_UNSEEN
        } else {
            self.idle = 0;
            SWITCH
        };
        for (l, share) in self.share.iter_mut().enumerate() {
            let (first, later) = chances(l);
            let mut seen = 1.;
            for place in 0..drafted.min(right + 1) {
                let chance = if place == 0 { first } else { later };
                seen *= if place < right { chance } else { 1. - chance };
            }
            *share = ((1. - switch) * *share + switch / LEVELS as f32) * seen.powf(TRUST);
        }
        let sum: f32 = self.share.iter().sum();
        self.share.iter_mut().for_each(|share| *share /= sum);
    }

    /// The tokens that a draft in each place is expected to add: the chance that it is right, and
    /// all before it. The chance in place `i` if those before were right is `[i] / [i - 1]`.
    pub fn gains(&self) -> [f32; MTP_DEPTH] {
        let mut gains = [0.; MTP_DEPTH];
        for (l, share) in self.share.iter().enumerate() {
            let (mut all, later) = chances(l);
            for gain in &mut gains {
                *gain += share * all;
                all *= later;
            }
        }
        gains
    }
}

/// One session that takes part in the next round.
pub struct Seat<'a> {
    pub text: &'a mut Text,
    /// Tokens that the answer and the session can still take, at least one.
    pub room: usize,
    /// Whether it can draft at all: its MTP session is there and is not broken.
    pub drafts: bool,
    /// Settled rows that its MTP session has not read. A plain step leaves one more of them.
    pub waiting: usize,
}

/// What the sessions do in the next round.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Tokens to draft, by seat. If all are 0 the round is meant to be a plain step.
    pub depths: Vec<usize>,
    /// Milliseconds of the table for the reading of waiting rows in launches of their own.
    late: f32,
    probe: Option<Probe>,
    /// Seats that could draft, and of those the ones that the governor left at depth 0. None of
    /// them in the plain step that comes every so many rounds to keep its time known.
    capable: usize,
    held: usize,
    /// Milliseconds that the round is expected to take over a plain step.
    extra: f32,
    /// Whether nobody drafts beside no read though the tables would have somebody draft, held back
    /// by scales that take drafts for much dearer than the tables: see [`Plan::held_by_scales`].
    scaled: bool,
}

/// A draft that is only there to look.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Probe {
    seat: usize,
    /// Milliseconds that it adds to the round, and that a token takes without it.
    adds: f32,
    token: f32,
    /// Whether it came after [`HOLD`] rounds or more in which nobody drafted who could.
    look: bool,
}

impl Plan {
    /// Whether nobody drafts.
    pub fn is_plain(&self) -> bool {
        self.depths.iter().all(|&depth| depth == 0)
    }

    /// Whether one of the drafts is only there to look at a text again.
    pub fn probes(&self) -> bool {
        self.probe.is_some()
    }

    /// Whether that draft came after [`HOLD`] rounds or more in which nobody drafted who could.
    pub fn looks(&self) -> bool {
        self.probe.is_some_and(|probe| probe.look)
    }

    /// Sessions that could draft and that the governor left at depth 0 in this round, and how many
    /// could draft. Not those of the plain step that comes every so many rounds.
    pub fn held(&self) -> [usize; 2] {
        [self.held, self.capable]
    }

    /// Whether nobody drafts in a round beside no read, held back by the scales against the
    /// tables: the scales take windows and drafts for so much dearer than the tables against a
    /// plain step that a look may come ([`DEAR`]), and the tables, with the beliefs of each text,
    /// would have somebody draft. Where the text is hard the tables hold everybody back too, and
    /// this is false. Nothing goes by it but [`Stall`], which only watches.
    pub fn held_by_scales(&self) -> bool {
        self.scaled
    }
}

/// What a round took.
#[derive(Debug, Clone, Copy)]
pub struct Took {
    /// The drafts and the reading of waiting rows, also beside a plain step.
    pub draft: Duration,
    /// Everything, with `draft`.
    pub all: Duration,
    /// Whether it recorded a graph, or ran a draft without one the first time its shape came. Such
    /// a time says nothing about later rounds.
    pub recorded: bool,
    /// Whether it ran as a plain step: also when the plan drafted, but an end token cut every
    /// draft off or a drafter failed after the plan. Its time is then that of no window.
    pub plain: bool,
    /// The drafts as they were launched: their steps, and their tokens over all sessions. Fewer
    /// than planned where the rows of a window or the room of a session cut them, or a drafter
    /// could not read; `[0, 0]` where none was.
    pub drafted: [usize; 2],
    /// Rows of the window, or of the plain step: fewer than the plan where an end token or a
    /// failed draft left drafts unchecked.
    pub rows: usize,
    /// Whether a prompt was being read beside it. Its times are not those of other rounds: the card
    /// may still have been reading when it began, and the second card hands over what it read.
    pub reading: bool,
}

impl Took {
    /// What a round of `plan` takes that ran as planned, in `draft` and `all`, beside no reading.
    pub fn as_planned(plan: &Plan, draft: Duration, all: Duration, recorded: bool) -> Self {
        let (steps, drafts) = shape(&plan.depths);
        Self {
            draft,
            all,
            recorded,
            plain: steps == 0,
            drafted: [steps, drafts],
            rows: plan.depths.len() + drafts,
            reading: false,
        }
    }
}

/// Chooses the depths of all sessions of one model. It lives as long as the model.
#[derive(Debug, Clone)]
pub struct Governor {
    /// Tokens that a session drafts at most, by configuration.
    most: usize,
    /// The real time of a window over that of the table. It follows the card within some rounds.
    pace: f32,
    /// The same for a draft and for a plain step, each over `pace`. What slows all of them for a
    /// while leaves these alone.
    draft: f32,
    plain: f32,
    /// Whether the last round that counted was a plain step.
    last: Option<bool>,
    /// Rounds that still come before a plain step has to.
    drafting: u32,
    /// How often the time of a plain step was compared with that of a round with drafts, up to 7.
    compared: u32,
    /// Milliseconds that probes may still lose.
    saved: f32,
    /// What the last round was expected to take over a plain step, if a prompt was read beside it.
    extra: f32,
    /// Rounds in a row in which nobody drafted, though some could. The plain step that keeps its
    /// time known does not count, nor does it end the row, and a look that taught no time of
    /// drafts takes [`AGAIN`] rounds off it only. And how long it may get, from [`HOLD`] to
    /// [`HOLD_MOST`].
    idle: u32,
    hold: u32,
    /// The share of [`READ_SHARE`].
    read_share: f32,
}

/// What [`Governor::scales`] gives: what the rounds taught it, and the share it was given.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Scales {
    /// The real time of a window over that of the tables, within `SCALE` squared of 1.
    pub pace: f32,
    /// The same for the drafts and for a plain step, each over `pace`, within `SCALE` of 1.
    pub draft: f32,
    pub plain: f32,
    /// Rounds in a row in which nobody drafted who could before one session drafts a token to
    /// look, from [`HOLD`] to [`HOLD_MOST`], and such rounds in a row so far.
    pub hold: u32,
    pub idle: u32,
    /// As [`Governor::read_share`].
    pub read_share: f32,
}

/// `x` kept from `1 / by` to `by`, so that one odd round moves nothing far.
fn held(x: f32, by: f32) -> f32 {
    x.clamp(1. / by, by)
}

impl Governor {
    /// `most` is the highest depth, 0 for never, at most [`MTP_DEPTH`].
    pub fn new(most: usize) -> Self {
        Self {
            most: most.min(MTP_DEPTH),
            pace: 1.,
            draft: 1.,
            plain: 1.,
            last: None,
            drafting: 0,
            compared: 0,
            saved: 0.,
            extra: 0.,
            idle: 0,
            hold: HOLD,
            read_share: READ_SHARE,
        }
    }

    /// The share of a plain step and the reading beside it that drafts may add to a round while a
    /// prompt is read, [`READ_SHARE`] unless set: so much slower the reading may become. 0 lets
    /// nobody draft then, but where the card would wait for a second one anyway.
    pub fn set_read_share(&mut self, share: f32) {
        self.read_share = share.max(0.);
    }

    pub fn read_share(&self) -> f32 {
        self.read_share
    }

    /// What the governor goes by now, for the log and `/metrics`: a run held at depth 0 by scales
    /// gone wrong shows there after it ended.
    pub fn scales(&self) -> Scales {
        Scales {
            pace: self.pace,
            draft: self.draft,
            plain: self.plain,
            hold: self.hold,
            idle: self.idle,
            read_share: self.read_share,
        }
    }

    /// What the rounds taught so far, for tests that print it: the pace, the scales of drafts and
    /// of plain steps, the rounds before the next plain step, and what probes may still lose.
    #[cfg(any(test, feature = "testing"))]
    pub fn learned(&self) -> ([f32; 3], u32, f32) {
        (
            [self.pace, self.draft, self.plain],
            self.drafting,
            self.saved,
        )
    }

    /// Expected milliseconds of a round. A plain step is charged for its rows, which the MTP layer
    /// has to read later. The rows of a window are read along with the next draft.
    fn time(&self, sessions: usize, steps: usize, drafts: usize) -> f32 {
        if steps == 0 {
            let later = sessions as f32 * (READ[0] / FULL as f32 + READ[1]);
            return self.pace * (self.plain * between(&PLAIN, sessions) + self.draft * later);
        }
        let [draft, window] = Self::table(sessions, steps, drafts);
        self.pace * (window + self.draft * draft)
    }

    /// What the tables give for a round of `sessions` sessions whose drafts take `steps` steps and
    /// are `drafts` tokens in all, before the scales that the rounds teach: milliseconds of the
    /// drafts and of all else. A plain step without steps, whose rows are read later.
    pub fn table_ms(sessions: usize, steps: usize, drafts: usize) -> [f32; 2] {
        match steps {
            0 => [0., between(&PLAIN, sessions)],
            _ => Self::table(sessions, steps, drafts),
        }
    }

    fn table(sessions: usize, steps: usize, drafts: usize) -> [f32; 2] {
        let draft = DRAFT[0] + DRAFT[1] * steps as f32 + DRAFT[2] * drafts as f32;
        [draft, Self::window(sessions, sessions + drafts)]
    }

    /// Milliseconds of a window of `rows` rows of `sessions` sessions, without its drafts.
    fn window(sessions: usize, rows: usize) -> f32 {
        between(&WINDOW, rows) + SESSION * sessions.saturating_sub(1) as f32
    }

    /// The milliseconds of the tables for what a round of `plan` really ran, the reading and
    /// drafting and all else: the drafts that were launched, and the window of the rows that were
    /// checked, or a plain step.
    fn ran(plan: &Plan, took: &Took) -> [f32; 2] {
        let n = plan.depths.len();
        let draft = match took.drafted {
            [0, _] => 0.,
            [steps, drafts] => Self::table(n, steps, drafts)[0],
        };
        let rest = match took.plain {
            true => between(&PLAIN, n),
            false => Self::window(n, took.rows),
        };
        [plan.late + draft, rest]
    }

    /// The depths of the next round, for 1 to [`MAX_ROWS`] sessions. `beside` is time that passes
    /// between two rounds whatever they do, such as a chunk of a prompt that is read after each.
    /// The more of it there is, the more a deep draft pays.
    pub fn plan(&self, seats: &[Seat<'_>], beside: Duration) -> Plan {
        self.plan_reading(seats, beside, Duration::ZERO)
    }

    /// As [`Governor::plan`]. Time `beside` is that of a prompt that is read between the rounds:
    /// a round that takes longer holds that reading up, so the drafts may add to it at most the
    /// share of [`Governor::set_read_share`] of a plain step and the reading together, and `free`,
    /// the time that the card waited in the last read for a second one that reads the first layers.
    /// That wait gets shorter by as much as the round before it took longer.
    pub fn plan_reading(&self, seats: &[Seat<'_>], beside: Duration, free: Duration) -> Plan {
        let n = seats.len();
        assert!((1..=MAX_ROWS).contains(&n), "{n} sessions in one round");
        let reading = !beside.is_zero();
        let beside = beside.as_secs_f32() * 1e3;
        let gains: Vec<_> = seats.iter().map(|seat| seat.text.gains()).collect();
        let cap = |seat: &Seat<'_>| {
            let most = if seat.drafts { self.most } else { 0 };
            most.min(seat.room.saturating_sub(1))
        };
        let caps: Vec<usize> = seats.iter().map(cap).collect();

        let base = self.time(n, 0, 0);
        // What the wait of the last read was, with what the round before it took over a plain step.
        // Never more than the read itself took, which had that wait in it: one odd wait does not
        // let a round run on for as long.
        let free = free.as_secs_f32() * 1e3;
        let free = if free > FREE_LEAST {
            (free + self.extra).min(beside)
        } else {
            0.
        };
        let room = match reading {
            true => self.read_share * (base + beside) + free,
            false => f32::INFINITY,
        };
        let waited: Vec<u32> = seats.iter().map(|seat| seat.text.idle).collect();
        let (rate, mut depths) = self.best(&gains, &caps, &waited, beside, room);
        // The plain step that keeps its time known. Not beside a read, which teaches no time.
        let forced = self.drafting == 0 && !reading;
        if forced {
            depths.fill(0);
        }
        let mut probe = None;
        let (steps, drafts) = shape(&depths);
        if !forced && n + drafts < MAX_ROWS {
            // The one that nobody looked at for the longest time.
            let idle = (0..n).filter(|&i| depths[i] == 0 && caps[i] > 0);
            if let Some(seat) = idle.max_by_key(|&i| (seats[i].text.idle, n - i)) {
                let adds = self.time(n, steps.max(1), drafts + 1) - self.time(n, steps, drafts);
                let token = 1. / rate;
                // After so many rounds in which nobody drafted who could, one looks in any case if
                // the scales take windows and drafts for much dearer than the tables and the tables
                // would have them draft, or probe: the scales may be wrong, and only a draft can
                // tell. A plain step stays as long as it was learned.
                let look = !reading && self.idle >= self.hold && self.dear() && {
                    let tables = self.tables();
                    let (rate, would) = tables.best(&gains, &caps, &waited, beside, room);
                    let adds = tables.time(n, 1, 1) - tables.time(n, 0, 0);
                    let probes = self.saved > 0. && adds - gains[seat][0] / rate <= self.saved;
                    would.iter().any(|&depth| depth > 0) || probes
                };
                // Beside a read a probe too costs the read no more than its share.
                let fits = self.time(n, steps.max(1), drafts + 1) - base <= room;
                let probes = self.saved > 0. && adds - gains[seat][0] * token <= self.saved;
                if look || (fits && probes) {
                    depths[seat] = 1;
                    probe = Some(Probe {
                        seat,
                        adds,
                        token,
                        look,
                    });
                }
            }
        }
        let (steps, drafts) = shape(&depths);
        let extra = self.time(n, steps, drafts) - base;
        let capable = caps.iter().filter(|&&cap| cap > 0).count();
        let held = match forced {
            true => 0,
            false => (0..n).filter(|&i| depths[i] == 0 && caps[i] > 0).count(),
        };
        // Only for what watches the rounds: it changes no depth. One more trial of the depths, in
        // rounds in which nobody drafts.
        let scaled = steps == 0 && held > 0 && !reading && self.dear() && {
            let (_, would) = self.tables().best(&gains, &caps, &waited, beside, room);
            would.iter().any(|&depth| depth > 0)
        };

        // Rows that need a launch of their own.
        let alone = |(seat, &depth): (&Seat<'_>, &usize)| {
            let along = if depth > 0 { READ_ALONG } else { FULL };
            seat.drafts && seat.waiting > along
        };
        let late = seats.iter().zip(&depths).filter(|&pair| alone(pair));
        let late = read_ms(late.map(|(seat, _)| seat.waiting).sum());
        Plan {
            depths,
            late,
            probe,
            capable,
            held,
            extra,
            scaled,
        }
    }

    /// Whether the scales take windows and drafts for so much dearer than the tables against a
    /// plain step that a look may come ([`DEAR`]).
    fn dear(&self) -> bool {
        self.draft.max(1.) / self.plain > DEAR
    }

    /// This governor with the scales of the tables: the same pace of plain steps.
    fn tables(&self) -> Self {
        Self {
            pace: self.pace * self.plain,
            draft: 1.,
            plain: 1.,
            ..self.clone()
        }
    }

    /// The depths with the most tokens a millisecond for seats with `gains` and `caps`, of a round
    /// with `beside` milliseconds after it, that take no more than `room` over a plain step, and
    /// their tokens a millisecond. `idle` are the rounds since each seat last drafted.
    fn best(
        &self,
        gains: &[[f32; MTP_DEPTH]],
        caps: &[usize],
        idle: &[u32],
        beside: f32,
        room: f32,
    ) -> (f32, Vec<usize>) {
        let n = gains.len();
        let plain = self.time(n, 0, 0) + beside;
        let (mut rate, mut depths) = (n as f32 / plain, vec![0; n]);
        // Where the room is short, beside a read, it holds fewer drafts than the seats would take,
        // and the same seats would take them every round while the others never draft for all of
        // it. There the seats take turns: the first draft of a seat weighs more the longer it has
        // not drafted, by its gain again every `TURN` rounds, so that one whose first draft is
        // worth `g` of the best one's waits about `TURN * (1 / g - 1)` rounds at most for one.
        // Deeper places are weighed by their gain alone, and so is the first draft of a seat that
        // would not be taken on its own, by the test below for a trial of it alone: however long
        // it waited, it would come first, not be taken, and where the room holds one draft leave
        // it to nobody. So the first draft of a trial is one that is taken where any is, and where
        // none is the order is the one without turns.
        let (alone, none) = (self.time(n, 1, 1) + beside, rate);
        let pays = |i: usize| {
            let slowest = if n == 1 { 1. + gains[i][0] } else { 1. };
            let tokens = n as f32 + gains[i][0];
            alone - plain <= room && tokens / alone > none && slowest / alone >= FAIR / plain
        };
        let turn = |i: usize| match room.is_finite() && pays(i) {
            true => 1. + idle[i] as f32 / TURN as f32,
            false => 1.,
        };
        // For every number of steps, one draft after the other, the one most likely right first:
        // without turns no other depths with as many steps and drafts have more tokens. Of drafts
        // that weigh alike, the one of the first seat.
        for most in 1..=self.most {
            let (mut trial, mut tokens) = (vec![0; n], n as f32);
            for drafts in 1..=MAX_ROWS - n {
                let open = (0..n).filter(|&i| trial[i] < caps[i].min(most));
                let gain = |i: usize| gains[i][trial[i]];
                let weight = |i: usize| match trial[i] {
                    0 => gain(i) * turn(i),
                    _ => gain(i),
                };
                let order = |a: usize, b: usize| weight(a).total_cmp(&weight(b)).then(b.cmp(&a));
                let Some(i) = open.max_by(|&a, &b| order(a, b)) else {
                    break;
                };
                tokens += gain(i);
                trial[i] += 1;
                let steps = trial.iter().copied().max().unwrap_or(0);
                let time = self.time(n, steps, drafts) + beside;
                if time - plain > room {
                    // More drafts only take longer.
                    break;
                }
                let own = |i: usize| 1. + gains[i][..trial[i]].iter().sum::<f32>();
                let slowest = (0..n).map(own).fold(f32::MAX, f32::min);
                if tokens / time > rate && slowest / time >= FAIR / plain {
                    (rate, depths) = (tokens / time, trial.clone());
                }
            }
        }
        (rate, depths)
    }

    /// Learns from the round that `plan` was made for. `seats` are the same, and `drawn` has for
    /// each of them how many drafts the model checked and how many of those were right, or nothing
    /// for a session that failed. The times are held to the tables of what ran, as `took` says it.
    pub fn learn(
        &mut self,
        plan: &Plan,
        seats: &mut [Seat<'_>],
        drawn: &[Option<(usize, usize)>],
        took: Took,
    ) {
        for (seat, drawn) in seats.iter_mut().zip(drawn) {
            if let Some((drafted, right)) = *drawn {
                seat.text.learn(drafted, right);
            }
        }
        // A round that drafted but checked nothing was a plain step.
        let is_plain = took.plain;
        let n = plan.depths.len();
        self.save(plan, drawn, &took);
        if took.reading {
            // Its time is not that of a round: it teaches no scale, and it does not stand for the
            // plain step that keeps the time of one known. Nor does it count to a look: there the
            // share of the read holds them back, not the scales.
            self.extra = plan.extra;
            return;
        }
        self.extra = 0.;
        if !plan.is_plain() {
            // A round with drafts ends the row. A look ends it only once it taught the time of
            // drafts, below: one that recorded a graph, or whose draft was cut off, comes again
            // after `AGAIN` such rounds.
            self.idle = match plan.looks() {
                true => self.idle.min(self.hold.saturating_sub(AGAIN)),
                false => 0,
            };
        } else if plan.held > 0 {
            self.idle = self.idle.saturating_add(1);
        }
        self.drafting = if is_plain {
            PLAIN_EVERY.min(PLAIN_AT_FIRST << self.compared)
        } else {
            self.drafting.saturating_sub(1)
        };

        if took.recorded || n == 0 {
            return;
        }
        let ms = |time: Duration| time.as_secs_f32() * 1e3;
        let [draft, rest] = Self::ran(plan, &took);
        let real = ms(took.all.saturating_sub(took.draft)) / rest;
        if real <= 0. {
            return;
        }
        let mut off = real / self.pace;
        if is_plain {
            off /= self.plain;
        }
        match self.last {
            // The first round of all.
            None => self.pace *= off,
            Some(last) => {
                // A plain step right after a window, or the other way round, on the same card in
                // the same state: that is what tells their times apart.
                if last != is_plain {
                    // The mean of the first few, then one that slowly forgets.
                    self.compared = 7.min(self.compared + 1);
                    let mut part = held(off, 2.).powf(1. / self.compared as f32);
                    if !is_plain {
                        // A plain step stays what it was learned to be: no more of the window goes
                        // to the pace than the scale of plain steps can give back within its
                        // bound, and the pace takes within its own. The rest is left to the pace,
                        // as in any other round.
                        let most = (self.plain * SCALE).min(SCALE * SCALE / self.pace);
                        let least = (self.plain / SCALE).max(1. / (SCALE * SCALE * self.pace));
                        part = part.min(most).max(least.min(most));
                    }
                    off /= part;
                    if is_plain {
                        self.plain *= part;
                    } else {
                        // The pace came from plain steps, and moves with what they were held for.
                        self.plain /= part;
                        self.pace *= part;
                    }
                }
                self.pace *= held(off, 2.).powf(0.25);
            }
        }
        if !is_plain && !took.draft.is_zero() {
            let off = ms(took.draft) / draft / real / self.draft;
            // A look may come after drafts were taken for far too dear, the one belief that nothing
            // else can undo: it teaches that faster. Less than twice is left to other rounds, which
            // read waiting rows along that do not cost as drafts.
            let far = off < 0.5;
            let by = if plan.looks() && far { LOOK } else { 0.1 };
            self.draft *= held(off, 2.).powf(by);
            if plan.looks() {
                self.idle = 0;
                self.hold = if far {
                    HOLD
                } else {
                    (2 * self.hold).min(HOLD_MOST)
                };
            }
        }
        self.pace = held(self.pace, SCALE * SCALE);
        self.draft = held(self.draft, SCALE);
        self.plain = held(self.plain, SCALE);
        self.last = Some(is_plain);
    }

    /// What probes may lose from now on: a share of the time comes in, less the reading of rows
    /// that plain steps leave, and what a probe really lost goes out. A right one gives back.
    fn save(&mut self, plan: &Plan, drawn: &[Option<(usize, usize)>], ran: &Took) {
        let n = plan.depths.len();
        let [draft, rest] = Self::ran(plan, ran);
        let took = self.pace * (rest + self.draft * draft);
        let step = self.pace * self.plain * between(&PLAIN, n);
        let later = if ran.plain {
            self.time(n, 0, 0) - step
        } else {
            0.
        };
        self.saved += (SPARE * took - later).max(SPARE_LEAST * took);
        // A look is paid for by the rounds that it waited, not by what probes may lose.
        if let Some(probe) = plan.probe.filter(|probe| !probe.look) {
            let right = drawn[probe.seat].map_or(0, |(_, right)| right);
            self.saved += right as f32 * probe.token - probe.adds;
        }
        self.saved = self.saved.min(SAVED * step);
    }
}

/// The steps of a draft, and its tokens over all sessions.
fn shape(depths: &[usize]) -> (usize, usize) {
    let steps = depths.iter().copied().max().unwrap_or(0);
    (steps, depths.iter().sum())
}

#[cfg(test)]
mod tests;
