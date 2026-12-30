//! Rounds in which a session could draft and nobody did, more of them than the governor ever holds
//! back on purpose (`rllm:mtp_stall_episodes_total` in `/metrics`). Such rounds were once seen on
//! the reference machine and healed by themselves: about 15 requests at the speed of plain steps,
//! beside no read, with no fault counted. Two rules see them, each of its own kind: a run of such
//! rounds in a row, and a window of rounds that has too many in which the scales held drafts back
//! against the tables. This only watches the rounds: it changes no plan, no depth and no token.
use super::{Governor, HOLD_MOST, Plan, Scales};
use crate::step::MAX_ROWS;

/// Rounds in a row that count, beyond which a run is an episode. The governor holds everybody at
/// depth 0 for [`HOLD_MOST`] such rounds at most before one session drafts to look, a look that
/// teaches nothing comes again sooner, the probes of a hard text come every 50 rounds or so, and
/// its tests bound the longest stay at depth 0 under wrong beliefs at two holds of 64. Twice the
/// longest hold is past anything that it does by design: by the plain steps of its tables about 7.4
/// s of answers on the reference machine with one session, 11.6 s with four and 15 s with eight.
pub const STALL: u64 = 2 * HOLD_MOST as u64;

/// Rounds that count in the window of the second rule. It moves on by a part of an eighth of it,
/// and its share is taken at the end of each part, once it is whole: so it needs no memory for
/// every round. The window has to be this long: in the simulation of the governor, with scales as
/// wrong as they may get, rounds held back by them fill 93 % of 1,024 rounds and more before the
/// looks set the scales right, and 30 % of 4,096 at most (`the_rounds_of_the_governor_make_no_stall`).
pub const SHARE_WINDOW: u64 = 4096;
const PARTS: usize = 8;
const PART: u16 = (SHARE_WINDOW / PARTS as u64) as u16;
/// Thousandths of the window. A share of rounds held back by the scales this high or more is an
/// episode, and the next one can only begin after the share fell below [`SHARE_LOW`]. Both are far
/// above the 30 % of the simulation, and below the 99.5 % of a probe every 200 rounds.
pub const SHARE_HIGH: u64 = 900;
pub const SHARE_LOW: u64 = 500;

/// Which rule saw an episode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StallKind {
    /// More than [`STALL`] rounds in a row.
    #[default]
    Run,
    /// [`SHARE_HIGH`] of the last [`SHARE_WINDOW`] rounds held back by the scales.
    Share,
}

impl StallKind {
    /// Its name in `/metrics` and in the log.
    pub fn name(self) -> &'static str {
        match self {
            Self::Run => "run",
            Self::Share => "share",
        }
    }
}

/// What [`Stall::round`] saw so far.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Stall {
    /// Runs that went past [`STALL`] rounds, each once however long it lasted.
    pub episodes: u64,
    /// Rounds of the run so far, and of the longest run since the layer was attached: also runs
    /// that ended before they were episodes, to see how near normal rounds come.
    pub rounds: u64,
    pub most: u64,
    /// Episodes of the second kind: times that the share of the window rose to [`SHARE_HIGH`].
    pub shares: u64,
    /// Rounds held back by the scales in the window when it was last whole, and the most of them
    /// in any window since the layer was attached. Of [`SHARE_WINDOW`]; 0 until it is whole.
    pub share: u64,
    pub most_share: u64,
    pub window: Window,
    /// The round in which the last episode of either kind began.
    pub began: Option<StallStart>,
}

/// The rounds that count of the second rule, by parts: a fixed few counters.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Window {
    /// Rounds held back by the scales in each part, the oldest at `at` once all are whole.
    parts: [u16; PARTS],
    at: usize,
    whole: bool,
    /// Rounds of the part that fills now, and of those the ones held back.
    rounds: u16,
    held: u16,
    /// Whether the share rose to [`SHARE_HIGH`] and has not fallen below [`SHARE_LOW`] since.
    high: bool,
}

impl Window {
    /// One more round that counts. At the end of a part, once all are whole, the rounds held back
    /// of the whole window.
    fn push(&mut self, held: bool) -> Option<u64> {
        self.rounds += 1;
        self.held += u16::from(held);
        if self.rounds < PART {
            return None;
        }
        self.parts[self.at] = std::mem::take(&mut self.held);
        self.rounds = 0;
        self.at = (self.at + 1) % PARTS;
        self.whole |= self.at == 0;
        let held = self.parts.iter().map(|&held| u64::from(held));
        self.whole.then(|| held.sum())
    }
}

/// The round that began an episode, for its line in the log. Only counts and scales: nothing of
/// what a client sent.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StallStart {
    pub kind: StallKind,
    /// Its number among the episodes of its kind.
    pub episode: u64,
    /// Sessions of the round, and of those the ones that could draft.
    pub sessions: usize,
    pub capable: usize,
    /// [`Stall::share`] then.
    pub share: u64,
    /// What the governor went by after the round.
    pub scales: Scales,
}

impl Stall {
    /// One round of `plan`, after the governor learned from it. `reading` is whether a prompt was
    /// read beside it, `drafted` whether any session ran a draft in it. True if an episode of
    /// either kind began in this round.
    ///
    /// A round counts if a session could draft (MTP on for it, room for a draft). None count: a
    /// round beside a read, where the share of the read holds drafts back; the plain step that
    /// keeps the time of one known; a round in which no session could draft, or one with no row
    /// left for a draft.
    ///
    /// Runs: a round that drafted, or a look even if its draft was cut off, ends the run. A round
    /// that counts and in which nobody drafted makes it longer; that is also a round whose drafts
    /// were planned and did not run. Rounds that do not count neither make it longer nor end it.
    ///
    /// The window: a round that counts is held back if nobody drafted in it and the governor would
    /// have had somebody draft by its tables, not by the scales that it learned
    /// ([`Plan::held_by_scales`]), or had drafts planned that did not run. A look is not.
    pub fn round(
        &mut self,
        plan: &Plan,
        reading: bool,
        drafted: bool,
        governor: &Governor,
    ) -> bool {
        let sessions = plan.depths.len();
        let [held, capable] = plan.held();
        // A plain step that held nobody back: the one that keeps the time of plain steps known, or
        // a round in which nobody could draft. A plan with drafts has some that could.
        let nobody_held = plan.is_plain() && held == 0;
        let counts = !reading && !nobody_held && sessions < MAX_ROWS;
        let mut began = None;
        if drafted || plan.looks() {
            self.rounds = 0;
        } else if counts {
            self.rounds += 1;
            self.most = self.most.max(self.rounds);
            if self.rounds == STALL + 1 {
                self.episodes += 1;
                began = Some((StallKind::Run, self.episodes));
            }
        }
        let against = !plan.is_plain() || plan.held_by_scales();
        let held = !drafted && !plan.looks() && against;
        if let Some(share) = counts.then(|| self.window.push(held)).flatten() {
            self.share = share;
            self.most_share = self.most_share.max(share);
            let at_least = |part: u64| share * 1000 >= part * SHARE_WINDOW;
            if self.window.high {
                self.window.high = at_least(SHARE_LOW);
            } else if at_least(SHARE_HIGH) {
                self.window.high = true;
                self.shares += 1;
                began = Some((StallKind::Share, self.shares));
            }
        }
        let Some((kind, episode)) = began else {
            return false;
        };
        self.began = Some(StallStart {
            kind,
            episode,
            sessions,
            capable,
            share: self.share,
            scales: governor.scales(),
        });
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::governor::Probe;

    /// A plan of `sessions` in which `capable` could draft and the governor left `held` of them at
    /// depth 0; the others draft one token.
    fn plan(sessions: usize, capable: usize, held: usize) -> Plan {
        let drafting = capable - held;
        Plan {
            depths: (0..sessions).map(|i| usize::from(i < drafting)).collect(),
            late: 0.,
            probe: None,
            capable,
            held,
            extra: 0.,
            scaled: false,
        }
    }

    /// Nobody drafted, though one of two could.
    fn held() -> Plan {
        plan(2, 1, 1)
    }

    /// As [`held`], held back by the scales against the tables.
    fn scaled() -> Plan {
        Plan {
            scaled: true,
            ..held()
        }
    }

    /// A look of the governor: one session drafts one token.
    fn look() -> Plan {
        Plan {
            probe: Some(Probe {
                seat: 0,
                adds: 1.,
                token: 1.,
                look: true,
            }),
            ..plan(1, 1, 0)
        }
    }

    /// One of two drafts.
    fn drafts() -> Plan {
        plan(2, 2, 1)
    }

    fn rounds(stall: &mut Stall, plan: &Plan, reading: bool, drafted: bool, n: u64) -> u64 {
        let governor = Governor::new(3);
        let began = (0..n).filter(|_| stall.round(plan, reading, drafted, &governor));
        began.count() as u64
    }

    /// The rounds `of` of a stall like the one seen on the reference machine, if it was one of the
    /// scales: a probe every 200 rounds, and nobody drafts in the others, held back by the scales.
    fn probed(stall: &mut Stall, of: std::ops::Range<u64>) -> u64 {
        let one = |i: u64| match i % 200 {
            0 => rounds(stall, &drafts(), false, true, 1),
            _ => rounds(stall, &scaled(), false, false, 1),
        };
        of.map(one).sum()
    }

    #[test]
    fn an_episode_counts_once_however_long_it_lasts() {
        let mut stall = Stall::default();
        assert_eq!(rounds(&mut stall, &held(), false, false, STALL), 0);
        assert_eq!((stall.episodes, stall.rounds), (0, STALL));
        // The round after the most that the governor holds by design.
        assert_eq!(rounds(&mut stall, &held(), false, false, 1), 1);
        let began = stall.began.expect("it began");
        assert_eq!(began.kind, StallKind::Run);
        assert_eq!((began.episode, began.sessions, began.capable), (1, 2, 1));
        assert_eq!(began.scales, Governor::new(3).scales());
        assert_eq!(rounds(&mut stall, &held(), false, false, 10 * STALL), 0);
        assert_eq!(stall.episodes, 1);
        assert_eq!((stall.rounds, stall.most), (11 * STALL + 1, 11 * STALL + 1));
        // A second run is a second episode.
        rounds(&mut stall, &plan(1, 1, 0), false, true, 1);
        assert_eq!((stall.rounds, stall.most), (0, 11 * STALL + 1));
        assert_eq!(
            rounds(&mut stall, &plan(4, 4, 4), false, false, STALL + 1),
            1
        );
        assert_eq!(stall.episodes, 2);
        assert_eq!(stall.began.map(|b| (b.episode, b.sessions)), Some((2, 4)));
        // Rounds that the tables would hold back too are none of the window.
        assert_eq!((stall.shares, stall.most_share), (0, 0));
    }

    #[test]
    fn rounds_beside_a_read_never_count() {
        let mut stall = Stall::default();
        assert_eq!(rounds(&mut stall, &held(), true, false, 10 * STALL), 0);
        assert_eq!((stall.rounds, stall.most), (0, 0));
        // Nor do they end a run: it goes on after the read.
        rounds(&mut stall, &held(), false, false, STALL);
        assert_eq!(rounds(&mut stall, &held(), true, false, 10 * STALL), 0);
        assert_eq!(stall.rounds, STALL);
        assert_eq!(rounds(&mut stall, &held(), false, false, 1), 1);
        // One that drafted beside a read does.
        rounds(&mut stall, &held(), true, true, 1);
        assert_eq!(stall.rounds, 0);
    }

    #[test]
    fn a_look_or_a_round_that_drafted_ends_the_run() {
        let mut stall = Stall::default();
        for (end, drafted) in [(drafts(), true), (look(), false), (look(), true)] {
            rounds(&mut stall, &held(), false, false, STALL);
            assert_eq!(rounds(&mut stall, &end, false, drafted, 1), 0);
            assert_eq!(stall.rounds, 0, "{end:?} {drafted}");
        }
        assert_eq!((stall.episodes, stall.most), (0, STALL));
        // Drafts that were planned and did not run end nothing: nobody drafted.
        rounds(&mut stall, &held(), false, false, STALL);
        assert_eq!(rounds(&mut stall, &plan(2, 2, 0), false, false, 1), 1);
    }

    #[test]
    fn rounds_in_which_nobody_could_draft_neither_count_nor_end_a_run() {
        let mut stall = Stall::default();
        rounds(&mut stall, &held(), false, false, STALL);
        let none = [
            // No session with the layer: MTP off for all of them.
            plan(3, 0, 0),
            // The plain step that keeps the time of one known.
            plan(2, 2, 0).with_depths(vec![0, 0]),
            // No row for a draft beside as many sessions.
            plan(MAX_ROWS, MAX_ROWS, MAX_ROWS),
        ];
        for plan in &none {
            assert_eq!(rounds(&mut stall, plan, false, false, 10 * STALL), 0);
            assert_eq!(stall.rounds, STALL, "{plan:?}");
        }
        assert_eq!(
            rounds(&mut stall, &plan(MAX_ROWS - 1, 1, 1), false, false, 1),
            1
        );
    }

    /// What was seen on the reference machine, if probes came now and then: no run is as long as
    /// [`STALL`], and the share counts it once, at the end of the part in which the window is first
    /// whole.
    #[test]
    fn a_probe_every_200_rounds_is_a_stall_of_the_share_and_of_no_run() {
        let mut stall = Stall::default();
        assert_eq!(probed(&mut stall, 1..SHARE_WINDOW), 0);
        assert_eq!(stall.share, 0);
        assert_eq!(probed(&mut stall, SHARE_WINDOW..SHARE_WINDOW + 1), 1);
        let began = stall.began.expect("it began");
        assert_eq!((began.kind, began.episode), (StallKind::Share, 1));
        // 20 probes in the first 4,096 rounds.
        assert_eq!((stall.share, began.share), (4076, 4076));
        assert_eq!(probed(&mut stall, SHARE_WINDOW + 1..15_001), 0);
        assert_eq!((stall.episodes, stall.most, stall.shares), (0, 199, 1));
        assert!(stall.share * 1000 >= SHARE_HIGH * SHARE_WINDOW);
    }

    /// Once counted, the share has to fall below [`SHARE_LOW`] before it can count again: a share
    /// that wavers about [`SHARE_HIGH`] is one episode.
    #[test]
    fn the_share_counts_again_only_after_it_fell_below_the_low() {
        let mut stall = Stall::default();
        rounds(&mut stall, &scaled(), false, false, SHARE_WINDOW);
        assert_eq!(stall.shares, 1);
        // Down to 60 % for long, and up again.
        for _ in 0..4 * PARTS {
            rounds(&mut stall, &scaled(), false, false, 307);
            rounds(&mut stall, &drafts(), false, true, 205);
        }
        assert_eq!(stall.share, 8 * 307);
        rounds(&mut stall, &scaled(), false, false, SHARE_WINDOW);
        assert_eq!((stall.shares, stall.share), (1, SHARE_WINDOW));
        // Below the low, and up again: a second episode, once.
        rounds(&mut stall, &drafts(), false, true, SHARE_WINDOW);
        assert_eq!(stall.share, 0);
        rounds(&mut stall, &scaled(), false, false, 2 * SHARE_WINDOW);
        let began = stall.began.map(|b| (b.kind, b.episode));
        assert_eq!(began, Some((StallKind::Share, 2)));
        assert_eq!((stall.shares, stall.most_share), (2, SHARE_WINDOW));
    }

    /// Rounds that do not count are not of the window: those of a read, of the plain step that
    /// keeps its time known, of no session that could draft, or of no row left. Between rounds held
    /// back by the scales, they leave the window as full of those as before.
    #[test]
    fn rounds_that_do_not_count_are_not_of_the_window() {
        // (plan, beside a read, drafted)
        let none = [
            (drafts(), true, true),
            (plan(3, 0, 0), false, false),
            (plan(2, 2, 0).with_depths(vec![0, 0]), false, false),
            (plan(MAX_ROWS, MAX_ROWS, MAX_ROWS), false, false),
        ];
        for (other, reading, drafted) in none {
            let mut stall = Stall::default();
            for _ in 0..SHARE_WINDOW - 1 {
                rounds(&mut stall, &scaled(), false, false, 1);
                rounds(&mut stall, &other, reading, drafted, 1);
            }
            assert_eq!(stall.shares, 0, "{other:?}");
            rounds(&mut stall, &scaled(), false, false, 1);
            assert_eq!((stall.shares, stall.share), (1, SHARE_WINDOW), "{other:?}");
        }
    }

    /// What the window takes for held back: not rounds that the tables would hold back too, as on a
    /// hard text, nor looks; but drafts that were planned and did not run.
    #[test]
    fn rounds_that_the_tables_would_hold_back_too_are_not_held_back() {
        let mut stall = Stall::default();
        rounds(&mut stall, &held(), false, false, 4 * SHARE_WINDOW);
        assert_eq!((stall.shares, stall.share), (0, 0));
        rounds(&mut stall, &look(), false, false, SHARE_WINDOW);
        assert_eq!((stall.shares, stall.share), (0, 0));
        rounds(&mut stall, &plan(2, 2, 0), false, false, SHARE_WINDOW);
        assert_eq!((stall.shares, stall.share), (1, SHARE_WINDOW));
    }

    impl Plan {
        fn with_depths(self, depths: Vec<usize>) -> Self {
            Self { depths, ..self }
        }
    }
}
