//! Which of the prompts that wait is read next.
//!
//! A short prompt may go ahead of longer ones that came before it. Only the order of reading
//! changes. Nobody loses a slot or KV to one that came later: the choice is among the first requests
//! of the queue that have room now all together, so whoever is passed could still start at once.
//!
//! With [`ReadOrder::Between`] and a runner that can do it, a short prompt may also go ahead of the
//! one that is being read: between two chunks of it the short one is read whole and draws its first
//! token, and then the long one goes on. Otherwise a prompt that is being read is never interrupted.
//!
//! The bound. What a prompt takes to read is counted in chunks ([`cost`]). Each prompt has a loss that
//! others may cause it at most: a quarter of its own reading, and never more than [`MOST`] chunks.
//! Every prompt that goes ahead is charged to all that it passes, for as long as they wait, and one that
//! any of them cannot take any more does not go ahead. So a stream of short prompts without end
//! holds a long one up by the reading of 16 chunks at most, and then it is read. That is about 2.6 s
//! on the reference machine for chunks read on one card, as those of a prompt between always are;
//! what the long one needs to get up to speed again after each such prompt is not in it.
//!
//! The loss goes on counting when its own reading begins, so the bound is the same for those that
//! went ahead of it while it waited and those read between its chunks together. The one that is
//! read takes part in the choice as the first of the row: only a prompt that is cheaper than what
//! is left of it goes between, and what it can lose is a quarter of all of it.
//!
//! The choice goes by what the store is thought to give back. A prompt between that then gets less
//! is charged what it really has to read. So one such prompt can go past the bound, and the next is
//! held to it again.
//!
//! That is the bound on how long its reading waits or stands still. Those that went ahead then
//! draw their answers beside it, which they would have done later, and every chunk waits for a round
//! of theirs too: up to 17 ms on the reference machine. With 128 chunks its first token can be
//! 16 x 0.162 + 128 x 0.017 = 4.8 s later in all. Simulated: 260K behind three prompts of 3K is
//! 0.65 s later when they answer with a token, and 2.4 s when each answers with 4,000.
//!
//! The chunks of the one that is read may also wait for further rounds: those that an answer draws
//! ahead of them whose prompt was read between ([`super::Engine::set_between_answer_tokens`]). They
//! have an account of their own, with the same bound: each costs the prompt [`FURTHER`] parts of a
//! chunk, and no more of them come than it can take ([`further`]). So however many short prompts
//! come, one prompt waits for 128 such rounds at most. At 17 ms a round that is 2.2 s on top of the
//! above, and it can be more: the 17 ms are of a round beside a read, whose drafts are held short,
//! and a further one drafts to the full depth and takes longer when several answers draw in it. Who
//! goes ahead does not depend on that account.
//!
//! All others that draw have their next slice after these rounds, and those that the prompt passed
//! wait for it that much longer. None of them is charged for it. Once a prompt that is read between
//! has opened, its chunks wait for none: no further round comes until it has its first token. One
//! that is submitted while such rounds are drawn opens after them.
//!
//! Measured with a prompt of 3K sent 1 s after one of 220K: its answer of 200 tokens ends after
//! 1.4 s, where it took 8.3 s with one round a chunk, and the long one has its first token no later
//! than before. With an answer of 1,500 tokens, 512 of them drawn so, the long one is 2.6 s later
//! than alone, where it was 1.2 s.
//!
//! What is kept of a prompt that is passed stays in the store until it opens, or nobody passes it
//! ([`super::Runner::pass`]).
//!
//! A quarter also says what short is: a prompt passes only those that take at least four times as
//! long. Prompts of about one length, such as those of several agents, are read as they came.
use crate::prefix::BLOCK;

/// Parts of a chunk that costs are counted in.
const PARTS: usize = 16;
/// Chunks by which others can hold a prompt up at most, however long it is.
pub const MOST: usize = 16;
/// They hold it up by this share of its own reading at most: one part in so many.
pub const SHARE: usize = 4;
/// What a further round costs the prompt whose next chunk waits for it, in parts of a chunk: on the
/// reference machine a round takes about 0.01 s and a chunk 0.11 s.
const FURTHER: usize = 2;

/// The order in which prompts that wait are read. An engine begins with that of arrival, by which
/// the tools of `tools/target` measure; the server asks for `Between` unless told otherwise.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReadOrder {
    /// A short one may go ahead of longer ones, within the bound of this module.
    Short,
    /// The order in which they came.
    #[default]
    Arrival,
    /// As `Short`, and a short one may be read between two chunks of a longer one, within the same
    /// bound. With a runner that cannot do that ([`super::Runner::between`]) it is `Short`.
    Between,
}

impl std::str::FromStr for ReadOrder {
    type Err = ();
    fn from_str(name: &str) -> Result<Self, ()> {
        match name {
            "short" => Ok(Self::Short),
            "arrival" => Ok(Self::Arrival),
            "between" => Ok(Self::Between),
            _ => Err(()),
        }
    }
}

/// What prompts that went ahead of others did so far.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Passes {
    /// Prompts that opened ahead of one that came before them and still waited. Each counts once it
    /// is open, also if it fails or is cancelled before all of it, or any of it, is read.
    pub ahead: u64,
    /// Prompts that opened between two chunks of another, counted alike. One that went ahead of
    /// others that waited as well counts in `ahead` too.
    pub between: u64,
    /// Further rounds that answers to such prompts drew before the next chunk of another
    /// ([`super::Engine::set_between_answer_tokens`]).
    pub further: u64,
    /// The longest that one prompt waited for such others to be read, all of them together, in the
    /// queue and between its own chunks. Not by how much its own reading is slower while they draw.
    pub longest: std::time::Duration,
}

/// What reading a prompt of `len` tokens takes, `known` of which come back from host memory, in parts
/// of a chunk. A chunk that is not full counts whole: the shortest prompt takes a step of the
/// engine too. A block from host memory takes 4 to 7 ms on the reference machine against 115 to 145
/// of one that is read, so one part.
pub(super) fn cost(len: usize, known: usize) -> usize {
    let left = len.saturating_sub(known).div_ceil(BLOCK).max(1);
    left * PARTS + known.div_ceil(BLOCK)
}

/// What others may cost a prompt of cost `own` at most.
pub(super) fn bound(own: usize) -> usize {
    (own / SHARE).min(MOST * PARTS)
}

/// What further rounds cost a prompt of cost `own` with one more, if they cost it `so_far`. None if
/// it cannot take one more: it gives as much for all of them as for the prompts that go ahead of it.
pub(super) fn further(own: usize, so_far: usize) -> Option<usize> {
    Some(so_far + FURTHER).filter(|&cost| cost <= bound(own))
}

/// A prompt in the row that [`next`] chooses from.
#[derive(Debug, Clone, Copy)]
pub(super) struct Place {
    /// What it takes to read from now on.
    pub cost: usize,
    /// What others that go ahead of it may still cost it.
    spare: usize,
}

impl Place {
    /// One that waits. Those that went ahead of it cost it `lost` so far.
    pub fn waiting(cost: usize, lost: usize) -> Self {
        Self::reading(cost, cost, lost)
    }

    /// One that is being read: `left` is not read yet of what cost `whole` when it began. It can
    /// take as much as when it waited, and what it lost then counts on.
    pub fn reading(whole: usize, left: usize, lost: usize) -> Self {
        Self {
            cost: left,
            spare: bound(whole).saturating_sub(lost),
        }
    }

    /// Whether any prompt at all could still go ahead of it: none costs less than a chunk.
    pub fn yields(&self) -> bool {
        self.spare >= PARTS && self.cost > PARTS
    }
}

/// The place of the prompt that is read next, among prompts in the order they came, after the one
/// that is being read if there is one. The cheapest that everyone before it can still take, and of
/// equal ones the first.
pub(super) fn next(row: &[Place]) -> usize {
    // What the ones before can all still take.
    let mut spare = usize::MAX;
    let mut best = 0;
    for (i, place) in row.iter().enumerate() {
        if place.cost <= spare && place.cost < row[best].cost {
            best = i;
        }
        spare = spare.min(place.spare);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunks(n: usize) -> usize {
        cost(n * BLOCK, 0)
    }

    #[test]
    fn a_cost_counts_the_chunks_left_and_a_little_for_what_is_known() {
        assert_eq!(cost(1, 0), PARTS);
        assert_eq!(cost(BLOCK, 0), PARTS);
        assert_eq!(cost(BLOCK + 1, 0), 2 * PARTS);
        // 200K known and 3,000 left: two chunks and 98 parts of one.
        assert_eq!(cost(98 * BLOCK + 3000, 98 * BLOCK), 2 * PARTS + 98);
        assert_eq!(bound(chunks(43)), 43 * PARTS / 4);
        assert_eq!(bound(chunks(128)), MOST * PARTS);
        assert_eq!(bound(chunks(3)), 12);
    }

    /// A quarter of its own reading at most, and never more than 128 rounds.
    #[test]
    fn a_prompt_waits_for_so_many_further_rounds() {
        let rounds = |own: usize| {
            let (mut cost, mut rounds) = (0, 0);
            while let Some(more) = further(own, cost) {
                assert_eq!(more, cost + FURTHER);
                (cost, rounds) = (more, rounds + 1);
            }
            assert!(cost <= bound(own) && cost + FURTHER > bound(own));
            rounds
        };
        assert_eq!(rounds(chunks(1)), 2);
        assert_eq!(rounds(chunks(43)), 86);
        assert_eq!(rounds(chunks(64)), 128);
        assert_eq!(rounds(chunks(512)), 128);
        // A bound that is no whole number of rounds: 17 parts.
        assert_eq!(rounds(4 * PARTS + 4), 8);
        // Nothing of 7 parts or fewer, which no prompt has.
        assert_eq!(rounds(7), 0);
    }

    #[test]
    fn a_short_one_passes_those_that_take_four_times_as_long() {
        let fresh = |lens: &[usize]| {
            let row = lens.iter().map(|&n| Place::waiting(chunks(n), 0));
            row.collect::<Vec<_>>()
        };
        assert_eq!(next(&fresh(&[43])), 0);
        assert_eq!(next(&fresh(&[43, 2])), 1);
        assert_eq!(next(&fresh(&[8, 2])), 1);
        assert_eq!(next(&fresh(&[7, 2])), 0);
        // Alike: as they came.
        assert_eq!(next(&fresh(&[43, 42, 43])), 0);
        // The shortest, and of equal ones the first.
        assert_eq!(next(&fresh(&[43, 8, 2, 2])), 2);
        // It may not pass the second, which is short itself. Then the second goes.
        assert_eq!(next(&fresh(&[43, 3, 1])), 1);
        // The bound of the longest is 16 chunks, not a quarter.
        assert_eq!(next(&fresh(&[128, 16])), 1);
        assert_eq!(next(&fresh(&[128, 17])), 0);
    }

    #[test]
    fn who_was_held_up_as_long_as_it_can_be_goes_first() {
        let next = |row: &[(usize, usize)]| {
            let row = row.iter().map(|&(cost, lost)| Place::waiting(cost, lost));
            super::next(&row.collect::<Vec<_>>())
        };
        let long = chunks(43);
        let lost = bound(long) - chunks(2);
        assert_eq!(next(&[(long, lost), (chunks(2), 0)]), 1);
        assert_eq!(next(&[(long, lost + 1), (chunks(2), 0)]), 0);
        // The second can take it still, the first cannot.
        assert_eq!(next(&[(long, bound(long)), (long, 0), (chunks(1), 0)]), 0);
    }

    /// The one that is read stands first. It can take a quarter of all of its reading, however much
    /// of that is done, but nobody goes between who takes as long as what is left.
    #[test]
    fn the_one_that_is_read_gives_way_to_what_is_cheaper_than_its_rest() {
        // Chunks of it, chunks left, what it lost, and the others that wait.
        let next = |whole: usize, left: usize, lost: usize, waiting: &[usize]| {
            let mut row = vec![Place::reading(chunks(whole), chunks(left), lost)];
            row.extend(waiting.iter().map(|&n| Place::waiting(chunks(n), 0)));
            assert!(super::next(&row) == 0 || row[0].yields());
            super::next(&row)
        };
        assert_eq!(next(43, 42, 0, &[]), 0);
        assert_eq!(next(43, 42, 0, &[2]), 1);
        assert_eq!(next(43, 42, 0, &[10]), 1);
        assert_eq!(next(43, 42, 0, &[11]), 0);
        assert_eq!(next(128, 127, 0, &[16]), 1);
        assert_eq!(next(128, 127, 0, &[17]), 0);
        // By what is left it could take two chunks, by all of it ten. Not one as long as the rest.
        assert_eq!(next(43, 8, 0, &[7]), 1);
        assert_eq!(next(43, 8, 0, &[8]), 0);
        assert_eq!(next(43, 1, 0, &[1]), 0);
        // What it lost counts, wherever it lost it.
        assert_eq!(next(43, 42, chunks(8), &[2]), 1);
        assert_eq!(next(43, 42, chunks(9), &[2]), 0);
        // Those that wait keep their own bounds among each other.
        assert_eq!(next(128, 100, 0, &[43, 2]), 2);
        assert_eq!(next(128, 100, 0, &[6, 2]), 1);
        assert_eq!(next(128, 100, 0, &[43, 11]), 0);
        assert_eq!(next(128, 100, 0, &[2, 2]), 1);
    }

    #[test]
    fn the_orders_have_names() {
        let names = ["short", "arrival", "between", "Between", ""].map(str::parse);
        let orders = [ReadOrder::Short, ReadOrder::Arrival, ReadOrder::Between];
        assert_eq!(names[..3], orders.map(Ok));
        assert_eq!(names[3..], [Err(()), Err(())]);
    }
}
