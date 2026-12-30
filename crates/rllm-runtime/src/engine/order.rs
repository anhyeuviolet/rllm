//! Which of the prompts that wait is read next.
//!
//! A short prompt may go ahead of longer ones that came before it. Only the order of reading
//! changes. A prompt that is being read is never interrupted, and nobody loses a slot or KV to one
//! that came later: the choice is among the first requests of the queue that have room now all
//! together, so whoever is passed could still start at once.
//!
//! The bound. What a prompt takes to read is counted in chunks ([`cost`]). Each prompt has a loss that
//! others may cause it at most: a quarter of its own reading, and never more than [`MOST`] chunks.
//! Every prompt that goes ahead is charged to all that it passes, for as long as they wait, and one that
//! any of them cannot take any more does not go ahead. So a stream of short prompts without end
//! holds a long one up by the reading of 16 chunks at most, about 2.6 s on the reference machine,
//! and then it is read.
//!
//! That is the bound on when its reading begins. Those that went ahead then draw their answers beside
//! it, which they would have done later, and every chunk waits for a round of theirs too: up to 17
//! ms on the reference machine. With 128 chunks its first token can be 16 x 0.162 + 128 x 0.017 =
//! 4.8 s later in all. Simulated: 260K behind three prompts of 3K is 0.65 s later when they answer
//! with a token, and 2.4 s when each answers with 4,000.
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

/// The order in which prompts that wait are read. An engine begins with that of arrival, by which
/// the tools of `tools/target` measure; the server asks for `Short` unless told otherwise.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ReadOrder {
    /// A short one may go ahead of longer ones, within the bound of this module.
    Short,
    /// The order in which they came.
    #[default]
    Arrival,
}

impl std::str::FromStr for ReadOrder {
    type Err = ();
    fn from_str(name: &str) -> Result<Self, ()> {
        match name {
            "short" => Ok(Self::Short),
            "arrival" => Ok(Self::Arrival),
            _ => Err(()),
        }
    }
}

/// What prompts that went ahead of others did so far.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Passes {
    /// Prompts that were read ahead of one that came before them.
    pub ahead: u64,
    /// The longest that one prompt waited for such others to be read, all of them together. Not by
    /// how much its own reading is slower while they draw.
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

/// The place of the prompt that is read next, among prompts in the order they came: what each costs,
/// and what those that went ahead of it cost so far. The cheapest that everyone before it can
/// still take, and of equal ones the first.
pub(super) fn next(waiting: &[(usize, usize)]) -> usize {
    // What the ones before can all still take.
    let mut spare = usize::MAX;
    let mut best = 0;
    for (i, &(own, lost)) in waiting.iter().enumerate() {
        if own <= spare && own < waiting[best].0 {
            best = i;
        }
        spare = spare.min(bound(own).saturating_sub(lost));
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

    #[test]
    fn a_short_one_passes_those_that_take_four_times_as_long() {
        let fresh = |lens: &[usize]| lens.iter().map(|&n| (chunks(n), 0)).collect::<Vec<_>>();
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
        let long = chunks(43);
        let lost = bound(long) - chunks(2);
        assert_eq!(next(&[(long, lost), (chunks(2), 0)]), 1);
        assert_eq!(next(&[(long, lost + 1), (chunks(2), 0)]), 0);
        // The second can take it still, the first cannot.
        assert_eq!(next(&[(long, bound(long)), (long, 0), (chunks(1), 0)]), 0);
    }
}
