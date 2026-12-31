//! Which prompts are on their way, and which staging buffers hold a chunk of which.
//!
//! Two prompts may be on their way at a time: a long one, and a short one that is read between two
//! chunks of it. There are two sets of staging buffers. A prompt alone stages a chunk ahead through one
//! while the card reads from the other. With two prompts each has at most one chunk staged, and no
//! prompt ever stages over the chunk of the other: the check before a chunk is read compares the
//! tokens on the host, so bytes written over on the card would be read with no error.
//!
//! A session that was dropped without [`super::Model::close`] is on no list any more: it keeps no
//! buffer from the others, and its prompt is not on its way. The front hears only of a close. A prompt
//! that was open there stays open until the next one takes the front, and holds it back until then.
use std::rc::{Rc, Weak};

/// A session as these lists know it.
#[derive(Debug, Clone)]
pub(super) struct Owner {
    serial: u64,
    alive: Weak<()>,
}

impl Owner {
    /// The session `serial`, which holds `alive` for as long as it lives.
    pub(super) fn new(serial: u64, alive: &Rc<()>) -> Self {
        Self {
            serial,
            alive: Rc::downgrade(alive),
        }
    }
    fn lives(&self) -> bool {
        self.alive.strong_count() > 0
    }
}

/// What each of the two sets of staging buffers holds, `T`, and for whom.
pub(super) struct Slots<T> {
    held: [Option<(Owner, T)>; 2],
    /// The buffers that the next chunk goes through if they are free: not those that the last chunk
    /// was read from, as the card may still be at it.
    next: usize,
}

impl<T> Slots<T> {
    pub(super) fn new() -> Self {
        Self {
            held: [None, None],
            next: 0,
        }
    }
    /// The slot that a chunk of the session `serial` may be staged in: one that holds no chunk of
    /// another session. None if both do.
    pub(super) fn free(&self, serial: u64) -> Option<usize> {
        let others = |slot: usize| {
            let held = self.held[slot].as_ref();
            held.is_some_and(|(owner, _)| owner.serial != serial && owner.lives())
        };
        [self.next, 1 - self.next]
            .into_iter()
            .find(|&slot| !others(slot))
    }
    /// A chunk of `owner` is in `slot`, which [`Slots::free`] gave.
    pub(super) fn put(&mut self, slot: usize, owner: Owner, what: T) {
        // A session has one chunk staged at most.
        self.take(owner.serial);
        self.held[slot] = Some((owner, what));
        self.next = 1 - slot;
    }
    /// What is staged of the session `serial`. Its slot is free from now on: whoever stages there
    /// waits on the card for the read of what was in it.
    pub(super) fn take(&mut self, serial: u64) -> Option<T> {
        let mut held = self.held.iter_mut();
        let taken = held.find_map(|held| held.take_if(|(owner, _)| owner.serial == serial));
        taken.map(|(_, what)| what)
    }
    #[cfg(test)]
    pub(super) fn of(&self, serial: u64) -> Option<&T> {
        let mut held = self.held.iter().flatten();
        held.find(|(owner, _)| owner.serial == serial)
            .map(|(_, what)| what)
    }
    /// The card reads what is in `slot`: the next chunk goes through the other one, if it can.
    pub(super) fn read_from(&mut self, slot: usize) {
        self.next = 1 - slot;
    }
    /// No chunk of a session that lives is staged.
    pub(super) fn is_empty(&self) -> bool {
        !self.held.iter().flatten().any(|(owner, _)| owner.lives())
    }
}

/// The sessions whose prompts are read in part.
#[derive(Debug, Default)]
pub(super) struct OnTheWay(Vec<Owner>);

impl OnTheWay {
    /// After a read of the prompt of `owner`: whether more of it is left.
    pub(super) fn set(&mut self, owner: Owner, left: bool) {
        self.remove(owner.serial);
        self.0.retain(Owner::lives);
        if left {
            self.0.push(owner);
        }
    }
    pub(super) fn remove(&mut self, serial: u64) {
        self.0.retain(|owner| owner.serial != serial);
    }
    pub(super) fn len(&self) -> usize {
        self.0.iter().filter(|owner| owner.lives()).count()
    }
    /// Those but for the session `serial`.
    pub(super) fn others(&self, serial: u64) -> usize {
        let others = self.0.iter().filter(|owner| owner.serial != serial);
        others.filter(|owner| owner.lives()).count()
    }
    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A session that lives as long as this does.
    struct Fake(u64, Rc<()>);
    impl Fake {
        fn new(serial: u64) -> Self {
            Self(serial, Rc::new(()))
        }
        fn owner(&self) -> Owner {
            Owner::new(self.0, &self.1)
        }
    }

    /// Stages `what` for `session`, and says where. None if there is no slot for it.
    fn stage(slots: &mut Slots<&'static str>, s: &Fake, what: &'static str) -> Option<usize> {
        let slot = slots.free(s.0)?;
        slots.put(slot, s.owner(), what);
        Some(slot)
    }

    /// Reads what is staged for `session` from `slot`.
    fn read(slots: &mut Slots<&'static str>, s: &Fake, slot: usize) -> Option<&'static str> {
        let what = slots.take(s.0);
        slots.read_from(slot);
        what
    }

    #[test]
    fn a_prompt_alone_takes_the_two_slots_in_turn() {
        let (mut slots, a) = (Slots::new(), Fake::new(1));
        let mut at = stage(&mut slots, &a, "a").expect("both are free");
        assert_eq!(at, 0);
        for turn in 1..6 {
            assert_eq!(read(&mut slots, &a, at), Some("a"));
            at = stage(&mut slots, &a, "a").expect("the other is free");
            assert_eq!(at, turn % 2);
        }
    }

    /// B reads three chunks between two of A, through the one slot that A leaves it, whichever that
    /// is. The chunk of A stays, and A goes on through the two in turn.
    #[test]
    fn a_prompt_between_never_takes_the_slot_of_the_other() {
        for before in 1..4 {
            let (mut slots, a, b) = (Slots::new(), Fake::new(1), Fake::new(2));
            let mut at = stage(&mut slots, &a, "a").expect("free");
            for _ in 0..before {
                assert_eq!(read(&mut slots, &a, at), Some("a"));
                at = stage(&mut slots, &a, "a").expect("free");
            }
            for _ in 0..3 {
                assert_eq!(stage(&mut slots, &b, "b"), Some(1 - at));
                assert_eq!(slots.of(1), Some(&"a"));
                assert_eq!(read(&mut slots, &b, 1 - at), Some("b"));
            }
            assert_eq!(read(&mut slots, &a, at), Some("a"));
            // Not the one that the card reads now.
            assert_eq!(stage(&mut slots, &a, "a"), Some(1 - at));
        }
    }

    #[test]
    fn with_both_slots_taken_nothing_is_staged_and_nothing_lost() {
        let (mut slots, a, b, c) = (Slots::new(), Fake::new(1), Fake::new(2), Fake::new(3));
        assert_eq!(stage(&mut slots, &a, "a"), Some(0));
        assert_eq!(stage(&mut slots, &b, "b"), Some(1));
        assert_eq!(stage(&mut slots, &c, "c"), None);
        assert_eq!((slots.of(1), slots.of(2)), (Some(&"a"), Some(&"b")));
        assert_eq!(slots.take(3), None);
        // One that has a chunk staged already may only stage over its own.
        let own = slots.free(1).expect("its own");
        assert_eq!(own, 0);
        slots.put(own, a.owner(), "a again");
        assert_eq!((slots.of(1), slots.of(2)), (Some(&"a again"), Some(&"b")));
        assert_eq!(read(&mut slots, &b, 1), Some("b"));
        assert_eq!(stage(&mut slots, &c, "c"), Some(1));
    }

    #[test]
    fn a_session_that_went_holds_no_slot() {
        let (mut slots, a, b) = (Slots::new(), Fake::new(1), Fake::new(2));
        stage(&mut slots, &a, "a");
        stage(&mut slots, &b, "b");
        assert!(!slots.is_empty());
        drop(a);
        assert_eq!(slots.free(3), Some(0));
        assert!(!slots.is_empty(), "the other still has its chunk");
        drop(b);
        assert!(slots.is_empty());
    }

    /// A is on its way from its first read to its draw, whatever B does meanwhile.
    #[test]
    fn a_prompt_is_on_its_way_whatever_another_does() {
        let (mut way, a) = (OnTheWay::default(), Fake::new(1));
        assert!(way.is_empty());
        way.set(a.owner(), true);
        way.set(a.owner(), true);
        assert_eq!(way.len(), 1);
        // One that draws at once, one of several chunks, and one that is closed in the middle.
        way.set(Fake::new(2).owner(), false);
        assert_eq!(way.len(), 1);
        let b = Fake::new(3);
        way.set(b.owner(), true);
        assert_eq!(way.len(), 2);
        assert_eq!([1, 3, 4].map(|serial| way.others(serial)), [1, 1, 2]);
        way.set(b.owner(), false);
        assert_eq!(way.len(), 1);
        way.set(b.owner(), true);
        way.remove(3);
        assert_eq!(way.len(), 1);
        // One dropped without a close.
        way.set(b.owner(), true);
        drop(b);
        assert_eq!((way.len(), way.others(4)), (1, 1));
        way.set(a.owner(), false);
        assert!(way.is_empty());
    }
}
