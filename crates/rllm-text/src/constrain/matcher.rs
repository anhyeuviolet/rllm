//! Where an answer is in its grammar, and the tokens that may come next.
use super::{
    Grammar,
    dfa::{Dfa, ESCAPES, Form, marks},
    limits::{
        MAX_DEPTH, MAX_FRAMES, MAX_MASKS, MAX_PARTIAL, MAX_READY, MAX_SINGLES, MAX_THREADS,
        MAX_WORK, MIN_PUSH,
    },
    program::{NO_LIMIT, Node, Program},
    vocabulary::{Branch, NONE, Vocabulary},
};
use crate::{Result, fail, mask::TokenMask};
use std::{
    collections::{HashMap, HashSet},
    hash::{BuildHasherDefault, Hasher},
    sync::Arc,
};

/// One way in which the text so far fits: a node, how far it is through it, and who waits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Thread {
    node: u32,
    /// The caller, in [`Frames`]. 0: none.
    stack: u32,
    aux: u64,
}

/// A call under way: where it comes back to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct Frame {
    node: u32,
    stack: u32,
    aux: u64,
    /// Objects and arrays open around the called rule.
    depth: u16,
}

/// The calls, each once: threads that wait for the same have the same number.
#[derive(Debug, Clone)]
struct Frames {
    all: Vec<Frame>,
    ids: HashMap<Frame, u32, BuildHasherDefault<Quick>>,
}

impl Frames {
    fn new() -> Self {
        // The first stands for no caller.
        let none = Frame {
            node: u32::MAX,
            stack: 0,
            aux: 0,
            depth: 0,
        };
        Self {
            all: vec![none],
            ids: HashMap::default(),
        }
    }
    fn push(&mut self, frame: Frame) -> u32 {
        let next = self.all.len() as u32;
        *self.ids.entry(frame).or_insert_with(|| {
            self.all.push(frame);
            next
        })
    }
    /// Forgets those after the first `n`.
    fn cut(&mut self, n: usize) {
        for frame in self.all.drain(n..) {
            self.ids.remove(&frame);
        }
    }
}

/// A hash of a few numbers of our own, for speed.
#[derive(Default)]
struct Quick(u64);
impl Hasher for Quick {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        bytes.iter().for_each(|&b| self.write_u64(b.into()));
    }
    fn write_u16(&mut self, n: u16) {
        self.write_u64(n.into());
    }
    fn write_u32(&mut self, n: u32) {
        self.write_u64(n.into());
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0.rotate_left(5) ^ n).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

/// `aux` of [`Node::Free`]: characters so far, what the UTF-8 lacks, what an escape lacks, how
/// much of a mark is there.
#[derive(Clone, Copy)]
struct Inside {
    count: u32,
    utf8: u8,
    escape: u8,
    mark: u8,
}
impl Inside {
    fn of(aux: u64) -> Self {
        Self {
            count: aux as u32,
            utf8: (aux >> 32) as u8,
            escape: (aux >> 40) as u8,
            mark: (aux >> 48) as u8,
        }
    }
    fn aux(self) -> u64 {
        u64::from(self.count)
            | u64::from(self.utf8) << 32
            | u64::from(self.escape) << 40
            | u64::from(self.mark) << 48
    }
}

/// One byte of UTF-8. State 0: between characters. None: not UTF-8.
fn utf8(state: u8, byte: u8) -> Option<u8> {
    let go_on = |low: u8, high: u8, next: u8| (low..=high).contains(&byte).then_some(next);
    match state {
        0 => match byte {
            0..=0x7f => Some(0),
            0xc2..=0xdf => Some(1),
            0xe0 => Some(4),
            0xed => Some(5),
            0xe1..=0xef => Some(2),
            0xf0 => Some(6),
            0xf4 => Some(7),
            0xf1..=0xf3 => Some(3),
            _ => None,
        },
        1 => go_on(0x80, 0xbf, 0),
        2 => go_on(0x80, 0xbf, 1),
        3 => go_on(0x80, 0xbf, 2),
        4 => go_on(0xa0, 0xbf, 1),
        5 => go_on(0x80, 0x9f, 1),
        6 => go_on(0x90, 0xbf, 2),
        _ => go_on(0x80, 0x8f, 2),
    }
}

const BACKSLASH: u8 = 1;
/// After `\u`, and then after a first digit `d`. No `\uD800` to `\uDFFF`: half a character is no
/// text for every reader of JSON, and the model can write the character itself.
const HEX: u8 = 2;
const HEX_D: u8 = 3;
/// So many hexadecimal digits are left: `HEX_LEFT + n`.
const HEX_LEFT: u8 = 3;

/// The next state of an escape, 0 at its end.
fn escape(state: u8, byte: u8) -> Option<u8> {
    match state {
        BACKSLASH if byte == b'u' => Some(HEX),
        BACKSLASH => {
            let known = byte == b'/' || ESCAPES.iter().any(|e| e.0 == byte);
            known.then_some(0)
        }
        _ if !byte.is_ascii_hexdigit() => None,
        HEX if byte.eq_ignore_ascii_case(&b'd') => Some(HEX_D),
        HEX => Some(HEX_LEFT + 3),
        HEX_D => (byte <= b'7').then_some(HEX_LEFT + 2),
        left if left == HEX_LEFT + 1 => Some(0),
        left => Some(left - 1),
    }
}

/// Blanks: 0 is none yet, 1 one space and no more, then a newline and spaces or tabs after it.
const SPACE: u64 = 1;
const NEWLINE: u64 = 2;
const MOST_SPACES: u64 = 128;
const TAB: u64 = 1000;
const MOST_TABS: u64 = 32;

fn blank(state: u64, byte: u8) -> Option<u64> {
    match (state, byte) {
        (0, b' ') => Some(SPACE),
        (0, b'\n') => Some(NEWLINE),
        (NEWLINE, b'\t') => Some(TAB + 1),
        (NEWLINE..TAB, b' ') if state < NEWLINE + MOST_SPACES => Some(state + 1),
        (TAB.., b'\t') if state < TAB + MOST_TABS => Some(state + 1),
        _ => None,
    }
}

/// `aux` of [`Node::List`]: what came last, the blanks since then, and the items so far. 0 as a
/// whole: the `[`.
const AFTER: u8 = 1;
const COMMA: u8 = 2;
fn list(phase: u8, blanks: u64, count: u32) -> u64 {
    u64::from(count) | blanks << 32 | u64::from(phase) << 56
}

/// The work of one byte for one thread, which may start calls.
struct Run<'a> {
    program: &'a Program,
    frames: &'a mut Frames,
    /// Threads still to follow to where they take a byte.
    open: Vec<Thread>,
    /// Threads looked at.
    work: usize,
    /// A thread was left out because there were too many.
    dropped: bool,
    /// The threads of the place where [`Self::has`] looked last, if there were many, and the
    /// place.
    known: HashSet<Thread, BuildHasherDefault<Quick>>,
    known_in: Option<(*const Thread, usize)>,
    /// Whether it may take equal bytes at once ([`Self::jump`]). Tests look without it too.
    jumps: bool,
}

impl Run<'_> {
    /// The threads after `bytes`. None if that takes more than `most` work.
    fn walk(&mut self, from: &[Thread], bytes: &[u8], most: usize) -> Option<Vec<Thread>> {
        let mut now = from.to_vec();
        let mut at = 0;
        while let Some(&byte) = bytes.get(at) {
            let mut next = Vec::new();
            for &t in &now {
                if self.work > most {
                    return None;
                }
                if self.full(&next, 0) {
                    break;
                }
                self.step(t, byte, &mut next, 0);
            }
            at += 1;
            let again = bytes[at..].iter().take_while(|&&b| b == byte).count();
            if again > 0 {
                self.work += 1 + now.len() / 16;
                at += self.jump(&now, &mut next, byte, again as u64);
            }
            now = next;
        }
        Some(now)
    }

    /// Takes `byte` up to `again` more times at once, where `next` came out of `now` with it, and
    /// says how often. That goes where every thread is as it was, but for a count that is one
    /// more: what a thread leads to is the same whatever its count, until that is at its limit,
    /// and one with a count comes from nowhere but itself with one less. So the same step happens
    /// again, with the counts one more each time.
    fn jump(&self, now: &[Thread], next: &mut [Thread], byte: u8, again: u64) -> usize {
        if now.len() != next.len() || !self.jumps {
            return 0;
        }
        let mut most = again;
        for (a, b) in now.iter().zip(&*next) {
            match self.goes_on(a, b, byte) {
                Some(room) if room > 0 => most = most.min(room),
                _ => return 0,
            }
        }
        for (a, b) in now.iter().zip(next) {
            b.aux += (b.aux - a.aux) * most;
        }
        most as usize
    }

    /// How often `byte` may come again where thread `a` became `b` with it, if `b` is the same or
    /// has a count that is one more. None if it is another one.
    fn goes_on(&self, a: &Thread, b: &Thread, byte: u8) -> Option<u64> {
        if a == b {
            return Some(u64::MAX);
        }
        if (a.node, a.stack) != (b.node, b.stack) {
            return None;
        }
        // Spaces or tabs after a newline.
        let blanks = |a: u64, b: u64| match b {
            _ if a < NEWLINE || b != a + 1 => None,
            ..TAB => Some(NEWLINE + MOST_SPACES - b),
            _ if a > TAB => Some(TAB + MOST_TABS - b),
            _ => None,
        };
        match self.program.nodes[a.node as usize] {
            Node::Blank { .. } => blanks(a.aux, b.aux),
            Node::List { .. } => {
                let same = a.aux ^ b.aux;
                let of = |aux: u64| aux >> 32 & 0xff_ffff;
                (same & !(0xff_ffff << 32) == 0)
                    .then(|| blanks(of(a.aux), of(b.aux)))
                    .flatten()
            }
            Node::Free { form, min, max, .. } => {
                let ends = match form {
                    Form::Json | Form::Call => b'"',
                    Form::Raw => b'\n',
                };
                // Its count says whether it may end.
                if b.aux != a.aux + 1 || byte == ends {
                    return None;
                }
                let most = if max == NO_LIMIT { min } else { max };
                Some(u64::from(most.checked_sub(b.aux as u32)?))
            }
            _ => None,
        }
    }

    fn room(&self, stack: u32) -> u16 {
        MAX_DEPTH - self.frames.all[stack as usize].depth
    }

    /// Adds the threads that `thread` leads to without a byte to `out[from..]`, each once.
    fn enter(&mut self, thread: Thread, out: &mut Vec<Thread>, from: usize) {
        let program = self.program;
        debug_assert!(self.open.is_empty());
        self.open.push(thread);
        while let Some(t) = self.open.pop() {
            self.work += 1;
            if self.full(out, from) {
                self.open.clear();
                break;
            }
            if program.need[t.node as usize] > self.room(t.stack) {
                continue;
            }
            match program.nodes[t.node as usize] {
                Node::Either { from, to } => {
                    let all = &program.either[from as usize..to as usize];
                    self.open
                        .extend(all.iter().rev().map(|&node| Thread { node, ..t }));
                    continue;
                }
                Node::Call { rule, level, next } => {
                    self.call(rule, level, next, 0, t.stack);
                    continue;
                }
                Node::Return => {
                    let Frame {
                        node, stack, aux, ..
                    } = self.frames.all[t.stack as usize];
                    self.open.push(Thread { node, stack, aux });
                    continue;
                }
                Node::Dfa { dfa, next } => {
                    let dfa = &program.dfas[dfa as usize];
                    let accepts = dfa.accepts(t.aux as u32);
                    // A text after it waits for its first byte: a state that may end anywhere is
                    // one thread, not two.
                    let waits = accepts && self.first(next).is_some();
                    if accepts && !waits {
                        self.open.push(at(next, t.stack));
                    }
                    if !waits && !dfa.goes_on(t.aux as u32) {
                        continue;
                    }
                }
                Node::Blank { next } => self.open.push(at(next, t.stack)),
                Node::List {
                    item,
                    min,
                    max,
                    level,
                    ..
                } => {
                    let (phase, count) = ((t.aux >> 56) as u8, t.aux as u32);
                    if phase != AFTER && count < max && self.item_fits(item, level, t.stack) {
                        // Without a limit the count stops where it says nothing.
                        let count = match max {
                            NO_LIMIT => count.saturating_add(1).min(min),
                            _ => count + 1,
                        };
                        self.call(item, level, t.node, list(AFTER, 0, count), t.stack);
                    }
                }
                _ => {}
            }
            self.keep(t, out, from);
        }
    }

    /// Adds a thread that takes a byte to `out[from..]`, if it is not there.
    fn keep(&mut self, t: Thread, out: &mut Vec<Thread>, from: usize) {
        if !self.has(t, out, from) && !self.full(out, from) {
            out.push(t);
        }
    }

    /// Whether `out[from..]`, in which each is once, has the thread. Few are looked through; of
    /// more there is a set, or a byte would take as long as the square of their number.
    fn has(&mut self, t: Thread, out: &[Thread], from: usize) -> bool {
        const FEW: usize = 32;
        let here = &out[from..];
        if here.len() < FEW {
            // Every place begins so, and what was known of the one before is over.
            self.known_in = None;
            self.work += here.len() / 16;
            return here.contains(&t);
        }
        self.work += 2;
        let place = Some((out.as_ptr(), from));
        if self.known_in != place {
            self.known.clear();
            self.known_in = place;
            self.work += here.len() / 8;
        }
        self.known.extend(&here[self.known.len()..]);
        self.known.contains(&t)
    }

    /// Whether `out[from..]` takes no more threads. What is left out is not missed: every thread
    /// that is there can be finished. Whoever asks goes on with nothing else then, so a byte
    /// takes no longer than to find so many threads.
    fn full(&mut self, out: &[Thread], from: usize) -> bool {
        let full = out.len() - from >= MAX_THREADS;
        self.dropped |= full;
        full
    }

    /// The first byte of a text.
    fn first(&self, node: u32) -> Option<u8> {
        match self.program.nodes[node as usize] {
            Node::Text { from, .. } => Some(self.program.bytes[from as usize]),
            _ => None,
        }
    }

    fn item_fits(&self, item: u32, level: u16, stack: u32) -> bool {
        let start = self.program.rules[item as usize];
        self.program.need[start as usize].saturating_add(level) <= self.room(stack)
    }

    /// Opens a thread in `rule`, which comes back to `node` with `aux`.
    fn call(&mut self, rule: u32, level: u16, node: u32, aux: u64, stack: u32) {
        let depth = self.frames.all[stack as usize].depth + level;
        if depth > MAX_DEPTH {
            return;
        }
        let stack = self.frames.push(Frame {
            node,
            stack,
            aux,
            depth,
        });
        self.open.push(at(self.program.rules[rule as usize], stack));
    }

    /// The threads after `byte`, added to `out[from..]`.
    fn step(&mut self, t: Thread, byte: u8, out: &mut Vec<Thread>, from: usize) {
        self.work += 1;
        let program = self.program;
        match program.nodes[t.node as usize] {
            Node::Text { from: a, to, next } => {
                let place = a + t.aux as u32;
                if program.bytes[place as usize] != byte {
                } else if place + 1 == to {
                    self.enter(at(next, t.stack), out, from);
                } else {
                    let aux = t.aux + 1;
                    self.keep(Thread { aux, ..t }, out, from);
                }
            }
            Node::Dfa { dfa, next } => {
                let dfa = &program.dfas[dfa as usize];
                let first = self.first(next);
                if first == Some(byte) && dfa.accepts(t.aux as u32) {
                    self.step(at(next, t.stack), byte, out, from);
                }
                if let Some(state) = dfa.step(t.aux as u32, byte) {
                    let aux = u64::from(state);
                    match first.is_none() && dfa.accepts(state) {
                        true => self.enter(Thread { aux, ..t }, out, from),
                        false => self.keep(Thread { aux, ..t }, out, from),
                    }
                }
            }
            Node::Free {
                form,
                min,
                max,
                next,
            } => {
                let inside = Inside::of(t.aux);
                let whole = inside.utf8 == 0 && inside.escape == 0;
                let closes = match form {
                    Form::Json | Form::Call => byte == b'"',
                    Form::Raw => byte == b'\n',
                };
                if closes && whole && inside.count >= min {
                    self.enter(at(next, t.stack), out, from);
                }
                if let Some(aux) = free(form, min, max, inside, byte) {
                    let aux = aux.aux();
                    self.keep(Thread { aux, ..t }, out, from);
                }
            }
            Node::Name { names, other, next } => {
                let names = &program.dfas[names as usize];
                let inside = Inside::of(t.aux);
                if byte == b'"' && inside.escape == 0 {
                    // Never the name of a field that is there, nor one without a letter.
                    let known = inside.count == 0 || names.accepts(inside.count);
                    if inside.utf8 == 0 && !known {
                        self.enter(at(next, t.stack), out, from);
                    }
                    return;
                }
                let Node::Free { form, .. } = program.nodes[other as usize] else {
                    unreachable!("a name goes on as a string");
                };
                if let Some((inside, differs)) = name(form, names, inside, byte) {
                    let node = if differs { other } else { t.node };
                    let aux = inside.aux();
                    self.keep(Thread { node, aux, ..t }, out, from);
                }
            }
            Node::Blank { .. } => {
                if let Some(aux) = blank(t.aux, byte) {
                    self.enter(Thread { aux, ..t }, out, from);
                }
            }
            Node::List {
                item,
                min,
                max,
                level,
                next,
            } => {
                let (phase, blanks) = ((t.aux >> 56) as u8, t.aux >> 32 & 0xff_ffff);
                let count = t.aux as u32;
                if let Some(blanks) = blank(blanks, byte) {
                    // After an item only the `]` follows blanks.
                    if phase != AFTER || count >= min {
                        let aux = list(phase, blanks, count);
                        self.enter(Thread { aux, ..t }, out, from);
                    }
                } else if byte == b']' && phase != COMMA && count >= min {
                    self.enter(at(next, t.stack), out, from);
                } else if byte == b','
                    && phase == AFTER
                    && blanks == 0
                    && count < max
                    && self.item_fits(item, level, t.stack)
                {
                    let aux = list(COMMA, 0, count);
                    self.enter(Thread { aux, ..t }, out, from);
                }
            }
            Node::Either { .. } | Node::Call { .. } | Node::Return => {
                unreachable!("followed when it was entered")
            }
            Node::Token { .. } | Node::End => {}
        }
    }
}

fn at(node: u32, stack: u32) -> Thread {
    Thread {
        node,
        stack,
        aux: 0,
    }
}

/// The inside of the name of a field after one more byte, whose `count` is the state in `names`,
/// and whether it differs from all of them now. Escapes have one letter here: `\u0061` could be
/// the `a` of a name that is there.
fn name(form: Form, names: &Dfa, inside: Inside, byte: u8) -> Option<(Inside, bool)> {
    let begins = byte == b'\\' && inside.escape == 0;
    if begins && inside.utf8 == 0 {
        let (escape, mark) = (BACKSLASH, 0);
        let inside = Inside {
            escape,
            mark,
            ..inside
        };
        return Some((inside, false));
    }
    let (byte, utf8, mark) = match inside.escape {
        0 if byte < 0x20 || begins => return None,
        0 if form == Form::Json => (byte, utf8(inside.utf8, byte)?, 0),
        0 => {
            let mark = marks().step(inside.mark, byte)?;
            (byte, utf8(inside.utf8, byte)?, mark)
        }
        _ => (ESCAPES.iter().find(|e| e.0 == byte)?.1, 0, 0),
    };
    let state = names.step(inside.count, byte);
    let inside = Inside {
        count: state.unwrap_or(0),
        utf8,
        escape: 0,
        mark,
    };
    Some((inside, state.is_none()))
}

/// The inside of a string after one more byte of its text.
fn free(form: Form, min: u32, max: u32, inside: Inside, byte: u8) -> Option<Inside> {
    let Inside {
        count,
        utf8: partial,
        escape: escaped,
        mark,
    } = inside;
    if escaped != 0 {
        let escape = escape(escaped, byte)?;
        return Some(Inside { escape, ..inside });
    }
    let next = utf8(partial, byte)?;
    // A character counts at its first byte. Without a limit the count stops where it says nothing.
    let count = match partial {
        0 if max == NO_LIMIT => count.saturating_add(1).min(min),
        0 if count == max => return None,
        0 => count + 1,
        _ => count,
    };
    let escape = u8::from(form.quoted() && byte == b'\\') * BACKSLASH;
    if form.quoted() && (byte < 0x20 || byte == b'"') {
        return None;
    }
    let mark = match form {
        Form::Json => 0,
        Form::Raw | Form::Call => marks().step(mark, byte)?,
    };
    Some(Inside {
        count,
        utf8: next,
        escape,
        mark,
    })
}

/// An answer under way that has to fit a [`Grammar`].
#[derive(Clone)]
pub struct Matcher {
    grammar: Arc<Grammar>,
    vocabulary: Arc<Vocabulary>,
    /// The tokens that end an answer.
    ends: Arc<[u32]>,
    frames: Frames,
    threads: Vec<Thread>,
    masks: HashMap<Thread, Arc<TokenMask>>,
    /// Those that were found ahead of time, for every answer of the grammar. They are of places
    /// outside of any call.
    begun: Arc<HashMap<Thread, Arc<TokenMask>>>,
    /// Those of the last masks that took too much work, and how far they got: the next step goes
    /// on there, so a pattern that lets nearly everything pass is slow for a step or two and not
    /// for the whole answer.
    parts: Vec<(Thread, Arc<TokenMask>, Vec<usize>)>,
    /// Masks that lack tokens because they took too much work.
    cut: u64,
    /// Tokens after which ways were left out for good.
    lost: u64,
    /// Work since the last mask that came off no share.
    owed: usize,
    /// All steps so far.
    #[cfg(test)]
    took: std::cell::Cell<usize>,
    /// So many calls are too many to keep those that are over.
    forget_at: usize,
}

const FORGET_AT: usize = 4096;

impl Matcher {
    pub fn new(grammar: Arc<Grammar>, vocabulary: Arc<Vocabulary>, ends: Arc<[u32]>) -> Self {
        let mut out = Self {
            grammar,
            vocabulary,
            ends,
            frames: Frames::new(),
            threads: Vec::new(),
            masks: HashMap::new(),
            begun: Arc::default(),
            parts: Vec::new(),
            cut: 0,
            lost: 0,
            owed: 0,
            #[cfg(test)]
            took: Default::default(),
            forget_at: FORGET_AT,
        };
        let mut threads = Vec::new();
        let start = at(out.grammar.program.start, 0);
        run(&out.grammar.program, &mut out.frames).enter(start, &mut threads, 0);
        out.threads = threads;
        out
    }

    /// Whether the answer may end here.
    pub fn complete(&self) -> bool {
        let nodes = &self.grammar.program.nodes;
        let mut all = self.threads.iter();
        all.any(|t| matches!(nodes[t.node as usize], Node::End))
    }

    /// How many masks lacked tokens so far, because finding all took more than one may. The next
    /// one may have them.
    pub fn cut(&self) -> u64 {
        self.cut
    }

    /// How often ways were left out for the rest of the answer, because there were more than are
    /// followed.
    pub fn lost(&self) -> u64 {
        self.lost
    }

    /// [`Self::follow`] for an answer that shares its work with no other: what it takes comes off
    /// the next mask.
    pub fn push(&mut self, id: u32, bytes: &[u8]) -> Result<()> {
        let mut left = MAX_WORK;
        let followed = self.follow(id, bytes, &mut left);
        self.owed += MAX_WORK - left;
        followed
    }

    /// The next token of the answer, whose bytes are `bytes`. An error if it does not fit; then
    /// nothing changes. A token that ends the answer changes nothing.
    ///
    /// `left`: the work that may go into it and into the mask after it, as in [`Self::mask`]. Where
    /// that does not do, the ways are followed one by one for a little longer
    /// ([`MIN_PUSH`]). Those that are found by then go on, and the others are [`lost`](Self::lost).
    /// Only if none is found it is an error.
    pub fn follow(&mut self, id: u32, bytes: &[u8], left: &mut usize) -> Result<()> {
        if self.ends.contains(&id) {
            return match self.complete() {
                true => Ok(()),
                false => fail("the answer ends before its grammar does"),
            };
        }
        let next = if (id as usize) < self.vocabulary.ordinary() {
            self.after(bytes, left)?
        } else {
            let program = &self.grammar.program;
            let mut run = run(program, &mut self.frames);
            let mut next = Vec::new();
            for t in &self.threads {
                if let Node::Token {
                    id: wanted,
                    next: to,
                } = program.nodes[t.node as usize]
                    && wanted == id
                {
                    run.enter(at(to, t.stack), &mut next, 0);
                }
            }
            *left = left.saturating_sub(run.work);
            next
        };
        if next.is_empty() {
            return fail(format!("token {id} does not fit the grammar"));
        }
        self.threads = next;
        self.forget();
        Ok(())
    }

    /// The threads after `bytes`, none if they do not fit.
    fn after(&mut self, bytes: &[u8], left: &mut usize) -> Result<Vec<Thread>> {
        let mut run = run(&self.grammar.program, &mut self.frames);
        let together = run.walk(&self.threads, bytes, *left);
        let whole = together.is_some() && !run.dropped;
        let mut next = together.unwrap_or_default();
        if next.is_empty() && !whole {
            // The one that takes all the bytes may be among those left out. A mask follows each
            // thread on its own, so on its own the right one gets there here too.
            let most = (run.work + MIN_PUSH).max(*left);
            let mut known = HashSet::<Thread>::new();
            run.dropped = false;
            for thread in &self.threads {
                let Some(more) = run.walk(std::slice::from_ref(thread), bytes, most) else {
                    run.dropped = true;
                    break;
                };
                next.extend(more.into_iter().filter(|t| known.insert(*t)));
            }
            run.dropped |= next.len() > MAX_THREADS;
            next.truncate(MAX_THREADS);
            if next.is_empty() && run.work > most {
                return fail("this answer fits its schema in too many ways to follow them");
            }
        }
        *left = left.saturating_sub(run.work);
        #[cfg(test)]
        self.took.set(self.took.get() + run.work);
        // A way that is left out here is gone for the rest of the answer. What can be seen of
        // that when the grammar is made is refused there.
        self.lost += u64::from(run.dropped);
        Ok(next)
    }

    /// The tokens that may come next. Never none. `left`: the work that may go into it, up to
    /// [`MAX_WORK`](super::MAX_WORK) for a step of the engine. What it took is taken off, and so is
    /// what following the last token took. With too little the mask lacks tokens.
    pub fn mask(&mut self, left: &mut usize) -> Arc<TokenMask> {
        *left = left.saturating_sub(std::mem::take(&mut self.owed));
        let threads = self.threads.clone();
        if let [thread] = threads[..] {
            return self.of(thread, left);
        }
        let mut all = TokenMask::none(self.vocabulary.size);
        let mut lacking = Vec::new();
        let mut strings = 0;
        for thread in threads {
            if *left == 0 && self.known(&self.alike(thread)).is_none() {
                // Without work left only what costs next to nothing: control tokens, which are no
                // bytes, and the plain tokens of a few strings.
                let free = match self.grammar.program.nodes[thread.node as usize] {
                    Node::End | Node::Token { .. } => true,
                    Node::Free { .. } => {
                        strings += 1;
                        strings <= 4
                    }
                    _ => false,
                };
                if !free {
                    lacking.push(thread);
                    continue;
                }
            }
            all.add(&self.of(thread, left));
            *left = left.saturating_sub(self.vocabulary.size / 8192);
        }
        if !lacking.is_empty() {
            self.cut += 1;
            let kept = self.frames.all.len();
            let mut run = run(&self.grammar.program, &mut self.frames);
            singles(&mut run, &self.vocabulary, &lacking, &mut all);
            self.owed += run.work;
            #[cfg(test)]
            self.took.set(self.took.get() + run.work);
            self.frames.cut(kept);
        }
        Arc::new(all)
    }

    /// Forgets the calls that nothing waits in any more, once there are many: every item of an
    /// array is another one, so an answer would hold more and more.
    fn forget(&mut self) {
        let n = self.frames.all.len();
        if n <= self.forget_at {
            return;
        }
        let mut new = vec![NONE; n];
        new[0] = 0;
        let (mut live, mut kept) = (1, 0);
        for thread in &self.threads {
            // More ways than there is room for are left out. The first always fits.
            if live > MAX_FRAMES {
                break;
            }
            kept += 1;
            let mut at = thread.stack as usize;
            while new[at] == NONE {
                new[at] = 0;
                live += 1;
                at = self.frames.all[at].stack as usize;
            }
        }
        self.lost += u64::from(kept < self.threads.len());
        self.threads.truncate(kept);
        // A caller is there before those it calls, so its new number is known.
        let mut frames = Frames::new();
        for (at, frame) in self.frames.all.iter().enumerate().skip(1) {
            if new[at] != NONE {
                let stack = new[frame.stack as usize];
                new[at] = frames.push(Frame { stack, ..*frame });
            }
        }
        self.frames = frames;
        for thread in &mut self.threads {
            thread.stack = new[thread.stack as usize];
        }
        self.parts.clear();
        let masks = std::mem::take(&mut self.masks).into_iter();
        let masks = masks.filter(|(thread, _)| new[thread.stack as usize] != NONE);
        self.masks = masks
            .map(|(thread, mask)| {
                let stack = new[thread.stack as usize];
                (Thread { stack, ..thread }, mask)
            })
            .collect();
        self.forget_at = FORGET_AT.max(2 * live);
        self.owed += n / 16 + 2 * live;
    }

    /// Finds masks ahead of time, for every clone of this: the first one, and those where a
    /// pattern begins, or a parameter that may be a string or something else, if they take a look
    /// at most tokens. No step of the engine has to find them then. `ends` are not known yet.
    pub fn ready(grammar: Arc<Grammar>, vocabulary: Arc<Vocabulary>) -> Self {
        let mut out = Self::new(grammar.clone(), vocabulary, Arc::new([]));
        let mut left = MAX_READY;
        out.mask(&mut left);
        let mut begun = HashMap::new();
        for node in grammar.program.automata() {
            if left == 0 || begun.len() >= MAX_MASKS / 2 {
                break;
            }
            let (thread, before) = (at(node, 0), left);
            let mask = out.of(thread, &mut left);
            if before - left > MAX_WORK / 100 && out.masks.contains_key(&thread) {
                begun.insert(thread, mask);
            }
        }
        out.begun = Arc::new(begun);
        out.cut = 0;
        out
    }

    fn known(&self, key: &Thread) -> Option<&Arc<TokenMask>> {
        self.masks.get(key).or_else(|| self.begun.get(key))
    }

    /// The tokens that end the answer, for one that is [`ready`](Self::ready).
    pub fn ending_with(mut self, ends: Arc<[u32]>) -> Self {
        // A mask of the end itself was made without them.
        if self.complete() {
            self.masks.clear();
        }
        self.ends = ends;
        self
    }

    /// The tokens that `thread` may take. `left` is the work that may still go into it.
    fn of(&mut self, thread: Thread, left: &mut usize) -> Arc<TokenMask> {
        let key = self.alike(thread);
        if let Some(mask) = self.known(&key) {
            return mask.clone();
        }
        // To make and add a mask costs about as much as so many steps.
        *left = left.saturating_sub(self.vocabulary.size / 1024);
        let part = self.parts.iter().position(|part| part.0 == key);
        let (mask, from) = match part.map(|at| self.parts.swap_remove(at)) {
            Some((_, mask, from)) => (Arc::unwrap_or_clone(mask), from),
            None => (TokenMask::none(self.vocabulary.size), Vec::new()),
        };
        let mut find = Find {
            thread: key,
            vocabulary: &self.vocabulary,
            mask,
            kept: self.frames.all.len(),
            run: run(&self.grammar.program, &mut self.frames),
            most: *left,
            from,
        };
        let whole = find.all(&self.ends);
        *left = left.saturating_sub(find.run.work);
        #[cfg(test)]
        self.took.set(self.took.get() + find.run.work);
        self.cut += u64::from(whole && find.run.dropped);
        let (mask, from) = (Arc::new(find.mask), find.from);
        if whole {
            if self.masks.len() >= MAX_MASKS {
                self.masks.clear();
            }
            self.masks.insert(key, mask.clone());
        } else {
            self.cut += 1;
            if !from.is_empty() {
                if self.parts.len() >= MAX_PARTIAL {
                    self.parts.remove(0);
                }
                self.parts.push((key, mask.clone(), from));
            }
        }
        mask
    }

    /// A thread that takes the same tokens: with more room in a string than any token needs, how
    /// much there is says nothing.
    fn alike(&self, thread: Thread) -> Thread {
        let Node::Free { min, max, .. } = self.grammar.program.nodes[thread.node as usize] else {
            return thread;
        };
        let mut inside = Inside::of(thread.aux);
        let longest = self.vocabulary.all.longest as u32;
        if max != NO_LIMIT && inside.count >= min && max - inside.count > longest {
            inside.count = min.max(max - longest - 1);
        }
        Thread {
            aux: inside.aux(),
            ..thread
        }
    }
}

fn run<'a>(program: &'a Program, frames: &'a mut Frames) -> Run<'a> {
    Run {
        program,
        frames,
        open: Vec::new(),
        work: 0,
        dropped: false,
        known: HashSet::default(),
        known_in: None,
        jumps: true,
    }
}

/// Finds the tokens that one thread may take.
struct Find<'a> {
    thread: Thread,
    vocabulary: &'a Vocabulary,
    mask: TokenMask,
    run: Run<'a>,
    /// The calls before the search, which stay.
    kept: usize,
    /// The work it may take.
    most: usize,
    /// Where the search goes on, as [`Self::walk`] says it, and after it where the next one does.
    from: Vec<usize>,
}

impl Find<'_> {
    /// False if it stopped before the end: then the mask lacks tokens, but it has one if there
    /// was work left for any.
    fn all(&mut self, ends: &[u32]) -> bool {
        let whole = match self.run.program.nodes[self.thread.node as usize] {
            Node::End => {
                ends.iter().for_each(|&id| self.mask.allow(id));
                true
            }
            Node::Token { id, .. } => {
                self.mask.allow(id);
                true
            }
            Node::Free { form, max, .. } => self.string(form, max),
            Node::Name { names, .. } => self.name(names),
            _ => {
                // The only walk that another search may go on with: it is by far the longest.
                let from = std::mem::take(&mut self.from);
                let stopped = self.walk(&self.vocabulary.all.branches, 0, from);
                self.from = stopped.unwrap_or_default();
                self.from.is_empty()
            }
        };
        if !whole {
            singles(
                &mut self.run,
                self.vocabulary,
                &[self.thread],
                &mut self.mask,
            );
            self.run.frames.cut(self.kept);
        }
        whole
    }

    fn string(&mut self, form: Form, max: u32) -> bool {
        let inside = Inside::of(self.thread.aux);
        let v = self.vocabulary;
        if inside.utf8 != 0 || inside.escape != 0 {
            return self.tree(&v.all.branches, 0);
        }
        // Plain tokens stay in the string, as many as there is room for.
        let room = match max {
            NO_LIMIT => v.longest_plain(),
            max => (max - inside.count).min(v.longest_plain()),
        };
        // But for those that go on with a mark.
        let mark = if form == Form::Json { 0 } else { inside.mark };
        self.plain(room, |b| in_mark(mark, b))
    }

    /// The name of a field: a string like another as soon as it differs from those listed.
    fn name(&mut self, names: u32) -> bool {
        // As in [`name`].
        let inside = Inside::of(self.thread.aux);
        let v = self.vocabulary;
        if inside.utf8 != 0 || inside.escape != 0 {
            return self.tree(&v.all.branches, 0);
        }
        let names = &self.run.program.dfas[names as usize];
        self.plain(v.longest_plain(), |b| {
            names.step(inside.count, b).is_some() || in_mark(inside.mark, b)
        })
    }

    /// The plain tokens of up to `room` characters, which stay in the string they are in, and of
    /// the others those that fit. Also of those that begin with a byte that is `apart`.
    fn plain(&mut self, room: u32, apart: impl Fn(u8) -> bool) -> bool {
        let v = self.vocabulary;
        self.mask = v.plain[room as usize].clone();
        let mut whole = true;
        for byte in (0..=255u8).filter(|&b| apart(b)) {
            for &id in &v.plain_first[byte as usize] {
                self.mask.forbid(id);
            }
            let of_byte = v.first[byte as usize].clone();
            let of_byte = of_byte.start as usize..of_byte.end as usize;
            whole &= self.tree(&v.all.branches[of_byte.clone()], of_byte.start);
        }
        whole & self.tree(&v.rest.branches, 0)
    }

    /// Walks through `branches`, the first of which is number `base` of its tree.
    /// False if it stopped for want of work.
    fn tree(&mut self, branches: &[Branch], base: usize) -> bool {
        self.walk(branches, base, Vec::new()).is_none()
    }

    /// The same from a place on: `from` is the way down to it, and what is given back is the way
    /// to where it stopped, if it did.
    fn walk(&mut self, branches: &[Branch], base: usize, from: Vec<usize>) -> Option<Vec<usize>> {
        // The threads after the bytes of the way down, and where those of each depth start.
        let mut threads = vec![self.thread];
        let mut starts = vec![0usize; 2 + self.vocabulary.all.longest];
        starts[1] = 1;
        // The calls that the threads up to there may wait in.
        let mut calls = vec![self.kept; starts.len()];
        // The way down to the last branch. A search that goes on goes the way again first.
        let mut way = vec![0; starts.len()];
        let mut again = from.into_iter();
        let mut place = again.next().unwrap_or(0);
        while let Some(branch) = branches.get(place) {
            let depth = branch.depth as usize;
            if self.run.work > self.most && again.len() == 0 {
                way.truncate(depth);
                way.push(place);
                self.run.frames.cut(self.kept);
                return Some(way.split_off(1));
            }
            way[depth] = place;
            let (above, here) = (starts[depth - 1], starts[depth]);
            threads.truncate(here);
            // Those of the ways before are of no use but to be found again.
            if self.run.frames.all.len() > self.kept + MAX_FRAMES {
                self.run.frames.cut(calls[depth]);
            }
            for i in above..here {
                if self.run.full(&threads, here) {
                    break;
                }
                let thread = threads[i];
                self.run.step(thread, branch.byte, &mut threads, here);
            }
            if threads.len() == here {
                place = branch.skip as usize - base;
                continue;
            }
            starts[depth + 1] = threads.len();
            calls[depth + 1] = self.run.frames.all.len();
            if branch.token != NONE {
                self.mask.allow(branch.token);
            }
            place = again.next().unwrap_or(place + 1);
        }
        self.run.frames.cut(self.kept);
        None
    }
}

/// Whether `byte`, which begins a plain token, goes on with the part of a mark that is there.
fn in_mark(mark: u8, byte: u8) -> bool {
    mark != 0 && byte != b'<' && marks().step(mark, byte) != Some(0)
}

/// Adds the tokens of one byte that `threads` take. Every byte is a token, so with them a mask
/// that lacks others still leaves every way open: above all the one to the end. Of many threads
/// that is only so for the first ones, which is enough: each of them can be finished.
fn singles(run: &mut Run<'_>, v: &Vocabulary, threads: &[Thread], mask: &mut TokenMask) {
    let most = run.work + MAX_SINGLES;
    let mut out = Vec::new();
    for (i, &thread) in threads.iter().enumerate() {
        if i > 0 && run.work > most {
            break;
        }
        for byte in 0..=255u8 {
            let first = v.first[byte as usize].start as usize;
            let Some(branch) = v.all.branches.get(first) else {
                continue;
            };
            if branch.byte != byte || branch.token == NONE || mask.allows(branch.token) {
                continue;
            }
            out.clear();
            run.step(thread, byte, &mut out, 0);
            if !out.is_empty() {
                mask.allow(branch.token);
            }
        }
    }
}

#[cfg(test)]
impl Matcher {
    /// As if a mask had been found since the last token.
    pub(crate) fn owed_no_more(&mut self) {
        self.owed = 0;
    }

    /// The steps that everything so far took, also those beyond a share.
    pub(crate) fn took(&self) -> usize {
        self.took.get()
    }

    /// The work of a walk through `bytes` and whether it says the same with jumps as without.
    pub(crate) fn walks(&self, bytes: &[u8]) -> (usize, usize, bool) {
        let mut both = [true, false].map(|jumps| {
            let mut frames = self.frames.clone();
            let mut run = run(&self.grammar.program, &mut frames);
            run.jumps = jumps;
            let threads = run.walk(&self.threads, bytes, usize::MAX);
            (threads, run.dropped, run.work, frames.all)
        });
        let (fast, slow) = both.split_at_mut(1);
        let (fast, slow) = (&fast[0], &slow[0]);
        let same = (&fast.0, fast.1, &fast.3) == (&slow.0, slow.1, &slow.3);
        (fast.2, slow.2, same)
    }

    /// The calls that it holds.
    pub(crate) fn calls_held(&self) -> usize {
        self.frames.all.len()
    }

    /// The slow way to the same mask: every token on its own, byte by byte, with nothing set
    /// aside and nothing kept.
    pub(crate) fn slow_mask(&mut self, tokens: &[&[u8]]) -> TokenMask {
        let mut mask = TokenMask::none(self.vocabulary.size);
        let kept = self.frames.all.len();
        for (id, bytes) in (0..).zip(tokens) {
            let next = self.after(bytes, &mut MAX_WORK.clone());
            if next.is_ok_and(|next| !next.is_empty()) {
                mask.allow(id);
            }
        }
        self.frames.cut(kept);
        for t in &self.threads {
            match self.grammar.program.nodes[t.node as usize] {
                Node::End => self.ends.iter().for_each(|&id| mask.allow(id)),
                Node::Token { id, .. } => mask.allow(id),
                _ => {}
            }
        }
        mask
    }
}
