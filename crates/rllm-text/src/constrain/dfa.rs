//! Automata over bytes for the parts of a grammar that are regular: patterns, numbers in a range,
//! one of a few texts. From every state that is left the end can be reached, so a text that got
//! into one can always be finished.
use super::meter::{Meter, Spent};
use std::{collections::HashMap, hash::Hash};

/// The mark that ends the value of a parameter, and the others that the parser of the model would
/// take for the end of one (`VALUE_ENDS` of `parser/qwen4.rs`).
pub(super) const MARKS: [&str; 4] = ["</parameter>", "<parameter=", "</function>", "<function="];

#[derive(Debug, Default, Clone, PartialEq, Eq, Hash)]
pub(super) struct Dfa {
    /// Where the edges of a state start, and one more for the end.
    index: Vec<u32>,
    edges: Vec<(u8, u8, u32)>,
    accept: Vec<bool>,
}

/// Why there is no automaton.
#[derive(Debug, PartialEq)]
pub(super) enum NoDfa {
    /// It would take more than the states that one may.
    TooLarge,
    /// No text leads to its end.
    Empty,
    Spent(Spent),
}

impl From<Spent> for NoDfa {
    fn from(spent: Spent) -> Self {
        Self::Spent(spent)
    }
}

impl Dfa {
    /// State 0 is the start.
    pub fn step(&self, state: u32, byte: u8) -> Option<u32> {
        let at = state as usize;
        let edges = &self.edges[self.index[at] as usize..self.index[at + 1] as usize];
        // A state may have an edge for every second byte, and the masks count this as one step.
        let edge = match edges.len() {
            0..=8 => edges.iter().find(|e| byte <= e.1)?,
            _ => edges.get(edges.partition_point(|e| e.1 < byte))?,
        };
        (edge.0 <= byte).then_some(edge.2)
    }
    pub fn accepts(&self, state: u32) -> bool {
        self.accept[state as usize]
    }
    pub fn goes_on(&self, state: u32) -> bool {
        self.index[state as usize] < self.index[state as usize + 1]
    }
    /// States and edges, for the limits of a grammar.
    pub fn size(&self) -> usize {
        self.accept.len() + self.edges.len()
    }

    /// The automaton whose states are the values that `look` finds from `start`. `look` adds the
    /// ranges of bytes that lead on, which must not overlap, and says whether the text may end.
    /// `more`: the bytes that a value holds beside itself. A clone must share them.
    pub fn explore<K: Hash + Eq + Clone>(
        start: K,
        limit: usize,
        meter: &Meter,
        more: impl Fn(&K) -> usize,
        mut look: impl FnMut(&K, &mut Vec<(u8, u8, K)>) -> Result<bool, NoDfa>,
    ) -> Result<Self, NoDfa> {
        // In the list and in the table, which is half empty after it grew, and what `trim` takes.
        let state = 4 * size_of::<(K, u32)>() + 64;
        const EDGE: usize = 3 * size_of::<(u8, u8, u32)>();
        let mut held = 0;
        let mut hold = |bytes: usize| {
            held += bytes;
            meter.hold(bytes).map(|()| held)
        };
        hold(state + more(&start))?;
        let mut ids = HashMap::from([(start.clone(), 0u32)]);
        let mut all = vec![start];
        let mut out = Self {
            index: vec![0],
            ..Self::default()
        };
        let mut found = Vec::new();
        let mut at = 0;
        while at < all.len() {
            found.clear();
            let accept = look(&all[at], &mut found)?;
            meter.work(1 + found.len())?;
            out.accept.push(accept);
            found.sort_by_key(|e| e.0);
            for (low, high, to) in found.drain(..) {
                let next = all.len() as u32;
                let id = *ids.entry(to).or_insert_with_key(|key| {
                    all.push(key.clone());
                    next
                });
                let new = if id == next {
                    state + more(&all[id as usize])
                } else {
                    0
                };
                hold(EDGE + new)?;
                match out.edges[*out.index.last().expect("not empty") as usize..].last_mut() {
                    Some(last) if last.2 == id && last.1 as u16 + 1 == low as u16 => last.1 = high,
                    _ => out.edges.push((low, high, id)),
                }
            }
            if all.len() > limit || out.edges.len() > 8 * limit {
                return Err(NoDfa::TooLarge);
            }
            out.index.push(out.edges.len() as u32);
            at += 1;
        }
        let held = hold(0)?;
        drop((ids, all));
        meter.work(2 * out.size())?;
        let out = out.trim();
        meter.free(held);
        out
    }

    /// Without the states from which the end cannot be reached.
    fn trim(self) -> Result<Self, NoDfa> {
        let states = self.accept.len();
        let edges = |s: usize| &self.edges[self.index[s] as usize..self.index[s + 1] as usize];
        let mut back = vec![Vec::new(); states];
        for s in 0..states {
            for edge in edges(s) {
                back[edge.2 as usize].push(s as u32);
            }
        }
        let mut alive = self.accept.clone();
        let mut work: Vec<usize> = (0..states).filter(|&s| alive[s]).collect();
        while let Some(s) = work.pop() {
            for &from in &back[s] {
                if !std::mem::replace(&mut alive[from as usize], true) {
                    work.push(from as usize);
                }
            }
        }
        if !alive[0] {
            return Err(NoDfa::Empty);
        }
        let mut new = vec![0u32; states];
        for s in 1..states {
            new[s] = new[s - 1] + u32::from(alive[s - 1]);
        }
        let mut out = Self {
            index: vec![0],
            ..Self::default()
        };
        for s in (0..states).filter(|&s| alive[s]) {
            let kept = edges(s).iter().filter(|e| alive[e.2 as usize]);
            out.edges
                .extend(kept.map(|&(low, high, to)| (low, high, new[to as usize])));
            out.accept.push(self.accept[s]);
            out.index.push(out.edges.len() as u32);
        }
        // It stays as long as the grammar does.
        out.edges.shrink_to_fit();
        out.accept.shrink_to_fit();
        out.index.shrink_to_fit();
        Ok(out)
    }

    /// One of `texts`.
    pub fn of_texts(
        from: impl IntoIterator<Item = Vec<u8>>,
        limit: usize,
        meter: &Meter,
    ) -> Result<Self, NoDfa> {
        let (mut texts, mut held) = (Vec::new(), 0);
        for text in from {
            // One after the other: the same long text may come again and again.
            let bytes = text.len() + 2 * size_of::<Vec<u8>>();
            held += bytes;
            meter.hold(bytes)?;
            meter.work(bytes)?;
            texts.push(text);
        }
        texts.sort_unstable();
        texts.dedup();
        // The texts of a state are those of a range, which have their first bytes in common.
        let start = (0, texts.len(), 0);
        let made = Self::explore(
            start,
            limit,
            meter,
            |_| 0,
            |&(from, to, depth), out| {
                let mut from = from;
                let ends = from < to && texts[from].len() == depth;
                from += usize::from(ends);
                while from < to {
                    let byte = texts[from][depth];
                    let same = texts[from..to].partition_point(|t| t[depth] == byte);
                    out.push((byte, byte, (from, from + same, depth + 1)));
                    from += same;
                }
                Ok(ends)
            },
        );
        meter.free(held);
        made
    }

    /// The texts of this automaton with `min` to `max` characters, as `form` writes them. Those
    /// that `form` cannot write are left out.
    pub fn written(
        &self,
        form: Form,
        min: u32,
        max: Option<u32>,
        limit: usize,
        meter: &Meter,
    ) -> Result<Self, NoDfa> {
        // The state of this one, the characters so far, whether a backslash came, and how much of
        // a mark was written.
        type State = (u32, u32, bool, u8);
        // Characters start with any byte but those that go on with one. Beyond `min` they count
        // only towards `max`.
        let count = |n: u32, byte: u8| -> Option<u32> {
            if byte & 0xc0 == 0x80 {
                return Some(n);
            }
            match max {
                Some(max) => (n < max).then_some(n + 1),
                None => Some((n + 1).min(min)),
            }
        };
        let marks = marks();
        Self::explore(
            (0u32, 0u32, false, 0u8),
            limit,
            meter,
            |_| 0,
            |&(s, n, escape, mark), out| {
                let to = |byte: u8| -> Option<(u32, u32)> {
                    Some((self.step(s, byte)?, count(n, byte)?))
                };
                // Each byte once, and a walk over the edges for each escape.
                let edges = self.index[s as usize + 1] - self.index[s as usize];
                meter.work(256 + ESCAPES.len() * edges as usize)?;
                if escape {
                    for (name, byte) in ESCAPES {
                        if let Some((s, n)) = to(byte) {
                            out.push((name, name, (s, n, false, 0)));
                        }
                    }
                    return Ok(false);
                }
                let from = self.index[s as usize] as usize..self.index[s as usize + 1] as usize;
                for &(low, high, s) in &self.edges[from] {
                    for byte in low..=high {
                        if form.quoted() && (byte < 0x20 || byte == b'"' || byte == b'\\') {
                            continue;
                        }
                        let Some(n) = count(n, byte) else { continue };
                        let mark = match form {
                            Form::Json => 0,
                            Form::Raw | Form::Call => match marks.step(mark, byte) {
                                Some(mark) => mark,
                                None => continue,
                            },
                        };
                        let next: State = (s, n, false, mark);
                        match out.last_mut() {
                            Some(last) if last.2 == next && last.1 as u16 + 1 == byte as u16 => {
                                last.1 = byte
                            }
                            _ => out.push((byte, byte, next)),
                        }
                    }
                }
                if form.quoted() && ESCAPES.iter().any(|&(_, byte)| to(byte).is_some()) {
                    out.push((b'\\', b'\\', (s, n, true, 0)));
                }
                Ok(self.accepts(s) && n >= min)
            },
        )
    }
}

/// How the text of a string is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Form {
    /// Between the quotes of JSON.
    Json,
    /// The same in the value of a parameter of a tool call. The reader looks for the end of the
    /// value before it reads the JSON, so none of [`MARKS`] may stand there. Written with an
    /// escape (`\u003c`) it is none.
    Call,
    /// As it is, as the value of a parameter of a tool call: none of [`MARKS`] is in it.
    Raw,
}

impl Form {
    /// Whether it is JSON, with its quotes and escapes.
    pub fn quoted(self) -> bool {
        self != Self::Raw
    }

    /// JSON as this form may hold it: with an escape where a mark begins. A `<` is in a string.
    pub fn fixed(self, json: String) -> String {
        match self == Self::Call && MARKS.iter().any(|mark| json.contains(mark)) {
            true => MARKS.iter().fold(json, |json, mark| {
                json.replace(mark, &format!("\\u003c{}", &mark[1..]))
            }),
            false => json,
        }
    }
}

/// The characters that JSON writes with a backslash and one letter. `/` needs none.
pub(super) const ESCAPES: [(u8, u8); 7] = [
    (b'"', b'"'),
    (b'\\', b'\\'),
    (b'b', 8),
    (b'f', 12),
    (b'n', b'\n'),
    (b'r', b'\r'),
    (b't', b'\t'),
];

/// How much of one of [`MARKS`] the end of a text is. State 0: nothing.
pub(super) struct Marks(Vec<[u8; 256]>);

impl Marks {
    /// None where a mark is complete.
    pub fn step(&self, state: u8, byte: u8) -> Option<u8> {
        let next = self.0[state as usize][byte as usize];
        (next != u8::MAX).then_some(next)
    }
}

pub(super) fn marks() -> &'static Marks {
    static TABLE: std::sync::OnceLock<Marks> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut starts: Vec<&[u8]> = vec![b""];
        for mark in MARKS {
            for n in 1..mark.len() {
                let start = &mark.as_bytes()[..n];
                if !starts.contains(&start) {
                    starts.push(start);
                }
            }
        }
        let next = |state: &[u8], byte: u8| -> u8 {
            let text = [state, &[byte]].concat();
            // The longest end of the text that is a start of a mark, or all of one.
            for at in 0..=text.len() {
                let end = &text[at..];
                if MARKS.iter().any(|mark| mark.as_bytes() == end) {
                    return u8::MAX;
                }
                if let Some(state) = starts.iter().position(|&s| s == end) {
                    return state as u8;
                }
            }
            0
        };
        Marks(
            starts
                .iter()
                .map(|s| std::array::from_fn(|byte| next(s, byte as u8)))
                .collect(),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn accepts(dfa: &Dfa, text: &[u8]) -> bool {
        let end = text.iter().try_fold(0, |s, &b| dfa.step(s, b));
        end.is_some_and(|s| dfa.accepts(s))
    }

    #[test]
    fn one_of_a_few_texts() {
        let texts = ["ab", "abc", "b", "", "ệ", "ab"];
        let all = texts.map(|t| t.as_bytes().to_vec()).to_vec();
        let dfa = Dfa::of_texts(all, 100, &Meter::new()).unwrap();
        for text in texts {
            assert!(accepts(&dfa, text.as_bytes()), "{text}");
        }
        for text in ["a", "abcd", "c", "\u{1ec6}"] {
            assert!(!accepts(&dfa, text.as_bytes()), "{text}");
        }
        assert_eq!(
            Dfa::of_texts(vec![], 9, &Meter::new()).unwrap_err(),
            NoDfa::Empty
        );
        let long = vec![vec![b'a'; 100]];
        assert_eq!(
            Dfa::of_texts(long, 50, &Meter::new()).unwrap_err(),
            NoDfa::TooLarge
        );
    }

    #[test]
    fn a_text_is_written_as_its_form_says() {
        let texts = ["a\"b", "a\nb", "a\u{1}b", "x</parameter>", "</param"];
        let dfa = Dfa::of_texts(
            texts.map(|t| t.as_bytes().to_vec()).to_vec(),
            100,
            &Meter::new(),
        )
        .unwrap();
        let json = dfa
            .written(Form::Json, 0, None, 1000, &Meter::new())
            .unwrap();
        for (text, right) in [
            (r#"a\"b"#, true),
            (r"a\nb", true),
            ("a\nb", false),
            ("a\"b", false),
            (r"a\u0001b", false),
            ("a\u{1}b", false),
            ("x</parameter>", true),
        ] {
            assert_eq!(accepts(&json, text.as_bytes()), right, "{text:?}");
        }
        let raw = dfa
            .written(Form::Raw, 0, None, 1000, &Meter::new())
            .unwrap();
        for (text, right) in [("a\"b", true), ("a\nb", true), ("x</parameter>", false)] {
            assert_eq!(accepts(&raw, text.as_bytes()), right, "{text:?}");
        }
        assert!(accepts(&raw, b"</param"));
        // The length counts characters, and what cannot get there any more is gone.
        let short = dfa
            .written(Form::Raw, 4, Some(7), 1000, &Meter::new())
            .unwrap();
        assert!(accepts(&short, b"</param"));
        assert_eq!(short.step(0, b'a'), None);
        let none = dfa
            .written(Form::Raw, 40, None, 1000, &Meter::new())
            .unwrap_err();
        assert_eq!(none, NoDfa::Empty);
    }

    #[test]
    fn marks_are_seen_wherever_they_start() {
        let find = |text: &str| {
            let mut state = 0;
            text.bytes().position(|b| match marks().step(state, b) {
                Some(next) => {
                    state = next;
                    false
                }
                None => true,
            })
        };
        assert_eq!(find("a</parameter>"), Some(12));
        assert_eq!(find("<</parameter>"), Some(12));
        assert_eq!(find("</p</function>x"), Some(13));
        assert_eq!(find("<function="), Some(9));
        assert_eq!(find("<param<parameter="), Some(16));
        assert_eq!(find("</parameters> <function </functio"), None);
    }
}
