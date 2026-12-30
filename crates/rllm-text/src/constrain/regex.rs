//! `pattern` of a JSON Schema: a regular expression of ECMA-262, as an automaton over the bytes of
//! UTF-8. `\d`, `\w` and `\s` are those of ECMA-262 and a pattern matches anywhere in the text
//! unless it says `^` or `$`. What is not regular, or would need the text around a place (`\b`, a
//! look ahead, a back reference), is refused by name.
use super::{
    dfa::{Dfa, NoDfa},
    limits::MAX_PATTERN,
    meter::{Meter, Spent},
};
use std::rc::Rc;

/// States of the machine that is made of a pattern, counted repeats written out.
const MAX_STATES: usize = 20_000;
const MAX_REPEAT: u32 = 10_000;
/// Groups inside groups.
const MAX_DEPTH: usize = 100;
const LAST: u32 = 0x10_ffff;

type Ranges = Vec<(u32, u32)>;

enum Ast {
    Class(Ranges),
    All(Vec<Ast>),
    Any(Vec<Ast>),
    Repeat(Box<Ast>, u32, Option<u32>),
    Start,
    End,
}

/// The automaton of `pattern`, which may match anywhere in a text, or why there is none.
pub(super) fn compile(pattern: &str, limit: usize, meter: &Meter) -> Result<Dfa, String> {
    let rest: Vec<char> = pattern.chars().take(MAX_PATTERN + 1).collect();
    if rest.len() > MAX_PATTERN {
        return Err(format!("it has more than {MAX_PATTERN} characters"));
    }
    // To read it, and to look for the end of a group or a class.
    meter.work(4 * rest.len()).map_err(spent)?;
    let mut parser = Parser {
        rest,
        at: 0,
        depth: 0,
    };
    let ast = parser.alternatives()?;
    if parser.at < parser.rest.len() {
        return Err("a `)` without its `(`".into());
    }
    let anything = || Ast::Repeat(Box::new(Ast::Class(vec![(0, LAST)])), 0, None);
    let mut machine = Machine {
        states: vec![State::Match],
        meter,
        held: 0,
    };
    let start = machine.add(&Ast::All(vec![anything(), ast, anything()]), 0)?;
    let made = machine.determine(start, limit);
    meter.free(machine.held);
    made.map_err(|e| match e {
        NoDfa::TooLarge => "it takes too many states".into(),
        NoDfa::Empty => "no text matches it".into(),
        NoDfa::Spent(why) => spent(why),
    })
}

fn spent(why: Spent) -> String {
    why.why().into()
}

struct Parser {
    rest: Vec<char>,
    at: usize,
    depth: usize,
}

impl Parser {
    fn peek(&self) -> Option<char> {
        self.rest.get(self.at).copied()
    }
    fn next(&mut self) -> Option<char> {
        self.at += 1;
        self.rest.get(self.at - 1).copied()
    }
    fn take(&mut self, text: &str) -> bool {
        let n = text.chars().count();
        let here = self.rest.get(self.at..self.at + n);
        let found = here.is_some_and(|here| here.iter().copied().eq(text.chars()));
        self.at += if found { n } else { 0 };
        found
    }

    fn alternatives(&mut self) -> Result<Ast, String> {
        self.depth += 1;
        if self.depth > MAX_DEPTH {
            return Err("too many groups inside groups".into());
        }
        let mut all = vec![self.sequence()?];
        while self.take("|") {
            all.push(self.sequence()?);
        }
        self.depth -= 1;
        Ok(Ast::Any(all))
    }

    fn sequence(&mut self) -> Result<Ast, String> {
        let mut all = Vec::new();
        while let Some(c) = self.peek() {
            if c == '|' || c == ')' {
                break;
            }
            let one = self.one()?;
            all.push(self.repeated(one)?);
        }
        Ok(Ast::All(all))
    }

    fn one(&mut self) -> Result<Ast, String> {
        Ok(match self.next().expect("the caller looked") {
            '^' => Ast::Start,
            '$' => Ast::End,
            '.' => Ast::Class(without(vec![(10, 10), (13, 13), (0x2028, 0x2029)])),
            '(' => {
                if self.take("?") && !self.take(":") {
                    if self.take("=") || self.take("!") || self.take("<=") || self.take("<!") {
                        return Err("a look ahead or behind".into());
                    }
                    if !self.take("<") {
                        return Err("a group that starts with `(?`".into());
                    }
                    while self.next().ok_or("a group without its `)`")? != '>' {}
                }
                let inner = self.alternatives()?;
                if !self.take(")") {
                    return Err("a `(` without its `)`".into());
                }
                inner
            }
            '[' => self.class()?,
            '\\' => self.escape(false)?,
            c @ ('*' | '+' | '?') => return Err(format!("a `{c}` with nothing before it")),
            '{' if self.counts().is_some() => {
                return Err("a `{` with nothing before it".into());
            }
            c => Ast::Class(vec![(c as u32, c as u32)]),
        })
    }

    /// `{n}`, `{n,}` or `{n,m}` after its `{`. Moves on only if it is one.
    fn counts(&mut self) -> Option<(u32, Option<u32>)> {
        let begun = self.at;
        let number = |p: &mut Self| {
            let from = p.at;
            while p.peek().is_some_and(|c| c.is_ascii_digit()) {
                p.at += 1;
            }
            let digits: String = p.rest[from..p.at].iter().collect();
            (!digits.is_empty()).then(|| digits.parse().unwrap_or(u32::MAX))
        };
        let read = (|| {
            let least = number(self)?;
            let most = match self.take(",") {
                false => Some(least),
                true => number(self),
            };
            self.take("}").then_some((least, most))
        })();
        if read.is_none() {
            self.at = begun;
        }
        read
    }

    fn repeated(&mut self, one: Ast) -> Result<Ast, String> {
        let (least, most) = match self.peek() {
            Some('*') => (0, None),
            Some('+') => (1, None),
            Some('?') => (0, Some(1)),
            Some('{') => {
                self.at += 1;
                match self.counts() {
                    Some(counts) => {
                        // The step over the sign, below.
                        self.at -= 1;
                        counts
                    }
                    None => {
                        self.at -= 1;
                        return Ok(one);
                    }
                }
            }
            _ => return Ok(one),
        };
        self.at += 1;
        // How greedy it is changes what a match is, not whether there is one.
        self.take("?");
        if matches!(self.peek(), Some('*' | '+' | '?')) {
            return Err("a repeat of a repeat".into());
        }
        if most.is_some_and(|most| most < least) {
            return Err("a repeat whose numbers are out of order".into());
        }
        if least > MAX_REPEAT || most.is_some_and(|most| most > MAX_REPEAT) {
            return Err(format!("a repeat of more than {MAX_REPEAT}"));
        }
        if matches!(one, Ast::Start | Ast::End) {
            return Err("a repeat of `^` or `$`".into());
        }
        Ok(Ast::Repeat(Box::new(one), least, most))
    }

    /// What stands after a backslash. `class`: between brackets.
    fn escape(&mut self, class: bool) -> Result<Ast, String> {
        let c = self.next().ok_or("a `\\` at the end")?;
        let one = |c: u32| Ast::Class(vec![(c, c)]);
        Ok(match c {
            'd' => Ast::Class(DIGITS.to_vec()),
            'D' => Ast::Class(without(DIGITS.to_vec())),
            'w' => Ast::Class(WORDS.to_vec()),
            'W' => Ast::Class(without(WORDS.to_vec())),
            's' => Ast::Class(SPACES.to_vec()),
            'S' => Ast::Class(without(SPACES.to_vec())),
            'n' => one(10),
            'r' => one(13),
            't' => one(9),
            'f' => one(12),
            'v' => one(11),
            'b' if class => one(8),
            'b' | 'B' => return Err("a word boundary (`\\b`)".into()),
            '0' if !self.peek().is_some_and(|c| c.is_ascii_digit()) => one(0),
            'x' => one(self.hex(2)?),
            'u' if self.take("{") => {
                let mut code = 0u32;
                loop {
                    match self.next().ok_or("a `\\u{` without its `}`")? {
                        '}' => break,
                        c => {
                            let digit = c.to_digit(16).ok_or("a bad `\\u{...}`")?;
                            code = code.saturating_mul(16).saturating_add(digit);
                        }
                    }
                }
                one(char::from_u32(code).ok_or("a bad `\\u{...}`")? as u32)
            }
            'u' => {
                let mut code = self.hex(4)?;
                if (0xd800..0xdc00).contains(&code) && self.take("\\u") {
                    let low = self.hex(4)?;
                    if !(0xdc00..0xe000).contains(&low) {
                        return Err("half a character (`\\uD800`)".into());
                    }
                    code = 0x1_0000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                }
                one(char::from_u32(code).ok_or("half a character (`\\uD800`)")? as u32)
            }
            'p' | 'P' => return Err(format!("a class of Unicode (`\\{c}`)")),
            'k' | '1'..='9' => return Err("a back reference".into()),
            c if c.is_ascii_alphanumeric() => return Err(format!("`\\{c}`")),
            c => one(c as u32),
        })
    }

    fn hex(&mut self, digits: usize) -> Result<u32, String> {
        (0..digits).try_fold(0, |code, _| {
            let digit = self.next().and_then(|c| c.to_digit(16));
            Ok(code * 16 + digit.ok_or("a bad `\\x` or `\\u`")?)
        })
    }

    /// The class after its `[`.
    fn class(&mut self) -> Result<Ast, String> {
        let not = self.take("^");
        let mut ranges = Ranges::new();
        loop {
            let c = self.next().ok_or("a `[` without its `]`")?;
            if c == ']' {
                break;
            }
            let low = self.member(c)?;
            // A `-` at the end is itself.
            let range = self.peek() == Some('-') && self.rest.get(self.at + 1) != Some(&']');
            if !range {
                ranges.extend(low);
                continue;
            }
            self.at += 1;
            let c = self.next().ok_or("a `[` without its `]`")?;
            let high = self.member(c)?;
            match (&low[..], &high[..]) {
                (&[(a, b)], &[(c, d)]) if a == b && c == d && a <= c => ranges.push((a, c)),
                _ => return Err("a bad range in `[...]`".into()),
            }
        }
        // Each once: a class may be repeated thousands of times.
        let ranges = if not { without(ranges) } else { tidy(ranges) };
        Ok(Ast::Class(ranges))
    }

    fn member(&mut self, c: char) -> Result<Ranges, String> {
        match c {
            '\\' => match self.escape(true)? {
                Ast::Class(ranges) => Ok(ranges),
                _ => unreachable!("an escape is a class"),
            },
            c => Ok(vec![(c as u32, c as u32)]),
        }
    }
}

const DIGITS: [(u32, u32); 1] = [(48, 57)];
const WORDS: [(u32, u32); 4] = [(48, 57), (65, 90), (95, 95), (97, 122)];
const SPACES: [(u32, u32); 10] = [
    (9, 13),
    (32, 32),
    (0xa0, 0xa0),
    (0x1680, 0x1680),
    (0x2000, 0x200a),
    (0x2028, 0x2029),
    (0x202f, 0x202f),
    (0x205f, 0x205f),
    (0x3000, 0x3000),
    (0xfeff, 0xfeff),
];

/// Sorted, without overlaps.
fn tidy(mut ranges: Ranges) -> Ranges {
    ranges.sort_unstable();
    let mut out = Ranges::new();
    for (low, high) in ranges {
        match out.last_mut() {
            Some(last) if low <= last.1.saturating_add(1) => last.1 = last.1.max(high),
            _ => out.push((low, high)),
        }
    }
    out
}

/// Every other code point.
fn without(ranges: Ranges) -> Ranges {
    let mut out = Ranges::new();
    let mut from = 0;
    for (low, high) in tidy(ranges) {
        if low > from {
            out.push((from, low - 1));
        }
        from = high + 1;
    }
    if from <= LAST {
        out.push((from, LAST));
    }
    out
}

/// The byte ranges of the UTF-8 of the code points `low..=high`, one list for each length and
/// each way to begin. No surrogates: UTF-8 has none.
fn utf8(low: u32, high: u32, out: &mut Vec<Vec<(u8, u8)>>) {
    if low > high {
        return;
    }
    if low <= 0xdfff && high >= 0xd800 {
        if low < 0xd800 {
            utf8(low, 0xd7ff, out);
        }
        utf8(0xe000, high, out);
        return;
    }
    for edge in [0x7f, 0x7ff, 0xffff] {
        if low <= edge && high > edge {
            utf8(low, edge, out);
            utf8(edge + 1, high, out);
            return;
        }
    }
    // Split until every byte after the first that differs takes all its values.
    for shift in [6, 12, 18] {
        let mask = (1u32 << shift) - 1;
        if high > 0x7f && low & !mask != high & !mask {
            if low & mask != 0 {
                utf8(low, low | mask, out);
                utf8((low | mask) + 1, high, out);
                return;
            }
            if high & mask != mask {
                utf8(low, (high & !mask) - 1, out);
                utf8(high & !mask, high, out);
                return;
            }
        }
    }
    let encode = |code: u32| {
        let mut buffer = [0; 4];
        let c = char::from_u32(code).expect("no surrogate is left");
        c.encode_utf8(&mut buffer).as_bytes().to_vec()
    };
    out.push(encode(low).into_iter().zip(encode(high)).collect());
}

enum State {
    Match,
    Bytes(u8, u8, u32),
    Either(Vec<u32>),
    /// Leads on only at the start, or only at the end, of the text.
    Start(u32),
    End(u32),
}

struct Machine<'a> {
    states: Vec<State>,
    meter: &'a Meter,
    /// The bytes of the states, as the meter has them.
    held: usize,
}

impl Machine<'_> {
    fn push(&mut self, state: State) -> Result<u32, String> {
        if self.states.len() >= MAX_STATES {
            return Err("it takes too many states".into());
        }
        let more = match &state {
            State::Either(all) => size_of_val(&all[..]),
            _ => 0,
        };
        let bytes = 2 * size_of::<State>() + more;
        self.held += bytes;
        self.meter.hold(bytes).map_err(spent)?;
        self.states.push(state);
        Ok(self.states.len() as u32 - 1)
    }

    /// The state from which `ast` leads to `next`. That is `next` itself where `ast` is nothing,
    /// such as `()`: then no state is made, so the work is counted and not the states alone.
    fn add(&mut self, ast: &Ast, next: u32) -> Result<u32, String> {
        self.meter.work(1).map_err(spent)?;
        match ast {
            Ast::Start => self.push(State::Start(next)),
            Ast::End => self.push(State::End(next)),
            Ast::All(all) => all
                .iter()
                .rev()
                .try_fold(next, |next, one| self.add(one, next)),
            Ast::Any(all) => {
                let mut ways = Vec::new();
                for one in all {
                    let way = self.add(one, next)?;
                    // Those that are nothing are all the same.
                    if way != next || ways.last() != Some(&next) {
                        ways.push(way);
                    }
                }
                let all = ways;
                match all[..] {
                    [one] => Ok(one),
                    _ => self.push(State::Either(all)),
                }
            }
            Ast::Class(ranges) => {
                self.meter.work(8 * ranges.len()).map_err(spent)?;
                let mut lists = Vec::new();
                for &(low, high) in ranges {
                    utf8(low, high, &mut lists);
                }
                let mut all = Vec::new();
                for list in lists {
                    let begin = list.into_iter().rev().try_fold(next, |next, (low, high)| {
                        self.push(State::Bytes(low, high, next))
                    })?;
                    all.push(begin);
                }
                self.push(State::Either(all))
            }
            Ast::Repeat(one, least, most) => {
                let mut from = match most {
                    None => {
                        let again = self.push(State::Either(Vec::new()))?;
                        let begin = self.add(one, again)?;
                        self.states[again as usize] = State::Either(vec![begin, next]);
                        again
                    }
                    Some(most) => {
                        let mut from = next;
                        for _ in *least..*most {
                            let begin = self.add(one, from)?;
                            if begin == from {
                                break;
                            }
                            from = self.push(State::Either(vec![begin, next]))?;
                        }
                        from
                    }
                };
                for _ in 0..*least {
                    let begin = self.add(one, from)?;
                    // Nothing, however often.
                    if begin == from {
                        break;
                    }
                    from = begin;
                }
                Ok(from)
            }
        }
    }

    /// The states that take a byte next, sorted, and whether the text may end there.
    fn reach(
        &self,
        from: impl Iterator<Item = u32>,
        start: bool,
    ) -> Result<(Rc<[u32]>, bool), Spent> {
        let mut taking = Vec::new();
        let mut accept = false;
        // Whether a state was reached, and with a `$` behind it.
        let mut seen = std::collections::HashSet::new();
        let mut open: Vec<(u32, bool)> = from.map(|s| (s, false)).collect();
        while let Some((s, ended)) = open.pop() {
            if !seen.insert((s, ended)) {
                continue;
            }
            self.meter.work(1)?;
            match &self.states[s as usize] {
                State::Match => accept = true,
                State::Bytes(..) if !ended => taking.push(s),
                State::Bytes(..) => {}
                State::Either(all) => {
                    self.meter.work(all.len())?;
                    open.extend(all.iter().map(|&s| (s, ended)));
                }
                State::Start(next) if start => open.push((*next, ended)),
                State::Start(_) => {}
                State::End(next) => open.push((*next, true)),
            }
        }
        taking.sort_unstable();
        Ok((taking.into(), accept))
    }

    fn determine(&self, start: u32, limit: usize) -> Result<Dfa, NoDfa> {
        let start = self.reach([start].into_iter(), true)?;
        let more = |key: &(Rc<[u32]>, bool)| 16 + size_of_val(&key.0[..]);
        Dfa::explore(start, limit, self.meter, more, |(states, accept), out| {
            let mut cuts = [false; 257];
            for &s in states.iter() {
                if let State::Bytes(low, high, _) = self.states[s as usize] {
                    cuts[low as usize] = true;
                    cuts[high as usize + 1] = true;
                }
            }
            let mut low = 0;
            while low < 256 {
                self.meter.work(states.len())?;
                let high = (low + 1..257)
                    .find(|&at| at == 256 || cuts[at])
                    .expect("256");
                let to = states
                    .iter()
                    .filter_map(|&s| match self.states[s as usize] {
                        State::Bytes(a, b, to) if (a as usize..=b as usize).contains(&low) => {
                            Some(to)
                        }
                        _ => None,
                    });
                let next = self.reach(to, false)?;
                if !next.0.is_empty() || next.1 {
                    out.push((low as u8, high as u8 - 1, next));
                }
                low = high;
            }
            Ok(*accept)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matches(pattern: &str, text: &str) -> bool {
        let dfa =
            compile(pattern, 10_000, &Meter::new()).unwrap_or_else(|e| panic!("{pattern}: {e}"));
        let end = text.bytes().try_fold(0, |s, b| dfa.step(s, b));
        end.is_some_and(|s| dfa.accepts(s))
    }

    #[test]
    fn patterns_match_as_the_regex_crate_says() {
        // `fancy_regex` reads these patterns as ECMA-262 does, for texts of ASCII and for classes
        // without `\d`, `\w` and `\s`.
        let texts = [
            "", "a", "b", "ab", "ba", "aab", "abab", "abc", "xabcx", "a-b", "0", "12", "123",
            "1234", "-5", "a\nb", "\n", "ệ", "漢字", "🙂", "a🙂b", "]", "-", "^", "$", "{", "a{2}",
            "foo.bar", "foobar", "AB", "Z9", "_",
        ];
        for pattern in [
            "",
            "a",
            "^a",
            "a$",
            "^a$",
            "^$",
            "ab|ba",
            "^(ab|ba)$",
            "^(?:ab)*$",
            "^(ab)+$",
            "a.b",
            "^.$",
            "^..$",
            "^[ab]+$",
            "^[^ab]+$",
            "^[^a]$",
            "^[a-c]{2,3}$",
            "^a{2}b?$",
            "^a{0,1}$",
            "^[\\]\\-^]$",
            "^[a-]+$",
            "^\\$$",
            "^foo\\.bar$",
            "foo.bar",
            "^(a|(b|c)+)*$",
            "^[à-ỹ]$",
            "^[一-龥]+$",
            "^[🙂-🙏]$",
            "(^a|b$)",
            "^(?<n>a)b",
            "^a{,2}$",
            "^[A-Z][0-9]$",
            "a+?b",
            "$",
            "^",
            "(a$|b)c?",
            "^x?abc",
            "\\u0061b",
            "^\\x41B$",
            "^\\{$",
        ] {
            let reference =
                fancy_regex::Regex::new(&pattern.replace("a{,2}", "a\\{,2\\}")).unwrap();
            for text in texts {
                // `$` of the crate is the end alone, as here.
                let wanted = reference.is_match(text).unwrap();
                assert_eq!(matches(pattern, text), wanted, "{pattern:?} on {text:?}");
            }
        }
        assert!(matches(r"^\d{3}-\w+\s$", "123-a_9\u{a0}"));
        assert!(!matches(r"^\d$", "\u{664}") && matches(r"^\D$", "\u{664}"));
        assert!(matches(r"^\S\W$", "a-") && !matches(r"^\S\W$", "a_"));
        assert!(matches(r"^\u{1F642}\uD83D\uDE42$", "🙂🙂"));
    }

    #[test]
    fn what_is_not_regular_is_refused_by_name() {
        for (pattern, why) in [
            ("(?=a)", "look ahead"),
            ("(?<!a)b", "look ahead or behind"),
            (r"(a)\1", "back reference"),
            (r"\bfoo", "word boundary"),
            (r"\p{L}", "class of Unicode"),
            ("(a", "without its `)`"),
            ("a)", "without its `(`"),
            ("[a", "without its `]`"),
            ("*a", "nothing before it"),
            ("a**", "repeat of a repeat"),
            ("a{3,2}", "out of order"),
            ("a{99999}", "more than"),
            ("[z-a]", "bad range"),
            (r"\ud800", "half a character"),
            ("a^", "no text matches"),
            ("(((a{100}){100}){100})", "too many states"),
            ("(a|b)*a(a|b){20}", "too many states"),
        ] {
            let error = compile(pattern, 10_000, &Meter::new()).unwrap_err();
            assert!(error.contains(why), "{pattern}: {error}");
        }
    }

    #[test]
    fn utf8_ranges_hold_exactly_their_characters() {
        for (low, high) in [
            (0, LAST),
            (0x7f, 0x80),
            (0x7fe, 0x1234),
            (0xd7f0, 0xe001),
            (0xfff0, 0x12345),
        ] {
            let mut lists = Vec::new();
            utf8(low, high, &mut lists);
            for code in (0..=LAST)
                .step_by(7)
                .chain([low, high, 0x7f, 0x80, 0x7ff, 0x800, 0xffff])
            {
                let Some(c) = char::from_u32(code) else {
                    continue;
                };
                let mut buffer = [0; 4];
                let bytes = c.encode_utf8(&mut buffer).as_bytes();
                let fits = |list: &Vec<(u8, u8)>| {
                    list.len() == bytes.len()
                        && list.iter().zip(bytes).all(|(r, b)| (r.0..=r.1).contains(b))
                };
                let found = lists.iter().filter(|l| fits(l)).count();
                assert_eq!(found, usize::from((low..=high).contains(&code)), "{code:x}");
            }
        }
    }
}
