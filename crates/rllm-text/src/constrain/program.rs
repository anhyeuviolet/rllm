//! What a schema or the calls of tools become: nodes that take bytes and lead on, and rules that
//! a node calls, which come back to it. Rules may call themselves, so nested values take a stack
//! and no table grows with their depth.
use super::{
    dfa::{Dfa, Form},
    limits::{MAX_BYTES, MAX_DEPTH, MAX_DFA, MAX_NODES, MAX_WIDTH},
    meter::{Meter, Spent},
};
use std::{
    collections::HashMap,
    hash::{DefaultHasher, Hash, Hasher},
};

/// No value can be written from there: too deep, or it never ends.
pub(super) const NEVER: u16 = u16::MAX;
pub(super) const NO_LIMIT: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
pub(super) enum Node {
    /// These bytes of the pool, then `next`.
    Text { from: u32, to: u32, next: u32 },
    /// What the automaton takes.
    Dfa { dfa: u32, next: u32 },
    /// A free string of `min` to `max` characters, with what ends it: the quote of JSON, or the
    /// newline before the mark that ends a parameter.
    Free {
        form: Form,
        min: u32,
        max: u32,
        next: u32,
    },
    /// The name of a field and its quote, but none of `names`. Once it differs from all of them,
    /// `other` goes on, a [`Node::Free`] that leads to `next` too.
    Name { names: u32, other: u32, next: u32 },
    /// Blanks or none: one space, or a newline and what indents the line.
    Blank { next: u32 },
    /// The items of an array after its `[`, with its `]`. Each is a call of `item`.
    List {
        item: u32,
        min: u32,
        max: u32,
        level: u16,
        next: u32,
    },
    /// Any of these of the pool.
    Either { from: u32, to: u32 },
    /// A rule, then `next`. `level`: the objects and arrays that this rule has open around it.
    Call { rule: u32, level: u16, next: u32 },
    /// Back to who called.
    Return,
    /// A control token.
    Token { id: u32, next: u32 },
    /// The answer is complete: only a token that ends it may come.
    End,
}

#[derive(Debug, Default)]
pub(super) struct Program {
    pub nodes: Vec<Node>,
    /// How many objects and arrays a node opens, those around it in its rule included: 0 but for
    /// a `{` or `[`.
    open: Vec<u16>,
    /// The deepest that a value must go from a node on, in the shortest way to the end of its
    /// rule: with less room left, the node is not entered. So nothing ends in a dead end.
    pub need: Vec<u16>,
    pub bytes: Vec<u8>,
    pub either: Vec<u32>,
    pub dfas: Vec<Dfa>,
    dfa_size: usize,
    /// Where the automaton with a hash is.
    known: HashMap<u64, u32>,
    /// The first node of every rule.
    pub rules: Vec<u32>,
    pub start: u32,
}

/// What is wrong with a whole program.
#[derive(Debug, PartialEq)]
pub(super) enum Bad {
    TooLarge,
    /// So many ways to go on at one place.
    TooWide,
    /// So many ways that begin alike.
    Crowded,
    /// Nothing can be written that fits.
    Empty,
    /// This rule leads to itself before it writes anything.
    Loop(u32),
    Spent(Spent),
}

impl From<Spent> for Bad {
    fn from(spent: Spent) -> Self {
        Self::Spent(spent)
    }
}

impl Program {
    pub fn add(&mut self, node: Node) -> Result<u32, Bad> {
        self.opening(node, 0)
    }

    fn opening(&mut self, node: Node, open: u16) -> Result<u32, Bad> {
        if self.nodes.len() >= MAX_NODES {
            return Err(Bad::TooLarge);
        }
        self.nodes.push(node);
        self.open.push(open);
        Ok(self.nodes.len() as u32 - 1)
    }

    pub fn text(&mut self, text: &str, next: u32) -> Result<u32, Bad> {
        self.bracket(text, 0, next)
    }

    /// A text with a `{` or `[` that makes `open` of them.
    pub fn bracket(&mut self, text: &str, open: u16, next: u32) -> Result<u32, Bad> {
        // Before it is copied: it may be as long as the body of a request.
        if self.bytes.len() + text.len() > MAX_BYTES {
            return Err(Bad::TooLarge);
        }
        let from = self.bytes.len() as u32;
        self.bytes.extend_from_slice(text.as_bytes());
        let to = self.bytes.len() as u32;
        self.opening(Node::Text { from, to, next }, open)
    }

    pub fn either(&mut self, all: &[u32]) -> Result<u32, Bad> {
        if let [one] = all {
            return Ok(*one);
        }
        if self.either.len() + all.len() > MAX_NODES {
            return Err(Bad::TooLarge);
        }
        let from = self.either.len() as u32;
        self.either.extend_from_slice(all);
        let to = self.either.len() as u32;
        self.add(Node::Either { from, to })
    }

    /// One of two that are not there yet: [`Self::fill`] says which.
    pub fn hole(&mut self) -> Result<u32, Bad> {
        let from = self.either.len() as u32;
        self.either.extend([u32::MAX; 2]);
        self.add(Node::Either { from, to: from + 2 })
    }
    pub fn fill(&mut self, hole: u32, all: [u32; 2]) {
        let Node::Either { from, .. } = self.nodes[hole as usize] else {
            unreachable!("only of a hole");
        };
        self.either[from as usize..][..2].copy_from_slice(&all);
    }

    /// The same automaton is there once, however often the schema has it.
    pub fn dfa(&mut self, dfa: Dfa) -> Result<u32, Bad> {
        let mut hash = DefaultHasher::new();
        dfa.hash(&mut hash);
        let known = self.known.entry(hash.finish()).or_insert(u32::MAX);
        if self.dfas.get(*known as usize) == Some(&dfa) {
            return Ok(*known);
        }
        *known = self.dfas.len() as u32;
        self.dfa_size += dfa.size();
        if self.dfa_size > MAX_DFA {
            return Err(Bad::TooLarge);
        }
        self.dfas.push(dfa);
        Ok(self.dfas.len() as u32 - 1)
    }

    pub fn rule(&mut self) -> u32 {
        self.rules.push(u32::MAX);
        self.rules.len() as u32 - 1
    }

    /// The nodes that `node` leads to without a byte when it is entered.
    fn at_once(&self, node: u32) -> (&[u32], [Option<u32>; 1]) {
        match self.nodes[node as usize] {
            Node::Either { from, to } => (&self.either[from as usize..to as usize], [None]),
            Node::Call { rule, .. } | Node::List { item: rule, .. } => {
                (&[], [Some(self.rules[rule as usize])])
            }
            Node::Blank { next } => (&[], [Some(next)]),
            Node::Dfa { dfa, next } if self.dfas[dfa as usize].accepts(0) => (&[], [Some(next)]),
            _ => (&[], [None]),
        }
    }

    /// Looks for loops and dead ends, once every rule is there.
    pub fn finish(mut self, start: u32, meter: &Meter) -> Result<Self, Bad> {
        self.start = start;
        // They stay as long as the grammar does.
        self.nodes.shrink_to_fit();
        self.bytes.shrink_to_fit();
        self.either.shrink_to_fit();
        self.known = HashMap::new();
        let width = self.check_ways(meter)?;
        self.check_crowds(&width, meter)?;
        self.need = vec![NEVER; self.nodes.len()];
        // Who has to look again when the need of a node falls.
        let mut asking = vec![Vec::new(); self.nodes.len()];
        for at in 0..self.nodes.len() {
            let (many, few) = self.leads_to(at);
            meter.work(1 + many.len())?;
            for &to in many.iter().chain(few.iter().flatten()) {
                asking[to as usize].push(at as u32);
            }
        }
        // A node is made after those it leads to, but for loops and rules, so this begins with
        // the first. A need only falls, and it is one of a few numbers, so it ends.
        let mut open: Vec<u32> = (0..self.nodes.len() as u32).rev().collect();
        let mut waits = vec![true; self.nodes.len()];
        while let Some(at) = open.pop() {
            let at = at as usize;
            waits[at] = false;
            meter.work(1 + self.leads_to(at).0.len())?;
            let need = self.needs(at);
            if need < self.need[at] {
                self.need[at] = need;
                meter.work(asking[at].len())?;
                for &one in &asking[at] {
                    if !std::mem::replace(&mut waits[one as usize], true) {
                        open.push(one);
                    }
                }
            }
        }
        match self.need[start as usize] > MAX_DEPTH {
            true => Err(Bad::Empty),
            false => Ok(self),
        }
    }

    /// The automata on the ways from the start, but for those inside of rules.
    pub fn automata(&self) -> Vec<u32> {
        let mut seen = vec![false; self.nodes.len()];
        let (mut open, mut out) = (vec![self.start], Vec::new());
        while let Some(node) = open.pop() {
            let at = node as usize;
            if std::mem::replace(&mut seen[at], true) {
                continue;
            }
            if matches!(self.nodes[at], Node::Dfa { .. }) {
                out.push(node);
            }
            let (many, [next, _]) = self.leads_to(at);
            open.extend(many.iter().rev().copied().chain(next));
        }
        out
    }

    /// The nodes that [`Self::needs`] of a node looks at.
    fn leads_to(&self, at: usize) -> (&[u32], [Option<u32>; 2]) {
        let start = |rule: u32| Some(self.rules[rule as usize]);
        match self.nodes[at] {
            Node::Text { next, .. }
            | Node::Dfa { next, .. }
            | Node::Free { next, .. }
            | Node::Name { next, .. }
            | Node::Blank { next }
            | Node::Token { next, .. } => (&[], [Some(next), None]),
            Node::List { item, next, .. } => (&[], [Some(next), start(item)]),
            Node::Call { rule, next, .. } => (&[], [Some(next), start(rule)]),
            Node::Either { from, to } => (&self.either[from as usize..to as usize], [None, None]),
            Node::Return | Node::End => (&[], [None, None]),
        }
    }

    fn needs(&self, at: usize) -> u16 {
        let need = |node: u32| self.need[node as usize];
        let call = |rule: u32, level: u16| {
            let deep = need(self.rules[rule as usize]).saturating_add(level);
            if deep > MAX_DEPTH { NEVER } else { deep }
        };
        let need = match self.nodes[at] {
            Node::Text { next, .. }
            | Node::Dfa { next, .. }
            | Node::Free { next, .. }
            | Node::Name { next, .. }
            | Node::Blank { next }
            | Node::Token { next, .. } => need(next),
            Node::List {
                item,
                min,
                level,
                next,
                ..
            } => match min {
                0 => need(next),
                _ => need(next).max(call(item, level)),
            },
            Node::Either { from, to } => {
                let all = &self.either[from as usize..to as usize];
                all.iter().map(|&node| need(node)).min().unwrap_or(NEVER)
            }
            Node::Call { rule, level, next } => need(next).max(call(rule, level)),
            Node::Return | Node::End => 0,
        };
        need.max(self.open[at])
    }

    /// A rule that the loop from `to` to the end of `path` calls.
    fn rule_in(&self, path: &[u32], to: u32) -> u32 {
        let around = path.iter().rev().chain([&to]);
        let mut rules = around.filter_map(|&node| match self.nodes[node as usize] {
            Node::Call { rule, .. } | Node::List { item: rule, .. } => Some(rule),
            _ => None,
        });
        rules.next().unwrap_or(0)
    }

    /// Refuses a rule that leads to itself without a byte, and a place with too many ways to go
    /// on. A walk without recursion: the fields of an object are a chain as long as there are.
    /// Gives the ways of each node.
    fn check_ways(&self, meter: &Meter) -> Result<Vec<usize>, Bad> {
        // 0: not seen, 1: on the way, 2: done.
        let mut seen = vec![0u8; self.nodes.len()];
        let mut width = vec![0usize; self.nodes.len()];
        for from in 0..self.nodes.len() as u32 {
            let mut path = vec![from];
            while let Some(&node) = path.last() {
                let at = node as usize;
                let (many, one) = self.at_once(node);
                meter.work(1 + many.len())?;
                let next = || many.iter().copied().chain(one.into_iter().flatten());
                match seen[at] {
                    0 => {
                        seen[at] = 1;
                        for to in next() {
                            match seen[to as usize] {
                                0 => path.push(to),
                                1 => return Err(Bad::Loop(self.rule_in(&path, to))),
                                _ => {}
                            }
                        }
                    }
                    1 => {
                        seen[at] = 2;
                        let ways = next().map(|to| width[to as usize]);
                        let own = usize::from(many.is_empty());
                        width[at] = ways.fold(own, usize::saturating_add);
                        if width[at] > MAX_WIDTH {
                            return Err(Bad::TooWide);
                        }
                        path.pop();
                    }
                    _ => {
                        path.pop();
                    }
                }
            }
        }
        Ok(width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rule_that_never_ends_or_never_begins_is_found() {
        // value = "[" value "]"
        let mut p = Program::default();
        let end = p.add(Node::End).unwrap();
        let back = p.add(Node::Return).unwrap();
        let rule = p.rule();
        let close = p.text("]", back).unwrap();
        let inner = p
            .add(Node::Call {
                rule,
                level: 1,
                next: close,
            })
            .unwrap();
        p.rules[rule as usize] = p.bracket("[", 1, inner).unwrap();
        let start = p
            .add(Node::Call {
                rule,
                level: 0,
                next: end,
            })
            .unwrap();
        assert_eq!(p.finish(start, &Meter::new()).unwrap_err(), Bad::Empty);

        // value = value | "a"
        let mut p = Program::default();
        let end = p.add(Node::End).unwrap();
        let back = p.add(Node::Return).unwrap();
        let rule = p.rule();
        let level = 0;
        let again = p
            .add(Node::Call {
                rule,
                level,
                next: back,
            })
            .unwrap();
        let text = p.text("a", back).unwrap();
        p.rules[rule as usize] = p.either(&[again, text]).unwrap();
        let start = p
            .add(Node::Call {
                rule,
                level,
                next: end,
            })
            .unwrap();
        assert_eq!(p.finish(start, &Meter::new()).unwrap_err(), Bad::Loop(rule));
    }

    #[test]
    fn a_place_has_so_many_ways_and_no_more() {
        let wide = |n: usize| {
            let mut p = Program::default();
            let end = p.add(Node::End).unwrap();
            let all: Vec<u32> = (0..n).map(|_| p.text("a", end).unwrap()).collect();
            let start = p.either(&all).unwrap();
            p.finish(start, &Meter::new()).map(|_| ())
        };
        assert_eq!(wide(MAX_WIDTH), Ok(()));
        assert_eq!(wide(MAX_WIDTH + 1), Err(Bad::TooWide));
        assert_eq!(wide(0), Err(Bad::Empty));
    }
}
