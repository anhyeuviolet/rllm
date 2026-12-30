//! Finds the unions of so many ways which begin alike that an answer could not be followed through
//! all of them: objects with the same first fields, say. Each is more than one way at some places,
//! such as before a comma or a blank, so this looks at what follows a part that several of them have
//! in common, as long as they have one.
//!
//! What stands inside of a rule is looked at once for all who call it, with the most ways in which
//! any of them does: callers come before those they call. That has an end only where no rule leads
//! back to itself. Rules that lead to each other are one [`group`](Program::groups), and a call
//! from one into another of the same group is not followed: values in values that begin alike are
//! more ways the deeper they are, and most answers are not deep.
//!
//! It counts parts that are the same, and not those that only begin alike or take the same bytes in
//! another way. What it misses is left out while an answer is followed, and counted there
//! ([`Matcher::lost`](super::Matcher::lost)).
use super::{
    dfa::Form,
    limits::MAX_THREADS,
    meter::Meter,
    program::{Bad, Node, Program},
};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, HashMap},
    hash::{DefaultHasher, Hash, Hasher},
};

/// So many parts in a row.
const LONGEST: usize = 200;
/// Nodes of a rule that tell it from others.
const FACE: usize = 64;
const NONE: u32 = u32::MAX;

/// A part of an answer, the same for all nodes that take the same bytes in the same way.
#[derive(PartialEq, Eq, Hash)]
enum Part<'a> {
    Text(&'a [u8]),
    Dfa(u32),
    Free(Form, u32, u32),
    Name(u32),
    Token(u32),
    /// By what the rule looks like: each member of a union has rules of its own.
    Call(u64, u16),
    List(u64, u32, u32, u16),
    Return,
    End,
}

/// The parts of the nodes that were looked at, by number.
struct Parts<'a> {
    program: &'a Program,
    ids: HashMap<Part<'a>, u32>,
    of: Vec<u32>,
    faces: Faces,
}

/// The rules and the texts, by node, that were read already.
#[derive(Default)]
struct Faces {
    rules: HashMap<u32, u64>,
    texts: HashMap<u32, u64>,
}

impl Parts<'_> {
    fn id(&mut self, node: u32, meter: &Meter) -> Result<u32, Bad> {
        let known = self.of[node as usize];
        if known != NONE {
            return Ok(known);
        }
        let part = self.program.part(node, &mut self.faces, meter)?;
        meter.check(match part {
            Part::Text(text) => 1 + text.len() / 16,
            Part::Call(..) | Part::List(..) => FACE,
            _ => 1,
        })?;
        let next = self.ids.len() as u32;
        let id = *self.ids.entry(part).or_insert(next);
        self.of[node as usize] = id;
        Ok(id)
    }
}

/// Nodes at the same place of an answer, and in how many ways it stands at each.
type Place = BTreeMap<u32, usize>;

/// The places that were looked at, by their nodes. One with no more ways at any of them has
/// nothing new.
#[derive(Default)]
struct Seen(HashMap<Vec<u32>, Vec<Vec<usize>>>);

impl Seen {
    /// Whether this is new, which it is not again.
    fn add<'p>(
        &mut self,
        place: impl Iterator<Item = (&'p u32, &'p usize)>,
        meter: &Meter,
    ) -> Result<bool, Bad> {
        let (nodes, ways): (Vec<u32>, Vec<usize>) = place.unzip();
        // It is held, so it costs more than to look at it.
        meter.check(8 + nodes.len())?;
        let known = self.0.entry(nodes).or_default();
        meter.check(known.len() * ways.len())?;
        let within = |one: &[usize], other: &[usize]| one.iter().zip(other).all(|(a, b)| a <= b);
        if known.iter().any(|other| within(&ways, other)) {
            return Ok(false);
        }
        known.retain(|other| !within(other, &ways));
        known.push(ways);
        Ok(true)
    }
}

impl Program {
    fn part(&self, node: u32, faces: &mut Faces, meter: &Meter) -> Result<Part<'_>, Bad> {
        Ok(match self.nodes[node as usize] {
            Node::Text { from, to, .. } => Part::Text(&self.bytes[from as usize..to as usize]),
            Node::Dfa { dfa, .. } => Part::Dfa(dfa),
            Node::Free { form, min, max, .. } => Part::Free(form, min, max),
            Node::Name { names, .. } => Part::Name(names),
            Node::Token { id, .. } => Part::Token(id),
            Node::Call { rule, level, .. } => Part::Call(self.face(rule, faces, meter)?, level),
            Node::List {
                item,
                min,
                max,
                level,
                ..
            } => Part::List(self.face(item, faces, meter)?, min, max, level),
            Node::Return => Part::Return,
            Node::End => Part::End,
            Node::Either { .. } | Node::Blank { .. } => {
                unreachable!("followed when the place is made")
            }
        })
    }

    /// What tells a rule from others: its first nodes. A text is read once, however many rules
    /// have it there.
    fn face(&self, rule: u32, known: &mut Faces, meter: &Meter) -> Result<u64, Bad> {
        if let Some(&face) = known.rules.get(&rule) {
            return Ok(face);
        }
        let mut hash = DefaultHasher::new();
        let mut open = vec![self.rules[rule as usize]];
        for _ in 0..FACE {
            let Some(at) = open.pop() else { break };
            let node = self.nodes[at as usize];
            std::mem::discriminant(&node).hash(&mut hash);
            match node {
                Node::Text { from, to, next } => {
                    let text = match known.texts.get(&at) {
                        Some(&text) => text,
                        None => {
                            meter.check(1 + (to - from) as usize / 16)?;
                            let mut hash = DefaultHasher::new();
                            self.bytes[from as usize..to as usize].hash(&mut hash);
                            *known.texts.entry(at).or_insert(hash.finish())
                        }
                    };
                    text.hash(&mut hash);
                    open.push(next);
                }
                Node::Dfa { dfa, next } => {
                    dfa.hash(&mut hash);
                    open.push(next);
                }
                Node::Free {
                    form,
                    min,
                    max,
                    next,
                } => {
                    (form, min, max).hash(&mut hash);
                    open.push(next);
                }
                Node::Name { names, next, .. } => {
                    names.hash(&mut hash);
                    open.push(next);
                }
                Node::Token { id, next } => {
                    id.hash(&mut hash);
                    open.push(next);
                }
                Node::Blank { next } => open.push(next),
                Node::Either { from, to } => {
                    let all = &self.either[from as usize..to as usize];
                    all.len().hash(&mut hash);
                    open.extend(all.iter().take(FACE).rev());
                }
                Node::Call { rule, level, next } => {
                    level.hash(&mut hash);
                    open.extend([next, self.rules[rule as usize]]);
                }
                Node::List {
                    item,
                    min,
                    max,
                    level,
                    next,
                } => {
                    (min, max, level).hash(&mut hash);
                    open.extend([next, self.rules[item as usize]]);
                }
                Node::Return | Node::End => {}
            }
        }
        let face = hash.finish();
        known.rules.insert(rule, face);
        Ok(face)
    }

    /// `width`: the ways to go on without a byte from each node, which are [`MAX_WIDTH`] at most.
    ///
    /// It has steps of its own, and the clock of the build stands still. Where they do not last,
    /// the schema is taken: to be slow to look through is no fault of it, and an answer that has
    /// too many ways in the end loses some of them, which is counted.
    ///
    /// [`MAX_WIDTH`]: super::limits::MAX_WIDTH
    pub(super) fn check_crowds(&self, width: &[usize], meter: &Meter) -> Result<(), Bad> {
        let groups = self.groups(meter)?;
        let checked = meter.aside(|| self.look_for_crowds(width, &groups, meter));
        match checked {
            Err(Bad::Spent(_)) => Ok(()),
            checked => checked,
        }
    }

    fn look_for_crowds(&self, width: &[usize], groups: &Groups, meter: &Meter) -> Result<(), Bad> {
        let mut parts = Parts {
            program: self,
            ids: HashMap::new(),
            of: vec![NONE; self.nodes.len()],
            faces: Faces::default(),
        };
        let (mut seen, mut entered) = (Seen::default(), Seen::default());
        // Where unions begin, and the places at the start of rules that ways which begin alike
        // enter together: both by group, of which the first of such a place counts.
        let mut unions = vec![Vec::new(); groups.count];
        for (at, node) in self.nodes.iter().enumerate() {
            meter.check(1)?;
            if matches!(node, Node::Either { .. }) {
                unions[groups.of_node[at]].push(at as u32);
            }
        }
        let mut entries: Vec<BTreeSet<Place>> = vec![BTreeSet::new(); groups.count];
        for group in 0..groups.count {
            // All who enter these are looked at by now. Those with the most ways go first, for
            // the others have nothing new then.
            let mut places: Vec<Place> = std::mem::take(&mut entries[group]).into_iter().collect();
            places.sort_by_key(|place| Reverse(place.values().sum::<usize>()));
            let alone = |&at: &u32| Place::from([(at, 1)]);
            let mut open = Vec::new();
            for place in places.into_iter().chain(unions[group].iter().map(alone)) {
                if entered.add(place.iter(), meter)? {
                    open.push((place, 0));
                }
                while let Some((place, long)) = open.pop() {
                    let leaves = self.leaves(place, meter)?;
                    let mut alike: BTreeMap<u32, Place> = BTreeMap::new();
                    let mut count = leaves.blanks;
                    for (&node, &ways) in &leaves.ways {
                        // What a rule begins with stands at the same place too, once for each
                        // caller.
                        let inside = match self.nodes[node as usize] {
                            Node::Call { rule, .. } => {
                                width[self.rules[rule as usize] as usize] - 1
                            }
                            Node::List { item, .. } => width[self.rules[item as usize] as usize],
                            _ => 0,
                        };
                        count = count.saturating_add(ways.saturating_mul(1 + inside));
                        let part = parts.id(node, meter)?;
                        alike.entry(part).or_default().insert(node, ways);
                    }
                    if count >= MAX_THREADS {
                        return Err(Bad::Crowded);
                    }
                    if long == LONGEST {
                        continue;
                    }
                    for all in alike.into_values() {
                        let ways: usize = all.values().sum();
                        // One alone is looked at from where it splits.
                        if ways < 2 || !seen.add(all.iter(), meter)? {
                            continue;
                        }
                        let (mut after, mut within) = (Place::new(), Place::new());
                        let mut number = false;
                        for (node, ways) in all {
                            let next = match self.nodes[node as usize] {
                                Node::Text { next, .. }
                                | Node::Free { next, .. }
                                | Node::Name { next, .. }
                                | Node::Token { next, .. } => next,
                                Node::Dfa { next, .. } => {
                                    number = true;
                                    next
                                }
                                Node::Call { rule, next, .. }
                                | Node::List {
                                    item: rule, next, ..
                                } => {
                                    let own = groups.of_node[node as usize];
                                    if groups.of_rule[rule as usize] != own {
                                        let start = self.rules[rule as usize];
                                        *within.entry(start).or_default() += ways;
                                    }
                                    next
                                }
                                _ => continue,
                            };
                            // The same place is there once, however an answer got there.
                            let known = after.entry(next).or_default();
                            *known = ways.max(*known);
                        }
                        // A number may go on where the next part begins.
                        if number {
                            let next = self.leaves(after.clone(), meter)?;
                            if ways + next.ways.values().sum::<usize>() + next.blanks >= MAX_THREADS
                            {
                                return Err(Bad::Crowded);
                            }
                        }
                        let first = within.keys().map(|&start| groups.of_node[start as usize]);
                        if let Some(first) = first.min() {
                            debug_assert!(first > group, "a caller comes before those it calls");
                            meter.check(8 + within.len())?;
                            entries[first].insert(within);
                        }
                        open.push((after, long + 1));
                    }
                }
            }
        }
        Ok(())
    }

    /// The rules in groups: those that lead to each other are in the same one, and a group comes
    /// after all that lead to it. The first is of what is outside of any rule.
    fn groups(&self, meter: &Meter) -> Result<Groups, Bad> {
        const OUTSIDE: usize = 0;
        // The rule that each node is in, and the rules that each rule leads to.
        let mut owners = vec![NONE; self.nodes.len()];
        let mut calls: Vec<Vec<u32>> = vec![Vec::new(); self.rules.len()];
        for (rule, &start) in self.rules.iter().enumerate() {
            let mut open = vec![start];
            while let Some(node) = open.pop() {
                meter.work(1)?;
                if matches!(self.nodes[node as usize], Node::Return | Node::End) {
                    // All rules share these, and they lead nowhere.
                    continue;
                }
                let owner = &mut owners[node as usize];
                if *owner != NONE {
                    debug_assert_eq!(*owner, rule as u32, "any other node is of one rule");
                    continue;
                }
                *owner = rule as u32;
                match self.nodes[node as usize] {
                    Node::Either { from, to } => {
                        meter.work((to - from) as usize)?;
                        open.extend(&self.either[from as usize..to as usize]);
                    }
                    Node::Call {
                        rule: other, next, ..
                    }
                    | Node::List {
                        item: other, next, ..
                    } => {
                        calls[rule].push(other);
                        open.push(next);
                    }
                    Node::Text { next, .. }
                    | Node::Dfa { next, .. }
                    | Node::Free { next, .. }
                    | Node::Name { next, .. }
                    | Node::Token { next, .. }
                    | Node::Blank { next } => open.push(next),
                    Node::Return | Node::End => {}
                }
            }
        }
        // Tarjan's way to find them. It is done with a group before those that lead to it.
        let n = self.rules.len();
        let (mut order, mut low) = (vec![NONE; n], vec![NONE; n]);
        let (mut waits, mut stack, mut count) = (vec![false; n], Vec::new(), 0);
        let mut of_rule = vec![OUTSIDE; n];
        let mut made = 0;
        for root in 0..n {
            if order[root] != NONE {
                continue;
            }
            let mut path = vec![(root, 0)];
            while let Some((rule, at)) = path.last_mut() {
                meter.work(1)?;
                let rule = *rule;
                if *at == 0 {
                    (order[rule], low[rule]) = (count, count);
                    count += 1;
                    stack.push(rule);
                    waits[rule] = true;
                }
                if let Some(&to) = calls[rule].get(*at) {
                    *at += 1;
                    let to = to as usize;
                    if order[to] == NONE {
                        path.push((to, 0));
                    } else if waits[to] {
                        low[rule] = low[rule].min(order[to]);
                    }
                    continue;
                }
                path.pop();
                if let Some(&(above, _)) = path.last() {
                    low[above] = low[above].min(low[rule]);
                }
                if low[rule] == order[rule] {
                    while let Some(one) = stack.pop() {
                        waits[one] = false;
                        of_rule[one] = made;
                        if one == rule {
                            break;
                        }
                    }
                    made += 1;
                }
            }
        }
        // The last one that was done comes first.
        of_rule.iter_mut().for_each(|group| *group = made - *group);
        let of_node = owners.iter().map(|&rule| match rule {
            NONE => OUTSIDE,
            rule => of_rule[rule as usize],
        });
        Ok(Groups {
            of_node: of_node.collect(),
            of_rule,
            count: 1 + made,
        })
    }

    /// The nodes that take a byte from a place on.
    fn leaves(&self, place: Place, meter: &Meter) -> Result<Leaves, Bad> {
        let mut out = Leaves::default();
        let mut open: Vec<(u32, usize)> = place.into_iter().collect();
        let mut seen: HashMap<u32, usize> = HashMap::new();
        while let Some((node, ways)) = open.pop() {
            meter.check(1)?;
            let known = seen.entry(node).or_default();
            if *known >= ways {
                continue;
            }
            let more = ways - *known;
            *known = ways;
            match self.nodes[node as usize] {
                Node::Either { from, to } => {
                    let all = &self.either[from as usize..to as usize];
                    open.extend(all.iter().map(|&to| (to, ways)));
                    continue;
                }
                Node::Blank { next } => {
                    out.blanks += more;
                    open.push((next, ways));
                    continue;
                }
                Node::Dfa { dfa, next } if self.dfas[dfa as usize].accepts(0) => {
                    open.push((next, ways));
                }
                _ => {}
            }
            out.ways.insert(node, ways);
        }
        Ok(out)
    }
}

/// See [`Program::groups`].
struct Groups {
    of_node: Vec<usize>,
    of_rule: Vec<usize>,
    count: usize,
}

#[derive(Default)]
struct Leaves {
    ways: Place,
    /// Those that wait for a blank, beside the nodes after it.
    blanks: usize,
}
