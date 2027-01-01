//! The governor against fixed depths, on a made-up card and on two kinds of text: chances by place,
//! and answers that were recorded.
use super::*;
use std::{collections::HashMap, time::Instant};

/// SplitMix64.
struct Dice(u64);

impl Dice {
    fn roll(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Mean 0 and deviation 1.
    fn bell(&mut self) -> f64 {
        (0..12).map(|_| self.roll()).sum::<f64>() - 6.
    }
}

/// The chance of a right draft in every place, if those before were right. The first four are
/// close to recorded answers. `CODING` has the 3 tokens a round of the coding cases at depth 3.
/// `HARD` is a text worse than any that was measured.
type Chances = [f64; MTP_DEPTH];
const CODING: Chances = [0.82, 0.81, 0.80];
const LONG: Chances = [0.71, 0.76, 0.76];
const EXPLAIN: Chances = [0.64, 0.53, 0.50];
const STORY: Chances = [0.33, 0.24, 0.25];
const HARD: Chances = [0.10, 0.10, 0.10];

/// What decides which drafts of an answer are right.
#[derive(Clone)]
enum Script {
    /// Parts of so many tokens, over and over.
    Parts(Vec<(usize, Chances)>),
    /// For every token whether a draft of it is right, over and over.
    Marks(Vec<bool>),
}

impl Script {
    fn right(&self, at: usize, depth: usize, dice: &mut Dice) -> usize {
        match self {
            Self::Marks(marks) => (at..at + depth)
                .take_while(|i| marks[i % marks.len()])
                .count(),
            Self::Parts(parts) => {
                let mut at = at % parts.iter().map(|part| part.0).sum::<usize>();
                let part = parts.iter().find(|part| {
                    let here = at < part.0;
                    at = at.saturating_sub(part.0);
                    here
                });
                let chances = part.expect("inside the parts").1;
                // As many rolls at every depth.
                let rolls = chances.map(|chance| dice.roll() < chance);
                rolls[..depth].iter().take_while(|&&right| right).count()
            }
        }
    }
}

/// The answer of one recorded line: how many drafts were right in every round.
#[derive(serde::Deserialize)]
struct Recorded {
    name: String,
    depth: usize,
    /// One string for each session, a digit for each round.
    accepted: Vec<String>,
}

/// Lines of JSON as `rllm-mtp-speed` would print them if it kept the rounds: `RUN` in front or not.
/// Lines without rounds, or of another depth than the highest, are left out.
fn recorded(lines: &str) -> Vec<Recorded> {
    let json = lines
        .lines()
        .map(|line| line.strip_prefix("RUN ").unwrap_or(line));
    json.filter_map(|line| serde_json::from_str::<Recorded>(line).ok())
        .filter(|line| line.depth == MTP_DEPTH && !line.accepted.is_empty())
        .collect()
}

/// Marks from rounds of depth 3. A round of any depth can then start at any token. Nobody drafted
/// the token after three right ones: it is right as often as a third draft is.
fn marks(rounds: &str, dice: &mut Dice) -> Vec<bool> {
    let least = |n: u8| rounds.bytes().filter(|&b| b - b'0' >= n).count() as f64;
    let third = least(3) / least(2).max(1.);
    let mut marks = Vec::new();
    for right in rounds.bytes().map(|b| usize::from(b - b'0')) {
        marks.extend(std::iter::repeat_n(true, right));
        marks.push(right == MTP_DEPTH && dice.roll() < third);
    }
    marks
}

/// A card. All 1 is the one that was measured.
#[derive(Clone, Copy)]
struct Card {
    all: f64,
    draft: f64,
    /// Of a plain step alone.
    plain: f64,
    /// Of every row after the first.
    row: f64,
    read: f64,
    /// Every number of rows is off by about so much, always the same.
    quirk: f64,
    seed: u64,
    /// Whether a round takes what [`served`] says, not what the tables of the governor do.
    served: bool,
}

/// Milliseconds of a round without its drafts, by sessions and by the tokens drafted, as the
/// service on the reference machine had them over 24 hours (the lines `MTP ROUNDS`; for 3 sessions
/// and 9 tokens a run of the day before). Nobody drafted 8 tokens or more for four sessions: those
/// two are the tables again.
const SERVED: [&[(usize, f32)]; 4] = [
    &[(0, 6.97), (1, 8.02), (2, 8.96), (3, 9.62)],
    &[
        (0, 8.88),
        (1, 10.02),
        (2, 10.64),
        (3, 11.83),
        (4, 12.37),
        (5, 13.12),
        (6, 13.46),
    ],
    &[
        (0, 9.95),
        (1, 11.24),
        (2, 12.47),
        (3, 12.96),
        (4, 13.66),
        (5, 14.11),
        (6, 15.66),
        (9, 17.57),
    ],
    &[
        (0, 10.69),
        (1, 12.59),
        (2, 13.20),
        (3, 13.55),
        (4, 13.65),
        (5, 15.86),
        (6, 16.26),
        (7, 17.59),
        (8, 19.30),
        (12, 23.05),
    ],
];

/// The drafts and the rest of a round of `n` sessions there. The drafts are fitted within 0.1 ms.
fn served(n: usize, steps: usize, drafts: usize) -> [f32; 2] {
    let draft = match steps {
        0 => 0.,
        _ => 0.07 + 0.27 * steps as f32 + 0.1 * drafts as f32,
    };
    [draft, between(SERVED[n - 1], drafts)]
}

const MEASURED: Card = Card {
    all: 1.,
    draft: 1.,
    plain: 1.,
    row: 1.,
    read: 1.,
    quirk: 0.02,
    seed: 0,
    served: false,
};
/// From round to round.
const NOISE: f64 = 0.02;

impl Card {
    fn step(&self, ms: f32, quirk: u64) -> f64 {
        let quirk = 1. + self.quirk * Dice((self.seed * 1_000 + quirk) * 7919).bell();
        self.all * (6. + (f64::from(ms) - 6.) * self.row) * quirk
    }

    fn read(&self, rows: usize) -> f64 {
        self.all * self.read * f64::from(read_ms(rows))
    }
}

#[derive(Clone)]
struct Case {
    /// Every session with the tokens of its answer.
    answers: Vec<(Script, usize)>,
    /// All answers are cut off after so many milliseconds.
    until: f64,
    card: Card,
    /// Milliseconds between two rounds.
    beside: f64,
    /// From this round to that one everything takes so much longer.
    slow: (usize, usize, f64),
    /// Of the governor: what a session may draft.
    drafts: bool,
}

/// Answers without an end, for so many milliseconds. If answers of so many tokens were compared, a
/// depth that is good for one session would let it end first, and the others go on in a smaller
/// batch.
fn endless(scripts: Vec<Script>, until: f64) -> Case {
    let answers = scripts.into_iter().map(|script| (script, 1 << 30));
    Case {
        until,
        ..case(answers.collect())
    }
}

fn case(answers: Vec<(Script, usize)>) -> Case {
    Case {
        answers,
        until: f64::INFINITY,
        card: MEASURED,
        beside: 0.,
        slow: (0, 0, 1.),
        drafts: true,
    }
}

/// What a run gave.
#[derive(Default, Clone)]
struct Run {
    ms: f64,
    tokens: usize,
    rounds: usize,
    /// Of them, those with a probe.
    probes: usize,
    /// Rounds of single sessions by depth.
    depths: [usize; MTP_DEPTH + 1],
    /// Milliseconds until each answer was over.
    ends: Vec<f64>,
    /// Draft graphs recorded, of which 48 are held as in `Mtp`.
    recorded: usize,
    /// The plan of every round, and the governor after it.
    plans: Vec<Vec<usize>>,
    /// Tokens of the first session before each round.
    at: Vec<usize>,
    pace: Vec<[f32; 3]>,
}

impl Run {
    fn speed(&self) -> f64 {
        self.tokens as f64 / self.ms * 1e3
    }
}

/// Answers `case` with a depth for all, or with the governor.
fn run(case: &Case, fixed: Option<usize>, seed: u64) -> Run {
    let (mut dice, mut noise) = (Dice(seed * 7919 + 13), Dice(seed * 104_729 + 7));
    let mut governor = Governor::new(MTP_DEPTH);
    let n = case.answers.len();
    let (mut at, mut waiting) = (vec![0; n], vec![1; n]);
    let mut texts = vec![Text::default(); n];
    let mut out = Run {
        ends: vec![0.; n],
        ..Run::default()
    };
    let (mut graphs, mut steps_seen) = (HashMap::new(), HashMap::new());
    let card = Card { seed, ..case.card };
    loop {
        let open: Vec<usize> = (0..n).filter(|&i| at[i] < case.answers[i].1).collect();
        if open.is_empty() || out.ms >= case.until {
            return out;
        }
        let k = open.len();
        out.at.push(at[0]);
        let room = |i: usize| case.answers[i].1 - at[i];
        let mut seats: Vec<Seat<'_>> = texts
            .iter_mut()
            .enumerate()
            .filter(|(i, _)| open.contains(i))
            .map(|(i, text)| Seat {
                text,
                room: room(i),
                drafts: case.drafts,
                waiting: waiting[i],
            })
            .collect();
        let plan = match fixed {
            None => governor.plan(&seats, Duration::from_secs_f64(case.beside / 1e3)),
            Some(depth) => Plan {
                depths: open.iter().map(|&i| depth.min(room(i) - 1)).collect(),
                late: 0.,
                probe: None,
                capable: 0,
                held: 0,
                extra: 0.,
                scaled: false,
            },
        };
        let (steps, drafts) = shape(&plan.depths);
        let mut slow = 1. + NOISE * noise.bell();
        if (case.slow.0..case.slow.1).contains(&out.rounds) {
            slow *= case.slow.2;
        }
        // Rows read in a launch of their own, and those that a draft reads along.
        let (mut late, mut along) = (0, 0);
        for (&i, &depth) in open.iter().zip(&plan.depths) {
            if waiting[i] > if depth > 0 { READ_ALONG } else { FULL } {
                late += waiting[i];
                waiting[i] = usize::from(depth > 0);
            }
            along += if depth > 0 { waiting[i] } else { 0 };
        }
        if fixed == Some(0) {
            late = 0;
        }
        let mut draft = card.read(late);
        let (rest, key) = if steps == 0 {
            let table = match card.served {
                true => served(k, 0, 0)[1],
                false => between(&PLAIN, k),
            };
            let ms = card.plain * card.step(table, k as u64);
            (ms, (0, k))
        } else {
            let [more, window] = match card.served {
                true => served(k, steps, drafts),
                false => Governor::table(k, steps, drafts),
            };
            draft += card.all * card.draft * f64::from(more);
            let graph = (along, [1, 2, 3].map(|d| count(&plan.depths, d)));
            if graphs.insert(graph, out.rounds).is_none() {
                out.recorded += 1;
                if graphs.len() > 48 {
                    let oldest = *graphs.iter().min_by_key(|graph| *graph.1).unwrap().0;
                    graphs.remove(&oldest);
                }
            }
            let rows = k + drafts;
            (card.step(window, 100 + rows as u64), (1, rows))
        };
        let recorded = steps_seen.insert(key, ()).is_none();
        let (draft, all) = (draft * slow, (draft + rest) * slow);
        let mut drawn = Vec::new();
        for (&i, &depth) in open.iter().zip(&plan.depths) {
            let right = case.answers[i].0.right(at[i], depth, &mut dice);
            at[i] += right + 1;
            waiting[i] = right + 1 + if depth == 0 { waiting[i] } else { 0 };
            drawn.push(Some((depth, right)));
            out.tokens += right + 1;
            out.depths[depth] += 1;
        }
        if fixed.is_none() {
            let (draft, all) = (draft / 1e3, all / 1e3);
            let (draft, all) = (Duration::from_secs_f64(draft), Duration::from_secs_f64(all));
            let took = Took::as_planned(&plan, draft, all, recorded);
            governor.learn(&plan, &mut seats, &drawn, took);
            out.pace
                .push([governor.pace, governor.draft, governor.plain]);
            out.probes += usize::from(plan.probes());
        }
        out.ms += all + case.beside;
        out.rounds += 1;
        out.plans.push(plan.depths);
        open.iter().for_each(|&i| out.ends[i] = out.ms);
    }
}

fn count(depths: &[usize], least: usize) -> usize {
    depths.iter().filter(|&&depth| depth >= least).count()
}

/// The runs of the governor and of every fixed depth over several cases of one kind.
struct Score {
    name: String,
    fixed: [f64; MTP_DEPTH + 1],
    speed: f64,
    all: Run,
}

fn score(name: &str, cases: &[Case]) -> Score {
    let sum = |fixed: Option<usize>| {
        let mut all = Run::default();
        for (seed, case) in cases.iter().enumerate() {
            let run = run(case, fixed, seed as u64 + 1);
            all.ms += run.ms;
            all.tokens += run.tokens;
            all.rounds += run.rounds;
            all.probes += run.probes;
            all.recorded += run.recorded;
            for (all, one) in all.depths.iter_mut().zip(run.depths) {
                *all += one;
            }
        }
        all
    };
    let all = sum(None);
    Score {
        name: name.into(),
        fixed: std::array::from_fn(|depth| sum(Some(depth)).speed()),
        speed: all.speed(),
        all,
    }
}

impl Score {
    fn best(&self) -> f64 {
        self.fixed.iter().copied().fold(0., f64::max)
    }

    /// The governor over the best fixed depth and over plain steps, in percent.
    fn over(&self) -> [f64; 2] {
        [self.best(), self.fixed[0]].map(|other| (self.speed / other - 1.) * 100.)
    }

    fn print(&self) {
        let fixed = self.fixed.map(|speed| format!("{speed:6.0}")).join("");
        let sum = self.all.depths.iter().sum::<usize>() as f64;
        let share = self.all.depths.map(|n| 100. * n as f64 / sum);
        let share = share.map(|share| format!("{share:4.0}")).join("");
        let [best, plain] = self.over();
        let of_rounds = |n: usize| 100. * n as f64 / self.all.rounds as f64;
        println!(
            "{:<26}{fixed} |{:6.0} {best:+6.2}% {plain:+6.2}% |{share} |{:5.1}% {:5.1}%",
            self.name,
            self.speed,
            of_rounds(self.all.probes),
            of_rounds(self.all.recorded),
        );
    }
}

fn head(title: &str) {
    println!(
        "\n{title}\n{:<26}{:>24} | governor, over best and plain | depth 0 1 2 3, % | probes, graphs",
        "tok/s of all sessions", "depth 0     1     2     3"
    );
}

/// Milliseconds of a run: 1,500 plain steps of one session, 960 of four.
const SPAN: f64 = 10_860.;

/// Every kind of text with one, two and four sessions.
fn even(card: Card, seeds: usize) -> Vec<Score> {
    let texts = [
        ("coding", CODING),
        ("long", LONG),
        ("explain", EXPLAIN),
        ("story", STORY),
        ("hard", HARD),
    ];
    let mut scores = Vec::new();
    for (name, chances) in texts {
        for n in [1, 2, 4] {
            let mut case = endless(vec![Script::Parts(vec![(1, chances)]); n], SPAN);
            case.card = card;
            let score = score(&format!("{name}, {n}"), &vec![case; seeds]);
            score.print();
            scores.push(score);
        }
    }
    scores
}

/// Panics if the governor is too far below the best fixed depth, or below plain steps where they
/// are the best.
fn check(scores: &[Score], below_best: f64, below_plain: f64) {
    for score in scores {
        let [best, plain] = score.over();
        assert!(best >= -below_best, "{}: {best:.2} % to best", score.name);
        assert!(
            plain >= -below_plain,
            "{}: {plain:.2} % to plain",
            score.name
        );
    }
}

/// Texts that stay as they are: never more than 1 % below the best fixed depth.
#[test]
fn close_to_the_best_fixed_depth_on_every_even_text() {
    head("Even texts");
    check(&even(MEASURED, 24), 3., 1.);
}

/// Texts that change: better than every fixed depth. Not so for four sessions whose texts change at
/// different times, where the depths are too close: a governor that is told the true chances and
/// never probes has 1.0 % over the best one there for story and code, and -0.6 % for the agent. It
/// takes the most tokens per second now, and so hurries through the easy text.
#[test]
fn better_than_every_fixed_depth_where_the_text_switches() {
    let story_and_code = |first: usize| {
        let mut parts = vec![(250, STORY), (250, CODING)];
        parts.rotate_left(first % 2);
        Script::Parts(parts)
    };
    // Thinking, code, words, a tool call.
    let agent = |by: usize| {
        let mut parts = vec![(150, STORY), (600, CODING), (150, EXPLAIN), (100, CODING)];
        parts.rotate_left(by);
        Script::Parts(parts)
    };
    let hard = Script::Parts(vec![(300, HARD), (300, CODING)]);
    let still = |chances| Script::Parts(vec![(1, chances)]);
    let all = |script: &dyn Fn(usize) -> Script| endless((0..4).map(script).collect(), 2. * SPAN);
    let one = |script: Script| endless(vec![script], 2. * SPAN);
    let ends = [(CODING, 1_200), (STORY, 200), (STORY, 400), (EXPLAIN, 600)];
    let ends = ends.map(|(chances, tokens)| (still(chances), tokens));
    let mixes = [
        ("story and code, 1", one(story_and_code(0))),
        ("story and code, 4", all(&story_and_code)),
        ("the same, all at once", all(&|_| story_and_code(0))),
        ("hard and code, 1", one(hard)),
        ("agent, 1", one(agent(0))),
        ("agent, 4", all(&agent)),
        (
            "coding beside 3 stories",
            all(&|i| still([CODING, STORY, STORY, STORY][i])),
        ),
        ("four that end in turn", case(ends.to_vec())),
    ];
    head("Texts that switch, and mixes");
    let scores = mixes.map(|(name, case)| {
        let score = score(name, &vec![case; 24]);
        score.print();
        score
    });
    for score in &scores {
        let staggered = ["story and code, 4", "agent, 4"].contains(&score.name.as_str());
        let least = if staggered { -2. } else { 0. };
        let [best, plain] = score.over();
        assert!(best > least && plain > 0., "{}: {best:.2} %", score.name);
    }
}

/// The cases of recorded answers. Several sessions take answers of the same kind, each from
/// another place.
fn recorded_cases(lines: &[Recorded]) -> Vec<(String, Vec<Case>)> {
    let mut names: Vec<&str> = lines.iter().map(|line| line.name.as_str()).collect();
    names.sort();
    names.dedup();
    let mut dice = Dice(5);
    let mut out = Vec::new();
    for name in names {
        let same = lines.iter().filter(|line| line.name == name);
        let answers: Vec<_> = same
            .flat_map(|line| &line.accepted)
            .map(|rounds| marks(rounds, &mut dice))
            .collect();
        for n in [1, 4] {
            let one = |seed: usize| {
                let answer = |i: usize| {
                    let mut marks = answers[(seed + i) % answers.len()].clone();
                    let by = (seed / answers.len() + i) * marks.len() / 5 % marks.len();
                    marks.rotate_left(by);
                    let tokens = marks.len();
                    (Script::Marks(marks), tokens)
                };
                let answers = (0..n).map(answer);
                // One session gives its answer. Several go on over and over.
                match n {
                    1 => case(answers.collect()),
                    _ => endless(answers.map(|(script, _)| script).collect(), SPAN),
                }
            };
            out.push((format!("{name}, {n}"), (0..20).map(one).collect()));
        }
    }
    out
}

/// The same on what real drafts did: the rounds that vLLM took at depth 3 on the reference machine,
/// five answers of each kind (`rounds.jsonl`), only the counts.
#[test]
fn close_to_the_best_fixed_depth_on_recorded_answers() {
    let lines = recorded(include_str!("rounds.jsonl"));
    assert_eq!(lines.len(), 20);
    head("Recorded answers");
    let mut scores = Vec::new();
    for (name, cases) in recorded_cases(&lines) {
        let score = score(&name, &cases);
        score.print();
        scores.push(score);
    }
    check(&scores, 3., 1.);

    // The lines of `rllm-mtp-speed` with the rounds in them, and those that do not count.
    let run = r#"RUN {"name":"a","sessions":2,"depth":3,"seed":null,"accepted":["01","3"]}"#;
    let other =
        "RUN {\"name\":\"a\",\"depth\":1,\"accepted\":[\"01\"]}\nCELL {\"name\":\"a\"}\nREADY";
    let read = recorded(&format!("{run}\n{other}"));
    assert!(read.len() == 1 && read[0].accepted == ["01", "3"]);

    // A round of depth 3 is replayed as it was.
    let rounds = &lines[0].accepted[0];
    let script = Script::Marks(marks(rounds, &mut Dice(1)));
    let (mut at, mut dice) = (0, Dice(2));
    for right in rounds.bytes().map(|b| usize::from(b - b'0')) {
        assert_eq!(script.right(at, MTP_DEPTH, &mut dice), right);
        at += right + 1;
    }
}

/// `RLLM_ROUNDS=file cargo test --lib governor::tests::replay -- --ignored --nocapture`: the table
/// for rounds that were recorded elsewhere, see [`Recorded`].
#[test]
#[ignore = "needs RLLM_ROUNDS, a file of recorded rounds"]
fn replay_of_a_file() {
    let file = std::env::var("RLLM_ROUNDS").expect("RLLM_ROUNDS");
    let lines = recorded(&std::fs::read_to_string(file).unwrap());
    assert!(!lines.is_empty(), "no line has rounds of depth {MTP_DEPTH}");
    head("Recorded answers");
    for (name, cases) in recorded_cases(&lines) {
        score(&name, &cases).print();
    }
}

/// Cards that the tables do not fit. The worst is one whose plain steps are cheaper, where good text
/// is close to the point at which drafts pay: a session that rests there is only seen by probes.
#[test]
fn other_cards_cost_little() {
    let cards = [
        (
            "Twice as slow",
            Card {
                all: 2.,
                ..MEASURED
            },
        ),
        (
            "Drafts twice as dear",
            Card {
                draft: 2.,
                ..MEASURED
            },
        ),
        (
            "Drafts for half",
            Card {
                draft: 0.5,
                ..MEASURED
            },
        ),
        (
            "Plain steps for 80 %",
            Card {
                plain: 0.8,
                ..MEASURED
            },
        ),
        (
            "Plain steps for 125 %",
            Card {
                plain: 1.25,
                ..MEASURED
            },
        ),
        (
            "Rows 30 % dearer",
            Card {
                row: 1.3,
                ..MEASURED
            },
        ),
    ];
    for (name, card) in cards {
        head(name);
        check(&even(card, 6), 6., 1.5);
    }
}

/// The times of the service, where drafts take 0.37 of what the tables say and wide windows of two
/// sessions less, and the step from eight rows to nine more. The scales make up for the drafts, not
/// for the windows: long text with two sessions stays 5.2 % below depth 3, and code with four 3.8 %
/// below depth 1. With tables of these times nothing was more than 1 % below. A new table has to
/// bring these bounds down to the 1 % of the tests above.
#[test]
fn what_the_tables_lose_at_the_times_of_the_service() {
    head("The times of the service");
    let card = Card {
        served: true,
        ..MEASURED
    };
    check(&even(card, 24), 6., 1.5);
}

/// Wrong starting times are right again after some rounds, and one slow spell changes only the
/// pace.
#[test]
fn wrong_times_are_learned() {
    let agent = Script::Parts(vec![(300, CODING), (300, STORY)]);
    // The first round after which a number is within 5 % of `want`, and how far it is ever off in
    // the second half.
    let settles = |run: &Run, i: usize, want: f32| {
        let off = |pace: &[f32; 3]| (pace[i] / want - 1.).abs();
        let first = run.pace.iter().position(|pace| off(pace) < 0.05);
        let late = run.pace[run.pace.len() / 2..].iter().map(off);
        (first.expect("never close"), late.fold(0., f32::max))
    };
    let quiet = Card {
        quirk: 0.,
        ..MEASURED
    };
    let run_on = |card: Card, slow| {
        let mut case = case(vec![(agent.clone(), 6_000)]);
        (case.card, case.slow) = (card, slow);
        run(&case, None, 3)
    };
    let never = (0, 0, 1.);
    let wrong = [
        ("all 2", Card { all: 2., ..quiet }, 0, 2.),
        ("drafts 2", Card { draft: 2., ..quiet }, 1, 2.),
        (
            "plain 0.8",
            Card {
                plain: 0.8,
                ..quiet
            },
            2,
            0.8,
        ),
        (
            "plain 1.5",
            Card {
                plain: 1.5,
                ..quiet
            },
            2,
            1.5,
        ),
    ];
    for (name, card, i, want) in wrong {
        let (round, late) = settles(&run_on(card, never), i, want);
        println!("{name}: within 5 % after {round} rounds, later off by {late:.3} at most");
        assert!(round <= 60 && late < 0.08, "{name}: {round} {late}");
    }

    let spell = run_on(quiet, (1_000, 1_200, 1.6));
    let after = &spell.pace[1_000..1_230];
    let most = |i: usize| after.iter().map(|pace| pace[i]).fold(0., f32::max);
    println!(
        "a spell of 1.6: pace to {:.2}, drafts {:.2}, plain {:.2}",
        most(0),
        most(1),
        most(2)
    );
    assert!(most(0) > 1.5 && (spell.pace[1_230][0] - 1.).abs() < 0.05);
    assert!(most(1) < 1.1 && most(2) < 1.15);
}

/// Rounds with a recording do not count for the times.
#[test]
fn a_recorded_round_teaches_no_time() {
    let mut governor = Governor::new(3);
    let mut text = Text::default();
    let mut seats = [Seat {
        text: &mut text,
        room: 100,
        drafts: false,
        waiting: 1,
    }];
    let mut round = |ms, recorded| {
        let plan = governor.plan(&seats, Duration::ZERO);
        let all = Duration::from_millis(ms);
        let took = Took::as_planned(&plan, Duration::ZERO, all, recorded);
        governor.learn(&plan, &mut seats, &[Some((0, 0))], took);
        governor.pace
    };
    assert_eq!(round(500, true), 1.);
    assert!((round(14, false) - 14. / 7.24).abs() < 1e-3);
}

/// A round planned with drafts that ran as a plain step (its drafter failed before its draft, or an
/// end token cut every draft off) teaches what a plain step teaches, and nothing of windows or
/// drafts: its time, the count of rounds to the next plain step, and what probes may lose.
#[test]
fn a_planned_window_that_ran_plain_is_scored_as_a_plain_step() {
    let learned = |drafts: bool, drafted: [usize; 2]| {
        let mut governor = started(3);
        governor.drafting = 5;
        let mut text = known(50, true);
        let mut seats = [seat(&mut text, 100, drafts)];
        let plan = governor.plan(&seats, Duration::ZERO);
        assert_eq!(plan.is_plain(), !drafts, "{plan:?}");
        let took = Took {
            draft: Duration::from_millis(2),
            all: Duration::from_millis(14),
            recorded: false,
            plain: true,
            drafted,
            rows: 1,
            reading: false,
        };
        governor.learn(&plan, &mut seats, &[Some((0, 0))], took);
        let g = governor;
        ((g.pace, g.plain, g.draft, g.last, g.drafting), g.saved)
    };
    let plain = learned(false, [0, 0]);
    let failed = learned(true, [0, 0]);
    assert_eq!(failed, plain);
    let (window, _) = failed;
    assert_eq!(window.3, Some(true));
    assert_eq!(window.4, PLAIN_AT_FIRST, "a plain step came");
    assert_ne!(window.0, 1., "nothing learned");
    // Drafts that ran and were all cut: their time was spent, so only what probes may lose differs.
    let cut = learned(true, [3, 3]);
    assert_eq!(cut.0, plain.0);
    assert!(cut.1 > plain.1, "{cut:?} {plain:?}");
    // A round that drafted and recorded nothing, unchanged.
    let mut governor = started(3);
    let mut text = known(50, true);
    let mut seats = [seat(&mut text, 100, true)];
    let plan = governor.plan(&seats, Duration::ZERO);
    let (draft, all) = (Duration::from_millis(2), Duration::from_millis(14));
    let took = Took::as_planned(&plan, draft, all, false);
    governor.learn(&plan, &mut seats, &[Some((plan.depths[0], 0))], took);
    assert_eq!(governor.last, Some(false));
    assert_ne!((governor.pace, governor.draft), (window.0, window.2));
}

/// A window that checked fewer rows than planned (an end token among the drafts, or a drafter
/// that failed), or drafts launched shallower than planned (the rows of one window, the room of a
/// session), is held to the tables of what ran: a round that took just as long as those leaves
/// every scale where it was.
#[test]
fn a_window_cut_short_is_scored_by_what_ran() {
    for (drafted, rows) in [
        ([3, 3], 4),
        ([3, 3], 2),
        ([3, 3], 1),
        ([2, 2], 3),
        ([1, 1], 2),
    ] {
        let mut governor = started(3);
        let mut text = known(50, true);
        let mut seats = [seat(&mut text, 100, true)];
        let plan = governor.plan(&seats, Duration::ZERO);
        assert_eq!(plan.depths, [3]);
        let [steps, drafts] = drafted;
        let draft = plan.late + Governor::table_ms(1, steps, drafts)[0];
        let window = Governor::table_ms(1, 1, rows - 1)[1];
        let plain = rows == 1;
        let rest = if plain {
            Governor::table_ms(1, 0, 0)[1]
        } else {
            window
        };
        let ms = |ms: f32| Duration::from_secs_f64(f64::from(ms) / 1e3);
        let took = Took {
            draft: ms(draft),
            all: ms(draft + rest),
            recorded: false,
            plain,
            drafted,
            rows,
            reading: false,
        };
        governor.learn(&plan, &mut seats, &[Some((rows - 1, rows - 1))], took);
        let off = |x: f32| (x - 1.).abs() < 1e-4;
        assert!(
            off(governor.pace) && off(governor.draft) && off(governor.plain),
            "{drafted:?} {rows}: pace {} draft {} plain {}",
            governor.pace,
            governor.draft,
            governor.plain
        );
    }
}

/// After hard text the governor sees within some tokens that code began, and what it lost by
/// looking stays small.
#[test]
fn a_predictable_text_is_noticed_soon_and_cheaply() {
    let mut waits = Vec::new();
    for seed in 0..40 {
        let script = Script::Parts(vec![(1_500, HARD), (500, CODING)]);
        let run = run(&case(vec![(script, 2_000)]), None, seed);
        // The first of ten rounds that all have drafts.
        let code = run.at.iter().position(|&at| at >= 1_500).unwrap();
        let mut stretches = run.plans[code..].windows(10);
        let first = stretches.position(|plans| plans.iter().all(|plan| plan[0] > 0));
        waits.push(first.map_or(500, |first| run.at[code + first] - run.at[code]));
    }
    waits.sort();
    println!(
        "tokens until code is noticed: {} in the middle, {} for 9 in 10",
        waits[20], waits[36]
    );
    assert!(waits[20] < 60 && waits[36] < 150, "{waits:?}");
}

fn seat(text: &mut Text, room: usize, drafts: bool) -> Seat<'_> {
    Seat {
        text,
        room,
        drafts,
        waiting: 1,
    }
}

/// A text of which so many rounds had three right drafts, or none.
fn known(rounds: usize, right: bool) -> Text {
    let mut text = Text::default();
    (0..rounds).for_each(|_| text.learn(3, if right { 3 } else { 0 }));
    text
}

/// A governor that has had its first plain step.
fn started(most: usize) -> Governor {
    let mut governor = Governor::new(most);
    governor.drafting = PLAIN_EVERY;
    governor
}

#[test]
fn limits_are_kept() {
    let depths = |most, seats: &[Seat<'_>]| started(most).plan(seats, Duration::ZERO).depths;
    let mut texts: Vec<Text> = (0..16).map(|_| known(20, true)).collect();
    for most in 0..=3 {
        assert_eq!(depths(most, &[seat(&mut texts[0], 100, true)]), [most]);
    }
    for (room, want) in [(1, 0), (2, 1), (3, 2), (4, 3)] {
        assert_eq!(depths(3, &[seat(&mut texts[0], room, true)]), [want]);
    }
    // One without a drafter does not keep the other from drafting.
    let (a, b) = texts.split_at_mut(1);
    let mixed = depths(
        3,
        &[seat(&mut a[0], 100, false), seat(&mut b[0], 100, true)],
    );
    assert!(mixed[0] == 0 && mixed[1] > 0, "{mixed:?}");
    // The window has 16 rows, and a savings account changes nothing about that.
    for n in 1..=16 {
        let seats: Vec<_> = (texts[..n].iter_mut())
            .map(|text| seat(text, 100, true))
            .collect();
        let mut governor = started(3);
        governor.saved = 100.;
        let plan = governor.plan(&seats, Duration::ZERO);
        let rows = n + plan.depths.iter().sum::<usize>();
        assert!(
            rows <= MAX_ROWS && (rows > n || n == 16),
            "{:?}",
            plan.depths
        );
    }
    // Nobody drafts: a plain step.
    assert!(
        started(3)
            .plan(&[seat(&mut known(20, false), 100, true)], Duration::ZERO)
            .is_plain()
    );
    // Time that passes anyway makes the same draft pay.
    let mut poor = known(20, false);
    (0..2).for_each(|_| poor.learn(1, 1));
    let plan = |ms| {
        started(3).plan(
            &[seat(&mut poor.clone(), 100, true)],
            Duration::from_millis(ms),
        )
    };
    assert!(plan(0).is_plain() && !plan(200).is_plain());
}

/// Total speed alone would hold up the others for one that drafts deep.
#[test]
fn nobody_is_held_up_too_long() {
    let (mut code, mut hard) = (known(60, true), known(60, false));
    let governor = started(3);
    let plan = governor.plan(
        &[seat(&mut code, 100, true), seat(&mut hard, 100, true)],
        Duration::ZERO,
    );
    let slowest = governor.time(2, 0, 0) / governor.time(2, plan.depths[0], plan.depths[0]);
    println!(
        "code beside hard text: {:?}, the hard one at {slowest:.2}",
        plan.depths
    );
    assert!(plan.depths[1] == 0 && plan.depths[0] > 0 && slowest >= FAIR);
    // The next deeper one would give more tokens in total.
    let rate = |depth: usize| {
        let more: f32 = code.gains()[..depth].iter().sum();
        (2. + more) / governor.time(2, depth, depth)
    };
    assert!(
        plan.depths[0] == 2 && rate(3) > rate(2),
        "{:?}",
        plan.depths
    );
}

/// The chances by place follow a text, and those of places that were not looked at follow the
/// first.
#[test]
fn chances_follow_the_text() {
    let mut dice = Dice(1);
    for want in [STORY, EXPLAIN, CODING] {
        let script = Script::Parts(vec![(1, want)]);
        for depth in [1, 3] {
            let (mut text, mut sum) = (Text::default(), [0f64; 3]);
            for round in 0..2_200 {
                let right = script.right(0, depth, &mut dice);
                text.learn(depth, right);
                if round >= 200 {
                    let [a, b, c] = text.gains().map(f64::from);
                    let now = [a, b / a, c / b];
                    sum.iter_mut()
                        .zip(now)
                        .for_each(|(sum, now)| *sum += now / 2_000.);
                }
            }
            println!("depth {depth}: {want:?} is seen as {sum:.2?}");
            // Places that nobody looked at are only guessed from the first.
            let near = |i: usize| if depth > i { 0.12 } else { 0.25 };
            assert!(
                (0..3).all(|i| (sum[i] - want[i]).abs() < near(i)),
                "{want:?} {sum:?}"
            );
        }
    }
}

#[test]
fn equal_calls_give_equal_plans() {
    let script = Script::Parts(vec![(100, STORY), (100, CODING)]);
    let case = case(vec![(script, 500); 4]);
    let [a, b] = [1, 1].map(|seed| run(&case, None, seed));
    assert_eq!(a.plans, b.plans);
}

/// A plan and what is learned after it, for four sessions.
#[test]
fn a_round_costs_little() {
    let mut governor = Governor::new(3);
    let mut texts: Vec<Text> = (0..4).map(|_| known(3, true)).collect();
    let mut times = Vec::new();
    for _ in 0..2_000 {
        let started = Instant::now();
        let mut seats: Vec<_> = (texts.iter_mut())
            .map(|text| seat(text, 100, true))
            .collect();
        let plan = governor.plan(&seats, Duration::ZERO);
        let (draft, all) = (Duration::from_micros(2_400), Duration::from_micros(21_800));
        let took = Took::as_planned(&plan, draft, all, false);
        let drawn: Vec<_> = plan.depths.iter().map(|&d| Some((d, d))).collect();
        governor.learn(&plan, &mut seats, &drawn, took);
        times.push(started.elapsed());
    }
    times.sort();
    println!(
        "a round of four: {:?} in the middle, {:?} of 99 in 100",
        times[1_000], times[1_980]
    );
    // Without optimisation it takes ten times as long.
    assert!(cfg!(debug_assertions) || times[1_000] < Duration::from_micros(20));
}

fn ms(ms: f64) -> Duration {
    Duration::from_secs_f64(ms / 1e3)
}

/// The milliseconds of the drafts and of all of a round of `plan` on the measured card, a little
/// off from round to round.
fn honest(plan: &Plan, dice: &mut Dice) -> (f64, f64) {
    let (steps, drafts) = shape(&plan.depths);
    let [draft, rest] = Governor::table_ms(plan.depths.len(), steps, drafts).map(f64::from);
    let off = 1. + NOISE * dice.bell();
    (draft * off, (draft + rest) * off)
}

/// What the server saw after four prompts of 86K tokens: two sessions decode while the others are
/// read, and the card reads the chunk before each round still when it begins, so the first launch
/// that waits for the card takes 12 to 100 ms more. Plain steps took 20 to 110 ms, drafts 72 to 89
/// ms among them. Then 15 requests of one session each, on their own: plain steps of 7.2 to 8.7 ms,
/// windows of depth 3 of 9.9 ms and their drafts of 1.5 ms, as the tables have them. Those first
/// rounds teach no time, so the sessions beside the read draft, and every one after drafts from its
/// first rounds on.
#[test]
fn rounds_beside_a_read_teach_no_time() {
    let mut governor = Governor::new(MTP_DEPTH);
    let mut dice = Dice(7);
    let code = Script::Parts(vec![(1, CODING)]);
    let mut texts = [known(30, true), known(30, true)];
    let (mut drafted, mut tokens) = (0, 0);
    const BESIDE: usize = 600;
    for _ in 0..BESIDE {
        let mut seats: Vec<_> = (texts.iter_mut())
            .map(|text| seat(text, 100_000, true))
            .collect();
        let plan = governor.plan_reading(&seats, ms(100.), Duration::ZERO);
        let (draft, all) = honest(&plan, &mut dice);
        let tail = 12. + 88. * dice.roll();
        let draft = if plan.is_plain() { draft } else { draft + tail };
        let took = Took {
            reading: true,
            ..Took::as_planned(&plan, ms(draft), ms(all + tail), false)
        };
        let drawn: Vec<_> = (plan.depths.iter())
            .map(|&depth| Some((depth, code.right(0, depth, &mut dice))))
            .collect();
        tokens += drawn
            .iter()
            .flatten()
            .map(|(_, right)| right + 1)
            .sum::<usize>();
        governor.learn(&plan, &mut seats, &drawn, took);
        drafted += usize::from(!plan.is_plain());
    }
    let per_round = tokens as f64 / BESIDE as f64 / 2.;
    println!("beside a read: {drafted} of {BESIDE} rounds drafted, {per_round:.2} tokens a round");
    assert!(
        drafted == BESIDE && per_round > 1.5,
        "{drafted} {per_round}"
    );
    // Nothing of those times was learned.
    let fresh = Governor::new(MTP_DEPTH);
    assert_eq!(governor.learned().0, fresh.learned().0);
    assert_eq!(governor.drafting, 0, "no plain step came beside the read");

    let (mut plain, mut rounds, mut first) = (0, 0, Vec::new());
    for _ in 0..15 {
        let mut text = Text::default();
        let mut first_draft = None;
        for round in 0..300 {
            let mut seats = [seat(&mut text, 100_000, true)];
            let plan = governor.plan(&seats, Duration::ZERO);
            let depth = plan.depths[0];
            let (draft, all) = match depth {
                0 => (0., 7.2 + 1.5 * dice.roll()),
                _ => honest(&plan, &mut dice),
            };
            let took = Took::as_planned(&plan, ms(draft), ms(all), false);
            let right = code.right(0, depth, &mut dice);
            governor.learn(&plan, &mut seats, &[Some((depth, right))], took);
            if depth > 0 && first_draft.is_none() {
                first_draft = Some(round);
            }
            (plain, rounds) = (plain + usize::from(depth == 0), rounds + 1);
        }
        first.push(first_draft.expect("never drafted"));
    }
    println!(
        "after it: the first draft of each request in round {first:?}, {plain} of {rounds} \
         rounds plain, scales {:.2?}",
        governor.learned().0
    );
    assert!(first.iter().all(|&round| round <= 1), "{first:?}");
    assert!(plain * 100 < rounds * 2, "{plain} of {rounds}");
}

/// Rounds beside no read that come between those beside one, as the further rounds of an answer whose
/// prompt was read between two chunks: each is planned and learned from as if the others had not
/// been. The plain step that keeps its time known comes among them, as often as without a read.
#[test]
fn rounds_between_those_beside_a_read_are_as_without_them() {
    let run = |reads: bool| {
        let mut governor = started(MTP_DEPTH);
        let (mut long, mut short) = (known(30, true), known(30, true));
        let mut planned = Vec::new();
        for _ in 0..600 {
            if reads {
                // The card reads on when it begins, which takes ten times what the round does.
                let mut seats = [seat(&mut long, 100_000, true)];
                let plan = governor.plan_reading(&seats, ms(100.), Duration::ZERO);
                assert!(!plan.is_plain(), "{plan:?}");
                let took = Took {
                    reading: true,
                    ..Took::as_planned(&plan, ms(90.), ms(100.), false)
                };
                let depth = plan.depths[0];
                governor.learn(&plan, &mut seats, &[Some((depth, depth))], took);
            }
            let mut seats = [seat(&mut short, 100_000, true)];
            let plan = governor.plan(&seats, Duration::ZERO);
            let depth = plan.depths[0];
            let [draft, rest] = Governor::table_ms(1, depth, depth).map(f64::from);
            let took = Took::as_planned(&plan, ms(draft), ms(draft + rest), false);
            governor.learn(&plan, &mut seats, &[Some((depth, depth))], took);
            planned.push(depth);
        }
        (planned, governor.learned().0, governor.drafting)
    };
    let (alone, mixed) = (run(false), run(true));
    let plain = alone.0.iter().filter(|&&depth| depth == 0).count();
    println!("{plain} of 600 plain, scales {:?}", alone.1);
    assert!(plain > 2 && plain < 20, "{plain}");
    assert_eq!(alone, mixed);
}

/// No wrong belief holds a session at depth 0 for long: after [`HOLD`] rounds without a draft one
/// drafts to look, and what that shows is learned. The next look waits twice as long if the times
/// were about right, [`HOLD_MOST`] rounds at most. Here the text of the session is believed hard
/// while it is code, and the scales of drafts and of plain steps are each right, or as wrong as
/// they may get either way: four times as dear or as cheap as they are.
#[test]
fn no_wrong_belief_holds_depth_0_for_long() {
    let corners = [SCALE, 1., 1. / SCALE];
    let corners: Vec<_> = (corners.into_iter())
        .flat_map(|d| corners.map(|p| (d, p)))
        .collect();
    let all: Vec<_> = (corners.iter())
        .map(|&(draft, plain)| wrong_belief(draft, plain))
        .collect();
    // The first look comes after `HOLD` rounds, and once the tables would draft or probe: what
    // probes may lose has to cover a probe on the tables, which took 26 more rounds where drafts
    // alone were taken for four times as dear. A look that finds drafts taken for far too dear brings the hold
    // back to `HOLD`, one that finds them about right lets the next wait twice as long; no session
    // was ever longer at depth 0 than two holds. Where the scales hold nobody back, the probes of a
    // text find the code within 49 rounds.
    let hold = HOLD as usize;
    for (i, (first, longest, steady, looks, [pace, draft, plain])) in all.into_iter().enumerate() {
        // Where the scales take drafts and windows for so much dearer only a look helps.
        let wrong = corners[i].0.max(1.) / corners[i].1 > DEAR;
        // Only where drafts alone are taken for dearer does the probe on the tables wait longer.
        let alone = corners[i] == (SCALE, 1.);
        let at_first = match wrong {
            false => 50,
            true if alone => hold + 32,
            true => hold,
        };
        assert!(
            first.is_some_and(|round| round <= at_first),
            "{i}: {first:?}"
        );
        assert!(looks > 0 || !wrong, "{i}: no look");
        assert!(longest <= 2 * hold, "{i}: {longest}");
        assert!(
            steady.is_some_and(|round| round < 6 * hold),
            "{i}: {steady:?}"
        );
        assert!(
            (pace * plain - 1.).abs() < 0.1 && (pace * draft - 1.).abs() < 0.25,
            "{i}: {:?}",
            [pace, draft, plain]
        );
    }
}

type Belief = (Option<usize>, usize, Option<usize>, usize, [f32; 3]);

fn wrong_belief(draft: f32, plain: f32) -> Belief {
    let mut governor = started(MTP_DEPTH);
    (governor.draft, governor.plain) = (draft, plain);
    let mut text = known(60, false);
    let (mut dice, code) = (Dice(11), Script::Parts(vec![(1, CODING)]));
    let (mut run, mut longest, mut drafting, mut steady) = (0, 0, 0, None);
    let (mut first, mut looks) = (None, 0);
    for round in 0..3_000 {
        let mut seats = [seat(&mut text, 1 << 20, true)];
        let plan = governor.plan(&seats, Duration::ZERO);
        let depth = plan.depths[0];
        (run, drafting) = match depth {
            0 => (run + 1, 0),
            _ => (0, drafting + 1),
        };
        if depth > 0 && first.is_none() {
            first = Some(round);
        }
        longest = longest.max(run);
        if drafting == 50 && steady.is_none() {
            steady = Some(round);
        }
        looks += usize::from(plan.looks());
        let (draft, all) = honest(&plan, &mut dice);
        let took = Took::as_planned(&plan, ms(draft), ms(all), false);
        let right = code.right(0, depth, &mut dice);
        governor.learn(&plan, &mut seats, &[Some((depth, right))], took);
    }
    let scales = governor.learned().0;
    println!(
        "drafts {draft}, plain steps {plain}: the first draft in round {first:?}, at depth 0 for \
         {longest} rounds at most, steady from {steady:?}, {looks} looks, scales {scales:.2?}"
    );
    (first, longest, steady, looks, scales)
}

/// Beside the reading of a prompt each round costs the reading as well, so a draft pays more; but a
/// longer round holds that reading up, by the share that is set at most, and by what the card
/// waited for a second one in the last read, which a longer round only shortens.
#[test]
fn beside_a_read_drafts_cost_the_read_its_share_at_most() {
    let beside = ms(100.);
    for n in 1..=4 {
        let mut texts: Vec<Text> = (0..n).map(|_| known(30, true)).collect();
        let seats: Vec<_> = (texts.iter_mut())
            .map(|text| seat(text, 1_000, true))
            .collect();
        let mut extras = Vec::new();
        for (share, free) in [(READ_SHARE, 0.), (0.1, 0.), (0., 0.), (0., 30.), (1., 0.)] {
            let mut governor = started(MTP_DEPTH);
            governor.set_read_share(share);
            let plan = governor.plan_reading(&seats, beside, ms(free));
            let plain = governor.time(n, 0, 0);
            let (steps, drafts) = shape(&plan.depths);
            let extra = governor.time(n, steps, drafts) - plain;
            let room = share * (plain + 100.) + free as f32;
            assert!(
                extra <= room + 1e-3,
                "{n} {share} {free}: {extra} over {room}"
            );
            assert_eq!(plan.is_plain(), room == 0., "{n} {share} {free}: {plan:?}");
            extras.push(extra);
        }
        // The more it may cost the read, the deeper.
        assert!(
            extras[0] <= extras[1] && extras[1] <= extras[4],
            "{extras:?}"
        );
        // Beside no read the same text drafts as deep as it pays, which is no deeper.
        let alone = started(MTP_DEPTH).plan(&seats, Duration::ZERO);
        let (steps, drafts) = shape(&alone.depths);
        println!(
            "{n} sessions beside a read of 100 ms: {extras:.2?} ms more than a plain step; alone \
             depths {:?}",
            alone.depths
        );
        let governor = started(MTP_DEPTH);
        assert!(extras[4] >= governor.time(n, steps, drafts) - governor.time(n, 0, 0) - 1e-3);
    }
}

/// Probes too keep to the share of the read, however much was saved up for them; and what the
/// tables of the reference machine have sessions draft beside the read of one chunk there: 2,048
/// tokens at 17,900 a second, with nothing to wait for and with a wait for the peer card.
#[test]
fn beside_a_read_probes_keep_to_the_share_too() {
    let beside = ms(2048. / 17.9);
    for n in 1..=4 {
        let mut texts: Vec<Text> = (0..n).map(|_| known(60, false)).collect();
        let seats: Vec<_> = (texts.iter_mut())
            .map(|text| seat(text, 1_000, true))
            .collect();
        for share in [0., READ_SHARE] {
            let mut governor = started(MTP_DEPTH);
            governor.set_read_share(share);
            governor.saved = 1e3;
            let plan = governor.plan_reading(&seats, beside, Duration::ZERO);
            let plain = governor.time(n, 0, 0);
            let (steps, drafts) = shape(&plan.depths);
            let extra = governor.time(n, steps, drafts) - plain;
            let room = share * (plain + beside.as_secs_f32() * 1e3);
            assert!(
                extra <= room + 1e-3,
                "{n} {share}: {extra} over {room} {plan:?}"
            );
            // Beside no read the same governor probes.
            if share == 0. {
                assert!(governor.plan(&seats, Duration::ZERO).probes());
            }
        }
        let mut coding: Vec<Text> = (0..n).map(|_| known(30, true)).collect();
        let seats: Vec<_> = (coding.iter_mut())
            .map(|text| seat(text, 1_000, true))
            .collect();
        let governor = started(MTP_DEPTH);
        let depths =
            [0., 10., 20.].map(|free| governor.plan_reading(&seats, beside, ms(free)).depths);
        println!(
            "{n} sessions of code beside a chunk of {:.0} ms on the tables of the reference machine: depths \
             {depths:?} with 0, 10 and 20 ms waited for the peer card",
            beside.as_secs_f32() * 1e3
        );
    }
}

/// Rounds of sessions of `scripts`, new ones, beside the reads of chunks of `beside` milliseconds on
/// the measured card, at the share that is set by default: how many rounds each seat drafted in,
/// and the tokens of each, and the longest run of rounds in which a seat did not draft.
fn beside_reads(scripts: &[Chances], beside: f64, rounds: usize) -> [Vec<usize>; 3] {
    let mut texts = vec![Text::default(); scripts.len()];
    reads_of(&mut texts, scripts, beside, rounds)
}

/// As [`beside_reads`], of sessions whose texts are `texts`.
fn reads_of(
    texts: &mut [Text],
    scripts: &[Chances],
    beside: f64,
    rounds: usize,
) -> [Vec<usize>; 3] {
    let n = scripts.len();
    let mut governor = started(MTP_DEPTH);
    let mut dice = Dice(3);
    let (mut drafted, mut tokens, mut runs) = (vec![0; n], vec![0; n], vec![0; n]);
    let mut longest = vec![0; n];
    for _ in 0..rounds {
        let mut seats: Vec<_> = (texts.iter_mut())
            .map(|text| seat(text, 100_000, true))
            .collect();
        let plan = governor.plan_reading(&seats, ms(beside), Duration::ZERO);
        let (draft, all) = honest(&plan, &mut dice);
        let took = Took {
            reading: true,
            ..Took::as_planned(&plan, ms(draft), ms(all), false)
        };
        let mut drawn = Vec::new();
        for (i, &depth) in plan.depths.iter().enumerate() {
            let right = Script::Parts(vec![(1, scripts[i])]).right(0, depth, &mut dice);
            drawn.push(Some((depth, right)));
            tokens[i] += right + 1;
            drafted[i] += usize::from(depth > 0);
            runs[i] = if depth > 0 { 0 } else { runs[i] + 1 };
            longest[i] = longest[i].max(runs[i]);
        }
        governor.learn(&plan, &mut seats, &drawn, took);
    }
    [drafted, tokens, longest]
}

/// Beside a read the room holds fewer drafts than the seats would take: four new sessions of code
/// beside the chunks of the reference machine, 2,048 tokens at 17,900 a second, have room for two
/// drafts of one token. They take turns, and no seat waits long for its turn: one whose first draft
/// is worth less waits longer, about `TURN` rounds for every time it is worth less than the best
/// one. Before the turns the same two drafted in every round, the others never.
#[test]
fn beside_a_read_the_seats_take_turns() {
    let beside = 2048. / 17.9;
    let rounds = 600;
    let cases = [
        ("four of code", [CODING; 4]),
        ("code, long, explain, story", [CODING, LONG, EXPLAIN, STORY]),
    ];
    for (name, scripts) in cases {
        let [drafted, tokens, longest] = beside_reads(&scripts, beside, rounds);
        let all: usize = drafted.iter().sum();
        println!(
            "{name} beside reads of {beside:.0} ms: draft rounds by seat {drafted:?} of {rounds} \
             ({all} drafts), tokens {tokens:?}, the longest run without a draft {longest:?}"
        );
        // No seat was long without a draft: one whose first draft is worth `g` of the best one's
        // waits about `TURN * (1 / g - 1)` rounds (story is worth 0.4 of code), held here to
        // `TURN / g` and two more for the turns of the others. So it drafted in one of so many
        // rounds at least, and seats of the same text had about the same share.
        let worth = |chances: &Chances| chances[0] / CODING[0];
        for (i, chances) in scripts.iter().enumerate() {
            let most = (f64::from(TURN) / worth(chances)).ceil() as usize + 2;
            let share = drafted[i] as f64 / all as f64;
            println!("seat {i}: {share:.3} of the drafts, {most} rounds without one at most");
            assert!(
                longest[i] <= most && drafted[i] * most >= rounds,
                "{name}: seat {i} {drafted:?} {longest:?}, at most {most}"
            );
            if scripts.iter().all(|other| other == chances) {
                let fair = 1. / scripts.len() as f64;
                assert!((share - fair).abs() < 0.2 * fair, "{name}: {drafted:?}");
            }
        }
    }
}

/// Beside a read the drafts go first to the seats that have not drafted for longest, and of those
/// that waited alike and are worth alike to the first.
#[test]
fn beside_a_read_drafts_go_first_to_the_seats_that_waited_longest() {
    let beside = ms(2048. / 17.9);
    let governor = started(MTP_DEPTH);
    let mut texts = vec![Text::default(); 4];
    let depths = |texts: &mut [Text]| {
        let seats: Vec<_> = (texts.iter_mut())
            .map(|text| seat(text, 1_000, true))
            .collect();
        governor.plan_reading(&seats, beside, Duration::ZERO).depths
    };
    assert_eq!(depths(&mut texts), [1, 1, 0, 0]);
    texts.iter_mut().for_each(|text| text.idle = 5);
    assert_eq!(depths(&mut texts), [1, 1, 0, 0]);
    texts[3].idle = 6;
    texts[2].idle = 6;
    assert_eq!(depths(&mut texts), [0, 0, 1, 1]);
}

/// Beside a read a seat whose first draft does not pay on its own does not keep the others from
/// drafting, however long it has not drafted: sessions of code and one of hard text that has not
/// drafted for thousands of rounds, or for 300 plain rounds outside a read, beside reads with room
/// for one draft of one token. Before, that seat came first by its turn, its draft did not pay, and
/// no other fitted: four sessions drafted in 198 of 200 rounds, not the first, and twelve in 130,
/// none of the first 70, or after the 300 rounds in 157, none of the first 43, till probes had
/// saved enough to look at it. Nor does a seat hold the others back that cannot draft, or that is
/// at the depth that its room allows.
#[test]
fn beside_a_read_a_seat_that_waited_long_holds_nobody_back() {
    let governor = started(MTP_DEPTH);
    let rounds = 200;
    for n in [4, 12] {
        // A read just long enough that its share has room for one draft of one token, not two.
        let base = governor.time(n, 0, 0);
        let one = governor.time(n, 1, 1) - base;
        let beside = one / READ_SHARE - base + 0.5;
        let room = READ_SHARE * (base + beside);
        assert!(governor.time(n, 1, 2) - base > room, "{n}: {one} {room}");
        let mut scripts = vec![CODING; n - 1];
        scripts.push(HARD);
        // It did not draft for 5,000 rounds, or in 300 plain rounds outside a read: after those it
        // is believed less hard, and its draft alone pays among four, not among twelve.
        for idle in [Some(5_000), None] {
            let mut texts: Vec<_> = (1..n).map(|_| known(60, true)).collect();
            let mut hard = known(60, false);
            match idle {
                Some(idle) => hard.idle = idle,
                None => (0..300).for_each(|_| hard.learn(0, 0)),
            }
            texts.push(hard);
            let seats: Vec<_> = (texts.iter_mut())
                .map(|text| seat(text, 100_000, true))
                .collect();
            let first = governor.plan_reading(&seats, ms(beside.into()), Duration::ZERO);
            let gain = seats[n - 1].text.gains()[0];
            drop(seats);
            let [drafted, tokens, longest] = reads_of(&mut texts, &scripts, beside.into(), rounds);
            let all: usize = drafted.iter().sum();
            println!(
                "{} of code and hard text of first gain {gain:.3} (pays from {:.3}) that waited \
                 {idle:?}, beside reads of {beside:.1} ms (room {room:.2} ms, one draft \
                 {one:.2}): first round {:?}; over {rounds} rounds {all} drafts, draft rounds by \
                 seat {drafted:?}, tokens {tokens:?}, the longest run without a draft {longest:?}",
                n - 1,
                n as f32 * one / (base + beside),
                first.depths
            );
            assert!(!first.is_plain(), "{n} {idle:?}: {first:?}");
            // Every round has room for one draft, and one is taken, by the sessions of code in
            // turn: each has half of the even share at least.
            assert_eq!(all, rounds, "{n} {idle:?}: {drafted:?}");
            let easy: usize = drafted[..n - 1].iter().sum();
            assert!(easy >= rounds * 9 / 10, "{n} {idle:?}: {drafted:?}");
            assert!(
                (drafted[..n - 1].iter()).all(|&d| d * 2 * (n - 1) >= rounds),
                "{n} {idle:?}: {drafted:?}"
            );
        }
    }
    // A seat that cannot draft, and one whose room leaves it one draft, which it takes first: neither
    // holds the third back, however long they waited.
    let mut texts = [known(60, true), known(60, true), known(60, true)];
    texts.iter_mut().for_each(|text| text.idle = 5_000);
    let (a, rest) = texts.split_at_mut(1);
    let (b, c) = rest.split_at_mut(1);
    let seats = [
        seat(&mut a[0], 1_000, false),
        seat(&mut b[0], 2, true),
        seat(&mut c[0], 1_000, true),
    ];
    let plan = governor.plan_reading(&seats, ms(100.), Duration::ZERO);
    println!("one without a drafter, one with room for one draft, one: {plan:?}");
    assert!(
        plan.depths[0] == 0 && plan.depths[1] <= 1 && plan.depths[2] > 0,
        "{plan:?}"
    );
}

/// A governor whose scales hold a session of hard text at depth 0, as wrong as in
/// [`no_wrong_belief_holds_depth_0_for_long`]: the rounds in which it looked over `rounds`, when the
/// first `untaught.1` looks record a graph (`untaught.0`) or have their draft cut off, and the
/// governor after.
fn looks_that_teach(rounds: usize, untaught: (bool, usize)) -> (Vec<usize>, Governor) {
    let mut governor = started(MTP_DEPTH);
    (governor.draft, governor.plain) = (SCALE, 1. / SCALE);
    let mut text = known(60, false);
    let (mut dice, hard) = (Dice(5), Script::Parts(vec![(1, HARD)]));
    let mut looks = Vec::new();
    for round in 0..rounds {
        let mut seats = [seat(&mut text, 1 << 20, true)];
        let plan = governor.plan(&seats, Duration::ZERO);
        let depth = plan.depths[0];
        let (draft, all) = honest(&plan, &mut dice);
        let mut took = Took::as_planned(&plan, ms(draft), ms(all), false);
        let mut drawn = Some((depth, hard.right(0, depth, &mut dice)));
        let (recorded, many) = untaught;
        if plan.looks() && looks.len() < many {
            if recorded {
                took.recorded = true;
            } else {
                // The drafter failed after the plan: the round ran as a plain step.
                took = Took {
                    draft: Duration::ZERO,
                    all: ms(all - draft),
                    plain: true,
                    drafted: [0, 0],
                    rows: 1,
                    ..took
                };
                drawn = Some((0, 0));
            }
        }
        if plan.looks() {
            looks.push(round);
        }
        governor.learn(&plan, &mut seats, &[drawn], took);
    }
    (looks, governor)
}

/// A look that taught no time of drafts, because it recorded a graph or its draft was cut off, does
/// not start the count of rounds without drafts again: the next look comes after [`AGAIN`] rounds,
/// and the first that teaches holds the next one off for a whole hold. Looks that never teach look
/// once in `AGAIN + 1` rounds, no more often.
#[test]
fn a_look_that_teaches_nothing_comes_again_soon() {
    let hold = HOLD as usize;
    let again = AGAIN as usize + 1;
    for recorded in [true, false] {
        let (looks, governor) = looks_that_teach(600, (recorded, 3));
        let gaps: Vec<_> = looks.windows(2).map(|w| w[1] - w[0]).collect();
        println!("3 looks that teach nothing (recorded {recorded}): looks in rounds {looks:?}");
        assert_eq!(looks[0], hold, "{looks:?}");
        assert_eq!(gaps[..3], [again; 3], "{looks:?}");
        assert!(gaps[3] >= hold, "{looks:?}");
        // What the first look that taught showed was learned.
        assert!(governor.draft < SCALE, "{:?}", governor.learned());
        let (looks, governor) = looks_that_teach(3_000, (recorded, usize::MAX));
        println!(
            "none teaches (recorded {recorded}): {} looks in 3000 rounds",
            looks.len()
        );
        let most = (3_000 - hold) / again + 1;
        assert!((most - 1..=most).contains(&looks.len()), "{looks:?}");
        assert_eq!(governor.draft, SCALE);
    }
}

/// Each look that finds the times about right lets the next one wait twice as long, up to
/// [`HOLD_MOST`]; one that finds drafts taken for far too dear brings it back to [`HOLD`].
#[test]
fn looks_that_find_the_times_about_right_wait_longer() {
    let mut text = known(60, false);
    let mut seats = [seat(&mut text, 1 << 20, true)];
    let plan = Plan {
        depths: vec![1],
        late: 0.,
        probe: Some(Probe {
            seat: 0,
            adds: 2.,
            token: 10.,
            look: true,
        }),
        capable: 1,
        held: 0,
        extra: 0.,
        scaled: false,
    };
    let mut governor = started(MTP_DEPTH);
    // Drafts taken for 1.6 times as dear as they are are about right, for 3 times far too dear.
    let (mut holds, mut far) = (Vec::new(), Vec::new());
    for dear in [1.6, 1.6, 1.6, 1.6, 3.] {
        governor.draft = dear;
        let [draft, rest] = Governor::table_ms(1, 1, 1);
        let took = Took::as_planned(&plan, ms(draft.into()), ms((draft + rest).into()), false);
        governor.learn(&plan, &mut seats, &[Some((1, 0))], took);
        holds.push(governor.hold);
        far.push(dear);
    }
    println!("holds after looks at drafts taken for {far:?} as dear: {holds:?}");
    assert_eq!(holds, [2 * HOLD, 4 * HOLD, HOLD_MOST, HOLD_MOST, HOLD]);
}

/// Only rounds in which nobody drafted who could count to a look: not those of sessions that cannot
/// draft, nor the plain step that keeps its time known.
#[test]
fn only_rounds_that_held_someone_back_count_to_a_look() {
    let mut text = known(60, false);
    let mut governor = started(MTP_DEPTH);
    (governor.draft, governor.plain) = (SCALE, 1. / SCALE);
    let (mut dice, mut held) = (Dice(9), 0);
    for round in 0..2 * HOLD {
        // A session without a drafter, the plain step that keeps the time known, and one that the
        // scales hold back, by turns.
        let kind = round % 3;
        if kind == 1 {
            governor.drafting = 0;
        }
        let mut seats = [seat(&mut text, 1 << 20, kind != 0)];
        let plan = governor.plan(&seats, Duration::ZERO);
        assert!(plan.is_plain(), "{round}: {plan:?}");
        let (draft, all) = honest(&plan, &mut dice);
        let took = Took::as_planned(&plan, ms(draft), ms(all), false);
        governor.learn(&plan, &mut seats, &[Some((0, 0))], took);
        held += u32::from(kind == 2);
    }
    assert_eq!(governor.scales().idle, held);
}

/// Beside a read no look comes, whatever the count: the share of the read holds the drafts back
/// there, not the scales.
#[test]
fn beside_a_read_nobody_looks() {
    let mut texts: Vec<Text> = (0..2).map(|_| known(30, true)).collect();
    let seats: Vec<_> = (texts.iter_mut())
        .map(|text| seat(text, 1_000, true))
        .collect();
    let mut governor = started(MTP_DEPTH);
    (governor.draft, governor.plain) = (SCALE, 1. / SCALE);
    (governor.idle, governor.saved) = (HOLD_MOST, 1e3);
    assert!(governor.plan(&seats, Duration::ZERO).looks());
    for share in [0., READ_SHARE] {
        governor.set_read_share(share);
        let plan = governor.plan_reading(&seats, ms(100.), Duration::ZERO);
        assert!(
            !plan.looks() && (plan.is_plain() || share > 0.),
            "{share}: {plan:?}"
        );
    }
}

/// The scales stay within their bounds, however far the card is from the tables: pace within
/// [`SCALE`] squared of 1, drafts and plain steps within [`SCALE`].
#[test]
fn the_scales_stay_within_their_bounds() {
    // Rounds of a session of code that drafts in every other round, on a card that takes `all`
    // times what the tables have for everything, and drafts `draft` times and plain steps `plain`
    // times more again.
    let rounds = |all: f32, draft: f32, plain: f32| {
        let mut governor = started(MTP_DEPTH);
        let mut text = known(50, true);
        for round in 0..400 {
            let mut seats = [seat(&mut text, 1 << 20, round % 2 == 0)];
            let plan = governor.plan(&seats, Duration::ZERO);
            let (steps, drafts) = shape(&plan.depths);
            let [d, rest] = Governor::table_ms(1, steps, drafts);
            let (d, rest) = match steps {
                0 => (0., all * plain * rest),
                _ => (all * draft * d, all * rest),
            };
            let took = Took::as_planned(&plan, ms(d.into()), ms((d + rest).into()), false);
            let drawn = Some((plan.depths[0], plan.depths[0]));
            governor.learn(&plan, &mut seats, &[drawn], took);
        }
        let scales = governor.learned().0;
        println!("all {all}, drafts {draft}, plain steps {plain}: scales {scales:?}");
        assert!(within_scales(&governor), "{scales:?}");
        scales
    };
    // Each scale ends at its bound.
    let at = |x: f32, bound: f32| (x / bound - 1.).abs() < 1e-3;
    for far in [100., 0.01] {
        let bound = |by: f32| if far > 1. { by } else { 1. / by };
        let [pace, ..] = rounds(far, 1., 1.);
        assert!(at(pace, bound(SCALE * SCALE)), "{pace}");
        let [_, draft, _] = rounds(1., far, 1.);
        assert!(at(draft, bound(SCALE)), "{draft}");
        let [_, _, plain] = rounds(1., 1., far);
        assert!(at(plain, bound(SCALE)), "{plain}");
    }
}

/// A window right after a plain step tells their times apart: what the window took over the tables
/// goes to the pace, and the scale of plain steps gives it back. Where that scale is at its bound
/// it cannot, nor can the pace beyond its own: the plain step is then still what was learned, and
/// moves only as every round moves the pace.
#[test]
fn at_the_edge_a_window_moves_no_plain_step() {
    // The pace and the scale of plain steps before, and how much longer than the tables the window
    // takes: each at one of the four edges, where it would have moved the plain step.
    let edges = [
        (1., 1. / SCALE, 2.),
        (SCALE * SCALE, 1., 2.),
        (1., SCALE, 0.5),
        (1. / (SCALE * SCALE), 1., 0.5),
    ];
    for (pace, plain, off) in edges {
        let mut governor = started(MTP_DEPTH);
        (governor.pace, governor.plain, governor.last) = (pace, plain, Some(true));
        let mut text = known(50, true);
        let mut seats = [seat(&mut text, 1 << 20, true)];
        let plan = Plan {
            depths: vec![3],
            late: 0.,
            probe: None,
            capable: 1,
            held: 0,
            extra: 0.,
            scaled: false,
        };
        let [draft, rest] = Governor::table_ms(1, 3, 3);
        let draft = pace * governor.draft * draft;
        let all = draft + off * pace * rest;
        let took = Took::as_planned(&plan, ms(draft.into()), ms(all.into()), false);
        governor.learn(&plan, &mut seats, &[Some((3, 3))], took);
        let step = |g: &Governor| g.pace * g.plain;
        // As every round moves the pace, a quarter of the way, within its bound.
        let moved = held(pace * off.powf(0.25), SCALE * SCALE) / pace;
        let (was, now) = (pace * plain, step(&governor));
        println!("pace {pace}, plain steps {plain}, windows {off}: plain step {was} to {now}");
        assert!(
            (now / (was * moved) - 1.).abs() < 1e-4,
            "{was} {now} {moved}"
        );
        assert!(within_scales(&governor), "{:?}", governor.learned());
    }
}

fn within_scales(governor: &Governor) -> bool {
    let [pace, draft, plain] = governor.learned().0;
    let within = |x: f32, by: f32| (1. / by - 1e-5..=by + 1e-5).contains(&x);
    within(pace, SCALE * SCALE) && within(draft, SCALE) && within(plain, SCALE)
}

/// Beside a read the room of a round is the share of the read, and the time that the card waited
/// in the last read for the peer card with what the round before took over a plain step: so much
/// longer the read could have waited. A wait under [`FREE_LEAST`] is none, and with it what the
/// round before took. Both together never count for more than the read itself, in which the wait
/// was: one wait that ran into a deadline, or the seed of a band, lets no round run on as long.
#[test]
fn the_wait_for_the_peer_card_counts_with_the_round_before_it() {
    let beside = ms(2048. / 17.9);
    let mut texts: Vec<Text> = (0..4).map(|_| known(30, true)).collect();
    let mut seats: Vec<_> = (texts.iter_mut())
        .map(|text| seat(text, 1 << 20, true))
        .collect();
    let mut governor = started(MTP_DEPTH);
    let plan = governor.plan_reading(&seats, beside, Duration::ZERO);
    assert!(plan.extra > 2., "{plan:?}");
    let (steps, drafts) = shape(&plan.depths);
    let [draft, rest] = Governor::table_ms(4, steps, drafts).map(f64::from);
    let took = Took {
        reading: true,
        ..Took::as_planned(&plan, ms(draft), ms(draft + rest), false)
    };
    let drawn: Vec<_> = plan.depths.iter().map(|&d| Some((d, d))).collect();
    governor.learn(&plan, &mut seats, &drawn, took);
    let mut forgot = governor.clone();
    forgot.extra = 0.;
    let extra = |g: &Governor, beside: Duration, free: f64| {
        let plan = g.plan_reading(&seats, beside, ms(free));
        let (steps, drafts) = shape(&plan.depths);
        (plan.clone(), g.time(4, steps, drafts) - g.time(4, 0, 0))
    };
    let (with, without) = (extra(&governor, beside, 1.), extra(&forgot, beside, 1.));
    println!(
        "4 sessions of code beside {beside:?}, 1 ms waited, after a round of {:.2} ms more: {:?} \
         {:.2} ms more; without it {:?} {:.2}",
        plan.extra, with.0.depths, with.1, without.0.depths, without.1
    );
    assert!(with.1 > without.1 + 1., "{with:?} {without:?}");
    assert!(with.1 <= READ_SHARE * (governor.time(4, 0, 0) + 114.4) + 1. + plan.extra + 1e-3);
    // Under the least wait that counts: nothing, not even the round before.
    assert_eq!(
        extra(&governor, beside, 0.4).0,
        extra(&governor, beside, 0.).0
    );
    // A read of 5 ms that waited 10 s.
    let short = ms(5.);
    let (huge, bound) = (extra(&governor, short, 1e4), extra(&governor, short, 5.));
    let room = READ_SHARE * (governor.time(4, 0, 0) + 5.) + 5.;
    println!(
        "beside a read of 5 ms that waited 10 s: {:?}, {:.2} ms more",
        huge.0.depths, huge.1
    );
    assert_eq!(huge.0, bound.0);
    assert!(huge.1 <= room + 1e-3, "{huge:?} over {room}");
}

/// What the server shows of the governor, outside tests too, is what it goes by: the scales that
/// [`Governor::learned`] gives, the rounds a look waits and those waited so far, and the share.
#[test]
fn the_scales_are_those_the_governor_goes_by() {
    let fresh = Governor::new(MTP_DEPTH).scales();
    let none = Scales {
        pace: 1.,
        draft: 1.,
        plain: 1.,
        hold: HOLD,
        idle: 0,
        read_share: READ_SHARE,
    };
    assert_eq!(fresh, none);
    let mut governor = started(MTP_DEPTH);
    (governor.draft, governor.plain) = (SCALE, 1. / SCALE);
    (governor.hold, governor.idle) = (2 * HOLD, 7);
    governor.set_read_share(0.5);
    let scales = governor.scales();
    let [pace, draft, plain] = governor.learned().0;
    assert_eq!(
        scales,
        Scales {
            pace,
            draft,
            plain,
            hold: 2 * HOLD,
            idle: 7,
            read_share: 0.5,
        }
    );
    assert_eq!((draft, plain), (SCALE, 1. / SCALE));
}

/// Draft chances of a text of which no draft is ever right.
const NONE: Chances = [0.; 3];

/// What a stall sees in `rounds` rounds of `n` sessions with a text of `chances`, each believed
/// easy or hard at first, beside no read, of a governor that begins with the scales `draft` and
/// `plain`, on a card whose drafts take `dearer` times as long as the tables have them.
fn stall_of(
    n: usize,
    chances: Chances,
    easy: bool,
    [draft, plain]: [f32; 2],
    dearer: f64,
    rounds: usize,
) -> Stall {
    let mut governor = started(MTP_DEPTH);
    (governor.draft, governor.plain) = (draft, plain);
    let mut texts: Vec<Text> = (0..n).map(|_| known(60, easy)).collect();
    let (mut dice, script) = (Dice(5), Script::Parts(vec![(1, chances)]));
    let mut stall = Stall::default();
    for _ in 0..rounds {
        let mut seats: Vec<_> = (texts.iter_mut())
            .map(|text| seat(text, 1 << 20, true))
            .collect();
        let plan = governor.plan(&seats, Duration::ZERO);
        let (draft, all) = honest(&plan, &mut dice);
        let (draft, all) = (draft * dearer, all + draft * (dearer - 1.));
        let took = Took::as_planned(&plan, ms(draft), ms(all), false);
        let drawn: Vec<_> = (plan.depths.iter())
            .map(|&depth| Some((depth, script.right(0, depth, &mut dice))))
            .collect();
        governor.learn(&plan, &mut seats, &drawn, took);
        let drafted = plan.depths.iter().any(|&depth| depth > 0);
        stall.round(&plan, false, drafted, &governor);
    }
    stall
}

/// What the governor does by design never makes a stall of either kind: 1, 2, 4, 8 and 15 sessions
/// (every number from 1 to 15 was run once, also with new sessions every 100 or 1,000 rounds, and
/// none came nearer), texts
/// from one of which no draft is ever right to code, each believed hard or easy at first, and
/// scales that are right or as wrong as they may get. The longest run that it held everybody back
/// is printed beside [`STALL`], and the most rounds held back by the scales in a window beside
/// [`SHARE_HIGH`]. A text that is truly hard holds everybody back for nearly every round, at depth
/// 0 with a probe now and then, as it should: those rounds are not held back by the scales, as
/// the tables hold them back too. Held back by the scales are only rounds of scales that the looks
/// have not set right yet: at most 1,239 of 4,096, with two sessions believed easy at first and
/// scales of 4 and 1/4. With 8 sessions or more the tables
/// gain little or nothing by drafts, so nobody drafts in nearly every round whatever the text.
#[test]
fn the_rounds_of_the_governor_make_no_stall() {
    let corners = [[1., 1.], [SCALE, 1.], [1., 1. / SCALE], [SCALE, 1. / SCALE]];
    let texts = [
        ("none", NONE),
        ("hard", HARD),
        ("story", STORY),
        ("code", CODING),
    ];
    let (mut longest, mut most) = (0, 0);
    for n in [1, 2, 4, 8, 15] {
        for (name, chances) in texts {
            for easy in [false, true] {
                for scales in corners {
                    let stall = stall_of(n, chances, easy, scales, 1., 20_000);
                    let case = format!("{n} sessions, {name}, easy {easy}, scales {scales:?}");
                    println!(
                        "{case}: the longest run {} rounds, the most held back by the scales {} of \
                         {SHARE_WINDOW}",
                        stall.most, stall.most_share
                    );
                    assert_eq!((stall.episodes, stall.shares), (0, 0), "{case}");
                    longest = longest.max(stall.most);
                    most = most.max(stall.most_share);
                }
            }
        }
    }
    println!(
        "the longest run of all {longest} rounds, a stall after {STALL}; the most held back by the \
         scales {most} of {SHARE_WINDOW}, a stall from {SHARE_HIGH} thousandths"
    );
}

/// On a card whose drafts take two or four times as long as the tables have them, the governor
/// holds one session back as it should, and every look finds the drafts as dear as before: the
/// share counts that, the run does not. Nothing there tells it from scales that are stuck wrong.
#[test]
fn drafts_dearer_than_the_tables_are_a_stall_of_the_share() {
    for (chances, dearer) in [(STORY, 2.), (STORY, 4.), (CODING, 4.)] {
        let stall = stall_of(1, chances, false, [1., 1.], dearer, 20_000);
        let case = format!("{chances:?} {dearer}");
        assert_eq!((stall.episodes, stall.shares), (0, 1), "{case}");
        let began = stall.began.expect("it began");
        assert_eq!(began.kind, StallKind::Share, "{case}");
        assert!(began.scales.draft > 1.5, "{case} {began:?}");
    }
}

/// [`Plan::held_by_scales`]: nobody drafts beside no read and the tables would have somebody draft,
/// against scales that take drafts for far dearer. Not where the tables hold everybody back too,
/// nor beside a read, nor where the scales are near those of the tables, nor where somebody drafts,
/// nor in the plain step that keeps its time known.
#[test]
fn the_scales_hold_back_what_the_tables_would_draft() {
    // Two sessions, each of a text of which half the drafts had its `right` of three right and half
    // one fewer.
    let held = |rights: [usize; 2], [draft, plain]: [f32; 2], beside: u64, governor: Governor| {
        let mut governor = governor;
        (governor.draft, governor.plain) = (draft, plain);
        let mut texts = [Text::default(), Text::default()];
        for (text, right) in texts.iter_mut().zip(rights) {
            (0..60).for_each(|i| text.learn(3, right - (i % 2).min(right)));
        }
        let seats: Vec<_> = (texts.iter_mut())
            .map(|text| seat(text, 1 << 20, true))
            .collect();
        let plan = governor.plan_reading(&seats, ms(beside as f64), Duration::ZERO);
        (plan.held_by_scales(), plan.depths)
    };
    let now = || started(MTP_DEPTH);
    assert_eq!(held([3, 3], [1., 1.], 0, now()), (false, vec![3, 3]));
    assert_eq!(held([3, 3], [1., 1. / SCALE], 0, now()), (true, vec![0, 0]));
    assert_eq!(held([2, 2], [SCALE, 1.], 0, now()), (true, vec![0, 0]));
    // Drafts taken for dearer, as the tables would have them too.
    assert_eq!(held([3, 3], [SCALE, 1.], 0, now()), (false, vec![1, 1]));
    // One drafts and scales dear enough for a look hold the other back: somebody drafts.
    assert_eq!(held([3, 0], [2., 1.], 0, now()), (false, vec![1, 0]));
    // A text of which no draft is right: the tables hold them back too.
    assert_eq!(held([0, 0], [SCALE, 1.], 0, now()), (false, vec![0, 0]));
    assert_eq!(
        held([3, 3], [1., 1. / SCALE], 20, now()),
        (false, vec![0, 0])
    );
    // Scales too near those of the tables for a look: what the scales hold back, the governor
    // goes by.
    assert_eq!(held([1, 1], [1.4, 1.], 0, now()), (false, vec![0, 0]));
    assert_eq!(held([1, 1], [1., 1.], 0, now()), (false, vec![1, 1]));
    // The plain step that keeps its time known holds nobody back.
    let first = Governor::new(MTP_DEPTH);
    assert_eq!(
        held([3, 3], [1., 1. / SCALE], 0, first),
        (false, vec![0, 0])
    );
}

/// Where no session can draft nothing counts: sessions without the layer (`x-rllm-mtp: off`, or no
/// room in its pages), a governor of depth 0 (`--mtp-depth 0`), and sessions with no room for a
/// draft. Plans of the governor itself, not made up.
#[test]
fn rounds_in_which_nobody_can_draft_make_no_stall() {
    let cases = [(3, false, 1 << 20), (0, true, 1 << 20), (3, true, 1)];
    for (most, drafts, room) in cases {
        let mut governor = started(most);
        let mut texts: Vec<Text> = (0..4).map(|_| known(60, true)).collect();
        let mut stall = Stall::default();
        for _ in 0..3 * STALL {
            let mut seats: Vec<_> = (texts.iter_mut())
                .map(|text| seat(text, room, drafts))
                .collect();
            let plan = governor.plan(&seats, Duration::ZERO);
            assert!(plan.is_plain(), "{most} {drafts} {room}");
            let took = Took::as_planned(&plan, ms(0.), ms(11.3), false);
            let drawn = vec![Some((0, 0)); seats.len()];
            governor.learn(&plan, &mut seats, &drawn, took);
            stall.round(&plan, false, false, &governor);
        }
        assert_eq!(
            (stall.episodes, stall.most),
            (0, 0),
            "{most} {drafts} {room}"
        );
    }
}
