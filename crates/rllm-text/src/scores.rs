//! What a request may ask about one row of logits beside the draw itself: penalties for tokens that
//! came before, and the log probabilities of the tokens.
//!
//! The formulas and their order are those of vLLM `3c944dca` (2026-12-03) and of the nightly
//! `5abeebdb`, `vllm/v1/worker/gpu/sample`: `penalties.py`, `logprob.py` and `sampler.py`. There
//! the mask of a grammar goes into the logits first. The log probabilities are of those logits
//! (`raw_logprobs`, the default), so before the penalties, the temperature and the filters. Then
//! come the penalties, the forced end of the reasoning, the temperature, `min_p`, `top_k` and
//! `top_p`.
//!
//! A row is as the model leaves it, in bf16, which has 65,536 values at most: they are counted
//! rather than added one by one.
//!
//! Follows code of vLLM, Apache-2.0: see `THIRD_PARTY_NOTICES.md`.
use crate::{Result, fail, mask::TokenMask};

/// The most candidates per token, as `max_logprobs` of vLLM has it by default.
pub const MOST_TOP: usize = 20;

/// What a request takes off the logits of tokens that came before.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Penalty {
    /// Off every token that the answer has, once.
    pub presence: f32,
    /// Off every token that the answer has, for each time.
    pub frequency: f32,
    /// Divides positive logits and multiplies the others, of the tokens of the prompt and of the
    /// answer.
    pub repetition: f32,
}

impl Penalty {
    pub const NONE: Self = Self {
        presence: 0.,
        frequency: 0.,
        repetition: 1.,
    };

    pub fn is_none(&self) -> bool {
        *self == Self::NONE
    }
}

/// The penalties of one answer and the tokens they are for.
#[derive(Debug, Clone)]
pub struct Penalties {
    penalty: Penalty,
    /// How often the answer has each token.
    counts: Vec<u32>,
    /// Whether a token is in `seen`.
    known: TokenMask,
    /// The tokens that came, each once. Those of the prompt only where they count.
    seen: Vec<u32>,
}

/// Far beyond what any model gives, and still finite after a division by the least temperature.
const FARTHEST: f32 = 1e30;

impl Penalties {
    /// `vocab`: all tokens of the model, of which `prompt` holds none beyond.
    pub fn new(penalty: Penalty, prompt: &[u32], vocab: usize) -> Self {
        let mut out = Self {
            penalty,
            counts: vec![0; vocab],
            known: TokenMask::none(vocab),
            seen: Vec::new(),
        };
        // The other two count the answer alone.
        if penalty.repetition != 1. {
            prompt.iter().for_each(|&id| out.meet(id));
        }
        out
    }

    fn meet(&mut self, id: u32) {
        if (id as usize) < self.counts.len() && !self.known.allows(id) {
            self.known.allow(id);
            self.seen.push(id);
        }
    }

    /// The answer has one token more.
    pub fn drawn(&mut self, id: u32) {
        self.meet(id);
        if let Some(count) = self.counts.get_mut(id as usize) {
            *count = count.saturating_add(1);
        }
    }

    /// Changes the logits of a whole row, in single precision as vLLM does.
    pub fn apply(&self, logits: &mut [f32]) {
        let Penalty {
            presence,
            frequency,
            repetition,
        } = self.penalty;
        for &id in &self.seen {
            let count = self.counts[id as usize];
            let x = &mut logits[id as usize];
            if repetition != 1. {
                *x *= if *x > 0. { 1. / repetition } else { repetition };
            }
            *x -= frequency * count as f32;
            *x -= presence * f32::from(count > 0);
            // vLLM takes any positive repetition penalty, also one that leaves nothing finite.
            *x = match x.is_nan() {
                true => 0.,
                false => x.clamp(-FARTHEST, FARTHEST),
            };
        }
    }
}

/// The log probability of a token that was drawn, and those of the likeliest tokens there.
#[derive(Debug, Clone, PartialEq)]
pub struct Scores {
    pub id: u32,
    pub logprob: f32,
    /// The likeliest first, of equal ones the lowest ID. Without the tokens that could not come.
    pub top: Vec<(u32, f32)>,
}

/// A place for each bf16 value, in the order of the values. Both zeros have one.
fn place(bits: u16) -> usize {
    usize::from(match bits & 0x8000 {
        0 => bits | 0x8000,
        _ if bits == 0x8000 => bits,
        _ => !bits,
    })
}
fn value(place: usize) -> f32 {
    let bits = match place as u16 {
        p if p & 0x8000 != 0 => p & 0x7fff,
        p => !p,
    };
    f32::from_bits(u32::from(bits) << 16)
}

impl Scores {
    /// Of `id` after a row of logits in bf16. Only the tokens of `allowed` count, all of them
    /// without it. `top`: how many of the likeliest.
    pub fn of(row: &[u16], allowed: Option<&TokenMask>, id: u32, top: usize) -> Result<Self> {
        let may = |id: u32| allowed.is_none_or(|a| a.allows(id));
        let mut counts = vec![0u32; 1 << 16];
        match allowed {
            None => row.iter().for_each(|&x| counts[place(x)] += 1),
            Some(allowed) => allowed
                .ids()
                .take_while(|&id| (id as usize) < row.len())
                .for_each(|id| counts[place(row[id as usize])] += 1),
        }
        let used = || (0..counts.len()).rev().filter(|&p| counts[p] > 0);
        let Some(best) = used().next().map(value) else {
            return fail("no token may come");
        };
        let least = used().next_back().map(value);
        if !best.is_finite() || !least.is_some_and(f32::is_finite) {
            return fail("logits are empty or not finite");
        }
        let sum: f64 = used()
            .map(|p| f64::from(counts[p]) * f64::from(value(p) - best).exp())
            .sum();
        let logprob = |x: f32| (f64::from(x) - f64::from(best) - sum.ln()) as f32;
        let float = |id: u32| f32::from_bits(u32::from(row[id as usize]) << 16);
        if id as usize >= row.len() {
            return fail(format!("token {id} has no logit"));
        }
        let mut found = Vec::new();
        if top > 0 {
            let mut left = top;
            let last = used().find(|&p| {
                left = left.saturating_sub(counts[p] as usize);
                left == 0
            });
            // Fewer than `top` in all: every one of them.
            let last = last.unwrap_or(0);
            let ids = (0u32..).zip(row).filter(|&(_, &x)| place(x) >= last);
            found = ids.map(|(id, _)| id).filter(|&id| may(id)).collect();
            found.sort_by(|&a, &b| {
                (float(b).partial_cmp(&float(a)))
                    .expect("no NaN")
                    .then(a.cmp(&b))
            });
            found.truncate(top);
        }
        Ok(Self {
            id,
            // A token that was forced may be one that the mask leaves out.
            logprob: match may(id) {
                true => logprob(float(id)),
                false => f32::NEG_INFINITY,
            },
            top: (found.into_iter())
                .map(|id| (id, logprob(float(id))))
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampler::Random;

    fn bf16(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }
    fn float(x: u16) -> f32 {
        f32::from_bits(u32::from(x) << 16)
    }
    /// Rows as models give them, with ties, and some that are all alike or far apart.
    fn rows() -> Vec<Vec<u16>> {
        let mut random = Random::new(7);
        let mut row = |scale: f64, n: usize| -> Vec<u16> {
            (0..n)
                .map(|_| bf16(((random.unit() - 0.6) * scale) as f32))
                .collect()
        };
        vec![
            row(40., 5000),
            row(0.01, 5000),
            row(4e4, 300),
            row(1e30, 300),
            vec![bf16(1.5); 64],
            vec![bf16(-0.), bf16(0.), bf16(3.)],
            vec![bf16(-7.)],
        ]
    }

    #[test]
    fn places_follow_the_values() {
        let all: Vec<u16> = (0..=u16::MAX).collect();
        for &x in &all {
            assert!(value(place(x)) == float(x) || float(x).is_nan());
        }
        let mut finite: Vec<u16> = all.into_iter().filter(|&x| float(x).is_finite()).collect();
        finite.sort_by_key(|&x| place(x));
        assert!(finite.windows(2).all(|w| float(w[0]) <= float(w[1])));
    }

    /// Against the plain definition: a log softmax over the tokens that may come, sorted whole.
    #[test]
    fn scores_are_those_of_a_log_softmax() {
        let mut random = Random::new(3);
        let mut checked = 0;
        for row in rows() {
            let n = row.len();
            let mut some = TokenMask::none(n);
            (0..n as u32)
                .filter(|id| id % 3 != 1)
                .for_each(|id| some.allow(id));
            let mut one = TokenMask::none(n);
            one.allow(n as u32 / 2);
            for allowed in [None, Some(&some), Some(&one)] {
                let mut all: Vec<(u32, f64)> = (0u32..)
                    .zip(row.iter().map(|&x| f64::from(float(x))))
                    .filter(|&(id, _)| allowed.is_none_or(|a| a.allows(id)))
                    .collect();
                all.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
                let best = all[0].1;
                let sum: f64 = all.iter().map(|x| (x.1 - best).exp()).sum();
                let right = |x: f64| x - best - sum.ln();
                for top in [0, 1, 5, 20] {
                    let (id, x) = all[(random.unit() * all.len() as f64) as usize];
                    let got = Scores::of(&row, allowed, id, top).unwrap();
                    let near = |a: f32, b: f64| (f64::from(a) - b).abs() <= 1e-6 * b.abs().max(1.);
                    assert!(near(got.logprob, right(x)), "{got:?}, not {}", right(x));
                    let ids: Vec<u32> = got.top.iter().map(|t| t.0).collect();
                    let wanted: Vec<u32> = all.iter().take(top).map(|t| t.0).collect();
                    assert_eq!(ids, wanted);
                    for (got, wanted) in got.top.iter().zip(&all) {
                        assert!(near(got.1, right(wanted.1)));
                    }
                    checked += 1;
                }
            }
        }
        assert_eq!(checked, 7 * 3 * 4);
    }

    #[test]
    fn scores_of_what_is_no_row_are_errors_and_of_a_token_that_may_not_come_are_none() {
        let row = [bf16(1.), bf16(2.)];
        assert!(Scores::of(&[], None, 0, 1).is_err());
        assert!(Scores::of(&row, None, 2, 1).is_err());
        assert!(Scores::of(&row, Some(&TokenMask::none(2)), 0, 1).is_err());
        for bad in [f32::NAN, -f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(Scores::of(&[bf16(1.), bf16(bad)], None, 0, 1).is_err());
        }
        let mut one = TokenMask::none(2);
        one.allow(0);
        let forced = Scores::of(&row, Some(&one), 1, 5).unwrap();
        assert_eq!(
            (forced.logprob, forced.top),
            (f32::NEG_INFINITY, vec![(0, 0.)])
        );
    }

    /// The kernel of vLLM written out for one token at a time (`_penalties_kernel`).
    fn slow(p: Penalty, prompt: &[u32], answer: &[u32], id: u32, mut logit: f32) -> f32 {
        let count = answer.iter().filter(|&&t| t == id).count();
        let (in_answer, in_prompt) = (count > 0, prompt.contains(&id));
        if p.repetition != 1. {
            let scale = if in_prompt || in_answer {
                p.repetition
            } else {
                1.
            };
            logit *= if logit > 0. { 1. / scale } else { scale };
        }
        logit -= p.frequency * count as f32;
        logit -= p.presence * if in_answer { 1. } else { 0. };
        logit
    }

    #[test]
    fn penalties_are_those_of_a_slow_count() {
        const N: usize = 400;
        let mut random = Random::new(11);
        let mut any = |n: usize| (random.unit() * n as f64) as u32;
        let mut checked = 0;
        for (presence, frequency, repetition) in [
            (0.5, 0., 1.),
            (0., 0.3, 1.),
            (0., 0., 1.3),
            (0., 0., 0.7),
            (-2., -2., 1.),
            (2., 2., 5.),
            (0.1, -0.2, 1.05),
            (0., 0., 1.),
        ] {
            let p = Penalty {
                presence,
                frequency,
                repetition,
            };
            let prompt: Vec<u32> = (0..150).map(|_| any(N / 2)).collect();
            let row: Vec<f32> = (0..N).map(|_| any(4000) as f32 / 100. - 25.).collect();
            let mut penalties = Penalties::new(p, &prompt, N);
            let mut answer = Vec::new();
            for step in 0..120 {
                let mut got = row.clone();
                penalties.apply(&mut got);
                if step % 10 == 0 {
                    for id in 0..N as u32 {
                        let wanted = slow(p, &prompt, &answer, id, row[id as usize]);
                        assert_eq!(got[id as usize].to_bits(), wanted.to_bits(), "{p:?} {id}");
                        checked += 1;
                    }
                }
                let id = any(N);
                penalties.drawn(id);
                answer.push(id);
            }
        }
        assert_eq!(checked, 8 * 12 * N);
    }

    #[test]
    fn hostile_penalties_leave_logits_that_can_be_drawn_from() {
        for repetition in [f32::MIN_POSITIVE, 1e-45, f32::MAX, 1e30] {
            let penalty = Penalty {
                presence: -2.,
                frequency: 2.,
                repetition,
            };
            let mut penalties = Penalties::new(penalty, &[0, 1, 2], 4);
            penalties.drawn(1);
            // A token beyond the vocabulary changes nothing.
            penalties.drawn(99);
            let mut row = [30., -30., 0., 5.];
            penalties.apply(&mut row);
            assert!(row.iter().all(|x| x.is_finite()), "{row:?}");
            assert_eq!(row[3], 5.);
            let sampling = crate::sampler::Sampling {
                temperature: 0.01,
                ..Default::default()
            };
            sampling.draw(&row, &mut Random::new(1)).unwrap();
        }
    }

    #[test]
    #[ignore = "measures"]
    fn measure_scores_and_penalties() {
        const N: usize = 248_320;
        let mut random = Random::new(5);
        let row: Vec<u16> = (0..N)
            .map(|_| bf16((random.unit() * 24. - 18.) as f32))
            .collect();
        let penalty = Penalty {
            presence: 0.5,
            frequency: 0.1,
            repetition: 1.1,
        };
        let prompt: Vec<u32> = (0..100_000)
            .map(|_| (random.unit() * N as f64) as u32)
            .collect();
        let begun = std::time::Instant::now();
        let penalties = Penalties::new(penalty, &prompt, N);
        println!(
            "PENALTIES new_ms={:.3}",
            begun.elapsed().as_secs_f64() * 1e3
        );
        let time = |name: &str, work: &mut dyn FnMut()| {
            let mut all: Vec<f64> = (0..40)
                .map(|_| {
                    let begun = std::time::Instant::now();
                    work();
                    begun.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            all.sort_by(f64::total_cmp);
            println!(
                "SCORES {name} median_ms={:.3} most_ms={:.3}",
                all[20], all[39]
            );
        };
        time("logprobs only", &mut || {
            std::hint::black_box(Scores::of(&row, None, 5, 0).unwrap());
        });
        time("logprobs top 20", &mut || {
            std::hint::black_box(Scores::of(&row, None, 5, 20).unwrap());
        });
        let sampling = crate::sampler::Sampling::default();
        time("penalties and the draw", &mut || {
            let mut row: Vec<f32> = row.iter().map(|&x| float(x)).collect();
            penalties.apply(&mut row);
            std::hint::black_box(sampling.draw(&row, &mut Random::new(1)).unwrap());
        });
    }
}
