//! Picks the next token from logits, with the filters in the order vLLM applies them:
//! temperature, `min_p`, `top_k`, `top_p`. Transformers applies `min_p` last, so its `top_p` sees
//! another total and can keep other tokens. rllm replaces the vLLM service and follows it.
use crate::{Result, fail, mask::TokenMask};

#[derive(Debug, Clone, PartialEq)]
pub struct Sampling {
    /// 0 always takes the best token and ignores the filters.
    pub temperature: f32,
    /// 0 keeps every token.
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
}

impl Default for Sampling {
    /// What the service on port 8082 uses when a request names nothing.
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.05,
        }
    }
}

impl Sampling {
    pub const GREEDY: Self = Self {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
    };

    pub fn check(&self) -> Result<()> {
        if !(self.temperature.is_finite() && self.temperature >= 0.0) {
            return fail(format!(
                "temperature must be at least 0, got {}",
                self.temperature
            ));
        }
        if !(self.top_p > 0.0 && self.top_p <= 1.0) {
            return fail(format!("top_p must be in (0, 1], got {}", self.top_p));
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return fail(format!("min_p must be in [0, 1], got {}", self.min_p));
        }
        Ok(())
    }

    /// The tokens that can be drawn and their probabilities, best first, equal logits by ID.
    pub fn candidates(&self, logits: &[f32]) -> Result<Vec<(u32, f64)>> {
        self.check()?;
        if logits.is_empty() || logits.iter().any(|x| !x.is_finite()) {
            return fail("logits are empty or not finite");
        }
        let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if self.temperature == 0.0 {
            let id = logits.iter().position(|&x| x == best).unwrap_or_default();
            return Ok(vec![(id as u32, 1.0)]);
        }
        // vLLM raises anything below 0.01 to it. Much smaller values overflow the division.
        let temperature = self.temperature.max(0.01);
        let best = best / temperature;
        let floor = best + self.min_p.ln();
        let kept: Vec<(u32, f32)> = (0u32..)
            .zip(logits.iter().map(|x| x / temperature))
            .filter(|&(_, x)| self.min_p == 0.0 || x >= floor)
            .collect();
        self.candidates_from_scaled(best, kept)
    }

    /// Finish `top_k`, `top_p`, and normalization from `(id, logit / temperature)` pairs already filtered by `min_p`.
    pub fn candidates_from_scaled(
        &self,
        best_scaled: f32,
        mut kept: Vec<(u32, f32)>,
    ) -> Result<Vec<(u32, f64)>> {
        self.check()?;
        if kept.is_empty() || !best_scaled.is_finite() {
            return fail("candidates are empty or not finite");
        }
        let order = |a: &(u32, f32), b: &(u32, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if self.top_k > 0 && self.top_k < kept.len() {
            kept.select_nth_unstable_by(self.top_k - 1, order);
            kept.truncate(self.top_k);
        }
        kept.sort_unstable_by(order);
        let weights = kept
            .iter()
            .map(|&(id, x)| (id, f64::from(x - best_scaled).exp()));
        let mut kept: Vec<(u32, f64)> = weights.collect();
        let total: f64 = kept.iter().map(|k| k.1).sum();
        if self.top_p < 1.0 {
            // A token stays while the ones before it hold less than top_p of the total.
            let mut before = 0.0;
            let stop = kept.iter().position(|k| {
                let done = before >= f64::from(self.top_p) * total;
                before += k.1;
                done
            });
            kept.truncate(stop.unwrap_or(kept.len()));
        }
        let total: f64 = kept.iter().map(|k| k.1).sum();
        kept.iter_mut().for_each(|k| k.1 /= total);
        Ok(kept)
    }

    pub fn draw_from_scaled_candidates(
        &self,
        best_scaled: f32,
        kept: Vec<(u32, f32)>,
        random: &mut Random,
    ) -> Result<u32> {
        let kept = self.candidates_from_scaled(best_scaled, kept)?;
        Ok(draw_from_probs(&kept, random))
    }

    /// [`Self::draw`] where only the tokens of `allowed` may come: as if the others were not there
    /// at all, before any filter. Fails for the logits that [`Self::draw`] fails for.
    pub fn draw_allowed(
        &self,
        logits: &[f32],
        allowed: &TokenMask,
        random: &mut Random,
    ) -> Result<u32> {
        if logits.iter().any(|x| !x.is_finite()) {
            return fail("logits are empty or not finite");
        }
        let kept: Vec<(u32, f32)> = (0u32..)
            .zip(logits.iter().copied())
            .filter(|&(id, _)| allowed.allows(id))
            .collect();
        let values: Vec<f32> = kept.iter().map(|k| k.1).collect();
        // The order of the tokens stays, and with it which of several alike comes first.
        let at = self.draw(&values, random)?;
        Ok(kept[at as usize].0)
    }

    pub fn draw(&self, logits: &[f32], random: &mut Random) -> Result<u32> {
        let kept = self.candidates(logits)?;
        Ok(draw_from_probs(&kept, random))
    }
}

fn draw_from_probs(kept: &[(u32, f64)], random: &mut Random) -> u32 {
    let mut at = random.unit();
    for &(id, p) in kept {
        if at < p {
            return id;
        }
        at -= p;
    }
    // Rounding can leave a sliver past the last token.
    kept[kept.len() - 1].0
}

/// SplitMix64. The same seed always gives the same draws, on every machine.
#[derive(Debug, Clone)]
pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids(sampling: &Sampling, logits: &[f32]) -> Vec<u32> {
        let kept = sampling.candidates(logits).unwrap();
        assert!((kept.iter().map(|k| k.1).sum::<f64>() - 1.0).abs() < 1e-12);
        kept.iter().map(|k| k.0).collect()
    }

    #[test]
    fn min_p_runs_before_top_p() {
        // 0.5, 0.3, 0.1 and ten of 0.01. min_p 0.15 removes the tail first, so top_p 0.85 of
        // the remaining 0.9 is reached after two tokens. On the full total it would take three.
        let mut p = vec![0.5f32, 0.3, 0.1];
        p.extend([0.01; 10]);
        let logits: Vec<f32> = p.iter().map(|p| p.ln()).collect();
        let mut s = Sampling {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.85,
            min_p: 0.15,
        };
        assert_eq!(ids(&s, &logits), [0, 1]);
        s.min_p = 0.0;
        assert_eq!(ids(&s, &logits), [0, 1, 2]);
        s.top_p = 1.0;
        assert_eq!(ids(&s, &logits).len(), 13);
        s.top_k = 1;
        assert_eq!(ids(&s, &logits), [0]);
    }

    #[test]
    fn a_tiny_temperature_is_raised_as_vllm_does() {
        let s = Sampling {
            temperature: 1e-39,
            ..Sampling::default()
        };
        assert_eq!(ids(&s, &[1.0, 23.0, 2.0]), [1]);
        let same = Sampling {
            temperature: 0.01,
            ..s
        };
        let close = [1.0, 1.001];
        assert_eq!(
            s.candidates(&close).unwrap(),
            same.candidates(&close).unwrap()
        );
    }

    #[test]
    fn greedy_takes_the_lowest_id_of_a_tie() {
        assert_eq!(ids(&Sampling::GREEDY, &[1.0, 3.0, 3.0]), [1]);
    }

    #[test]
    fn bad_settings_and_logits_are_errors() {
        let ok = Sampling::default();
        for bad in [
            Sampling {
                temperature: -1.0,
                ..ok
            },
            Sampling {
                temperature: f32::NAN,
                ..ok
            },
            Sampling { top_p: 0.0, ..ok },
            Sampling { top_p: 1.1, ..ok },
            Sampling { min_p: -0.1, ..ok },
            Sampling {
                min_p: f32::NAN,
                ..ok
            },
        ] {
            assert!(bad.candidates(&[1.0]).is_err(), "{bad:?}");
        }
        assert!(ok.candidates(&[]).is_err());
        assert!(ok.candidates(&[1.0, f32::NAN]).is_err());
    }

    #[test]
    fn tokens_that_may_not_come_are_as_if_not_there() {
        let mut allowed = TokenMask::none(5);
        [1, 3, 4].into_iter().for_each(|id| allowed.allow(id));
        // The best token may not come. Of the others min-p keeps those near the best of them.
        let logits = [9.0f32, 2.0, 8.0, 2.0, -3.0];
        let s = Sampling::default();
        let drawn: Vec<u32> = (0..200)
            .map(|seed| {
                s.draw_allowed(&logits, &allowed, &mut Random::new(seed))
                    .unwrap()
            })
            .collect();
        assert!(drawn.contains(&1) && drawn.contains(&3) && !drawn.contains(&4));
        let mut random = Random::new(0);
        let greedy = Sampling::GREEDY.draw_allowed(&logits, &allowed, &mut random);
        assert_eq!(greedy.unwrap(), 1);
        let none = TokenMask::none(5);
        assert!(s.draw_allowed(&logits, &none, &mut random).is_err());
        let broken = [1.0, f32::NAN, 1.0, 1.0, 1.0];
        allowed.forbid(1);
        assert!(s.draw_allowed(&broken, &allowed, &mut random).is_err());
    }

    #[test]
    fn a_hundred_thousand_draws_follow_the_distribution() {
        let p = [0.4f64, 0.25, 0.2, 0.1, 0.05];
        let logits: Vec<f32> = p.iter().map(|p| p.ln() as f32).collect();
        let s = Sampling {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        };
        let n = 100_000;
        let draw = |seed| -> Vec<u32> {
            let mut random = Random::new(seed);
            (0..n)
                .map(|_| s.draw(&logits, &mut random).unwrap())
                .collect()
        };
        let drawn = draw(7);
        assert_eq!(drawn, draw(7));
        assert_ne!(drawn, draw(8));
        let chi: f64 = p
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let seen = drawn.iter().filter(|&&d| d as usize == i).count() as f64;
                (seen - p * n as f64).powi(2) / (p * n as f64)
            })
            .sum();
        // The 99.9% point of chi-squared with four degrees of freedom.
        assert!(chi < 18.47, "{chi}");
    }
}
