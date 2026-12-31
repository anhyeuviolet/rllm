//! What a request asks of the logits before each draw.
//!
//! The engine asks the [`Guide`] of a request before every draw and gives the model what it says,
//! a [`Steer`], with the session. A session without one draws as before this module: the same
//! kernels, the same recorded graphs. One with a steer takes the logits that the same step left,
//! changes a copy of its own row, and draws from that with the kernels of
//! [`TextOps::sample_row`]. So the rows beside it never see it.
//!
//! What else changes logits or looks at them goes here: a field of [`Steer`], and what
//! [`SteerOps::draw`] does with it, in the order that vLLM has.
use crate::{Result, RuntimeError, first_token::TextOps, workspace};
use cudarc::driver::{CudaFunction, CudaStream, CudaView, LaunchConfig, PushKernelArg};
use rllm_checkpoint::fp8::bf16_to_f32;
use rllm_text::{
    mask::TokenMask,
    sampler::{Random, Sampling},
    scores::{Penalties, Scores},
};
use std::{cell::RefCell, collections::VecDeque, rc::Rc, sync::Arc};

/// What the next draw of a session has to heed. The default: nothing.
#[derive(Debug, Clone, Default)]
pub struct Steer {
    /// Only these tokens may be drawn. The filters of the sampling see no other.
    pub allowed: Option<Arc<TokenMask>>,
    /// What tokens that came before lose. Shared with the guide, which counts them.
    pub penalties: Option<Rc<RefCell<Penalties>>>,
    /// This token and no other, also where `allowed` leaves it out.
    pub force: Option<u32>,
    pub scores: Option<Wanted>,
    /// A token of these is drawn as any other, but the second is what the answer goes on with: so
    /// an answer that would end here does not. The scores are those of the token that was drawn.
    pub instead: Option<(Arc<[u32]>, u32)>,
}

impl Steer {
    /// Only the tokens of `mask`, and nothing else.
    pub fn allowing(mask: Arc<TokenMask>) -> Self {
        Self {
            allowed: Some(mask),
            ..Self::default()
        }
    }

    /// Whether the draw is one without any of this.
    pub fn is_none(&self) -> bool {
        self.allowed.is_none() && self.instead.is_none() && !self.on_host()
    }

    /// What the answer goes on with once `id` is drawn: `id`, but for [`Self::instead`].
    pub fn taken(&self, id: u32) -> u32 {
        match &self.instead {
            Some((these, other)) if these.contains(&id) => *other,
            _ => id,
        }
    }

    /// Whether it takes the logits on the host.
    fn on_host(&self) -> bool {
        self.penalties.is_some() || self.force.is_some() || self.scores.is_some()
    }

    /// The token after a row of logits where the host draws it: a forced one, or one with
    /// penalties. None where the draw is as without them.
    pub fn token(
        &self,
        row: &[u16],
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<Option<u32>> {
        if let Some(id) = self.force {
            // Whatever the logits are, and without a random number.
            return match (id as usize) < row.len() {
                true => Ok(Some(id)),
                false => Err(RuntimeError::Invalid(format!("no token {id} to force"))),
            };
        }
        let Some(penalties) = &self.penalties else {
            return Ok(None);
        };
        let mut row: Vec<f32> = row.iter().map(|&v| bf16_to_f32(v)).collect();
        // Before the penalties, which leave nothing that is not finite.
        if row.iter().any(|x| !x.is_finite()) {
            let why = "logits are empty or not finite";
            return Err(RuntimeError::Invalid(why.into()));
        }
        penalties.borrow().apply(&mut row);
        let drawn = match &self.allowed {
            Some(allowed) => sampling.draw_allowed(&row, allowed, random),
            None => sampling.draw(&row, random),
        };
        drawn.map(Some).map_err(invalid)
    }

    /// Leaves the scores of the token that was drawn, if they are wanted. They are those of the
    /// logits before penalties and a forced token, as in vLLM.
    pub fn score(&self, row: &[u16], id: u32) -> Result<()> {
        if let Some(wanted) = &self.scores {
            let scores = Scores::of(row, self.allowed.as_deref(), id, wanted.top);
            (wanted.to.borrow_mut()).push_back(scores.map_err(invalid)?);
        }
        Ok(())
    }
}

/// The log probabilities that a request asks for: of the drawn token and of the `top` likeliest.
#[derive(Debug, Clone, Default)]
pub struct Wanted {
    pub top: usize,
    /// Where those of each draw go, in the order of the tokens.
    pub to: Rc<RefCell<VecDeque<Scores>>>,
}

fn invalid(e: rllm_text::Error) -> RuntimeError {
    RuntimeError::Invalid(e.0)
}

/// The work that all guides together may take in one step of the engine, which everybody waits for:
/// about 25 ms where the masks of a schema are made to take long, far less for others.
pub const WORK: usize = rllm_text::constrain::MAX_WORK;

/// Follows the answer of one request. Runs on the thread of the engine, so it must not take long.
pub trait Guide {
    /// For the next draw. `work`: what it may take of [`WORK`]; it takes off what it took.
    fn steer(&mut self, work: &mut usize) -> Result<Steer>;
    /// How many tokens may be drawn in one step after the last [`Self::steer`], at least one. More
    /// than one only after a steer that asks for nothing, and only as many as it holds for.
    fn room(&self) -> usize {
        1
    }
    /// Whether the answer keeps its drafts: only where every draw is as without a guide, but for
    /// those of a step with room for one token. The law that accepts drafts knows no steer.
    fn keeps_drafts(&self) -> bool {
        false
    }
    /// A token that ends every step it comes in, always the same: what may come after it depends on
    /// it. [`Self::room`] says how many tokens may come if it does not.
    fn cut(&self) -> Option<u32> {
        None
    }
    /// Whether the next [`Self::steer`] takes any `work`. One that takes none leaves its share to
    /// the others.
    fn works(&self) -> bool {
        true
    }
    /// The token that was drawn, or the one that was taken [`instead`](Steer::instead). Not called
    /// for the one that ends the answer.
    fn drawn(&mut self, id: u32) -> Result<()>;
}

/// Ends the reasoning of an answer after so many tokens, as `thinking_token_budget` of vLLM does
/// (`vllm/v1/worker/gpu/sample/thinking_budget.py`, 3c944dca): the tokens after the last `<think>`
/// count, those of the prompt too, and once there are as many as may be, the next one is
/// `</think>`. It changes nothing before that, so an answer with nothing but this keeps its drafts:
/// [`Self::room`] keeps every step within the limit, as `max_tokens` does. While nothing counts,
/// a step only has to stop at the `<think>` that begins to ([`Self::cut`]).
#[derive(Debug, Clone)]
pub struct ThinkingLimit {
    most: usize,
    /// `<think>` and `</think>`.
    marks: (u32, u32),
    /// The tokens since the last `<think>`. None: it does not reason.
    count: Option<usize>,
}

impl ThinkingLimit {
    /// `marks`: `<think>` and `</think>`.
    pub fn new(most: usize, marks: (u32, u32), prompt: &[u32]) -> Self {
        let last = prompt
            .iter()
            .rposition(|&id| id == marks.0 || id == marks.1);
        let count = last.filter(|&at| prompt[at] == marks.0);
        Self {
            most,
            marks,
            count: count.map(|at| prompt.len() - at - 1),
        }
    }

    /// The token that has to come next, if one has to.
    pub fn forced(&self) -> Option<u32> {
        let full = self.count.is_some_and(|n| n >= self.most);
        full.then_some(self.marks.1)
    }

    /// How many tokens may come before one can be forced, at least one, in a step that ends at
    /// [`Self::cut`].
    pub fn room(&self) -> usize {
        match self.count {
            Some(n) => self.most.saturating_sub(n).max(1),
            None => usize::MAX,
        }
    }

    /// The token after which a step may not go on: `<think>`.
    pub fn cut(&self) -> u32 {
        self.marks.0
    }

    pub fn drawn(&mut self, id: u32) {
        self.count = match id {
            id if id == self.marks.0 => Some(0),
            id if id == self.marks.1 => None,
            _ => self.count.map(|n| n + 1),
        };
    }
}

/// The kernel of its own module, so that the code of the others stays what it is.
pub(crate) struct SteerOps {
    stream: Arc<CudaStream>,
    keep_allowed: CudaFunction,
}

impl SteerOps {
    pub fn new(stream: Arc<CudaStream>) -> Result<Self> {
        let ctx = stream.context();
        let info = rllm_cuda::GpuDeviceInfo::probe(ctx, ctx.ordinal())?;
        let ptx =
            rllm_cuda::compile_cuda_source(include_str!("steer.cu"), info.compute_capability)?;
        Ok(Self {
            keep_allowed: ctx.load_module(ptx)?.load_function("keep_allowed")?,
            stream,
        })
    }

    /// Draws a token after one row of logits as `steer` says.
    pub fn draw(
        &self,
        text: &TextOps,
        logits: CudaView<'_, u16>,
        steer: &Steer,
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<u32> {
        if let Some(allowed) = &steer.allowed
            && (allowed.tokens() != logits.len() || allowed.is_empty())
        {
            return Err(RuntimeError::Invalid(format!(
                "{allowed:?} is no mask of {} tokens",
                logits.len()
            )));
        }
        if !steer.on_host() {
            let allowed = steer.allowed.as_deref();
            let id = self.draw_masked(text, logits, allowed, sampling, random)?;
            return Ok(steer.taken(id));
        }
        // Read once for all that needs it, and small beside a step: half a megabyte.
        let row = self.stream.clone_dtoh(&logits)?;
        let id = match steer.token(&row, sampling, random)? {
            Some(id) => id,
            None => self.draw_masked(text, logits, steer.allowed.as_deref(), sampling, random)?,
        };
        steer.score(&row, id)?;
        Ok(steer.taken(id))
    }

    /// Draws from the tokens of `allowed`, or as without a steer.
    fn draw_masked(
        &self,
        text: &TextOps,
        logits: CudaView<'_, u16>,
        allowed: Option<&TokenMask>,
        sampling: &Sampling,
        random: &mut Random,
    ) -> Result<u32> {
        let Some(allowed) = allowed else {
            return text.sample_row(logits, sampling, random);
        };
        // The kernels take the tokens that pass min-p. Without it, or so hot that even the lowest
        // value passes, the host draws, from the allowed tokens alone.
        const HOTTEST: f32 = 1000.;
        let on_card =
            sampling.temperature == 0. || sampling.min_p > 0. && sampling.temperature <= HOTTEST;
        if !on_card {
            let row = self.stream.clone_dtoh(&logits)?;
            let row: Vec<f32> = row.iter().map(|&v| bf16_to_f32(v)).collect();
            return sampling
                .draw_allowed(&row, allowed, random)
                .map_err(invalid);
        }
        let vocab = crate::first_token::dim(logits.len())?;
        let bits = workspace::upload(&self.stream, allowed.words())?;
        let mut kept = workspace::uninit::<u16>(&self.stream, logits.len())?;
        let mut launch = self.stream.launch_builder(&self.keep_allowed);
        launch.arg(&logits).arg(&bits).arg(kept.write()).arg(&vocab);
        // SAFETY: writes `vocab` values and reads as many, and as many bits: the mask is one of so
        // many tokens, in whole words.
        unsafe {
            launch.launch(LaunchConfig {
                grid_dim: (128, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })?;
        }
        let id = text.sample_row(kept.slice(..), sampling, random)?;
        match allowed.allows(id) {
            true => Ok(id),
            false => Err(RuntimeError::Invalid(format!(
                "drew token {id}, which may not come"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::CudaContext;
    use rllm_checkpoint::fp8::f32_to_bf16_rne;

    /// The kernel of vLLM for one row (`_thinking_budget_kernel`), over the whole text each time.
    fn slow_force(most: usize, (start, end): (u32, u32), text: &[u32]) -> Option<u32> {
        let last = |mark: u32| {
            text.iter()
                .rposition(|&id| id == mark)
                .map_or(-1, |i| i as i64)
        };
        let (last_start, last_end) = (last(start), last(end));
        if last_start < 0 || last_start <= last_end {
            return None;
        }
        let reasoning = text.len() - (last_start as usize + 1);
        (reasoning >= most).then_some(end)
    }

    #[test]
    fn a_token_that_is_not_to_come_is_drawn_and_another_is_taken() {
        let steer = Steer {
            instead: Some((Arc::new([7, 9]), 3)),
            ..Steer::default()
        };
        // Such a draw is no draw as without a steer.
        assert!(!steer.is_none() && Steer::default().is_none());
        assert_eq!([7, 8, 9, 3].map(|id| steer.taken(id)), [3, 8, 3, 3]);
        assert_eq!(Steer::default().taken(7), 7);
    }

    #[test]
    fn a_limit_forces_the_end_where_vllm_does_and_its_room_never_passes_it() {
        const MARKS: (u32, u32) = (0, 1);
        let mut random = Random::new(9);
        let mut any = |n: usize| (random.unit() * n as f64) as usize;
        let mut forced = 0;
        for case in 0..3000 {
            // Few other tokens, so that the marks come often, also side by side and in the prompt.
            let mut text: Vec<u32> = (0..any(12)).map(|_| any(8) as u32).collect();
            let most = any(9);
            let mut limit = ThinkingLimit::new(most, MARKS, &text);
            for _ in 0..40 {
                let wanted = slow_force(most, MARKS, &text);
                assert_eq!(limit.forced(), wanted, "{case}: {most} {text:?}");
                let room = limit.room();
                if let Some(id) = wanted {
                    assert_eq!(room, 1);
                    text.push(id);
                    limit.drawn(id);
                    forced += 1;
                    continue;
                }
                // A step of up to `room` tokens, whatever they are, that ends at `cut`: after none
                // but the last may one have to be forced.
                for i in 0..1 + any(room.min(5)) {
                    let within = slow_force(most, MARKS, &text);
                    assert_eq!(within, None, "{case}: {most} token {i} of {room} {text:?}");
                    let id = any(8) as u32;
                    text.push(id);
                    limit.drawn(id);
                    if id == limit.cut() {
                        break;
                    }
                }
            }
        }
        assert!(forced > 1000, "{forced}");
        // Nothing overflows.
        let mut endless = ThinkingLimit::new(usize::MAX, MARKS, &[5]);
        assert_eq!((endless.room(), endless.forced()), (usize::MAX, None));
        endless.drawn(0);
        assert_eq!((endless.room(), endless.forced()), (usize::MAX, None));
    }

    fn bits(x: f32) -> u16 {
        f32_to_bf16_rne(x)
    }

    /// The order of vLLM: mask, scores, penalties, forced token, then the filters.
    #[test]
    fn the_host_draws_in_the_order_of_vllm() {
        use rllm_text::scores::Penalty;
        let row: Vec<u16> = [4., 9., 7., 6.].map(bits).to_vec();
        let mut mask = TokenMask::none(4);
        [0, 2, 3].into_iter().for_each(|id| mask.allow(id));
        let penalty = Penalty {
            presence: 2.,
            frequency: 0.,
            repetition: 1.,
        };
        let mut penalties = Penalties::new(penalty, &[3], 4);
        penalties.drawn(2);
        let wanted = Wanted {
            top: 2,
            ..Wanted::default()
        };
        let mut steer = Steer {
            allowed: Some(Arc::new(mask)),
            penalties: Some(Rc::new(RefCell::new(penalties))),
            force: None,
            scores: Some(wanted.clone()),
            instead: None,
        };
        let mut random = Random::new(1);
        // 1 may not come, and 2 lost its lead over 3.
        let id = steer.token(&row, &Sampling::GREEDY, &mut random).unwrap();
        assert_eq!(id, Some(3));
        steer.score(&row, 3).unwrap();
        // Of the logits with the mask and without the penalties.
        let sum = (7f64.exp() + 6f64.exp() + 4f64.exp()).ln();
        let near = |a: f32, b: f64| assert!((f64::from(a) - b).abs() < 1e-6, "{a} {b}");
        let scores = wanted.to.borrow_mut().pop_front().unwrap();
        near(scores.logprob, 6. - sum);
        assert_eq!(scores.top.iter().map(|t| t.0).collect::<Vec<_>>(), [2, 3]);
        near(scores.top[0].1, 7. - sum);
        // Forced, whatever the mask says, and without a random number.
        steer.force = Some(1);
        let before = format!("{random:?}");
        let id = steer.token(&row, &Sampling::default(), &mut random);
        assert_eq!((id.unwrap(), format!("{random:?}")), (Some(1), before));
        steer.force = Some(4);
        assert!(steer.token(&row, &Sampling::GREEDY, &mut random).is_err());
        // With none of it, the draw is left to the card.
        let none = Steer::default();
        assert!(
            none.is_none()
                && none
                    .token(&row, &Sampling::GREEDY, &mut random)
                    .unwrap()
                    .is_none()
        );
        let broken = [bits(1.), f32::INFINITY.to_bits() as u16 | 0x7f80];
        steer = Steer {
            penalties: steer.penalties,
            ..Steer::default()
        };
        assert!(
            steer
                .token(&broken, &Sampling::GREEDY, &mut random)
                .is_err()
        );
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_a_steered_draw_is_that_of_the_allowed_tokens_alone() -> Result<()> {
        const N: usize = 248_320;
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let (text, ops) = (
            TextOps::new(stream.clone())?,
            SteerOps::new(stream.clone())?,
        );
        // A peaked row, a flat one where many pass min-p, one with ties, one with low values only.
        let mut x = 1u64;
        let mut noise = |scale: f32| -> f32 {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((x >> 40) as f32 / (1u32 << 23) as f32 - 1.) * scale
        };
        let rows: [Vec<u16>; 4] = [
            (0..N).map(|_| f32_to_bf16_rne(noise(12.))).collect(),
            (0..N).map(|_| f32_to_bf16_rne(noise(0.5))).collect(),
            (0..N).map(|i| f32_to_bf16_rne((i % 5) as f32)).collect(),
            (0..N)
                .map(|_| f32_to_bf16_rne(-1e30 + noise(1e29)))
                .collect(),
        ];
        let mask = |allows: &dyn Fn(u32) -> bool| {
            let mut mask = TokenMask::none(N);
            (0..N as u32)
                .filter(|&id| allows(id))
                .for_each(|id| mask.allow(id));
            Arc::new(mask)
        };
        let masks = [
            mask(&|id| id == 248_319),
            mask(&|id| id % 1000 == 7),
            mask(&|id| id % 3 == 1),
            mask(&|id| id >= 100),
            mask(&|_| true),
        ];
        let plain = Sampling::default();
        let samplings = [
            plain.clone(),
            Sampling::GREEDY,
            Sampling {
                min_p: 0.,
                ..plain.clone()
            },
            Sampling {
                min_p: 0.,
                top_k: 0,
                top_p: 1.,
                ..plain.clone()
            },
            Sampling {
                temperature: 0.01,
                ..plain.clone()
            },
            Sampling {
                temperature: 1e30,
                min_p: 1e-30,
                ..plain
            },
        ];
        let mut drawn = 0;
        for row in &rows {
            let card = stream.clone_htod(row)?;
            let host: Vec<f32> = row.iter().map(|&v| bf16_to_f32(v)).collect();
            for allowed in &masks {
                let steer = Steer {
                    allowed: Some(allowed.clone()),
                    ..Steer::default()
                };
                for sampling in &samplings {
                    for seed in 0..4 {
                        let (mut a, mut b) = (Random::new(seed), Random::new(seed));
                        let got = ops.draw(&text, card.slice(..), &steer, sampling, &mut a)?;
                        let want = sampling.draw_allowed(&host, allowed, &mut b).unwrap();
                        assert_eq!(got, want, "{sampling:?} {allowed:?}");
                        if sampling.temperature > 0. {
                            assert_eq!(a.unit(), b.unit(), "as many random numbers");
                        }
                        assert!(allowed.allows(got));
                        drawn += 1;
                    }
                }
            }
            // The row of the step is as it was.
            assert!(stream.clone_dtoh(&card)? == *row);
        }
        // With all tokens allowed it is the draw without a mask.
        let card = stream.clone_htod(&rows[0])?;
        let all = Steer {
            allowed: Some(masks[4].clone()),
            ..Steer::default()
        };
        for seed in 0..20 {
            let sampling = Sampling::default();
            let got = ops.draw(
                &text,
                card.slice(..),
                &all,
                &sampling,
                &mut Random::new(seed),
            )?;
            let want = text.sample_row(card.slice(..), &sampling, &mut Random::new(seed))?;
            assert_eq!(got, want);
        }
        // A broken row fails also where the mask hides the value.
        let mut broken = rows[0].clone();
        broken[5] = 0x7fc0;
        let card = stream.clone_htod(&broken)?;
        let steer = Steer {
            allowed: Some(masks[0].clone()),
            ..Steer::default()
        };
        for sampling in &samplings {
            let mut random = Random::new(0);
            let draw = ops.draw(&text, card.slice(..), &steer, sampling, &mut random);
            assert!(draw.is_err(), "{sampling:?}");
        }
        for wrong in [TokenMask::none(N), TokenMask::before(64, N - 64)] {
            let steer = Steer {
                allowed: Some(Arc::new(wrong)),
                ..Steer::default()
            };
            let mut random = Random::new(0);
            assert!(
                ops.draw(
                    &text,
                    card.slice(..),
                    &steer,
                    &Sampling::GREEDY,
                    &mut random
                )
                .is_err()
            );
        }
        println!("STEER_OK draws={drawn}");
        Ok(())
    }

    /// The part of a steered draw on the card, with its waits, beside a draw without a mask.
    #[test]
    #[ignore = "measures; requires CUDA and NVRTC"]
    fn gpu_measure_a_steered_draw() -> Result<()> {
        const N: usize = 248_320;
        let ctx = CudaContext::new(0)?;
        let stream = ctx.new_stream()?;
        let (text, ops) = (
            TextOps::new(stream.clone())?,
            SteerOps::new(stream.clone())?,
        );
        let row: Vec<u16> = (0..N)
            .map(|i| f32_to_bf16_rne((i * 7919 % 1013) as f32 * 0.02))
            .collect();
        let card = stream.clone_htod(&row)?;
        let mut mask = TokenMask::none(N);
        (0..N as u32)
            .filter(|id| id % 5 != 0)
            .for_each(|id| mask.allow(id));
        let steer = Steer {
            allowed: Some(Arc::new(mask)),
            ..Steer::default()
        };
        let sampling = Sampling::default();
        let median = |draw: &mut dyn FnMut(u64) -> Result<u32>| -> Result<f64> {
            let mut times = Vec::new();
            for seed in 0..300 {
                let begun = std::time::Instant::now();
                draw(seed)?;
                times.push(begun.elapsed().as_secs_f64() * 1e6);
            }
            times.sort_by(f64::total_cmp);
            Ok(times[150])
        };
        let plain =
            median(&mut |seed| text.sample_row(card.slice(..), &sampling, &mut Random::new(seed)))?;
        let steered = median(&mut |seed| {
            ops.draw(
                &text,
                card.slice(..),
                &steer,
                &sampling,
                &mut Random::new(seed),
            )
        })?;
        println!("STEER draw_us={steered:.0} of which without a mask {plain:.0}");
        Ok(())
    }
}
