//! Answers with a guide beside answers without, through the engine that the server runs: the ones
//! without draw what they draw without the others, and the ones with draw only what they may.
use super::*;
use crate::{
    engine::{Engine, Job, RequestFlags, Taken},
    steer::{Guide, Steer},
};
use rllm_text::mask::TokenMask;
use std::{cell::RefCell, rc::Rc, time::Instant};

const WARM: Sampling = Sampling {
    temperature: 1.0,
    min_p: 0.05,
    top_k: 20,
    top_p: 0.95,
};

fn tokens(seed: u64, len: usize) -> Vec<u32> {
    (0..len as u64)
        .map(|i| ((i * i * 7919 + seed * 104_729 + i * seed) % VOCAB as u64) as u32)
        .collect()
}

/// Allows the tokens that leave `drawn % by` when divided by `by`. By one: all of them.
struct Every {
    by: u32,
    drawn: u32,
}
impl Every {
    fn allows(&self, at: u32, id: u32) -> bool {
        id % self.by == at % self.by
    }
}
impl Guide for Every {
    fn steer(&mut self, _: &mut usize) -> Result<Steer> {
        let mut mask = TokenMask::none(VOCAB);
        (0..VOCAB as u32)
            .filter(|&id| self.allows(self.drawn, id))
            .for_each(|id| mask.allow(id));
        let allowed = Arc::new(mask);
        Ok(Steer::allowing(allowed))
    }
    fn drawn(&mut self, id: u32) -> Result<()> {
        assert!(self.allows(self.drawn, id), "{id} after {}", self.drawn);
        self.drawn += 1;
        Ok(())
    }
}

/// One request: its prompt, whether it asks for no drafts, and its guide's `by`.
type Ask<'a> = (&'a [u32], bool, Option<u32>);

/// The answers of `asks` side by side, and the milliseconds of a step while all of them drew.
fn answers(model: &mut Model<'_>, asks: &[Ask<'_>], count: usize) -> (Vec<Vec<u32>>, f64) {
    let mut engine = Engine::new(&mut *model, asks.len());
    let mut logs = Vec::new();
    for (i, &(prompt, no_drafts, by)) in asks.iter().enumerate() {
        let log: Rc<RefCell<Vec<u32>>> = Rc::default();
        let to = log.clone();
        let job = Job {
            prompt: prompt.to_vec(),
            shared: None,
            max_tokens: count,
            end: Vec::new(),
            sampling: WARM,
            seed: 40 + i as u64,
            on_token: Box::new(move |slice| {
                to.borrow_mut().extend(slice);
                let (used, finish) = (slice.len(), None);
                Ok(Taken { used, finish })
            }),
        };
        let flags = RequestFlags {
            no_drafts,
            ..RequestFlags::default()
        };
        let guide = by.map(|by| Box::new(Every { by, drawn: 0 }) as Box<dyn Guide>);
        engine.submit_guided(job, flags, guide).expect("room");
        logs.push(log);
    }
    let mut times = Vec::new();
    while !engine.idle() {
        let drew = logs.iter().all(|log| !log.borrow().is_empty());
        let begun = Instant::now();
        engine.step();
        if drew && engine.running() == asks.len() {
            times.push(begun.elapsed().as_secs_f64() * 1e3);
        }
    }
    drop(engine);
    times.sort_by(f64::total_cmp);
    let median = times.get(times.len() / 2).copied().unwrap_or_default();
    (logs.into_iter().map(|log| log.take()).collect(), median)
}

#[test]
#[ignore = "requires CUDA with 11 GB free, and NVRTC"]
fn gpu_answers_beside_one_with_a_guide_stay_what_they_are() -> Result<()> {
    const COUNT: usize = 40;
    // The first token comes from a prompt of one chunk, of several, and of one token.
    let prompts = [
        tokens(1, 300),
        tokens(2, 2_100),
        tokens(3, 1),
        tokens(4, 700),
    ];
    let [a, b, c, d] = prompts.each_ref().map(Vec::as_slice);
    let fixture = Fixture::for_sessions(4)?;
    fixture.with_kv(&FP8, 4, 4_096, 4 * 4_096, |model| {
        for layer in [false, true] {
            if layer {
                let mtp = testing::mtp(model, 4_096, 4, &FP8)?;
                model.attach_mtp(mtp)?;
            }
            let (alone, _) = answers(model, &[(a, false, None), (b, false, None)], COUNT);
            // Every batch of below without a guide, so that all their graphs are there: those with
            // one then record none of their own.
            for asks in [
                &[(a, true, None)][..],
                &[(b, true, None); 2],
                &[(c, true, None)],
                &[(d, true, None)],
                &[
                    (a, false, None),
                    (b, false, None),
                    (c, true, None),
                    (d, true, None),
                ],
                &[
                    (a, true, None),
                    (b, true, None),
                    (c, true, None),
                    (d, true, None),
                ],
            ] {
                answers(model, asks, COUNT);
            }
            let graphs = model.graph_counts().plain.recorded;
            // A guide that allows everything changes nothing but the way of the draw.
            for (prompt, seed) in [(a, 0), (b, 1), (c, 0), (d, 0)] {
                let mut asks = vec![(prompt, true, None); seed + 1];
                let (want, _) = answers(model, &asks, COUNT);
                asks[seed].2 = Some(1);
                let (got, _) = answers(model, &asks, COUNT);
                assert_eq!(got, want, "layer {layer}, a prompt of {}", prompt.len());
            }
            // Beside two with real ones: the same answers, and theirs are those they give alone.
            let guided = |prompt, by| (prompt, true, Some(by));
            let asks = [
                (a, false, None),
                (b, false, None),
                guided(c, 7),
                guided(d, 1000),
            ];
            let (together, _) = answers(model, &asks, COUNT);
            assert_eq!(together[..2], alone, "layer {layer}");
            for (i, answer) in together.iter().enumerate().skip(2) {
                assert_eq!(answer.len(), COUNT);
                let by = asks[i].2.unwrap();
                let right = |(at, &id): (usize, &u32)| id % by == at as u32 % by;
                assert!(answer.iter().enumerate().all(right), "{answer:?}");
            }
            // Seeds go by the place in the queue, so they keep theirs.
            let asks = [(a, true, None), (b, true, None), asks[2], asks[3]];
            let (plain, _) = answers(model, &asks, COUNT);
            assert_eq!(plain[2..], together[2..], "layer {layer}");
            assert_eq!(plain[..2], alone, "layer {layer}");
            let after = model.graph_counts().plain;
            println!(
                "GUIDED layer={layer}: {} answers the same, plain graphs {graphs} before and {} \
                 after, {} held",
                together.len(),
                after.recorded,
                after.held
            );
            assert_eq!(after.recorded, graphs, "layer {layer}");
        }
        Ok(())
    })
}

/// What a guide costs a step of the made-up model, which is about as wide as the real one and
/// far less deep in experts: the difference counts, not the step.
#[test]
#[ignore = "measures; requires CUDA with 9 GB free, and NVRTC"]
fn gpu_measure_steps_with_a_guide() -> Result<()> {
    let prompt = tokens(5, 300);
    let fixture = Fixture::for_sessions(3)?;
    fixture.with_kv(&FP8, 3, 4_096, 3 * 4_096, |model| {
        model.prepare_steer()?;
        for sessions in [1, 3] {
            let asks = |by| vec![(prompt.as_slice(), true, by); sessions];
            answers(model, &asks(Some(3)), 60);
            // The mask itself is made here too, bit by bit: `Every` with 1 is what it costs.
            let mut guide = Every { by: 3, drawn: 0 };
            let begun = Instant::now();
            for _ in 0..20 {
                guide.steer(&mut 0)?;
            }
            let making = begun.elapsed().as_secs_f64() * 50. * sessions as f64;
            let (_, plain) = answers(model, &asks(None), 200);
            let (_, guided) = answers(model, &asks(Some(3)), 200);
            println!(
                "GUIDED STEP sessions={sessions} plain_ms={plain:.3} guided_ms={:.3} (the masks of \
                 the test took {making:.3} ms more)",
                guided - making
            );
        }
        Ok(())
    })
}
