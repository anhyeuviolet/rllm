//! `scores.rs` against a naive reading of vLLM 3c944dca, over random bits.
use rllm_text::{
    mask::TokenMask,
    sampler::{Random, Sampling},
    scores::{Penalties, Penalty, Scores},
};
use std::{
    collections::HashMap,
    panic::{AssertUnwindSafe, catch_unwind},
};

fn float(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}
fn bf16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

/// `_topk_log_softmax_kernel` over the tokens of the mask, and `torch.topk`, one by one.
fn naive(row: &[u16], allowed: Option<&TokenMask>, top: usize) -> Option<Vec<(u32, f64)>> {
    let mut all: Vec<(u32, f64)> = Vec::new();
    for (id, &bits) in row.iter().enumerate() {
        if allowed.is_none_or(|a| a.allows(id as u32)) {
            all.push((id as u32, f64::from(float(bits))));
        }
    }
    if all.is_empty() || all.iter().any(|x| !x.1.is_finite()) {
        return None;
    }
    let most = all.iter().map(|x| x.1).fold(f64::MIN, f64::max);
    let sum: f64 = all.iter().map(|x| (x.1 - most).exp()).sum();
    // Taken one after the other, the first of equal ones.
    let mut out = Vec::new();
    for _ in 0..top.min(all.len()) {
        let mut best = 0;
        for i in 1..all.len() {
            if all[i].1 > all[best].1 {
                best = i;
            }
        }
        let (id, x) = all.remove(best);
        out.push((id, x - most - sum.ln()));
    }
    Some(out)
}

#[test]
fn scores_of_any_bits_are_those_of_a_naive_sum() {
    let mut random = Random::new(1234);
    let mut below = |n: usize| (random.unit() * n as f64) as usize;
    let (mut good, mut errors) = (0, 0);
    for case in 0..60_000 {
        let n = 1 + below(40);
        let kind = below(6);
        let row: Vec<u16> = (0..n)
            .map(|_| match kind {
                0 => below(1 << 16) as u16,
                1 => [0x0000, 0x8000, 0x3f80, 0xbf80][below(4)],
                2 => [0x7f7f, 0xff7f, 0x0000, 0x0001, 0x8001][below(5)],
                3 => [0x7f80, 0xff80, 0x7fc0, 0xffc0, 0x3f80, 0x4000][below(6)],
                4 => bf16(below(6) as f32 - 3.),
                _ => bf16(below(3000) as f32 / 100. - 15.),
            })
            .collect();
        // Shorter and longer than the row too.
        let size = match below(4) {
            0 => 1 + below(80),
            _ => n,
        };
        let mut mask = TokenMask::none(size);
        let share = 1 + below(5);
        (0..size as u32).for_each(|id| {
            if below(share) == 0 {
                mask.allow(id);
            }
        });
        let allowed = (below(3) > 0).then_some(&mask);
        let (id, top) = (below(n) as u32, below(24));
        let got = catch_unwind(AssertUnwindSafe(|| Scores::of(&row, allowed, id, top)));
        let got = got.unwrap_or_else(|_| panic!("a panic: {case} {row:x?} {allowed:?} {id} {top}"));
        match (got, naive(&row, allowed, top)) {
            (Err(_), None) => errors += 1,
            (Ok(got), Some(want)) => {
                good += 1;
                let ids = |t: &[(u32, f64)]| t.iter().map(|t| t.0).collect::<Vec<_>>();
                let mine: Vec<(u32, f64)> = got.top.iter().map(|t| (t.0, f64::from(t.1))).collect();
                assert_eq!(ids(&mine), ids(&want), "{case} {row:x?} {allowed:?}");
                for (a, b) in mine.iter().zip(&want) {
                    let near = (a.1 - b.1).abs() <= 1e-5 * b.1.abs().max(1.);
                    assert!(near || b.1 < f64::from(f32::MIN), "{case} {a:?} {b:?}");
                }
                let whole = naive(&row, allowed, n).unwrap();
                match whole.iter().find(|t| t.0 == id) {
                    Some(t) => {
                        let near = (f64::from(got.logprob) - t.1).abs() <= 1e-5 * t.1.abs().max(1.);
                        assert!(near || t.1 < f64::from(f32::MIN), "{case} {got:?} {t:?}");
                    }
                    None => assert_eq!(got.logprob, f32::NEG_INFINITY),
                }
                assert!(!got.logprob.is_nan());
            }
            (got, want) => panic!("{case} {row:x?} {allowed:?} {id}: {got:?}, not {want:?}"),
        }
    }
    println!("SCORES good={good} errors={errors}");
    assert!(good > 10_000 && errors > 1_000);
}

/// `_penalties_kernel` with maps, over random texts, and the draw after them.
#[test]
fn penalties_of_random_texts_are_those_of_vllm() {
    let mut random = Random::new(77);
    let mut any = |n: usize| (random.unit() * n as f64) as usize;
    let mut compared = 0;
    for case in 0..3000 {
        let n = 2 + any(60);
        let p = Penalty {
            presence: [0., 2., -2., 0.3, 1.5][any(5)],
            frequency: [0., 2., -2., 0.1][any(4)],
            repetition: [1., 1.1, 0.5, 2., 1e-3, 1e3, 1.0000001][any(7)],
        };
        // Tokens many times over, and some outside of the vocabulary.
        let prompt: Vec<u32> = (0..any(200)).map(|_| any(n + 3) as u32).collect();
        let answer: Vec<u32> = (0..any(100)).map(|_| any(n + 3) as u32).collect();
        let mut penalties = Penalties::new(p, &prompt, n);
        answer.iter().for_each(|&id| penalties.drawn(id));
        let row: Vec<f32> = (0..n)
            .map(|_| [0., -0., 5., -5., 12.25, -40., 1e-20][any(7)] + any(9) as f32 / 8.)
            .collect();
        let mut got = row.clone();
        penalties.apply(&mut got);
        let mut counts: HashMap<u32, i32> = HashMap::new();
        answer
            .iter()
            .for_each(|&id| *counts.entry(id).or_default() += 1);
        for (id, &x) in row.iter().enumerate() {
            let id = id as u32;
            let count = counts.get(&id).copied().unwrap_or(0);
            let mut want = x;
            if p.repetition != 1. {
                let scale = match prompt.contains(&id) || count > 0 {
                    true => p.repetition,
                    false => 1.,
                };
                want *= if want > 0. { 1. / scale } else { scale };
            }
            want -= p.frequency * count as f32;
            want -= p.presence * i32::from(count > 0) as f32;
            assert_eq!(got[id as usize], want, "{case} {p:?} {id} {x} {count}");
            compared += 1;
        }
        for sampling in [Sampling::GREEDY, Sampling::default()] {
            let id = sampling.draw(&got, &mut Random::new(case)).unwrap();
            assert!((id as usize) < n);
        }
    }
    println!("PENALTIES compared={compared}");
}

/// Values at the ends, all together, with every sampling: never a panic nor a failed draw.
#[test]
fn extreme_penalties_still_draw() {
    let ends = [f32::MIN_POSITIVE, 1e-45, 1e-10, 1., 1e10, 1e30, f32::MAX];
    let rows = [
        vec![0f32; 8],
        vec![3e38, -3e38, 1., -1., 0., 1e30, -1e30, 1e-38],
        vec![-3e38; 8],
        vec![3e38; 8],
    ];
    let mut drawn = 0;
    for repetition in ends {
        for presence in [-2., 0., 2.] {
            for row in &rows {
                for seen in 0..=8u32 {
                    let p = Penalty {
                        presence,
                        frequency: -2.,
                        repetition,
                    };
                    let mut penalties = Penalties::new(p, &[7, 7, 7], 8);
                    (0..seen).for_each(|id| (0..=id).for_each(|_| penalties.drawn(id)));
                    let mut got = row.clone();
                    penalties.apply(&mut got);
                    assert!(got.iter().all(|x| x.is_finite()), "{p:?} {got:?}");
                    for temperature in [0., 1e-9, 0.01, 1., 1e30] {
                        for (min_p, top_k, top_p) in [(0., 0, 1.), (0.05, 20, 0.95), (1., 1, 1e-6)]
                        {
                            let s = Sampling {
                                temperature,
                                min_p,
                                top_k,
                                top_p,
                            };
                            let plain = s.draw(row, &mut Random::new(5));
                            let id = s.draw(&got, &mut Random::new(5));
                            assert!(
                                id.is_ok() || plain.is_err(),
                                "{p:?} {s:?} {row:?} -> {got:?}: {id:?}, without {plain:?}"
                            );
                            drawn += 1;
                        }
                    }
                }
            }
        }
    }
    println!("EXTREME drawn={drawn}");
}

/// What a client can make one draw cost on the host.
#[test]
#[ignore = "measures"]
fn measure_the_dearest_draws() {
    const N: usize = 248_320;
    let mut random = Random::new(5);
    let row: Vec<u16> = (0..N)
        .map(|_| bf16((random.unit() * 24. - 18.) as f32))
        .collect();
    let flat: Vec<u16> = vec![bf16(1.); N];
    let p = Penalty {
        presence: 0.5,
        frequency: 0.1,
        repetition: 1.1,
    };
    let penalties = Penalties::new(p, &(0..N as u32).collect::<Vec<_>>(), N);
    let open = Sampling {
        temperature: 1.,
        top_k: 0,
        top_p: 1.,
        min_p: 0.,
    };
    let mut times = Vec::new();
    for seed in 0..15 {
        let begun = std::time::Instant::now();
        let logits: Vec<f32> = row.iter().map(|&x| float(x)).collect();
        std::hint::black_box(open.draw(&logits, &mut Random::new(seed)).unwrap());
        times.push(begun.elapsed().as_secs_f64() * 1e3);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "DEAR random no filter, no penalties: median {:.1} ms",
        times[7]
    );
    for (name, row) in [("random", &row), ("flat", &flat)] {
        for (how, sampling) in [
            ("default", Sampling::default()),
            ("no filter", open.clone()),
        ] {
            let mut times = Vec::new();
            for seed in 0..15 {
                let begun = std::time::Instant::now();
                let mut logits: Vec<f32> = row.iter().map(|&x| float(x)).collect();
                penalties.apply(&mut logits);
                std::hint::black_box(sampling.draw(&logits, &mut Random::new(seed)).unwrap());
                times.push(begun.elapsed().as_secs_f64() * 1e3);
            }
            times.sort_by(f64::total_cmp);
            println!(
                "DEAR {name} {how}: median {:.1} ms, most {:.1}",
                times[7], times[14]
            );
        }
        let begun = std::time::Instant::now();
        std::hint::black_box(Scores::of(row, None, 5, 20).unwrap());
        println!(
            "DEAR {name} scores top 20: {:.1} ms",
            begun.elapsed().as_secs_f64() * 1e3
        );
    }
}
