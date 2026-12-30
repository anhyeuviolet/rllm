//! The kernels of a decode step far into a long context, against the kernels of a prompt, which
//! the references were checked with.
use super::{testing, *};
use crate::{
    exec::CuGraphExec,
    step::{
        StepInput,
        testing::{noise, upload},
    },
};
use cudarc::driver::{DevicePtr, sys::CUevent_flags};

mod definition;

const BUDGET: usize = 2048;
const PICKS: usize = BUDGET + 3;
/// Positions of the longest session that the model takes.
const LONGEST: usize = MAX_POS;
/// What no kernel may read. As a score it would win, as a pick it would show.
const POISON: i32 = 0x7f7f_7f7f;
/// Words behind a buffer that no kernel may touch.
const GUARD: usize = 4096;

struct Gpu {
    ctx: Arc<CudaContext>,
    s: Arc<CudaStream>,
    ops: AttentionOps,
}
impl Gpu {
    fn new() -> Result<Self> {
        let ctx = CudaContext::new(0)?;
        // SAFETY: one stream, or two that wait for each other by explicit events.
        unsafe { ctx.disable_event_tracking() };
        let s = ctx.new_stream()?;
        let ops = AttentionOps::new(s.clone(), &testing::config()?)?;
        Ok(Self { ctx, s, ops })
    }

    /// The median time of one `launch` on the card, in microseconds. Recorded as a graph, so that
    /// the host does not hold the card up.
    fn time(&self, mut launch: impl FnMut() -> Result<()>) -> Result<f32> {
        const LAUNCHES: usize = 50;
        let graph = CuGraphExec::capture(&self.s, || (0..LAUNCHES).try_for_each(|_| launch()))?;
        let mut us = Vec::new();
        for _ in 0..21 {
            let event = || (self.ctx).new_event(Some(CUevent_flags::CU_EVENT_DEFAULT));
            let (from, to) = (event()?, event()?);
            from.record(&self.s)?;
            graph.launch(&self.s)?;
            to.record(&self.s)?;
            self.s.synchronize()?;
            us.push(from.elapsed_ms(&to)? * 1e3 / LAUNCHES as f32);
        }
        us.sort_by(f32::total_cmp);
        Ok(us[us.len() / 2])
    }

    /// One session per row, at these positions.
    fn step(&self, past: &[usize]) -> Result<(CudaSlice<u8>, Regime)> {
        let input = upload(&self.s, |d: &mut StepInput| {
            for (g, &past) in past.iter().enumerate() {
                d.group(g, g, 1);
                d.past[g] = past as i32;
            }
        })?;
        Ok((input, self.ops.regime(past.iter().copied())))
    }

    /// The selection of a prompt, for one row.
    fn select_prompt(
        &self,
        scores: &CudaSlice<f32>,
        picks: &mut CudaSlice<i32>,
        past: usize,
    ) -> Result<()> {
        let (past, budget, groups) = (past as i32, BUDGET as i32, scores.len() as i32);
        launch!(
            self.s,
            &self.ops.select_groups_from_scores,
            1,
            1,
            256,
            scores,
            picks,
            &past,
            &budget,
            &groups
        );
        Ok(())
    }
}

/// Pseudo-random words, different for every seed.
fn words(seed: u64) -> impl FnMut() -> u32 {
    let mut x = seed.wrapping_mul(0x9e37_79b9) + 1;
    move || {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (x >> 33) as u32
    }
}

/// Scores of `groups` groups. Every kind but the first has many that are equal.
fn scores(groups: usize, kind: usize, seed: u64) -> Vec<f32> {
    let mut word = words(seed);
    (0..groups)
        .map(|g| {
            let r = word();
            match kind {
                // Like the sum of four heads, some of them zero.
                0 => (r as f32 / 2f32.powi(27) - 4.).max(0.),
                1 => (r % 12) as f32 * 0.25,
                2 => 0.,
                3 => 7.5,
                4 => g as f32,
                5 => (groups - g) as f32,
                // Five hundred good ones, then far more equal ones than there is room for.
                6 if r as usize % groups < 500 => 3. + r as f32 / 2f32.powi(31),
                6 => [2., 1.][r as usize % 2],
                // Runs of equal scores across the ends of all slices.
                7 => [1., 5., 9.][(g + 300) / 600 % 3] + ((g + 300) / 4096) as f32,
                // The winners are the last groups there are.
                8 if g + BUDGET / 4 >= groups => 4. + r as f32 / 2f32.powi(31),
                8 => r as f32 / 2f32.powi(31),
                _ => [f32::NAN, -1., f32::INFINITY, 1e-40, -0., 2.5, 1., 1.][r as usize % 8],
            }
        })
        .collect()
}
const KINDS: usize = 10;

/// The definition: the best groups, of equal ones the first, in ascending order.
fn want(row: &[f32], past: usize) -> Vec<i32> {
    let (valid, groups) = (past + 1, row.len());
    let key = |g: usize| if row[g] > 0. { row[g].to_bits() } else { 0 };
    let mut order: Vec<usize> = (0..groups).collect();
    order.sort_by_key(|&g| (std::cmp::Reverse(key(g)), g));
    order.truncate(BUDGET / 4);
    order.sort_unstable();
    let mut picks: Vec<i32> = order
        .iter()
        .flat_map(|&g| (0..4).map(move |i| (g * 4 + i) as i32))
        .collect();
    picks.resize(BUDGET, -1);
    picks.extend((groups * 4..groups * 4 + 3).map(|t| if t < valid { t as i32 } else { -1 }));
    picks
}

/// Every length that a kernel, a grid or a slice ends at, and the next ones.
fn lengths() -> Vec<usize> {
    let mut all = vec![513, 700, 1023, 1024, 1025, 21_973, 55_000, 63_750, 65_535];
    for ends in [2048, 4096, 8192, 12_288, 16_384, 32_768] {
        all.extend([ends - 1, ends, ends + 1]);
    }
    for slices in [4096, 8192, 16_384, 36_864] {
        all.extend([slices + 511, slices + 512, slices + 513]);
    }
    all
}

/// The same past 65,536 groups, where the best of the slices go through one level more: around the
/// ends of its parts of 32,768 groups and of the strides, up to the last group there is.
fn long_lengths() -> Vec<usize> {
    let mut all = vec![65_536 + 511, 65_536 + 512, 65_536 + 513, 229_377, 262_143];
    for ends in [65_536, 98_304, 131_072, 196_608] {
        all.extend([ends, ends + 1]);
    }
    all.extend([131_071, 131_072 + 4097, LONGEST / 4]);
    all
}

#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_select_rows_matches_the_prompt_bit_exact() -> Result<()> {
    let gpu = Gpu::new()?;
    let s = &gpu.s;
    let check = |rows: &[(usize, Vec<f32>)], what: &str| -> Result<()> {
        let past: Vec<usize> = rows.iter().map(|r| r.0).collect();
        let (input, regime) = gpu.step(&past)?;
        // What follows the groups of a row was never written.
        let mut all = vec![f32::from_bits(POISON as u32); rows.len() * regime.stride];
        for (to, (_, row)) in all.chunks_mut(regime.stride).zip(rows) {
            to[..row.len()].copy_from_slice(row);
        }
        let all = s.clone_htod(&all)?;
        let room = rows.len() * best_len(regime.stride);
        let mut best = s.clone_htod(&vec![POISON; room + GUARD])?;
        let mut picks = s.clone_htod(&vec![POISON; rows.len() * PICKS + GUARD])?;
        let step = Step::new(&input, rows.len(), regime);
        (gpu.ops).select_rows(&all, &mut best, &mut picks, &step)?;
        let best = s.clone_dtoh(&best)?;
        assert!(best[room..].iter().all(|&v| v == POISON), "{what}: best");
        let got = s.clone_dtoh(&picks)?;
        let (got, behind) = got.split_at(rows.len() * PICKS);
        assert!(behind.iter().all(|&v| v == POISON), "{what}: picks");
        for (i, (got, (past, row))) in got.chunks(PICKS).zip(rows).enumerate() {
            let groups = row.len();
            assert_eq!(got, want(row, *past), "{what} row {i}, {groups} groups");
            let row = s.clone_htod(row)?;
            let mut picks = s.clone_htod(&vec![POISON; PICKS])?;
            gpu.select_prompt(&row, &mut picks, *past)?;
            let old = s.clone_dtoh(&picks)?;
            assert!(
                got == old,
                "{what} row {i}, {groups} groups: another prompt"
            );
        }
        Ok(())
    };
    let lengths = [lengths(), long_lengths()].concat();
    for (i, groups) in lengths.into_iter().enumerate() {
        for kind in 0..KINDS {
            let past = groups * 4 - 1 + (i + kind) % 4;
            let row = scores(groups, kind, (i * KINDS + kind) as u64);
            check(&[(past, row)], &format!("kind {kind}"))?;
        }
    }
    // The last token that a session holds. With every kind of scores: where many are equal the first
    // ones win, and a kernel that leaves out the end of the row is right all the same.
    for last in [LONGEST / 4, LONGEST] {
        for kind in 0..KINDS {
            let row = scores(last / 4, kind, 1);
            check(&[(last - 1, row)], &format!("the last token, kind {kind}"))?;
        }
    }
    // Rows of other lengths in one step, some within the budget.
    let longest = [
        1024,
        4000,
        8192,
        16_384,
        30_000,
        65_535,
        65_537,
        131_072,
        131_073,
        LONGEST / 4 - 1,
    ];
    for (case, longest) in longest.iter().enumerate() {
        let mut word = words(case as u64);
        let rows: Vec<_> = (0..16)
            .map(|i| {
                let groups = match i {
                    0 => 3,
                    1 => 512,
                    2 => 513,
                    7 => *longest,
                    _ => 1 + word() as usize % longest,
                };
                let past = groups * 4 - 1 + word() as usize % 4;
                (past, scores(groups, i % KINDS, word().into()))
            })
            .collect();
        check(&rows, &format!("case {case}"))?;
    }
    gpu.ctx.check_err()?;
    Ok(())
}

/// The same step again and again. A race between the warps of a block shows in few of them.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_select_rows_repeats_bit_exact() -> Result<()> {
    const ROUNDS: usize = 3000;
    let gpu = Gpu::new()?;
    let s = &gpu.s;
    // One block per row, then slices, then the level between.
    for longest in [8192, 65_535, 131_072, LONGEST / 4] {
        let rows: Vec<_> = (0..16)
            .map(|i| {
                let groups = longest - i * (longest / 17);
                (groups * 4, scores(groups, i % KINDS, i as u64))
            })
            .collect();
        let (input, regime) = gpu.step(&rows.iter().map(|r| r.0).collect::<Vec<_>>())?;
        let mut all = vec![f32::from_bits(POISON as u32); rows.len() * regime.stride];
        for (to, (_, row)) in all.chunks_mut(regime.stride).zip(&rows) {
            to[..row.len()].copy_from_slice(row);
        }
        let all = s.clone_htod(&all)?;
        let want: Vec<i32> = rows
            .iter()
            .flat_map(|(past, row)| want(row, *past))
            .collect();
        let room = rows.len() * best_len(regime.stride);
        let poison = s.clone_htod(&vec![POISON; want.len().max(room + GUARD)])?;
        let mut best = s.alloc_zeros::<i32>(room + GUARD)?;
        let mut picks = s.alloc_zeros::<i32>(want.len())?;
        let step = Step::new(&input, rows.len(), regime);
        for round in 0..ROUNDS {
            s.memcpy_dtod(&poison.slice(..room + GUARD), &mut best)?;
            s.memcpy_dtod(&poison.slice(..want.len()), &mut picks)?;
            (gpu.ops).select_rows(&all, &mut best, &mut picks, &step)?;
            let got = s.clone_dtoh(&picks)?;
            assert!(got == want, "round {round}, up to {longest} groups");
        }
        let behind = s.clone_dtoh(&best.slice(room..))?;
        assert!(behind.iter().all(|&v| v == POISON), "{longest}: best");
    }
    gpu.ctx.check_err()?;
    Ok(())
}

/// A recorded selection fixes its launches and its buffers, and finds the rows in what they hold: each
/// launch of one graph has rows of other lengths in it, up to the stride it was recorded for.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_recorded_selection_follows_its_rows() -> Result<()> {
    const ROWS: usize = 4;
    let gpu = Gpu::new()?;
    let s = &gpu.s;
    // The first of each fixes the stride, and is the longest that takes it.
    let steps: [&[[usize; ROWS]]; 3] = [
        &[[65_536, 40_000, 513, 9_000], [32_769, 65_536, 65_535, 12]],
        &[
            [131_072, 65_536, 70_000, 600],
            [2_000, 512, 65_537, 98_305],
            [131_071, 131_072, 100, 32_768],
        ],
        &[
            [LONGEST / 4, 131_073, 700, 65_537],
            [8_193, 200_000, 131_072, 196_609],
            [3, 40_000, 262_000, LONGEST / 4],
        ],
    ];
    for (case, steps) in steps.into_iter().enumerate() {
        let make = |i: usize, groups: &[usize; ROWS]| -> Result<_> {
            let mut word = words((10 * case + i) as u64);
            let rows: Vec<_> = (groups.iter().enumerate())
                .map(|(row, &g)| {
                    let past = g * 4 - 1 + word() as usize % 4;
                    (past, scores(g, (3 * i + row) % KINDS, word().into()))
                })
                .collect();
            let (input, regime) = gpu.step(&rows.iter().map(|r| r.0).collect::<Vec<_>>())?;
            Ok((rows, input, regime))
        };
        let steps = (steps.iter().enumerate())
            .map(|(i, groups)| make(i, groups))
            .collect::<Result<Vec<_>>>()?;
        let regime = steps[0].2;
        let mut input = s.alloc_zeros::<u8>(steps[0].1.len())?;
        let mut all = s.alloc_zeros::<f32>(ROWS * regime.stride)?;
        let mut best = s.alloc_zeros::<i32>(ROWS * best_len(regime.stride))?;
        let mut picks = s.alloc_zeros::<i32>(ROWS * PICKS)?;
        let graph = {
            let step = Step::new(&input, ROWS, regime);
            CuGraphExec::capture(s, || {
                gpu.ops.select_rows(&all, &mut best, &mut picks, &step)
            })?
        };
        for (i, (rows, of, own)) in steps.iter().enumerate() {
            assert_eq!(own.stride, regime.stride, "step {i} of case {case}");
            let mut host = vec![f32::from_bits(POISON as u32); ROWS * regime.stride];
            for (to, (_, row)) in host.chunks_mut(regime.stride).zip(rows) {
                to[..row.len()].copy_from_slice(row);
            }
            s.memcpy_htod(&host, &mut all)?;
            s.memcpy_dtod(of, &mut input)?;
            s.memcpy_htod(&vec![POISON; best.len()], &mut best)?;
            s.memcpy_htod(&vec![POISON; ROWS * PICKS], &mut picks)?;
            graph.launch(s)?;
            let got = s.clone_dtoh(&picks)?;
            for (row, (got, (past, scores))) in got.chunks(PICKS).zip(rows).enumerate() {
                assert!(
                    got == want(scores, *past),
                    "step {i} of case {case}, row {row}: {} groups",
                    scores.len()
                );
            }
        }
    }
    gpu.ctx.check_err()?;
    Ok(())
}

/// What a decode step pays per layer, next to the kernel of a prompt that did it before.
#[test]
#[ignore = "a measurement: requires CUDA and NVRTC"]
fn gpu_time_select_rows() -> Result<()> {
    let gpu = Gpu::new()?;
    let s = &gpu.s;
    for past in [
        3_000usize, 16_000, 87_893, 220_000, 255_000, 500_000, 1_040_000,
    ] {
        let groups = (past + 1) / 4;
        let row = s.clone_htod(&scores(groups, 0, 1))?;
        let mut picks = s.alloc_zeros::<i32>(PICKS)?;
        let old = gpu.time(|| gpu.select_prompt(&row, &mut picks, past))?;
        print!("SELECT past={past} prompt_us={old:.1}");
        for rows in [1, 4, 16] {
            let (input, regime) = gpu.step(&vec![past; rows])?;
            let mut all = scores(groups, 0, 1);
            all.resize(regime.stride, 0.);
            let all = s.clone_htod(&all.repeat(rows))?;
            let mut best = s.alloc_zeros::<i32>(rows * best_len(regime.stride) + 1)?;
            let mut picks = s.alloc_zeros::<i32>(rows * PICKS)?;
            let step = Step::new(&input, rows, regime);
            let new = gpu.time(|| (gpu.ops).select_rows(&all, &mut best, &mut picks, &step))?;
            print!(" rows{rows}_us={new:.1}");
        }
        println!();
    }
    Ok(())
}

/// Scores of `queries` as a prompt gets them, one row after the other, with POISON where a row
/// has no group.
fn score_prompt(
    gpu: &Gpu,
    queries: &CudaSlice<u16>,
    compressed: &CudaSlice<u16>,
    past: usize,
) -> Result<Vec<f32>> {
    let n = queries.len() / 512;
    let groups = (past + n) / 4;
    let mut out = (gpu.s).clone_htod(&vec![f32::from_bits(POISON as u32); n * groups])?;
    let (past, rows, count) = (past as i32, n as i32, groups as i32);
    launch!(
        gpu.s,
        &gpu.ops.score_qsa_groups_mma,
        groups.div_ceil(64),
        1,
        256,
        queries,
        compressed,
        &mut out,
        &past,
        &rows,
        &count
    );
    Ok(gpu.s.clone_dtoh(&out)?)
}

/// BF16 values over 24 binades, so that another order of the sums shows.
fn wide(s: &Arc<CudaStream>, len: usize, seed: u64) -> Result<CudaSlice<u16>> {
    let mut word = words(seed);
    let host: Vec<u16> = (0..len)
        .map(|_| {
            let r = word();
            (((r & 0x80ff) | ((115 + (r >> 16) % 24) << 7)) & 0xffff) as u16
        })
        .collect();
    Ok(s.clone_htod(&host)?)
}

/// Sessions of a step: the tokens that each has read, and its rows.
fn score_step(
    gpu: &Gpu,
    sessions: &[(usize, usize)],
    compressed: &[CudaSlice<u16>],
) -> Result<(CudaSlice<u8>, usize, Regime)> {
    let input = upload(&gpu.s, |d: &mut StepInput| {
        let mut first = 0;
        for (g, (&(past, n), keys)) in sessions.iter().zip(compressed).enumerate() {
            d.group(g, first, n);
            for i in 0..n {
                d.past[first + i] = (past + i) as i32;
            }
            d.state(0, g, &[0, 0, keys.device_ptr(&gpu.s).0]);
            first += n;
        }
    })?;
    let past = sessions.iter().flat_map(|&(past, n)| past..past + n);
    let rows = sessions.iter().map(|s| s.1).sum();
    Ok((input, rows, gpu.ops.regime(past)))
}

#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_score_rows_matches_the_prompt_bit_exact() -> Result<()> {
    let gpu = Gpu::new()?;
    if !gpu.ops.has_bf16_mma {
        return Ok(());
    }
    let s = &gpu.s;
    // Every count of rows, and lengths around 1,024 groups, the ends of blocks and of strides.
    let mut steps: Vec<Vec<(usize, usize)>> = (1..=16).map(|n| vec![(20_000 + n, n)]).collect();
    for groups in [
        1024,
        1025,
        1088,
        1089,
        2048,
        4096,
        8192,
        16_384,
        32_768,
        63_750,
        65_535,
        65_536,
        65_537,
        131_072,
        131_073,
        196_608,
        LONGEST / 4,
    ] {
        for past in [groups * 4 - 2, groups * 4 - 1, groups * 4, groups * 4 + 3] {
            let past = past.min(LONGEST - 1);
            steps.push(vec![(past, 1)]);
            steps.push(vec![
                (past.min(LONGEST - 5), 5),
                (past, 1),
                (4095, 4),
                (6_000, 2),
            ]);
        }
    }
    steps.push((0..16).map(|g| (300 + g * 17_011, 1)).collect());
    steps.push((0..16).map(|g| (300 + g * 69_000, 1)).collect());
    steps.push(vec![(100, 1), (3_000, 3), (4_090, 8), (255_000, 4)]);
    steps.push(vec![(100, 1), (3_000, 3), (4_090, 8), (1_040_000, 4)]);
    for (case, sessions) in steps.iter().enumerate() {
        let make = if case % 2 == 0 { wide } else { noise };
        let compressed: Vec<_> = (0u64..)
            .zip(sessions)
            .map(|(g, &(past, n))| make(s, (past + n) / 4 * 128, 100 * case as u64 + g))
            .collect::<Result<_>>()?;
        let (input, rows, regime) = score_step(&gpu, sessions, &compressed)?;
        let queries = make(s, rows * 512, 7 + case as u64)?;
        let poison = vec![f32::from_bits(POISON as u32); rows * regime.stride];
        let mut scores = s.clone_htod(&poison)?;
        let step = Step::new(&input, rows, regime);
        (gpu.ops).score_rows(&queries, &mut scores, &step, &step.state(0))?;
        let got = s.clone_dtoh(&scores)?;
        let mut row = 0;
        for (g, (&(past, n), keys)) in sessions.iter().zip(&compressed).enumerate() {
            let mut mine = s.alloc_zeros::<u16>(n * 512)?;
            s.memcpy_dtod(&queries.slice(row * 512..(row + n) * 512), &mut mine)?;
            let want = score_prompt(&gpu, &mine, keys, past)?;
            for i in 0..n {
                let groups = (past + i + 1) / 4;
                let got = &got[(row + i) * regime.stride..][..regime.stride];
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert!(
                    bits(&got[groups.min(regime.stride)..])
                        == bits(&poison[..regime.stride.saturating_sub(groups)]),
                    "case {case} session {g} row {i} writes past its groups"
                );
                // Rows with fewer groups take the scalar kernel, or none within the budget.
                if groups > SCALAR_GROUPS {
                    let want = &want[i * ((past + n) / 4)..][..groups];
                    assert!(want.iter().any(|&v| v > 0.), "all zero");
                    assert!(
                        bits(&got[..groups]) == bits(want),
                        "case {case} session {g} row {i}, {groups} groups"
                    );
                }
            }
            row += n;
        }
    }
    gpu.ctx.check_err()?;
    Ok(())
}

/// The same step again and again, scored and selected as `qsa_rows` does.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_score_rows_repeats_bit_exact() -> Result<()> {
    let gpu = Gpu::new()?;
    for longest in [255_000, 1_040_000] {
        scores_repeat(&gpu, longest)?;
    }
    gpu.ctx.check_err()?;
    Ok(())
}
fn scores_repeat(gpu: &Gpu, longest: usize) -> Result<()> {
    const ROUNDS: usize = 3000;
    let s = &gpu.s;
    let sessions = [
        (longest, 1),
        (87_893, 4),
        (4_096, 8),
        (30_000, 2),
        (2_500, 1),
    ];
    let compressed: Vec<_> = (0u64..)
        .zip(&sessions)
        .map(|(g, &(past, n))| noise(s, (past + n) / 4 * 128, g))
        .collect::<Result<_>>()?;
    let (input, rows, regime) = score_step(gpu, &sessions, &compressed)?;
    let queries = noise(s, rows * 512, 9)?;
    let poison = s.clone_htod(&vec![f32::from_bits(POISON as u32); rows * regime.stride])?;
    let mut scores = s.alloc_zeros::<f32>(poison.len())?;
    let mut best = s.alloc_zeros::<i32>(rows * best_len(regime.stride))?;
    let mut picks = s.alloc_zeros::<i32>(rows * PICKS)?;
    let step = Step::new(&input, rows, regime);
    let mut first = None;
    for round in 0..ROUNDS {
        s.memcpy_dtod(&poison, &mut scores)?;
        (gpu.ops).score_rows(&queries, &mut scores, &step, &step.state(0))?;
        (gpu.ops).select_rows(&scores, &mut best, &mut picks, &step)?;
        // The picks show a wrong score only near the cut, so look at some scores themselves.
        let row = round % rows * regime.stride;
        let one = s.clone_dtoh(&scores.slice(row..row + regime.stride))?;
        let one: Vec<u32> = one.iter().map(|v| v.to_bits()).collect();
        let picks = s.clone_dtoh(&picks)?;
        let (seen, want) = first.get_or_insert_with(|| (vec![None; rows], picks.clone()));
        assert!(picks == *want, "the picks differ in round {round}");
        let want = seen[round % rows].get_or_insert_with(|| one.clone());
        assert!(one == *want, "the scores differ in round {round}");
    }
    Ok(())
}

/// As `gpu_time_select_rows`. The compressed keys of 16 layers in turn: they do not fit the cache.
#[test]
#[ignore = "a measurement: requires CUDA with 2 GB free, and NVRTC"]
fn gpu_time_score_rows() -> Result<()> {
    let gpu = Gpu::new()?;
    let s = &gpu.s;
    let compressed: Vec<_> = (0..16)
        .map(|g| noise(s, LONGEST / 4 * 128, g))
        .collect::<Result<_>>()?;
    let queries = noise(s, 16 * 512, 9)?;
    for past in [16_500usize, 87_893, 220_000, 255_000, 500_000, 1_040_000] {
        let groups = ((past + 1) / 4) as i32;
        let at = std::cell::Cell::new(0);
        let layer = || {
            at.set((at.get() + 1) % 16);
            at.get()
        };
        let mut scores = s.alloc_zeros::<f32>(4 * LONGEST / 4)?;
        let (from, one) = (past as i32, 1i32);
        let old = gpu.time(|| {
            launch!(
                s,
                &gpu.ops.score_qsa_groups_mma,
                (groups as usize).div_ceil(64),
                1,
                256,
                &queries,
                &compressed[layer()],
                &mut scores,
                &from,
                &one,
                &groups
            );
            Ok(())
        })?;
        print!("SCORE past={past} prompt_us={old:.1}");
        for rows in [1, 4] {
            let input = upload(s, |d: &mut StepInput| {
                for g in 0..rows {
                    d.group(g, g, 1);
                    d.past[g] = past as i32;
                    for l in 0..16 {
                        d.state(l, g, &[0, 0, compressed[(l + g) % 16].device_ptr(s).0]);
                    }
                }
            })?;
            let step = Step::new(&input, rows, gpu.ops.regime([past]));
            let new = gpu.time(|| {
                let state = step.state(layer() * rows % 16);
                gpu.ops.score_rows(&queries, &mut scores, &step, &state)
            })?;
            print!(" rows{rows}_us={new:.1}");
        }
        println!();
    }
    Ok(())
}

/// A chunk of a prompt far into a context, scored 512, 256 and 128 rows at a time: the same picks and
/// the same bits. Every group has keys, so that the picks come from all over the context.
#[test]
#[ignore = "requires CUDA with 4 GB free, and NVRTC"]
fn gpu_tiles_of_the_prompt_scores_agree_bit_exact() -> Result<()> {
    let mut gpu = Gpu::new()?;
    let s = gpu.s.clone();
    let w = testing::qsa(&s, 0)?;
    // Tokens read, then those of the chunk: whole tiles, ends inside a tile, a block and a group.
    let chunks = [
        (5_000, 2048),
        (200_003, 1_901),
        (LONGEST / 4 - 2048, 2048),
        (LONGEST / 4 - 100, 700),
        (700_001, 701),
        (LONGEST - 2048, 2048),
    ];
    for (case, (past, n)) in chunks.into_iter().enumerate() {
        let (seed, capacity) = (10 * case as u64, past + n);
        let mut cache = QsaCache {
            format: &BF16,
            beside: None,
            keys: noise(&s, capacity * 512, seed + 1)?.into(),
            values: noise(&s, capacity * 512, seed + 2)?.into(),
            compressed: noise(&s, capacity.div_ceil(4) * 128, seed + 3)?.into(),
            tail: noise(&s, TAIL_WORDS, seed + 4)?.into(),
            past,
            capacity,
        };
        let tail = s.clone_dtoh(&*cache.tail)?;
        let x = noise(&s, n * H, seed + 5)?;
        let mut read = |tile: Option<usize>| -> Result<_> {
            cache.past = past;
            s.memcpy_htod(&tail, cache.tail.write())?;
            gpu.ops.tile = tile;
            let (out, picks) = gpu.ops.qsa(&x, &w, &mut cache)?;
            Ok((s.clone_dtoh(&*out)?, s.clone_dtoh(&*picks)?))
        };
        let want = read(Some(512))?;
        assert!(want.0.iter().any(|v| v & 0x7fff != 0), "all zero");
        // Some row takes a group of the last eighth.
        let far = (capacity - capacity / 8) as i32;
        assert!(
            want.1
                .chunks(PICKS)
                .any(|row| row[..BUDGET][BUDGET - 1] >= far)
        );
        for tile in [Some(256), Some(128), None] {
            let got = read(tile)?;
            assert!(got.1 == want.1, "{n} rows at {past}, tile {tile:?}: picks");
            assert!(got.0 == want.0, "{n} rows at {past}, tile {tile:?}");
        }
    }
    gpu.ctx.check_err()?;
    Ok(())
}

/// `qsa_rows` as a whole where the selection goes by slices: a step of several sessions against a
/// step per row, bit for bit, and against the path of a prompt, which projects a row with other
/// kernels. Only 300 groups of a session have keys, so both pick the same ones: those, then the
/// first of the others.
///
/// The same rows then go through a window and through the MTP layer, whose selection is the same.
#[test]
#[ignore = "requires CUDA with 4 GB free, and NVRTC"]
fn gpu_qsa_rows_of_long_contexts_match_the_prompt() -> Result<()> {
    use crate::exec::AuxBranch;
    const LAYER: usize = 3;
    let mut gpu = Gpu::new()?;
    let s = gpu.s.clone();
    let mut aux = AuxBranch::new(&gpu.ctx)?;
    let w = testing::qsa(&s, 0)?;
    let cases: [(usize, &[(usize, usize)]); 5] = [
        // Tokens read, then rows in the step. The last length without slices, then two with, then
        // two with a level more.
        (8192, &[(32_767, 1), (20_000, 2)]),
        (16_384, &[(32_771, 1), (50_000, 3), (2_999, 1)]),
        (
            65_536,
            &[(32_770, 2), (87_893, 1), (254_997, 3), (3_000, 1), (100, 1)],
        ),
        (131_072, &[(262_146, 3), (150_000, 1), (3_000, 1), (100, 1)]),
        // Up to the last token that a session holds.
        (
            262_144,
            &[(LONGEST - 4, 4), (270_000, 1), (40_000, 2), (2_999, 1)],
        ),
    ];
    for (case, (stride, sessions)) in cases.into_iter().enumerate() {
        let rows: usize = sessions.iter().map(|s| s.1).sum();
        let x = noise(&s, rows * H, 50 + case as u64)?;
        let mut caches = Vec::new();
        for (g, &(past, n)) in sessions.iter().enumerate() {
            let (seed, capacity) = (10 * (case * 8 + g) as u64, past + n);
            let groups = capacity.div_ceil(4);
            let mut compressed = s.alloc_zeros::<u16>(groups * 128)?;
            let some = noise(&s, 300 * 128, seed)?;
            for i in 0..300.min(past / 4) {
                let at = i * (past / 4) / 300;
                let from = some.slice(i * 128..(i + 1) * 128);
                s.memcpy_dtod(&from, &mut compressed.slice_mut(at * 128..(at + 1) * 128))?;
            }
            caches.push(QsaCache {
                format: &BF16,
                beside: None,
                keys: noise(&s, capacity * 512, seed + 1)?.into(),
                values: noise(&s, capacity * 512, seed + 2)?.into(),
                compressed: compressed.into(),
                tail: noise(&s, 1024, seed + 3)?.into(),
                past,
                capacity,
            });
        }
        let tails = (caches.iter())
            .map(|c| Ok(s.clone_dtoh(&*c.tail)?))
            .collect::<Result<Vec<_>>>()?;
        // What the rows write lies behind all that they read. Only the tail changes in place.
        let back = |caches: &mut [QsaCache]| -> Result<()> {
            for ((cache, tail), &(past, _)) in caches.iter_mut().zip(&tails).zip(sessions) {
                cache.past = past;
                s.memcpy_htod(tail, cache.tail.write())?;
            }
            Ok(())
        };
        let place = |d: &mut StepInput, g: usize, cache: &QsaCache, at: usize, n: usize| {
            d.group(g, at, n);
            d.state(LAYER, g, &cache.pointers(&s));
            // For the MTP layer.
            d.state(0, g, &cache.pointers(&s));
            for i in 0..n {
                let (cos, sin) = rotary(cache.past + i, 1, 1e7);
                d.past[at + i] = (cache.past + i) as i32;
                d.cos[at + i].copy_from_slice(&cos);
                d.sin[at + i].copy_from_slice(&sin);
            }
        };

        let input = upload(&s, |d| {
            let mut first = 0;
            for (g, (cache, &(_, n))) in caches.iter().zip(sessions).enumerate() {
                place(d, g, cache, first, n);
                first += n;
            }
        })?;
        let regime = (gpu.ops).regime(sessions.iter().flat_map(|&(past, n)| past..past + n));
        assert_eq!(regime.stride, stride);
        let step = Step::new(&input, rows, regime);
        let got = s.clone_dtoh(&*gpu.ops.qsa_rows(&x, &w, &step, LAYER, &mut aux)?)?;

        back(&mut caches)?;
        let mut journal = gpu.ops.qsa_window_journal(rows)?;
        let window = (gpu.ops).qsa_rows_window(&x, &w, &step, LAYER, &mut aux, &mut journal)?;
        assert!(s.clone_dtoh(&*window)? == got, "{stride} as a window");
        back(&mut caches)?;
        let mut picks = s.alloc_zeros::<i32>(rows * PICKS)?;
        let sees = mtp::Sees::Own(&mut picks);
        let draft = (gpu.ops).mtp_rows(&x, &w, &step, sees, &mut aux)?;
        assert!(s.clone_dtoh(&*draft)? == got, "{stride} in the MTP layer");
        drop((window, draft, journal));
        let chosen = s.clone_dtoh(&picks)?;

        let mut row = 0;
        back(&mut caches)?;
        let one = |row: usize| -> Result<CudaSlice<u16>> {
            let mut one = s.alloc_zeros::<u16>(H)?;
            s.memcpy_dtod(&x.slice(row * H..(row + 1) * H), &mut one)?;
            Ok(one)
        };
        for (cache, &(_, n)) in caches.iter_mut().zip(sessions) {
            for _ in 0..n {
                let input = upload(&s, |d| place(d, 0, cache, 0, 1))?;
                let step = Step::new(&input, 1, gpu.ops.regime([cache.past]));
                let alone = gpu.ops.qsa_rows(&one(row)?, &w, &step, LAYER, &mut aux)?;
                let alone = s.clone_dtoh(&*alone)?;
                assert!(alone.iter().any(|v| v & 0x7fff != 0), "all zero");
                assert!(got[row * H..][..H] == alone, "{stride} row {row} alone");
                cache.past += 1;
                row += 1;
            }
        }
        let mut row = 0;
        back(&mut caches)?;
        for (cache, &(_, n)) in caches.iter_mut().zip(sessions) {
            for _ in 0..n {
                let (want, picks) = gpu.ops.qsa(&one(row)?, &w, cache)?;
                let want = s.clone_dtoh(&*want)?;
                let off = crate::replay::diff_bf16(&got[row * H..][..H], &want)?;
                assert!(off.rel_l2 < 0.01, "{stride} row {row}: {off:?}");
                // One kernel picked for the row of the step and another for the prompt.
                let mine = &chosen[row * PICKS..][..PICKS];
                assert!(mine == s.clone_dtoh(&*picks)?, "{stride} row {row}: picks");
                row += 1;
            }
        }
    }
    gpu.ctx.check_err()?;
    Ok(())
}

/// The layer against Hugging Face Transformers past 262,144 tokens, as a prompt reads and as steps do.
/// `tools/target/ref/long_attention.py` ran the library on the CPU, over the keys, the values and the
/// weights that this makes again. The library works in BF16 and rounds in other places: a group at
/// the cut may be another one, and then the output of noise is another. So the picks are judged by the
/// scores, and the outputs of the rows whose picks are the same.
#[test]
#[ignore = "requires CUDA with 4 GB free, NVRTC, and RLLM_LONG_REFERENCE, a file of long_attention.py"]
fn gpu_the_layer_matches_transformers_far_out() -> Result<()> {
    use crate::exec::AuxBranch;
    use rllm_checkpoint::safetensors::SavedTensors;
    /// Seeds of the rows, the keys and the values there.
    const SEEDS: [u64; 3] = [50, 51, 52];
    // The library moves by 0.018 if it takes FP32 for BF16. One group more or less is 0.06.
    const OUT: f64 = 0.03;
    const SWAP: f64 = 0.005;
    let path = std::env::var("RLLM_LONG_REFERENCE").expect("RLLM_LONG_REFERENCE");
    let mut file = SavedTensors::open(Path::new(&path))?;
    let ints = |bytes: Vec<u8>| -> Vec<i32> {
        let words = bytes.as_chunks::<4>().0.iter();
        words.map(|&b| i32::from_le_bytes(b)).collect()
    };
    let mut gpu = Gpu::new()?;
    let s = gpu.s.clone();
    let mut aux = AuxBranch::new(&gpu.ctx)?;
    let w = testing::qsa(&s, 0)?;
    for past in [200_000, 262_140, 524_284, LONGEST - 24] {
        let (shape, want) = file.read_bf16(&format!("{past}.out"))?;
        let want_picks = ints(file.read_raw(&format!("{past}.picks"))?.1);
        let (_, scores) = file.read_f32(&format!("{past}.scores"))?;
        let at = ints(file.read_raw(&format!("{past}.at"))?.1);
        let (_, index) = file.read_bf16(&format!("{past}.index"))?;
        let n = shape[0] as usize;
        assert_eq!((want.len(), want_picks.len()), (n * H, n * PICKS));

        let capacity = past + n;
        let mut compressed = vec![0u16; capacity.div_ceil(4) * 128];
        for (&g, key) in at.iter().zip(index.as_chunks::<128>().0) {
            compressed[g as usize * 128..][..128].copy_from_slice(key);
        }
        let mut cache = QsaCache {
            format: &BF16,
            beside: None,
            keys: noise(&s, capacity * 512, SEEDS[1])?.into(),
            values: noise(&s, capacity * 512, SEEDS[2])?.into(),
            compressed: s.clone_htod(&compressed)?.into(),
            tail: s.alloc_zeros::<u16>(TAIL_WORDS)?.into(),
            past,
            capacity,
        };
        let x = noise(&s, n * H, SEEDS[0])?;
        let judge = |what: &str, out: &[u16], picks: &[i32]| -> Result<()> {
            let (other, farthest) = swapped_groups(picks, &want_picks, &scores, past, BUDGET)?;
            let sorted = |row: &[i32]| {
                let mut row = row.to_vec();
                row.sort_unstable();
                row
            };
            let (mut alike, mut worst) = (0, 0f64);
            for i in 0..n {
                if sorted(&picks[i * PICKS..][..PICKS]) != want_picks[i * PICKS..][..PICKS] {
                    continue;
                }
                let off = diff_bf16(&out[i * H..][..H], &want[i * H..][..H])?;
                (alike, worst) = (alike + 1, worst.max(off.rel_l2));
            }
            println!(
                "TRANSFORMERS past={past} rows={n} {what}: {other} rows with another group, \
                 {farthest:.2e} of the best score from the cut at most; rel_l2 of the others \
                 {worst:.5}"
            );
            assert!(farthest <= SWAP && alike * 2 >= n, "{past} {what}: picks");
            assert!(worst <= OUT, "{past} {what}: {worst}");
            Ok(())
        };

        let (out, picks) = gpu.ops.qsa(&x, &w, &mut cache)?;
        judge(
            "as a prompt",
            &s.clone_dtoh(&*out)?,
            &s.clone_dtoh(&*picks)?,
        )?;
        drop((out, picks));

        // The same rows six at a time as steps, whose keys and groups are written again.
        s.memset_zeros(cache.tail.write())?;
        let (mut out, mut picks) = (Vec::new(), Vec::new());
        for from in (0..n).step_by(6) {
            let input = upload(&s, |d: &mut StepInput| {
                d.group(0, 0, 6);
                d.state(0, 0, &cache.pointers(&s));
                for i in 0..6 {
                    let (cos, sin) = rotary(past + from + i, 1, 1e7);
                    d.past[i] = (past + from + i) as i32;
                    d.cos[i].copy_from_slice(&cos);
                    d.sin[i].copy_from_slice(&sin);
                }
            })?;
            let step = Step::new(&input, 6, gpu.ops.regime(past + from..past + from + 6));
            let mut rows = s.alloc_zeros::<u16>(6 * H)?;
            s.memcpy_dtod(&x.slice(from * H..(from + 6) * H), &mut rows)?;
            let mut mine = s.alloc_zeros::<i32>(6 * PICKS)?;
            let sees = mtp::Sees::Own(&mut mine);
            let got = gpu.ops.mtp_rows(&rows, &w, &step, sees, &mut aux)?;
            out.extend(s.clone_dtoh(&*got)?);
            picks.extend(s.clone_dtoh(&mine)?);
        }
        judge("as steps", &out, &picks)?;
    }
    gpu.ctx.check_err()?;
    Ok(())
}
