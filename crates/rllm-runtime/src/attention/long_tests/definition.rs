//! The selection and the scores of a decode step against definitions that share nothing with the
//! kernels nor with the other tests: the picks by a threshold and not by a sort, the scores in F64.
//!
use super::*;

/// A score counts by its bits when it is above zero, else as zero. NaN is not above zero.
fn rank(score: f32) -> u32 {
    if score > 0. { score.to_bits() } else { 0 }
}

/// The 512th largest score is the cut: all that is above it, then the first groups at it. `valid`
/// counts the tokens of the session.
fn by_threshold(row: &[f32], valid: usize) -> Vec<i32> {
    let groups = valid / 4;
    assert_eq!(row.len(), groups);
    let mut taken: Vec<usize> = (0..groups).collect();
    if groups > BUDGET / 4 {
        let mut ranks: Vec<u32> = row.iter().map(|&v| rank(v)).collect();
        let (_, &mut cut, _) = ranks.select_nth_unstable_by(BUDGET / 4 - 1, |a, b| b.cmp(a));
        let mut equal = BUDGET / 4 - row.iter().filter(|&&v| rank(v) > cut).count();
        taken.retain(|&g| {
            let at = rank(row[g]) == cut && equal > 0;
            equal -= usize::from(at);
            at || rank(row[g]) > cut
        });
        assert_eq!(taken.len(), BUDGET / 4);
    }
    let mut picks = vec![-1; PICKS];
    for (to, g) in picks.chunks_mut(4).zip(taken) {
        to.copy_from_slice(&[0, 1, 2, 3].map(|c| (g * 4 + c) as i32));
    }
    for c in 0..valid % 4 {
        picks[BUDGET + c] = (groups * 4 + c) as i32;
    }
    picks
}

const KINDS: usize = 16;
/// Groups that a second level looks at together.
const PART: usize = 32_768;

/// Scores that are hard to cut: ties over the ends of slices and parts, winners in one place, and
/// values that differ in their last bits.
fn hard(groups: usize, kind: usize, seed: u64) -> Vec<f32> {
    let mut word = words(seed ^ 0x55aa);
    let unit = |r: u32| r as f32 / 2f32.powi(31);
    let mut low: Vec<f32> = (0..groups).map(|_| unit(word())).collect();
    let parts = groups.div_ceil(PART);
    // All equal but for so many winners at the end.
    let end = |n: usize| (0..groups).map(move |g| [1., 2.][usize::from(g + n >= groups)]);
    match kind {
        // Four heads, half of them zero.
        0 => (0..groups)
            .map(|_| (0..4).map(|_| (unit(word()) - 0.5).max(0.)).sum())
            .collect(),
        1..=5 => end([1, 3, 511, 512, 513][kind - 1]).collect(),
        // 700 winners in the last slice, or as many as it has.
        6 => {
            let at = (groups.saturating_sub(1) / 4096) * 4096;
            for (i, v) in low[at..].iter_mut().take(700).enumerate() {
                *v = 3. + (i * 7 % 700) as f32;
            }
            low
        }
        // 5,000 all over one part, many of them equal.
        7 => {
            let at = (word() as usize % parts.max(1)) * PART;
            let len = PART.min(groups.saturating_sub(at));
            for _ in 0..if len > 0 { 5000 } else { 0 } {
                low[at + word() as usize % len] = 2. + (word() % 40) as f32;
            }
            low
        }
        // A run of equal ones over the end of a part, where the cut falls, and 300 above it.
        8 | 9 => {
            low.iter_mut().for_each(|v| *v *= 0.5);
            let end = match groups > PART + 600 {
                true => (1 + word() as usize % (parts - 1).max(1)) * PART,
                false => groups / 2,
            };
            let before = [100, 500][kind - 8];
            for v in low.iter_mut().skip(end.saturating_sub(before)).take(1000) {
                *v = 1.;
            }
            for _ in 0..300.min(groups) {
                low[word() as usize % groups] = 5.;
            }
            low
        }
        // NaN of either sign, infinities, the smallest and the largest, and two neighbours.
        10 => {
            const ODD: [u32; 12] = [
                0x7fc0_0000,
                0xffc0_0000,
                0x7f80_0001,
                0xff80_0000,
                0x7f80_0000,
                0x7f7f_ffff,
                0x0000_0001,
                0x8000_0000,
                0,
                0x8000_0001,
                0x3f80_0000,
                0x3f80_0001,
            ];
            let odd = |_| f32::from_bits(ODD[word() as usize % 12]);
            (0..groups).map(odd).collect()
        }
        // Fewer than 512 above zero: the first zeros fill up.
        11 => (0..groups)
            .map(|_| f32::from(word() as usize % groups < 200))
            .collect(),
        // Neighbours in their bits: the search goes to its last step.
        12 => (0..groups)
            .map(|_| f32::from_bits(0x3f80_0000 + word() % 1500))
            .collect(),
        // From the smallest to the largest that a float holds.
        13 => (0..groups)
            .map(|_| f32::from_bits(word() % 0x7f80_0001))
            .collect(),
        // The end of every slice is good, all alike.
        14 => (0..groups)
            .map(|g| [0.5, 1.][usize::from(g % 4096 >= 4096 - 9)])
            .collect(),
        // The second half is good, all alike.
        _ => (0..groups)
            .map(|g| [1., 2.][usize::from(g * 2 >= groups)])
            .collect(),
    }
}

/// One step of these sessions, each the position of its token and its scores: every row against the
/// definition, and the kernel of a prompt too. Nothing beside the rows is written.
fn check(gpu: &Gpu, rows: &[(usize, Vec<f32>)], what: &str) -> Result<()> {
    let s = &gpu.s;
    let past: Vec<usize> = rows.iter().map(|r| r.0).collect();
    let (input, regime) = gpu.step(&past)?;
    // What follows the groups of a row was never written.
    let mut all = vec![f32::from_bits(POISON as u32); rows.len() * regime.stride];
    for (to, (_, row)) in all.chunks_mut(regime.stride).zip(rows) {
        to[..row.len()].copy_from_slice(row);
    }
    let scores = s.clone_htod(&all)?;
    let room = rows.len() * best_len(regime.stride);
    let mut best = s.clone_htod(&vec![POISON; room + GUARD])?;
    let mut picks = s.clone_htod(&vec![POISON; rows.len() * PICKS + GUARD])?;
    let step = Step::new(&input, rows.len(), regime);
    (gpu.ops).select_rows(&scores, &mut best, &mut picks, &step)?;
    let best = s.clone_dtoh(&best)?;
    assert!(best[room..].iter().all(|&v| v == POISON), "{what}: best");
    let got = s.clone_dtoh(&picks)?;
    let (got, behind) = got.split_at(rows.len() * PICKS);
    assert!(behind.iter().all(|&v| v == POISON), "{what}: picks");
    for (i, (got, (past, row))) in got.chunks(PICKS).zip(rows).enumerate() {
        let (want, groups) = (by_threshold(row, past + 1), row.len());
        assert!(got == want, "{what} row {i}, {groups} groups");
        if groups > BUDGET / 4 {
            let row = s.clone_htod(row)?;
            let mut picks = s.clone_htod(&vec![POISON; PICKS])?;
            gpu.select_prompt(&row, &mut picks, *past)?;
            assert!(s.clone_dtoh(&picks)? == want, "{what} row {i}: a prompt");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_the_selection_is_its_definition() -> Result<()> {
    let gpu = Gpu::new()?;
    // Around the ends of all parts, up to the last group there is.
    let mut lengths = vec![513, 1024, 1025, 8191, 8192, 8193, 12_289, 40_000];
    let near = [-1, 0, 1, 3, 511, 512, 513, 4095, 4096, 4097];
    let ends = (PART..=LONGEST / 4).step_by(PART);
    let all = ends.flat_map(|end| near.map(|d| end.saturating_add_signed(d)));
    lengths.extend(all.filter(|&groups| groups <= LONGEST / 4));
    // Every kind at every length, together and alone.
    for (i, &groups) in lengths.iter().enumerate() {
        let row = |kind| {
            let past = groups * 4 - 1 + (i + kind) % 4;
            (past, hard(groups, kind, (i * 100 + kind) as u64))
        };
        let rows: Vec<_> = (0..KINDS).map(row).collect();
        check(&gpu, &rows, &format!("all of {groups}"))?;
        check(&gpu, &[row(i % KINDS)], &format!("one of {groups}"))?;
    }
    // Sessions of any lengths in one step, the longest the first, the last or in the middle.
    lengths.sort_unstable();
    let mut word = words(4711);
    for case in 0..150 {
        let longest = lengths[lengths.len() - 1 - case % 60];
        let n = 1 + word() as usize % 16;
        let at = [0, n - 1, n / 2][case % 3];
        let rows: Vec<_> = (0..n)
            .map(|i| {
                let groups = match (i == at, word() % 5) {
                    (true, _) => longest,
                    (_, 0) => word() as usize % 600,
                    (_, 1) => 1 + word() as usize % 9000,
                    (_, 2) => lengths[word() as usize % lengths.len()].min(longest),
                    _ => 1 + word() as usize % longest,
                };
                // One token at least, and no more than the session holds.
                let valid = (groups * 4 + word() as usize % 4).clamp(1, LONGEST);
                let kind = word() as usize % KINDS;
                (valid - 1, hard(valid / 4, kind, word().into()))
            })
            .collect();
        check(&gpu, &rows, &format!("case {case} of {n}"))?;
    }
    gpu.ctx.check_err()?;
    Ok(())
}

/// The sum over four heads of the positive part of the product of query and key, by the kernel of a
/// step and by that of a prompt.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_the_scores_far_out_are_their_definition() -> Result<()> {
    let gpu = Gpu::new()?;
    let s = &gpu.s;
    let float = |v: u16| f64::from(f32::from_bits(u32::from(v) << 16));
    for past in [262_139, 262_144, 524_288, LONGEST - 4] {
        let groups = (past + 4) / 4;
        let keys = noise(s, groups * 128, past as u64)?;
        let queries = noise(s, 4 * 512, 3)?;
        let (input, rows, regime) = score_step(&gpu, &[(past, 4)], std::slice::from_ref(&keys))?;
        let mut scores = s.clone_htod(&vec![-1f32; rows * regime.stride])?;
        let step = Step::new(&input, rows, regime);
        (gpu.ops).score_rows(&queries, &mut scores, &step, &step.state(0))?;
        let as_step = s.clone_dtoh(&scores)?;
        let as_prompt = score_prompt(&gpu, &queries, &keys, past)?;
        let (keys, queries) = (s.clone_dtoh(&keys)?, s.clone_dtoh(&queries)?);
        let mut worst = 0f64;
        for row in 0..4 {
            let full = (past + row + 1) / 4;
            // Some of all groups, and all of the last ones.
            for g in (0..full).step_by(97).chain(full - 700..full) {
                let head = |h: usize| -> f64 {
                    let query = &queries[row * 512 + h * 128..][..128];
                    let products = query.iter().zip(&keys[g * 128..]);
                    products.map(|(&q, &k)| float(q) * float(k)).sum()
                };
                let want: f64 = (0..4).map(|h| head(h).max(0.)).sum();
                for got in [
                    as_step[row * regime.stride + g],
                    as_prompt[row * groups + g],
                ] {
                    worst = worst.max((f64::from(got) - want).abs());
                }
            }
            let behind = &as_step[row * regime.stride..][full..regime.stride];
            assert!(behind.iter().all(|&v| v == -1.), "past {past} row {row}");
        }
        println!("SCORES past={past}: at most {worst:.1e} from the definition");
        assert!(worst < 1e-4);
    }
    gpu.ctx.check_err()?;
    Ok(())
}
