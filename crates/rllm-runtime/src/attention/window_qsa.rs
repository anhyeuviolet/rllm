use cudarc::driver::{CudaFunction, CudaModule};
use std::sync::Arc;

use crate::Result;
#[cfg(test)]
use crate::workspace;

pub(crate) const JOURNAL_WORDS: usize = 1024 + 128;

pub(crate) struct WindowQsa {
    pub(crate) index_rows: CudaFunction,
    pub(crate) commit_rows: CudaFunction,
}

impl WindowQsa {
    pub(crate) fn new(module: Arc<CudaModule>) -> Result<Self> {
        Ok(Self {
            index_rows: module.load_function("qsa_index_window_rows")?,
            commit_rows: module.load_function("qsa_commit_rows")?,
        })
    }

    #[cfg(test)]
    pub(crate) fn journal(
        stream: &Arc<cudarc::driver::CudaStream>,
        rows: usize,
    ) -> Result<workspace::Scratch<u16>> {
        workspace::uninit(stream, rows * JOURNAL_WORDS)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        attention::{
            self, AttentionOps, QsaCache, QsaWeights, format_replay::OneLayer, token_words,
        },
        exec::AuxBranch,
        kv_format::{BF16, FP4, FP4B, FP8},
        step::{
            Step,
            testing::{noise, upload},
        },
    };
    use cudarc::driver::{CudaContext, CudaFunction, LaunchConfig, PushKernelArg};
    use sha2::{Digest, Sha256};
    use std::{rc::Rc, time::Instant};

    const CAPACITY: usize = 4112;
    const PASTS: [usize; 16] = [
        40, 41, 42, 43, 254, 255, 256, 257, 2045, 2046, 2047, 2048, 4098, 4099, 4100, 4101,
    ];

    fn copy_cache(
        ops: &AttentionOps,
        stream: &Arc<cudarc::driver::CudaStream>,
        from: &QsaCache,
    ) -> crate::Result<QsaCache> {
        let mut to = ops.qsa_cache(from.capacity)?;
        for (dst, src) in [
            (&mut to.keys, &from.keys),
            (&mut to.values, &from.values),
            (&mut to.compressed, &from.compressed),
            (&mut to.tail, &from.tail),
        ] {
            stream.memcpy_dtod(&**src, dst.write())?;
        }
        to.past = from.past;
        Ok(to)
    }

    fn copy_paged(
        one: &OneLayer,
        from: &QsaCache,
    ) -> crate::Result<(Rc<crate::kv::SessionPages>, QsaCache)> {
        let pages = one.kv.open(from.capacity)?;
        pages.grow(from.capacity)?;
        let mut to = one.ops.qsa_cache_paged(from.capacity, 0, &pages)?;
        let s = &one.ops.stream;
        for (dst, src) in [
            (&mut to.keys, &from.keys),
            (&mut to.values, &from.values),
            (&mut to.compressed, &from.compressed),
            (&mut to.tail, &from.tail),
        ] {
            s.memcpy_dtod(&**src, dst.write())?;
        }
        if let (Some(dst), Some(src)) = (&mut to.beside, &from.beside) {
            s.memcpy_dtod(&**src, dst.write())?;
        }
        to.past = from.past;
        Ok((pages, to))
    }

    fn overwrite_after(
        stream: &Arc<cudarc::driver::CudaStream>,
        cache: &mut QsaCache,
        past: usize,
    ) -> crate::Result<()> {
        // NaN: as numbers, as codes with a scale, and as a scale of FP4.
        let pattern = if cache.format == &BF16 {
            0x7fc0
        } else {
            0x7f7f
        };
        let (words, beside) = token_words(cache.format);
        let fill = |array: &mut crate::workspace::Scratch<u16>, from: usize| {
            let mut dst = array.write().slice_mut(from..);
            stream.memcpy_htod(&vec![pattern; dst.len()], &mut dst)
        };
        fill(&mut cache.keys, past * words)?;
        fill(&mut cache.values, past * words)?;
        if let Some(array) = &mut cache.beside {
            fill(array, past * beside)?;
        }
        fill(&mut cache.compressed, past.div_ceil(4) * 128)?;
        Ok(())
    }

    fn rows_slice(
        stream: &Arc<cudarc::driver::CudaStream>,
        x: &cudarc::driver::CudaSlice<u16>,
        from: usize,
        rows: usize,
    ) -> crate::Result<cudarc::driver::CudaSlice<u16>> {
        let mut out = stream.alloc_zeros(rows * 2048)?;
        stream.memcpy_dtod(&x.slice(from * 2048..(from + rows) * 2048), &mut out)?;
        Ok(out)
    }

    fn digest(
        stream: &Arc<cudarc::driver::CudaStream>,
        cache: &QsaCache,
    ) -> crate::Result<Vec<u8>> {
        let mut hash = Sha256::new();
        cache.digest(stream, &mut hash)?;
        Ok(hash.finalize().to_vec())
    }

    fn input(
        stream: &Arc<cudarc::driver::CudaStream>,
        cache: &QsaCache,
        past: usize,
        rows: usize,
        count: usize,
    ) -> crate::Result<cudarc::driver::CudaSlice<u8>> {
        crate::step::testing::upload(stream, |d| {
            d.group(0, 0, count);
            d.state(3, 0, &cache.pointers(stream));
            for i in 0..rows {
                let (cos, sin) = attention::rotary(past + i, 1, 1e7);
                d.past[i] = (past + i) as i32;
                d.cos[i].copy_from_slice(&cos);
                d.sin[i].copy_from_slice(&sin);
            }
        })
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_qsa_window_journal_commits_selected_rows_bit_exact() -> crate::Result<()> {
        let ctx = CudaContext::new(0)?;
        // SAFETY: the test joins its auxiliary work before reading device results.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let mut ops = AttentionOps::new(stream.clone(), &attention::testing::config()?)?;
        let weights: QsaWeights = attention::testing::qsa(&stream, 700)?;
        let mut aux = AuxBranch::new(&ctx)?;
        let mut seed = ops.qsa_cache(64)?;
        ops.qsa(&noise(&stream, 40 * 2048, 701)?, &weights, &mut seed)?;
        seed.past = 40;

        let mut window = copy_cache(&ops, &stream, &seed)?;
        let full = copy_cache(&ops, &stream, &seed)?;
        let mut accepted = copy_cache(&ops, &stream, &seed)?;
        let x = noise(&stream, 4 * 2048, 702)?;
        let window_input = input(&stream, &window, 40, 4, 4)?;
        let full_input = input(&stream, &full, 40, 4, 4)?;
        let regime = ops.regime([40, 41, 42, 43]);
        let window_step = Step::new(&window_input, 4, regime);
        let full_step = Step::new(&full_input, 4, regime);
        let mut journal = ops.qsa_window_journal(4)?;
        let got = stream.clone_dtoh(&*ops.qsa_rows_window(
            &x,
            &weights,
            &window_step,
            3,
            &mut aux,
            &mut journal,
        )?)?;
        let want = stream.clone_dtoh(&*ops.qsa_rows(&x, &weights, &full_step, 3, &mut aux)?)?;
        assert_eq!(got, want, "window output differs from ordinary QSA rows");

        let accepted_input = input(&stream, &accepted, 40, 4, 2)?;
        let accepted_step = Step::new(&accepted_input, 2, ops.regime([40, 41]));
        let mut xk = stream.alloc_zeros::<u16>(2 * 2048)?;
        stream.memcpy_dtod(&x.slice(..2 * 2048), &mut xk)?;
        ops.qsa_rows(&xk, &weights, &accepted_step, 3, &mut aux)?;

        window.past = 42;
        let without_commit = digest(&stream, &window)?;
        window.past = 40;
        let commit_input = input(&stream, &window, 40, 4, 2)?;
        let commit_step = Step::new(&commit_input, 4, regime);
        ops.qsa_commit_rows(&commit_step, 3, &journal)?;
        window.past = 42;
        accepted.past = 42;
        assert_ne!(without_commit, digest(&stream, &accepted)?);
        assert_eq!(digest(&stream, &window)?, digest(&stream, &accepted)?);
        ctx.check_err()?;
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_qsa_window_matrix_matches_rows_and_commit() -> crate::Result<()> {
        let ctx = CudaContext::new(0)?;
        // SAFETY: all work is joined before a device result is read.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let config = attention::testing::config()?;
        let mut aux = AuxBranch::new(&ctx)?;
        for (format, format_no) in [(&BF16, 0u64), (&FP8, 1), (&FP4, 2), (&FP4B, 3)] {
            // One attention module, including its window module, is compiled for this format.
            let mut one = OneLayer::new(&stream, &config, format, 16, CAPACITY)?;
            let weights = attention::testing::qsa(&stream, 700 + format_no)?;
            let mut source = one.open()?;
            source.0.grow(CAPACITY)?;
            let mut at = 0;
            let mut regimes = [false; 4];
            let mut different = 0;
            let mut hand = 0;
            for (case, &past) in PASTS.iter().enumerate() {
                let n_prompt = past - at;
                if n_prompt > 0 {
                    one.ops.qsa(
                        &noise(
                            &stream,
                            n_prompt * 2048,
                            10_000 + format_no * 100 + case as u64,
                        )?,
                        &weights,
                        &mut source.1,
                    )?;
                }
                at = past;
                assert_eq!(source.1.past, past);
                let (_, base) = copy_paged(&one, &source.1)?;

                for n in 1..=4 {
                    let regime = one.ops.regime(past..past + n);
                    regimes[0] |= regime.small;
                    regimes[1] |= regime.split;
                    regimes[2] |= regime.scalar;
                    regimes[3] |= regime.mma;
                    let x = noise(
                        &stream,
                        n * 2048,
                        20_000 + format_no * 10_000 + (case * 10 + n) as u64,
                    )?;
                    let (_, mut window) = copy_paged(&one, &base)?;
                    let (_, mut full) = copy_paged(&one, &base)?;
                    let mut journal = one.ops.qsa_window_journal(n)?;
                    let window_input = input(&stream, &window, past, n, n)?;
                    let full_input = input(&stream, &full, past, n, n)?;
                    let window_step = Step::new(&window_input, n, regime);
                    let full_step = Step::new(&full_input, n, regime);
                    let got = stream.clone_dtoh(&*one.ops.qsa_rows_window(
                        &x,
                        &weights,
                        &window_step,
                        3,
                        &mut aux,
                        &mut journal,
                    )?)?;
                    let want = stream
                        .clone_dtoh(&*one.ops.qsa_rows(&x, &weights, &full_step, 3, &mut aux)?)?;
                    assert_eq!(got, want, "{format} output at past={past}, n={n}");
                    window.past = past + n;
                    full.past = past + n;

                    for k in 1..=n {
                        // A stale digest is required when the accepted and final rows leave
                        // different tails or compressed open groups. If both positions leave the
                        // same group and remainder, those two pieces are equal anyway. With
                        // 1 <= k <= n <= 4, that equality can only be k == n in this matrix.
                        let same_open =
                            (past + k) / 4 == (past + n) / 4 && (past + k) % 4 == (past + n) % 4;
                        let must_differ = !same_open;
                        hand += usize::from(k < n && must_differ);
                        let (_, mut without) = copy_paged(&one, &window)?;
                        without.past = past + k;
                        let without_digest = digest(&stream, &without)?;

                        let (_, mut committed) = copy_paged(&one, &window)?;
                        let commit_input = input(&stream, &committed, past, n, k)?;
                        let commit_step = Step::new(&commit_input, n, regime);
                        one.ops.qsa_commit_rows(&commit_step, 3, &journal)?;
                        committed.past = past + k;

                        let (_, mut accepted) = copy_paged(&one, &base)?;
                        let accepted_input = input(&stream, &accepted, past, k, k)?;
                        let accepted_step =
                            Step::new(&accepted_input, k, one.ops.regime(past..past + k));
                        let accepted_x = rows_slice(&stream, &x, 0, k)?;
                        one.ops
                            .qsa_rows(&accepted_x, &weights, &accepted_step, 3, &mut aux)?;
                        accepted.past = past + k;
                        let accepted_digest = digest(&stream, &accepted)?;
                        if must_differ {
                            assert_ne!(
                                without_digest, accepted_digest,
                                "{format} stale digest at past={past}, n={n}, k={k}"
                            );
                        } else {
                            assert_eq!(
                                without_digest, accepted_digest,
                                "{format} unnecessary stale digest at past={past}, n={n}, k={k}"
                            );
                        }
                        assert_eq!(
                            digest(&stream, &committed)?,
                            accepted_digest,
                            "{format} commit digest at past={past}, n={n}, k={k}"
                        );
                        different += usize::from(without_digest != accepted_digest);

                        // Poison only the committed cache. A continuation that reads stale
                        // committed data would expose the BF16 NaN pattern below.
                        overwrite_after(&stream, &mut committed, past + k)?;
                        for extra in 0..6 {
                            let position = past + k + extra;
                            let one_x = noise(
                                &stream,
                                2048,
                                30_000
                                    + format_no * 10_000
                                    + (case * 100 + n * 10 + k + extra) as u64,
                            )?;
                            let committed_input = input(&stream, &committed, position, 1, 1)?;
                            let accepted_input = input(&stream, &accepted, position, 1, 1)?;
                            let committed_step = Step::new(
                                &committed_input,
                                1,
                                one.ops.regime(position..position + 1),
                            );
                            let accepted_step = Step::new(
                                &accepted_input,
                                1,
                                one.ops.regime(position..position + 1),
                            );
                            let got = stream.clone_dtoh(&*one.ops.qsa_rows(
                                &one_x,
                                &weights,
                                &committed_step,
                                3,
                                &mut aux,
                            )?)?;
                            let want = stream.clone_dtoh(&*one.ops.qsa_rows(
                                &one_x,
                                &weights,
                                &accepted_step,
                                3,
                                &mut aux,
                            )?)?;
                            assert!(
                                got.iter().all(|&w| (w & 0x7fff) <= 0x7f80),
                                "{format} continuation produced a BF16 NaN at past={past}, n={n}, k={k}, extra={extra}"
                            );
                            assert!(
                                want.iter().all(|&w| (w & 0x7fff) <= 0x7f80),
                                "{format} control continuation produced a BF16 NaN at past={past}, n={n}, k={k}, extra={extra}"
                            );
                            assert_eq!(
                                got, want,
                                "{format} continuation at past={past}, n={n}, k={k}, extra={extra}"
                            );
                            committed.past = position + 1;
                            accepted.past = position + 1;
                        }
                    }
                }
            }
            assert_eq!(hand, 96, "{format} hand-computed stale digest count");
            assert_eq!(different, hand, "{format} stale digest count");
            println!(
                "QSA WINDOW REGIMES {format}: small={} split={} scalar={} mma={} stale_digests={hand}",
                regimes[0], regimes[1], regimes[2], regimes[3]
            );
            assert!(
                regimes.into_iter().all(|seen| seen),
                "{format} did not run every regime"
            );

            drop(source);
            let parts = [
                (40usize, 1usize, 1usize),
                (41, 3, 1),
                (42, 4, 4),
                (43, 2, 1),
            ];
            let mut bases = Vec::new();
            for (session, &(past, _, _)) in parts.iter().enumerate() {
                let (pages, mut cache) = one.open()?;
                pages.grow(CAPACITY)?;
                one.ops.qsa(
                    &noise(
                        &stream,
                        past * 2048,
                        40_000 + format_no * 100 + session as u64,
                    )?,
                    &weights,
                    &mut cache,
                )?;
                bases.push((pages, cache));
            }
            let rows: usize = parts.iter().map(|(_, n, _)| n).sum();
            let regime = one
                .ops
                .regime(parts.iter().flat_map(|&(past, n, _)| past..past + n));
            let x = noise(&stream, rows * 2048, 41_000 + format_no)?;
            let clone_set = |one: &OneLayer, bases: &[(Rc<crate::kv::SessionPages>, QsaCache)]| {
                bases
                    .iter()
                    .map(|(_, cache)| copy_paged(one, cache))
                    .collect::<crate::Result<Vec<_>>>()
            };
            let mut windows = clone_set(&one, &bases)?;
            let mut alone = clone_set(&one, &bases)?;
            let multi_input = |caches: &[(Rc<crate::kv::SessionPages>, QsaCache)],
                               counts: &[usize]| {
                upload(&stream, |d| {
                    let mut first = 0;
                    for (g, ((_, cache), &(_, n, _))) in caches.iter().zip(&parts).enumerate() {
                        d.group(g, first, counts[g]);
                        d.state(3, g, &cache.pointers(&stream));
                        for i in 0..n {
                            let (cos, sin) = attention::rotary(parts[g].0 + i, 1, 1e7);
                            d.past[first + i] = (parts[g].0 + i) as i32;
                            d.cos[first + i].copy_from_slice(&cos);
                            d.sin[first + i].copy_from_slice(&sin);
                        }
                        first += n;
                    }
                })
            };
            let mut journal = one.ops.qsa_window_journal(rows)?;
            let window_input = multi_input(&windows, &parts.map(|(_, n, _)| n))?;
            let window_step = Step::new(&window_input, rows, regime);
            let got = stream.clone_dtoh(&*one.ops.qsa_rows_window(
                &x,
                &weights,
                &window_step,
                3,
                &mut aux,
                &mut journal,
            )?)?;
            let mut first = 0;
            for (g, &(_, n, _)) in parts.iter().enumerate() {
                for i in 0..n {
                    let position = parts[g].0 + i;
                    let alone_input = input(&stream, &alone[g].1, position, 1, 1)?;
                    let alone_step =
                        Step::new(&alone_input, 1, one.ops.regime(position..position + 1));
                    let alone_x = rows_slice(&stream, &x, first + i, 1)?;
                    let want = stream.clone_dtoh(&*one.ops.qsa_rows(
                        &alone_x,
                        &weights,
                        &alone_step,
                        3,
                        &mut aux,
                    )?)?;
                    let got_row = &got[(first + i) * 2048..(first + i + 1) * 2048];
                    if got_row != want {
                        let at = got_row
                            .iter()
                            .zip(&want)
                            .position(|(a, b)| a != b)
                            .unwrap_or(usize::MAX);
                        panic!(
                            "{format} multi-session output {g} row {i} differs at {at}, lengths {} and {}",
                            got_row.len(),
                            want.len()
                        );
                    }
                    alone[g].1.past = position + 1;
                }
                first += n;
            }
            let mut accepted = clone_set(&one, &bases)?;
            let commit_input = multi_input(&windows, &parts.map(|(_, _, k)| k))?;
            let commit_step = Step::new(&commit_input, rows, regime);
            one.ops.qsa_commit_rows(&commit_step, 3, &journal)?;
            first = 0;
            for (g, &(past, n, k)) in parts.iter().enumerate() {
                windows[g].1.past = past + k;
                let accepted_input = input(&stream, &accepted[g].1, past, k, k)?;
                let accepted_step = Step::new(&accepted_input, k, one.ops.regime(past..past + k));
                let accepted_x = rows_slice(&stream, &x, first, k)?;
                one.ops
                    .qsa_rows(&accepted_x, &weights, &accepted_step, 3, &mut aux)?;
                accepted[g].1.past = past + k;
                assert_eq!(
                    digest(&stream, &windows[g].1)?,
                    digest(&stream, &accepted[g].1)?,
                    "{format} multi-session commit {g}"
                );
                first += n;
            }
        }
        ctx.check_err()?;
        Ok(())
    }

    fn launch_index(
        function: &CudaFunction,
        stream: &Arc<cudarc::driver::CudaStream>,
        index: &cudarc::driver::CudaSlice<u16>,
        weights: &QsaWeights,
        step: &Step<'_>,
        eps: &f32,
        journal: Option<&mut crate::workspace::Scratch<u16>>,
    ) -> crate::Result<()> {
        let mut call = stream.launch_builder(function);
        let input = step.input();
        let state_view = step.state(3);
        call.arg(index)
            .arg(&*weights.ikn)
            .arg(&input)
            .arg(&state_view);
        if let Some(journal) = journal {
            call.arg(journal.write());
        }
        call.arg(eps);
        let config = LaunchConfig {
            grid_dim: (step.rows as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        // SAFETY: this matches qsa_index_rows and qsa_index_window_rows' fixed ABI.
        unsafe { call.launch(config)? };
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA and NVRTC"]
    fn gpu_qsa_window_index_medians() -> crate::Result<()> {
        let ctx = CudaContext::new(0)?;
        // SAFETY: each timing sample synchronizes before its host timestamp is read.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let config = attention::testing::config()?;
        let mut one = OneLayer::new(&stream, &config, &BF16, 4, CAPACITY)?;
        let weights = attention::testing::qsa(&stream, 77)?;
        for sessions in [1usize, 4] {
            let parts: Vec<_> = (0..sessions).map(|g| (40 + g, 4)).collect();
            let mut caches = Vec::new();
            for (g, &(past, _)) in parts.iter().enumerate() {
                let (pages, mut cache) = one.open()?;
                pages.grow(CAPACITY)?;
                one.ops.qsa(
                    &noise(&stream, past * 2048, 80 + g as u64)?,
                    &weights,
                    &mut cache,
                )?;
                caches.push((pages, cache));
            }
            let rows = sessions * 4;
            let input = upload(&stream, |d| {
                let mut first = 0;
                for (g, ((_, cache), &(past, n))) in caches.iter().zip(&parts).enumerate() {
                    d.group(g, first, n);
                    d.state(3, g, &cache.pointers(&stream));
                    for i in 0..n {
                        let (cos, sin) = attention::rotary(past + i, 1, 1e7);
                        d.past[first + i] = (past + i) as i32;
                        d.cos[first + i].copy_from_slice(&cos);
                        d.sin[first + i].copy_from_slice(&sin);
                    }
                    first += n;
                }
            })?;
            let step = Step::new(
                &input,
                rows,
                one.ops.regime(parts.iter().flat_map(|&(p, n)| p..p + n)),
            );
            let index = noise(&stream, rows * 640, 91)?;
            let mut journal = one.ops.qsa_window_journal(rows)?;
            let window_fn = one.ops.window_qsa_module()?.index_rows.clone();
            let plain_fn = one.ops.qsa_index_rows.clone();
            let eps = one.ops.eps;
            let sample = |f: &CudaFunction,
                          journal: Option<&mut crate::workspace::Scratch<u16>>|
             -> crate::Result<u128> {
                let start = Instant::now();
                launch_index(f, &stream, &index, &weights, &step, &eps, journal)?;
                stream.synchronize()?;
                Ok(start.elapsed().as_nanos())
            };
            let mut plain = Vec::with_capacity(200);
            let mut window = Vec::with_capacity(200);
            let mut commit = Vec::with_capacity(200);
            for _ in 0..200 {
                plain.push(sample(&plain_fn, None)?);
                window.push(sample(&window_fn, Some(&mut journal))?);
                let start = Instant::now();
                one.ops.qsa_commit_rows(&step, 3, &journal)?;
                stream.synchronize()?;
                commit.push(start.elapsed().as_nanos());
            }
            plain.sort_unstable();
            window.sort_unstable();
            commit.sort_unstable();
            println!(
                "QSA WINDOW MEDIAN sessions={sessions} index_ns={} journal_ns={} commit_ns={}",
                plain[100], window[100], commit[100]
            );
        }
        ctx.check_err()?;
        Ok(())
    }
}
