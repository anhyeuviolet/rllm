use rllm_checkpoint::fp8::bf16_to_f32;
use rllm_runtime::{
    Result, RuntimeError,
    model::{CHUNK, DEFAULT_POSITIONS, LIMITS, Model, limits_for},
    replay::diff_bf16,
    workspace,
};
use std::{fs, path::Path};

const USAGE: &str = "rllm-first-token CHECKPOINT MANIFEST_DIR IDS.json OUTPUT_DIR \
[--resident] [--dump-layer] [--check-cache] | [--resident] --greedy STEPS [--count-allocations] \
| [--resident] --forced";

struct Flags {
    resident: bool,
    dump: bool,
    check: bool,
    count: bool,
    forced: bool,
    greedy: Option<usize>,
}

fn parse(args: &[String]) -> Option<Flags> {
    let mut flags = Flags {
        resident: false,
        dump: false,
        check: false,
        count: false,
        forced: false,
        greedy: None,
    };
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--resident" => flags.resident = true,
            "--dump-layer" => flags.dump = true,
            "--check-cache" => flags.check = true,
            "--count-allocations" => flags.count = true,
            "--forced" => flags.forced = true,
            "--greedy" => {
                flags.greedy = Some(
                    args.next()?
                        .parse()
                        .ok()
                        .filter(|n| (3..=128).contains(n))?,
                );
            }
            _ => return None,
        }
    }
    // The modes write different products and must not be mixed.
    let valid = match (flags.greedy, flags.forced) {
        (Some(_), forced) => !flags.dump && !flags.check && !forced,
        (None, true) => !flags.dump && !flags.check && !flags.count,
        (None, false) => !flags.count,
    };
    valid.then_some(flags)
}
fn save(path: &Path, data: &[u16]) -> Result<()> {
    fs::write(
        path,
        data.iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    Ok(())
}

fn top2(logits: &[u16]) -> Result<[(usize, f32); 2]> {
    let mut best = [(0, f32::NEG_INFINITY); 2];
    if logits.len() != 248320 {
        return Err(RuntimeError::Invalid("invalid vocabulary length".into()));
    }
    for (id, &x) in logits.iter().enumerate() {
        let value = bf16_to_f32(x);
        if !value.is_finite() {
            return Err(RuntimeError::Verification(format!("nonfinite logit {id}")));
        }
        if value > best[0].1 {
            best[1] = best[0];
            best[0] = (id, value);
        } else if value > best[1].1 {
            best[1] = (id, value);
        }
    }
    Ok(best)
}

/// Feed every chosen token back for `steps` tokens per prompt and write the sequences.
/// The first decode step builds the one-token multiplication plans, so counting starts after it.
fn greedy(
    model: &mut Model<'_>,
    ids: Vec<Vec<i64>>,
    steps: usize,
    count: bool,
    out: &Path,
) -> Result<()> {
    let mut caches = ids
        .iter()
        .map(|p| model.session(p.len() + steps))
        .collect::<Result<Vec<_>>>()?;
    let mut chosen: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ids.len()];
    let mut tokens = ids;
    let mut decoding = std::time::Instant::now();
    for step in 0..steps {
        if step == 2 {
            decoding = std::time::Instant::now();
            if count {
                workspace::start_count()?;
            }
        }
        let logits = model.forward(&tokens, &mut caches, None)?;
        tokens.clear();
        for (row, x) in chosen.iter_mut().zip(&logits) {
            let [a, b] = top2(x)?;
            row.push((a.0, a.1 - b.1));
            tokens.push(vec![a.0 as i64]);
        }
    }
    let seconds = decoding.elapsed().as_secs_f64();
    let allocations = if count {
        Some(workspace::stop_count()?)
    } else {
        None
    };
    fs::write(out.join("tokens.json"), serde_json::to_vec_pretty(&chosen)?)?;
    println!(
        "GREEDY prompts={} steps={steps} measured_steps={} seconds={seconds:.3} allocations={allocations:?}",
        chosen.len(),
        steps - 2
    );
    if allocations.is_some_and(|n| n != 0) {
        return Err(RuntimeError::Verification(
            "device allocation inside the decode loop".into(),
        ));
    }
    Ok(())
}

/// Read the given sequences and write the best token and its lead at every position. One fixed
/// text checks every step, where a generated one stops being comparable at the first near tie.
fn forced(model: &mut Model<'_>, ids: &[Vec<i64>], out: &Path) -> Result<()> {
    let longest = ids.iter().map(Vec::len).max().unwrap_or_default();
    let mut caches = ids
        .iter()
        .map(|p| model.session(p.len()))
        .collect::<Result<Vec<_>>>()?;
    let mut best: Vec<Vec<(usize, f32)>> = vec![Vec::new(); ids.len()];
    let started = std::time::Instant::now();
    if longest <= CHUNK {
        for (row, x) in best.iter_mut().zip(model.forward_all(ids, &mut caches)?) {
            extend(row, &x)?;
        }
    } else {
        for ((p, cache), row) in ids.iter().zip(&mut caches).zip(&mut best) {
            for chunk in p.chunks(CHUNK) {
                let x = model.forward_all(&[chunk.to_vec()], std::slice::from_mut(cache))?;
                extend(row, &x[0])?;
            }
        }
    }
    fs::write(out.join("forced.json"), serde_json::to_vec(&best)?)?;
    println!(
        "FORCED prompts={} positions={} seconds={:.3}",
        ids.len(),
        best.iter().map(Vec::len).sum::<usize>(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}

fn extend(row: &mut Vec<(usize, f32)>, logits: &[u16]) -> Result<()> {
    for x in logits.chunks(248320) {
        let [a, b] = top2(x)?;
        row.push((a.0, a.1 - b.1));
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [ckpt, manifest, input, output, flags @ ..] = args.as_slice() else {
        return Err(RuntimeError::Invalid(USAGE.into()));
    };
    let flags = parse(flags).ok_or_else(|| RuntimeError::Invalid(USAGE.into()))?;
    let (dump, check) = (flags.dump, flags.check);
    let bytes = fs::read(input)?;
    let ids: Vec<Vec<i64>> = match serde_json::from_slice::<Vec<i64>>(&bytes) {
        Ok(ids) => vec![ids],
        Err(_) => serde_json::from_slice(&bytes)?,
    };
    // The refill check feeds a prompt and its first new token in one step. Refuse here what
    // the fixed regions cannot hold, before the model loads.
    let longest = if flags.forced {
        DEFAULT_POSITIONS
    } else {
        CHUNK - usize::from(check)
    };
    if ids.is_empty()
        || ids.len() > LIMITS.batch as usize
        || ids.iter().any(|p| {
            p.is_empty() || p.len() > longest || p.iter().any(|v| !(0..248320).contains(v))
        })
    {
        return Err(RuntimeError::Invalid(format!(
            "expected 1..{} prompts of 1..{longest} valid token IDs",
            LIMITS.batch
        )));
    }
    let out = Path::new(output);
    fs::create_dir(out)?;
    let limits = if flags.forced {
        limits_for(
            ids.len(),
            ids.iter().map(Vec::len).max().unwrap_or_default(),
        )
    } else {
        LIMITS
    };
    let mut model = Model::open(Path::new(ckpt), Path::new(manifest), flags.resident, limits)?;
    if flags.forced {
        forced(&mut model, &ids, out)?;
        println!("PEAK workspace,state,kv={:?}", model.peak_bytes());
        return Ok(());
    }
    if let Some(steps) = flags.greedy {
        greedy(&mut model, ids, steps, flags.count, out)?;
        println!("PEAK workspace,state,kv={:?}", model.peak_bytes());
        return Ok(());
    }
    let mut caches = ids
        .iter()
        .map(|p| model.session(p.len() + 1))
        .collect::<Result<Vec<_>>>()?;
    let mut tokens = ids.clone();
    let mut extended = ids;
    let mut decoded: Vec<Vec<u16>> = Vec::new();
    for step in ["prefill", "decode", "refill"] {
        if step == "refill" {
            if !check {
                break;
            }
            caches.clear();
            for p in &extended {
                caches.push(model.session(p.len())?);
            }
            tokens = std::mem::take(&mut extended);
        }
        let mut observer =
            |j: usize, i: usize, x: &[u16]| save(&out.join(format!("{j}-{step}-{i:02}.bf16")), x);
        let logits = model.forward(
            &tokens,
            &mut caches,
            if dump && step != "refill" {
                Some(&mut observer)
            } else {
                None
            },
        )?;
        tokens.clear();
        for (j, x) in logits.iter().enumerate() {
            let [a, b] = top2(x)?;
            println!(
                "prompt={j} {step} token={} top2={a:?},{b:?} gap={}",
                a.0,
                a.1 - b.1
            );
            save(&out.join(format!("{j}-{step}.bf16")), x)?;
            if step == "prefill" {
                tokens.push(vec![a.0 as i64]);
                extended[j].push(a.0 as i64);
            } else if step == "refill" {
                let d = diff_bf16(x, &decoded[j])?;
                println!("prompt={j} cache vs refill {d:?}");
                if top2(&decoded[j])?[0].0 != a.0 {
                    return Err(RuntimeError::Verification(format!(
                        "cache vs refill token mismatch at {j}"
                    )));
                }
            }
        }
        if step == "decode" {
            decoded = logits;
        }
    }
    println!("PEAK workspace,state,kv={:?}", model.peak_bytes());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use rllm_checkpoint::fp8::f32_to_bf16_rne as bf;

    #[test]
    fn flags_reject_unknown_values_and_mixed_modes() {
        let run = |line: &str| {
            let args: Vec<_> = line.split_whitespace().map(String::from).collect();
            parse(&args)
        };
        let f = run("--resident --greedy 64 --count-allocations").unwrap();
        assert!(f.resident && f.count && f.greedy == Some(64));
        assert!(run("--dump-layer --check-cache").is_some());
        assert!(run("--resident --forced").is_some_and(|f| f.forced));
        for bad in [
            "--what",
            "--greedy",
            "--greedy 2",
            "--greedy 129",
            "--greedy 64 --check-cache",
            "--count-allocations",
            "--forced --greedy 64",
            "--forced --dump-layer",
            "--forced --count-allocations",
        ] {
            assert!(run(bad).is_none(), "{bad}");
        }
    }

    #[test]
    fn top_two_resolve_ties_by_lowest_id() {
        let mut x = vec![bf(-2.); 248320];
        for i in [7, 12, 20] {
            x[i] = bf(-1.);
        }
        assert_eq!(top2(&x).unwrap(), [(7, -1.), (12, -1.)]);
    }

    #[test]
    fn reject_truncated_or_nonfinite_logits() {
        let mut x = vec![0; 248320];
        assert!(top2(&x[1..]).is_err());
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            x[248319] = bf(v);
            assert!(top2(&x).is_err());
        }
    }
}
