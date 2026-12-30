use rllm_runtime::{
    attention::{replay_attention, replay_attention_layers},
    summary::Summary,
};
use std::{ops::Range, path::Path};

fn parse_layers(spec: &str) -> Result<Range<usize>, Box<dyn std::error::Error>> {
    let (a, b) = spec
        .split_once("..")
        .ok_or("--layers expects START..END (e.g. 0..4)")?;
    let start: usize = a.parse()?;
    let end: usize = b.parse()?;
    if start >= end {
        return Err("--layers requires START < END".into());
    }
    Ok(start..end)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut summary, args) = Summary::arguments()?;
    if args.len() < 2 {
        return Err(
            "Usage: rllm-replay-attention CHECKPOINT REFERENCE [--chunk TOKENS] [--layers START..END] [--summary FILE]"
                .into(),
        );
    }
    let ckpt = &args[0];
    let reference = &args[1];
    let mut chunk = None;
    let mut layers = None;
    let mut i = 2;
    while i < args.len() {
        let Some(val) = args.get(i + 1) else {
            return Err(format!("missing value for {}", args[i]).into());
        };
        match args[i].as_str() {
            "--chunk" => {
                let n: usize = val.parse().map_err(|_| "--chunk needs a number above 0")?;
                if n == 0 {
                    return Err("--chunk needs a number above 0".into());
                }
                chunk = Some(n);
            }
            "--layers" => layers = Some(parse_layers(val)?),
            flag => return Err(format!("unknown option {flag}").into()),
        }
        i += 2;
    }
    if let Some(range) = layers {
        replay_attention_layers(
            Path::new(ckpt),
            Path::new(reference),
            0,
            chunk,
            range,
            &mut summary,
        )?;
    } else {
        replay_attention(
            Path::new(ckpt),
            Path::new(reference),
            0,
            chunk,
            &mut summary,
        )?;
    }
    Ok(summary.write()?)
}
