use rllm_runtime::{replay_rows::replay_rows, summary::Summary};
use std::path::Path;

const USAGE: &str = "rllm-replay-rows CHECKPOINT REFERENCE [--chunk TOKENS] [--layers START..END] \
[--summary FILE]";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut summary, args) = Summary::arguments()?;
    let [ckpt, reference, flags @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let (mut chunk, mut layers) = (None, None);
    for flag in flags.chunks(2) {
        match flag {
            [name, value] if name == "--chunk" => {
                chunk = Some(value.parse().ok().filter(|&n| n > 0).ok_or(USAGE)?);
            }
            [name, value] if name == "--layers" => {
                let (start, end) = value.split_once("..").ok_or(USAGE)?;
                layers = Some(start.parse()?..end.parse()?);
            }
            _ => return Err(USAGE.into()),
        }
    }
    let (ckpt, reference) = (Path::new(ckpt), Path::new(reference));
    replay_rows(ckpt, reference, 0, chunk, layers, &mut summary)?;
    Ok(summary.write()?)
}
