use rllm_runtime::{decoder::replay_decoder, summary::Summary};
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut summary, args) = Summary::arguments()?;
    let [ckpt, reference] = args.as_slice() else {
        return Err("Usage: rllm-replay-decoder CHECKPOINT REFERENCE [--summary FILE]".into());
    };
    replay_decoder(Path::new(ckpt), Path::new(reference), 0, &mut summary)?;
    Ok(summary.write()?)
}
