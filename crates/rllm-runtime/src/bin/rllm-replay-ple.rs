use rllm_runtime::{ple::replay_ple, summary::Summary};
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut summary, args) = Summary::arguments()?;
    let [ckpt, reference] = args.as_slice() else {
        return Err("Usage: rllm-replay-ple CHECKPOINT REFERENCE [--summary FILE]".into());
    };
    replay_ple(Path::new(ckpt), Path::new(reference), 0, &mut summary)?;
    Ok(summary.write()?)
}
