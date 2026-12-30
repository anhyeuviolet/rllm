use rllm_runtime::{first_token::replay_text, summary::Summary};
use std::path::Path;
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut summary, args) = Summary::arguments()?;
    let [ckpt, reference] = args.as_slice() else {
        return Err("Usage: rllm-replay-text CHECKPOINT REFERENCE [--summary FILE]".into());
    };
    replay_text(Path::new(ckpt), Path::new(reference), 0, &mut summary)?;
    Ok(summary.write()?)
}
