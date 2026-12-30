//! Judges the MTP layer against the calls that vLLM made, as a hook in it recorded them. Ends with
//! MTP_OK, or prints every FINDING and fails.
use rllm_runtime::{
    kv_format::{BF16, KvFormat},
    model::mtp::replay::{Options, replay},
    summary::Summary,
};
use std::path::Path;

const USAGE: &str = "rllm-replay-mtp CHECKPOINT MANIFEST_DIR RAW/answers TOLERANCE.json \
[--kv bf16|fp8|fp4|fp4b] [--case NAME] [--arbiter DIR] [--attention DIR] [--summary FILE]

  --arbiter DIR    the answers of tools/target/ref/mtp_arbiter.py, which then judge the experts,
                   the final mixer and the selection in place of vLLM
  --attention DIR  where the run in BF16 leaves the outputs of its attention for the run in
                   another format, which prints how far its own are from them";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut summary, args) = Summary::arguments()?;
    let [checkpoint, manifest, answers, tolerance, flags @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let mut options = Options {
        format: &BF16,
        case: None,
        arbiter: None,
        attention: None,
    };
    for flag in flags.chunks(2) {
        match flag {
            [name, value] if name == "--kv" => {
                options.format = KvFormat::named(value).ok_or(USAGE)?;
            }
            [name, value] if name == "--case" => options.case = Some(value),
            [name, value] if name == "--arbiter" => options.arbiter = Some(Path::new(value)),
            [name, value] if name == "--attention" => options.attention = Some(Path::new(value)),
            _ => return Err(USAGE.into()),
        }
    }
    let [checkpoint, manifest, answers, tolerance] =
        [checkpoint, manifest, answers, tolerance].map(Path::new);
    replay(
        checkpoint,
        manifest,
        answers,
        tolerance,
        &options,
        &mut summary,
    )?;
    Ok(summary.write()?)
}
