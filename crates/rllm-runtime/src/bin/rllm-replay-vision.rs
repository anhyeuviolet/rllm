//! Holds the image encoder to the answers of `tools/target/ref/vision.py make`, block by block
//! with the fixed limits, and prints the whole encoder beside without a limit. Ends with
//! VISION_OK, or VISION_FAILED and exit code 3.
use rllm_runtime::{
    summary::Summary,
    vision::{
        Mistake,
        replay::{Options, replay},
    },
};
use std::path::Path;

const USAGE: &str =
    "rllm-replay-vision WEIGHTS CONFIG REF_DIR TOLERANCE [--image NAME] [--rows N] \
[--queries N] [--mistake NAME] [--summary FILE]

  WEIGHTS     visual.safetensors, or the checkpoint directory with its index
  CONFIG      config.json of the model, with vision_config
  REF_DIR     the output of vision.py make: one folder an image, values.safetensors
  TOLERANCE   vision_tolerance.json with the fixed limits
  --rows N    rows of each row by row step (multiple of 64, default 2048)
  --queries N queries of each attention launch (multiple of 64, default from the SM count)
  --mistake   put in one mistake on purpose, to see a check fail: erf-in-blocks,
              tanh-in-merger, cos-sin-bf16, eps-1e-5, rows-columns-swapped, no-rotation,
              half-pixel, slice-border";

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (mut summary, args) = Summary::arguments()?;
    let [weights, config, ref_dir, tolerance, flags @ ..] = args.as_slice() else {
        return Err(USAGE.into());
    };
    let mut options = Options {
        image: None,
        mistake: None,
        rows: None,
        queries: None,
        gpu: 0,
    };
    let number = |v: &str| v.parse::<usize>().map_err(|_| USAGE);
    for flag in flags.chunks(2) {
        match flag {
            [name, value] if name == "--image" => options.image = Some(value),
            [name, value] if name == "--rows" => options.rows = Some(number(value)?),
            [name, value] if name == "--queries" => options.queries = Some(number(value)?),
            [name, value] if name == "--mistake" => {
                options.mistake = Some(Mistake::named(value).ok_or(USAGE)?)
            }
            _ => return Err(USAGE.into()),
        }
    }
    let [weights, config, ref_dir, tolerance] =
        [weights, config, ref_dir, tolerance].map(Path::new);
    if !replay(weights, config, ref_dir, tolerance, &options, &mut summary)? {
        std::process::exit(3);
    }
    Ok(summary.write()?)
}
