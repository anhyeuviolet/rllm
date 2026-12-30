//! `checkpoint-manifest`: reads a checkpoint's headers and plans placement A, on the CPU.

use std::path::PathBuf;
use std::process::ExitCode;

use rllm_checkpoint::manifest::{Identity, Manifest};
use rllm_checkpoint::placement::Limits;
use rllm_checkpoint::report;
use rllm_pool::TopologyProfile;

const HELP: &str = "checkpoint-manifest --checkpoint <DIR> --out <DIR> --text-only [OPTIONS]
  --checkpoint <DIR>       Safetensors checkpoint of Qwen4-35B-A3B FP8. Only read.
  --out <DIR>              Receives manifest.json, placement.json and placement.md.
                           Must not hold products of an earlier run.
  --text-only              Leave vision and MTP out of the placement. Required: nothing else exists.
  --topology reference     Default offline budget. Use live with --features live on Linux.
  --batch <N>              Default 1
  --max-input-tokens <N>   Default 128
  --max-new-tokens <N>     Default 2
  --source <FILE>          Source lock from tools/target/ref/source_lock.py. Checks sizes, and
                           the content of every file that is not a shard.
  --verify-hashes          Also hash every shard. Reads the whole checkpoint.
  -h, --help               Show this help
Exit code 0 when the plan fits, 3 when the products were written but the plan does not fit.";

struct Args {
    checkpoint: PathBuf,
    out: PathBuf,
    source: Option<PathBuf>,
    verify_hashes: bool,
    limits: Limits,
    live: bool,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Option<Args>, String> {
    let (mut checkpoint, mut out, mut source) = (None, None, None);
    let (mut text_only, mut verify_hashes) = (false, false);
    let mut live = false;
    let mut limits = Limits {
        batch: 1,
        max_input_tokens: 128,
        max_new_tokens: 2,
    };
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("Missing value for {flag}"))
        };
        let number = |text: String| {
            text.parse::<u64>()
                .map_err(|_| format!("Invalid integer for {flag}: {text}"))
        };
        match flag.as_str() {
            "--checkpoint" => checkpoint = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--source" => source = Some(PathBuf::from(value()?)),
            "--batch" => limits.batch = number(value()?)?,
            "--max-input-tokens" => limits.max_input_tokens = number(value()?)?,
            "--max-new-tokens" => limits.max_new_tokens = number(value()?)?,
            "--topology" => match value()?.as_str() {
                "reference" => live = false,
                "live" if cfg!(feature = "live") => live = true,
                "live" => return Err("rebuild checkpoint-manifest with --features live".into()),
                other => return Err(format!("Unknown topology {other}.")),
            },
            "--text-only" => text_only = true,
            "--verify-hashes" => verify_hashes = true,
            "-h" | "--help" => return Ok(None),
            _ => return Err(format!("Unknown flag {flag}. Try --help.")),
        }
    }
    if !text_only {
        return Err("Pass --text-only: vision and MTP have no placement.".into());
    }
    Ok(Some(Args {
        checkpoint: checkpoint.ok_or("--checkpoint is required.")?,
        out: out.ok_or("--out is required.")?,
        source,
        verify_hashes,
        limits,
        live,
    }))
}

fn run(args: &Args) -> Result<bool, Box<dyn std::error::Error>> {
    let identity = Identity {
        source_lock: args.source.as_deref(),
        hash_shards: args.verify_hashes,
    };
    let (config, manifest) = Manifest::read(&args.checkpoint, identity)?;
    let topology = if args.live {
        #[cfg(feature = "live")]
        {
            let ctx = cudarc::driver::CudaContext::new(0)?;
            let handle = cudarc::cublaslt::result::create_handle()?;
            let measured = rllm_cuda::measure_topology(&ctx);
            // SAFETY: the unused handle was created above and is destroyed once.
            unsafe {
                cudarc::cublaslt::result::destroy_handle(handle)?;
            }
            measured?
        }
        #[cfg(not(feature = "live"))]
        unreachable!("live rejected by parser")
    } else {
        TopologyProfile::reference_blackwell_48_16_64()
    };
    let write = if args.live {
        report::write_live
    } else {
        report::write
    };
    let placement = write(&args.out, &config, &manifest, args.limits, &topology)?;

    let text = manifest.text().count();
    println!(
        "{} tensors, {text} for text and {} left out",
        manifest.tensors.len(),
        manifest.tensors.len() - text
    );
    println!("manifest sha256 {}", placement.manifest_sha256);
    for layout in &placement.layouts {
        let primary = &layout.tiers[0];
        println!(
            "{} MiB pages: {} of {} on the primary card, {}",
            layout.page_bytes >> 20,
            primary.used_pages,
            primary.pages,
            if layout.fits { "fits" } else { "does not fit" }
        );
    }
    println!("written to {}", args.out.display());
    Ok(placement.chosen_page_bytes.is_some())
}

fn main() -> ExitCode {
    let args = match parse(std::env::args().skip(1)) {
        Ok(Some(args)) => args,
        Ok(None) => {
            println!("{HELP}");
            return ExitCode::SUCCESS;
        }
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(3),
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}
