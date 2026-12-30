//! The sessions that the card has to hold at once, see `full_load.rs`. `full-load.sh` measures the
//! memory of the card meanwhile.
use rllm_runtime::{
    Result, RuntimeError,
    full_load::run,
    kv,
    kv_format::KvFormat,
    model::{DEFAULT_POSITIONS, KvOptions, Model, limits_for},
};
use std::path::PathBuf;

const LOADS: [&[usize]; 2] = [&[255_000, 255_000, 220_000], &[180_000; 4]];
const SESSIONS: usize = 4;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [checkpoint, manifest, prompts] = args.as_slice() else {
        return Err(RuntimeError::Invalid(
            "rllm-full-load CHECKPOINT MANIFEST PROMPTS.json: a list of [name, token IDs]".into(),
        ));
    };
    let prompts: Vec<(String, Vec<u32>)> = serde_json::from_slice(&std::fs::read(prompts)?)?;
    let text = prompts.into_iter().map(|(_, ids)| ids).max_by_key(Vec::len);
    let text = text.ok_or_else(|| RuntimeError::Invalid("no prompts".into()))?;

    let format = KvFormat::from_env()?;
    // What the server asks for.
    let limits = limits_for(SESSIONS, DEFAULT_POSITIONS);
    let config =
        rllm_checkpoint::qwen4::Config::parse(&std::fs::read(checkpoint.join("config.json"))?)?;
    let layout = kv::layout(&config.text_config, limits.positions(), format)?;
    let of = |load: &[usize]| load.iter().map(|&n| layout.pages(n as u64)).sum::<usize>();
    let pages = LOADS.map(of).into_iter().max().unwrap_or_default();
    println!("KV PAGES {pages} of 2 MiB");
    let pages = Some(pages);
    let options = KvOptions {
        pages,
        format,
        ..Default::default()
    };
    let mut model = Model::open_with_kv(checkpoint, manifest, true, limits, options)?;
    // A pattern that no fresh page has.
    model.poison_kv(Some(0x4640_4640));
    run(&mut model, &text, &LOADS)?;
    println!("FULL LOAD OK");
    Ok(())
}
