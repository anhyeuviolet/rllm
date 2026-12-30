//! Checks the kept prefixes with the real model on one card, see [`rllm_runtime::prefix_check`].
//! `tools/target/prefix.sh` runs it. The last line only comes when every check passed.
use rllm_runtime::{
    Result, RuntimeError, kv,
    kv_format::KvFormat,
    model::{KvOptions, Model, limits_for},
    prefix::DEFAULT_CAP,
    prefix_check::{CHAT, CHAT_TOKENS, Plan, TOKENS, run},
};
use std::path::PathBuf;

const PLAN: Plan = Plan {
    sizes: [50_000, 250_000],
    cap: DEFAULT_CAP,
    // A block of BF16 takes 41 MiB and a state 62 MiB. All of them together do not fit.
    small_cap: 2 << 30,
    requests: 1000,
};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [checkpoint, manifest, prompts] = args.as_slice() else {
        return Err(RuntimeError::Invalid(
            "rllm-prefix CHECKPOINT MANIFEST PROMPTS.json: a list of [name, token IDs], of which \
             the longest is cut to every size"
                .into(),
        ));
    };
    let prompts: Vec<(String, Vec<u32>)> = serde_json::from_slice(&std::fs::read(prompts)?)?;
    let text = prompts.into_iter().map(|(_, ids)| ids).max_by_key(Vec::len);
    let text = text
        .filter(|t| t.len() >= PLAN.sizes[1])
        .ok_or_else(|| RuntimeError::Invalid("no prompt is long enough".into()))?;

    let longest = PLAN.sizes[1] + TOKENS;
    let limits = limits_for(2, longest);
    let config =
        rllm_checkpoint::qwen4::Config::parse(&std::fs::read(checkpoint.join("config.json"))?)?;
    let format = KvFormat::from_env()?;
    let layout = kv::layout(&config.text_config, limits.positions(), format)?;
    let pages = layout.pages(longest as u64);
    let pages = pages + layout.pages(2 * (CHAT + CHAT_TOKENS) as u64 + 4096);
    let options = KvOptions {
        pages: Some(pages),
        format,
        ..Default::default()
    };
    let mut model = Model::open_with_kv(checkpoint, manifest, true, limits, options)?;

    let missed = run(&mut model, &text, &PLAN)?;
    if !missed.is_empty() {
        let what = format!("{} limits were missed: {}", missed.len(), missed.join("; "));
        return Err(RuntimeError::Verification(what));
    }
    println!("PREFIX OK");
    Ok(())
}
