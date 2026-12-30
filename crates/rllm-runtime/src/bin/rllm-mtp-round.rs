//! Times the parts of a round with drafts on each card: the verification, the drafts, the whole
//! round and the catch-up that corrects the inputs of drafted positions. A second copy of layer 3
//! stands in for the MTP layer.
//!
//!   CUDA_VISIBLE_DEVICES=PRIMARY_UUID,PEER_UUID rllm-mtp-round CHECKPOINT MANIFEST OUTPUT.json
//!
//! The primary card is CUDA device 0 and the front is device 1. Each order has 32 verify cells, 36
//! drafts, 36 rounds and 36 catch-ups. The verify cells use `step_ms`. The round includes CPU logits
//! like the `logits_ms` replay. Full acceptance is bounded by one correction and one per proposed
//! position. Two warm-ups and five samples of 64 steps per cell. The second order is under
//! `reverse`. Only the wide verification is optional. The root is 88K. Each card has `draft_ms` for
//! one session and `draft_ms_4` for four. Loader messages also go to stdout. Keep lines starting
//! with '{' for JSONL.
use rllm_runtime::{Result, RuntimeError, model::mtp_round};
use std::path::PathBuf;

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [checkpoint, manifest, output] = args.as_slice() else {
        return Err(RuntimeError::Invalid(
            "rllm-mtp-round CHECKPOINT MANIFEST OUTPUT.json".into(),
        ));
    };
    // Leave the completed parts in place if the time runs out.
    let progress = output.clone();
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_secs(1_800));
        mtp_round::deadline(&progress);
    });
    if let Err(e) = mtp_round::run(checkpoint, manifest, output) {
        println!(
            "{}",
            serde_json::json!({"status":"miss", "reason":e.to_string()})
        );
        return Err(e);
    }
    Ok(())
}
