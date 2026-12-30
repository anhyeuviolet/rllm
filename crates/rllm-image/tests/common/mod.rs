//! Where the reference data outside git is, and a small reader of safetensors files.

#![allow(dead_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// The first directory that exists: `$name`, or one of `guesses` below the workspace.
pub fn find_dir(var: &str, guesses: &[&str]) -> Option<PathBuf> {
    if let Ok(v) = std::env::var(var) {
        let p = PathBuf::from(v);
        return p.is_dir().then_some(p);
    }
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    for g in guesses {
        // The workspace root is two up; a git worktree in .claude/worktrees is five up from it.
        for up in ["../..", "../../../../.."] {
            let p = crate_dir.join(up).join(g);
            if p.is_dir() {
                return Some(p);
            }
        }
    }
    None
}

/// The first file that exists: `$var`, or `guess` below the workspace root (in the main tree, or
/// above a git worktree in .claude/worktrees).
pub fn find_file(var: &str, guess: &str) -> Option<PathBuf> {
    if let Ok(v) = std::env::var(var) {
        let p = PathBuf::from(v);
        return p.is_file().then_some(p);
    }
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    ["../..", "../../../../.."]
        .iter()
        .map(|up| crate_dir.join(up).join(guess))
        .find(|p| p.is_file())
}

/// `target/vision-kit/ref` (RLLM_VISION_REF), or None with a message.
pub fn vision_ref() -> Option<PathBuf> {
    let d = find_dir("RLLM_VISION_REF", &["target/vision-kit/ref"]);
    if d.is_none() {
        eprintln!("SKIPPED: no reference data; set RLLM_VISION_REF to target/vision-kit/ref");
    }
    d
}

pub fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

pub struct Tensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// All tensors of a safetensors file, or those whose names are in `only`.
pub fn safetensors(path: &Path, only: Option<&[&str]>) -> HashMap<String, Tensor> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let head: serde_json::Value = serde_json::from_slice(&bytes[8..8 + n]).unwrap();
    let base = 8 + n;
    let mut out = HashMap::new();
    for (name, v) in head.as_object().unwrap() {
        if name == "__metadata__" || only.is_some_and(|o| !o.contains(&name.as_str())) {
            continue;
        }
        let off = v["data_offsets"].as_array().unwrap();
        let (a, b) = (
            off[0].as_u64().unwrap() as usize,
            off[1].as_u64().unwrap() as usize,
        );
        out.insert(
            name.clone(),
            Tensor {
                dtype: v["dtype"].as_str().unwrap().to_string(),
                shape: v["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|s| s.as_u64().unwrap() as usize)
                    .collect(),
                data: bytes[base + a..base + b].to_vec(),
            },
        );
    }
    out
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    hex(&sha2::Sha256::digest(bytes))
}

/// Pixels that differ and the largest difference of one channel.
pub fn differences(a: &[u8], b: &[u8]) -> (usize, u8) {
    let mut pixels = 0;
    let mut most = 0;
    for (p, q) in a.chunks(3).zip(b.chunks(3)) {
        if p != q {
            pixels += 1;
            for (x, y) in p.iter().zip(q) {
                most = most.max(x.abs_diff(*y));
            }
        }
    }
    (pixels, most)
}
