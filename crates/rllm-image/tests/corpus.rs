//! Every file of the big corpus against what Pillow 11.3 with vLLM's rules made of it. The corpus
//! is outside git: written by `tools/corpus.py` into $RLLM_IMAGE_CORPUS (or
//! target/rllm-image/corpus). Skipped with a message when absent.

mod common;

use std::collections::BTreeMap;

use rllm_image::{ImageError, Limits, decode};

/// Files that this crate refuses although vLLM decodes something, on purpose (a file broken half
/// way is an error; the missing part is not guessed).
const REFUSED_ON_PURPOSE: &[&str] = &[
    // The zlib stream ends three rows early; Pillow leaves the rows black and says nothing.
    "png/odd_zlib_ends_early.png",
    // The scan data ends early, then EOI; libjpeg fills grey and Pillow keeps it. Refusing it
    // also stops a 4 KB JPEG that claims 13,000 x 13,000 from costing 600 MiB and 30 s.
    "jpeg/odd_short_scan_then_eoi.jpg",
];

#[test]
fn corpus_against_pillow() {
    let Some(dir) = common::find_dir("RLLM_IMAGE_CORPUS", &["target/rllm-image/corpus"]) else {
        eprintln!(
            "SKIPPED: no corpus; run tools/corpus.py (Python with Pillow 11.3) and set RLLM_IMAGE_CORPUS"
        );
        return;
    };
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
    let files = manifest["files"].as_object().unwrap();
    let mut by_group: BTreeMap<String, [usize; 6]> = BTreeMap::new();
    let mut failures = Vec::new();
    let mut partial_refused = Vec::new();
    let mut partial_same = Vec::new();
    for (name, entry) in files {
        let group = name.split('/').next().unwrap().to_string();
        let counts = by_group.entry(group.clone()).or_default();
        let bytes = std::fs::read(dir.join(name)).unwrap();
        let ours = decode(&bytes, &Limits::default());
        let pillow_error = entry.get("error").and_then(|e| e.as_str());
        let partial = entry.get("partial").is_some();
        match (pillow_error, ours) {
            (Some(_), Err(_)) => counts[1] += 1,
            (Some(e), Ok(_)) => failures.push(format!("{name}: Pillow refuses ({e}), we accept")),
            (None, Err(err)) => {
                let w = entry["width"].as_u64().unwrap();
                let h = entry["height"].as_u64().unwrap();
                let on_purpose = match &err {
                    ImageError::UnsupportedFormat(_) | ImageError::UnknownFormat => {
                        group == "other"
                    }
                    ImageError::AspectRatio { .. } => w.max(h) > 200 * w.min(h),
                    _ => REFUSED_ON_PURPOSE.contains(&name.as_str()),
                };
                if partial {
                    partial_refused.push(format!("{name} ({err})"));
                    counts[4] += 1;
                } else if on_purpose {
                    counts[3] += 1;
                } else {
                    failures.push(format!("{name}: Pillow accepts, we refuse: {err}"));
                }
            }
            (None, Ok((_, image))) => {
                let want_file = if entry.get("expect").is_some() {
                    ".expect"
                } else {
                    ".rgb"
                };
                let want = std::fs::read(dir.join(format!("{name}{want_file}"))).unwrap();
                let size_ok = image.width as u64 == entry["width"].as_u64().unwrap()
                    && image.height as u64 == entry["height"].as_u64().unwrap();
                if size_ok && image.data == want {
                    counts[0] += 1;
                    if partial {
                        partial_same.push(name.clone());
                    }
                } else if !size_ok {
                    failures.push(format!(
                        "{name}: size {}x{} against {}x{}",
                        image.width, image.height, entry["width"], entry["height"]
                    ));
                } else {
                    let (px, most) = common::differences(&image.data, &want);
                    counts[2] += 1;
                    failures.push(format!(
                        "{name}: {px} of {} pixels differ, by at most {most}",
                        want.len() / 3
                    ));
                }
            }
        }
    }
    eprintln!(
        "group: [same pixels, both refuse, different pixels, refused on purpose, refused where vLLM keeps a partial decode]"
    );
    for (g, c) in &by_group {
        eprintln!("{g:8} {c:?}");
    }
    eprintln!(
        "vLLM keeps a partly decoded image after the first load failed; we refuse: {partial_refused:?}"
    );
    eprintln!(
        "first load failed in Pillow but every pixel was decoded; we give the same: {partial_same:?}"
    );
    for f in &failures {
        eprintln!("FAIL {f}");
    }
    assert!(
        failures.is_empty(),
        "{} files differ from Pillow",
        failures.len()
    );
}
