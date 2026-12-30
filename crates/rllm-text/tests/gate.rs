//! Compares with the answers recorded from vLLM. Needs files that are not in Git, so it is ignored:
//!
//!   RLLM_CKPT=<folder with tiktoken.model> RLLM_GATE=<run-second.sh folder> \
//!       cargo test -p rllm-text --test gate -- --ignored
use rllm_text::{
    chat::{Options, render_text, render_tokens},
    sampler::Sampling,
    stream::TextStream,
    tokenizer::{Tokenizer, VOCAB},
};
use serde_json::Value;
use std::{env, fs, path::PathBuf};

fn folder(name: &str) -> PathBuf {
    env::var_os(name)
        .unwrap_or_else(|| panic!("set {name}"))
        .into()
}
fn read(name: &str) -> Value {
    let path = folder("RLLM_GATE").join(name);
    serde_json::from_slice(&fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display())))
        .unwrap()
}
fn ids(value: &Value) -> Vec<u32> {
    let list = value.as_array().unwrap();
    list.iter().map(|v| v.as_u64().unwrap() as u32).collect()
}

#[test]
#[ignore = "requires RLLM_CKPT and RLLM_GATE"]
fn conversations_and_texts_match_the_checkpoint_tokenizer() {
    let tokenizer = Tokenizer::load(&folder("RLLM_CKPT")).unwrap();
    assert_eq!(tokenizer.vocab_size(), VOCAB);
    let gate = read("template.json");
    let cases = gate["conversations"].as_array().unwrap();
    for case in cases {
        let given = &case["options"];
        let flag = |name: &str| given[name].as_bool();
        let options = Options {
            add_generation_prompt: flag("add_generation_prompt").unwrap_or(true),
            enable_thinking: flag("enable_thinking"),
            reasoning_effort: given["reasoning_effort"].as_str(),
            preserve_thinking: flag("preserve_thinking").unwrap_or(true),
        };
        let messages = case["messages"].as_array().unwrap();
        let tools = case["tools"].as_array().cloned().unwrap_or_default();
        let name = &case["name"];
        let text = render_text(messages, &tools, &options).unwrap();
        assert_eq!(text, case["text"].as_str().unwrap(), "{name}");
        let got = render_tokens(&tokenizer, messages, &tools, &options).unwrap();
        assert_eq!(got, ids(&case["ids"]), "{name}");
    }
    let texts = gate["texts"].as_array().unwrap();
    for row in texts {
        let text = row["text"].as_str().unwrap();
        for (key, special) in [("plain", false), ("special", true)] {
            let want = ids(&row[key]);
            let got = tokenizer.encode(text, special).unwrap();
            assert_eq!(got, want, "{key} {text:?}");
            let mut stream = TextStream::new(Vec::new()).unwrap();
            let mut parts = String::new();
            for id in want {
                parts += &stream.push(&tokenizer, id).unwrap();
            }
            assert_eq!(parts + &stream.finish(), text);
        }
    }
    println!("GATE conversations={} texts={}", cases.len(), texts.len());
    assert!(cases.len() >= 20 && texts.len() >= 600);
}

/// Reads one BF16 row of a safetensors file.
fn logits(file: &[u8], prompt: &str) -> Vec<f32> {
    let size = u64::from_le_bytes(file[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&file[8..8 + size]).unwrap();
    let entry = &header[prompt];
    assert_eq!(entry["dtype"], "BF16");
    let at = |i: usize| 8 + size + entry["data_offsets"][i].as_u64().unwrap() as usize;
    let row = file[at(0)..at(1)].as_chunks::<2>().0;
    let row: Vec<_> = row
        .iter()
        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
        .collect();
    assert_eq!(row.len(), VOCAB);
    row
}

#[test]
#[ignore = "requires RLLM_GATE"]
fn kept_tokens_and_probabilities_match_vllm() {
    let gate = read("sampling-first/sampling.json");
    let entries = gate.as_array().unwrap();
    let (mut name, mut file) = (String::new(), Vec::new());
    let mut ties = 0;
    for entry in entries {
        let wanted = entry["file"].as_str().unwrap();
        if name != wanted {
            file = fs::read(folder("RLLM_GATE").join("greedy-first").join(wanted)).unwrap();
            name = wanted.into();
        }
        let x = logits(&file, entry["prompt"].as_str().unwrap());
        let setting = &entry["setting"];
        let number = |i: usize| setting[i].as_f64().unwrap() as f32;
        let sampling = Sampling {
            temperature: number(0),
            top_k: setting[1].as_u64().unwrap() as usize,
            top_p: number(2),
            min_p: number(3),
        };
        let mut got = sampling.candidates(&x).unwrap();
        got.sort_by_key(|k| k.0);
        let want = ids(&entry["vllm"]["ids"]);
        let label = format!("{name} {} {setting}", entry["prompt"]);
        let got_ids: Vec<_> = got.iter().map(|k| k.0).collect();
        // Equal BF16 logits are common. Where a cut falls inside such a group either choice is
        // right, so the logits must agree, not the IDs.
        let values = |ids: &[u32]| {
            let mut v: Vec<_> = ids.iter().map(|&i| x[i as usize]).collect();
            v.sort_by(f32::total_cmp);
            v
        };
        assert_eq!(values(&got_ids), values(&want), "{label}");
        if got_ids != want {
            ties += 1;
            continue;
        }
        for (g, w) in got.iter().zip(entry["vllm"]["p"].as_array().unwrap()) {
            assert!(
                (g.1 - w.as_f64().unwrap()).abs() < 1e-6,
                "{label} token {}",
                g.0
            );
        }
    }
    println!(
        "GATE sampling={} cut inside equal logits={ties}",
        entries.len()
    );
    assert!(entries.len() >= 300);
}
