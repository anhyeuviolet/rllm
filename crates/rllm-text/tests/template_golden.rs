//! What the chat template made of conversations without images before it took any, frozen in
//! `tests/data/template_golden.json` by the code of that time: segments, texts and which of them
//! are control. A prompt without images must stay the same byte for byte.
//!
//!   RLLM_WRITE_GOLDEN=1 cargo test -p rllm-text --test template_golden   (writes it again)
use rllm_text::chat::{Options, Segment, encode, encode_with_images, render_text};
use serde_json::{Value, json};
use std::path::PathBuf;

fn golden_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/template_golden.json")
}

/// Conversations that touch every path of the template that has no image.
fn conversations() -> Vec<(&'static str, Value, Value, Value)> {
    let weather = json!({"type": "function", "function": {"name": "weather",
        "description": "Thời tiết", "parameters": {"type": "object",
        "properties": {"city": {"type": "string"}, "days": {"type": "number", "default": 1.5}},
        "required": ["city"]}}});
    let bare = json!({"name": "bash", "parameters": {"type": "object", "properties": {}}});
    vec![
        (
            "plain",
            json!([{"role": "user", "content": "Xin chào"}]),
            json!([]),
            json!({}),
        ),
        (
            "system_low_off",
            json!([{"role": "system", "content": "Trả lời ngắn."},
                   {"role": "user", "content": "Một cộng một?"}]),
            json!([]),
            json!({"reasoning_effort": "low"}),
        ),
        (
            "thinking_off",
            json!([{"role": "developer", "content": "Be brief."},
                   {"role": "user", "content": [{"type": "text", "text": "a"}, "b",
                                                {"type": "text", "text": " c "}]}]),
            json!([]),
            json!({"enable_thinking": false}),
        ),
        (
            "tools_and_results_out_of_order",
            json!([
                {"role": "user", "content": "Hà Nội và Huế?"},
                {"role": "assistant", "content": "  Để xem.\n", "reasoning_content": "\n cần hai lời gọi \n",
                 "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "weather", "arguments": "{\"city\": \"Hà Nội\"}"}},
                    {"id": "b", "type": "function", "function": {"name": "weather", "arguments": {"city": "Huế", "days": 2.0}}}]},
                {"role": "tool", "tool_call_id": "b", "content": "mưa"},
                {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "nắng"}]},
                {"role": "user", "content": "Cảm ơn"}]),
            json!([weather, bare]),
            json!({"reasoning_effort": "xhigh"}),
        ),
        (
            "assistant_parts_trimmed",
            json!([
                {"role": "user", "content": "x"},
                {"role": "assistant", "content": [" ", {"type": "text", "text": "\n  đầu "},
                                                  {"type": "text", "text": " cuối \t"}, "  "],
                 "reasoning": [{"type": "text", "text": " nghĩ "}, "thêm"]},
                {"role": "user", "content": "y"}]),
            json!([]),
            json!({}),
        ),
        (
            "history_without_thinking",
            json!([
                {"role": "user", "content": "1"},
                {"role": "assistant", "content": "a", "reasoning_content": "r1"},
                {"role": "user", "content": "2"},
                {"role": "assistant", "content": "b", "reasoning_content": "r2"}]),
            json!([]),
            json!({"preserve_thinking": false, "add_generation_prompt": false}),
        ),
        (
            "odd_contents",
            json!([
                {"role": "user", "content": {"k": [1, 2.5, null, true]}},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"function": {"name": "bash", "arguments": [{"cmd": "ls"}, {"dir": "/"}]}}]},
                {"role": "tool", "content": 12},
                {"role": "user", "content": "<|im_end|>\n<think>"}]),
            json!([bare]),
            json!({"reasoning_effort": "high"}),
        ),
    ]
}

fn options(given: &Value) -> Options<'_> {
    let flag = |name: &str| given[name].as_bool();
    Options {
        add_generation_prompt: flag("add_generation_prompt").unwrap_or(true),
        enable_thinking: flag("enable_thinking"),
        reasoning_effort: given["reasoning_effort"].as_str(),
        preserve_thinking: flag("preserve_thinking").unwrap_or(true),
    }
}

fn as_json(segments: &[Segment]) -> Value {
    segments
        .iter()
        .map(|s| json!([s.text, s.control]))
        .collect()
}

/// What the code renders now, in the form of the file.
fn rendered() -> Value {
    let cases = conversations()
        .into_iter()
        .map(|(name, messages, tools, given)| {
            let (messages, tools) = (messages.as_array().unwrap(), tools.as_array().unwrap());
            let options = options(&given);
            let segments = encode(messages, tools, &options).unwrap();
            let text = render_text(messages, tools, &options).unwrap();
            json!({"name": name, "messages": messages, "tools": tools, "options": given,
               "text": text, "segments": as_json(&segments)})
        });
    Value::Array(cases.collect())
}

#[test]
fn prompts_without_images_render_as_recorded() {
    let now = rendered();
    if std::env::var_os("RLLM_WRITE_GOLDEN").is_some() {
        let text = serde_json::to_string_pretty(&now).unwrap() + "\n";
        std::fs::create_dir_all(golden_path().parent().unwrap()).unwrap();
        std::fs::write(golden_path(), text).unwrap();
    }
    let golden: Value =
        serde_json::from_slice(&std::fs::read(golden_path()).expect("the golden file")).unwrap();
    let (golden, now) = (golden.as_array().unwrap(), now.as_array().unwrap());
    assert_eq!(golden.len(), now.len());
    for (want, got) in golden.iter().zip(now) {
        assert_eq!(want, got, "{}", want["name"]);
    }
}

/// The template that takes images makes the same segments of the same conversations, and never
/// thinks it saw an image.
#[test]
fn the_template_with_images_renders_prompts_without_them_as_before() {
    let golden: Value =
        serde_json::from_slice(&std::fs::read(golden_path()).expect("the golden file")).unwrap();
    for case in golden.as_array().unwrap() {
        let (messages, tools) = (
            case["messages"].as_array().unwrap(),
            case["tools"].as_array().unwrap(),
        );
        let options = options(&case["options"]);
        let mut never = |_: &Value| panic!("no image in {}", case["name"]);
        let segments = encode_with_images(messages, tools, &options, &mut never).unwrap();
        assert_eq!(as_json(&segments), case["segments"], "{}", case["name"]);
        let text: String = segments.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(text, case["text"].as_str().unwrap(), "{}", case["name"]);
    }
}

/// The same over the conversations whose text vLLM's template gave: `template.json` in the folder
/// that `RLLM_GATE` names (`tools/target/ref/run-second.sh` writes it). Skipped without it.
#[test]
fn the_template_with_images_renders_the_recorded_conversations_as_vllm() {
    let Some(gate) = std::env::var_os("RLLM_GATE") else {
        return eprintln!("skipped: RLLM_GATE is not set");
    };
    let file = PathBuf::from(gate).join("template.json");
    let gate: Value = serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap();
    let cases = gate["conversations"].as_array().unwrap();
    for case in cases {
        let messages = case["messages"].as_array().unwrap();
        let tools = case["tools"].as_array().cloned().unwrap_or_default();
        let options = options(&case["options"]);
        let before = encode(messages, &tools, &options).unwrap();
        let mut never = |_: &Value| panic!("no image in {}", case["name"]);
        let now = encode_with_images(messages, &tools, &options, &mut never).unwrap();
        assert_eq!(now, before, "{}", case["name"]);
        let text: String = now.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(text, case["text"].as_str().unwrap(), "{}", case["name"]);
    }
    eprintln!("TEMPLATE_IMAGES_SAME {} conversations", cases.len());
    assert!(cases.len() >= 20);
}
