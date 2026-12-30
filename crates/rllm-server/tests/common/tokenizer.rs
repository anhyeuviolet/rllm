use base64::{Engine, prelude::BASE64_STANDARD};
use rllm_text::tokenizer::Tokenizer;
use serde_json::json;
use std::{
    path::Path,
    sync::{Arc, OnceLock},
};

/// Every byte is a token, then come the control tokens.
pub fn tokenizer() -> Arc<Tokenizer> {
    static TOKENIZER: OnceLock<Arc<Tokenizer>> = OnceLock::new();
    let load = || {
        let dir = std::env::temp_dir().join(format!("rllm-server-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        write_tokenizer(&dir);
        let tokenizer = Tokenizer::load(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        Arc::new(tokenizer)
    };
    TOKENIZER.get_or_init(load).clone()
}

/// The files of that tokenizer.
pub fn write_tokenizer(dir: &Path) {
    let model: String = (0..=255u8)
        .map(|b| format!("{} {b}\n", BASE64_STANDARD.encode([b])))
        .collect();
    let names = [
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<tool_call>",
        "</tool_call>",
        // Those of images, after the others, so that their IDs stay.
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
    ];
    let added: serde_json::Map<_, _> = (256..)
        .zip(names)
        .map(|(id, name): (u32, _)| (id.to_string(), json!({"content": name})))
        .collect();
    let config = json!({"added_tokens_decoder": added});
    std::fs::write(dir.join("tiktoken.model"), model).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), config.to_string()).unwrap();
}
