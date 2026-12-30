//! Images in requests, with the fake encoder: both interfaces, where their tokens go, what is
//! counted, every fault, the queue of the encoder, and the server without one. All on the CPU.
#[allow(dead_code)]
mod common;

use common::*;
use rllm_runtime::prompt_image::PromptImage;
use rllm_server::{scripted::Scripted, vision::FakeEncoder};
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex, atomic::Ordering::Relaxed},
    time::Duration,
};

const MESSAGES: &str = "/v1/messages";
const COUNT: &str = "/v1/messages/count_tokens";

// Files.

fn crc(kind: &[u8], data: &[u8]) -> u32 {
    let mut crc: u32 = !0;
    for &b in kind.iter().chain(data) {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 {
                0xEDB8_8320 ^ (crc >> 1)
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn chunk(kind: &[u8], data: &[u8]) -> Vec<u8> {
    let mut c = (data.len() as u32).to_be_bytes().to_vec();
    c.extend_from_slice(kind);
    c.extend_from_slice(data);
    c.extend_from_slice(&crc(kind, data).to_be_bytes());
    c
}

/// A zlib stream of stored blocks.
fn zlib(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = match data.is_empty() {
        true => vec![&[][..]],
        false => data.chunks(65535).collect(),
    };
    for (i, block) in blocks.iter().enumerate() {
        out.push(u8::from(i + 1 == blocks.len()));
        let len = block.len() as u16;
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(&(!len).to_le_bytes());
        out.extend_from_slice(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    out.extend_from_slice(&((b << 16) | a).to_be_bytes());
    out
}

/// A PNG file that claims `width` x `height` and holds `idat`.
fn png_with(width: u32, height: u32, idat: &[u8]) -> Vec<u8> {
    let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = width.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    file.extend(chunk(b"IHDR", &ihdr));
    file.extend(chunk(b"IDAT", idat));
    file.extend(chunk(b"IEND", b""));
    file
}

/// A whole RGB PNG of one colour.
fn png(width: u32, height: u32, rgb: [u8; 3]) -> Vec<u8> {
    // Each row: filter 0, then its pixels.
    let row: Vec<u8> = std::iter::once(0)
        .chain((0..width).flat_map(|_| rgb))
        .collect();
    png_with(width, height, &zlib(&row.repeat(height as usize)))
}

fn base64(bytes: &[u8]) -> String {
    use base64::{Engine, prelude::BASE64_STANDARD};
    BASE64_STANDARD.encode(bytes)
}

fn data_url(bytes: &[u8]) -> String {
    format!("data:image/png;base64,{}", base64(bytes))
}

/// A 64 x 64 image: 64 tokens.
fn small(rgb: [u8; 3]) -> Vec<u8> {
    png(64, 64, rgb)
}

/// 512 x 256: within the bounds of the resize and of whole patches, so 16 x 8 tokens.
fn wide() -> Vec<u8> {
    png(512, 256, [10, 200, 30])
}

// Requests.

fn image_url(bytes: &[u8]) -> Value {
    json!({"type": "image_url", "image_url": {"url": data_url(bytes)}})
}

fn text(text: &str) -> Value {
    json!({"type": "text", "text": text})
}

fn chat(content: Vec<Value>) -> Value {
    json!({"model": MODEL, "max_tokens": 5, "messages": [{"role": "user", "content": content}]})
}

fn image_block(bytes: &[u8]) -> Value {
    json!({"type": "image",
           "source": {"type": "base64", "media_type": "image/png", "data": base64(bytes)}})
}

fn message(content: Vec<Value>) -> Value {
    json!({"model": MODEL, "max_tokens": 5, "messages": [{"role": "user", "content": content}]})
}

fn tokenize(server: &Server, messages: &Value) -> Value {
    let reply = server.post("/tokenize", &json!({"messages": messages}));
    assert_eq!(reply.status, 200, "{}", reply.body);
    reply.json()
}

fn error(reply: &Response) -> String {
    reply.json()["error"]["message"]
        .as_str()
        .unwrap()
        .to_string()
}

// Servers.

type Seen = Arc<Mutex<Vec<(Vec<u32>, Vec<PromptImage>)>>>;

struct Vision {
    server: Server,
    encoder: FakeEncoder,
    /// The prompt and images of every request with images the model opened.
    seen: Seen,
}

fn with_encoder(setup: Setup) -> Vision {
    with(setup, |_| {})
}

fn with(mut setup: Setup, tune: impl FnOnce(&mut Scripted) + Send + 'static) -> Vision {
    let encoder = setup
        .encoder
        .get_or_insert_with(FakeEncoder::default)
        .clone();
    let seen = Seen::default();
    let kept = seen.clone();
    let server = Server::start(setup, move |model| {
        model.with_images = kept;
        tune(model);
    });
    Vision {
        server,
        encoder,
        seen,
    }
}

fn special(name: &str) -> u32 {
    tokenizer().special(name).unwrap()
}

/// Every image sits on its pad tokens, between its two marks, and nothing else is a pad token.
fn placed_on_their_pads(prompt: &[u32], images: &[PromptImage]) {
    let (pad, start, end) = (
        special("<|image_pad|>"),
        special("<|vision_start|>"),
        special("<|vision_end|>"),
    );
    let mut pads = 0;
    for image in images {
        let tokens = (image.rows * image.cols) as usize;
        let at = image.start;
        assert!(prompt[at..at + tokens].iter().all(|&id| id == pad), "{at}");
        assert_eq!((prompt[at - 1], prompt[at + tokens]), (start, end), "{at}");
        pads += tokens;
    }
    assert_eq!(prompt.iter().filter(|&&id| id == pad).count(), pads);
}

fn ok(server: &Server, path: &str, body: &Value) -> Value {
    let reply = server.post(path, body);
    assert_eq!(reply.status, 200, "{}", reply.body);
    reply.json()
}

// Both interfaces.

#[test]
fn chat_takes_one_image_and_two_and_counts_their_tokens() {
    let vision = with_encoder(Setup::default());
    let server = &vision.server;
    let plain = ok(server, CHAT, &chat(vec![text("What colours?")]));
    let plain = plain["usage"]["prompt_tokens"].as_u64().unwrap();

    let one = chat(vec![text("What colours?"), image_url(&small([255, 0, 0]))]);
    let reply = ok(server, CHAT, &one);
    // 64 tokens of the image, and its two marks.
    assert_eq!(reply["usage"]["prompt_tokens"], plain + 64 + 2);
    assert_eq!(
        reply["usage"]["prompt_tokens_details"]["multimodal_tokens"],
        json!({"image": 64})
    );
    let two = chat(vec![
        image_url(&wide()),
        text("What colours?"),
        image_url(&small([0, 0, 255])),
    ]);
    let reply = ok(server, CHAT, &two);
    assert_eq!(reply["usage"]["prompt_tokens"], plain + 128 + 64 + 4);
    assert_eq!(
        reply["usage"]["prompt_tokens_details"]["multimodal_tokens"],
        json!({"image": 192})
    );
    // Without images, as before.
    let reply = ok(server, CHAT, &chat(vec![text("What colours?")]));
    assert_eq!(
        reply["usage"]["prompt_tokens_details"]["multimodal_tokens"],
        Value::Null
    );

    let seen = vision.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 2);
    let (prompt, images) = &seen[1];
    assert_eq!(
        images.iter().map(|i| (i.rows, i.cols)).collect::<Vec<_>>(),
        [(8, 16), (8, 8)]
    );
    placed_on_their_pads(prompt, images);
    // The vectors are those the encoder made of each image, which the id names.
    for (image, file) in images.iter().zip([wide(), small([0, 0, 255])]) {
        let prepared = rllm_image::prepare(&file).unwrap();
        assert_eq!(image.id, prepared.id);
        let tokens = (image.rows * image.cols) as usize;
        assert_eq!(
            &image.vectors[..],
            &FakeEncoder::vectors(&image.id, tokens)[..]
        );
    }
    assert_ne!(images[0].id, images[1].id);
    assert_eq!(vision.encoder.done.load(Relaxed), 3);
    server.wait("idle", |s| s.running() == 0);
    vision.server.stop();
}

#[test]
fn messages_take_one_image_and_two() {
    let vision = with_encoder(Setup::default());
    let server = &vision.server;
    let count = |body: &Value| ok(server, COUNT, body)["input_tokens"].as_u64().unwrap();
    let plain = count(&message(vec![text("What colours?")]));
    let one = message(vec![
        text("What colours?"),
        image_block(&small([255, 0, 0])),
    ]);
    assert_eq!(count(&one), plain + 66);
    let reply = ok(server, MESSAGES, &one);
    assert_eq!(reply["usage"]["input_tokens"], plain + 66);
    let two = message(vec![
        image_block(&small([255, 0, 0])),
        text("What colours?"),
        image_block(&wide()),
    ]);
    assert_eq!(count(&two), plain + 64 + 128 + 4);
    let reply = ok(server, MESSAGES, &two);
    assert_eq!(reply["usage"]["input_tokens"], plain + 196);
    let seen = vision.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 2);
    for (prompt, images) in &seen {
        placed_on_their_pads(prompt, images);
    }
    let sizes: Vec<_> = seen[1].1.iter().map(|i| (i.rows, i.cols)).collect();
    assert_eq!(sizes, [(8, 8), (8, 16)]);
    // The red one came again: it was encoded once.
    assert_eq!(vision.encoder.begun.load(Relaxed), 2);
    vision.server.stop();
}

#[test]
fn images_in_tool_results_go_to_the_model() {
    let vision = with_encoder(Setup::default());
    let server = &vision.server;
    let call = json!({"id": "call_1", "type": "function",
                      "function": {"name": "look", "arguments": "{}"}});
    let messages = json!([
        {"role": "user", "content": "Look."},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1",
         "content": [text("the screen:"), image_url(&small([1, 2, 3]))]},
    ]);
    let body = json!({"model": MODEL, "max_tokens": 5, "messages": messages});
    let reply = ok(server, CHAT, &body);
    assert_eq!(
        reply["usage"]["prompt_tokens_details"]["multimodal_tokens"],
        json!({"image": 64})
    );
    let use_ = json!({"type": "tool_use", "id": "toolu_1", "name": "look", "input": {}});
    let result = json!({"type": "tool_result", "tool_use_id": "toolu_1",
                        "content": [text("the screen:"), image_block(&small([4, 5, 6]))]});
    let body = json!({"model": MODEL, "max_tokens": 5, "messages": [
        {"role": "user", "content": "Look."},
        {"role": "assistant", "content": [use_]},
        {"role": "user", "content": [result, text("And?")]},
    ]});
    ok(server, MESSAGES, &body);
    // In a system text too, where it stays between the texts.
    let body = json!({"model": MODEL, "max_tokens": 5,
                      "system": [text("You see:"), image_block(&small([7, 8, 9])), text("Say.")],
                      "messages": [{"role": "user", "content": "?"}]});
    ok(server, MESSAGES, &body);
    let seen = vision.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 3);
    for (prompt, images) in &seen {
        assert_eq!(images.len(), 1);
        placed_on_their_pads(prompt, images);
    }
    // The tool's image after the text of its result, inside the tool's turn.
    let text = tokenizer().decode(&seen[0].0).unwrap();
    let at = text.find("<|vision_start|>").unwrap();
    assert!(text[..at].ends_with("the screen:"), "{text}");
    vision.server.stop();
}

/// Over /v1/messages the images of a tool result come in a user message right after it, as vLLM
/// gives them on: between two results, the second of which then starts a turn of its own.
#[test]
fn the_images_of_a_tool_result_come_right_after_it_over_messages() {
    let vision = with_encoder(Setup::default());
    let server = &vision.server;
    let call = |id: &str| json!({"type": "tool_use", "id": id, "name": "look", "input": {}});
    let result = |id: &str, content: Vec<Value>| json!({"type": "tool_result", "tool_use_id": id, "content": content});
    let body = json!({"model": MODEL, "max_tokens": 5, "messages": [
        {"role": "user", "content": "Look twice."},
        {"role": "assistant", "content": [call("toolu_a"), call("toolu_b")]},
        {"role": "user", "content": [
            result("toolu_a", vec![text("result a"), image_block(&small([4, 4, 4]))]),
            result("toolu_b", vec![text("result b")]),
        ]},
    ]});
    ok(server, MESSAGES, &body);
    let seen = vision.seen.lock().unwrap().clone();
    let (prompt, images) = &seen[0];
    placed_on_their_pads(prompt, images);
    let rendered = tokenizer().decode(prompt).unwrap();
    let at = |what: &str| {
        rendered
            .find(what)
            .unwrap_or_else(|| panic!("{what}: {rendered}"))
    };
    assert!(at("result a") < at("<|vision_start|>"), "{rendered}");
    assert!(at("<|vision_end|>") < at("result b"), "{rendered}");
    vision.server.stop();
}

#[test]
fn the_template_order_places_the_images_where_their_pads_are() {
    // Tool results are sorted by their calls: the images go with them.
    let vision = with_encoder(Setup::default());
    let server = &vision.server;
    let calls = json!([
        {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
        {"id": "b", "type": "function", "function": {"name": "f", "arguments": "{}"}},
    ]);
    let (first, second) = (wide(), small([9, 9, 9]));
    let messages = json!([
        {"role": "user", "content": "Go."},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "b", "content": [image_url(&second)]},
        {"role": "tool", "tool_call_id": "a", "content": [image_url(&first)]},
    ]);
    ok(
        server,
        CHAT,
        &json!({"model": MODEL, "max_tokens": 5, "messages": messages}),
    );
    let seen = vision.seen.lock().unwrap().clone();
    let (prompt, images) = &seen[0];
    placed_on_their_pads(prompt, images);
    // The result of call `a` is rendered first, and with it its image.
    let ids = [first, second].map(|file| rllm_image::prepare(&file).unwrap().id);
    assert_eq!([images[0].id, images[1].id], ids);
    assert_eq!((images[0].rows, images[0].cols), (8, 16));
    vision.server.stop();
}

// Counting without decoding.

#[test]
fn tokenize_and_count_tokens_read_only_the_header() {
    let vision = with_encoder(Setup::default());
    let server = &vision.server;
    // A whole header, and pixels that do not decode.
    let broken = png_with(64, 64, b"not a zlib stream at all");
    let messages = json!([{"role": "user", "content": [text("Hi"), image_url(&broken)]}]);
    let plain = json!([{"role": "user", "content": "Hi"}]);
    let counted = tokenize(server, &messages);
    assert_eq!(
        counted["count"],
        tokenize(server, &plain)["count"].as_u64().unwrap() + 66
    );
    let prompt: Vec<u32> = serde_json::from_value(counted["tokens"].clone()).unwrap();
    let pad = special("<|image_pad|>");
    assert_eq!(prompt.iter().filter(|&&id| id == pad).count(), 64);
    let plain = ok(server, COUNT, &message(vec![text("Hi")]))["input_tokens"]
        .as_u64()
        .unwrap();
    let count = ok(
        server,
        COUNT,
        &message(vec![text("Hi"), image_block(&broken)]),
    );
    assert_eq!(count["input_tokens"], plain + 66);
    // The same declared size of 30,000 x 30,000 is refused from its header alone, as in chat.
    let huge = png_with(30_000, 30_000, b"x");
    let reply = server.post(
        "/tokenize",
        &json!({"messages": [
        {"role": "user", "content": [image_url(&huge)]}]}),
    );
    assert_eq!(reply.status, 400);
    assert!(
        error(&reply).contains("more than the limit of"),
        "{}",
        reply.body
    );
    // Only an answer decodes it, and fails.
    let reply = server.post(CHAT, &chat(vec![text("Hi"), image_url(&broken)]));
    assert_eq!(reply.status, 400);
    assert!(
        error(&reply).starts_with("Failed to load image: "),
        "{}",
        reply.body
    );
    assert_eq!(vision.encoder.begun.load(Relaxed), 0);
    assert!(vision.seen.lock().unwrap().is_empty());
    vision.server.stop();
}

/// The recorded request, with the real vocabulary, gives the 94 prompt tokens and the 64 of the
/// image that vLLM said.
#[test]
fn the_recorded_image_gives_the_tokens_vllm_counted() {
    let Some(gate) = std::env::var_os("RLLM_GATE") else {
        return eprintln!("skipped: RLLM_GATE is not set");
    };
    let replies = PathBuf::from(gate).join("api/replies.json");
    let Ok(replies) = std::fs::read(&replies) else {
        return eprintln!("skipped: {} was not found", replies.display());
    };
    let Some(real) = real_tokenizer() else { return };
    let replies: Value = serde_json::from_slice(&replies).unwrap();
    let call = replies
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "image")
        .unwrap();
    let want: Value = serde_json::from_str(call["body"].as_str().unwrap()).unwrap();
    assert_eq!(want["usage"]["prompt_tokens"], 94);
    assert_eq!(
        want["usage"]["prompt_tokens_details"]["multimodal_tokens"],
        json!({"image": 64})
    );
    let setup = Setup {
        encoder: Some(FakeEncoder::default()),
        context: 4096,
        ..Setup::default()
    };
    let words = real.clone();
    let engines = engine_over(&setup, real.clone(), move |worker, left| {
        let mut model = Scripted::new(&words, "Đỏ.</think>Đỏ và xanh.", 2, 2 * 4096);
        let ended = worker.run(&mut model);
        let _ = left.send((model.open, model.reserved));
        ended
    });
    let server = Server::over(setup, real, engines);
    server.wait("ready", |s| s.get("/health").status == 200);
    let asked = &call["request"];
    let reply = ok(&server, CHAT, asked);
    assert_eq!(
        reply["usage"]["prompt_tokens"],
        want["usage"]["prompt_tokens"]
    );
    assert_eq!(
        reply["usage"]["prompt_tokens_details"]["multimodal_tokens"],
        want["usage"]["prompt_tokens_details"]["multimodal_tokens"]
    );
    let mut counted = json!({"messages": asked["messages"]});
    counted["reasoning_effort"] = asked["reasoning_effort"].clone();
    let count = server.post("/tokenize", &counted).json();
    assert_eq!(count["count"], 94);
    server.stop();
}

// Faults.

#[test]
fn every_fault_of_a_file_is_a_400_and_the_server_goes_on() {
    let vision = with_encoder(Setup::default());
    let server = &vision.server;
    let whole = small([1, 1, 1]);
    let cut = whole[..whole.len() - 40].to_vec();
    let faults: Vec<(&str, String, &str)> = vec![
        (
            "30000 x 30000",
            data_url(&png_with(30_000, 30_000, b"x")),
            "Failed to load image: the image is 30000 x 30000 pixels, more than the limit of",
        ),
        ("cut", data_url(&cut), "Failed to load image: "),
        (
            "not an image",
            data_url(b"just some words, not a picture"),
            "Failed to load image: the data is not an image in PNG, JPEG, WebP or GIF format",
        ),
        (
            "bmp",
            data_url(b"BM\x3a\0\0\0\0\0\0\0\x36\0\0\0\x28\0\0\0\x01\0\0\0\x01\0\0\0\x01\0\x18\0"),
            "Failed to load image: ",
        ),
        (
            "base64",
            "data:image/png;base64,iVBORw0KGgo@@".into(),
            "Failed to load image: the base64 data is broken",
        ),
        (
            "base64 without its padding",
            "data:image/png;base64,iVBORw0KGgoAAA".into(),
            "Failed to load image: the base64 data is broken",
        ),
        (
            "aspect ratio",
            data_url(&png_with(20_100, 100, b"x")),
            "absolute aspect ratio must be smaller than 200, got 201.0",
        ),
        (
            "no comma",
            "data:image/png;base64".into(),
            "Invalid data URL 'data:image/png;base64': missing ',' separator.",
        ),
        (
            "not base64",
            "data:image/png,abc".into(),
            "Only base64 data URLs are supported for now.",
        ),
        (
            "a file",
            "file:///etc/hostname".into(),
            "Cannot load local files without `--allowed-local-media-path`.",
        ),
        (
            "another scheme",
            "ftp://127.0.0.1/a.png".into(),
            "The URL must be either a HTTP, data or file URL.",
        ),
        (
            "http",
            "http://127.0.0.1:9/a.png".into(),
            "This server does not fetch images from http(s) URLs",
        ),
        (
            "https",
            "https://example.com/a.png".into(),
            "This server does not fetch images from http(s) URLs",
        ),
    ];
    for (what, url, says) in faults {
        let part = json!({"type": "image_url", "image_url": {"url": url}});
        for path in [CHAT, "/tokenize"] {
            let body = match path {
                CHAT => chat(vec![text("?"), part.clone()]),
                _ => json!({"messages": [{"role": "user", "content": [part.clone()]}]}),
            };
            let reply = server.post(path, &body);
            // A file that only decoding finds broken is counted by /tokenize.
            if path != CHAT && matches!(what, "cut" | "bmp") && reply.status == 200 {
                continue;
            }
            let status = if what == "not base64" { 501 } else { 400 };
            assert_eq!(reply.status, status, "{what} {path}: {}", reply.body);
            assert!(
                error(&reply).starts_with(says),
                "{what} {path}: {}",
                reply.body
            );
        }
        // The same over /v1/messages, where a URL source stays a URL.
        let block = match url.strip_prefix("data:image/png;base64,") {
            Some(data) => json!({"type": "image",
                                 "source": {"type": "base64", "media_type": "image/png",
                                            "data": data}}),
            None => json!({"type": "image", "source": {"type": "url", "url": url}}),
        };
        if url.starts_with("data:") && !url.starts_with("data:image/png;base64,") {
            continue;
        }
        let reply = server.post(MESSAGES, &message(vec![text("?"), block]));
        assert_eq!(reply.status, 400, "{what} messages: {}", reply.body);
        assert!(
            error(&reply).starts_with(says),
            "{what} messages: {}",
            reply.body
        );
        assert_eq!(
            ok(server, CHAT, &chat(vec![text("still here?")]))["object"],
            "chat.completion"
        );
    }
    assert_eq!(vision.encoder.begun.load(Relaxed), 0);
    // Every header is read before any image decodes: a first image that would fail to decode is
    // not the one refused when a later one declares too much.
    let broken = png_with(64, 64, b"not a zlib stream at all");
    for (later, says) in [
        (png_with(20_100, 100, b"x"), "absolute aspect ratio must be"),
        (
            png_with(30_000, 30_000, b"x"),
            "Failed to load image: the image is 30000 x 30000",
        ),
    ] {
        let body = chat(vec![image_url(&broken), image_url(&later)]);
        let reply = server.post(CHAT, &body);
        assert_eq!(reply.status, 400);
        assert!(error(&reply).starts_with(says), "{}", reply.body);
        let body = message(vec![image_block(&broken), image_block(&later)]);
        let reply = server.post(MESSAGES, &body);
        assert_eq!(reply.status, 400);
        assert!(error(&reply).starts_with(says), "{}", reply.body);
    }
    let reply = server.post(
        CHAT,
        &chat(vec![image_url(&broken), image_url(&small([1, 1, 1]))]),
    );
    assert!(
        error(&reply).starts_with("Failed to load image: "),
        "{}",
        reply.body
    );
    // A part without its URL.
    let reply = server.post(
        CHAT,
        &chat(vec![json!({"type": "image_url", "image_url": {}})]),
    );
    assert_eq!(reply.status, 400);
    assert!(error(&reply).contains("`image_url.url`"), "{}", reply.body);
    vision.server.stop();
}

#[test]
fn nine_images_a_video_and_an_image_part_are_refused() {
    let vision = with_encoder(Setup::default());
    let server = &vision.server;
    let image = small([3, 3, 3]);
    let eight: Vec<Value> = (0..8).map(|_| image_url(&image)).collect();
    let nine: Vec<Value> = (0..9).map(|_| image_url(&image)).collect();
    // Eight in one conversation, in two turns.
    let messages = json!([
        {"role": "user", "content": eight[..5].to_vec()},
        {"role": "assistant", "content": "Five."},
        {"role": "user", "content": eight[5..].to_vec()},
    ]);
    ok(
        server,
        CHAT,
        &json!({"model": MODEL, "max_tokens": 5, "messages": messages}),
    );
    let mut nine_turns = messages.clone();
    nine_turns[2]["content"]
        .as_array_mut()
        .unwrap()
        .push(image_url(&image));
    for body in [
        chat(nine),
        json!({"model": MODEL, "max_tokens": 5, "messages": nine_turns}),
    ] {
        let reply = server.post(CHAT, &body);
        assert_eq!(reply.status, 400, "{}", reply.body);
        assert_eq!(
            error(&reply),
            "At most 8 image(s) may be provided in one prompt."
        );
        assert_eq!(reply.json()["error"]["param"], "image");
        let counted = server.post("/tokenize", &json!({"messages": body["messages"]}));
        assert_eq!(counted.status, 400);
    }
    let blocks: Vec<Value> = (0..9).map(|_| image_block(&image)).collect();
    for path in [MESSAGES, COUNT] {
        let reply = server.post(path, &message(blocks.clone()));
        assert_eq!(reply.status, 400, "{}", reply.body);
        assert_eq!(
            error(&reply),
            "At most 8 image(s) may be provided in one prompt."
        );
    }
    for video in [
        json!({"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}),
        json!({"type": "video", "video": "data:video/mp4;base64,AAAA"}),
    ] {
        let reply = server.post(CHAT, &chat(vec![text("?"), video]));
        assert_eq!(reply.status, 400, "{}", reply.body);
        assert_eq!(
            error(&reply),
            "At most 0 video(s) may be provided in one prompt."
        );
        assert_eq!(reply.json()["error"]["param"], "video");
    }
    // The OpenAI form of an image is `image_url`, as before.
    let part = json!({"type": "image", "image": data_url(&image)});
    let reply = server.post(CHAT, &chat(vec![part]));
    assert_eq!(reply.status, 400);
    assert_eq!(error(&reply), "unsupported content part type: 'image'");
    // One image, once encoded: the cache gave it to the other seven.
    assert_eq!(vision.encoder.begun.load(Relaxed), 1);
    vision.server.stop();
}

#[test]
fn an_encoder_that_fails_or_panics_fails_its_request_only() {
    let vision = with_encoder(Setup::default());
    let server = &vision.server;
    for (panics, colour) in [(false, 1), (true, 2)] {
        *vision.encoder.fault.lock().unwrap() = Some(panics);
        let reply = server.post(CHAT, &chat(vec![image_url(&small([colour, 0, 0]))]));
        assert_eq!(reply.status, 500, "{}", reply.body);
        assert!(
            error(&reply).starts_with("the image encoder failed: "),
            "{}",
            reply.body
        );
        *vision.encoder.fault.lock().unwrap() = None;
        ok(server, CHAT, &chat(vec![text("still here?")]));
        // The encoder goes on too, and the image that failed was not kept.
        ok(server, CHAT, &chat(vec![image_url(&small([colour, 0, 0]))]));
    }
    assert_eq!(vision.encoder.done.load(Relaxed), 2);
    vision.server.stop();
}

// The queue of the encoder.

#[test]
fn a_client_that_leaves_cancels_its_encode() {
    let vision = with_encoder(Setup::default());
    let (server, encoder) = (&vision.server, &vision.encoder);
    encoder.hold.store(true, Relaxed);
    for stream in [false, true] {
        let mut body = chat(vec![image_url(&small([5, 5, 5]))]);
        body["stream"] = json!(stream);
        let before = encoder.begun.load(Relaxed);
        let asking = server.open(CHAT, &body);
        server.wait("encoding", |_| encoder.begun.load(Relaxed) == before + 1);
        server.wait("counted as waiting", |s| s.waiting() == 1);
        drop(asking);
        server.wait("cancelled", |_| {
            encoder.cancelled.load(Relaxed) == before + 1
        });
        server.wait("forgotten", |s| s.waiting() == 0);
    }
    encoder.hold.store(false, Relaxed);
    // Nothing of them reached the model, and the encoder serves the next one.
    assert!(vision.seen.lock().unwrap().is_empty());
    ok(server, CHAT, &chat(vec![image_url(&small([5, 5, 5]))]));
    assert_eq!(encoder.done.load(Relaxed), 1);
    vision.server.stop();
}

#[test]
fn text_overtakes_an_image_being_encoded() {
    let vision = with_encoder(Setup::default());
    let (server, encoder) = (&vision.server, &vision.encoder);
    encoder.hold.store(true, Relaxed);
    let asking = server.open(
        CHAT,
        &chat(vec![text("What?"), image_url(&small([6, 6, 6]))]),
    );
    server.wait("encoding", |_| encoder.begun.load(Relaxed) == 1);
    // The engine loop goes on: a text request sent later is answered first.
    ok(server, CHAT, &chat(vec![text("Hi")]));
    ok(server, TEXT, &json!({"prompt": "Hi", "max_tokens": 3}));
    assert_eq!(encoder.done.load(Relaxed), 0);
    assert!(vision.seen.lock().unwrap().is_empty());
    encoder.hold.store(false, Relaxed);
    let reply = receive(asking);
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert_eq!(vision.seen.lock().unwrap().len(), 1);
    vision.server.stop();
}

#[test]
fn requests_waiting_for_their_images_count_in_the_queue() {
    let setup = Setup {
        queue: 2,
        ..Setup::default()
    };
    let vision = with_encoder(setup);
    let (server, encoder) = (&vision.server, &vision.encoder);
    encoder.hold.store(true, Relaxed);
    let first = server.open(CHAT, &chat(vec![image_url(&small([7, 0, 0]))]));
    server.wait("encoding", |_| encoder.begun.load(Relaxed) == 1);
    let second = server.open(CHAT, &chat(vec![image_url(&small([0, 7, 0]))]));
    server.wait("both waiting", |s| s.waiting() == 2);
    // The queue is full of them: text and images are refused as when the engine's queue is.
    for body in [
        chat(vec![text("Hi")]),
        chat(vec![image_url(&small([0, 0, 7]))]),
    ] {
        let reply = server.post(CHAT, &body);
        assert_eq!(reply.status, 429, "{}", reply.body);
        assert_eq!(
            error(&reply),
            "too many requests are waiting, try again later"
        );
    }
    encoder.hold.store(false, Relaxed);
    for asking in [first, second] {
        let reply = receive(asking);
        assert_eq!(reply.status, 200, "{}", reply.body);
    }
    ok(server, CHAT, &chat(vec![text("Hi")]));
    assert_eq!(encoder.begun.load(Relaxed), 2);
    vision.server.stop();
}

#[test]
fn a_slow_encoder_only_delays_its_own_requests() {
    let vision = with_encoder(Setup::default());
    let (server, encoder) = (&vision.server, &vision.encoder);
    // Far longer than a text request takes, even beside the other tests.
    let delay = Duration::from_secs(3);
    encoder.delay(delay);
    let started = std::time::Instant::now();
    let asking = server.open(CHAT, &chat(vec![image_url(&small([8, 8, 8]))]));
    server.wait("encoding", |_| encoder.begun.load(Relaxed) == 1);
    ok(server, CHAT, &chat(vec![text("Hi")]));
    let text_took = started.elapsed();
    let reply = receive(asking);
    assert_eq!(reply.status, 200, "{}", reply.body);
    assert!(started.elapsed() >= delay);
    assert!(text_took < delay, "{text_took:?}");
    assert_eq!(encoder.done.load(Relaxed), 1);
    vision.server.stop();
}

// The cache of vectors.

#[test]
fn the_cache_gives_an_image_seen_before_without_the_encoder() {
    let vision = with_encoder(Setup::default());
    let server = &vision.server;
    for _ in 0..3 {
        ok(server, CHAT, &chat(vec![image_url(&small([9, 1, 1]))]));
    }
    assert_eq!(vision.encoder.begun.load(Relaxed), 1);
    let seen = vision.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 3);
    assert!(seen.windows(2).all(|pair| pair[0].1 == pair[1].1));
    vision.server.stop();
    // Without room for one image, every request encodes it again.
    let setup = Setup {
        image_cache: 64 * 2048 * 2 - 1,
        ..Setup::default()
    };
    let vision = with_encoder(setup);
    for _ in 0..2 {
        ok(
            &vision.server,
            CHAT,
            &chat(vec![image_url(&small([9, 1, 1]))]),
        );
    }
    assert_eq!(vision.encoder.begun.load(Relaxed), 2);
    vision.server.stop();
}

/// A file seen before is not decoded again while the vectors of its image are kept, and the model
/// gets the very same image, also one that EXIF turns. Another file, or the same one once the
/// vectors are gone, is decoded.
#[test]
fn a_file_seen_before_is_not_decoded_again() {
    let vision = with_encoder(Setup::default());
    let server = &vision.server;
    let (file, other) = (turned_by_exif(), small([9, 1, 2]));
    let ask = |file: &[u8]| {
        ok(server, CHAT, &chat(vec![image_url(file)]));
    };
    for _ in 0..3 {
        ask(&file);
    }
    assert_eq!(server.metric("rllm:images_decoded_total"), 1);
    assert_eq!(server.metric("rllm:images_total"), 3);
    assert_eq!(server.metric("rllm:image_cache_hits_total"), 2);
    ask(&other);
    ask(&file);
    // Twice in one request.
    ok(
        server,
        CHAT,
        &chat(vec![image_url(&file), image_url(&other)]),
    );
    assert_eq!(server.metric("rllm:images_decoded_total"), 2);
    assert_eq!(vision.encoder.begun.load(Relaxed), 2);
    let seen = vision.seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 6);
    assert_eq!((seen[0].1[0].rows, seen[0].1[0].cols), (16, 8));
    assert_eq!(seen[0].1[0].id, rllm_image::prepare(&file).unwrap().id);
    for again in [1, 2, 4] {
        assert!(seen[0] == seen[again], "{again}");
    }
    assert!(seen[5].1[0].id == seen[0].1[0].id && seen[5].1[1].id == seen[3].1[0].id);
    assert_eq!(server.metric("rllm:image_memory_bytes"), 0);
    vision.server.stop();
    // Without room for its vectors the file is decoded every time.
    let setup = Setup {
        image_cache: 64 * 2048 * 2 - 1,
        ..Setup::default()
    };
    let vision = with_encoder(setup);
    for _ in 0..2 {
        ok(&vision.server, CHAT, &chat(vec![image_url(&other)]));
    }
    assert_eq!(vision.server.metric("rllm:images_decoded_total"), 2);
    vision.server.stop();
}

// Without an encoder.

/// With `--no-vision`, and while no encoder is configured, an image gets the 400 of a server
/// without images and nothing else changes.
#[test]
fn without_an_encoder_images_get_the_400_of_before() {
    let without = Server::start(Setup::default(), |_| {});
    let with = with_encoder(Setup::default());
    let image = small([2, 2, 2]);
    let refused = |reply: Response, says: &str| {
        assert_eq!(reply.status, 400, "{}", reply.body);
        assert!(error(&reply).contains(says), "{}", reply.body);
    };
    refused(
        without.post(CHAT, &chat(vec![text("?"), image_url(&image)])),
        "image_url",
    );
    let tokenized = json!({"messages": [{"role": "user", "content": [image_url(&image)]}]});
    refused(without.post("/tokenize", &tokenized), "image_url");
    for path in [MESSAGES, COUNT] {
        let body = message(vec![text("?"), image_block(&image)]);
        refused(
            without.post(path, &body),
            "messages.0.content.1: `image` blocks",
        );
    }
    // Even what the server with an encoder refuses for itself: the old words come first.
    let nine: Vec<Value> = (0..9).map(|_| image_url(&image)).collect();
    refused(without.post(CHAT, &chat(nine)), "image_url");
    // Prompts without images are the same with and without it.
    let calls =
        json!([{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]);
    for messages in [
        json!([{"role": "user", "content": "Hi"}]),
        json!([{"role": "system", "content": [text("Be brief.")]},
               {"role": "user", "content": [text("a"), text("b")]},
               {"role": "assistant", "content": "", "tool_calls": calls},
               {"role": "tool", "tool_call_id": "a", "content": [text("done")]}]),
    ] {
        assert_eq!(
            tokenize(&without, &messages),
            tokenize(&with.server, &messages)
        );
        let body = json!({"model": MODEL, "max_tokens": 5, "messages": messages});
        let usage = |server: &Server| ok(server, CHAT, &body)["usage"].clone();
        assert_eq!(usage(&without), usage(&with.server));
    }
    let body = message(vec![text("Hi")]);
    assert_eq!(ok(&without, COUNT, &body), ok(&with.server, COUNT, &body));
    // Nor does /metrics say anything of images.
    assert!(!without.get("/metrics").body.contains("rllm:image"));
    without.stop();
    with.server.stop();
}

/// A PNG of `width` x `height` grey pixels, deflated as it is written: some hundred KB for a file
/// that decodes into hundreds of MB.
fn large_png(width: u32, height: u32) -> Vec<u8> {
    use miniz_oxide::deflate::core::{
        CompressorOxide, TDEFLFlush, TDEFLStatus, compress, create_comp_flags_from_zip_params,
    };
    let mut deflate = CompressorOxide::new(create_comp_flags_from_zip_params(6, 15, 0));
    let mut row = vec![0x5Au8; 1 + 3 * width as usize];
    row[0] = 0;
    let (mut idat, mut out) = (Vec::new(), vec![0u8; 1 << 20]);
    let rows = std::iter::repeat_n(Some(&row[..]), height as usize).chain([None]);
    for row in rows {
        let (input, flush) = match row {
            None => (&[][..], TDEFLFlush::Finish),
            Some(row) => (row, TDEFLFlush::None),
        };
        let mut at = 0;
        loop {
            let (status, read, wrote) = compress(&mut deflate, &input[at..], &mut out, flush);
            idat.extend_from_slice(&out[..wrote]);
            at += read;
            match status {
                TDEFLStatus::Done => break,
                TDEFLStatus::Okay if at == input.len() && wrote < out.len() => break,
                TDEFLStatus::Okay => {}
                other => panic!("deflate: {other:?}"),
            }
        }
    }
    png_with(width, height, &idat)
}

/// What decoding the largest images costs: about 2.6 s and 1 GB each.
fn huge() -> &'static [u8] {
    static FILE: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    FILE.get_or_init(|| large_png(13_000, 13_000))
}

fn limits(tune: impl FnOnce(&mut rllm_server::vision::Limits)) -> Setup {
    // Room for three of the largest images in one prompt.
    let mut setup = Setup {
        context: 65_536,
        ..Setup::default()
    };
    tune(&mut setup.image_limits);
    setup
}

/// A reply that comes within `most`, or a failure, instead of a test that hangs.
fn within(asking: std::io::BufReader<std::net::TcpStream>, most: Duration) -> Response {
    asking.get_ref().set_read_timeout(Some(most)).unwrap();
    receive(asking)
}

/// Decoding holds none of the four readers of bodies, so text is read and answered while the
/// largest images decode.
#[test]
fn text_is_answered_while_large_images_decode() {
    let vision = with_encoder(limits(|l| {
        l.decoders = 2;
        l.decode_bytes = 10 << 30;
    }));
    let server = &vision.server;
    let body = chat(vec![image_url(huge())]);
    let started = std::time::Instant::now();
    // As many as there are readers of bodies; two decode, two wait for a place.
    let asking: Vec<_> = (0..4).map(|_| server.open(CHAT, &body)).collect();
    server.wait("decoding", |s| s.metric("rllm:images_decoding") == 2);
    let before = std::time::Instant::now();
    ok(server, CHAT, &chat(vec![text("Hi")]));
    let took = before.elapsed();
    // Not against the clock: against the images themselves. The text is answered while the first
    // two are still decoding, on a busy machine as well, where decoding slows down too.
    let decoded = server.metric("rllm:images_decoded_total");
    for asking in asking {
        let reply = within(asking, Duration::from_secs(120));
        assert_eq!(reply.status, 200, "{}", reply.body);
    }
    let all = started.elapsed();
    println!("TEXT answered in {took:?} beside four large images, all done in {all:?}");
    assert_eq!(
        decoded, 0,
        "the text waited for an image to decode ({took:?})"
    );
    assert_eq!(server.metric("rllm:images_decoded_total"), 4);
    assert_eq!(server.metric("rllm:image_memory_bytes"), 0);
    vision.server.stop();
}

/// A request that the queue has no room for is refused before its images decode.
#[test]
fn a_full_queue_refuses_an_image_before_it_is_decoded() {
    let setup = Setup {
        queue: 1,
        context: 65_536,
        ..Setup::default()
    };
    let vision = with_encoder(setup);
    let (server, encoder) = (&vision.server, &vision.encoder);
    encoder.hold.store(true, Relaxed);
    let first = server.open(CHAT, &chat(vec![image_url(&small([3, 1, 4]))]));
    server.wait("waiting", |s| s.waiting() == 1);
    let body = chat(vec![image_url(huge())]);
    let reply = server.post(CHAT, &body);
    assert_eq!(reply.status, 429, "{}", reply.body);
    assert_eq!(
        error(&reply),
        "too many requests are waiting, try again later"
    );
    // Not against the clock: the large image was never decoded, nor is it decoding (decoding cannot
    // be stopped once begun, and counts at its end).
    assert_eq!(server.metric("rllm:images_decoding"), 0);
    assert_eq!(server.metric("rllm:images_decoded_total"), 1);
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(server.metric("rllm:images_decoded_total"), 1);
    encoder.hold.store(false, Relaxed);
    assert_eq!(receive(first).status, 200);
    vision.server.stop();
}

/// A client that leaves while its images decode stops the ones not yet begun.
#[test]
fn a_client_that_leaves_stops_the_images_not_yet_decoded() {
    let vision = with_encoder(limits(|l| l.decoders = 1));
    let server = &vision.server;
    let body = chat(vec![
        image_url(huge()),
        image_url(huge()),
        image_url(huge()),
    ]);
    let asking = server.open(CHAT, &body);
    server.wait("decoding", |s| s.metric("rllm:images_decoding") == 1);
    drop(asking);
    server.wait("decoded", |s| s.metric("rllm:images_decoding") == 0);
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(server.metric("rllm:images_decoded_total"), 1);
    assert_eq!(server.metric("rllm:images_decoding"), 0);
    assert_eq!(server.metric("rllm:image_memory_bytes"), 0);
    assert_eq!(vision.encoder.begun.load(Relaxed), 0);
    ok(server, CHAT, &chat(vec![text("still here?")]));
    vision.server.stop();
}

/// The rows and columns of an image that EXIF turns are those after the turn, though the header,
/// which counted the tokens of the prompt, has them the other way round.
#[test]
fn an_image_that_exif_turns_has_the_rows_and_columns_after_the_turn() {
    let vision = with_encoder(Setup::default());
    let turned = turned_by_exif();
    let prepared = rllm_image::prepare(&turned).unwrap();
    assert_eq!((prepared.width, prepared.height), (256, 512));
    ok(&vision.server, CHAT, &chat(vec![image_url(&turned)]));
    let seen = vision.seen.lock().unwrap().clone();
    let image = &seen[0].1[0];
    assert_eq!((image.rows, image.cols), (16, 8));
    assert_eq!(image.id, prepared.id);
    placed_on_their_pads(&seen[0].0, &seen[0].1);
    vision.server.stop();
}

/// The file of [`wide`] with an EXIF turn.
fn turned_by_exif() -> Vec<u8> {
    // 512 x 256, turned by a quarter (orientation 6): 256 x 512, so 16 rows of 8 tokens.
    let mut tiff = b"MM\x00\x2a\x00\x00\x00\x08\x00\x01".to_vec();
    tiff.extend_from_slice(&[0x01, 0x12, 0x00, 0x03, 0, 0, 0, 1, 0x00, 0x06, 0, 0]);
    tiff.extend_from_slice(&[0, 0, 0, 0]);
    let plain = wide();
    let mut text_chunk = b"exif\0".to_vec();
    text_chunk.extend_from_slice(&tiff);
    let idat_at = plain.windows(4).position(|w| w == b"IDAT").unwrap() - 4;
    let mut turned = plain[..idat_at].to_vec();
    turned.extend(chunk(b"tEXt", &text_chunk));
    turned.extend_from_slice(&plain[idat_at..]);
    turned
}

/// `image_url.detail` is taken and changes nothing, but a value that vLLM does not know is a 400,
/// as in its recorded replies (`detail.*` of `tools/target/ref/witness_vision.py`).
#[test]
fn the_detail_of_an_image_changes_nothing() {
    let vision = with_encoder(Setup::default());
    let file = small([1, 2, 3]);
    let plain = ok(&vision.server, CHAT, &chat(vec![image_url(&file)]));
    for detail in [
        json!("low"),
        json!("high"),
        json!("auto"),
        json!("original"),
        Value::Null,
    ] {
        let mut part = image_url(&file);
        part["image_url"]["detail"] = detail.clone();
        let reply = ok(&vision.server, CHAT, &chat(vec![part]));
        assert_eq!(reply["usage"], plain["usage"], "{detail}");
    }
    for detail in [json!("other"), json!(1)] {
        let mut part = image_url(&file);
        part["image_url"]["detail"] = detail;
        let reply = vision.server.post(CHAT, &chat(vec![part]));
        assert_eq!(reply.status, 400, "{}", reply.body);
        assert!(error(&reply).contains("'auto', 'low', 'high' or 'original'"));
    }
    let seen = vision.seen.lock().unwrap().clone();
    assert!(seen.windows(2).all(|pair| pair[0] == pair[1]));
    vision.server.stop();
}

/// Patches and vectors of waiting and running requests stay within `--image-ram-mib`; past it a
/// request gets the 429 of a full queue, and one that never fits a 400 that names the flag.
#[test]
fn the_memory_of_images_is_bounded_and_given_back() {
    // One image of 64 tokens holds 64 x (6,144 + 4,096) bytes until its request ends.
    let one = 64 * (6144 + 4096);
    let vision = with_encoder(limits(|l| l.held_bytes = one + one / 2));
    let (server, encoder) = (&vision.server, &vision.encoder);
    encoder.hold.store(true, Relaxed);
    let first = server.open(CHAT, &chat(vec![image_url(&small([4, 0, 0]))]));
    server.wait("waiting", |s| s.waiting() == 1);
    assert_eq!(server.metric("rllm:image_memory_bytes"), one);
    let second = server.open(CHAT, &chat(vec![image_url(&small([0, 4, 0]))]));
    let reply = within(second, Duration::from_secs(10));
    assert_eq!(reply.status, 429, "{}", reply.body);
    assert_eq!(
        error(&reply),
        "too many requests are waiting, try again later"
    );
    // Text does not count.
    ok(server, CHAT, &chat(vec![text("Hi")]));
    encoder.hold.store(false, Relaxed);
    assert_eq!(receive(first).status, 200);
    server.wait("given back", |s| s.metric("rllm:image_memory_bytes") == 0);
    ok(server, CHAT, &chat(vec![image_url(&small([0, 4, 0]))]));
    let refused = server.post(
        CHAT,
        &chat(vec![
            image_url(&small([0, 0, 4])),
            image_url(&small([4, 4, 0])),
        ]),
    );
    assert_eq!(refused.status, 400, "{}", refused.body);
    assert!(
        error(&refused).contains("--image-ram-mib"),
        "{}",
        refused.body
    );
    assert_eq!(server.metric("rllm:image_memory_bytes"), 0);
    let busy = r#"rllm:image_failures_total{engine="0",model_name="qwen4-35b-a3b",kind="busy"} 1"#;
    assert!(server.get("/metrics").body.contains(busy));
    vision.server.stop();
}

/// The patches of an image go back once its vectors are there, before its request ends.
#[test]
fn the_patches_of_an_image_are_given_back_once_it_is_encoded() {
    let (patches, vectors) = (64 * 6144, 64 * 4096);
    let vision = with_encoder(Setup::default());
    let (server, encoder) = (&vision.server, &vision.encoder);
    encoder.delay_ms.store(1500, Relaxed);
    let two = chat(vec![
        image_url(&small([5, 0, 0])),
        image_url(&small([0, 5, 0])),
    ]);
    let asking = server.open(CHAT, &two);
    server.wait("encoding", |_| encoder.begun.load(Relaxed) == 1);
    assert_eq!(
        server.metric("rllm:image_memory_bytes"),
        2 * (patches + vectors)
    );
    // The first is done, the second is being encoded: its patches and both vectors are held.
    server.wait("one given back", |s| {
        s.metric("rllm:image_memory_bytes") == patches + 2 * vectors
    });
    assert_eq!(encoder.done.load(Relaxed), 1);
    assert_eq!(receive(asking).status, 200);
    server.wait("given back", |s| s.metric("rllm:image_memory_bytes") == 0);
    vision.server.stop();
}

/// An image that the encoder hangs on fails every request that waits, at once; images get a 503
/// until it lets go, text goes on, and then it is loaded again.
#[test]
fn an_encoder_that_hangs_fails_its_requests_and_is_loaded_again() {
    let vision = with_encoder(limits(|l| l.timeout = Duration::from_millis(300)));
    let (server, encoder) = (&vision.server, &vision.encoder);
    encoder.hang.store(true, Relaxed);
    let first = server.open(CHAT, &chat(vec![image_url(&small([5, 0, 0]))]));
    server.wait("encoding", |_| encoder.begun.load(Relaxed) == 1);
    let second = server.open(CHAT, &chat(vec![image_url(&small([0, 5, 0]))]));
    for asking in [first, second] {
        let reply = within(asking, Duration::from_secs(10));
        assert_eq!(reply.status, 500, "{}", reply.body);
        assert_eq!(
            error(&reply),
            "the image encoder took more than 0.3 s on one image; try again later"
        );
    }
    let reply = server.post(CHAT, &chat(vec![image_url(&small([0, 0, 5]))]));
    assert_eq!(reply.status, 503, "{}", reply.body);
    assert!(
        error(&reply).contains("took more than 0.3 s"),
        "{}",
        reply.body
    );
    ok(server, CHAT, &chat(vec![text("Hi")]));
    assert_eq!(server.metric("rllm:image_encoder_up"), 0);
    encoder.hang.store(false, Relaxed);
    server.wait("loaded again", |s| {
        s.metric("rllm:image_encoder_loads_total") == 2
    });
    assert_eq!(encoder.made.load(Relaxed), 2);
    ok(server, CHAT, &chat(vec![image_url(&small([0, 0, 5]))]));
    let metrics = server.get("/metrics").body;
    assert!(metrics.contains(r#"kind="timeout"} 2"#), "{metrics}");
    vision.server.stop();
}

/// An image that ends just past its deadline is answered once, either way: never lost between the
/// two threads that look at the deadline, and never answered twice. Each request ends in exactly
/// one way, as the counters of the server see it: finished with its vectors (encoded once, no
/// timeout), or failed by the deadline (a timeout, its vectors never given). A request failed and
/// then given its vectors, or the reverse, would move both.
#[test]
fn an_image_just_past_its_deadline_gets_one_answer() {
    let vision = with_encoder(limits(|l| l.timeout = Duration::from_millis(100)));
    let (server, encoder) = (&vision.server, &vision.encoder);
    let counts = |s: &Server| {
        [
            s.metric("rllm:requests_finished_total"),
            s.metric("rllm:requests_failed_total"),
            s.metric("rllm:images_encoded_total"),
            failures(s, "timeout"),
            s.metric("rllm:requests_cancelled_total"),
        ]
    };
    let mut ways = [0; 2];
    for (n, delay) in [95u64, 100, 105, 110, 120, 98, 102, 104]
        .into_iter()
        .enumerate()
    {
        encoder.delay(Duration::from_millis(delay));
        let image = small([n as u8, 9, 9]);
        let before = counts(server);
        let asking = server.open(CHAT, &chat(vec![image_url(&image)]));
        let reply = within(asking, Duration::from_secs(10));
        encoder.delay(Duration::ZERO);
        server.wait("up", |s| s.metric("rllm:image_encoder_up") == 1);
        server.wait("idle", |s| s.waiting() == 0 && s.running() == 0);
        // Long enough for a second answer to show in the counters, if there were one.
        std::thread::sleep(Duration::from_millis(300));
        let after = counts(server);
        let moved: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
        match reply.status {
            200 => {
                assert_eq!(moved, [1, 0, 1, 0, 0], "{delay} ms: finished");
                ways[0] += 1;
            }
            500 => {
                assert_eq!(moved, [0, 1, 0, 1, 0], "{delay} ms: failed");
                ways[1] += 1;
            }
            _ => panic!("{delay}: {}", reply.body),
        }
    }
    println!(
        "DEADLINE answered {} times, failed {} times",
        ways[0], ways[1]
    );
    assert_eq!(server.metric("rllm:image_requests_waiting"), 0);
    vision.server.stop();
}

/// A thread of the encoder that ends fails every request that waits for it; images get a 503 from
/// then on, text goes on.
#[test]
fn an_encoder_thread_that_ends_fails_every_waiting_request() {
    let vision = with_encoder(Setup::default());
    let (server, encoder) = (&vision.server, &vision.encoder);
    encoder.hold.store(true, Relaxed);
    let first = server.open(CHAT, &chat(vec![image_url(&small([6, 0, 0]))]));
    server.wait("encoding", |_| encoder.begun.load(Relaxed) == 1);
    let second = server.open(CHAT, &chat(vec![image_url(&small([0, 6, 0]))]));
    server.wait("both waiting", |s| s.waiting() == 2);
    encoder.end_thread.store(true, Relaxed);
    let said = "this server reads no images now: the thread of the image encoder has ended";
    for asking in [first, second] {
        let reply = within(asking, Duration::from_secs(10));
        assert_eq!(reply.status, 500, "{}", reply.body);
        assert_eq!(error(&reply), said);
    }
    assert_eq!(server.metric("rllm:image_requests_waiting"), 0);
    let reply = server.post(CHAT, &chat(vec![image_url(&small([0, 0, 6]))]));
    assert_eq!(reply.status, 503, "{}", reply.body);
    assert_eq!(error(&reply), said);
    ok(server, CHAT, &chat(vec![text("Hi")]));
    vision.server.stop();
}

/// An encoder that failed or panicked is dropped and loaded anew before the next image.
#[test]
fn an_encoder_that_failed_is_loaded_again() {
    let vision = with_encoder(Setup::default());
    let (server, encoder) = (&vision.server, &vision.encoder);
    assert_eq!(encoder.made.load(Relaxed), 1);
    for (panics, made) in [(false, 2), (true, 3)] {
        *encoder.fault.lock().unwrap() = Some(panics);
        let reply = server.post(CHAT, &chat(vec![image_url(&small([7, made, 0]))]));
        assert_eq!(reply.status, 500, "{}", reply.body);
        *encoder.fault.lock().unwrap() = None;
        ok(server, CHAT, &chat(vec![image_url(&small([7, made, 0]))]));
        assert_eq!(encoder.made.load(Relaxed), made as usize);
    }
    assert_eq!(server.metric("rllm:image_encoder_loads_total"), 3);
    vision.server.stop();
}

/// An encoder that does not load: images get a 503 that says so, text goes on.
#[test]
fn an_encoder_that_does_not_load_refuses_images_and_text_goes_on() {
    let encoder = FakeEncoder::default();
    encoder.fail_load.store(true, Relaxed);
    let setup = Setup {
        encoder: Some(encoder),
        ..Setup::default()
    };
    let vision = with_encoder(setup);
    let server = &vision.server;
    let reply = server.post(CHAT, &chat(vec![image_url(&small([8, 0, 0]))]));
    assert_eq!(reply.status, 503, "{}", reply.body);
    assert_eq!(
        error(&reply),
        "this server reads no images now: the image encoder did not load: the fake encoder was \
         told not to load"
    );
    ok(server, CHAT, &chat(vec![text("Hi")]));
    assert_eq!(server.metric("rllm:image_encoder_up"), 0);
    vision.server.stop();
}

/// A client that leaves while its image is encoded stops it between two steps, and the memory of
/// images is back where it was.
#[test]
fn a_client_that_leaves_gives_its_memory_back() {
    let vision = with_encoder(Setup::default());
    let (server, encoder) = (&vision.server, &vision.encoder);
    assert_eq!(server.metric("rllm:image_memory_bytes"), 0);
    encoder.hold.store(true, Relaxed);
    let asking = server.open(CHAT, &chat(vec![image_url(&small([9, 0, 0]))]));
    server.wait("encoding", |_| encoder.begun.load(Relaxed) == 1);
    assert!(server.metric("rllm:image_memory_bytes") > 0);
    drop(asking);
    server.wait("cancelled", |_| encoder.cancelled.load(Relaxed) == 1);
    server.wait("given back", |s| s.metric("rllm:image_memory_bytes") == 0);
    assert_eq!(server.metric("rllm:images_cancelled_total"), 1);
    encoder.hold.store(false, Relaxed);
    vision.server.stop();
}

/// What `/metrics` says of images, and `multimodal_tokens` in the usage of a stream.
#[test]
fn metrics_and_the_usage_of_a_stream_say_what_became_of_images() {
    let vision = with_encoder(Setup::default());
    let server = &vision.server;
    let image = small([10, 0, 0]);
    let mut body = chat(vec![text("?"), image_url(&image)]);
    body["stream"] = json!(true);
    body["stream_options"] = json!({"include_usage": true});
    let events = server.post(CHAT, &body).events();
    let usage = &events.last().unwrap()["usage"];
    assert_eq!(
        usage["prompt_tokens_details"]["multimodal_tokens"],
        json!({"image": 64})
    );
    // The same as the whole answer.
    let whole = ok(server, CHAT, &chat(vec![text("?"), image_url(&image)]));
    assert_eq!(
        whole["usage"]["prompt_tokens_details"]["multimodal_tokens"],
        usage["prompt_tokens_details"]["multimodal_tokens"]
    );
    // A stream without images is as before.
    body["messages"][0]["content"] = json!("Hi");
    let events = server.post(CHAT, &body).events();
    let usage = &events.last().unwrap()["usage"];
    assert!(
        usage["prompt_tokens_details"]
            .get("multimodal_tokens")
            .is_none()
    );
    for (name, value) in [
        ("rllm:image_requests_total", 2),
        ("rllm:images_total", 2),
        // The second request has the same file, and its vectors were kept.
        ("rllm:images_decoded_total", 1),
        ("rllm:images_encoded_total", 1),
        ("rllm:image_cache_hits_total", 1),
        ("rllm:image_requests_waiting", 0),
        ("rllm:image_memory_bytes", 0),
        ("rllm:image_encoder_up", 1),
        ("rllm:image_encoder_loads_total", 1),
    ] {
        assert_eq!(server.metric(name), value, "{name}");
    }
    assert!(server.number("rllm:image_encode_seconds_total").unwrap() >= 0.0);
    let metrics = server.get("/metrics").body;
    for kind in ["file", "busy", "down", "encoder", "timeout", "stopped"] {
        let line = format!(
            r#"rllm:image_failures_total{{engine="0",model_name="{MODEL}",kind="{kind}"}} 0"#
        );
        assert!(metrics.contains(&line), "{line}");
    }
    vision.server.stop();
}

/// On the second card the encoder is loaded only while the front there is live. While it is down
/// images get a 503 and text goes on; when it is back, so is the encoder.
#[test]
fn the_encoder_follows_the_front_down_and_back() {
    const CHUNK: usize = 2048;
    let mut setup = Setup {
        context: 4 * CHUNK,
        image_gate: rllm_server::vision::Gate::Front,
        ..Setup::default()
    };
    let encoder = FakeEncoder::default();
    setup.encoder = Some(encoder.clone());
    let front = rllm_server::scripted::FakeFront {
        faults: 1,
        ..rllm_server::scripted::FakeFront::new(10)
    };
    let turns = front.turns.clone();
    let vision = with(setup, move |m| m.front = Some(front));
    let server = &vision.server;
    server.wait("loaded", |s| s.metric("rllm:image_encoder_up") == 1);
    ok(server, CHAT, &chat(vec![image_url(&small([11, 0, 0]))]));
    // A long prompt through the front kills it; it is read on one card.
    let long = json!({"model": MODEL, "prompt": vec![65; 2 * CHUNK + 1], "max_tokens": 2});
    assert_eq!(server.post(TEXT, &long).status, 200);
    server.wait("unloaded", |s| s.metric("rllm:image_encoder_up") == 0);
    let reply = server.post(CHAT, &chat(vec![image_url(&small([0, 11, 0]))]));
    assert_eq!(reply.status, 503, "{}", reply.body);
    assert_eq!(
        error(&reply),
        "this server reads no images now: the second card that reads them is dead, text goes on"
    );
    ok(server, CHAT, &chat(vec![text("Hi")]));
    // It comes back: a warm-up, then live.
    turns
        .lock()
        .unwrap()
        .push_back(rllm_runtime::model::FrontTurn::WarmUp);
    server.wait("loaded again", |s| {
        s.metric("rllm:image_encoder_loads_total") == 2 && s.metric("rllm:image_encoder_up") == 1
    });
    ok(server, CHAT, &chat(vec![image_url(&small([0, 11, 0]))]));
    assert_eq!(encoder.made.load(Relaxed), 2);
    vision.server.stop();
}

/// The front dies while an image is being read. That request gets a clear error, the encoder stops
/// between two steps, the memory of images is back where it was, and text goes on.
#[test]
fn the_front_that_dies_while_an_image_is_read_fails_that_request_only() {
    const CHUNK: usize = 2048;
    let mut setup = Setup {
        context: 4 * CHUNK,
        image_gate: rllm_server::vision::Gate::Front,
        ..Setup::default()
    };
    let encoder = FakeEncoder::default();
    setup.encoder = Some(encoder.clone());
    let front = rllm_server::scripted::FakeFront {
        faults: 1,
        ..rllm_server::scripted::FakeFront::new(10)
    };
    let vision = with(setup, move |m| m.front = Some(front));
    let server = &vision.server;
    server.wait("loaded", |s| s.metric("rllm:image_encoder_up") == 1);
    encoder.hold.store(true, Relaxed);
    let asking = server.open(CHAT, &chat(vec![image_url(&small([12, 0, 0]))]));
    server.wait("encoding", |_| encoder.begun.load(Relaxed) == 1);
    let long = json!({"model": MODEL, "prompt": vec![65; 2 * CHUNK + 1], "max_tokens": 2});
    assert_eq!(server.post(TEXT, &long).status, 200);
    let reply = within(asking, Duration::from_secs(10));
    assert_eq!(reply.status, 500, "{}", reply.body);
    assert_eq!(
        error(&reply),
        "this server reads no images now: the second card that reads them went down while it \
         read this one"
    );
    assert_eq!(encoder.cancelled.load(Relaxed), 1);
    assert_eq!(encoder.done.load(Relaxed), 0);
    server.wait("given back", |s| s.metric("rllm:image_memory_bytes") == 0);
    server.wait("unloaded", |s| s.metric("rllm:image_encoder_up") == 0);
    ok(server, CHAT, &chat(vec![text("Hi")]));
    encoder.hold.store(false, Relaxed);
    vision.server.stop();
}

/// An image whose header allows more than `--image-decode-mib` is refused before it decodes, and
/// images being decoded never take more than it at once.
#[test]
fn decoding_stays_within_its_memory() {
    let vision = with_encoder(limits(|l| l.decode_bytes = 100 << 20));
    let reply = vision.server.post(CHAT, &chat(vec![image_url(huge())]));
    assert_eq!(reply.status, 400, "{}", reply.body);
    assert!(
        error(&reply).contains("--image-decode-mib"),
        "{}",
        reply.body
    );
    assert_eq!(vision.server.metric("rllm:images_decoded_total"), 0);
    vision.server.stop();

    // Two places to decode, but room for one of the largest images only (about 4,028 MiB).
    let vision = with_encoder(limits(|l| {
        l.decoders = 2;
        l.decode_bytes = 4100 << 20;
    }));
    let server = &vision.server;
    let body = chat(vec![image_url(huge())]);
    let asking: Vec<_> = (0..2).map(|_| server.open(CHAT, &body)).collect();
    let mut most = 0;
    while server.metric("rllm:images_decoded_total") < 2 {
        most = most.max(server.metric("rllm:images_decoding"));
        std::thread::sleep(Duration::from_millis(20));
    }
    for asking in asking {
        assert_eq!(within(asking, Duration::from_secs(60)).status, 200);
    }
    assert_eq!(most, 1);
    vision.server.stop();
}

/// Requests whose images failed in this way, as `/metrics` counts them.
fn failures(server: &Server, kind: &str) -> u64 {
    let text = server.get("/metrics").body;
    let line = text
        .lines()
        .find(|l| {
            l.starts_with("rllm:image_failures_total{") && l.contains(&format!("kind=\"{kind}\""))
        })
        .unwrap_or_else(|| panic!("no failures of kind {kind}"));
    line.rsplit(' ').next().unwrap().parse().unwrap()
}

/// The encoder hangs, the deadline fails the request it has; a request that was decoding then (it
/// passed the check of the encoder before) comes to the engine thread after: it gets the 503 of a
/// hung encoder at once, not a wait for ever.
#[test]
fn a_request_that_decoded_while_the_deadline_fired_gets_the_503_at_once() {
    let vision = with_encoder(limits(|l| {
        l.timeout = Duration::from_secs(1);
        l.decoders = 1;
    }));
    let (server, encoder) = (&vision.server, &vision.encoder);
    let late_body = chat(vec![image_url(huge())]);
    encoder.hang.store(true, Relaxed);
    let first = server.open(CHAT, &chat(vec![image_url(&small([13, 0, 0]))]));
    server.wait("encoding", |_| encoder.begun.load(Relaxed) == 1);
    // Some 2 s to decode: still decoding when the deadline fires.
    let late = server.open(CHAT, &late_body);
    server.wait("decoding", |s| s.metric("rllm:images_decoding") == 1);
    let reply = within(first, Duration::from_secs(10));
    assert_eq!(reply.status, 500, "{}", reply.body);
    assert_eq!(
        error(&reply),
        "the image encoder took more than 1 s on one image; try again later"
    );
    assert_eq!(server.metric("rllm:images_decoding"), 1, "decoded too soon");
    let reply = within(late, Duration::from_secs(30));
    assert_eq!(reply.status, 503, "{}", reply.body);
    assert_eq!(
        error(&reply),
        "this server reads no images now: the image encoder took more than 1 s on one image"
    );
    assert_eq!(server.metric("rllm:images_decoded_total"), 2);
    assert_eq!(server.metric("rllm:image_requests_waiting"), 0);
    // Only the patches of the image that the encoder hangs on: 64 tokens of 6 KiB.
    assert_eq!(server.metric("rllm:image_memory_bytes"), 64 * 6144);
    ok(server, CHAT, &chat(vec![text("Hi")]));
    encoder.hang.store(false, Relaxed);
    server.wait("loaded again", |s| s.metric("rllm:image_encoder_up") == 1);
    server.wait("given back", |s| s.metric("rllm:image_memory_bytes") == 0);
    ok(server, CHAT, &chat(vec![image_url(&small([13, 0, 0]))]));
    vision.server.stop();
}

/// A request has its own deadline whatever the encoder does. The encoder fails, its load hangs: the
/// request queued behind ends `--image-timeout-s` after the last image the encoder gave; one that
/// comes meanwhile gets a 503 at once; past the load's own limit the encoder is down and says why.
#[test]
fn a_request_behind_a_load_that_hangs_ends_at_its_own_deadline() {
    let vision = with_encoder(limits(|l| {
        l.timeout = Duration::from_secs(1);
        l.load_timeout = Duration::from_secs(3);
    }));
    let (server, encoder) = (&vision.server, &vision.encoder);
    encoder.delay(Duration::from_millis(300));
    *encoder.fault.lock().unwrap() = Some(false);
    encoder.hang_load.store(true, Relaxed);
    let first = server.open(CHAT, &chat(vec![image_url(&small([14, 0, 0]))]));
    server.wait("encoding", |_| encoder.begun.load(Relaxed) == 1);
    let behind = server.open(CHAT, &chat(vec![image_url(&small([0, 14, 0]))]));
    server.wait("waiting", |s| s.metric("rllm:image_requests_waiting") == 2);
    let reply = within(first, Duration::from_secs(10));
    assert_eq!(reply.status, 500, "{}", reply.body);
    // The encoder failed and is loaded again: the load hangs, the request behind waits.
    server.wait("loading", |s| s.metric("rllm:image_encoder_up") == 0);
    let reply = server.post(CHAT, &chat(vec![image_url(&small([0, 0, 14]))]));
    assert_eq!(reply.status, 503, "{}", reply.body);
    assert_eq!(
        error(&reply),
        "the image encoder is loading; try again later"
    );
    // Before the load is late (3 s): its own deadline, 1 s after the last image.
    let reply = within(behind, Duration::from_secs(10));
    assert_eq!(reply.status, 500, "{}", reply.body);
    assert_eq!(
        error(&reply),
        "the image encoder gave no image for 1 s while this request waited; try again later"
    );
    // Past the limit of a load: down, and why.
    server.wait("load late", |s| {
        let reply = s.post(CHAT, &chat(vec![image_url(&small([0, 0, 14]))]));
        reply.status == 503
            && error(&reply)
                == "this server reads no images now: the image encoder has been loading for \
                    more than 3 s"
    });
    assert_eq!(failures(server, "timeout"), 1);
    ok(server, CHAT, &chat(vec![text("Hi")]));
    *encoder.fault.lock().unwrap() = None;
    encoder.hang_load.store(false, Relaxed);
    server.wait("loaded again", |s| s.metric("rllm:image_encoder_up") == 1);
    ok(server, CHAT, &chat(vec![image_url(&small([0, 0, 14]))]));
    vision.server.stop();
}

/// A request with images takes its place in the queue before it decodes, and keeps it until the
/// engine thread has it. With a queue of two, of four large images sent together two are refused at
/// once, never decoded.
#[test]
fn requests_with_images_take_their_place_in_the_queue_before_they_decode() {
    let vision = with_encoder(Setup {
        queue: 2,
        ..limits(|l| l.decoders = 1)
    });
    let (server, encoder) = (&vision.server, &vision.encoder);
    encoder.hold.store(true, Relaxed);
    let body = chat(vec![image_url(huge())]);
    let (done, replies) = std::sync::mpsc::channel();
    for asking in (0..4).map(|_| server.open(CHAT, &body)) {
        let done = done.clone();
        std::thread::spawn(move || done.send(within(asking, Duration::from_secs(60))));
    }
    // Two are refused at once; two decode, one after the other, and wait for the encoder.
    for _ in 0..2 {
        let reply = replies.recv_timeout(Duration::from_secs(30)).unwrap();
        assert_eq!(reply.status, 429, "{}", reply.body);
    }
    server.wait("both decoded and waiting", |s| {
        s.metric("rllm:images_decoded_total") == 2 && s.metric("rllm:image_requests_waiting") == 2
    });
    assert!(
        replies.try_recv().is_err(),
        "a third answer while the encoder holds"
    );
    encoder.hold.store(false, Relaxed);
    for _ in 0..2 {
        let reply = replies.recv_timeout(Duration::from_secs(30)).unwrap();
        assert_eq!(reply.status, 200, "{}", reply.body);
    }
    // The refused were never decoded.
    assert_eq!(server.metric("rllm:images_decoded_total"), 2);
    assert_eq!(failures(server, "busy"), 2);
    vision.server.stop();
}

/// The bytes of a file count in the memory of images until it is decoded, so requests that wait for
/// a decoder cannot hold more than `--image-ram-mib` of files.
#[test]
fn the_bytes_of_a_file_count_in_the_memory_of_images_until_it_is_decoded() {
    let vision = with_encoder(limits(|l| l.decoders = 1));
    let (server, encoder) = (&vision.server, &vision.encoder);
    encoder.hold.store(true, Relaxed);
    let (file, tokens) = (huge().len() as u64, 16_384u64);
    let shares = tokens * (6144 + 4096);
    let asking = server.open(CHAT, &chat(vec![image_url(huge())]));
    server.wait("decoding", |s| s.metric("rllm:images_decoding") == 1);
    assert_eq!(server.metric("rllm:image_memory_bytes"), shares + file);
    server.wait("decoded", |s| s.metric("rllm:images_decoded_total") == 1);
    server.wait("file gone", |s| {
        s.metric("rllm:image_memory_bytes") == shares
    });
    encoder.hold.store(false, Relaxed);
    assert_eq!(within(asking, Duration::from_secs(30)).status, 200);
    server.wait("given back", |s| s.metric("rllm:image_memory_bytes") == 0);
    vision.server.stop();
    // A budget with room for the patches and vectors but not the file too: never fits.
    let vision = with_encoder(limits(|l| l.held_bytes = shares + file - 1));
    let reply = vision.server.post(CHAT, &chat(vec![image_url(huge())]));
    assert_eq!(reply.status, 400, "{}", reply.body);
    assert!(error(&reply).contains("--image-ram-mib"), "{}", reply.body);
    assert_eq!(vision.server.metric("rllm:images_decoded_total"), 0);
    vision.server.stop();
}
