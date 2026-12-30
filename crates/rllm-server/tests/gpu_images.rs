//! Kept prefixes and a strip that dies, with images, through the server, with the real image
//! encoder and the real `Model` with made-up weights, on the one card of this machine: the strip
//! runs on a context of its own there, as in `gpu.rs`, and the encoder beside it. The encoder needs
//! the vision kit, named as in `gpu_vision.rs`. `--features testing`: the strip dies by
//! the header `x-rllm-poke`, which no other build reads.
#[allow(dead_code)]
mod common;

use base64::{Engine, prelude::BASE64_STANDARD};
use common::*;
use rllm_cuda::Card;
use rllm_runtime::{
    kv_format::FP8,
    model::{Backoff, testing::Fixture},
};
use rllm_server::{
    front::{Cards, Flags, Start},
    metrics::Metrics,
    vision::{Gate, card::Place},
};
use rllm_text::tokenizer::Tokenizer;
use serde_json::{Value, json};
use std::{
    path::PathBuf,
    sync::{Arc, OnceLock, mpsc},
    time::Duration,
};

/// Tokens that a model of the real shape draws from.
const VOCAB: u32 = 248_320;
const BLOCK: usize = 2048;
const CONTEXT: usize = 4 * BLOCK;
const NAMES: [&str; 9] = [
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
];

/// Every token that the model may draw has a text, and the control tokens are among them.
fn vocabulary() -> Arc<Tokenizer> {
    static TOKENIZER: OnceLock<Arc<Tokenizer>> = OnceLock::new();
    let load = || {
        let dir = std::env::temp_dir().join(format!("rllm-server-images-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let texts = VOCAB - NAMES.len() as u32;
        let line = |id: u32| {
            let text = u8::try_from(id).map_or_else(|_| format!("{id:05x} ").into(), |b| vec![b]);
            format!("{} {id}\n", BASE64_STANDARD.encode(text))
        };
        let lines: String = (0..texts).map(line).collect();
        let added: serde_json::Map<_, _> = (texts..)
            .zip(NAMES)
            .map(|(id, name)| (id.to_string(), json!({"content": name})))
            .collect();
        let config = json!({"added_tokens_decoder": added}).to_string();
        std::fs::write(dir.join("tiktoken.model"), lines).unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), config).unwrap();
        let tokenizer = Tokenizer::load(&dir).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        Arc::new(tokenizer)
    };
    TOKENIZER.get_or_init(load).clone()
}

/// `name` from the environment, or `default` below the kit.
fn kit(name: &str, default: &str) -> PathBuf {
    let path = std::env::var_os(name).map_or_else(
        || {
            let kit = std::env::var_os("RLLM_VISION_KIT").expect("set RLLM_VISION_KIT");
            PathBuf::from(kit).join(default)
        },
        PathBuf::from,
    );
    // The server would come up without its encoder, and the test wait for it to the end.
    assert!(path.is_file(), "there is no {}", path.display());
    path
}

/// Two sessions, a strip of ten layers that comes back 2 s after it died, the encoder beside it while
/// it is live, and prefixes kept: what `rllm-server` starts with images on the second card.
fn serve() -> Server {
    let same = Card {
        ordinal: 0,
        uuid: "GPU-the-same-card".into(),
        name: "the same card".into(),
        total_bytes: 16 << 30,
    };
    let flags = Flags {
        front_gpu: Some(same.uuid.clone()),
        timeout_ms: Some(2000),
        ..Flags::default()
    };
    let setup = Setup {
        context: CONTEXT,
        drain: Duration::from_secs(60),
        patience: Duration::from_secs(600),
        real_encoder: Some(Place {
            weights: kit("RLLM_VISION_WEIGHTS", "visual.safetensors"),
            config: kit("RLLM_VISION_CONFIG", "config.json"),
            ordinal: 0,
        }),
        image_gate: Gate::Front,
        ..Setup::default()
    };
    let mut start = Start {
        mode: flags.mode(),
        cards: Cards {
            main: None,
            front: Some(same),
        },
        state: None,
        lines: Vec::new(),
    };
    let (give, take) = mpsc::channel::<Arc<Metrics>>();
    let engine = engine_over(&setup, vocabulary(), move |worker, left| {
        let invalid = rllm_runtime::RuntimeError::Invalid;
        let run = || {
            let fixture = Fixture::new()?;
            let k = flags.k();
            let open = |_: &Card| fixture.front(&FP8, k, CONTEXT).map_err(|e| e.to_string());
            let band = start.before_main(open).map_err(invalid)?;
            fixture.with_kv(&FP8, 2, CONTEXT, 2 * CONTEXT, |model| {
                let metrics = take.recv().unwrap();
                let mut revive = fixture.revive(&FP8, CONTEXT);
                revive.backoff = Backoff::new(Duration::from_secs(2), 100);
                fixture.revive_with_bands(model, &FP8, k, CONTEXT);
                start
                    .after_main(model, band, &flags, &metrics.front, |_| revive)
                    .map_err(invalid)?;
                assert_eq!(start.state, None, "the strip did not come up");
                model.keep_prefixes(Some(4 << 30))?;
                let ended = worker.run(&mut *model);
                let [mapped, reserved, ..] = model.kv_pages();
                let _ = left.send((mapped, reserved));
                Ok(ended)
            })
        };
        run().map_err(|e| {
            eprintln!("the server did not start: {e}");
            e.to_string()
        })?
    });
    give.send(engine.metrics.clone()).unwrap();
    let server = Server::over(setup, vocabulary(), engine);
    server.wait("ready", |s| s.get("/health").status == 200);
    server.wait("the encoder", |s| {
        s.metric("rllm:image_encoder_up") == 1 && s.get("/health").json()["front"] == "live"
    });
    server
}

// Pictures.

fn chunk(kind: &[u8], data: &[u8]) -> Vec<u8> {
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
    let mut c = (data.len() as u32).to_be_bytes().to_vec();
    c.extend_from_slice(kind);
    c.extend_from_slice(data);
    c.extend_from_slice(&(!crc).to_be_bytes());
    c
}

/// A PNG of `side` x `side` pixels, one half in each colour, that claims `image_id` in its EXIF.
fn halves(side: usize, [left, right]: [[u8; 3]; 2], image_id: Option<&str>) -> Vec<u8> {
    let row: Vec<u8> = std::iter::once(0)
        .chain((0..side).flat_map(|x| if x < side / 2 { left } else { right }))
        .collect();
    let mut head = [(side as u32).to_be_bytes(); 2].concat();
    head.extend([8, 2, 0, 0, 0]);
    let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
    file.extend(chunk(b"IHDR", &head));
    if let Some(id) = image_id {
        // One tag, ImageID (0x800D), of ASCII.
        let mut exif = b"MM\0*\0\0\0\x08\0\x01\x80\x0d\0\x02".to_vec();
        exif.extend((id.len() as u32 + 1).to_be_bytes());
        exif.extend([0, 0, 0, 26, 0, 0, 0, 0]);
        exif.extend(id.bytes().chain([0]));
        file.extend(chunk(b"eXIf", &exif));
    }
    let data = miniz_oxide::deflate::compress_to_vec_zlib(&row.repeat(side), 6);
    file.extend(chunk(b"IDAT", &data));
    file.extend(chunk(b"IEND", b""));
    file
}

const RED: [u8; 3] = [255, 0, 0];
const BLUE: [u8; 3] = [0, 0, 255];

/// A question about `picture` after `before` bytes of text and before `after` of them. A byte is a
/// token of the made-up vocabulary.
fn about(picture: &[u8], before: usize, after: usize) -> Value {
    let words = |n: usize| -> String {
        let letters = b"the quick brown fox jumps over the lazy dog, again and again; ";
        (0..n)
            .map(|i| letters[i * 7 % letters.len()] as char)
            .collect()
    };
    let url = format!("data:image/png;base64,{}", BASE64_STANDARD.encode(picture));
    let content = json!([
        {"type": "text", "text": words(before)},
        {"type": "image_url", "image_url": {"url": url}},
        {"type": "text", "text": words(after)},
    ]);
    json!({"model": MODEL, "max_tokens": 16, "ignore_eos": true, "temperature": 0,
           "messages": [{"role": "user", "content": content}]})
}

fn asked(server: &Server, body: &Value, headers: &[(&str, &str)]) -> (String, u64) {
    let reply = receive(send(server.at, "POST", CHAT, headers, &body.to_string()));
    assert_eq!(reply.status, 200, "{}", reply.body);
    let reply = reply.json();
    let message = reply["choices"][0]["message"].to_string();
    let cached = &reply["usage"]["prompt_tokens_details"]["cached_tokens"];
    (message, cached.as_u64().unwrap_or(0))
}

/// The same words and another picture of the same size, both files claiming one ImageID, with the
/// prefixes kept. The second picture gets what it gets with the store off, not what the first got,
/// and of the first it finds the text before it at most; and the first is still there.
#[test]
#[ignore = "requires CUDA with 14 GB free, NVRTC and the vision kit"]
fn gpu_another_picture_of_one_size_and_image_id_answers_as_itself_with_the_store_on() {
    const ID: Option<&str> = Some("7d4b2a51-8c0e-4f0b-9a57-0d8f3c6e1b24");
    const OFF: [(&str, &str); 1] = [("x-rllm-prefix", "off")];
    let server = serve();
    let one = halves(512, [RED, BLUE], ID);
    let two = halves(512, [BLUE, RED], ID);
    // 256 tokens of image: after a block of text and more, and before any text.
    for (before, after) in [(BLOCK + 300, 2 * BLOCK), (0, 3 * BLOCK)] {
        let ask = [&one, &two].map(|picture| about(picture, before, after));
        let off = [0, 1].map(|i| asked(&server, &ask[i], &OFF));
        assert_eq!((off[0].1, off[1].1), (0, 0), "restored without the store");
        assert_ne!(off[0].0, off[1].0, "the two pictures answer alike");
        let image_end = (before + 256) as u64;
        asked(&server, &ask[0], &[]);
        for (i, name) in [(0, "one"), (1, "two"), (1, "two"), (0, "one")] {
            let (answer, cached) = asked(&server, &ask[i], &[]);
            println!("STORE SERVER after {before} tokens of text, {name}: cached {cached}");
            assert_eq!(answer, off[i].0, "{name}: other than with the store off");
            assert_ne!(answer, off[1 - i].0);
            if i == 0 {
                assert!(
                    cached >= image_end,
                    "the store gave {cached} of {image_end}"
                );
            }
        }
    }
    assert_eq!(server.metric("rllm:requests_failed_total"), 0);
    server.stop();
}

/// With the real encoder: the strip is killed while the encoder reads a large image. The image gets
/// a clear error and nothing of it stays; the prompt under the strip that dies answers as on one
/// card, and a text session beside it ends without an error; while the strip is away an image is
/// refused with a 503; and once it lives again the encoder is loaded again and an image answers as
/// before.
#[cfg(feature = "testing")]
#[test]
#[ignore = "requires CUDA with 14 GB free, NVRTC and the vision kit"]
fn gpu_the_strip_killed_while_the_encoder_reads_an_image() {
    const NOW: &str = "rllm:image_encode_seconds_total";
    let server = serve();
    let small = about(&halves(256, [RED, BLUE], None), 20, 20);
    let (before, _) = asked(&server, &small, &[("x-rllm-prefix", "off")]);
    let long: Vec<u32> = (0..3 * BLOCK as u32 + 3)
        .map(|i| i * 7919 % 200_000)
        .collect();
    let text = json!({"model": MODEL, "prompt": long, "max_tokens": 1, "ignore_eos": true,
                      "temperature": 0});
    let read = |headers: &[(&str, &str)]| {
        let headers = [headers, &[("x-rllm-prefix", "off")]].concat();
        let reply = receive(send(server.at, "POST", TEXT, &headers, &text.to_string()));
        assert_eq!(reply.status, 200, "{}", reply.body);
        reply.json()["choices"][0]["text"].to_string()
    };
    let alone = read(&[("x-rllm-front", "off")]);
    let (encoded, read_s) = (
        server.metric("rllm:images_encoded_total"),
        server.number(NOW),
    );

    let session = json!({"model": MODEL, "prompt": [5, 6, 7], "max_tokens": 400,
        "ignore_eos": true, "temperature": 0, "stream": true});
    let session = server.open(TEXT, &session);
    let picture = about(&halves(4096, [BLUE, RED], None), 20, 20);
    // The context has no room for the 16,384 tokens of the largest one.
    let picture_2048 = about(&halves(2048, [BLUE, RED], None), 20, 20);
    let refused = server.post(CHAT, &picture);
    assert_eq!(refused.status, 400, "{}", refused.body);
    let asking = server.open(CHAT, &picture_2048);
    server.wait("encoding", |s| {
        s.metric("rllm:image_requests_waiting") == 1 && s.metric("rllm:images_decoding") == 0
    });
    let killed = read(&[("x-rllm-poke", "kill:1")]);
    assert_eq!(killed, alone, "the prompt under the strip that died");
    let reply = receive(asking);
    println!(
        "STRIP SERVER the image: HTTP {}, {}; encoded {encoded} -> {}, seconds {read_s:?} -> {:?}",
        reply.status,
        reply.body,
        server.metric("rllm:images_encoded_total"),
        server.number(NOW)
    );
    assert_eq!(server.metric("rllm:front_deaths_total"), 1);
    assert_eq!(reply.status, 500, "{}", reply.body);
    let why = "the second card that reads them went down while it read this one";
    assert!(reply.body.contains(why), "{}", reply.body);
    assert_eq!(server.metric("rllm:images_encoded_total"), encoded);
    server.wait("given back", |s| s.metric("rllm:image_memory_bytes") == 0);
    if server.metric("rllm:image_encoder_up") == 0 {
        let away = server.post(CHAT, &small);
        // It may be back by the time this one is read.
        assert!([200, 503].contains(&away.status), "{}", away.body);
        println!(
            "STRIP SERVER while away: HTTP {}, {}",
            away.status, away.body
        );
    }
    let session = receive(session);
    assert_eq!(session.status, 200);
    let last = session.events().pop().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "length", "{last}");

    server.wait("live again", |s| {
        s.metric("rllm:image_encoder_up") == 1 && s.get("/health").json()["front"] == "live"
    });
    assert_eq!(server.metric("rllm:front_revives_total"), 1);
    assert_eq!(server.metric("rllm:image_encoder_loads_total"), 2);
    let (after, _) = asked(&server, &small, &[("x-rllm-prefix", "off")]);
    assert_eq!(after, before, "the small image after the revival");
    let big = server.post(CHAT, &picture_2048);
    assert_eq!(big.status, 200, "{}", big.body);
    assert_eq!(server.metric("rllm:images_encoded_total"), encoded + 1);
    assert_eq!(read(&[]), alone, "through the strip that came back");
    server.stop();
}
