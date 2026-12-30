//! Nothing that a client sent is in what the server prints. Every value and every name of a field
//! of every request becomes a strange text in turn, in requests that are right and in broken ones,
//! and then all that the program printed is searched for it.
#[allow(dead_code)]
mod common;
mod marks;
#[allow(dead_code)]
mod program;

use common::{CHAT, TEXT, receive, send};
use marks::{MARK, Marks, changes, right};
use program::{Dir, Program};
use serde_json::json;
use std::{
    io::Write,
    net::{SocketAddr, TcpStream},
};

const KEY: &str = "zqxj-the-key";

/// Bytes that are no HTTP, or stop in the middle. Whatever comes back is dropped.
fn raw(at: SocketAddr, bytes: &[u8]) {
    let mut stream = TcpStream::connect(at).unwrap();
    let _ = stream.write_all(bytes);
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let _ = std::io::copy(&mut stream, &mut std::io::sink());
}

#[test]
fn nothing_that_a_client_sent_is_in_the_log() {
    let dir = Dir::new();
    let mut program = Program::fake(
        &dir,
        &["--front-gpu", "GPU-made-up"],
        &[("NINFER_KEY", KEY)],
    );
    let at = program.at;
    let key = format!("Bearer {KEY}");
    let auth = ("authorization", key.as_str());
    while TcpStream::connect(at).is_err() {
        assert!(program.ended().is_none(), "it ended: {}", program.kill());
    }
    let mut marks = Marks(0);
    let mut answers = [0usize; 6];
    let mut post = |path: &str, headers: &[(&str, &str)], body: &str| {
        let status = receive(send(at, "POST", path, headers, body)).status;
        answers[usize::from(status / 100)] += 1;
        status
    };
    while post(
        TEXT,
        &[auth],
        &json!({"prompt": "a", "max_tokens": 1}).to_string(),
    ) != 200
    {}

    for (path, body) in right(&mut marks) {
        let whole = body.to_string();
        assert_eq!(post(path, &[auth], &whole), 200, "{path} {whole}");
        for changed in changes(&body, &mut marks) {
            post(path, &[auth], &changed.to_string());
        }
        // Cut off in the middle of a text, no JSON, not the key.
        let half = (whole.len() / 2..)
            .find(|&i| whole.is_char_boundary(i))
            .unwrap();
        post(path, &[auth], &whole[..half]);
        post(path, &[auth], &format!("{}{whole}", marks.next()));
        post(path, &[("authorization", &marks.next())], &whole);
        post(path, &[("x-api-key", &marks.next())], &whole);
        for name in [
            "content-type",
            "x-rllm-front",
            "x-rllm-prefix",
            "x-rllm-poke",
            "x-request-id",
        ] {
            post(path, &[auth, (name, &marks.next())], &whole);
        }
        post(
            path,
            &[auth, (&marks.next().replace('é', "-"), "1")],
            &whole,
        );
        post(
            &format!("{path}?{}=1", marks.next().replace('é', "-")),
            &[auth],
            &whole,
        );
        // Leaves before its answer.
        drop(send(at, "POST", path, &[auth], &whole));
        raw(
            at,
            format!("POST {path} HTTP/1.1\r\n{}: ", marks.next()).as_bytes(),
        );
        raw(
            at,
            format!("{} {path} {}\r\n\r\n", marks.next(), marks.next()).as_bytes(),
        );
        let mut bytes = format!(
            "POST {path} HTTP/1.1\r\nhost: a\r\n{}: {key}\r\n\
            content-type: application/json\r\ncontent-length: 9\r\n\r\n{MARK}",
            auth.0
        )
        .into_bytes();
        bytes.extend([0xff, 0xfe, 0, 1, 2]);
        raw(at, &bytes);
    }
    for method in ["GET", "PUT", "DELETE", MARK] {
        for path in [
            "/health",
            "/metrics",
            "/v1/models",
            CHAT,
            "/zqxj/zqxj",
            "/%7a%71?zqxj",
        ] {
            receive(send(at, method, path, &[auth], MARK));
        }
    }
    // What the server says of itself has none of it either.
    let metrics = receive(send(at, "GET", "/metrics", &[], "")).body;
    assert!(!metrics.contains(MARK), "{metrics}");
    let said = program.kill();
    println!(
        "{} marks, answers by hundreds {answers:?}, {} bytes of log",
        marks.0,
        said.len()
    );
    // Many of them were run, and many refused; and the log is that of this server.
    assert!(answers[2] > 100 && answers[4] > 100, "{answers:?}");
    assert!(said.matches("finished, prompt").count() > 100);
    assert!(said.matches("ignored fields: ").count() > 20);
    let found: Vec<&str> = said.lines().filter(|line| line.contains(MARK)).collect();
    assert!(
        found.is_empty(),
        "{} lines, such as {:?}",
        found.len(),
        &found[..found.len().min(5)]
    );
    assert!(!said.contains("panic"), "{said}");
}
