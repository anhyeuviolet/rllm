//! The service key, as `Authorization: Bearer KEY` or `x-api-key: KEY`.
use crate::{Shared, http, policy};
use axum::{
    body::HttpBody,
    extract::{Request, State},
    http::{HeaderMap, StatusCode, header},
    middleware::Next,
    response::Response,
};
use futures_util::StreamExt;
use serde_json::json;

pub async fn check(State(app): Shared, request: Request, next: Next) -> Response {
    match &app.config.key {
        Some(key) if !holds(request.headers(), key) => {
            drop_body(request).await;
            http::json(StatusCode::UNAUTHORIZED, &json!({"error": "Unauthorized"}))
        }
        _ => next.run(request).await,
    }
}

/// Reads the body of a refused request and keeps nothing of it. Many clients send all of it
/// before they look for an answer. If the server closed the connection before that, they would
/// see a broken connection and not the 401. Ends early for a body that nobody may send, and for
/// a client that waits to be told to go on.
async fn drop_body(request: Request) {
    let asks_first = request.headers().contains_key(header::EXPECT);
    let body = request.into_body();
    if asks_first || body.size_hint().lower() > policy::MAX_BODY as u64 {
        return;
    }
    let read = async {
        let mut left = policy::MAX_BODY;
        let mut pieces = body.into_data_stream();
        while let Some(Ok(piece)) = pieces.next().await {
            match left.checked_sub(piece.len()) {
                Some(rest) => left = rest,
                None => break,
            }
        }
    };
    let _ = tokio::time::timeout(policy::REFUSED, read).await;
}

fn holds(headers: &HeaderMap, key: &str) -> bool {
    let bearer = headers.get(header::AUTHORIZATION).and_then(|value| {
        let (scheme, key) = value.as_bytes().split_at_checked(7)?;
        scheme.eq_ignore_ascii_case(b"bearer ").then_some(key)
    });
    let plain = headers.get("x-api-key").map(|value| value.as_bytes());
    [bearer, plain]
        .into_iter()
        .flatten()
        .any(|given| same(given, key.as_bytes()))
}

/// Takes as long for a wrong key as for the right one of the same length.
fn same(a: &[u8], b: &[u8]) -> bool {
    let differing = a.iter().zip(b).fold(0, |d, (x, y)| d | (x ^ y));
    a.len() == b.len() && std::hint::black_box(differing) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn either_header_may_hold_the_key() {
        let check = |name: &'static str, value: &str| {
            let mut headers = HeaderMap::new();
            headers.insert(name, value.parse().unwrap());
            holds(&headers, "secret")
        };
        assert!(check("authorization", "Bearer secret"));
        assert!(check("authorization", "bearer secret"));
        assert!(check("x-api-key", "secret"));
        for (name, value) in [
            ("authorization", "secret"),
            ("authorization", "Bearer "),
            ("authorization", "Bearer secre"),
            ("authorization", "Bearer secret2"),
            ("authorization", "Basic  secret"),
            ("x-api-key", "Secret"),
            ("x-api-key", ""),
            ("x-other", "secret"),
        ] {
            assert!(!check(name, value), "{name}: {value}");
        }
    }
}
