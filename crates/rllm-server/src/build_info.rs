//! What this server was built from, for the first line of its log. `tools/target/Dockerfile.runtime`
//! sets `RLLM_COMMIT` and `RLLM_DIRTY` for the build; the entrypoint of the image computes the hash
//! of the binary at every start and hands it over in `RLLM_BINARY_SHA256`.

/// One line, the same words as the labels of the image.
pub fn line() -> String {
    let hash = std::env::var("RLLM_BINARY_SHA256").ok();
    describe(
        option_env!("RLLM_COMMIT"),
        option_env!("RLLM_DIRTY"),
        hash.as_deref(),
    )
}

fn describe(commit: Option<&str>, dirty: Option<&str>, hash: Option<&str>) -> String {
    let dirty = if dirty.unwrap_or("0") == "0" {
        ""
    } else {
        " dirty"
    };
    format!(
        "rllm-server {} commit={}{dirty} binary_sha256={}",
        env!("CARGO_PKG_VERSION"),
        commit.unwrap_or("unknown"),
        hash.unwrap_or("unknown")
    )
}

#[cfg(test)]
mod tests {
    use super::describe;

    #[test]
    fn the_line_names_the_commit_and_says_when_the_tree_was_dirty() {
        let v = env!("CARGO_PKG_VERSION");
        assert_eq!(
            describe(Some("abc"), Some("0"), Some("12")),
            format!("rllm-server {v} commit=abc binary_sha256=12")
        );
        assert_eq!(
            describe(Some("abc"), Some("1"), None),
            format!("rllm-server {v} commit=abc dirty binary_sha256=unknown")
        );
        assert_eq!(
            describe(None, None, None),
            format!("rllm-server {v} commit=unknown binary_sha256=unknown")
        );
    }
}
