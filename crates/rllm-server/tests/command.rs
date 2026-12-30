//! The program itself, as far as it gets without a model.
use std::process::Command;

/// What the server says before it ends. There is no checkpoint, so it always does.
fn said(listen: &str, key: Option<&str>) -> String {
    let mut command = Command::new(env!("CARGO_BIN_EXE_rllm-server"));
    command.args(["no-such-checkpoint", "--fake", "--listen", listen]);
    command.env_remove("NINFER_KEY");
    if let Some(key) = key {
        command.env("NINFER_KEY", key);
    }
    let output = command.output().unwrap();
    assert!(!output.status.success());
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn without_a_key_only_this_machine_is_served() {
    const REFUSED: &str = "without NINFER_KEY the server may only listen on 127.0.0.1";
    for outside in ["0.0.0.0:0", "[::]:0", "192.0.2.1:80"] {
        for key in [None, Some("")] {
            let said = said(outside, key);
            assert!(said.contains(REFUSED), "{outside} {key:?}: {said}");
        }
        assert!(!said(outside, Some("secret")).contains(REFUSED));
    }
    let said = said("127.0.0.1:0", None);
    assert!(!said.contains(REFUSED) && said.contains("every local request is let in"));
}
