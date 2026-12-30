use std::process::{Command, Output};

fn run(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rllm-bench-step0"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn offline_mode_prints_all_plans_without_hardware_gates() {
    let out = run(&["--plan-only"]);
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8(out.stdout).unwrap();
    // Both `phase1_*` profiles fit the reported capacities. The 192 : 64 profile does not while its
    // KV cache must stay on the primary, and is shown at the split that does.
    assert_eq!(stdout.matches("=== Placement Plan").count(), 3);
    assert_eq!(stdout.matches("Skipped ").count(), 1);
    assert!(stdout.contains("It fits with 68 instead of 64 routed experts"));
    assert!(!stdout.contains("targets met"));
}

#[test]
fn duplicate_ordinals_fail_before_accessing_cuda() {
    let out = run(&["--gpu0", "0", "--gpu1", "0"]);
    assert!(!out.status.success());
    assert!(
        String::from_utf8(out.stderr)
            .unwrap()
            .contains("distinct devices")
    );
}

#[test]
#[ignore = "requires one CUDA device and NVRTC"]
fn smoke_verifies_both_formats_without_claiming_dual_gpu_performance() {
    let out = run(&["--single-gpu-sim"]);
    assert!(out.status.success(), "{out:?}");
    let stdout = String::from_utf8(out.stdout).unwrap();
    assert!(stdout.contains("all 2048 floats verified"));
    assert_eq!(stdout.matches("packed INT4 transfer verified").count(), 2);
    assert!(stdout.contains("Reference hardware gates skipped"));
    assert!(!stdout.contains("P2P capability"));
    assert!(!stdout.contains("targets met"));
    assert!(!stdout.contains("Placement Plan"));
}

fn env_ordinal(var: &str) -> String {
    let value = std::env::var(var).unwrap_or_else(|_| panic!("{var} must name a CUDA ordinal"));
    value
        .parse::<usize>()
        .unwrap_or_else(|_| panic!("{var} must be an unsigned integer"));
    value
}

/// The first run with kernels on both cards at once: the ping-pong master and worker
/// poll one mapped ring, and the gather hands rows from the peer to the primary.
#[test]
#[ignore = "requires two CUDA GPUs and NVRTC: set RLLM_TEST_PRIMARY_GPU and RLLM_TEST_PEER_GPU"]
fn gpu_pair_small_run_verifies_the_transport_and_both_gather_paths() {
    let (p, q) = (
        env_ordinal("RLLM_TEST_PRIMARY_GPU"),
        env_ordinal("RLLM_TEST_PEER_GPU"),
    );
    if p == q {
        // The binary refuses one ordinal in dual mode, so only its one-card path can run.
        assert!(
            std::env::var_os("RLLM_TEST_SAME_GPU_LOGIC_CHECK").is_some(),
            "dual-GPU tests need two distinct CUDA ordinals, got {p} twice"
        );
        println!("SAME-DEVICE LOGIC CHECK: one card, so only --single-gpu-sim runs");
        let out = run(&["--single-gpu-sim", "--gpu0", &p]);
        let stdout = String::from_utf8_lossy(&out.stdout);
        println!("{stdout}");
        assert!(out.status.success(), "{out:?}");
        assert!(stdout.contains("Smoke test passed"));
        return;
    }
    let out = run(&[
        "--gpu0",
        &p,
        "--gpu1",
        &q,
        "--table-mib",
        "16",
        "--ping-pong-iters",
        "200",
    ]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    println!("{stdout}");
    assert!(out.status.success(), "{out:?}");
    if let Ok(expected) = std::env::var("RLLM_TEST_PRIMARY_NAME") {
        let primary = stdout
            .lines()
            .find(|line| line.starts_with(&format!("CUDA{p} ")))
            .expect("no line describes the primary");
        assert!(primary.contains(&expected), "{primary}");
    }
    assert!(stdout.contains("DUAL-GPU MEASUREMENTS"));
    assert!(stdout.contains("200 iterations | all 2048 floats verified"));
    assert!(stdout.contains("Mean bounce "));
    for rows in ["8192 rows | median CPU", "32768 rows | median CPU"] {
        assert_eq!(stdout.matches(rows).count(), 1, "{rows}");
    }
    // A run this small is never judged against the thresholds.
    assert!(stdout.contains("Thresholds not applied: "));
    assert!(stdout.contains("Measurements only."));
    assert!(!stdout.contains("targets met") && !stdout.contains("targets missed"));
}
