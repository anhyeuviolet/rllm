#!/usr/bin/env bash
# Runs one command for this workspace inside the build container.
#
#   tools/target/run.sh build-image
#   tools/target/run.sh cpu  cargo test --locked --workspace
#   tools/target/run.sh gpu  cargo test --locked --workspace --release -- --ignored --test-threads=1 --skip gpu_time
#
# "cpu" starts the container without any GPU, so it cannot touch a card that is serving.
# "gpu" passes both cards through. Stop or account for other GPU workloads first.
#
# The source tree is mounted read-only. Build output and the crate cache live in Docker
# volumes, so the host home directory only ever holds the source and the logs.
set -euo pipefail

IMAGE="${RLLM_IMAGE:-rllm-build:cuda13.0}"
SRC="${RLLM_SRC:-$(cd "$(dirname "$0")/../.." && pwd)}"
JOBS="${RLLM_JOBS:-8}"
# CPUs the container may use. RLLM_CPUS=all lifts the cap. A full-size benchmark needs
# that: its CPU baseline takes one worker per CPU it is allowed, so a cap slows the
# baseline and flatters the GPU paths.
CPUS="${RLLM_CPUS:-$JOBS}"

mode="${1:?usage: run.sh build-image | cpu <cmd...> | gpu <cmd...>}"
shift

if [ "$mode" = "build-image" ]; then
  exec docker build -t "$IMAGE" -f "$SRC/tools/target/Dockerfile" "$SRC/tools/target"
fi

gpu_args=()
case "$mode" in
  cpu) ;;
  gpu) gpu_args=(--gpus all) ;;
  *) echo "unknown mode: $mode" >&2; exit 2 ;;
esac

# Variables that select devices are forwarded when they are set.
env_args=()
for name in CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES RUST_BACKTRACE \
            RLLM_TEST_PRIMARY_GPU RLLM_TEST_PEER_GPU RLLM_TEST_PRIMARY_NAME \
            RLLM_TEST_SAME_GPU_LOGIC_CHECK RLLM_TEST_GPU RLLM_KV_FORMAT; do
  if [ -n "${!name:-}" ]; then env_args+=(-e "$name=${!name}"); fi
done

cpu_args=(--cpus "$CPUS")
if [ "$CPUS" = all ]; then cpu_args=(); fi

# RLLM_SESSION names the run: whoever started it finds its containers through this label.
label_args=()
if [ -n "${RLLM_SESSION:-}" ]; then label_args=(--label "rllm.session=$RLLM_SESSION"); fi

# RLLM_TOKENIZER_DIR  a folder with tiktoken.model and tokenizer_config.json, default the checkpoint. The tests that
# want the real tokenizer find it in RLLM_TOKENIZER; without it they are skipped, or see one of 262 tokens only.
tokenizer="${RLLM_TOKENIZER_DIR-/mnt/models/qwen4-35b-a3b-fp8}"
tokenizer_args=()
if [ -n "$tokenizer" ] && [ -f "$tokenizer/tiktoken.model" ] && [ -f "$tokenizer/tokenizer_config.json" ]; then
  for f in tiktoken.model tokenizer_config.json; do
    tokenizer_args+=(-v "$tokenizer/$f:/tokenizer/$f:ro")
  done
  tokenizer_args+=(-e RLLM_TOKENIZER=/tokenizer)
else
  echo "run.sh: no tokenizer in '$tokenizer' (RLLM_TOKENIZER_DIR): the tests with the real tokenizer are skipped" >&2
fi

exec docker run --rm --init \
  "${cpu_args[@]}" \
  "${gpu_args[@]}" \
  "${env_args[@]}" \
  "${label_args[@]}" \
  "${tokenizer_args[@]}" \
  -e CARGO_BUILD_JOBS="$JOBS" \
  -e CARGO_TARGET_DIR=/target \
  -e CARGO_TERM_COLOR=never \
  -v "$SRC":/src:ro \
  -v rllm-target:/target \
  -v rllm-cargo-registry:/opt/cargo/registry \
  -w /src \
  "$IMAGE" "$@"
