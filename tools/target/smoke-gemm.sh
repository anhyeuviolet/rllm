#!/usr/bin/env bash
# Runs BF16 cuBLASLt + FP8 block-128x128 GEMM smoke and reference MLP block replay
# on the idle RTX 5070 Ti without stopping a server on the RTX PRO 5000.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$(cd "$HERE/../.." && pwd)"
IMAGE="${RLLM_IMAGE:-rllm-build:cuda13.0}"
CKPT="${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}"
REF_DIR="${RLLM_REF_DIR:-$(ls -1dt "$HOME"/rllm/ref/20* 2>/dev/null | head -1)}"

RLLM_SRC="$SRC" bash "$HERE/run.sh" cpu cargo build --locked --release -p rllm-runtime --bin rllm-smoke-gemm

PEER_UUID="$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep -F 'RTX 5070 Ti' | sed 's/.*, //')"
[ -n "$PEER_UUID" ] || { echo "RTX 5070 Ti not found"; exit 1; }

if [ -n "$(nvidia-smi -i "$PEER_UUID" --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "RTX 5070 Ti is busy" >&2
  exit 1
fi
test -s "$REF_DIR/run.json" || { echo "Missing reference run" >&2; exit 1; }
test -s "$REF_DIR/tolerance.json" || { echo "Missing tolerance.json" >&2; exit 1; }

docker run --rm --init --network none --gpus "device=$PEER_UUID" \
  -v rllm-target:/target:ro -v "$SRC":/src:ro -v "$CKPT":/ckpt:ro -v "$REF_DIR":/ref:ro \
  "$IMAGE" /target/release/rllm-smoke-gemm --self-test --checkpoint /ckpt --ref-dir /ref --layers "$(seq -s, 0 39)" "$@"
