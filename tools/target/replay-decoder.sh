#!/usr/bin/env bash
# Replay Qwen4 hyper-connections, routing and SparseMoE on the idle peer.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$(cd "$HERE/../.." && pwd)"
IMAGE="${RLLM_IMAGE:-rllm-build:cuda13.0}"
CKPT="${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}"
REF_DIR="${RLLM_REF_DIR:-$HOME/rllm/ref/20261215-0558}"

RLLM_SRC="$SRC" bash "$HERE/run.sh" cpu cargo build --locked --release -p rllm-runtime --bin rllm-replay-decoder

PEER_UUID="$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep -F 'RTX 5070 Ti' | sed 's/.*, //')"
[ -n "$PEER_UUID" ] || { echo "RTX 5070 Ti not found"; exit 1; }

if [ -n "$(nvidia-smi -i "$PEER_UUID" --query-compute-apps=pid --format=csv,noheader)" ]; then
  echo "RTX 5070 Ti is busy" >&2
  exit 1
fi
test -s "$REF_DIR/run.json" || { echo "Missing reference run" >&2; exit 1; }
test -s "$REF_DIR/tolerance.json" || { echo "Missing tolerance.json" >&2; exit 1; }

# Use the same acceptance thresholds as the original checkpoint run.
echo "666b1fd273af586fd51d88364af0c520ae4905c8f410f473857a3359e972b34a  $REF_DIR/tolerance.json" | sha256sum -c -

docker run --rm --init --network none --gpus "device=$PEER_UUID" \
  -v rllm-target:/target:ro -v "$SRC":/src:ro -v "$CKPT":/ckpt:ro -v "$REF_DIR":/ref:ro \
  "$IMAGE" /target/release/rllm-replay-decoder /ckpt /ref
