#!/usr/bin/env bash
# Builds checkpoint-manifest, runs it on the real checkpoint and checks the products with a
# second reader. CPU only: no container here sees a card, and the LLM service keeps running.
#
#   tools/target/manifest.sh [options for checkpoint-manifest, e.g. --verify-hashes]
#
# The checkpoint is mounted read-only. Products go to ~/rllm/manifest/<date>-<time>/, outside
# the source tree. Ends with MANIFEST_DONE rc=<0 when every step passed>.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$(cd "$HERE/../.." && pwd)"
IMAGE="${RLLM_IMAGE:-rllm-build:cuda13.0}"
CKPT="${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}"
OUT="${RLLM_OUT:-$HOME/rllm/manifest/$(date +%Y%m%d-%H%M%S)}"

finish() { echo "MANIFEST_DONE rc=$1"; exit "$1"; }

RLLM_SRC="$SRC" "$HERE/run.sh" cpu cargo build --locked --release -p rllm-checkpoint || finish 1
mkdir -p "$OUT"
# Runs as the caller, so that the products do not belong to root.
docker run --rm --init --network none --memory 2g --user "$(id -u):$(id -g)" \
  -v rllm-target:/target:ro -v "$SRC":/src:ro -v "$CKPT":/ckpt:ro -v "$OUT":/out \
  "$IMAGE" /target/release/checkpoint-manifest --checkpoint /ckpt --out /out --text-only \
  --source /src/tools/target/ref/qwen4-35b-a3b-fp8.source.json "$@"
code=$?
echo "EXIT=$code"
[ "$code" -eq 0 ] || finish 1
PYTHONDONTWRITEBYTECODE=1 python3 "$HERE/ref/check_manifest.py" "$CKPT" "$OUT" || finish 1
(cd "$OUT" && sha256sum ./*)
echo "products in $OUT"
finish 0
