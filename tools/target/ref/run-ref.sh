#!/usr/bin/env bash
# The whole reference run, on the RTX 5070 Ti only; a server on the main card keeps running.
#
#   setsid nohup tools/target/ref/run-ref.sh <prompts.json> > ref.log 2>&1 < /dev/null &
#
# Needs the image rllm-ref (Dockerfile here), the FP8 kernel in ~/rllm/hf-kernels (one online
# run of smoke_fp8.py with HF_HOME there) and prompts.json from witness.py.
# Results: ~/rllm/ref/<date>-<time>/. Ends with REF_DONE rc=<0 when every check passed>.
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PROMPTS="$(realpath "${1:?usage: run-ref.sh <prompts.json>}")"
IMAGE="${RLLM_REF_IMAGE:-rllm-ref:5.27.1}"
CKPT="${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}"
CARD="$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep -F 'RTX 5070 Ti' | sed 's/.*, //')"
[ -n "$CARD" ] || { echo "no RTX 5070 Ti found"; echo "REF_DONE rc=1"; exit 1; }
OUT="$HOME/rllm/ref/$(date +%Y%m%d-%H%M)"
mkdir -p "$OUT/first4"
cp "$PROMPTS" "$OUT/prompts.json"
rc=0

run() {
  echo "### $*"
  docker run --rm --init --network none --memory 8g --memory-swap 8g --user "$(id -u):$(id -g)" \
    --gpus "\"device=$CARD\"" -e HOME=/tmp -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
    -v "$HOME/rllm/hf-kernels":/hf:ro -v "$HERE":/w:ro -v "$CKPT":/ckpt:ro -v "$OUT":/out \
    "$IMAGE" python3 "$@"
  local code=$?
  echo "EXIT=$code"
  [ "$code" -eq 0 ] || rc=1
}

run /w/check_names.py
run /w/smoke_fp8.py
run /w/reference.py official --layers 4 --prompts /out/prompts.json --out /out/first4
run /w/reference.py stream --layers 4 --prompts /out/prompts.json --out /out/first4
run /w/reference.py compare --layers 4 --prompts /out/prompts.json --out /out/first4
[ "$rc" -eq 0 ] && rm -rf "$OUT/first4"
run /w/reference.py stream --prompts /out/prompts.json --out /out
run /w/gate.py /out /out/prompts.json
run /w/tolerance.py /out
run /w/router_ties.py /out
run /w/rounding.py /out
echo "results in $OUT"
echo "REF_DONE rc=$rc"
exit "$rc"
