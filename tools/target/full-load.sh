#!/usr/bin/env bash
# The peak of the main card with all the sessions it has to hold at once:
# 255,000 + 255,000 + 220,000 tokens, then four times 180,000, read one after the other and decoded
# together, with prefixes kept. Sessions of one length have to end in the same state. The card
# must be empty. Needs the second gate, which the prompts are cut from (ref/long_states.py).
#
#   RLLM_KV_FORMAT=fp8 full-load.sh <GPU UUID>
#
# Wrong bits end the run at once. A peak over the ceiling prints MISSED and fails the run at its end.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
. "$here/kv-check.sh"
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
ceiling=${RLLM_VRAM_CEILING:-46592}
card=${1:?expected GPU UUID}
out=$(mktemp -d "$HOME/rllm/full-load.XXXXXXXX")
echo "Full load results: $out"
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another regression or benchmark is running' >&2; exit 1; }
(cd "$gate" && sha256sum --quiet -c "$here/ref/second/gate.sha256")
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "GPU busy: $busy" >&2; exit 1; }
# As in prefix.sh: the store, the table of the PLE in the page cache, and the process.
free=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)
echo "RAM available before: $free MiB"
[[ $free -ge 40960 ]] || { echo 'less than 40 GiB of RAM is available' >&2; exit 1; }
python3 -B "$here/ref/long_states.py" prompts "$gate" "$out/prompts.json" 255k

bash "$here/run.sh" cpu bash -ec '
    for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
        cargo clean --release -p "$p"
    done
    cargo build --release --locked --offline -p rllm-runtime --bin rllm-full-load'

nvidia-smi -i "$card" --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$out/vram" 9>&- &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
status=0
docker run --rm --init --network none "${label[@]}" --gpus "device=$card" -v rllm-target:/target:ro \
    -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" -v "$out:/out:ro" -e RLLM_KV_FORMAT "$image" \
    /target/release/rllm-full-load /ckpt /manifest /out/prompts.json 2>&1 | tee "$out/run.log" || status=$?
peak=$(awk '$1 > peak {peak = $1} END {print peak + 0}' "$out/vram")
echo "Peak VRAM MiB $peak of $ceiling (samples every 0.5 s)"
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "processes left on the card: $busy" >&2; exit 1; }
kv_ran "$out/run.log"
[[ $status == 0 ]] || { echo "rllm-full-load ended with $status" >&2; exit "$status"; }
grep -q '^FULL LOAD OK$' "$out/run.log"
[[ $peak -gt 0 ]] || { echo 'no sample of the memory was taken' >&2; exit 1; }
[[ $peak -le $ceiling ]] || { echo "MISSED the ceiling of $ceiling MiB" | tee -a "$out/run.log" >&2
    echo 'ONLY LIMITS WERE MISSED' >&2; exit 1; }
