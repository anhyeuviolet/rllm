#!/usr/bin/env bash
# Acceptance on the main card: a prompt whose start comes back from host memory gives the
# same state, the same first token and the same 64 tokens as one read from the start, at 50,000 and
# 250,000 tokens, and the same bits at 2,049, 4,096 and 4,097. Restoring is faster than reading,
# saving costs a prompt at most 2 %, another session waits at most 200 ms (p95) for a token while
# one restores, a full store takes no more memory than its cap and 1.5 GiB, and a prompt beside it
# at most 10 % and 50 ms longer. The card must be empty. Needs the second gate, which the prompts
# are cut from (ref/long_states.py).
#
#   prefix.sh <GPU UUID>
#
# RLLM_KV_FORMAT=fp8 runs it in another KV format.
#
# Any code but 0 means that a check failed or that the run did not end. Wrong bits end the run at
# once. A missed limit of time or memory prints MISSED, and fails the run at its end.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
. "$here/kv-check.sh"
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
card=${1:?expected GPU UUID}
out=$(mktemp -d "$HOME/rllm/prefix.XXXXXXXX")
echo "Prefix results: $out"
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another regression or benchmark is running' >&2; exit 1; }
(cd "$gate" && sha256sum --quiet -c "$here/ref/second/gate.sha256")
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "GPU busy: $busy" >&2; exit 1; }
# MemAvailable counts the page cache as free, so the table of the PLE (19.5 GiB) is in there even
# when all of it is cached, and has to fit beside the store: 16 GiB, 1.5 that the allocator may
# keep, and 3 for the rest of the process.
free=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)
echo "RAM available before: $free MiB"
[[ $free -ge 40960 ]] || { echo 'less than 40 GiB of RAM is available' >&2; exit 1; }
python3 -B "$here/ref/long_states.py" prompts "$gate" "$out/prompts.json" 255k

bash "$here/run.sh" cpu bash -ec '
    for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
        cargo clean --release -p "$p"
    done
    cargo build --release --locked --offline -p rllm-runtime --bin rllm-prefix'

# One line per second: used memory of the card, available memory of the host.
sample() {
    while sleep 1; do
        echo "$(nvidia-smi -i "$card" --query-gpu=memory.used --format=csv,noheader,nounits)" \
            "$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)"
    done
}
sample > "$out/memory.txt" 9>&- &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT

label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
status=0
docker run --rm --init --network none "${label[@]}" --gpus "device=$card" -v rllm-target:/target:ro \
    -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" -v "$out:/out:ro" -e RLLM_KV_FORMAT "$image" \
    /target/release/rllm-prefix /ckpt /manifest /out/prompts.json 2>&1 | tee "$out/run.log" || status=$?
awk 'NR == 1 || $1 > vram {vram = $1} NR == 1 || $2 < ram {ram = $2}
     END {print "Peak VRAM MiB", vram, "and least RAM available MiB", ram, "(1 s samples)"}' "$out/memory.txt"
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "processes left on the card: $busy" >&2; exit 1; }
grep '^MISSED ' "$out/run.log" >&2 || true
kv_ran "$out/run.log"
# Its last line counts the missed limits when there was nothing worse. The steps of a session go by this.
if grep -q ' limits were missed: ' "$out/run.log"; then echo 'ONLY LIMITS WERE MISSED' >&2; fi
[[ $status == 0 ]] || { echo "rllm-prefix ended with $status" >&2; exit "$status"; }
grep -q '^PREFIX OK$' "$out/run.log"
