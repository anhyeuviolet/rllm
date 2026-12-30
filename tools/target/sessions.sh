#!/usr/bin/env bash
# Acceptance on the main card: sessions beside each other change nothing, every KV page
# comes back, and overload is refused. The card must be empty. Needs the second gate.
#
#   sessions.sh <GPU UUID>
#
# RLLM_KV_FORMAT=fp8 runs it in another KV format.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
. "$here/kv-check.sh"
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
card=${1:?expected GPU UUID}
out=$(mktemp -d "$HOME/rllm/sessions.XXXXXXXX")
echo "Sessions results: $out"
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another regression or benchmark is running' >&2; exit 1; }
(cd "$gate" && sha256sum --quiet -c "$here/ref/second/gate.sha256")
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "GPU busy: $busy" >&2; exit 1; }

# RLLM_NO_BUILD=1: the caller built rllm-sessions and count-alloc.so from this very tree in this
# session.
if [[ -z ${RLLM_NO_BUILD:-} ]]; then
bash "$here/run.sh" cpu bash -ec '
    for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
        cargo clean --release -p "$p"
    done
    cargo build --release --locked --offline -p rllm-runtime --bin rllm-sessions
    cuda=/usr/local/cuda/targets/x86_64-linux
    gcc -O2 -Wall -Werror -shared -fPIC -I"$cuda/include" \
        tools/target/count-alloc.c -o /target/release/count-alloc.so \
        -L"$cuda/lib" -lcupti -Wl,-rpath,"$cuda/lib"'
fi

# Short, just under one and two pages so that decoding crosses into the next, over the QSA
# budget, over many pages, short again: graph decode and long decode alternate.
python3 - "$gate" "$out" <<'PY'
import json
import sys
from pathlib import Path
gate, out = map(Path, sys.argv[1:])
long = {p["name"]: p["ids"] for p in json.loads((gate / "long_prompts.json").read_text())}
short = {n: t["ids"] for n, t in json.loads((gate / "greedy-first/tokens.json").read_text()).items()}
names = list(short)
cases = [(names[0], short[names[0]]), ("cut_2040", long["long_16k"][:2040]),
         ("cut_4090", long["long_16k"][:4090]), ("long_4k", long["long_4k"]), ("long_16k", long["long_16k"]),
         (names[1], short[names[1]]), ("long_4k_tail", long["long_4k"][1:]), (names[2], short[names[2]])]
(out / "prompts.json").write_text(json.dumps(cases))
PY
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
docker run --rm --init --network none "${label[@]}" --gpus "device=$card" -v rllm-target:/target:ro \
    -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" -v "$out:/out:ro" \
    -e RLLM_KV_FORMAT -e LD_PRELOAD=/target/release/count-alloc.so "$image" \
    /target/release/rllm-sessions /ckpt /manifest /out/prompts.json 2>&1 | tee "$out/sessions.log"
grep -q '^SESSIONS OK$' "$out/sessions.log"
kv_ran "$out/sessions.log"
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "processes left on the card: $busy" >&2; exit 1; }
# States after short answers. They change only with the arithmetic, and a
# change of the arithmetic has to pass the replays first. Last, with a code of its own, so that a caller can tell a changed
# baseline from sessions that disturb each other.
case ${RLLM_KV_FORMAT:-bf16} in
    # Recorded on 2026-12-17.
    bf16) states=(one_token:bf0a2d6e0770c62a english:e05530dc7c34694a repeated:43522c0f8792c5c8) ;;
    # Recorded on 2026-12-17, with the states of the long path in FP8.
    fp8) states=(one_token:493f0b3668d553f8 english:4362adb9d3ad2fe8 repeated:69547646365bf40f) ;;
    *)
        echo "no states are recorded for $RLLM_KV_FORMAT"
        exit
        ;;
esac
changed=0
for state in "${states[@]}"; do
    grep -q "^SESSION ${state%:*} .* state=${state#*:} same$" "$out/sessions.log" \
        || { echo "the state of ${state%:*} is not the recorded one" >&2; changed=1; }
done
[[ $changed == 0 ]] || { echo "ONLY THE STATE BASELINE FAILED" | tee -a "$out/sessions.log" >&2; exit 3; }
