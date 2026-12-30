#!/usr/bin/env bash
# Acceptance: the whole text model resident on one card, loaded once through the pool.
# The card must be empty.
#
#   resident.sh <GPU UUID>
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
ref=${RLLM_REF_DIR:-$HOME/rllm/ref/20261215-0558}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
card=${1:?expected GPU UUID}
(cd "$gate" && sha256sum --quiet -c "$here/ref/second/gate.sha256")
out=$(mktemp -d "$HOME/rllm/resident.XXXXXXXX")
echo "Resident results: $out"

busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "card $card is busy: $busy" >&2; exit 1; }

echo 'Build'
bash "$here/run.sh" cpu bash -ec '
# The shared volume may hold newer binaries built from another checkout.
for p in rllm-runtime rllm-server rllm-text rllm-cuda rllm-pool rllm-checkpoint; do
    cargo clean --release -p "$p"
    CARGO_TARGET_DIR=/target/live cargo clean --release -p "$p"
done
cargo build --locked --release -p rllm-runtime --bins
CARGO_TARGET_DIR=/target/live cargo build --locked --release -p rllm-checkpoint --features live
cuda=/usr/local/cuda/targets/x86_64-linux
gcc -O2 -Wall -Werror -shared -fPIC -I"$cuda/include" \
    tools/target/count-alloc.c -o /target/release/count-alloc.so \
    -L"$cuda/lib" -lcupti -Wl,-rpath,"$cuda/lib"
'

label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
# The memory limit keeps a mistake here from driving the whole host out of memory.
gpu=(docker run --rm --init --network none --memory 40g --memory-swap 40g "${label[@]}"
     --gpus "device=$card" -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro"
     -v "$manifest:/manifest:ro" -v "$out:/out")

echo 'Live budget'
"${gpu[@]}" "$image" /target/live/release/checkpoint-manifest --checkpoint /ckpt --text-only \
    --topology live --batch 9 --max-input-tokens 256 --max-new-tokens 128 --out /out/live \
    | tee "$out/live.log"

# One line per second: the card's used memory, to compare with the planned regions.
sample() {
    while sleep 1; do
        nvidia-smi -i "$card" --query-gpu=memory.used --format=csv,noheader,nounits
    done
}
sample > "$out/vram.txt" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT

echo 'R3, resident'
RLLM_RESIDENT=1 bash "$here/first-token.sh" "$card"

echo 'Greedy decode, 64 tokens, A B C A included'
python3 - "$ref" "$out" <<'PY'
import json
import sys
from pathlib import Path
ref, out = map(Path, sys.argv[1:])
prompts = {p["name"]: p["ids"] for p in json.loads((ref / "prompts.json").read_text())}
names = ["english", "repeated", "vietnamese", "english", "eos_inside",
         "counting", "vietnamese_list", "one_token", "chat"]
(out / "names.json").write_text(json.dumps(names))
(out / "ids.json").write_text(json.dumps([prompts[n] for n in names]))
PY
"${gpu[@]}" "$image" /target/release/rllm-first-token /ckpt /manifest /out/ids.json /out/greedy64 \
    --resident --greedy 64 | tee "$out/greedy64.log"

echo 'Device allocations over 100 decode steps'
"${gpu[@]}" -e LD_PRELOAD=/target/release/count-alloc.so "$image" \
    /target/release/rllm-first-token /ckpt /manifest /out/ids.json /out/greedy102 \
    --resident --greedy 102 --count-allocations 2>&1 | tee "$out/greedy102.log"

kill "$sampler" 2>/dev/null || true
python3 - "$out" <<'PY'
import json
import sys
from pathlib import Path
out = Path(sys.argv[1])
names = json.loads((out / "names.json").read_text())
short = json.loads((out / "greedy64/tokens.json").read_text())
long = json.loads((out / "greedy102/tokens.json").read_text())
assert len(short) == len(long) == 9 and all(len(s) == 64 for s in short)
assert short[0] == short[3] and long[0] == long[3], "A B C A differs"
assert all(s == l[:64] for s, l in zip(short, long)), "restart differs"
assert names[0] == names[3]
print("peak card memory MiB", max(int(v) for v in (out / "vram.txt").read_text().split()))
print("RESIDENT_OK decode loop, A B C A, restart, zero allocations")
PY
python3 "$here/ref/check_greedy.py" "$gate/greedy-first" "$out/names.json" "$out/greedy64/tokens.json"
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "processes left on the card: $busy" >&2; exit 1; }
nvidia-smi -i "$card" --query-gpu=name,memory.used --format=csv,noheader
