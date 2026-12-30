#!/usr/bin/env bash
# Compare CPU mmap PLE gather against an all-hit secondary-GPU row cache on the real 64K prompt.
# Both GPUs must be idle. Extracts token IDs from the verified second-gate directory.
#
#   bash tools/target/ple-speed.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
out=$(mktemp -d "$HOME/rllm/ple.XXXXXXXX")
echo "PLE speed results: $out"

exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another regression or benchmark is running' >&2; exit 1; }
(cd "$gate" && sha256sum --quiet -c "$here/ref/second/gate.sha256")

cards=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l)
(( cards >= 2 )) || { echo "need two GPUs, found $cards" >&2; exit 1; }
busy=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv,noheader)
[[ -z $busy ]] || { echo "GPUs must be idle: $busy" >&2; exit 1; }

bash "$here/run.sh" cpu bash -ec '
    for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
        cargo clean --release -p "$p"
    done
    cargo build --release --locked --offline -p rllm-runtime --bin rllm-ple-speed'

python3 - "$gate" "$out" <<'PY'
import json
import sys
from pathlib import Path
gate, out = map(Path, sys.argv[1:])
ids = next(p["ids"] for p in json.loads((gate / "long_prompts.json").read_text()) if p["name"] == "long_64k")
(out / "long_64k.ids").write_text(json.dumps(ids))
PY

label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
docker run --rm --init --network none "${label[@]}" --gpus all \
    -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$out:/out:ro" \
    "$image" /target/release/rllm-ple-speed /ckpt /out/long_64k.ids | tee "$out/ple.log"
