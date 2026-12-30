#!/usr/bin/env bash
# R3 after R2, using the freshly built rllm-first-token.
# RLLM_RESIDENT=1 keeps the whole model on the card instead of streaming layer windows.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ref=${RLLM_REF_DIR:-$HOME/rllm/ref/20261215-0558}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
peer=${1:?expected GPU UUID}
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
out=$(mktemp -d "$HOME/rllm/r3.XXXXXXXX")
echo "R3 results: $out"
nvidia-smi -i "$peer" --query-gpu=name,driver_version --format=csv
sha256sum "$manifest/manifest.json" "$manifest/placement.json"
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
for run in first repeat; do
    flags=(--check-cache)
    if [[ $run == first ]]; then flags+=(--dump-layer); fi
    if [[ ${RLLM_RESIDENT:-0} == 1 ]]; then flags+=(--resident); fi
    mkdir "$out/$run"
    docker run --rm --init --network none "${label[@]}" --gpus "device=$peer" -v rllm-target:/target:ro \
        -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" -v "$out/ids.json:/ids.json:ro" -v "$out/$run:/dest" "$image" \
        /target/release/rllm-first-token /ckpt /manifest /ids.json /dest/data "${flags[@]}" | tee "$out/$run.log"
done
docker run --rm --network none -v "$here/ref:/check:ro" -v "$ref:/ref:ro" -v "$out:/out" \
    rllm-ref:5.27.1 python3 /check/check_first_token.py /ref /out /check/logits.json | tee "$out/drift.log"
