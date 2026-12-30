#!/usr/bin/env bash
# Acceptance on the main card: `rllm generate` from text to text, then long prompts.
# The card must be empty. Needs the binaries of resident.sh and the second gate.
#
#   generate.sh <GPU UUID>
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
card=${1:?expected GPU UUID}
out=$(mktemp -d "$HOME/rllm/generate.XXXXXXXX")
echo "Generate results: $out"
(cd "$gate" && sha256sum --quiet -c "$here/ref/second/gate.sha256")
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
run() {
    docker run --rm --init --network none --memory 40g --memory-swap 40g "${label[@]}" --gpus "device=$card" \
        -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" -v "$gate:/gate:ro" -v "$out:/out" \
        "$image" "$@"
}
rllm() {
    local name=$1 text=$2
    shift 2
    run /target/release/rllm generate /ckpt /manifest "$text" --json "/out/$name.json" "$@" > "$out/$name.log"
    grep -E '^GENERATED' "$out/$name.log" | sed "s/^/$name /"
}
python3 - "$gate" "$out" <<'PY'
import json
import sys
from pathlib import Path
gate, out = map(Path, sys.argv[1:])
for p in json.loads((gate / "long_prompts.json").read_text()):
    (out / f"{p['name']}.ids").write_text(json.dumps(p["ids"]))
    (out / f"{p['name']}.batch").write_text(json.dumps([p["ids"]]))
tokens = json.loads((gate / "greedy-first/tokens.json").read_text())
(out / "repeated.ids").write_text(json.dumps(tokens["repeated"]["ids"]))
PY

essay='Viết một bài khoảng 600 từ bằng tiếng Việt về cách bảo quản sơn chống thấm trong kho.'
count='Đếm từ 1 đến 20, cách nhau bằng dấu phẩy và một dấu cách.'
short='Đếm từ 1 đến 20.'
printf %s "$essay" > "$out/essay.txt"
printf %s "$count" > "$out/stop.txt"
printf %s "$short" > "$out/length.txt"
rllm essay "$essay" --effort off --max-tokens 1200 --seed 7
rllm essay_again "$essay" --effort off --max-tokens 1200 --seed 7
rllm essay_other "$essay" --effort off --max-tokens 1200 --seed 8
rllm greedy /out/repeated.ids --ids --temperature 0 --max-tokens 64
rllm stop "$count" --effort off --temperature 0 --stop ', 13, 14'
rllm length "$short" --effort off --temperature 0 --max-tokens 5
for size in 4k 16k 64k; do
    rllm "long_$size" "/out/long_$size.ids" --ids --temperature 0 --max-tokens 64
    run /target/release/rllm-first-token /ckpt /manifest "/out/long_$size.batch" "/out/forced_$size" --resident --forced \
        | grep -E '^(FORCED|PEAK)'
done

docker run --rm --network none -e HOME=/tmp -v "$here/ref:/w:ro" -v "$ckpt:/ckpt:ro" -v "$gate:/gate:ro" -v "$out:/out:ro" \
    rllm-ref:5.27.1 python3 /w/check_generate.py /gate /out
# Report only, but the report must appear. On these texts the reference disagrees with itself at
# "clear" positions when only the chunk size changes (compare_long.py).
for size in 4k 16k 64k; do
    report=$(python3 "$here/ref/check_forced.py" "$gate/long-first/long_$size.safetensors" "$out/forced_$size/forced.json" || true)
    grep '^FORCED' <<< "$report" | sed "s/^FORCED [A-Z]*/long_$size, report only:/"
done
echo 'GENERATE OK'
