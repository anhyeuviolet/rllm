#!/usr/bin/env bash
# R4: the second gate. Conversations, token IDs and sampling on the CPU, then the best token at
# every position of the eight fixed texts on one card, then attention and DeltaNet blocks of a
# prompt past the 2,048 token budget on the reference's own inputs. Needs the binaries of regress.sh.
#
#   r4.sh <GPU UUID>
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=${RLLM_SRC:-$(cd "$here/../.." && pwd)}
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
card=${1:?expected GPU UUID}
out=$(mktemp -d "$HOME/rllm/r4.XXXXXXXX")
echo "R4 results: $out"
(cd "$gate" && sha256sum --quiet -c "$here/ref/second/gate.sha256")

# RLLM_SESSION names the run: whoever started it finds its containers through this label.
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
docker run --rm --init --network none "${label[@]}" -v "$RLLM_SRC:/src:ro" -w /src -v rllm-target:/target \
    -v rllm-cargo-registry:/opt/cargo/registry -v "$ckpt:/ckpt:ro" -v "$gate:/gate:ro" \
    -e CARGO_TARGET_DIR=/target -e RLLM_CKPT=/ckpt -e RLLM_GATE=/gate "$image" \
    bash -ec 'cargo clean --release -p rllm-text
    cargo test --locked --offline --release -p rllm-text --test gate -- --ignored --nocapture' | tee "$out/text.log"
awk '/^test result: ok/ {n+=$4} END {exit(n!=2)}' "$out/text.log"

python3 - "$gate" "$out" <<'PY'
import json
import sys
from pathlib import Path
gate, out = map(Path, sys.argv[1:])
tokens = json.loads((gate / "greedy-first/tokens.json").read_text())
(out / "names.json").write_text(json.dumps(list(tokens)))
(out / "ids.json").write_text(json.dumps([t["ids"] + [g["id"] for g in t["greedy"]] for t in tokens.values()]))
PY
flags=(--forced)
if [[ ${RLLM_RESIDENT:-0} == 1 ]]; then flags+=(--resident); fi
docker run --rm --init --network none "${label[@]}" --gpus "device=$card" -v rllm-target:/target:ro \
    -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" -v "$out:/out" "$image" \
    /target/release/rllm-first-token /ckpt /manifest /out/ids.json /out/forced "${flags[@]}" | tee "$out/forced.log"
python3 "$here/ref/check_forced.py" "$gate/greedy-first" "$out/names.json" "$out/forced/forced.json"

# At once, in the runtime's chunks, and in chunks that cut a group at almost every boundary.
mkdir "$out/blocks"
for chunk in 3998 256 255; do
    blocks=$gate/blocks
    if [[ $chunk != 3998 ]]; then blocks+=-$chunk; fi
    docker run --rm --init --network none "${label[@]}" --gpus "device=$card" -v rllm-target:/target:ro \
        -v "$ckpt:/ckpt:ro" -v "$blocks:/ref:ro" -v "$out/blocks:/out" "$image" \
        /target/release/rllm-replay-attention /ckpt /ref --chunk "$chunk" --summary "/out/blocks-$chunk.json" \
        > "$out/blocks-$chunk.log"
    echo "blocks in chunks of $chunk"
    grep -E '^(selection|.* cases=)' "$out/blocks-$chunk.log"
    grep '^ATTENTION_OK delta=60 qsa=20 queries=39990$' "$out/blocks-$chunk.log"
done
python3 "$here/ref/compare.py" "$out/blocks" "$here/ref/second/blocks_baseline.json"
echo 'R4 OK: conversations, token IDs, sampling, forced positions and blocks past the budget'
