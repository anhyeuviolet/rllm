#!/usr/bin/env bash
# One resident generation per case. Hash checks and timing are separate runs.
# profile-long.sh <GPU UUID> [check|time|native] [16k|64k ...]
#
# `live` times both streams of the path that the service takes, on the prompts of long-digest.sh.
# Its labels only pick candidates. A gain is judged by step_ms of the plain build (TIME in plain.log).
# The other modes time `run_layers`, which runs on one stream and records no graph.
# profile-long.sh <GPU UUID> live [88k|220k|255k ...]
# RLLM_KV_FORMAT=fp8 times `live` in another KV format. The other modes keep BF16.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
. "$here/kv-check.sh"
card=${1:?expected GPU UUID}
mode=${2:-check}
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
out=$(mktemp -d "$HOME/rllm/profile.XXXXXXXX")
echo "Profile results: $out"
sizes=("${@:3}")
if (( ! ${#sizes[@]} )); then
    sizes=(16k 64k)
    if [[ $mode == live ]]; then sizes=(88k 255k); fi
fi
case $mode in
    live) ;;
    check) flags=(-e RLLM_BLOCK_HASH=1) ;;
    time) flags=() ;;
    native) flags=(-e RLLM_PROFILE_NATIVE_SM=1) ;;
    *) exit 2 ;;
esac
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo "Another profile or regression is running" >&2; exit 1; }
(cd "$gate" && sha256sum --quiet -c "$here/ref/second/gate.sha256")
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "GPU busy: $busy"; exit 1; }
# RLLM_SESSION names the run: whoever started it finds its containers through this label.
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
if [[ $mode == live ]]; then
    python3 -B "$here/ref/long_states.py" prompts "$gate" "$out/prompts.json" "${sizes[@]}"
    bash "$here/run.sh" cpu bash -ec '
        for build in plain live; do
            export CARGO_TARGET_DIR=/target/profile-$build
            for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
                cargo clean --release -p "$p"
            done
            features=()
            if [[ $build == live ]]; then features=(--features profile-live); fi
            cargo build --offline --locked --release -p rllm-runtime --bin rllm-long-digest "${features[@]}"
        done'
    for build in plain live; do
        docker run --rm --init --network none "${label[@]}" --gpus "device=$card" -v rllm-target:/target:ro \
            -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" -v "$out:/out:ro" -e RLLM_KV_FORMAT "$image" \
            "/target/profile-$build/release/rllm-long-digest" /ckpt /manifest /out/prompts.json \
            > "$out/$build.log" 2> "$out/$build.err" || { tail -20 "$out/$build.err" >&2; exit 1; }
        kv_ran "$out/$build.log"
    done
    python3 -B "$here/ref/check_profile.py" live "$out/plain.log" "$out/live.log" "${sizes[@]}" | tee "$out/live.txt"
    exit
fi
bash "$here/run.sh" cpu bash -ec '
export CARGO_TARGET_DIR=/target/profile
for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
    cargo clean --release -p "$p"
done
cargo build --offline --locked --release -p rllm-runtime --bin rllm --features profile'
python3 - "$gate" "$out" <<'PY'
import json, sys
from pathlib import Path
gate, out = map(Path, sys.argv[1:])
for row in json.loads((gate / "long_prompts.json").read_text()):
    (out / (row["name"] + ".ids")).write_text(json.dumps(row["ids"]))
PY
for size in "${sizes[@]}"; do
    [[ $size == 16k || $size == 64k ]] || exit 2
    docker run --rm --init --network none "${label[@]}" --gpus "device=$card" "${flags[@]}" \
        -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" -v "$out:/out" \
        "$image" /target/profile/release/rllm generate /ckpt /manifest "/out/long_$size.ids" \
        --ids --temperature 0 --max-tokens 16 --json "/out/$size.json" > "$out/$size.stdout" 2> "$out/$size.log"
    python3 "$here/ref/check_profile.py" "$gate" "$out" "$mode" "$size"
done
