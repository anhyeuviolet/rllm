#!/usr/bin/env bash
# Does the peer card compute what the main card computes, bit for bit, and how fast? A measurement
# for reading prompts on two cards. Both cards must be empty.
#
#   pair-blocks.sh <MAIN GPU UUID> <PEER GPU UUID> [4k|16k|64k]     default 16k
#
# Each card reads the same prompt of long_prompts.json and draws one token, with `--window`: the
# peer has no room for 40 layers, so both cards stream them and only the card differs. First with
# RLLM_BLOCK_HASH, which hashes what every layer gives for every chunk of 2,048 tokens. Then
# without it, for the stream time under each label of the profile build.
#
# This is the path of `run_layers` with keys and values in BF16. The service reads prompts through
# `read_layers`, which needs all layers on the card: that path is not compared here. The layers of
# a window are loaded between the labels, on both cards alike, so their time is in both columns.
#
# Codes: 3 the cards differ, any other one a run failed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
main=${1:?expected the UUID of the main card}
peer=${2:?expected the UUID of the peer card}
size=${3:-16k}
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
out=$(mktemp -d "$HOME/rllm/pair-blocks.XXXXXXXX")
echo "Pair blocks results: $out"
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another profile or regression is running' >&2; exit 1; }
(cd "$gate" && sha256sum --quiet -c "$here/ref/second/gate.sha256")
for card in "$main" "$peer"; do
    busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader 9>&-)
    [[ -z $busy ]] || { echo "GPU $card busy: $busy" >&2; exit 1; }
done
python3 -B "$here/ref/pair_blocks.py" prompt "$gate/long_prompts.json" "$size" "$out/prompt.ids"
# The profile build of profile-long.sh, in the same place.
bash "$here/run.sh" cpu bash -ec '
export CARGO_TARGET_DIR=/target/profile
for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
    cargo clean --release -p "$p"
done
cargo build --offline --locked --release -p rllm-runtime --bin rllm --features profile' 9>&-
# RLLM_SESSION names the run: whoever started it finds its containers through this label.
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
# The hashes of both cards first: they are the answer that decides.
for mode in check time; do
    flags=()
    if [[ $mode == check ]]; then flags=(-e RLLM_BLOCK_HASH=1); fi
    for who in main peer; do
        card=$main
        if [[ $who == peer ]]; then card=$peer; fi
        began=$SECONDS
        docker run --rm --init --network none "${label[@]}" --gpus "device=$card" "${flags[@]}" \
            -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" -v "$out:/out" \
            "$image" /target/profile/release/rllm generate /ckpt /manifest /out/prompt.ids \
            --ids --temperature 0 --max-tokens 1 --window --json "/out/$who.$mode.json" \
            > "$out/$who.$mode.stdout" 2> "$out/$who.$mode.log" 9>&- \
            || { tail -n 20 "$out/$who.$mode.log" >&2; echo "the $mode run on the $who card failed" >&2; exit 1; }
        echo "$who $mode: $((SECONDS - began)) s"
    done
done
for card in "$main" "$peer"; do
    busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader 9>&-)
    [[ -z $busy ]] || { echo "processes left on $card: $busy" >&2; exit 1; }
done
python3 -B "$here/ref/pair_blocks.py" compare "$out" 2>&1 | tee "$out/compare.txt"
