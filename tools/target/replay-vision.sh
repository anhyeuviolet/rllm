#!/usr/bin/env bash
# Holds the image encoder of rllm to the answers of vision.py make: every saved block from its saved input with the limits fixed on 2026-12-22,
# the whole encoder beside without a limit, and the direct checks that the limits do not catch.
#
#   replay-vision.sh <GPU UUID> <REF DIR>    REF DIR as vision.py make leaves it, ~/rllm/vision-kit/ref/card
#
#   RLLM_VISION_KIT=DIR      visual.safetensors and config.json, default ~/rllm/vision-kit
#   RLLM_VISION_WEIGHTS=P    the weights from elsewhere: visual.safetensors or the checkpoint directory
#   RLLM_VISION_SMALL=1      a second run with small steps that do not divide the images
#                            (--rows 320 --queries 192), so that the borders of slices are crossed
#   RLLM_VISION_MISTAKES=1   each of the eight mistakes once, with the small steps; each must fail
#   RLLM_VISION_TESTS=1      the card tests of the encoder: bits across slice sizes, cancel, images one
#                            after another, time and memory by size up to 65,536 patches
#   RLLM_NO_BUILD=1          the binaries in the volume as they are
#
# The card must be empty. The encoder takes 852 MiB of weights and its work buffers for the largest
# image of REF DIR (`over`, 65,016 patches: about 700 MiB). Estimates, not measured on this card: a
# replay 2 to 4 minutes (the 27 blocks of `large` and `over` five times each), the small run as much,
# the mistakes 8 x 3 minutes, the tests 3 minutes.
# Codes: 3 a limit or a check does not hold (lines PART, CHECK, INCOMPLETE); any other one a run did
# not finish.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
card=${1:?expected GPU UUID}
ref=${2:?expected the directory of vision.py make}
kit=${RLLM_VISION_KIT:-$HOME/rllm/vision-kit}
weights=${RLLM_VISION_WEIGHTS:-$kit/visual.safetensors}
config=${RLLM_VISION_CONFIG:-$kit/config.json}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
tolerance=$here/ref/vision_tolerance.json
ref=$(cd "$ref" && pwd)
for file in "$ref/values.safetensors" "$config" "$tolerance"; do
    test -s "$file" || { echo "missing $file" >&2; exit 1; }
done
test -e "$weights" || { echo "missing $weights" >&2; exit 1; }
weights=$(realpath "$weights")
config=$(realpath "$config")

# The limits fixed on 2026-12-22. Never widened.
echo "d9a69e0ec02af3edfd239502e9144ad9183cc023173233d30dbe4c0285ee5570  $tolerance" | sha256sum -c -

exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another replay or regression is running' >&2; exit 1; }
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader 9>&-)
[[ -z $busy ]] || { echo "GPU $card is busy: $busy" >&2; exit 1; }
out=$(mktemp -d "$HOME/rllm/replay-vision.XXXXXXXX")
echo "vision replay results: $out"

if [[ -z ${RLLM_NO_BUILD:-} ]]; then
    # The shared volume may hold newer binaries built from another checkout.
    bash "$here/run.sh" cpu bash -ec '
    for p in rllm-runtime rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
        cargo clean --release --locked --offline -p "$p"
    done
    cargo build --release --locked --offline -p rllm-runtime --bin rllm-replay-vision
    cargo test --release --locked --offline -p rllm-runtime --lib --no-run' 9>&-
fi

# RLLM_SESSION names the run: whoever started it finds its containers through this label.
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi

# replay NAME [flags]: one run of rllm-replay-vision; its exit code.
replay() {
    local name=$1 began=$SECONDS rc=0
    shift
    docker run --rm --init --pull=never --network none "${label[@]}" --gpus "device=$card" \
        --memory 16g --memory-swap 16g \
        -v rllm-target:/target:ro -v "$weights:/weights:ro" -v "$config:/config.json:ro" \
        -v "$ref:/ref:ro" -v "$tolerance:/tolerance.json:ro" -v "$out:/out" "$image" \
        /target/release/rllm-replay-vision /weights /config.json /ref /tolerance.json "$@" \
        9>&- > "$out/$name.log" 2>&1 || rc=$?
    grep -E '^(LOADED|MISTAKE|CHECK|WHOLE|PART|INCOMPLETE|VISION_)' "$out/$name.log" || true
    echo "$name: exit $rc after $((SECONDS - began)) s, $out/$name.log"
    return "$rc"
}

failed=0
small=(--rows 320 --queries 192)
judge() { # NAME EXIT: a run that must end VISION_OK
    if (( $2 == 0 )) && grep -q '^VISION_OK' "$out/$1.log"; then return; fi
    if (( $2 == 3 )); then (( failed )) || failed=3; else tail -n 5 "$out/$1.log" >&2; failed=1; fi
}
rc=0; replay main --summary /out/summary.json || rc=$?
judge main "$rc"
if [[ -n ${RLLM_VISION_SMALL:-} ]]; then
    rc=0; replay small "${small[@]}" || rc=$?
    judge small "$rc"
fi
if [[ -n ${RLLM_VISION_MISTAKES:-} ]]; then
    for mistake in erf-in-blocks tanh-in-merger cos-sin-bf16 eps-1e-5 rows-columns-swapped no-rotation \
        half-pixel slice-border; do
        rc=0; replay "mistake-$mistake" "${small[@]}" --mistake "$mistake" || rc=$?
        if (( rc == 3 )) && grep -q '^VISION_FAILED' "$out/mistake-$mistake.log"; then
            echo "MISTAKE_SEEN $mistake"
        else
            echo "MISTAKE_MISSED $mistake: exit $rc" >&2
            failed=1
        fi
    done
fi
if [[ -n ${RLLM_VISION_TESTS:-} ]]; then
    began=$SECONDS rc=0
    docker run --rm --init --pull=never --network none "${label[@]}" --gpus "device=$card" \
        -e CARGO_TARGET_DIR=/target -e CARGO_TERM_COLOR=never \
        -e RLLM_VISION_WEIGHTS=/kit/weights -e RLLM_VISION_CONFIG=/kit/config.json -e RLLM_VISION_REF=/kit/ref \
        -v "$RLLM_SRC:/src:ro" -v rllm-target:/target -v rllm-cargo-registry:/opt/cargo/registry \
        -v "$weights:/kit/weights:ro" -v "$config:/kit/config.json:ro" -v "$ref:/kit/ref:ro" -w /src "$image" \
        cargo test --release --locked --offline -p rllm-runtime --lib -- --ignored --nocapture \
        --test-threads=1 gpu_vision 9>&- > "$out/tests.log" 2>&1 || rc=$?
    grep -E '^(ROWS|CANCEL|MEMORY|SIZE|test |test result)' "$out/tests.log" || true
    echo "tests: exit $rc after $((SECONDS - began)) s, $out/tests.log"
    if (( rc )); then tail -n 5 "$out/tests.log" >&2; failed=1; fi
fi
if (( failed )); then echo "vision replay: not accepted" >&2; exit "$failed"; fi
echo "VISION_REPLAY_OK $out"
