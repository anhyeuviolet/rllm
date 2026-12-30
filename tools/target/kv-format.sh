#!/usr/bin/env bash
# A KV format on the inputs of the reference, at every attention layer: it
# stores the bits that the host version of the format makes of the keys and values of BF16, it
# chooses the same groups, its output is bit for bit that of BF16 kernels whose new keys and values
# went through the format first, and that output stays within the limit fixed for the format. BF16
# runs beside it, under all of its own checks. The card must be idle. For a format without a fixed
# limit (fp4, fp4b) the bits are held the same, the outputs are printed, and the last line says so.
#
#   kv-format.sh <GPU UUID> [format]        default fp8
#
# First the eight short prompts of R2, as prompts and then as rows of decode steps, then the 3,998
# tokens of the second gate at once and in two sizes of chunks. Only those are held to the limit of
# the output, and the numbers of the short ones are printed. Wrong bits end the run at once, at any
# length. Outputs over the limit fail it after all inputs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
. "$here/kv-check.sh"
card=${1:?expected GPU UUID}
export RLLM_KV_FORMAT=${2:-fp8}
ref=${RLLM_REF_DIR:-$HOME/rllm/ref/20261215-0558}
rows=${RLLM_ROWS_REF_DIR:-$ref-rows}
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
out=$(mktemp -d "$HOME/rllm/kv-format.XXXXXXXX")
echo "KV format $RLLM_KV_FORMAT results: $out"
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another regression or benchmark is running' >&2; exit 1; }
echo "666b1fd273af586fd51d88364af0c520ae4905c8f410f473857a3359e972b34a  $ref/tolerance.json" | sha256sum -c -
(cd "$ref" && sha256sum --quiet -c "$here/ref/20261215-0558.sha256")
(cd "$rows" && sha256sum --quiet -c "$here/ref/20261215-0558-rows.sha256")
(cd "$gate" && sha256sum --quiet -c "$here/ref/second/gate.sha256")
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "GPU busy: $busy" >&2; exit 1; }

bash "$here/run.sh" cpu bash -ec '
    for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
        cargo clean --release -p "$p"
    done
    cargo build --release --locked --offline -p rllm-runtime --features testing \
        --bin rllm-replay-attention --bin rllm-replay-rows'
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
missed=0 unlimited=''
# replay NAME PROGRAM REFERENCE [OPTION...]
replay() {
    local name=$1 program=$2 from=$3 log=$out/$1.log status=0
    shift 3
    echo "--- $name"
    docker run --rm --init --network none "${label[@]}" --gpus "device=$card" -v rllm-target:/target:ro \
        -v "$ckpt:/ckpt:ro" -v "$from:/ref:ro" -e RLLM_KV_FORMAT "$image" \
        "/target/release/$program" /ckpt /ref "$@" > "$log" 2>&1 || status=$?
    if [[ $status != 0 ]] && ! grep '^MISSED ' "$log" >&2; then
        tail -n 20 "$log" >&2
        exit 1
    fi
    kv_ran "$log"
    if [[ $status != 0 ]]; then missed=1; else grep "^KV_FORMAT_OK $RLLM_KV_FORMAT " "$log"; fi
    # The outputs farthest from the reference.
    grep "^KV $RLLM_KV_FORMAT " "$log" | sed 's/.*rel_l2=\([0-9.]*\).*/\1 &/' | sort -rn | sed -n 1,3p | cut -d' ' -f2-
}
attention() {
    replay "$1" rllm-replay-attention "${@:2}"
    grep "^kv_format\.$RLLM_KV_FORMAT\." "$out/$1.log"
}
# Only short prompts may end with no output held to the limit.
judged() {
    attention "$@"
    if grep -q "^KV $RLLM_KV_FORMAT has no approved limit" "$out/$1.log"; then
        unlimited=', NO LIMIT IS APPROVED FOR ITS OUTPUT'
        return
    fi
    grep -q '^MISSED \|^KV_FORMAT_OK .* judged=[1-9]' "$out/$1.log" ||
        { echo "$1: no output was held to the limit" >&2; exit 1; }
}
attention short "$ref"
replay short-rows rllm-replay-rows "$rows"
judged long-3998 "$gate/blocks" --chunk 3998
judged long-256 "$gate/blocks-256" --chunk 256
judged long-255 "$gate/blocks-255" --chunk 255
[[ $missed == 0 ]] || { echo 'ONLY LIMITS WERE MISSED' >&2; exit 1; }
echo "KV FORMAT OK $RLLM_KV_FORMAT$unlimited"
