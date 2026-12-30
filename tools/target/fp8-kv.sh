#!/usr/bin/env bash
# The cost of FP8 keys and values on the reference: fp8_kv.py, twice, bit for bit.
#
#   fp8-kv.sh <GPU UUID or name> [long_4k|long_16k ...]
#
# The card must be idle. Not measured yet: 16 GB of VRAM and of RAM should do, and an hour for
# both passes. Run long_4k alone first.
# Ends with FP8_KV_DONE. The tables are in <results>/first/fp8_kv.txt, the numbers beside them.
#
# RLLM_KV_STUDY=fp4 measures the formats in 4 bits beside `fp8-256` in the same way, with fp4_kv.py. It
# ends with FP4_KV_DONE and writes fp4_kv.txt.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
study=${RLLM_KV_STUDY:-fp8}
[[ $study == fp8 || $study == fp4 ]] || { echo "RLLM_KV_STUDY is fp8 or fp4, not '$study'" >&2; exit 2; }
want=${1:?expected a GPU UUID or name, for example "RTX PRO 5000"}
ref=${RLLM_REF_DIR:-$HOME/rllm/ref/20261215-0558}
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_REF_IMAGE:-rllm-ref:5.27.1}
prompts=("${@:2}")
if (( ! ${#prompts[@]} )); then prompts=(long_4k long_16k); fi
for name in "${prompts[@]}"; do
    [[ $name == long_4k || $name == long_16k ]] || { echo "invalid prompt: $name" >&2; exit 2; }
done

card=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep -F -- "$want" | sed 's/.*, //') || true
[[ $card == GPU-* && $card != *$'\n'* ]] || { echo "not exactly one card matches: $want" >&2; exit 1; }
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another run holds the cards' >&2; exit 1; }
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid,process_name --format=csv,noheader)
[[ -z $busy ]] || { echo "card busy: $busy" >&2; exit 1; }
echo "666b1fd273af586fd51d88364af0c520ae4905c8f410f473857a3359e972b34a  $ref/tolerance.json" | sha256sum -c -
(cd "$gate" && grep '  long_prompts.json$' "$here/ref/second/gate.sha256" | sha256sum -c -)

out=$(mktemp -d "$HOME/rllm/$study-kv.XXXXXXXX")
echo "${study^^} KV results: $out, card $card"
run() {
    # No 9 for docker: the lock must go when this script does.
    docker run --rm --init --network none --memory 16g --memory-swap 16g --user "$(id -u):$(id -g)" \
        --label "rllm.session=${RLLM_SESSION:-$study-kv}" --gpus "device=$card" \
        -e HOME=/tmp -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
        -v "$HOME/rllm/hf-kernels:/hf:ro" -v "$here/ref:/w:ro" -v "$ckpt:/ckpt:ro" \
        -v "$gate/long_prompts.json:/prompts.json:ro" -v "$ref/tolerance.json:/gold/tolerance.json:ro" \
        -v "$out:/out" "$image" python3 -u "$@" 9>&-
}
run "/w/${study}_test.py" Codec
for pass in first repeat; do
    mkdir "$out/$pass"
    started=$SECONDS
    run "/w/${study}_kv.py" /prompts.json "/out/$pass" "${prompts[@]}"
    echo "PASS $pass $((SECONDS - started)) s"
done
cmp "$out/first/${study}_kv.json" "$out/repeat/${study}_kv.json"
echo "${study^^}_KV_DONE $out"
