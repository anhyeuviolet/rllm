#!/usr/bin/env bash
# Judges the MTP layer of rllm against the calls that vLLM made of its own.
#
#   replay-mtp.sh <GPU UUID> <RAW DIR>      RAW DIR holds cases.json and answers/, as
#                         rllm-replay-mtp reads them (model/mtp/replay/recording.rs)
#
#   RLLM_KV="bf16 fp8"    KV formats, one run each. The recording was made with BF16, and BF16 gives
#                         the verdict. What another format does beside it (fp8, fp4, fp4b) is reported.
#   RLLM_ARBITER=card     Transformers on the recorded inputs first (ref/mtp_arbiter.py), on the RTX
#                         5070 Ti, whose BF16 products the limits were measured with. Its answers judge
#                         the experts, the final mixer and the selection. A second run on <GPU UUID>
#                         only shows why vLLM differs. `cpu` takes exact products instead, which is no
#                         verdict on the selection, `none` lets vLLM judge all blocks, and a directory
#                         names the answers of an earlier run
#   RLLM_CASE=chat        that case alone, which is no verdict on the layer
#   RLLM_GATE_DIR         default ~/rllm/ref4d, whose blocks/tolerance.json has the limits of the
#                         first gate and that of the selection beyond the budget
#
# Both cards must be empty. Only the embedding, lm_head, mtp.* and two unused layers are loaded:
# about 7 GB of the card and 1 to 3 minutes for each format [estimated], plus the build. The arbiter
# takes 1 to 3 minutes on each card [estimated] and 9 GB of it. Its answers stay, 1 GB or so.
# Codes: 3 something does not hold, see the FINDING lines. Any other one a run did not finish.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
card=${1:?expected GPU UUID}
raw=${2:?expected the directory of the recorded calls}
tolerance=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}/blocks/tolerance.json
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
arbiter=${RLLM_ARBITER:-card}
raw=$(cd "$raw" && pwd)
for file in "$raw/cases.json" "$tolerance" "$manifest/manifest.json" "$ckpt/config.json"; do
    test -s "$file" || { echo "missing $file" >&2; exit 1; }
done
test -d "$raw/answers" || { echo "missing $raw/answers" >&2; exit 1; }

# The limits were fixed on 2026-12-15: those of ref/20261215-0558, with that of the selection as
# long_blocks.py adds it. The same file as in ref/second/gate.sha256.
echo "30ca277905bcfb7a41c2f46b31e2dba746e2543d012045e7f4ae415c963d4ecb  $tolerance" | sha256sum -c -

exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another replay or regression is running' >&2; exit 1; }
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader 9>&-)
[[ -z $busy ]] || { echo "GPU $card is busy: $busy" >&2; exit 1; }
out=$(mktemp -d "$HOME/rllm/replay-mtp.XXXXXXXX")
echo "MTP replay results: $out"

# The shared volume may hold newer binaries built from another checkout.
bash "$here/run.sh" cpu bash -ec '
for p in rllm-runtime rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
    cargo clean --release --locked --offline -p "$p"
done
cargo build --release --locked --offline -p rllm-runtime --bin rllm-replay-mtp' 9>&-

# RLLM_SESSION names the run: whoever started it finds its containers through this label.
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
flags=()
ok="^MTP_OK kv=%s cases=15 rounds=330 "
if [[ -n ${RLLM_CASE:-} ]]; then
    flags=(--case "$RLLM_CASE")
    ok="^MTP_CASE_OK $RLLM_CASE kv=%s "
fi
# Transformers on the recorded inputs: <card or cpu> <directory for the answers>.
arbitrate() {
    local began=$SECONDS rc=0 log=$2.log where=(--gpus "device=$1") how=()
    if [[ $1 == cpu ]]; then where=() how=(--device cpu); fi
    if [[ -n ${RLLM_CASE:-} ]]; then how+=(--case "$RLLM_CASE"); fi
    mkdir "$2"
    docker run --rm --init --pull=never --network none "${label[@]}" "${where[@]}" \
        --memory 24g --memory-swap 24g --user "$(id -u):$(id -g)" \
        -e HOME=/tmp -e HF_HOME=/tmp/hf -e HF_HUB_OFFLINE=1 \
        -v "$here/ref:/w:ro" -v "$ckpt:/ckpt:ro" -v "$raw:/raw:ro" -v "$2:/out" \
        "${RLLM_REF_IMAGE:-rllm-ref:5.27.1}" \
        python3 -B /w/mtp_arbiter.py /raw/answers /out "${how[@]}" 9>&- > "$log" 2>&1 || rc=$?
    grep -E '^(ARBITER |ARBITER_OK|EXPERTS_WAY|OUTLIER|MIXER_WAY|SELECTION_WAY)' "$log" || true
    echo "Arbiter on $1: exit $rc after $((SECONDS - began)) s, $log"
    if (( rc )) || ! grep -q '^ARBITER_OK' "$log"; then
        tail -n 5 "$log" >&2
        echo "MTP replay: the arbiter did not finish" >&2
        return 1
    fi
}
case $arbiter in
    none) ;;
    card)
        peer=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader 9>&- | sed -n 's/.*RTX 5070 Ti, //p')
        [[ -n $peer ]] || { echo 'No RTX 5070 Ti, the card of the reference. See RLLM_ARBITER' >&2; exit 1; }
        busy=$(nvidia-smi -i "$peer" --query-compute-apps=pid --format=csv,noheader 9>&-)
        [[ -z $busy ]] || { echo "GPU $peer is busy: $busy" >&2; exit 1; }
        arbiter=$out/arbiter
        arbitrate "$peer" "$arbiter"
        # Which products and roundings vLLM chose its groups with shows on the card it ran on. No
        # verdict comes from there, so that a failure is only reported.
        arbitrate "$card" "$out/ways" || true
        rm -rf "$out/ways"
        ;;
    cpu)
        arbiter=$out/arbiter
        arbitrate cpu "$arbiter"
        ;;
    *)
        test -s "$arbiter/arbiter.json" || { echo "missing $arbiter/arbiter.json" >&2; exit 1; }
        arbiter=$(cd "$arbiter" && pwd)
        ;;
esac
answers=()
if [[ $arbiter != none ]]; then
    answers=(-v "$arbiter:/arbiter:ro")
    flags+=(--arbiter /arbiter)
fi
read -ra formats <<< "${RLLM_KV:-bf16 fp8}"
failed=0 bf16_ran=''
for n in "${!formats[@]}"; do
    kv=${formats[n]}
    # Every other format is also held against rllm's own attention in BF16, if that ran before it.
    attention=()
    if [[ $kv == bf16 ]]; then
        if ((n + 1 < ${#formats[@]})); then attention=(--attention /out/attention); fi
        bf16_ran=1
    elif [[ -n $bf16_ran ]]; then
        attention=(--attention /out/attention)
    fi
    began=$SECONDS rc=0
    echo "KV in $kv"
    docker run --rm --init --pull=never --network none "${label[@]}" --gpus "device=$card" \
        --memory 40g --memory-swap 40g \
        -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" \
        -v "$raw:/raw:ro" -v "$tolerance:/tolerance.json:ro" -v "$out:/out" "${answers[@]}" "$image" \
        /target/release/rllm-replay-mtp /ckpt /manifest /raw/answers /tolerance.json \
        --kv "$kv" "${attention[@]}" "${flags[@]}" --summary "/out/$kv.json" 9>&- > "$out/$kv.log" 2>&1 || rc=$?
    # All findings and disagreements are in the log. Here the first five findings of each block.
    grep -E '^(FUSE_|FINAL_MIXER_CPU|MEMORY|BLOCK|EXPERTS|SELECTION|ARBITER|ROUNDING|ARGMAX|PATH step=|MTP_)' "$out/$kv.log" || true
    awk '$1 == "FINDING" && seen[$2 $3]++ < 5' "$out/$kv.log"
    echo "KV $kv: exit $rc after $((SECONDS - began)) s, $out/$kv.log"
    # shellcheck disable=SC2059
    if (( rc == 0 )) && grep -qE "$(printf "$ok" "$kv")" "$out/$kv.log"; then continue; fi
    if grep -q '^MTP_FAILED' "$out/$kv.log"; then
        if [[ $kv != bf16 ]]; then
            echo "KV $kv: something is beyond its limit, reported beside BF16 and no verdict"
        elif (( failed == 0 )); then
            failed=3
        fi
    else
        tail -n 5 "$out/$kv.log" >&2
        failed=1
    fi
done
if (( failed )); then echo "MTP replay: not accepted" >&2; exit "$failed"; fi
if [[ " ${RLLM_KV:-bf16 fp8} " == *" bf16 "* && -z ${RLLM_CASE:-} ]]; then
    echo "MTP_REPLAY_OK by BF16 $out"
else
    echo "No verdict on the layer: that takes BF16 and every case. $out"
fi
