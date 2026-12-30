#!/usr/bin/env bash
# States after prompts of 87,893, 220,000 and 255,000 tokens and 64 drawn tokens, on the path of
# the service. The card must be empty. Needs the second gate, which the prompts are cut from
# (ref/long_states.py).
#
#   long-digest.sh <GPU UUID> [check]   one run against the recorded states
#   long-digest.sh <GPU UUID> record    two runs that have to agree, then prints that file
#   long-digest.sh <GPU UUID> store     one run through the prefix store (rllm-long-digest --store):
#                                       the same recorded states, then every prompt
#                                       with a tail has to find the snapshot that it left
#   long-digest.sh same RUN.log RUN.log two store runs, one card and two, line by line: PROMPT,
#                                       STATE, TOKENS, STORE and TAIL have to be the same
#
# RLLM_NO_BUILD=1 skips the clean and the build: the caller built rllm-long-digest from this very
# tree in this session. nvidia-smi samples memory, temperature and clocks of every card into
# gpu.csv once a second. RLLM_TAIL_PIPED=1, with a second card in store mode: the rest after each
# snapshot must also go through the pipe, all its chunks.
#
# Each run of `record` fills the KV pages with another pattern before a session gets them, so a
# kernel that reads what was not written yet makes the two differ. `check` fills them with the one
# that does not look like a fresh page.
#
# RLLM_FRONT_PEER=<GPU UUID> RLLM_FRONT_LAYERS=K reads every prompt with the first K layers of each
# chunk on that second card. The states are held to the same recorded
# ones, which were recorded on one card, and the run must say for every prompt that all of its
# chunks went through the pipe: a run that fell back to one card would pass for the wrong reason.
#
# RLLM_KV_FORMAT=fp8 runs it in another KV format. Each format has recorded states of its own:
# ref/long_states.sha256 for BF16, ref/long_states.fp8.sha256 for FP8.
#
# Codes: 2 nothing is recorded yet, 3 only the recorded states differ, 4 the two runs differ,
# any other one the run itself failed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
. "$here/kv-check.sh"
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
if [[ ${1:-} == same ]]; then
    exec python3 -B "$here/ref/long_states.py" same "${2:?expected two logs}" "${3:?expected two logs}"
fi
card=${1:?expected GPU UUID}
mode=${2:-check}
store=()
case $mode in
    check | store)
        patterns=(46404640)
        python3 -B "$here/ref/long_states.py" recorded "${RLLM_KV_FORMAT:-bf16}"
        if [[ $mode == store ]]; then store=(--store); fi
        ;;
    record) patterns=(00000000 46404640) ;;
    *) echo 'expected check, record or store' >&2; exit 1 ;;
esac
out=$(mktemp -d "$HOME/rllm/long-digest.XXXXXXXX")
echo "Long digest results: $out"
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another regression or benchmark is running' >&2; exit 1; }
(cd "$gate" && sha256sum --quiet -c "$here/ref/second/gate.sha256")
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "GPU busy: $busy" >&2; exit 1; }
# One card, or every card of the machine with the two that the program is to find by UUID.
gpus=(--gpus "device=$card")
if [[ -n ${RLLM_FRONT_PEER:-} ]]; then
    : "${RLLM_FRONT_LAYERS:?RLLM_FRONT_PEER needs RLLM_FRONT_LAYERS}"
    busy=$(nvidia-smi -i "$RLLM_FRONT_PEER" --query-compute-apps=pid --format=csv,noheader)
    [[ -z $busy ]] || { echo "GPU $RLLM_FRONT_PEER busy: $busy" >&2; exit 1; }
    gpus=(--gpus all -e "RLLM_FRONT_MAIN=$card" -e RLLM_FRONT_PEER -e RLLM_FRONT_LAYERS)
fi
python3 -B "$here/ref/long_states.py" prompts "$gate" "$out/prompts.json"

if [[ -z ${RLLM_NO_BUILD:-} ]]; then
    bash "$here/run.sh" cpu bash -ec '
        for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
            cargo clean --release -p "$p"
        done
        cargo build --release --locked --offline -p rllm-runtime --bin rllm-long-digest' 9>&-
fi
nvidia-smi --query-gpu=timestamp,uuid,memory.used,temperature.gpu,clocks.sm,power.draw \
    --format=csv -l 1 > "$out/gpu.csv" 9>&- &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
i=0
for pattern in "${patterns[@]}"; do
    i=$((i + 1))
    docker run --rm --init --network none "${label[@]}" "${gpus[@]}" -v rllm-target:/target:ro \
        -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" -v "$out:/out:ro" -e RLLM_KV_FORMAT "$image" \
        /target/release/rllm-long-digest /ckpt /manifest /out/prompts.json "$pattern" "${store[@]}" 2>&1 9>&- \
        | tee "$out/run$i.log"
    kv_ran "$out/run$i.log"
    if [[ -n ${RLLM_FRONT_PEER:-} ]]; then
        # PIPED name chunks=N of=N band=K, one line for each of the three prompts.
        piped=$(awk -v k="$RLLM_FRONT_LAYERS" '$1 == "PIPED" && $3 != "chunks=0" && substr($3, 8) == substr($4, 4) && $5 == "band=" k {n++} END {print n + 0}' "$out/run$i.log")
        grep '^PIPED ' "$out/run$i.log" || true
        [[ $piped == 3 ]] || { echo "only $piped of 3 prompts went through the pipe with all their chunks" >&2; exit 1; }
        # The band read back every copy it holds, holds none of the head of the model (a band of
        # 10 layers with the head had 15,592 copies when it was measured), and its
        # KV pages carry the pattern of this run as those of the main card do.
        grep -E '^(CARD|BAND) ' "$out/run$i.log" || true
        awk -v k="$RLLM_FRONT_LAYERS" '
            $1 == "BAND" && $2 == "layers=" k { split($3, h, "="); split($4, c, "="); ok = h[2] == c[2] && c[2] > 0 && (k != 10 || c[2] < 15592) }
            $1 == "BAND" && $2 == "WEIGHTS" && ($3 == "group=lm_head" || $3 == "group=final_mixer") { head = 1 }
            END { exit !(ok && !head) }' "$out/run$i.log" \
            || { echo 'the band did not read back every copy, or it holds the head of the model' >&2; exit 1; }
        grep -qx "BAND POISON $pattern" "$out/run$i.log" \
            || { echo "the KV pages of the band do not carry the pattern $pattern" >&2; exit 1; }
        # TAILED name piped= of= band= ms=: the rest after the snapshot, through the pipe or not.
        grep '^TAILED ' "$out/run$i.log" || true
        if [[ $mode == store && ${RLLM_TAIL_PIPED:-} == 1 ]]; then
            tailed=$(awk -v k="$RLLM_FRONT_LAYERS" '$1 == "TAILED" && substr($3, 7) == substr($4, 4) && $3 != "piped=0" && $5 == "band=" k {n++} END {print n + 0}' "$out/run$i.log")
            [[ $tailed == 3 ]] || { echo "only $tailed of 3 rests after a snapshot went through the pipe with all their chunks" >&2; exit 1; }
        fi
    fi
done
kill "$sampler" 2>/dev/null || true
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "processes left on the card: $busy" >&2; exit 1; }
if [[ $mode == record ]]; then
    name=$(python3 -B "$here/ref/long_states.py" baseline "${RLLM_KV_FORMAT:-bf16}")
    python3 -B "$here/ref/long_states.py" record "$out/run1.log" "$out/run2.log" > "$out/$name"
    echo "--- tools/target/ref/$name"
    cat "$out/$name"
    echo '---'
    echo 'LONG STATES RECORDED, two runs agree'
else
    python3 -B "$here/ref/long_states.py" check "$out/run1.log" 2>&1 | tee "$out/check.log"
fi
