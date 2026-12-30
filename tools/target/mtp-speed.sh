#!/usr/bin/env bash
# Real rounds of drafts by the MTP layer beside plain steps, on the main card alone.
# The card must be empty.
#
#   bash tools/target/mtp-speed.sh <GPU UUID> CASES OUT [flags of rllm-mtp-speed]
#
# CASES is a file that speed.py or batch_speed.py wrote, or the word r6 or batch: then
# the reference image writes those cases now. OUT is a directory that does not exist yet. It gets
# cases.json, run.log with the lines LOAD, RUN, CELL, FREE and MEMORY, the memory of the card every
# second, and answers/.
#   --depths 0,1,2,3   drafts per round, 0 is without the MTP layer
#   --sessions 1,4     sessions side by side, where a case has as many prompts
#   --seeds N          answers at the sampling of the service. One more is greedy
#   --only NAME,NAME   some cases of the file
#   --draft-head bf16  what drafts read: bf16 (the lm_head itself), or a copy, fp8 or 2bit
# RLLM_KV_FORMAT=fp8 is the format of the service.
# RLLM_NO_BUILD=1: the caller built rllm-mtp-speed from this very tree in this session.
# RLLM_PROFILE_LIVE=1: a build of its own with profile-live, whose lines round_profile.py reads. Its speeds are no evidence.
# RLLM_SIZE=dry: small cases, one seed, depths 0 and 3. The numbers are no evidence.
#
# The code is 1 when an answer with drafts is not the one without, or lacks its passcode.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
. "$here/kv-check.sh"
card=${1:?GPU UUID required}
cases=${2:?cases required: a file, r6 or batch}
out=${3:?a new directory for the results required}
shift 3
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
case ${RLLM_SIZE:-} in
    '') flags=() ;;
    dry) flags=(--seeds 1 --depths 0,3) ;;
    *) echo 'RLLM_SIZE is dry or nothing' >&2; exit 2 ;;
esac
mkdir -p "$(dirname "$out")"
mkdir "$out"
out=$(cd "$out" && pwd)
echo "MTP speed results: $out"
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another regression or benchmark is running' >&2; exit 1; }
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "GPU busy: $busy" >&2; exit 1; }
# RLLM_SESSION names the run: whoever started it finds its containers through this label.
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi

case $cases in
    r6|batch)
        script=speed.py
        if [[ $cases == batch ]]; then script=batch_speed.py; fi
        docker run --rm --init --pull=never --network none "${label[@]}" -e RLLM_SIZE \
            -e NVIDIA_VISIBLE_DEVICES=void -v "$ckpt:/ckpt:ro" -v "$here/ref:/ref:ro" -v "$out:/out" \
            rllm-ref:5.27.1 python3 -B "/ref/$script" prompts /out/cases.json
        ;;
    *) cp -- "$cases" "$out/cases.json" ;;
esac
sha256sum "$out/cases.json"

built=/target/release
if [[ -n ${RLLM_PROFILE_LIVE:-} ]]; then
    built=/target/profile-live/release
    bash "$here/run.sh" cpu bash -ec '
        export CARGO_TARGET_DIR=/target/profile-live
        for p in rllm-runtime rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
            cargo clean --release -p "$p"
        done
        cargo build --release --locked --offline -p rllm-runtime --bin rllm-mtp-speed --features profile-live'
elif [[ -z ${RLLM_NO_BUILD:-} ]]; then
    bash "$here/run.sh" cpu bash -ec '
        for p in rllm-runtime rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
            cargo clean --release -p "$p"
        done
        cargo build --release --locked --offline -p rllm-runtime --bin rllm-mtp-speed'
fi

mkdir "$out/answers"
nvidia-smi -i "$card" --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > "$out/vram" 9>&- &
sample=$!
trap 'kill "$sample" 2>/dev/null || true; wait "$sample" 2>/dev/null || true' EXIT
# A wrong passcode or another answer fails the run after everything is measured and reported.
failed=0
docker run --rm --init --pull=never --network none "${label[@]}" --gpus "device=$card" \
    -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" \
    -v "$out/cases.json:/cases.json:ro" -v "$out/answers:/answers" -e RLLM_KV_FORMAT "$image" \
    "$built/rllm-mtp-speed" /ckpt /manifest /cases.json /answers "${flags[@]}" "$@" 2>&1 |
    tee "$out/run.log" | awk '!/^LIVE / {print; fflush()}' || failed=1    # the frames of profile-live are tens of MB
kv_ran "$out/run.log"
awk '$1>peak {peak=$1} END {print "Peak MiB (1s samples)",peak}' "$out/vram" | tee -a "$out/run.log"
python3 -B "$here/ref/mtp_speed.py" "$out/run.log" || failed=1
grep -q '^MTP SPEED DONE$' "$out/run.log" || { echo 'the program did not finish well' >&2; failed=1; }
if [[ ${RLLM_SIZE:-} == dry ]]; then echo 'DRY RUN: not evidence'; fi
exit "$failed"
