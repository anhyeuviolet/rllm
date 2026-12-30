#!/usr/bin/env bash
# One engine per run, with no service port exposed. Run on a free main GPU.
#   bash tools/target/r6.sh GPU-... rllm|vllm|mtp [previous-log]
# RLLM_WORKLOAD=batch runs several sessions side by side instead (batch_speed.py). The optional
# log is then that of vLLM, whose speed each session has to reach. RLLM_ROUNDS=3 measures the longest
# prompts with the most sessions three times. Only vLLM takes it here, and only for this workload;
# rllm does in server.sh.
# RLLM_KV_FORMAT=fp8 runs rllm in another KV format.
# The text of every answer is in answers/ next to run.log. A wrong passcode fails the run only
# after everything is measured and reported.
#
# RLLM_VLLM_CACHE  the cache that vLLM keeps between runs, default ~/rllm/cache-vllm
# RLLM_RESULTS  the root of the results, default ~/rllm. The lock stays ~/rllm/regress.lock
# RLLM_SIZE=dry the small cases of a dry run, in the container that writes them. vLLM gets
#               RLLM_SESSION too, so that every row names the run.
#               rllm-speed writes no session and no dry: rllm refuses a dry run here
# rllm here is never evidence for the hard gate: it has no peer card. It is judged as one card,
# the floors against the previous log (needed), in the KV format that its run says it used; with
# RLLM_WORKLOAD=batch the log of vLLM is not read for rllm.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
. "$here/kv-check.sh"
card=${1:?GPU UUID required}
engine=${2:?engine required}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
workload=${RLLM_WORKLOAD:-r6}
rounds=()
if [[ -n ${RLLM_ROUNDS:-} && $workload == batch && $engine != rllm ]]; then rounds=(--rounds "$RLLM_ROUNDS"); fi
case ${RLLM_SIZE:-} in
    '') ;;
    dry) if [[ $engine == rllm ]]; then echo 'rllm-speed writes no dry rows: a dry run is for vllm here' >&2; exit 2; fi ;;
    *) echo 'RLLM_SIZE is dry or nothing' >&2; exit 2 ;;
esac
case $workload in
    r6) bin=rllm-speed script=speed.py ;;
    batch) bin=rllm-batch-speed script=batch_speed.py ;;
    *) exit 2 ;;
esac
results=${RLLM_RESULTS:-$HOME/rllm}
mkdir -p "$results"
out=$(mktemp -d "$results/$workload.XXXXXXXX")
echo "R6 $workload $engine results: $out"
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo "Another R6 or regression is running" >&2; exit 1; }
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "GPU busy: $busy"; exit 1; }
# RLLM_SESSION names the run: whoever started it finds its containers through this label.
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
common=(docker run --rm --init --network none "${label[@]}" -e RLLM_SIZE -v "$ckpt:/ckpt:ro" -v "$here/ref:/ref:ro")
"${common[@]}" -v "$out:/out" rllm-ref:5.27.1 python3 "/ref/$script" prompts /out/cases.json
sha256sum "$out/cases.json"
mkdir "$out/answers"
gpu=("${common[@]}" --gpus "device=$card" -v "$out:/out:ro" -v "$out/answers:/answers")
case $engine in
    rllm)
        bash "$here/run.sh" cpu env BIN="$bin" bash -ec '
            for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
                cargo clean --release -p "$p"
            done
            cargo build --release --locked --offline -p rllm-runtime --bin "$BIN"'
        run=("${gpu[@]}" -v rllm-target:/target:ro -v "$manifest:/manifest:ro" -e RLLM_KV_FORMAT
             "${RLLM_IMAGE:-rllm-build:cuda13.0}" "/target/release/$bin" /ckpt /manifest /out/cases.json /answers)
        ;;
    vllm|mtp)
        # Same checkpoint and KV formats as the service, but isolated and no cached prefixes.
        flags=()
        if [[ $engine == mtp ]]; then
            flags=(--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}')
        fi
        run=("${gpu[@]}" --shm-size 8g -e RLLM_SESSION -e SCRIPT="$script" -e ENGINE="$engine" -e ROUNDS="${rounds[*]}" -e VLLM_USE_RUST_FRONTEND=0 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
             -v "${RLLM_VLLM_CACHE:-$HOME/rllm/cache-vllm}:/root/.cache" --entrypoint bash vllm/vllm-openai:qwen4 -ec '
            vllm serve /ckpt --host 127.0.0.1 --port 8082 --served-model-name qwen4-35b-a3b \
                --trust-remote-code --gpu-memory-utilization 0.98 --max-model-len 262144 --max-num-seqs 4 \
                --limit-mm-per-prompt "{\"image\":1,\"video\":0}" --no-enable-prefix-caching \
                --enable-prompt-tokens-details --disable-flashinfer-autotune --kv-cache-dtype nvfp4 \
                --attention-config.indexer_kv_dtype fp8 --reasoning-parser qwen4 --tool-call-parser qwen4 \
                --enable-auto-tool-choice "$@" &
            server=$!
            for _ in {1..240}; do
                kill -0 "$server"
                if python3 -c "import urllib.request; urllib.request.urlopen(\"http://127.0.0.1:8082/health\",timeout=2)" 2>/dev/null; then
                    python3 "/ref/$SCRIPT" http /out/cases.json --engine "$ENGINE" --answers /answers $ROUNDS
                    exit 0
                fi
                sleep 2
            done
            exit 1' bash "${flags[@]}")
        ;;
    *) exit 2 ;;
esac
nvidia-smi -i "$card" --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > "$out/vram" 9>&- &
sample=$!
trap 'kill "$sample" 2>/dev/null || true; wait "$sample" 2>/dev/null || true' EXIT
"${run[@]}" 2>&1 | tee "$out/run.log"
if [[ $engine == rllm ]]; then kv_ran "$out/run.log"; fi
awk '$1>peak {peak=$1} END {print "Peak MiB (1s samples)",peak}' "$out/vram"
report=compare
if [[ $engine == rllm || $workload == batch ]]; then report=report; fi
flags=()
previous=("${@:3}")
# Reading is held to what the same KV format read last: the one that the run says it used.
if [[ $engine == rllm && $workload == r6 ]]; then
    kv=$(sed -n 's/^KV FORMAT //p' "$out/run.log" | sort -u)
    flags=(--kv "${kv:-${RLLM_KV_FORMAT:-bf16}}")
    # One card: the previous log is the R6 of one card that it may not be 5% slower than.
    if ((${#previous[@]})); then flags+=(--one-card-before "${previous[0]}"); previous=(); fi
elif [[ $engine == rllm ]]; then
    # rllm-batch-speed writes no session either, and one card is not held to vLLM (server.sh does
    # the same): its sessions are measured and printed.
    if ((${#previous[@]})); then echo "ONE CARD: the sessions are not held to vLLM on one card (${previous[0]} is not read)"; fi
    previous=()
fi
python3 "$here/ref/$script" "$report" "$out/run.log" "${previous[@]}" "${flags[@]}"
