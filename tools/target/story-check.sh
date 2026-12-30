#!/usr/bin/env bash
# When an answer falls into a loop (`story` seed 0 of R6 did): is it the model, or the decode path of rllm?
# The card must be empty. Each part adds its files to one results directory.
#
#   story-check.sh <GPU UUID> rllm [seeds]        new directory; build, then rllm-story-check
#   story-check.sh <GPU UUID> vllm [seeds]        the same tokens and as many answers in vLLM
#   story-check.sh <GPU UUID> report [position]   tables and verdict; uses no card
#
# The last two use the newest directory, or RLLM_STORY_OUT. ref/story_check.py explains the
# tables. RLLM_STORY_BEFORE is the text of an earlier run (answers/story-0.txt) to compare with.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
. "$here/kv-check.sh"
card=${1:?GPU UUID required}
part=${2:?rllm, vllm or report}
extra=${3:-}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
before=${RLLM_STORY_BEFORE:-}
[[ $extra =~ ^[0-9]*$ ]] || { echo "not a number: $extra" >&2; exit 2; }
case $part in
    rllm) out=$(mktemp -d "$HOME/rllm/story.XXXXXXXX") ;;
    vllm|report)
        out=${RLLM_STORY_OUT:-$(ls -td "$HOME"/rllm/story.*/ 2>/dev/null | sed -n 1p)}
        out=${out%/}
        [[ -n $out && -d $out ]] || { echo 'no results of the rllm part' >&2; exit 1; } ;;
    *) echo "unknown part: $part" >&2; exit 2 ;;
esac
echo "Story $part results: $out"
if [[ $part == report ]]; then
    python3 -B "$here/ref/story_check.py" report "$out" ${extra:+--around "$extra"} | tee "$out/report.txt"
    exit
fi

exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another regression or benchmark is running' >&2; exit 1; }
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "GPU busy: $busy" >&2; exit 1; }
# RLLM_SESSION names the run: whoever started it finds its containers through this label.
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
common=(docker run --rm --init --network none "${label[@]}" -v "$ckpt:/ckpt:ro" -v "$here/ref:/ref:ro" -v "$out:/out")
gpu=("${common[@]}" --gpus "device=$card")

case $part in
    rllm)
        python3 -B "$here/ref/test_story_check.py"
        "${common[@]}" rllm-ref:5.27.1 python3 /ref/speed.py prompts /out/cases.json 9>&-
        sha256sum "$out/cases.json"
        bash "$here/run.sh" cpu bash -ec '
            for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
                cargo clean --release -p "$p"
            done
            cargo build --release --locked --offline -p rllm-runtime --bin rllm-story-check' 9>&-
        code=0
        "${gpu[@]}" -v rllm-target:/target:ro -v "$manifest:/manifest:ro" -e RLLM_KV_FORMAT "${RLLM_IMAGE:-rllm-build:cuda13.0}" \
            /target/release/rllm-story-check /ckpt /manifest /out/cases.json /out "${extra:-100}" 9>&- 2>&1 \
            | tee "$out/rllm.log" || code=$?
        kv_ran "$out/rllm.log"
        if [[ -n $before && -f $before && -f $out/story-0.txt ]]; then
            if cmp "$before" "$out/story-0.txt"; then echo "seed 0 wrote the text of $before again"
            else echo "seed 0 wrote another text than $before"; fi
        fi
        exit "$code"
        ;;
    vllm)
        # The flags of r6.sh: the formats of the service, no cached prefixes.
        "${gpu[@]}" --shm-size 8g -e SEEDS="${extra:-100}" -e VLLM_USE_RUST_FRONTEND=0 \
            -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -v "${RLLM_VLLM_CACHE:-$HOME/rllm/cache-vllm}:/root/.cache" \
            --entrypoint bash vllm/vllm-openai:qwen4 -ec '
            vllm serve /ckpt --host 127.0.0.1 --port 8082 --served-model-name qwen4-35b-a3b \
                --trust-remote-code --gpu-memory-utilization 0.98 --max-model-len 262144 --max-num-seqs 4 \
                --limit-mm-per-prompt "{\"image\":1,\"video\":0}" --no-enable-prefix-caching \
                --enable-prompt-tokens-details --disable-flashinfer-autotune --kv-cache-dtype nvfp4 \
                --attention-config.indexer_kv_dtype fp8 --reasoning-parser qwen4 --tool-call-parser qwen4 \
                --enable-auto-tool-choice &
            server=$!
            for _ in {1..240}; do
                kill -0 "$server"
                if python3 -c "import urllib.request; urllib.request.urlopen(\"http://127.0.0.1:8082/health\",timeout=2)" 2>/dev/null; then
                    python3 -B /ref/story_check.py vllm /out --seeds "$SEEDS"
                    exit 0
                fi
                sleep 2
            done
            exit 1' 9>&- 2>&1 | tee "$out/vllm.log"
        ;;
esac
