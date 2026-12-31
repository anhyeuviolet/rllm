#!/usr/bin/env bash
# rllm against vLLM as it serves: MTP on, prefixes reused.
# r6.sh keeps its own way (vLLM without prefixes); this is its sibling for the real configuration.
#
#   versus.sh <GPU UUID>
#
# One session, the servers one after another in the order of RLLM_ORDER, each started new. Every
# server and its client share a network of their own without a way out; the client is ref/versus.py in
# the reference image for all of them. The report, its rule for noise and the exit codes are
# written in ref/versus.py: 0 both criteria OK, 1 a loss, 4 not decided, 5 dry. Beside the report: the log of
# each server after its stop (N-engine-pass.log.server) and the /metrics of each rllm pass before it
# (metrics-rllm-pass.txt, missing when it could not be fetched).
#
#   RLLM_ORDER              default "rllm vllm vllm rllm". With the nightly image as a third:
#                           "rllm vllm nightly nightly vllm rllm". Each engine twice, or nothing can win.
#                           `arrival` is rllm with --read-order arrival, for the case `waiting`. `other` is the rllm of the
#                           image RLLM_OTHER_IMAGE (rllm-service.sh build), with the same flags: two versions side by side.
#                           Each rllm gets its --read-order written out, so that ran-*.json says what ran: `rllm` the default
#                           of this tree, `other` short, the default before `between`, which an older image does not know. To
#                           run both with one order, put it into RLLM_SERVER_FLAGS: then nothing is added to either.
#                           An older binary run as `rllm` (RLLM_IMAGE, RLLM_BINARY_IN_IMAGE) may not know the default of this
#                           tree and end at once: it needs --read-order short in RLLM_SERVER_FLAGS
#   RLLM_SERVER_FLAGS       more flags of rllm-server, in one string (--mtp when there is one)
#   RLLM_VLLM_FLAGS         more flags of both vLLM, in one string
#   RLLM_VLLM_IMAGE, RLLM_NIGHTLY_IMAGE   default vllm/vllm-openai:qwen4, and the nightly named below
#   RLLM_NIGHTLY_CACHE      the cache of the nightly, default ~/rllm/cache-nightly
#   RLLM_VLLM_CACHE         the cache of the other vLLM, default ~/rllm/cache-vllm
#   RLLM_VLLM_RUST_FRONTEND VLLM_USE_RUST_FRONTEND of vLLM, default 0 as in r6.sh
#   RLLM_AGENT_SEEDS        answers of each request of a coding agent, default 3
#   RLLM_AGENT_ROUNDS       rounds of coding agents at once in a pass, default 2; RLLM_AGENT_SESSIONS how many, default 1,2,4
#   RLLM_GREEDY=1           every answer at temperature 0, to compare the shares of right drafts
#   RLLM_ONLY               only these cases, with commas (then no criterion can be OK)
#   RLLM_BINARY_IN_IMAGE    path of rllm-server in RLLM_IMAGE; without it the one of this tree is built
#   RLLM_SIZE=dry           small cases, one round: the whole path, not evidence
#   RLLM_NO_BUILD, RLLM_RESULTS, RLLM_IMAGE, RLLM_REF_IMAGE, RLLM_CKPT, RLLM_MANIFEST_DIR, RLLM_LOAD_TIMEOUT
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
RLLM_SRC=$(cd "$here/../.." && pwd)
export RLLM_SRC PYTHONDONTWRITEBYTECODE=1
card=${1:?expected GPU UUID}
read -ra order <<< "${RLLM_ORDER:-rllm vllm vllm rllm}"
for engine in "${order[@]}"; do
    case $engine in rllm | arrival | other | vllm | nightly) ;; *) echo "unknown engine in RLLM_ORDER: $engine" >&2; exit 2 ;; esac
done
# The report is rllm against vllm; the nightly stands beside them. Without one of the two it has nothing to divide by.
for engine in rllm vllm; do
    [[ " ${order[*]} " == *" $engine "* ]] || { echo "RLLM_ORDER needs $engine, also in a dry run: ${order[*]}" >&2; exit 2; }
done
case ${RLLM_SIZE:-} in '' | dry) ;; *) echo 'RLLM_SIZE is dry or nothing' >&2; exit 2 ;; esac
# Rows without a session cannot be judged together.
export RLLM_SESSION=${RLLM_SESSION:-rllm-versus-$(date -u +%Y%m%dT%H%M%SZ)}
results=${RLLM_RESULTS:-$HOME/rllm}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
ref_image=${RLLM_REF_IMAGE:-rllm-ref:5.27.1}
vllm_image=${RLLM_VLLM_IMAGE:-vllm/vllm-openai:qwen4}
nightly_image=${RLLM_NIGHTLY_IMAGE:-vllm/vllm-openai:nightly-82b5942db880fba1fd35c972430a595aee493556}
nightly_cache=${RLLM_NIGHTLY_CACHE:-$HOME/rllm/cache-nightly}
load_timeout=${RLLM_LOAD_TIMEOUT:-900}
read -ra rllm_more <<< "${RLLM_SERVER_FLAGS:-}"
# A server that was built here has no answers for the self-check beside it: it needs a
# flag of its own in RLLM_SERVER_FLAGS to check, and says here that it does not. A flag is a word of
# its own, with its value after it or after `=`.
self_check=
for flag in "${rllm_more[@]}"; do
    case $flag in --self-check | --self-check=* | --write-self-check | --write-self-check=* | --no-self-check) self_check=1 ;; esac
done
if [[ -z $self_check ]]; then rllm_more+=(--no-self-check); fi
own_order=
for flag in "${rllm_more[@]}"; do
    case $flag in --read-order | --read-order=*) own_order=1 ;; esac
done
read -ra vllm_more <<< "${RLLM_VLLM_FLAGS:-}"
# vLLM as it was tuned for these two cards on 2026-12-22. Host, port, model name and
# --trust-remote-code are those of r6.sh.
vllm_flags=(serve /ckpt --host 127.0.0.1 --port 8082 --served-model-name qwen4-35b-a3b --trust-remote-code
    --max-model-len 262144 --max-num-seqs 4 --gpu-memory-utilization 0.98 --enable-prefix-caching
    --enable-prompt-tokens-details --disable-flashinfer-autotune --kv-cache-dtype nvfp4
    --attention-config.indexer_kv_dtype fp8
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
    --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice
    --override-generation-config '{"min_p": 0.05}' --limit-mm-per-prompt '{"image":1,"video":0}' "${vllm_more[@]}")
rllm_flags=(--listen 127.0.0.1:8082 --gpu "$card" "${rllm_more[@]}")
# The last --read-order counts.
arrival_flags=("${rllm_flags[@]}" --read-order arrival)
other_flags=("${rllm_flags[@]}")
if [[ -z $own_order ]]; then
    rllm_flags+=(--read-order between)
    other_flags+=(--read-order short)
fi
ours() { [[ $1 == rllm || $1 == arrival || $1 == other ]]; }
other_image=${RLLM_OTHER_IMAGE:-}
if [[ " ${order[*]} " == *' other '* && -z $other_image ]]; then echo 'RLLM_ORDER has other: say its image in RLLM_OTHER_IMAGE' >&2; exit 2; fi
# rllm-service.sh puts the program there; that of this tree, or of RLLM_IMAGE, is $binary.
binary_of() { if [[ $1 == other ]]; then echo /opt/rllm/rllm-server; else echo "$binary"; fi; }

mkdir -p "$results" "$HOME/rllm"
out=$(mktemp -d "$results/versus.XXXXXXXX")
echo "Versus results: $out"
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another regression or benchmark is running' >&2; exit 1; }
# Both cards: rllm takes the second one too.
on_cards() { nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader 9>&-; }
busy=$(on_cards)
[[ -z $busy ]] || { echo "a card is in use: $busy" >&2; exit 1; }
label=(--label "rllm.session=$RLLM_SESSION")
image_of() { case $1 in rllm | arrival) echo "$image" ;; other) echo "$other_image" ;; vllm) echo "$vllm_image" ;; nightly) echo "$nightly_image" ;; esac; }
# A missing image stops the session here, not after an hour.
for engine in "${order[@]}"; do
    docker image inspect "$(image_of "$engine")" > /dev/null 2>&1 9>&- || { echo "no image $(image_of "$engine") for $engine" >&2; exit 1; }
done

server='' sampler=''
finish() {
    local status=$?
    trap - EXIT
    trap '' TERM INT HUP
    if [[ -n $sampler ]]; then kill "$sampler" 2> /dev/null || true; fi
    if [[ -n $server ]]; then docker rm -f "$server" > /dev/null 2>&1 9>&- || true; fi
    exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP

docker run --rm --init --pull=never --network none "${label[@]}" -e RLLM_SIZE -e RLLM_AGENT_SEEDS -e RLLM_AGENT_ROUNDS -e RLLM_AGENT_SESSIONS -v "$ckpt:/ckpt:ro" -v "$here/ref:/ref:ro" \
    -v "$RLLM_SRC:/src:ro" -v "$out:/out" "$ref_image" \
    python3 -B /ref/versus.py prompts /out --src /src --sample /src/tools/capture/samples/req-write-turn1.json 9>&-
sha256sum "$out/cases.json"
if [[ -n ${RLLM_BINARY_IN_IMAGE:-} ]]; then
    binary=$RLLM_BINARY_IN_IMAGE
else
    binary=/target/release/rllm-server
    if [[ -z ${RLLM_NO_BUILD:-} ]]; then
        bash "$here/run.sh" cpu cargo build --release --locked --offline -p rllm-server 9>&-
    fi
fi
sha_of() {
    docker run --rm --pull=never --network none "${label[@]}" -v rllm-target:/target:ro --entrypoint sha256sum "$(image_of "$1")" "$(binary_of "$1")" 9>&- | cut -d' ' -f1
}
sha=$(sha_of rllm)
if [[ " ${order[*]} " == *' other '* ]]; then sha_other=$(sha_of other); fi

# What ran, into every row: image, its id, the flags, the binary.
ran() {
    local engine=$1 name
    name=$(image_of "$engine")
    shift
    python3 -c 'import json, sys
print(json.dumps(dict(engine=sys.argv[1], image=sys.argv[2], image_id=sys.argv[3], sha256=sys.argv[4] or None, flags=sys.argv[5:])))' \
        "$engine" "$name" "$(docker image inspect -f '{{.Id}}' "$name" 9>&-)" "$(if [[ $engine == other ]]; then echo "$sha_other"; elif ours "$engine"; then echo "$sha"; fi)" "$@"
}
ran rllm "${rllm_flags[@]}" > "$out/ran-rllm.json"
ran vllm "${vllm_flags[@]}" > "$out/ran-vllm.json"
if [[ " ${order[*]} " == *' arrival '* ]]; then ran arrival "${arrival_flags[@]}" > "$out/ran-arrival.json"; fi
if [[ " ${order[*]} " == *' other '* ]]; then ran other "${other_flags[@]}" > "$out/ran-other.json"; fi
if [[ " ${order[*]} " == *' nightly '* ]]; then ran nightly "${vllm_flags[@]}" > "$out/ran-nightly.json"; fi

nvidia-smi --query-gpu=timestamp,uuid,memory.used,temperature.gpu,clocks.sm,power.draw --format=csv,noheader,nounits -l 1 \
    > "$out/gpu.csv" 2> "$out/gpu.err" 9>&- &
sampler=$!

declare -A passes=()
logs=()
for i in "${!order[@]}"; do
    engine=${order[i]}
    passes[$engine]=$((${passes[$engine]:-0} + 1))
    number=${passes[$engine]}
    log=$out/$((i + 1))-$engine-$number.log
    mkdir -p "$out/answers/$engine-$number"
    echo
    echo "### $((i + 1)) of ${#order[@]}: $engine, pass $number, $(date -u +%T)"
    started=$SECONDS
    server=$RLLM_SESSION-$i
    base=(docker run -d --init --pull=never --name "$server" --network none "${label[@]}" -v "$ckpt:/ckpt:ro")
    if ours "$engine"; then
        flags=("${rllm_flags[@]}")
        if [[ $engine == arrival ]]; then flags=("${arrival_flags[@]}"); fi
        if [[ $engine == other ]]; then flags=("${other_flags[@]}"); fi
        "${base[@]}" --gpus all -v rllm-target:/target:ro -v "$manifest:/manifest:ro" --entrypoint "$(binary_of "$engine")" "$(image_of "$engine")" \
            /ckpt /manifest "${flags[@]}" 9>&- > /dev/null
    else
        cache=${RLLM_VLLM_CACHE:-$HOME/rllm/cache-vllm}
        if [[ $engine == nightly ]]; then cache=$nightly_cache; fi
        "${base[@]}" --gpus "device=$card" --shm-size 8g -v "$cache:/root/.cache" \
            -e VLLM_USE_RUST_FRONTEND="${RLLM_VLLM_RUST_FRONTEND:-0}" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            --entrypoint vllm "$(image_of "$engine")" "${vllm_flags[@]}" 9>&- > /dev/null
    fi
    # The client waits for /health itself. When the server ends, it cannot answer any more, and the
    # client ends with an error; the log of the server is kept in every case.
    status=0
    docker run --rm --init --pull=never --network "container:$server" "${label[@]}" -e RLLM_SESSION -e RLLM_GREEDY -v "$here/ref:/ref:ro" \
        -v "$out:/out" "$ref_image" python3 -B /ref/versus.py http /out/cases.json --engine "$engine" --pass "$number" \
        --ran "/out/ran-$engine.json" --answers "/out/answers/$engine-$number" --wait "$load_timeout" \
        ${RLLM_ONLY:+--only "$RLLM_ONLY"} 9>&- > "$log" 2>&1 &
    client=$!
    while kill -0 "$client" 2> /dev/null; do
        if [[ $(docker inspect -f '{{.State.Running}}' "$server" 2> /dev/null 9>&-) != true ]]; then
            echo "the server of $engine ended" >&2
            kill "$client" 2> /dev/null || true
            break
        fi
        sleep 2 9>&-
    done
    wait "$client" || status=$?
    # The counters of rllm-server as the pass left them, before the stop resets them with the process. The
    # fetch runs in a short container on the network of the server (the reference image has python3), and
    # a miss is no failure of the pass: the file is then not there.
    if ours "$engine"; then
        docker run --rm --init --pull=never --network "container:$server" "${label[@]}" "$ref_image" python3 -B -c \
            'import sys, urllib.request as u; sys.stdout.buffer.write(u.urlopen("http://127.0.0.1:8082/metrics", timeout=10).read())' \
            > "$out/metrics-$engine-$number.txt" 2> /dev/null 9>&- || {
            rm -f "$out/metrics-$engine-$number.txt"
            echo "no /metrics of $engine pass $number" >&2
        }
    fi
    # The log is taken after the stop: what rllm-server prints as it stops (MTP graphs, MTP ROUNDS) is in it
    # only then. A server that ended by itself is stopped already, and its log is there all the same. The
    # report below reads the logs of the clients only.
    docker stop -t 90 "$server" > /dev/null 9>&- || true
    docker logs "$server" > "$log.server" 2>&1 9>&- || true
    docker rm -f "$server" > /dev/null 9>&- || true
    server=''
    grep -E '^VERSUS READY' "$log" || true
    echo "$(grep -c '^VS ' "$log" || true) rows in $((SECONDS - started)) s"
    if [[ $status != 0 ]]; then
        tail -n 5 "$log" >&2
        tail -n 20 "$log.server" >&2
        echo "MISSED $engine pass $number ended with $status" >&2
        exit 1
    fi
    for _ in {1..30}; do
        busy=$(on_cards)
        [[ -n $busy ]] || break
        sleep 1 9>&-
    done
    [[ -z $busy ]] || { echo "processes left on the cards: $busy" >&2; exit 1; }
    logs+=("$log")
done

status=0
python3 -B "$here/ref/versus.py" report "${logs[@]}" --json "$out/report.json" 9>&- > "$out/report.log" 2>&1 || status=$?
echo
cat "$out/report.log"
exit "$status"
