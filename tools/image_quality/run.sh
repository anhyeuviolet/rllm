#!/usr/bin/env bash
# quality.py on a machine with the card: rllm with images on, then vLLM with the flags of its service, on the same pictures, then the report.
#
#   setsid nohup bash run.sh DIR COMMIT40 > ~/rllm/logs/image-quality.log 2>&1 < /dev/null &
#   bash run.sh DIR COMMIT40 --check             looks at what it needs and stops nothing
#   ... run.sh DIR COMMIT40 --only small,chart   some kinds of pictures only, answers in DIR/out-only: a trial of the way
#
# DIR has quality.py and pictures/ (make.py); the answers go to DIR/out. COMMIT40 is the commit tiny-rllm:local has to be of.
# Port 8082 is DOWN meanwhile: `docker stop` gives the container of the service 90 s to end its requests and stops it, without
# removing or changing it, and `docker start` starts the same one again at the end, however this ends (but for KILL). Both servers
# here have names of their own, no network, no key; the client shares the network of the server.
#
#   RLLM_CKPT, RLLM_MANIFEST_DIR   the checkpoint and the manifest, default /mnt/models/qwen4-35b-a3b-fp8 and ~/rllm-manifest
#   RLLM_VLLM_CACHE                the cache that vLLM keeps between runs, default ~/rllm/cache-vllm
set -u
dir=$(cd "${1:?DIR}" && pwd) || exit 2
full=${2:?the commit, 40 digits}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
rllm_image=tiny-rllm:local
vllm_image=vllm/vllm-openai:qwen4
client_image=rllm-ref:5.27.1
service=tiny-rllm
stop() { echo "STOPPED before anything was touched: $*"; exit 2; }

[[ $(docker image inspect -f '{{index .Config.Labels "rllm.commit"}}' "$rllm_image" 2> /dev/null) == "$full" ]] || stop "$rllm_image is not of $full"
docker image inspect "$vllm_image" "$client_image" > /dev/null 2>&1 || stop "no $vllm_image or $client_image"
[[ -f $dir/quality.py && -f $dir/pictures/cases.json && -d $ckpt && -d $manifest ]] || stop 'a file or a directory is missing'
card=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | sed -n 's/^\(GPU-[^,]*\), .*RTX PRO 5000.*/\1/p')
[[ $card == GPU-* ]] || stop 'no RTX PRO 5000'
was=$(docker inspect -f '{{.Id}} {{.Image}}' "$service" 2> /dev/null) || stop "no container $service to put back"
if docker ps -aq -f name='^image-quality-' | grep -q .; then stop 'a container image-quality-* is there already'; fi
out=$dir/out only=()
if [[ ${3:-} == --only ]]; then out=$dir/out-only only=(--only "${4:?kinds}"); fi
mkdir -p "$out"
[[ -w $out ]] || stop "cannot write to $out"
echo "service container ${was:0:12}, card $card, $(grep -c '"id"' "$dir/pictures/cases.json") questions"
if [[ ${3:-} == --check ]]; then echo CHECK_OK; exit 0; fi

back() {
    trap - EXIT TERM INT HUP
    docker rm -f image-quality-rllm image-quality-vllm image-quality-client > /dev/null 2>&1
    docker start "$service" > /dev/null && echo 'the service is started; it needs a while until it is ready'
    [[ $(docker inspect -f '{{.Id}} {{.Image}}' "$service") == "$was" ]] && echo 'the container of the service is the same as before'
    date -u '+RUN_DONE %FT%TZ'
}
trap back EXIT
trap 'exit 143' TERM INT HUP
date -u '+RUN_START %FT%TZ'
docker stop -t 90 "$service" > /dev/null
curl -s -m 5 -o /dev/null http://127.0.0.1:8082/health && { echo 'port 8082 still answers: the service was not stopped'; exit 1; }

client() {  # client SERVER ENGINE: waits for the server and asks everything
    docker run --rm --init --pull=never --name image-quality-client --network "container:$1" --user "$(id -u):$(id -g)" -v "$dir:/q:ro" -v "$out:/out" "$client_image" \
        timeout 5400 python3 -B /q/quality.py ask /q/pictures "/out/$2.json" --url http://127.0.0.1:8082 --engine "$2" "${only[@]}"
}
ready() {  # ready SERVER: until /health is 200, at most 900 s
    local i
    for ((i = 0; i < 180; i++)); do
        [[ $(docker inspect -f '{{.State.Running}}' "$1" 2> /dev/null) == true ]] || { echo "$1 ended"; return 1; }
        if docker logs "$1" 2>&1 | grep -m1 'PARKED code='; then return 1; fi
        docker run --rm --pull=never --network "container:$1" "$client_image" python3 -B -c \
            'import urllib.request as u; u.urlopen("http://127.0.0.1:8082/health", timeout=4)' 2> /dev/null && return 0
        sleep 5
    done
    echo "$1 is not ready after 900 s"
    return 1
}
pass() {  # pass ENGINE: the server is started already. A request that failed is for the report to say, and stops nothing.
    local server=image-quality-$1 rc=0
    if ready "$server"; then date -u "+READY $1 %T"; client "$server" "$1" || rc=$?; else rc=1; fi
    docker stop -t 90 "$server" > /dev/null
    docker logs "$server" > "$out/$1.server.log" 2>&1
    docker rm -f "$server" > /dev/null
    echo "$1 rc=$rc"
    return "$rc"
}

base=(docker run -d --init --pull=never --network none -v "$ckpt:/ckpt:ro")
"${base[@]}" --name image-quality-rllm --gpus all --memory 48g --cap-drop ALL --security-opt no-new-privileges:true -v "$manifest:/manifest:ro" \
    -v tiny-rllm-cache:/cache -e RLLM_KEY_FILE= "$rllm_image" /ckpt /manifest --listen 127.0.0.1:8082 --model qwen4-35b-a3b --gpu "$card" \
    --prefix-cache-gib 7 --drain 30 --mtp --kv-pages 4110 --min-capacity 786432 --workspace-mib 512 > /dev/null || exit 1
pass rllm
# The flags that vLLM served with on this card, but for the address.
"${base[@]}" --name image-quality-vllm --gpus "device=$card" --shm-size 8g -v "${RLLM_VLLM_CACHE:-$HOME/rllm/cache-vllm}:/root/.cache" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e VLLM_USE_RUST_FRONTEND=0 -e HF_HUB_OFFLINE=1 \
    --entrypoint vllm "$vllm_image" serve /ckpt --host 127.0.0.1 --port 8082 --served-model-name qwen4-35b-a3b --trust-remote-code \
    --tensor-parallel-size 1 --gpu-memory-utilization 0.98 --max-model-len 262144 --max-num-seqs 4 --limit-mm-per-prompt '{"image":1,"video":0}' \
    --enable-prefix-caching --enable-prompt-tokens-details --disable-flashinfer-autotune --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' --reasoning-parser qwen4 \
    --tool-call-parser qwen4 --enable-auto-tool-choice --override-generation-config '{"min_p": 0.05}' > /dev/null || exit 1
pass vllm
docker run --rm --pull=never --network none -v "$dir:/q:ro" -v "$out:/out:ro" "$client_image" python3 -B /q/quality.py report /out/rllm.json /out/vllm.json
echo "REPORT_RC=$?"
