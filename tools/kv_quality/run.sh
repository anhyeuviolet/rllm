#!/usr/bin/env bash
# The questions of make.py put to vLLM with its KV in BF16, FP8 and NVFP4 (4 bits), one server after another, and to rllm as it
# serves. Everything else is the same for the three: checkpoint, image, flags, no MTP, the index of QSA in FP8. So what
# differs between them is the format of K and V, and the kernels that vLLM has for each.
#
#   setsid nohup bash run.sh DIR --arm rllm-fp8 > ~/rllm/logs/kv-quality.log 2>&1 < /dev/null &
#   bash run.sh DIR --arm rllm-fp4 --rllm-only      asks rllm and nothing else; no server is stopped or started
#   bash run.sh DIR --arm rllm-fp8 [--rllm-only] --check
#
# --arm names the answers of rllm: rllm-<KV format>, and -<more> behind it for a second time (rllm-fp8-again). The container
# tiny-rllm has to run that format, by its flags and by what the server said when it got ready; else nothing is asked. With
# --rllm-only and answers of rllm-fp8 in DIR/out the report of the arm against them comes at the end.
#
#   RLLM_PORT            the port of rllm, default 8082
#   RLLM_MODEL           the name it serves, default qwen4-35b-a3b
#   RLLM_KEY_ENV_FILE    a file with its key as NINFER_KEY=..., default ~/rllm/service/up-key.env, where rllm-service.sh up writes it
#   RLLM_VLLM_CACHE      the cache that vLLM keeps between runs, default ~/rllm/cache-vllm
#   KV_QUALITY_TIMEOUT   seconds for one arm, default 2700, and 14400 with --rllm-only, for 50 contexts [estimated]
#
# DIR has ask.py and cases.json; answers go to DIR/out. rllm is asked first, on port 8082 while it serves; then `docker stop`
# stops the service, which gets 90 s to end its requests, and `docker start` starts the same container again at the end, however
# this ends (but for KILL). The arm fp8-again repeats FP8 without thinking: what differs there is the noise that NVFP4 against FP8 stands in.
# The pool of BF16 holds about half the tokens of FP8, so all arms have --max-model-len 180000: the longest prompt here is under
# 170,000. About an hour. This is vLLM's NVFP4 with vLLM's kernels: a yardstick for a 4-bit format of rllm, not a test of one.
set -u
stop() { echo "STOPPED before anything was touched: $*"; exit 2; }
dir=$(cd "${1:?DIR}" && pwd) || exit 2
shift
ours='' only='' check=''
while (($#)); do
    case $1 in
        --arm) ours=${2:-}; shift; (($#)) && shift ;;
        --rllm-only) only=1; shift ;;
        --check) check=1; shift ;;
        *) stop "unknown argument $1" ;;
    esac
done
[[ $ours =~ ^rllm-(bf16|fp8|fp4b|fp4)(-[a-z0-9]+)?$ ]] || stop "--arm is rllm-<KV format>, such as rllm-fp4, not '$ours'"
format=${BASH_REMATCH[1]}
port=${RLLM_PORT:-8082}
limit=${KV_QUALITY_TIMEOUT:-$([[ -n $only ]] && echo 14400 || echo 2700)}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
vllm_image=vllm/vllm-openai:qwen4
client_image=rllm-ref:5.27.1
keys=${RLLM_KEY_ENV_FILE:-$HOME/rllm/service/up-key.env}

[[ -f $dir/ask.py && -f $dir/cases.json && -f $keys ]] || stop "a file is missing: $dir/ask.py, $dir/cases.json or $keys (RLLM_KEY_ENV_FILE)"
docker image inspect "$client_image" > /dev/null 2>&1 || stop "no $client_image"
if [[ -z $only ]]; then
    docker image inspect "$vllm_image" > /dev/null 2>&1 || stop "no $vllm_image"
    [[ -d $ckpt ]] || stop "no $ckpt"
    card=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | sed -n 's/^\(GPU-[^,]*\), .*RTX PRO 5000.*/\1/p')
    [[ $card == GPU-* ]] || stop 'no RTX PRO 5000'
fi
was=$(docker inspect -f '{{.Id}} {{.Image}}' tiny-rllm 2> /dev/null) || stop 'no container tiny-rllm'
# What answers on the port has to be that container, and in the format that the arm is named after. The last of two equal
# flags counts, as in the server. The log has a line for every start of the container: the last one is of the server of now.
[[ $(docker inspect -f '{{.State.Running}}' tiny-rllm) == true ]] || stop 'the container tiny-rllm does not run'
mapfile -t flags < <(docker inspect -f '{{range .Config.Cmd}}{{println .}}{{end}}' tiny-rllm)
flagged=fp8 listens=''
for i in "${!flags[@]}"; do
    case ${flags[i]} in
        --kv-format) flagged=${flags[i + 1]:-} ;;
        --listen) listens=${flags[i + 1]:-} ;;
    esac
done
ready=$(docker logs tiny-rllm 2>&1 | grep '^ready on .*, keys and values in ' | tail -n 1)
said=${ready##*, keys and values in }
[[ ${listens##*:} == "$port" ]] || stop "tiny-rllm listens on '$listens', not on port $port"
if [[ -z $said && " ${flags[*]} " == *' --kv-format '* ]]; then
    echo "NOTE the log of tiny-rllm no longer has its line ready on: the format is that of its flag"
    said=$flagged
fi
[[ -n $said ]] || stop 'tiny-rllm did not say in which KV format it got ready, and no flag names one'
[[ $said == "$flagged" ]] || stop "tiny-rllm says '$said', and its flags '$flagged'"
[[ $said == "$format" ]] || stop "tiny-rllm serves $said: its answers are not those of $ours"
echo "RLLM serves $said on port $port: arm $ours"
if docker ps -aq -f name='^kv-quality-' | grep -q .; then stop 'a container kv-quality-* is there already'; fi
mkdir -p "$dir/out"
if [[ -n $check ]]; then echo CHECK_OK; exit 0; fi

client() {  # client NETWORK PORT ARM MODEL more...: asks; 0 when every request was answered
    local net=$1 at=$2 arm=$3 model=$4
    shift 4
    docker run --rm --init --pull=never --name kv-quality-client --network "$net" "${key[@]}" --user "$(id -u):$(id -g)" -v "$dir:/q:ro" -v "$dir/out:/out" "$client_image" \
        timeout "$limit" python3 -B /q/ask.py run /q/cases.json "/out/$arm.json" --url "http://127.0.0.1:$at" --arm "$arm" --model "$model" "$@"
}
back() {
    trap - EXIT TERM INT HUP
    docker rm -f kv-quality-client kv-quality-vllm > /dev/null 2>&1
    docker start tiny-rllm > /dev/null && echo 'the service is started; it needs a while until it is ready'
    [[ $(docker inspect -f '{{.Id}} {{.Image}}' tiny-rllm) == "$was" ]] && echo 'the container of the service is the same as before'
    date -u '+RUN_DONE %FT%TZ'
}
trap 'exit 143' TERM INT HUP

date -u '+RUN_START %FT%TZ'
key=(--env-file "$keys")
rc=0
client host "$port" "$ours" "${RLLM_MODEL:-qwen4-35b-a3b}" --plain --parallel 2 || { rc=1; echo 'rllm: not every request was answered'; }
key=()
if [[ -n $only ]]; then
    # Another server may have come in its place while it was asked.
    [[ $(docker inspect -f '{{.Id}} {{.Image}}' tiny-rllm) == "$was" ]] || { echo "the container changed while it was asked: $ours.json is worth nothing"; exit 1; }
    if [[ $ours != rllm-fp8 && -s $dir/out/rllm-fp8.json && -s $dir/out/$ours.json ]]; then
        docker run --rm --network none -v "$dir:/q:ro" "$client_image" python3 -B /q/ask.py report /q/out/rllm-fp8.json "/q/out/$ours.json" > "$dir/out/report-$ours.md" || rc=1
        cat "$dir/out/report-$ours.md"
    fi
    date -u '+RUN_DONE %FT%TZ'
    exit "$rc"
fi
trap back EXIT
date -u '+SERVICE_STOPS %T'
docker stop -t 90 tiny-rllm > /dev/null || { echo 'the service was not stopped'; exit 1; }

serve() {  # serve DTYPE: until /health is 200, at most 900 s
    local i
    docker run -d --init --pull=never --network none --name kv-quality-vllm --gpus "device=$card" --shm-size 8g -v "$ckpt:/ckpt:ro" -v "${RLLM_VLLM_CACHE:-$HOME/rllm/cache-vllm}:/root/.cache" \
        -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e VLLM_USE_RUST_FRONTEND=0 -e HF_HUB_OFFLINE=1 --entrypoint vllm "$vllm_image" \
        serve /ckpt --host 127.0.0.1 --port 8082 --served-model-name qwen4-35b-a3b --trust-remote-code --gpu-memory-utilization 0.98 --max-model-len 180000 \
        --max-num-seqs 4 --limit-mm-per-prompt '{"image":1,"video":0}' --enable-prefix-caching --enable-prompt-tokens-details --disable-flashinfer-autotune \
        --kv-cache-dtype "$1" --attention-config.indexer_kv_dtype fp8 --reasoning-parser qwen4 --override-generation-config '{"min_p": 0.05}' > /dev/null || return 1
    for ((i = 0; i < 180; i++)); do
        [[ $(docker inspect -f '{{.State.Running}}' kv-quality-vllm 2> /dev/null) == true ]] || { echo "the server with $1 ended"; return 1; }
        docker exec kv-quality-vllm python3 -c 'import urllib.request as u; u.urlopen("http://127.0.0.1:8082/health", timeout=4)' 2> /dev/null && return 0
        sleep 5
    done
    return 1
}
arm() {  # arm NAME DTYPE more...
    local name=$1 dtype=$2 rc=0
    shift 2
    date -u "+ARM $name %T"
    if serve "$dtype"; then
        docker logs kv-quality-vllm 2>&1 | grep -aoE 'GPU KV cache size: [0-9,]+ tokens' | tail -1
        client container:kv-quality-vllm 8082 "$name" qwen4-35b-a3b "$@" || rc=1
    else
        rc=1
    fi
    docker logs kv-quality-vllm > "$dir/out/$name.server.log" 2>&1
    docker rm -f kv-quality-vllm > /dev/null
    if [[ $rc != 0 ]]; then
        echo "arm $name: rc 1"
        grep -aE 'Error|error:' "$dir/out/$name.server.log" | tail -3 | cut -c1-300
    fi
    return "$rc"
}
# Whether vLLM finds a context again for the next question; without that the long ones would be read some sixty times each.
arm trial-bf16 bfloat16 --only 16k --no-think --no-cuts || echo 'BF16 will be tried again below'
arm trial fp8 --only 16k --no-think --no-cuts || exit 1
docker run --rm --network none -v "$dir:/q:ro" "$client_image" python3 -B -c '
import json, sys
rows = [r for r in json.load(open("/q/out/trial.json"))["rows"] if r["way"] == "greedy"]
share = sum(r["cached"] for r in rows) / sum(r["prompt"] for r in rows)
print(f"found again: {share:.0%} of the prompt tokens")
sys.exit(share < 0.5)' || { echo 'the prefix cache does not carry these questions: nothing more is run'; exit 1; }
arm fp8 fp8
arm nvfp4 nvfp4
arm fp8-again fp8 --no-think
arm bf16 bfloat16
have=()
for name in nvfp4 fp8-again bf16 "$ours"; do if [[ -s $dir/out/$name.json ]]; then have+=("/q/out/$name.json"); fi; done
docker run --rm --network none -v "$dir:/q:ro" "$client_image" python3 -B /q/ask.py report /q/out/fp8.json "${have[@]}" | tee "$dir/out/report-fp8.md"
if [[ -s $dir/out/bf16.json ]]; then
    docker run --rm --network none -v "$dir:/q:ro" "$client_image" python3 -B /q/ask.py report /q/out/bf16.json /q/out/fp8.json /q/out/nvfp4.json > "$dir/out/report-bf16.md"
fi
