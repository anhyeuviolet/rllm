#!/usr/bin/env bash
# The questions of long_make.py, contexts of 300K, 600K and 1M tokens, put to vLLM and to rllm on the target, one server after the
# other on the same card, then the verdict of long_ask.py, whose rules stand at its head.
#
#   bash run-long.sh DIR COMMIT40 --check      looks at what it needs and touches nothing
#   setsid nohup bash run-long.sh DIR COMMIT40 [--each 10] [--only 300k,600k] [--hours 8] [--ways think] [--allow-rereads] \
#       > ~/rllm/logs/kv-quality-long.log 2>&1 < /dev/null &
#   setsid nohup bash run-long.sh DIR COMMIT40 --edits [the same] > ~/rllm/logs/kv-quality-long-edits.log 2>&1 < /dev/null &
#
# While a run lives, neither this script nor a tool in its DIR may be overwritten in place, also not for a run of the other set: bash reads
# on from the middle of the new file, and every step starts the tools anew. Use another DIR, or cp to another name beside it and mv;
# after mv the steps that are still to come use the new tools.
#
# DIR has ask.py, long_ask.py, long_make.py, qwen_tokens.py and set/, made by `long_make.py make set --each 40`; the answers go to
# DIR/out. Of set/ it needs index.json and the first N contexts of each length. Always the index of all 40, also for ten: with the same
# index a later run can ask for more contexts and keep the answers it has. With --edits it is DIR/set-edits, made by
# `long_make.py make set-edits --edits --each 40`, and DIR/out-edits: neither set touches the answers or the trials of the other.
# COMMIT40 is the commit that the image tiny-rllm:<its first 12 digits> was built of; it has to know --context 1048576.
#
#   --each N         the first N contexts of each length, default 10
#   --from M         leaves out those before M: --from 11 --each 20 asks 11 to 20. For a verdict on contexts that nobody has seen the answers
#                    of, use another DIR too: the report reads all answers in DIR/out
#   --only LENGTHS   some lengths only: a trial of the way, and never a verdict that HOLDS
#   --hours H        for all of it from the moment the service stops, default 8. It ends between two contexts
#   --ways W         think (the default, which is judged), and service or greedy behind it: long_ask.py says what they cost
#   --edits          the set of edits, and the verdict on it
#   --allow-rereads  goes on with a server that does not find a context again. Each question then reads it all: see `long_ask.py estimate`
#
#   RLLM_LONG_KV     the KV format of rllm, default fp4b: fp8 does not fit at 1M
#   VLLM_LONG_KV     that of vLLM, default nvfp4. Both formats are in the names of the two arms
#   RLLM_LONG_FLAGS  more flags for rllm, behind those below: the last of two equal ones counts
#   RLLM_CKPT, RLLM_MANIFEST_DIR, RLLM_VLLM_CACHE   as in tools/image_quality/run.sh
#   RLLM_SERVICE_SWITCH            a bash script that stops and starts the service, default service.sh beside this one: see there
#   LONG_START_TIMEOUT             seconds for a server to get ready, default 1800
#
# What it does. (1) rllm starts and gets a short request and a few on one context of 1M, and stops. (2) The same with vLLM. A server
# that does not start with this context, or answers with nothing or with its thoughts, ends it here, some 20 minutes in. (3) The forecast
# from both trials: hours, and how many contexts fit in --hours; vLLM gets its share of them. (4) vLLM, which still runs, is asked.
# (5) rllm is asked the contexts that vLLM was asked. (6) The verdict. A server that is gone is started once more. A request without an
# answer does not keep the other server from being asked, and the same command asks it again.
#
# Started again after it was cut, or with requests left, it goes on: answers are kept line by line, trials too, and a server with nothing
# left is not started. When the hours were up, the same command asks vLLM only for what it has begun, and rllm for the rest; another
# --each or --hours asks for more contexts. Answers of another set, image or flags in its folder stop it before anything is touched.
#
# Port 8082 is DOWN meanwhile. `service.sh stop` sets the restart policy of the service to `no` and stops its container, which is not
# removed; `service.sh start`, or `docker start` where that fails, starts the same one at the end, with the policy it had. TERM,
# HUP and INT end it within seconds. A second process brings the service back when this one is killed with KILL;
# not when KILL goes to the whole process group, which has the second one in it: then `service.sh start`.
#
# A REBOOT OF THE HOST in the middle: nothing brings the service back by itself, for its restart policy is `no` until this script ends.
# Whoever restarts the machine has to call `service.sh start`; DIR/out/down.* (or out-edits) then says which container ran, and with which policy.
#
# It takes ~/rllm/regress.lock, as every other script does that needs the cards: one of them at a time on this machine.
#
# The last line is   LONG RUN <HOLDS|WORSE|OPEN|ERROR|REFUSED|INCOMPLETE> ... service=<up|DOWN|OTHER>   where `up` is the very container that
# ran before, by its id and image, running and healthy; OTHER is something else on port 8082. The exit code is 0 for HOLDS with
# service=up only, 2 when nothing was touched, 1 for all else.
set -u
stop() { echo "STOPPED before anything was touched: $*"; exit 2; }
dir=$(cd "${1:?DIR}" && pwd) || exit 2
full=${2:?the commit, 40 digits}
shift 2
each=10 since='' only='' hours=8 ways=think rereads='' check='' set=set out=out
while (($#)); do
    case $1 in
        --each) each=${2:-}; shift ;;
        --from) since=${2:-}; shift ;;
        --only) only=${2:-}; shift ;;
        --hours) hours=${2:-}; shift ;;
        --ways) ways=${2:-}; shift ;;
        --allow-rereads) rereads=1 ;;
        --edits) set=set-edits out=out-edits ;;
        --check) check=1 ;;
        *) stop "unknown argument $1" ;;
    esac
    shift
done
[[ $full =~ ^[0-9a-f]{40}$ ]] || stop "the commit has 40 digits, not '$full'"
[[ $each =~ ^[1-9][0-9]?$ ]] || stop "--each is a number, not '$each'"
[[ -z $since || ($since =~ ^[1-9][0-9]?$ && $since -le $each) ]] || stop "--from is a number up to --each, not '$since'"
[[ -z $only || $only =~ ^[0-9]+k(,[0-9]+k)*$ ]] || stop "--only is like 300k,600k, not '$only'"
[[ $hours =~ ^[0-9]+(\.[0-9]+)?$ ]] || stop "--hours is a number, not '$hours'"
[[ $ways =~ ^think(,(service|greedy)){0,2}$ ]] || stop "--ways begins with think, not '$ways'"
ours=${RLLM_LONG_KV:-fp4b} theirs=${VLLM_LONG_KV:-nvfp4}
[[ $ours =~ ^(bf16|fp8|fp4|fp4b)$ && $theirs =~ ^(bfloat16|fp8|nvfp4)$ ]] || stop "KV formats $ours and $theirs"
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
rllm_image=tiny-rllm:${full:0:12}
vllm_image=vllm/vllm-openai:qwen4
client_image=rllm-ref:5.27.1
service=tiny-rllm
switch=${RLLM_SERVICE_SWITCH:-$(dirname "${BASH_SOURCE[0]}")/service.sh}
out=$dir/$out
context=1048576
rllm_arm=rllm-$ours vllm_arm=vllm-$theirs
read -ra more <<< "${RLLM_LONG_FLAGS:-}"
rllm_flags=(--context "$context" --kv-format "$ours" --max-tokens 8192 --prefix-cache-gib 13 --mtp --kv-pages 4110 --min-capacity "$context" --workspace-mib 512 --drain 30 --no-vision --no-self-check "${more[@]}")
vllm_flags=(--trust-remote-code --gpu-memory-utilization 0.98 --max-model-len "$context" --max-num-seqs 1 --limit-mm-per-prompt '{"image":1,"video":0}' --enable-prefix-caching
    --enable-prompt-tokens-details --disable-flashinfer-autotune --kv-cache-dtype "$theirs" --attention-config.indexer_kv_dtype fp8 --reasoning-parser qwen4 --override-generation-config '{"min_p": 0.05}')

for f in ask.py long_ask.py long_make.py qwen_tokens.py "$set/index.json"; do [[ -f $dir/$f ]] || stop "no $dir/$f"; done
[[ -d $ckpt && -d $manifest && -f $switch ]] || stop "no $ckpt, $manifest or $switch"
[[ $(docker image inspect -f '{{index .Config.Labels "rllm.commit"}} {{index .Config.Labels "rllm.dirty"}}' "$rllm_image" 2> /dev/null) == "$full 0" ]] || stop "$rllm_image is not of $full, clean"
docker image inspect "$vllm_image" "$client_image" > /dev/null 2>&1 || stop "no $vllm_image or $client_image"
# A tag can be moved to another image; answers of two images are never mixed.
vllm_id=$(docker image inspect -f '{{.Id}}' "$vllm_image" 2> /dev/null) rllm_id=$(docker image inspect -f '{{.Id}}' "$rllm_image" 2> /dev/null)
[[ $vllm_id == sha256:* && $rllm_id == sha256:* ]] || stop "docker does not say the ids of $vllm_image and $rllm_image"
card=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | sed -n 's/^\(GPU-[^,]*\), .*RTX PRO 5000.*/\1/p')
[[ $card == GPU-* ]] || stop 'no RTX PRO 5000'
mkdir -p "$out" "$HOME/rllm"
exec 9> "$HOME/rllm/regress.lock" || stop "cannot open $HOME/rllm/regress.lock"
flock -n 9 || stop 'regress.lock is held: another run, a regression or a benchmark has the cards'
container() { docker inspect -f '{{.Id}} {{.Image}}' "$service" 2> /dev/null; }
runs() { [[ $(docker inspect -f '{{.State.Running}}' "$1" 2> /dev/null) == true ]]; }
# `on-failure:5` as docker update takes it, or the bare name.
policy_now() { docker inspect -f '{{.HostConfig.RestartPolicy.Name}}:{{.HostConfig.RestartPolicy.MaximumRetryCount}}' "$service" 2> /dev/null | sed -E '/^on-failure:[1-9]/!s/:.*//; s/^$/no/'; }
was=$(container) || stop "no container $service to put back"
# In either folder: the run that was cut may have been of the other set.
cut=$(ls "$dir"/out{,-edits}/down.* 2> /dev/null | head -n 1)
runs "$service" || stop "$service does not run: whoever stopped it is not done${cut:+, or the machine restarted in the middle of a run: $cut says what ran, and bash $switch start starts it}"
policy=$(policy_now)
[[ -n $policy ]] || stop "docker does not say the restart policy of $service"
# Of a run that KILL or a restart cut; the service is back since.
[[ -z $cut ]] || rm -f "$dir"/out{,-edits}/down.*
if docker ps -aq -f name='^kv-long-' | grep -q .; then stop 'a container kv-long-* is there already'; fi
exec 8> "$out/watch.log" || stop "cannot write to $out"

tool() {  # tool ARGUMENTS OF long_ask.py: without a server
    docker run --rm --pull=never --network none --user "$(id -u):$(id -g)" -v "$dir:/q:ro" -v "$out:/out" "$client_image" python3 -B /q/long_ask.py "$@"
}
choice=(--each "$each" --ways "$ways")
[[ -z $only ]] || choice+=(--only "$only")
[[ -z $since ]] || choice+=(--from "$since")
again=()
[[ -z $rereads ]] || again=(--allow-rereads)
v=(--arm "$vllm_arm" --note "$vllm_image ${vllm_id:7:12} $ckpt ${vllm_flags[*]}")
r=(--arm "$rllm_arm" --note "$rllm_image ${rllm_id:7:12} $ckpt $manifest ${rllm_flags[*]}")
wanted="each=$each only=$only hours=$hours ways=$ways rereads=$rereads${since:+ from=$since}"
# The set, and whether the answers that are there are of these settings, images and flags.
said=$(tool left "/q/$set" "/out/$vllm_arm.jsonl" "${choice[@]}" "${v[@]}" 2>&1) || [[ $said == *'LEFT '* ]] || stop "$(tail -n 1 <<< "$said")"
said=$(tool left "/q/$set" "/out/$rllm_arm.jsonl" "${choice[@]}" "${r[@]}" 2>&1) || [[ $said == *'LEFT '* ]] || stop "$(tail -n 1 <<< "$said")"
echo "service container ${was:0:12}, restart policy $policy, card $card; $vllm_arm and $rllm_arm of ${full:0:12}; $wanted, $dir/$set"
if [[ -n $check ]]; then echo CHECK_OK; exit 0; fi

# ------------------------------------------------------------------------------------------------------------------- the service
healthy() { [[ $(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8082/health) == 200 ]]; }
state() {  # up: the container of before runs and is healthy. OTHER: something else is on the port. DOWN: nothing is
    if ! healthy; then echo DOWN; elif runs "$service" && [[ $(container) == "$was" ]]; then echo up; else echo OTHER; fi
}
restore() {  # the service as it was; its output may go nowhere, so nothing here depends on a file that can be written
    local i n said
    docker rm -f kv-long-client kv-long-rllm kv-long-vllm > /dev/null 2>&1
    for i in 1 2 3; do
        said=$(bash "$switch" start 2>&1)
        printf '%s\n' "$said" | tail -n 3
        # It says nothing of when the server is ready: the container may still be loading.
        for ((n = 0; n < ${LONG_BACK_TRIES:-120}; n++)); do
            [[ $(state) == DOWN ]] || break 2
            runs "$service" || break
            sleep 5
        done
        echo "$switch start did not bring the service back, try $i: docker start"
        docker start "$service" > /dev/null 2>&1
        for ((n = 0; n < ${LONG_BACK_TRIES:-120}; n++)); do
            [[ $(state) == DOWN ]] || break 2
            runs "$service" || break
            sleep 5
        done
    done
    if [[ $(container) == "$was" && $(policy_now) != "$policy" ]]; then docker update --restart="$policy" "$service" > /dev/null 2>&1; fi
    [[ $(policy_now) == "$policy" ]] || echo "the restart policy of $service is $(policy_now), and was $policy"
}
verdict='INCOMPLETE: it ended before the report' down='' watcher='' code=1
back() {
    trap '' TERM INT HUP
    trap - EXIT
    local now
    if [[ -n $down ]]; then
        restore
        rm -f "$down"
        kill "$watcher" 2> /dev/null
    fi
    now=$(state)
    [[ $now == up || $now == DOWN ]] || echo "port 8082 is not served by the container of before ($was) but by $(container)"
    date -u '+RUN_DONE %FT%TZ'
    if [[ $verdict == HOLDS* ]]; then code=0; fi
    if [[ $now != up ]]; then code=1; fi
    echo "LONG RUN $verdict service=$now"
    exit "$code"
}
trap back EXIT
trap 'exit 143' TERM INT HUP
date -u '+RUN_START %FT%TZ'

# A command that may take long: bash runs a trap only between two commands, but at once out of `wait`.
# A trap that runs meanwhile writes where the call of `waited` writes: so `quiet` goes behind it, and never > /dev/null on the whole.
waited() { "$@" 8>&- 9>&- & wait "$!"; }
quiet() { "$@" > /dev/null 2>&1; }
fail() { verdict="INCOMPLETE: $*"; exit 1; }
take_down() {  # the service stops; once
    [[ -z $down ]] || return 0
    local note="$was policy=$policy"
    down=$out/down.$$
    # Without this note a KILL would leave the service stopped, and nobody would know with which policy it ran.
    if ! printf '%s\n' "$note" 2> /dev/null > "$down" || [[ $(cat "$down" 2> /dev/null) != "$note" ]]; then
        rm -f "$down"
        down=''
        code=2
        verdict="INCOMPLETE: nothing was touched, for $out cannot be written to"
        exit 2
    fi
    # It holds the lock until then, so that nobody starts another run in between. A stop that outlives this script may still wait for
    # the requests of the service, and would stop it after it was found well: the watcher waits for the end of it first.
    (trap - EXIT TERM; trap '' HUP INT; while kill -0 $$ 2> /dev/null; do sleep "${LONG_WATCH:-10}" 9>&-; done; flock "$out/stop.lock" true; if [[ -e $down ]]; then restore; rm -f "$down"; fi) >&8 2>&1 &
    watcher=$!
    date -u '+SERVICE_STOPS %T'
    began=$SECONDS
    # Not `waited`: until its requests are done the service still runs, and cut in the middle of the stop it could be neither.
    # In a session of its own, for a signal to the whole group must not cut it either: the start would then meet a container that is
    # on its way down. Into a file, for the reader of a pipe would be cut.
    setsid -w flock "$out/stop.lock" bash "$switch" stop > "$out/stop.log" 2>&1
    tail -n 2 "$out/stop.log"
    # Both: one late answer of /health does not make a stopped service.
    if healthy || runs "$service"; then fail 'the service was not stopped'; fi
}
rest() { awk -v h="$hours" -v gone=$((SECONDS - began)) 'BEGIN {printf "%d", h * 3600 - gone}'; }

# ------------------------------------------------------------------------------------------------------------------- the servers
base=(docker run -d --init --pull=never --network none -v "$ckpt:/ckpt:ro")
start_rllm() {
    "${base[@]}" --name kv-long-rllm --gpus all --memory 54g --memory-swap 54g --cap-drop ALL --security-opt no-new-privileges:true -v "$manifest:/manifest:ro" -v tiny-rllm-cache:/cache -e RLLM_KEY_FILE= \
        "$rllm_image" /ckpt /manifest --listen 127.0.0.1:8082 --model qwen4-35b-a3b --gpu "$card" "${rllm_flags[@]}" > /dev/null
}
start_vllm() {
    "${base[@]}" --name kv-long-vllm --gpus "device=$card" --shm-size 8g -v "${RLLM_VLLM_CACHE:-$HOME/rllm/cache-vllm}:/root/.cache" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e VLLM_USE_RUST_FRONTEND=0 -e HF_HUB_OFFLINE=1 \
        --entrypoint vllm "$vllm_image" serve /ckpt --host 127.0.0.1 --port 8082 --served-model-name qwen4-35b-a3b "${vllm_flags[@]}" > /dev/null
}
up() {  # up SERVER: starts it and waits until it is ready
    local i
    date -u "+START $1 %T"
    "start_$1" || { echo "$1 does not start"; return 1; }
    for ((i = 0; i < ${LONG_START_TIMEOUT:-1800} / 5; i++)); do
        runs "kv-long-$1" || break
        if docker logs "kv-long-$1" 2>&1 | grep -q 'PARKED code='; then break; fi
        if waited quiet docker run --rm --pull=never --network "container:kv-long-$1" "$client_image" python3 -B -c \
            'import urllib.request as u; u.urlopen("http://127.0.0.1:8082/health", timeout=4)'; then
            date -u "+READY $1 %T"
            docker logs "kv-long-$1" 2>&1 | grep -aoE 'GPU KV cache size: [0-9,]+ tokens|^ready on .*' | tail -n 1
            return 0
        fi
        waited sleep 5
    done
    echo "$1 is not ready"
    off "$1" 1
    return 1
}
off() {  # off SERVER [RC]: takes it down; with an RC other than 0 the last errors of its log
    waited quiet docker stop -t 90 "kv-long-$1"
    docker logs "kv-long-$1" >> "$out/$1.server.log" 2>&1
    docker rm -f "kv-long-$1" > /dev/null 2>&1
    if ((${2:-0} != 0)); then grep -aE 'Error|error:|PARKED|refused' "$out/$1.server.log" | tail -n 3 | cut -c1-300; fi
}
client() {  # client SERVER ARGUMENTS OF long_ask.py
    local server=$1
    shift
    waited docker run --rm --init --pull=never --name kv-long-client --network "container:kv-long-$server" --user "$(id -u):$(id -g)" -v "$dir:/q:ro" -v "$out:/out" "$client_image" \
        python3 -B /q/long_ask.py "$@"
}
url=(--url http://127.0.0.1:8082 --model qwen4-35b-a3b)
trialed() {  # trialed ARM NAME-AND-NOTE...: whether this server, as it is, was tried on this set
    local arm=$1
    shift
    waited tool trial "/q/$set" "/out/trial-$arm.json" "${choice[@]}" "${again[@]}" "$@"
}
try_it() {  # try_it SERVER ARM NAME-AND-NOTE...: the trial of a server that runs. One that fails ends the run
    local server=$1 arm=$2 rc=0
    shift 2
    date -u "+TRIAL $arm %T"
    client "$server" trial "/q/$set" "/out/trial-$arm.json" "${url[@]}" "${choice[@]}" "${again[@]}" "$@" || rc=$?
    ((rc != 0)) || return 0
    off "$server" "$rc"
    ((rc != 4)) || fail "$arm does not find a context again: every question would read it"
    fail "the trial of $arm failed"
}
question() {  # question SERVER ARM SECONDS ARGUMENTS OF run...: starts it, asks, takes it down; once more when it is gone. Sets rc
    local server=$1 arm=$2 until=$((SECONDS + $3)) turn
    shift 3
    for turn in 1 2; do
        if ! runs "kv-long-$server"; then up "$server" || fail "$arm does not get ready"; fi
        date -u "+ARM $arm %T"
        rc=0
        client "$server" run "/q/$set" "/out/$arm.jsonl" "${url[@]}" "${choice[@]}" "${again[@]}" --budget "$((until > SECONDS ? until - SECONDS : 1))" --trial "/out/trial-$arm.json" "$@" || rc=$?
        off "$server" "$rc"
        echo "arm $arm: rc $rc"
        ((rc == 3)) || return 0
        echo "$arm is gone$([[ $turn == 1 ]] && echo ': it is started once more')"
    done
}

# ------------------------------------------------------------------------------------------------------------------- the run
scope=()
[[ $(cat "$out/$vllm_arm.asked" 2> /dev/null) != "$wanted" ]] || scope=(--begun)
left_v() { waited tool left "/q/$set" "/out/$vllm_arm.jsonl" "${choice[@]}" "${v[@]}" "${scope[@]}"; }
left_r() { waited tool left "/q/$set" "/out/$rllm_arm.jsonl" "${choice[@]}" "${r[@]}" --same-as "/out/$vllm_arm.jsonl"; }
rc=0
if ! left_v; then
    take_down
    if ! trialed "$rllm_arm" "${r[@]}"; then
        up rllm || fail "$rllm_arm does not get ready"
        try_it rllm "$rllm_arm" "${r[@]}"
        off rllm
    fi
    up vllm || fail "$vllm_arm does not get ready"
    trialed "$vllm_arm" "${v[@]}" || try_it vllm "$vllm_arm" "${v[@]}"
    guess=$(tool forecast "/q/$set" "/out/$vllm_arm.jsonl" "/out/trial-$vllm_arm.json" "/out/$rllm_arm.jsonl" "/out/trial-$rllm_arm.json" "${choice[@]}" --hours "$(awk -v s="$(rest)" 'BEGIN {printf "%.2f", (s > 0 ? s / 3600 : 0)}')" 2>&1)
    fits=$?
    printf '%s\n' "$guess"
    share=$(sed -n 's/^FORECAST .* budget=\([0-9]*\)$/\1/p' <<< "$guess")
    if [[ $fits != 0 || -z $share ]]; then off vllm; fail "not one context fits in the hours that are left"; fi
    question vllm "$vllm_arm" "$share" "${v[@]}" "${scope[@]}"
    case $rc in
        0 | 5 | 6) echo "$wanted" > "$out/$vllm_arm.asked"; scope=(--begun) ;;
        1 | 3) ;;
        *) fail "$vllm_arm ended with $rc" ;;
    esac
fi
# Whatever became of vLLM: rllm is asked the contexts that it was asked, answered or not.
if ! left_r; then
    take_down
    (($(rest) > 60)) || fail 'the hours are up: the same command goes on'
    if ! trialed "$rllm_arm" "${r[@]}"; then
        up rllm || fail "$rllm_arm does not get ready"
        try_it rllm "$rllm_arm" "${r[@]}"
    fi
    question rllm "$rllm_arm" "$(rest)" "${r[@]}" --same-as "/out/$vllm_arm.jsonl"
    case $rc in 0 | 1 | 3 | 5 | 6) ;; *) fail "$rllm_arm ended with $rc" ;; esac
fi
left_v || fail "$vllm_arm has requests without an answer: the same command asks them again"
left_r || fail "$rllm_arm has requests without an answer: the same command asks them again"
said=$(tool report "/q/$set" "/out/$vllm_arm.jsonl" "/out/$rllm_arm.jsonl" 2>&1)
printf '%s\n' "$said" | tee "$out/report-$rllm_arm.md"
verdict=$(printf '%s\n' "$said" | sed -n 's/^LONG VERDICT //p' | tail -n 1)
verdict=${verdict:-INCOMPLETE: the report has no verdict}
exit 0
