#!/usr/bin/env bash
# The long soak: one server for 24 or 72 hours under the
# load of ref/long_soak.py, judged by ref/long_soak_report.py (its rules are written there).
#
#   long-soak.sh start <GPU UUID> [--hours N] [--dry] [--images]
#   long-soak.sh resume DIR     after this script itself died: same server, same samples, same end
#   long-soak.sh stop DIR       ends the load early; the script that runs then judges it as PARTIAL
#   long-soak.sh status DIR     what is alive, and the verdict up to now
#   long-soak.sh report DIR     the verdict, from the files alone
#
# Start it so that it outlives the shell:
#   setsid nohup bash tools/target/long-soak.sh start GPU-... --hours 24 > soak24.log 2>&1 &
#
# The server lives on when this script dies, so nothing may stop its container with the session that
# started it. It stops no other LLM either: with one on a card it refuses to start. TERM means `stop`.
#
# Four things run, each on its own: the container of the server (no --rm and no restart policy: a
# server that ends is a finding), the sampler, the load, and this script, which starts the load
# again when it dies (at most 20 times) and stops the server at the end. When this script dies,
# the other three go on; `resume` takes them over, and starts what is gone except the server.
#
#   --hours N               default 24. --dry: 10 minutes unless --hours, pauses 20 times shorter,
#                           small prompts; the whole path, not evidence
#   --images                the picture case: only with a server that reads pictures
#   RLLM_SERVER_FLAGS       more flags of the server, in one string (--mtp when there is one)
#   RLLM_BINARY_IN_IMAGE    path of rllm-server inside RLLM_IMAGE (a runtime image): nothing is built
#                           or copied. Without it the binary of this tree is built, and a copy in
#                           the result directory runs, so that a later build cannot change it
#   RLLM_SOAK_CASES         a directory with soak.json; without it the cases are made in the
#                           reference image
#   RLLM_PEER_CARD          the second card to sample; default the other card of the machine
#   RLLM_SOAK_SEED, RLLM_RESULTS, RLLM_IMAGE, RLLM_REF_IMAGE, RLLM_CKPT, RLLM_MANIFEST_DIR, RLLM_PORT,
#   RLLM_LOAD_TIMEOUT, RLLM_NO_BUILD   as in soak.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
RLLM_SRC=$(cd "$here/../.." && pwd)
export RLLM_SRC PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
# The server here has the default name: an RLLM_MODEL of the environment belongs to another server.
unset RLLM_MODEL
ref=$here/ref
usage() { sed -n '5,9p' "$0" >&2; exit 2; }
# Whether the process named in FILE is alive and is long_soak.py: a pid may be used again.
alive() {
    local pid
    pid=$(cat "$1" 2> /dev/null) || return 1
    [[ $pid =~ ^[0-9]+$ ]] && tr '\0' ' ' < "/proc/$pid/cmdline" 2> /dev/null | grep -q long_soak.py
}
load_dir() {
    out=$(cd "${1:?a result directory}" && pwd)
    [[ -f $out/run.env ]] || { echo "no run.env in $out: not a directory of long-soak.sh" >&2; exit 2; }
    # name, card, peer, url, session: written by start.
    # shellcheck source=/dev/null
    . "$out/run.env"
    export RLLM_SESSION=$session
}
judge() { python3 -B "$ref/long_soak_report.py" "$out"; }

mode=${1:-}
[[ -n $mode ]] || usage
shift
case $mode in
    stop)
        load_dir "${1:-}"
        python3 -B "$ref/long_soak.py" stop "$out"
        exit 0 ;;
    report)
        load_dir "${1:-}"
        judge
        exit ;;
    status)
        load_dir "${1:-}"
        echo "server $name: $(docker inspect -f '{{.State.Status}}, started {{.State.StartedAt}}' "$name" 2>&1 || true)"
        for one in run sampler; do
            if alive "$out/$one.pid"; then echo "$one: alive, pid $(cat "$out/$one.pid")"; else echo "$one: not running"; fi
        done
        du -sh "$out" | sed 's/\t.*/ used by the results/'
        judge || true
        exit 0 ;;
    start | resume) ;;
    *) usage ;;
esac

missed=()
stopping=''
# Bash runs a trap only between commands: every wait below is on a background process.
trap 'stopping=1; [[ -n ${out:-} ]] && touch "$out/stop-request"' TERM INT
trap '' HUP

start_sampler() {
    # A session of its own: it lives on when this script is killed with its group.
    setsid python3 -B "$ref/long_soak.py" sample "$out" --container "$name" --main "$card" --peer "$peer" --url "$url" \
        >> "$out/sampler.log" 2>&1 < /dev/null 9>&- &
    for _ in {1..50}; do
        if alive "$out/sampler.pid"; then return 0; fi
        sleep .1
    done
    echo "the sampler did not start: $(tail -n 3 "$out/sampler.log")" >&2
    return 1
}
take_lock() {
    exec 9>"$HOME/rllm/regress.lock"
    flock -n 9 || { echo 'Another regression or benchmark is running' >&2; exit 1; }
}

if [[ $mode == start ]]; then
    card=${1:?expected GPU UUID}
    shift
    hours='' dry='' run_args=()
    while (($#)); do
        case $1 in
            --hours) hours=${2:?--hours N}; shift 2 ;;
            --dry) dry=1; run_args+=(--dry); shift ;;
            --images) run_args+=(--images); shift ;;
            *) usage ;;
        esac
    done
    hours=${hours:-${dry:+0.1667}}
    hours=${hours:-24}
    [[ $hours =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "--hours '$hours' is no number" >&2; exit 2; }
    results=${RLLM_RESULTS:-$HOME/rllm}
    ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
    manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
    image=${RLLM_IMAGE:-rllm-build:cuda13.0}
    port=${RLLM_PORT:-18082}
    url=http://127.0.0.1:$port
    read -ra flags <<< "${RLLM_SERVER_FLAGS:-}"
    peer=${RLLM_PEER_CARD:-$(nvidia-smi --query-gpu=uuid --format=csv,noheader | grep -vxF "$card" | sed -n 1p || true)}
    mkdir -p "$results" "$HOME/rllm"
    take_lock
    busy=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader 9>&-)
    [[ -z $busy ]] || { echo "a card is in use, nothing was started: $busy" >&2; exit 1; }
    if (exec 3<> "/dev/tcp/127.0.0.1/$port") 2> /dev/null; then echo "port $port is in use" >&2; exit 1; fi
    session=rllm-long-$(date -u +%Y%m%dT%H%M%SZ)
    export RLLM_SESSION=$session
    out=$(mktemp -d "$results/long-soak.XXXXXXXX")
    name=rllm-${out##*/}
    echo "Long soak results: $out"
    printf '%s=%q\n' name "$name" card "$card" peer "$peer" url "$url" session "$session" > "$out/run.env"
    free=$(df -Pm "$out" | awk 'NR==2 {print $4}')
    echo "disk: $free MiB free, about 60 MiB a day are written"
    ((free > 2048)) || { echo 'less than 2 GiB of disk is free' >&2; exit 1; }

    cases=${RLLM_SOAK_CASES:-}
    if [[ -z $cases ]]; then
        cases=$out/cases
        docker run --rm --init --pull=never --network none -e RLLM_SIZE="${dry:+dry}" -v "$ckpt:/ckpt:ro" \
            -v "$here/ref:/ref:ro" -v "$RLLM_SRC/tools/capture/samples:/samples:ro" -v "$out:/out" \
            "${RLLM_REF_IMAGE:-rllm-ref:5.27.1}" \
            python3 /ref/soak.py prompts /out/cases --sample /samples/req-write-turn1.json 9>&-
    fi
    [[ -f $cases/soak.json ]] || { echo "no soak.json in $cases" >&2; exit 1; }
    mount=()
    if [[ -n ${RLLM_BINARY_IN_IMAGE:-} ]]; then
        binary=$RLLM_BINARY_IN_IMAGE
        sha=$(docker run --rm --pull=never --entrypoint sha256sum "$image" "$binary" 9>&- | cut -d' ' -f1)
    else
        if [[ -z ${RLLM_NO_BUILD:-} ]]; then
            bash "$here/run.sh" cpu cargo build --release --locked --offline -p rllm-server 9>&-
        fi
        mkdir "$out/bin"
        docker run --rm --pull=never --user "$(id -u):$(id -g)" -v rllm-target:/target:ro -v "$out/bin:/out" "$image" \
            cp /target/release/rllm-server /out/rllm-server 9>&-
        sha=$(sha256sum "$out/bin/rllm-server" | cut -d' ' -f1)
        binary=/soak-bin/rllm-server
        mount=(-v "$out/bin:/soak-bin:ro")
    fi
    flags=(--listen "127.0.0.1:$port" --gpu "$card" "${flags[@]}")
    python3 -c 'import json, sys
print(json.dumps(dict(image=sys.argv[1], image_id=sys.argv[2], sha256=sys.argv[3], flags=sys.argv[4:])))' \
        "$image" "$(docker image inspect -f '{{.Id}}' "$image" 9>&-)" "$sha" "${flags[@]}" > "$out/ran.json"
    echo "server: $(cat "$out/ran.json")"
    started=$SECONDS
    # Until the load begins, an error here must not leave a server on the cards.
    trap 'docker rm -f "$name" > /dev/null 2>&1 9>&- || true; touch "$out/finish"' EXIT
    docker run -d --init --pull=never --name "$name" --label "rllm.soak=$name" --network host --gpus all \
        --log-opt max-size=200m --log-opt max-file=3 "${mount[@]}" -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" \
        --entrypoint "$binary" "$image" /ckpt /manifest "${flags[@]}" 9>&- > /dev/null
    until python3 -c "import urllib.request; urllib.request.urlopen('$url/health', timeout=2)" 2> /dev/null 9>&-; do
        if [[ $(docker inspect -f '{{.State.Running}}' "$name" 9>&-) != true || -n $stopping ]] ||
            ((SECONDS - started > ${RLLM_LOAD_TIMEOUT:-900})); then
            docker logs --tail 40 "$name" >&2 9>&- || true
            docker rm -f "$name" > /dev/null 9>&- || true
            echo 'the server did not get ready' >&2
            exit 1
        fi
        sleep 2 9>&-
    done
    echo "ready after $((SECONDS - started)) s"
    # RssAnon of the loaded server: rule 9 counts from here.
    init=$(docker inspect -f '{{.State.Pid}}' "$name" 9>&-)
    pid=$(pgrep -P "$init" | sed -n 1p || true)
    kib=$(sed -n 's/^RssAnon:[^0-9]*\([0-9]*\).*/\1/p' "/proc/${pid:-$init}/status")
    echo "$((kib / 1024))" > "$out/anon-loaded.txt"
    start_sampler
    printf '%s\n' --cases "$cases" --hours "$hours" --url "$url" --container "$name" --seed "${RLLM_SOAK_SEED:-0}" \
        --text-root "$RLLM_SRC" "${run_args[@]}" > "$out/run.args"
else
    load_dir "${1:-}"
    [[ -s $out/run.args ]] || { echo "the run of $out never started" >&2; exit 2; }
    [[ ! -e $out/finish ]] || { echo "the run of $out has ended: long-soak.sh report $out" >&2; exit 2; }
    take_lock
    echo "RESUMED by hand at $(date -u +%FT%TZ): $out"
    echo "server $name: $(docker inspect -f '{{.State.Status}}, started {{.State.StartedAt}}' "$name" 2>&1 9>&- || true)"
    if alive "$out/sampler.pid"; then echo 'the sampler is still alive'; else
        echo 'the sampler was gone and is started again'
        start_sampler
    fi
fi

# ---- the load, started again when it dies
trap - EXIT
mapfile -t run_args < "$out/run.args"
code=''
for ((try = 0; try <= 20; try++)); do
    if ((try == 0)) && alive "$out/run.pid"; then
        echo "the load is still alive, pid $(cat "$out/run.pid"): waiting for its end"
        while alive "$out/run.pid"; do sleep 2 9>&-; done
        # Its exit code went to a script that is gone. Another start says whether it had ended.
    fi
    touch "$out/load.log"
    said=$(wc -l < "$out/load.log")
    setsid python3 -B "$ref/long_soak.py" run "$out" "${run_args[@]}" >> "$out/load.log" 2>&1 < /dev/null 9>&- &
    load=$!
    echo "$load" > "$out/run.pid"
    # Show its lines here too.
    tail -n +$((said + 1)) -F --pid="$load" "$out/load.log" 2> /dev/null 9>&- &
    shown=$!
    # A trap ends `wait` early: wait again until the process is gone, and keep its own code.
    while :; do
        wait "$load" && code=0 || code=$?
        kill -0 "$load" 2> /dev/null || break
    done
    # Not a bare `wait`: the sampler is a child of this script too, and lives on.
    wait "$shown" 2> /dev/null || true
    # 0: at its end, or stopped. 7: the server is gone. Anything else: it died.
    if [[ $code == 0 || $code == 7 ]]; then break; fi
    echo "THE LOAD PROCESS DIED (exit code $code): started again, try $((try + 1))"
    sleep 2 9>&-
done
if [[ $code == 7 ]]; then missed+=('the server was gone before the end'); fi
if [[ $code != 0 && $code != 7 ]]; then missed+=("the load died $try times, the last time with $code"); fi

# ---- the end of the server
python3 -c "import urllib.request, sys
sys.stdout.write(urllib.request.urlopen('$url/metrics', timeout=10).read().decode())" > "$out/metrics-end.txt" 2> /dev/null 9>&- || true
ending=$SECONDS
docker stop -t 90 "$name" > /dev/null 2>&1 9>&- || true
ended=$(docker inspect -f '{{.State.ExitCode}} {{.State.OOMKilled}}' "$name" 2> /dev/null 9>&- || echo 'unknown unknown')
echo "the server ended with ${ended% *} (OOMKilled ${ended#* }) after $((SECONDS - ending)) s"
if [[ $ended != '0 false' ]]; then missed+=("the end of the server: exit code and OOMKilled are $ended"); fi
docker logs "$name" > "$out/server.log" 2>&1 9>&- || true
if grep -E 'panicked|failed, prompt|does not end' "$out/server.log"; then missed+=('errors in server.log'); fi
# The sampler takes a last sample of the kernel log and of Docker, and ends.
touch "$out/finish"
for _ in {1..300}; do alive "$out/sampler.pid" || break; sleep .2 9>&-; done
if alive "$out/sampler.pid"; then kill "$(cat "$out/sampler.pid")" || true; missed+=('the sampler did not end'); fi
# Of a sampler that was killed.
smi=$(cat "$out/gpu.pid" 2> /dev/null || echo none)
if grep -qa nvidia-smi "/proc/$smi/cmdline" 2> /dev/null; then kill "$smi" || true; fi
docker rm "$name" > /dev/null 2>&1 9>&- || true
for _ in {1..10}; do
    busy=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader 9>&-) || busy=unknown
    [[ -n $busy ]] || break
    sleep 1 9>&-
done
if [[ -n $busy ]]; then missed+=("processes left on the cards: $busy"); fi

status=0
judge > "$out/report.log" 2>&1 || status=$?
cat "$out/report.log"
du -sh "$out" | sed 's/\t.*/ used by the results/'
if ((${#missed[@]})); then
    printf 'MISSED %s\n' "${missed[@]}"
    exit 1
fi
exit "$status"
