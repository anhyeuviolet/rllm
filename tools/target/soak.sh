#!/usr/bin/env bash
# The soak: the default server, the mixed load of
# ref/soak.py for hours, the samples of both cards and of the host, and the rules judged at the end.
#
#   soak.sh <GPU UUID>
#
# It needs the file of its session, RLLM_SESSION_FILE, whose line SESSION_START says since when a log
# belongs to it, and ends with exit code 2 before anything starts without one. By hand:
#
#   export RLLM_SESSION=soak-$(date -u +%Y%m%dT%H%M%SZ) RLLM_SESSION_FILE=$(mktemp)
#   echo "SESSION_START $(date -u +%FT%TZ)" > "$RLLM_SESSION_FILE"
#
# Before the server: both cards must be empty, the port free; the cases are built in the reference
# image (soak.py prompts). The server runs as server.sh runs it: in a container that sees every
# card, --gpu <GPU UUID>, no flag of the second card (it chooses one), the prefix store on, no key,
# on 127.0.0.1 only. Then, beside soak.py run, in the result directory:
#
#   gpu.csv      every second, both cards: timestamp (of nvidia-smi, local time), uuid, memory.used,
#                temperature.gpu, clocks.sm, power.draw, the reasons of lower clocks (one line a card)
#   peer.txt     every 100 ms, the peer card: timestamp (of nvidia-smi), memory.used
#   cards.txt    main=, peer= and utc_offset= (date +%z), the zone of those timestamps
#   host.txt     every second: time, pid of the server, its RssAnon and MemAvailable, MiB. Below
#                8 GiB of MemAvailable the server is stopped, the reason
#                goes to memavailable-stop.txt, and rule 6 misses (host rule a) or the run has no
#                conclusion (host rule b)
#   xid.txt      Xid lines of the kernel log at the start and at the end, if it can be read
#   anon-loaded.txt, server.log, soak.log, report.log
#
# After the load: /metrics, the server stops, both cards must be empty again, and soak.py report
# judges rules 1 to 10, rule 11 for a server that reads images, and rule 12 for a load with API forms. The exit code is that of the report, or 1 when this script missed
# something itself (a MISSED line at the end).
#
#   RLLM_RESULTS            where the result directory is made, default ~/rllm
#   RLLM_PEER_CARD          the peer card to check, sample and hold to the one the server chose;
#                           default RLLM_FRONT_PEER, or PEER_UUID
#   RLLM_EXPECT             two (default): the state of the front must be live; one: --single-gpu
#   RLLM_EXPECT_STATE       the state of rllm:front_state that soak.py expects, default live with
#                           two, off with one
#   RLLM_SERVER_FLAGS, RLLM_IMAGE, RLLM_REF_IMAGE, RLLM_CKPT, RLLM_MANIFEST_DIR, RLLM_PORT,
#   RLLM_LOAD_TIMEOUT, RLLM_NO_BUILD    as in server.sh; the --front-timeout-ms of
#                           RLLM_SERVER_FLAGS (default 1000) goes to soak.py report as well (rule 8)
#                           So does its --kv-format (default fp8), which the server has to name when
#                           it is ready: soak.py report --kv
#   RLLM_SIZE               dry: the cases made here are the small ones of a dry run (speed.py)
#   RLLM_SOAK_SECONDS       how long the mixed load runs, default 21600 (6 hours)
#   RLLM_SOAK_SCALE, RLLM_SOAK_SEED, RLLM_SOAK_WATCH_EVERY   soak.py run --scale, --seed,
#                           --watch-every; default 1, 0, 600
#   RLLM_SOAK_CASES         a directory with soak.json, speed.json and batch_speed.json made
#                           before; without it they are made in the reference image
#   RLLM_SOAK_R             required: r of rule 4, the share of the prompts that the second card
#                           failed or refused in an earlier run, (fell_back + refused) / N; 0 when none
#   RLLM_SOAK_HOST_RULE     required: a, the memory of the host is judged, or b, it is only reported.
#                           With a also required, so that they are fixed before the run:
#                           RLLM_SOAK_HOST_LIMIT_MIB (soak.py host-limit prints it for the flags of the
#                           server), RLLM_SOAK_HOST_FLAT_MIB, RLLM_SOAK_HOST_LEVEL_MIB and
#                           RLLM_SOAK_HOST_FOLLOW_SLOPE (128, 512 and 0.5 were used here)
#   RLLM_SOAK_VLLM          the R6 logs of vLLM of this session, space-separated, for the hard gate
#                           of rule 7; without them that part is not judged
#   RLLM_SOAK_MEMINFO       the file of MemAvailable, default /proc/meminfo (for a dry run)
#   RLLM_SOAK_MAIN_LIMIT_MIB   soak.py report --main-limit-mib: the ceiling of the main card, only by
#                           name; without it the one of soak.py (46592)
#   RLLM_SOAK_GATE_ELSEWHERE   soak.py report --gate-elsewhere: why the hard gate of rule 7 against vLLM
#                           is judged in another session; not with RLLM_SOAK_VLLM
#   RLLM_SOAK_WATCH_MTP     off: soak.py run --watch-mtp off, the bit watch without drafts
#   RLLM_SOAK_PICTURES      1: soak.py run --pictures, requests with pictures whose answers are known, beside the other
#                           streams (rule 11). Default nothing, but 1 in the service soak with RLLM_VISION=on
#   RLLM_SOAK_API_FORMS     1: soak.py run --api-forms, requests for JSON, forced calls, /v1/responses, logprobs, penalties and
#                           the like, beside the other streams (rule 12). Default nothing, but 1 in the service soak unless
#                           RLLM_SERVER_FLAGS has --no-constrain or --no-extras. 0 for an image from before them
#
# The service: RLLM_SOAK_SERVICE=1. The server is then the container
# tiny-rllm that `rllm-service.sh up` makes from the image (RLLM_RUNTIME_IMAGE, default
# tiny-rllm:local) as it serves: its self-check, its flags (RLLM_MTP, passed on untouched: the MTP
# layer by default), both cards (RLLM_EXPECT=one: --one-card), --drain of the service, on 127.0.0.1
# only, and a key that up makes up in ~/rllm/service/up-key.env. RLLM_KEY_ENV_FILE and NINFER_KEY are
# never read. The key goes from that file to the Python that sends requests, in its environment as
# NINFER_KEY, and to no command line, log or result file. RLLM_SERVER_FLAGS goes to the service as
# rllm-service.sh takes it (after its own flags); --no-self-check, --gpu, --listen and --single-gpu
# there are refused. Nothing is built. It refuses to start when a container tiny-rllm exists, also
# a stopped one, and it takes down only the container that carries its own session (RLLM_SESSION,
# required). Besides what it does otherwise:
#   - regress.lock goes to rllm-service.sh for its up, which takes it itself, and comes back after:
#     taken by another in between, the run ends
#   - server.log follows `docker logs -f tiny-rllm` from the start of the container; the server pid
#     is the one of rllm-server itself under the init and the entrypoint of the container
#     (/proc/PID/comm), its chain in server-pid.txt
#   - RLLM_SOAK_MTP_OFF_EVERY (default 8): soak.py run --mtp-off-every, one short prompt in eight
#     without drafts
#   - RLLM_SOAK_R6_NODRAFT (default 1 here, 0 or nothing otherwise): soak.py run --r6-nodraft, a second
#     pass of each R6 on the same cases with x-rllm-mtp: off (r6-start-nodraft.log, r6-end-nodraft.log),
#     31 requests more at each end. RLLM_SOAK_DECODE_NODRAFT_JUDGES (default 0): 1 passes
#     soak.py report --decode-nodraft-judges, the decode without drafts judges rule 7 instead of the
#     decode with drafts; it needs RLLM_SOAK_R6_NODRAFT=1
#   - RLLM_VISION=on, as rllm-service.sh takes it: the server reads images. soak.py report gets --images on: without the
#     line of the server about its encoder rule 5 misses, and rule 11 judges the pictures. RLLM_MEMORY goes to
#     rllm-service.sh as well
#   - container.txt: the image, the limit of memory and the arguments of the container that up made
#   - the stop is `rllm-service.sh down`, held to the same 20 s and exit code 0; a restart of the
#     container in the run is a miss; at the end the lines rllm:mtp_stall_*,
#     rllm:mtp_requests_off_total and rllm:requests_failed_total of /metrics, and the lines MTP STALL,
#     MTP STALLS and MTP SCALES of server.log
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
RLLM_SRC=$(cd "$here/../.." && pwd)
export RLLM_SRC
# No __pycache__ in the uploaded tree, from any Python that runs from it.
export PYTHONDONTWRITEBYTECODE=1
card=${1:?expected GPU UUID}
# The session file bounds the logs of vLLM of the hard gate of rule 7, and the session names the
# containers.
if [[ -z ${RLLM_SESSION_FILE:-} || ! -f $RLLM_SESSION_FILE ]]; then
    echo "soak.sh needs a session file: RLLM_SESSION_FILE='${RLLM_SESSION_FILE:-}' (the header says how to make one)" >&2
    exit 2
fi
service=${RLLM_SOAK_SERVICE:-}
case $service in
    '' | 1) ;;
    *) echo "RLLM_SOAK_SERVICE is 1 or nothing" >&2; exit 2 ;;
esac
peer=${RLLM_PEER_CARD:-${RLLM_FRONT_PEER:-${PEER_UUID:-}}}
expect=${RLLM_EXPECT:-two}
case $expect in
    two) state=${RLLM_EXPECT_STATE:-live} ;;
    # The service on one card does not see the second one at all.
    one) state=${RLLM_EXPECT_STATE:-${service:+absent}} state=${state:-off} ;;
    *) echo "RLLM_EXPECT is two or one" >&2; exit 2 ;;
esac
results=${RLLM_RESULTS:-$HOME/rllm}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
port=${RLLM_PORT:-18082}
url=http://127.0.0.1:$port
meminfo=${RLLM_SOAK_MEMINFO:-/proc/meminfo}
# Rule 6: the server is stopped below this much, MiB.
least_available=8192
read -ra flags <<< "${RLLM_SERVER_FLAGS:-}"
# Rule 8 holds the longest gap to the wait of the server for the front: the one of its flags, or
# its default (crates/rllm-server/src/front.rs).
front_timeout_ms=1000
for ((i = 0; i < ${#flags[@]}; i++)); do
    if [[ ${flags[i]} == --front-timeout-ms ]]; then front_timeout_ms=${flags[i + 1]:-}; fi
done
# The report judges R6 by the marks of the KV format that the server runs: the one of its flags, or fp8. What it says
# when it is ready is held to this.
asked=fp8
for ((i = 0; i < ${#flags[@]}; i++)); do
    if [[ ${flags[i]} == --kv-format ]]; then asked=${flags[i + 1]:-}; fi
done
[[ $asked =~ ^[a-z0-9]+$ ]] || { echo "--kv-format '$asked' of RLLM_SERVER_FLAGS: the name of a KV format" >&2; exit 2; }
[[ $front_timeout_ms =~ ^[1-9][0-9]*$ ]] || { echo "--front-timeout-ms '$front_timeout_ms' of RLLM_SERVER_FLAGS: a number of ms" >&2; exit 2; }
# The server here, the service too, has the default name: an RLLM_MODEL of the environment belongs to another server.
unset RLLM_MODEL
if [[ -n $service ]]; then
    # The service checks itself, takes its cards from RLLM_GPU and RLLM_PEER_GPU and listens where up says: a flag
    # that says otherwise would soak something that is not the service.
    for f in "${flags[@]}"; do
        case $f in
            --no-self-check | --gpu | --gpu=* | --listen | --listen=* | --single-gpu)
                echo "$f in RLLM_SERVER_FLAGS of the service soak: the service sets that itself" >&2
                exit 2 ;;
        esac
    done
    [[ -n ${RLLM_SESSION:-} ]] || { echo 'the service soak needs RLLM_SESSION: it takes down only the container of its session' >&2; exit 2; }
    # The key and the address are those that up makes: never one of the environment.
    unset RLLM_KEY_ENV_FILE RLLM_KEY_NAME NINFER_KEY
else
    # A server that was built here has no answers for the self-check beside it: it needs a
    # flag of its own in RLLM_SERVER_FLAGS to check, and says here that it does not.
    if [[ " ${flags[*]} " != *'self-check '* ]]; then flags+=(--no-self-check); fi
    flags+=(--gpu "$card")
    if [[ $expect == one ]]; then flags+=(--single-gpu); fi
fi
mtp_off_every=${RLLM_SOAK_MTP_OFF_EVERY:-${service:+8}}
[[ -z $mtp_off_every || $mtp_off_every =~ ^[0-9]+$ ]] || { echo "RLLM_SOAK_MTP_OFF_EVERY is a number" >&2; exit 2; }
watch_mtp=${RLLM_SOAK_WATCH_MTP:-}
[[ -z $watch_mtp || $watch_mtp == off ]] || { echo "RLLM_SOAK_WATCH_MTP is off or nothing" >&2; exit 2; }
run_more=()
if [[ -n $mtp_off_every && $mtp_off_every != 0 ]]; then run_more+=(--mtp-off-every "$mtp_off_every"); fi
if [[ -n $watch_mtp ]]; then run_more+=(--watch-mtp "$watch_mtp"); fi
# The second pass of each R6, without drafts: on by default in the service soak, where drafts are the default,
# and off otherwise. RLLM_SOAK_DECODE_NODRAFT_JUDGES=1 makes that decode the judge of rule 7 (default 0).
r6_nodraft=${RLLM_SOAK_R6_NODRAFT:-${service:+1}}
[[ -z $r6_nodraft || $r6_nodraft == [01] ]] || { echo "RLLM_SOAK_R6_NODRAFT is 0 or 1" >&2; exit 2; }
decode_judges=${RLLM_SOAK_DECODE_NODRAFT_JUDGES:-}
[[ -z $decode_judges || $decode_judges == [01] ]] || { echo "RLLM_SOAK_DECODE_NODRAFT_JUDGES is 0 or 1" >&2; exit 2; }
if [[ $decode_judges == 1 && $r6_nodraft != 1 ]]; then
    echo "RLLM_SOAK_DECODE_NODRAFT_JUDGES=1 needs the pass without drafts (RLLM_SOAK_R6_NODRAFT=1)" >&2; exit 2
fi
if [[ $r6_nodraft == 1 ]]; then run_more+=(--r6-nodraft); fi
# The service reads images only when it is told (rllm-service.sh); a server that was built here says itself what it does.
images=''
if [[ -n $service && ${RLLM_VISION:-off} == on ]]; then images=1; fi
send_pictures=${RLLM_SOAK_PICTURES:-$images}
[[ -z $send_pictures || $send_pictures == [01] ]] || { echo "RLLM_SOAK_PICTURES is 0 or 1" >&2; exit 2; }
if [[ $send_pictures == 1 ]]; then run_more+=(--pictures); fi
# The API forms are on in the server unless its flags say otherwise.
forms=''
if [[ -n $service && " ${flags[*]} " != *' --no-constrain '* && " ${flags[*]} " != *' --no-extras '* ]]; then forms=1; fi
send_forms=${RLLM_SOAK_API_FORMS:-$forms}
[[ -z $send_forms || $send_forms == [01] ]] || { echo "RLLM_SOAK_API_FORMS is 0 or 1" >&2; exit 2; }
if [[ $send_forms == 1 ]]; then run_more+=(--api-forms); fi

# What report needs, before anything starts: no default for what has to be fixed before the run.
report=(--r "${RLLM_SOAK_R:?RLLM_SOAK_R: r of rule 4, see the header}"
    --host-rule "${RLLM_SOAK_HOST_RULE:?RLLM_SOAK_HOST_RULE: a or b, see the header}"
    --front-timeout-ms "$front_timeout_ms")
case $RLLM_SOAK_HOST_RULE in
    a)
        report+=(--host-limit-mib "${RLLM_SOAK_HOST_LIMIT_MIB:?required by the host rule a, see the header}"
            --host-flat-mib "${RLLM_SOAK_HOST_FLAT_MIB:?required by the host rule a, see the header}"
            --host-level-mib "${RLLM_SOAK_HOST_LEVEL_MIB:?required by the host rule a, see the header}"
            --host-follow-slope "${RLLM_SOAK_HOST_FOLLOW_SLOPE:?required by the host rule a, see the header}") ;;
    b) ;;
    *) echo "RLLM_SOAK_HOST_RULE is a or b" >&2; exit 2 ;;
esac
read -ra vllm <<< "${RLLM_SOAK_VLLM:-}"
for v in "${vllm[@]}"; do
    [[ -f $v ]] || { echo "no vLLM log $v" >&2; exit 2; }
    report+=(--vllm "$v")
done
# Only by name: without them the report judges as it always did.
if [[ -n ${RLLM_SOAK_MAIN_LIMIT_MIB:-} ]]; then
    [[ $RLLM_SOAK_MAIN_LIMIT_MIB =~ ^[1-9][0-9]*$ ]] || { echo "RLLM_SOAK_MAIN_LIMIT_MIB is a number of MiB" >&2; exit 2; }
    report+=(--main-limit-mib "$RLLM_SOAK_MAIN_LIMIT_MIB")
fi
if [[ -n ${RLLM_SOAK_GATE_ELSEWHERE:-} ]]; then
    ((${#vllm[@]} == 0)) || { echo "RLLM_SOAK_GATE_ELSEWHERE goes without RLLM_SOAK_VLLM" >&2; exit 2; }
    report+=(--gate-elsewhere "$RLLM_SOAK_GATE_ELSEWHERE")
fi
if [[ -n $images ]]; then report+=(--images on); fi
if [[ $decode_judges == 1 ]]; then report+=(--decode-nodraft-judges); fi
[[ -n $peer || $expect == one ]] || { echo "no peer card: RLLM_PEER_CARD or PEER_UUID" >&2; exit 2; }

mkdir -p "$results"
out=$(mktemp -d "$results/soak.XXXXXXXX")
echo "Soak results: $out"
# Nothing that this script starts may hold the lock longer than the script: hence 9>&- below.
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another regression or benchmark is running' >&2; exit 1; }
on_cards() {
    nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader 9>&-
    if [[ -n $peer ]]; then nvidia-smi -i "$peer" --query-compute-apps=pid --format=csv,noheader 9>&-; fi
}
busy=$(on_cards)
[[ -z $busy ]] || { echo "GPU busy: $busy" >&2; exit 1; }
if (exec 3<> "/dev/tcp/127.0.0.1/$port") 2> /dev/null; then echo "port $port is in use" >&2; exit 1; fi
# rllm-service.sh up would remove a stopped one and make its own: the soak never takes the place of
# a container that someone else made, nor reads what it left.
if [[ -n $service ]] && docker container inspect tiny-rllm > /dev/null 2>&1 9>&-; then
    echo 'a container tiny-rllm exists: the service soak starts its own and does not touch that one (rllm-service.sh status)' >&2
    exit 1
fi
available() { awk '/^MemAvailable:/ {print int($2 / 1024)}' "$meminfo"; }
echo "RAM available before: $(available) MiB"

missed=()
step='the preparation' current='' id='' complete='' soak_pid=''
jobs=()
attend() {
    local status=0
    # A separate group for end_group, still in the session of the caller, who can end them all.
    set -m
    "$@" 9>&- &
    current=$!
    set +m
    wait "$current" || status=$?
    current=''
    return "$status"
}
end_group() {
    kill -TERM -- "-$1" 2> /dev/null || kill -TERM "$1" 2> /dev/null || return 0
    for _ in {1..100}; do
        kill -0 -- "-$1" 2> /dev/null || return 0
        sleep 0.1
    done
    kill -KILL -- "-$1" 2> /dev/null || true
}
finish() {
    local status=$?
    trap - EXIT
    trap '' TERM INT HUP
    set +e
    if [[ -n $id && -n $service ]]; then
        if [[ -n $current ]]; then end_group "$current"; current=''; fi
        take_down
    elif [[ -n $id ]]; then docker kill "$id" > /dev/null 2>&1 9>&-; fi
    if [[ -n $current ]]; then end_group "$current"; fi
    if ((${#jobs[@]})); then
        kill "${jobs[@]}" 2> /dev/null
        # By pid, never a bare wait: when a signal to the whole process group has ended a job at the same
        # moment, bash may still list it as running and waits for it for ever, deaf to TERM and with the lock.
        wait "${jobs[@]}" 2> /dev/null
    fi
    [[ -n $complete ]] || missed+=("the run ended early, in $step (exit code $status)")
    echo
    if ((${#missed[@]})); then
        printf 'MISSED %s\n' "${missed[@]}"
        exit $((status == 0 ? 1 : status))
    fi
    exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP
# The service soak: rllm-service.sh with the cards, the paths and the port of this soak, on 127.0.0.1 and with a
# key that up makes up (RLLM_KEY_ENV_FILE, RLLM_KEY_NAME and NINFER_KEY are unset above).
service_peer=''
if [[ $expect == two ]]; then service_peer=$peer; fi
service() {
    RLLM_HOST=127.0.0.1 RLLM_PORT=$port RLLM_GPU=$card RLLM_PEER_GPU=$service_peer RLLM_CKPT=$ckpt \
        RLLM_MANIFEST=$manifest bash "$here/rllm-service.sh" "$@" 9>&-
}
# The container of this session, and no other: killed (docker does not start again a container that was killed by
# hand) and removed by its script, which also deletes the key. For an end that is not the one below.
take_down() {
    local whose
    whose=$(docker container inspect -f '{{index .Config.Labels "rllm.session"}}' tiny-rllm 2> /dev/null 9>&-) || { id=''; return 0; }
    if [[ $whose != "$RLLM_SESSION" ]]; then
        missed+=("the container tiny-rllm is of the session '$whose', not of this one: left alone")
        id=''
        return 0
    fi
    if [[ ! -s $out/server.log ]]; then docker logs tiny-rllm > "$out/server.log" 2>&1 9>&-; fi
    docker kill tiny-rllm > /dev/null 2>&1 9>&-
    service down > /dev/null 2>&1
    id=''
}

label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
step='the cases'
cases=${RLLM_SOAK_CASES:-}
if [[ -z $cases ]]; then
    cases=$out/cases
    # RLLM_SIZE=dry: the small cases of a dry run, and soak.json is dry (soak.py prompts).
    attend docker run --rm --init --pull=never --network none "${label[@]}" -e RLLM_SIZE -v "$ckpt:/ckpt:ro" \
        -v "$here/ref:/ref:ro" -v "$RLLM_SRC/tools/capture/samples:/samples:ro" -v "$out:/out" \
        "${RLLM_REF_IMAGE:-rllm-ref:5.27.1}" \
        python3 /ref/soak.py prompts /out/cases --sample /samples/req-write-turn1.json
fi
[[ -f $cases/soak.json ]] || { echo "no soak.json in $cases" >&2; exit 1; }

step='the build'
if [[ -n $service ]]; then
    echo "not built: the service runs the image ${RLLM_RUNTIME_IMAGE:-tiny-rllm:local}"
elif [[ -z ${RLLM_NO_BUILD:-} ]]; then
    attend bash "$here/run.sh" cpu bash -ec '
        for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
            cargo clean --release -p "$p"
        done
        cargo build --release --locked --offline -p rllm-server'
else
    echo 'not built: RLLM_NO_BUILD says this tree was built in this session'
fi

# Xid lines of the kernel log, or nothing when it cannot be read without sudo. journalctl counts
# from the start of the soak; dmesg keeps a ring that can lose the lines of the start in 6 hours
# (then the end count is lower and report says so).
xid_since=$(date +%s)
if [[ -n $(journalctl -k -q --no-pager -n 1 2> /dev/null 9>&-) ]]; then
    xid_source=journalctl
    xid_count() { journalctl -k -q --no-pager --since "@$xid_since" 2> /dev/null 9>&- | grep -c 'NVRM: Xid' || true; }
else
    xid_source=dmesg
    xid_count() { dmesg 2> /dev/null 9>&- | grep -c 'NVRM: Xid' || true; }
fi
if [[ $xid_source == journalctl ]] || dmesg > /dev/null 2>&1 9>&-; then
    xid_start=$(xid_count) xid_readable=1
else
    xid_start=0 xid_readable=0
fi

step='the start of the server'
started=$SECONDS
service_key=''
if [[ -n $service ]]; then
    # up takes regress.lock itself: it is handed over for that and taken back before the load.
    id=tiny-rllm
    flock -u 9
    up_status=0
    attend service up > "$out/service-up.log" 2>&1 || up_status=$?
    cat "$out/service-up.log"
    flock -n 9 || { missed+=('regress.lock was taken by another while rllm-service.sh up ran'); exit 1; }
    ((up_status == 0)) || { echo "rllm-service.sh up ended with $up_status" >&2; exit 1; }
    # The key that up made up: only into the environment of what sends requests, by name.
    service_key=$(sed -n 's/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}NINFER_KEY=//p' "$HOME/rllm/service/up-key.env" 2> /dev/null | tail -n 1 | tr -d '\r')
    case $service_key in \"*\" | \'*\') service_key=${service_key:1:${#service_key}-2} ;; esac
    [[ -n $service_key ]] || { missed+=("no key NINFER_KEY in $HOME/rllm/service/up-key.env after up"); exit 1; }
    [[ $service_key != *[[:cntrl:]]* ]] || { missed+=('the key that up made has a control character'); exit 1; }
    restarts_start=$(docker container inspect -f '{{.RestartCount}}' "$id" 9>&-)
    # What is soaked, to be held to the container that serves. The key is a mounted file, not in here.
    docker container inspect -f '{{.Config.Image}} {{.HostConfig.Memory}} {{json .Config.Cmd}}' "$id" > "$out/container.txt" 9>&-
else
    id=$(docker run -d --rm --init --pull=never --network host "${label[@]}" --gpus all \
        -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" "$image" \
        /target/release/rllm-server /ckpt /manifest --listen "127.0.0.1:$port" "${flags[@]}" 9>&-)
fi
docker logs -f "$id" > "$out/server.log" 2>&1 9>&- &
logs_pid=$!
jobs+=("$logs_pid")
docker wait "$id" > "$out/exit" 2> /dev/null 9>&- &
waiter=$!
jobs+=("$waiter")
echo "waiting for $url/health"
until python3 -c "import urllib.request; urllib.request.urlopen('$url/health', timeout=2)" 2> /dev/null 9>&-; do
    if [[ -s $out/exit ]] || ! kill -0 "$waiter" 2> /dev/null; then
        sleep 1
        tail -n 40 "$out/server.log" >&2
        echo "the server ended with $(cat "$out/exit")" >&2
        exit 1
    fi
    if ((SECONDS - started > ${RLLM_LOAD_TIMEOUT:-900})); then
        tail -n 20 "$out/server.log" >&2
        echo 'the server does not get ready' >&2
        exit 1
    fi
    sleep 2
done
echo "ready after $((SECONDS - started)) s"
# The log comes through docker logs -f, which may lag behind /health.
for _ in {1..300}; do
    if grep -q '^ready on' "$out/server.log"; then break; fi
    sleep 0.1
done
grep -E '^(front select|front budget|front failed|images:|KV:|prefix cache:|ready on)' "$out/server.log" || true
runs=$(sed -n 's/^ready on .*, keys and values in //p' "$out/server.log" | sort -u)
if [[ $runs != "$asked" ]]; then
    echo "WRONG KV FORMAT: the server says '$runs', asked for $asked" >&2
    exit 1
fi
report=(--kv "$runs" "${report[@]}")
# parent PID: the field after the name in /proc/PID/stat, which may itself hold spaces.
parent_of() { sed 's/.*) //' "/proc/$1/stat" 2> /dev/null | cut -d' ' -f2; }
server_pid() {
    local init p queue
    init=$(docker inspect -f '{{.State.Pid}}' "$id" 2> /dev/null 9>&-) || return 0
    if [[ -z $service ]]; then
        pgrep -P "$init" 2> /dev/null | sed -n 1p || true
        return 0
    fi
    # In the container: its init, the entrypoint (bash), the server under it. The one named rllm-server,
    # the first below the init (pgrep -P 0 would list the processes of the kernel).
    [[ $init =~ ^[1-9][0-9]*$ ]] || return 0
    queue=($(pgrep -P "$init" 2> /dev/null || true))
    while ((${#queue[@]})); do
        p=${queue[0]}
        queue=("${queue[@]:1}")
        if [[ $(cat "/proc/$p/comm" 2> /dev/null) == rllm-server ]]; then
            echo "$p"
            return 0
        fi
        queue+=($(pgrep -P "$p" 2> /dev/null || true))
    done
}
# init M > bash E > rllm-server N, as /proc has it.
pid_chain() {
    local p=$1 init=$2 up text="rllm-server $1"
    for _ in {1..8}; do
        up=$(parent_of "$p")
        if [[ $up == "$init" ]]; then
            echo "init $init > $text"
            return 0
        fi
        [[ $up =~ ^[1-9][0-9]*$ ]] || break
        text="$(cat "/proc/$up/comm" 2> /dev/null) $up > $text"
        p=$up
    done
    echo "? > $text"
}
anon() {
    local kib
    kib=$(sed -n 's/^RssAnon:[^0-9]*\([0-9]*\).*/\1/p' "/proc/${1:-none}/status" 2> /dev/null) || true
    echo $((${kib:-0} / 1024))
}
pid=$(server_pid)
if [[ -n $service ]]; then
    if [[ -n $pid ]]; then
        init=$(docker inspect -f '{{.State.Pid}}' "$id" 2> /dev/null 9>&-)
        pid_chain "$pid" "$init" > "$out/server-pid.txt"
        echo "the server process: pid $pid (rllm-server), under the init of the container: $(cat "$out/server-pid.txt")"
    else
        echo 'no process rllm-server under the init of the container' > "$out/server-pid.txt"
        missed+=('no process rllm-server under the init of the container: RssAnon of rule 10 has no pid')
    fi
fi
anon "$pid" > "$out/anon-loaded.txt"
# The UTC offset of this host: the timestamps of nvidia-smi in gpu.csv and peer.txt have no zone,
# and soak.py report may run on another host.
printf 'main=%s\npeer=%s\nutc_offset=%s\n' "$card" "$peer" "$(date +%z)" > "$out/cards.txt"
chosen=$(sed -n 's/^front select: .*chosen=\([^ ]*\).*/\1/p' "$out/server.log" | sed -n 1p)
echo "the server chose ${chosen:-nothing} as its peer card; expected state $state"
if [[ $state == live && $chosen != "$peer" ]]; then missed+=("the server chose '${chosen:-nothing}', not the peer card $peer"); fi

# The samples, the lines of nvidia-smi as it writes them: each starts with its own timestamp, the
# time it took the sample (local time of this host, the zone in cards.txt), as server.sh has them.
# Not the time a line comes through a pipe: nvidia-smi may hold its lines back and give them in
# bunches when its output is no terminal.
reasons=clocks_event_reasons.active
nvidia-smi -i "$card" --query-gpu="$reasons" --format=csv,noheader > /dev/null 2>&1 9>&- || reasons=clocks_throttle_reasons.active
query=timestamp,uuid,memory.used,temperature.gpu,clocks.sm,power.draw,$reasons
# One nvidia-smi for both cards, which keeps its own period of 1 s (a loop of calls and sleep 1 drifts).
nvidia-smi -i "$card${peer:+,$peer}" --query-gpu="$query" --format=csv,noheader,nounits -lms 1000 \
    > "$out/gpu.csv" 2> "$out/gpu.err" 9>&- &
jobs+=($!)
if [[ -n $peer ]]; then
    nvidia-smi -i "$peer" --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 100 \
        > "$out/peer.txt" 2> "$out/peer.err" 9>&- &
    jobs+=($!)
fi
# Each second, and the stop below 8 GiB: the server goes, and so does the load.
sample_host() {
    local left
    while kill -0 "$$" 2> /dev/null; do
        # A process that is gone is written as 0, and a new one by its pid: rule 10.
        if [[ -z $pid || ! -d /proc/$pid ]]; then pid=$(server_pid); fi
        left=$(available)
        echo "$EPOCHREALTIME ${pid:-0} $(anon "$pid") $left"
        if ((left < least_available)) && ! [[ -e $out/memavailable-stop.txt ]]; then
            echo "MemAvailable $left MiB below $least_available at $EPOCHREALTIME: the server is stopped" > "$out/memavailable-stop.txt"
            docker kill "$id" > /dev/null 2>&1 9>&- || true
            if [[ -s $out/soak.pid ]]; then kill -TERM -- "-$(cat "$out/soak.pid")" 2> /dev/null || true; fi
        fi
        sleep 1
    done
}
sample_host > "$out/host.txt" 9>&- &
jobs+=($!)

step='the load'
seconds=${RLLM_SOAK_SECONDS:-21600}
echo "--- soak.py run: $seconds s, front $state"
status=0
set -m
# Show SOAK PACE as it is written. Keep the PID and exit status of the Python client.
# The key, when there is one, by name in the environment of the client alone.
NINFER_KEY=$service_key python3 -B "$here/ref/soak.py" run "$out" --cases "$cases" --expect "$state" --seconds "$seconds" \
    --scale "${RLLM_SOAK_SCALE:-1}" --seed "${RLLM_SOAK_SEED:-0}" --watch-every "${RLLM_SOAK_WATCH_EVERY:-600}" \
    --url "$url" "${run_more[@]}" 9>&- > >(tee "$out/soak.log") 2>&1 &
current=$!
set +m
echo "$current" > "$out/soak.pid"
wait "$current" || status=$?
current=''
if [[ -e $out/memavailable-stop.txt ]]; then
    cat "$out/memavailable-stop.txt"
    # Plan A: a miss. Plan B: the run stops without a conclusion, which the report says (rule 6).
    if [[ $RLLM_SOAK_HOST_RULE == a ]]; then missed+=("$(cat "$out/memavailable-stop.txt")"); fi
elif ((status != 0)); then
    missed+=("soak.py run ended with $status")
fi

step='the end of the server'
if [[ -n $service && ! -e $out/memavailable-stop.txt ]]; then
    NINFER_KEY=$service_key python3 -B -c 'import os, sys, urllib.request
key = os.environ.get("NINFER_KEY", "")
request = urllib.request.Request(sys.argv[1] + "/metrics", headers={"Authorization": "Bearer " + key} if key else {})
sys.stdout.write(urllib.request.urlopen(request, timeout=10).read().decode())' "$url" > "$out/metrics-end.txt" 9>&- \
        || missed+=("/metrics could not be read at the end")
elif [[ ! -e $out/memavailable-stop.txt ]]; then
    python3 -c "import urllib.request, sys
sys.stdout.write(urllib.request.urlopen('$url/metrics', timeout=10).read().decode())" > "$out/metrics-end.txt" 9>&- \
        || missed+=("/metrics could not be read at the end")
fi
touch "$out/metrics-end.txt"
grep -E '^rllm:front_(state|up|prompts_total|deaths_total|hangs_total|fell_back_total)' "$out/metrics-end.txt" || true
if [[ -n $service ]]; then
    grep -E '^rllm:(mtp_stall_[a-z_]+|mtp_requests_off_total|requests_failed_total)[{ ]' "$out/metrics-end.txt" || true
    grep -E '^rllm:images?_[a-z_]+[{ ]' "$out/metrics-end.txt" || true
    # A restart of the container in the run (restart: unless-stopped) is a server that ended under the load.
    restarts_end=$(docker container inspect -f '{{.RestartCount}}' "$id" 9>&-) || restarts_end=unknown
    if [[ $restarts_end =~ ^[0-9]+$ && $restarts_start =~ ^[0-9]+$ ]]; then
        restarts=$((restarts_end - restarts_start))
    else
        restarts="unknown ($restarts_start, then $restarts_end)"
    fi
    if [[ $restarts != 0 ]]; then
        missed+=("the container restarted $restarts $([[ $restarts == 1 ]] && echo time || echo times) in the run")
    fi
fi
echo '--- stop'
stopping=$SECONDS
if [[ -n $service ]]; then
    # As the service is stopped: docker stop with the grace of compose.rllm.yaml, --drain of the server, rm.
    down_status=0
    attend service down > "$out/service-down.log" 2>&1 || down_status=$?
    cat "$out/service-down.log"
    if ((down_status != 0)); then missed+=("rllm-service.sh down ended with $down_status"); fi
else
    attend docker stop -t 90 "$id" > /dev/null || true
fi
wait "$waiter" 2> /dev/null || true
id=''
code=$(cat "$out/exit" 2> /dev/null || true)
took=$((SECONDS - stopping))
if [[ -n $service ]]; then
    echo "the server ended with ${code:-no code} after $took s (rllm-service.sh down), restarts $restarts"
    # docker logs -f ends with the container; what the server wrote last is in server.log before it is read.
    for _ in {1..100}; do
        kill -0 "$logs_pid" 2> /dev/null || break
        sleep 0.1
    done
    grep -E '^MTP (STALL|STALLS|SCALES) ' "$out/server.log" || echo 'no line MTP STALL, MTP STALLS or MTP SCALES in server.log'
else
    echo "the server ended with ${code:-no code} after $took s"
fi
if [[ ! -e $out/memavailable-stop.txt && ${code:-} != 0 ]]; then missed+=("the end of the server: exit code ${code:-unknown}"); fi
if ((took > 20)); then missed+=("the end of the server took $took s"); fi
for _ in {1..10}; do
    busy=$(on_cards)
    [[ -n $busy ]] || break
    sleep 1
done
if [[ -n $busy ]]; then missed+=("processes left on the cards: $busy"); fi
if grep -E 'panicked|failed, prompt|failed while its images were read|does not end' "$out/server.log"; then missed+=("errors in server.log"); fi
if [[ -n $service ]] && grep -E '^rllm-entrypoint: PARKED' "$out/server.log"; then missed+=("the entrypoint parked the server"); fi
if ((xid_readable)); then
    echo "readable=1 source=$xid_source start=$xid_start end=$(xid_count)" > "$out/xid.txt"
else
    echo "readable=0" > "$out/xid.txt"
fi
# The samplers end here, before the report reads their files.
kill "${jobs[@]}" 2> /dev/null || true
wait 2> /dev/null || true
jobs=()

step='the report'
echo "--- soak.py report ${report[*]}"
status=0
python3 -B "$here/ref/soak.py" report "$out" "${report[@]}" 9>&- | tee "$out/report.log" || status=$?
complete=1
if ((${#missed[@]})); then exit 1; fi
exit "$status"
