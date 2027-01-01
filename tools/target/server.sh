#!/usr/bin/env bash
# rllm-server on the main card, asked over HTTP as its clients do. The card must be empty. The
# server listens on 127.0.0.1 only, beside the port of the service, with a key made up here.
#
#   server.sh <GPU UUID> smoke    starts, answers one question, and stops in the middle of another
#   server.sh <GPU UUID> api      keeps prefixes: the recorded answers of vLLM, the functional
#                                 checks with clients that leave, sessions side by side up to the
#                                 full context, a conversation that reuses its turns, and memory
#   server.sh <GPU UUID> speed    keeps none and needs no key, as r6.sh runs vLLM: the same
#                                 conversation must get the same answers, R6, several sessions
#
#   RLLM_SERVER_FLAGS       more flags for the server, in one string
#   RLLM_VRAM_LIMIT         the most the main card may hold, MiB, default 46592; 48140 with --mtp
#   RLLM_KV_FORMAT          the KV format of the server, or what `--kv-format` among the flags
#                           says. Without both the server chooses, and it has to choose fp8. The
#                           server has to name the format when it is ready
#   RLLM_SESSION_TOKENS     prompts of sessions side by side, runs separated by a comma:
#                           "255000, 180000 180000, 88000 88000 88000 88000". With answers of
#                           4,000 tokens, RLLM_SESSION_GEN, they need up to 3,720 KV pages in BF16.
#                           A run that needs more pages than the server has fails before it starts
#   RLLM_REPLIES            replies.json, default the one of the second gate
#   RLLM_REPLIES_MORE       directory with replies-more.json and load.json, default the last
#                           witness-more.*. Without them the run fails, and the rest is still checked
#   RLLM_TURNS              for speed: turns.json of the api run. Default the last one
#   RLLM_R6_VLLM, RLLM_BATCH_VLLM   for speed: logs of `r6.sh ... vllm`, both workloads, of this
#                           session (RLLM_SESSION, RLLM_SESSION_FILE). RLLM_R6_VLLM may name
#                           several, space apart: the faster number counts. Judged on two cards only
#   RLLM_ROUNDS             for speed: how often the four long sessions run, default 3. The log of
#                           vLLM has to hold as many: RLLM_ROUNDS=3 for its `r6.sh` too
#   RLLM_R6_BEFORE          for speed: an R6 log of rllm that this one may not be 5% slower than; on
#                           one card the R6 of one card that it is held to (--one-card-before)
#
#   RLLM_R6_KV_BASE         for speed with r6, of a server in fp4 or fp4b only: r6.log of a run in FP8 of this
#                           session, with the same card, flags and second card. R6 is then held to 98% of it
#                           (speed.py report --against-fp8) and to nothing
#                           else: not together with RLLM_R6_VLLM or RLLM_R6_BEFORE. Several, space apart:
#                           the faster FP8 counts
#
# A second card that is named:
#
#   server.sh <GPU UUID> refuse   with RLLM_FRONT_PEER: the server must refuse to start, as the flags
#                                 in RLLM_SERVER_FLAGS ask it to (a reserve the peer card cannot
#                                 keep): it ends before it is ready, not with 0, and its log has a
#                                 line that matches RLLM_REFUSE_RE (default "reserve", any case)
#
#   RLLM_FRONT_PEER=<UUID>  the server reads prompts through that second card: the container sees
#                           every card, and the server gets --gpu <GPU UUID> --front-gpu <UUID>.
#                           Both cards must be empty. The peer card may hold at most 13,141 MiB
#   RLLM_FRONT_LAYERS       --front-layers, or the default of the server
#   RLLM_PREFIX=on          speed keeps prefixes, as the server does by default: no --no-prefix-cache,
#                           and R6 sends cold prompts (speed.py --cold)
#   RLLM_SPEED_RUNS         what speed runs, in this order, default "turns r6 batch": turns (the
#                           replay, needs a server that keeps nothing), r6, batch, pairs (R6 with the
#                           pipe on and off), batch-pairs (the same for batch), hit (hit then continue,
#                           needs kept prefixes). pairs and batch-pairs need two cards. hit
#                           on one card is the same workload on one card: its times and R are
#                           printed, not judged. hit gets the pid of the server, and says after every
#                           send what the server holds (speed.py hit --pid)
#   RLLM_HOST_LIMIT=info    the limit of host memory (16 GiB of store and 1,536 MiB) is printed as
#                           information and not counted: for a run on one card that is only a base
#   RLLM_HIT_SWEEP_ROUNDS   rounds of the sweep of hit, each with ten new tails a rest; default 1
#   RLLM_ALONE_R6, RLLM_ALONE_BATCH   for pairs and batch-pairs: the R6 and batch logs of a server
#                           on one card of the same day, the base of the drift. Without them those
#                           runs are judged as missed
#   RLLM_BUDGET_CHECK       judged by default (and with 1) whenever the server reports live: the
#                           budget of the peer card that the server prints when it starts (the
#                           first match of RLLM_BUDGET_RE, MiB, on the line "front budget:") has to
#                           be no lower than the peak of the peer card in this run and at most 600
#                           MiB higher. With RLLM_PEER_HOLD_MIB the peak is that of the
#                           band: the peak of the card less the line HOLD. A server that reads images has its
#                           encoder on that card too: what its line "images: read by an encoder on the
#                           second card" says it takes is added to the budget and to the limit of the card, and
#                           a server that reads images without that line is MISSED. 0 turns it off, which a
#                           line "BUDGET NOT judged" says; any other value ends before anything runs
#   RLLM_SEED_CHUNKS        R, the threshold of seeding in the runtime, for the count of the requests that went
#                           through the front; without
#                           it the restored requests are counted as a range
#   RLLM_SERVER_BIN         executable under /target/release/, default /target/release/rllm-server
#   RLLM_NO_BUILD=1         no `cargo clean` and no build: the caller built rllm-server from this
#                           very tree in this session
#
# Two cards by default:
#
#   RLLM_EXPECT             two (default): the container sees every card, the server gets
#                           --gpu <GPU UUID> and no flag of a second card, and chooses one itself;
#                           /metrics must say rllm:front_state live and its line "front select" must
#                           have chosen RLLM_PEER_CARD. one: --gpus all and --single-gpu: the
#                           peer card must not change and the log must not name it
#   RLLM_EXPECT_STATE       the label of rllm:front_state that the server must report once ready
#                           and at the end, default live for two and off for one. absent, busy,
#                           failed when that is what is tried: another label is MISSED
#   RLLM_VISIBLE            all (default) or main: the container sees the main card only (absent)
#   RLLM_PEER_CARD          the peer card that is checked free, sampled and named in "processes
#                           left"; never handed to the server. Default RLLM_FRONT_PEER, else
#                           PEER_UUID
#   RLLM_PEER_HOLD_MIB=N    after the check that the cards are free and before the server, a
#                           container holds N MiB on the peer card (peer-hold.c), and the line
#                           HOLD peer_MiB=<memory.used of the peer card then> says what it took. It
#                           ends before the last check of the cards
#   RLLM_NO_GPU_FLAG=1      no --gpu: the server chooses its main card too
#   RLLM_RESULTS            the root of the result directory, default ~/rllm (the lock stays there)
#   RLLM_SIZE=dry           the small cases of a dry run, the same
#                           for both engines: the containers that write the cases get it, and
#                           RLLM_SESSION_TOKENS, RLLM_SESSION_GEN, RLLM_ROUNDS and the prompt that
#                           api cuts while it is read are small by default. No speed, no budget
#                           against the peak and no missing log of vLLM is a MISSED then: each is a
#                           line DRY. Everything else of the data still counts
#
# How the speed is judged follows what the server reports, never what the caller asked: the hard
# marks (speed.py --marks) when rllm:front_state is live once ready, one card (speed.py
# --one-card-before RLLM_R6_BEFORE, hit-report --one-card) otherwise. Waiting for two cards and
# getting one is MISSED, whatever the speed. /metrics is kept once ready (metrics-from.txt) and
# before the server stops, once no request runs (metrics-end.txt). Both cards are sampled every
# second (card-main.txt, card-peer.txt: time, memory.used, temperature, SM clock, power) and the peer card
# every 100 ms (peer-100ms.txt), for its peak. In speed mode the tools write requests in sent.jsonl
# and the turns of the replay in turns-replayed.json: front_metrics.py checks the counters of the
# server against them as `front-metrics`. Only a completed speed run with a client count supplies --requests.
# The idle tolerance is the difference between two reads before the server starts.
#
# Missing samples give NOT MEASURED. Each miss is a line MISSED at the end,
# also when a signal ends the run early. Nothing is a known gap.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
RLLM_SRC=$(cd "$here/../.." && pwd)
export RLLM_SRC
card=${1:?expected GPU UUID}
mode=${2:?expected smoke, api, speed or refuse}
binary=${RLLM_SERVER_BIN:-/target/release/rllm-server}
if ! [[ $binary =~ ^/target/release/([a-zA-Z0-9_-][a-zA-Z0-9_.-]*/)*[a-zA-Z0-9_-][a-zA-Z0-9_.-]*$ ]]; then
    echo "invalid RLLM_SERVER_BIN: $binary" >&2
    exit 2
fi
# The peer card that the server is told to take (the designated mode), and the one that is checked
# and sampled: they are one card or none is told.
peer=${RLLM_FRONT_PEER:-}
peer_card=${RLLM_PEER_CARD:-${peer:-${PEER_UUID:-}}}
if [[ -n $peer && $peer != "$peer_card" ]]; then
    echo "RLLM_FRONT_PEER is $peer and RLLM_PEER_CARD $peer_card: the peer card is one card" >&2
    exit 2
fi
[[ -n $peer_card ]] || { echo 'no peer card: set RLLM_PEER_CARD, RLLM_FRONT_PEER or PEER_UUID to its UUID' >&2; exit 2; }
[[ $peer_card != "$card" ]] || { echo "the peer card is the main card $card" >&2; exit 2; }
expect=${RLLM_EXPECT:-two}
case $expect in two | one) ;; *) echo 'RLLM_EXPECT is two or one' >&2; exit 2 ;; esac
expect_state=${RLLM_EXPECT_STATE:-$([[ $expect == two ]] && echo live || echo off)}
case $expect_state in
    live | off | absent | busy | too_small | failed | dead | hung | reviving) ;;
    *) echo "RLLM_EXPECT_STATE $expect_state is no state of rllm:front_state" >&2; exit 2 ;;
esac
if [[ $expect == one && $expect_state != off ]]; then
    echo "RLLM_EXPECT=one is --single-gpu, whose state is off, not $expect_state" >&2
    exit 2
fi
if [[ $expect == two && $expect_state == off ]]; then echo 'off is the state of RLLM_EXPECT=one' >&2; exit 2; fi
visible=${RLLM_VISIBLE:-all}
case $visible in all | main) ;; *) echo 'RLLM_VISIBLE is all or main' >&2; exit 2 ;; esac
case ${RLLM_NO_GPU_FLAG:-} in '' | 1) ;; *) echo 'RLLM_NO_GPU_FLAG is 1 or nothing' >&2; exit 2 ;; esac
# The budget of the peer card is judged for every server: only an explicit 0 turns it off.
case ${RLLM_BUDGET_CHECK:-1} in 0 | 1) ;; *) echo 'RLLM_BUDGET_CHECK is 1 (the default) or 0' >&2; exit 2 ;; esac
budget_check=${RLLM_BUDGET_CHECK:-1}
dry=''
case ${RLLM_SIZE:-} in
    '') ;;
    dry) dry=1 ;;
    *) echo 'RLLM_SIZE is dry or nothing' >&2; exit 2 ;;
esac
hold_mib=${RLLM_PEER_HOLD_MIB:-}
if [[ -n $hold_mib && ! $hold_mib =~ ^[1-9][0-9]*$ ]]; then echo 'RLLM_PEER_HOLD_MIB is a number of MiB' >&2; exit 2; fi
if [[ -n ${RLLM_R6_JUDGE:-} ]]; then
    echo 'RLLM_R6_JUDGE is gone: the state that the server reports chooses how the speed is judged' >&2
    exit 2
fi
results=${RLLM_RESULTS:-$HOME/rllm}
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
port=${RLLM_PORT:-18082}
url=http://127.0.0.1:$port
tokens=${RLLM_SESSION_TOKENS:-255000, 180000 180000, 88000 88000 88000 88000}
gen=${RLLM_SESSION_GEN:-4000}
rounds=${RLLM_ROUNDS:-3}
# The prompt that api cuts while it is read, and how
# many seconds it is read first.
cut=(--long-tokens 88000 --cut-after 2)
if [[ -n $dry ]]; then
    # The prompt of 7,168 tokens is four chunks; functional_check.py cuts after
    # seconds, not chunks, and the four chunks are read in about half a second: it is cut at once.
    tokens=${RLLM_SESSION_TOKENS:-12000, 8000 8000, 5000 5000 5000 5000}
    gen=${RLLM_SESSION_GEN:-256}
    rounds=${RLLM_ROUNDS:-1}
    cut=(--long-tokens 7168 --cut-after 0)
fi
read -ra flags <<< "${RLLM_SERVER_FLAGS:-}"
# A server that was built here has no answers for the self-check beside it: it needs a
# flag of its own in RLLM_SERVER_FLAGS to check, and says here that it does not.
if [[ " ${flags[*]} " != *'self-check '* ]]; then flags+=(--no-self-check); fi
asked=''
for i in "${!flags[@]}"; do
    if [[ ${flags[i]} == --kv-format ]]; then asked=${flags[i + 1]:-}; fi
done
if [[ -z $asked ]]; then
    # Without a name the server gets no flag and has to choose FP8 itself: this is the check of its
    # default. What it says when it is ready is held to `asked` below.
    asked=${RLLM_KV_FORMAT:-fp8}
    if [[ -n ${RLLM_KV_FORMAT:-} ]]; then flags+=(--kv-format "$asked"); fi
elif [[ $asked != "${RLLM_KV_FORMAT:-$asked}" ]]; then
    echo "RLLM_SERVER_FLAGS ask for $asked, and RLLM_KV_FORMAT for $RLLM_KV_FORMAT" >&2
    exit 2
fi
# The most the main card may hold, and what prefix.sh allows a store of 16 GiB. With the MTP layer
# the limit is 48,140, which RLLM_VRAM_LIMIT says.
vram_limit=${RLLM_VRAM_LIMIT:-46592}
store_limit=$((16384 + 1536))
# 15,841 MiB of the peer card less the 2,700 kept for MTP and vision. What the server says its image encoder takes is added
# once it is ready: it is taken out of those 2,700.
peer_limit=13141
encoder_mib=0
# The container sees every card unless RLLM_VISIBLE=main; the server is always told its main card
# unless RLLM_NO_GPU_FLAG=1, and chooses the second card itself
# unless RLLM_FRONT_PEER names it or RLLM_EXPECT=one turns it off.
gpus=(--gpus all)
if [[ $visible == main ]]; then gpus=(--gpus "device=$card"); fi
if [[ -z ${RLLM_NO_GPU_FLAG:-} ]]; then flags+=(--gpu "$card"); fi
if [[ $expect == one ]]; then
    if [[ -n $peer || -n ${RLLM_FRONT_LAYERS:-} ]]; then
        echo 'RLLM_EXPECT=one is --single-gpu, which takes no flag of a second card' >&2
        exit 2
    fi
    flags+=(--single-gpu)
fi
if [[ -n $peer ]]; then flags+=(--front-gpu "$peer"); fi
if [[ -n ${RLLM_FRONT_LAYERS:-} ]]; then flags+=(--front-layers "$RLLM_FRONT_LAYERS"); fi
items=()
if [[ $mode == speed ]]; then
    read -ra items <<< "${RLLM_SPEED_RUNS:-turns r6 batch}"
    for item in "${items[@]}"; do
        case $item in
            turns | r6 | batch | hit) ;;
            pairs | batch-pairs)
                [[ $expect_state == live ]] || { echo "$item needs two cards, not $expect_state" >&2; exit 2; } ;;
            *) echo "unknown run of speed: $item" >&2; exit 2 ;;
        esac
    done
fi
case ${RLLM_PREFIX:-off} in on | off) ;; *) echo "RLLM_PREFIX is on or off" >&2; exit 2 ;; esac
# Whether the list of speed has ITEM.
runs_item() { [[ " ${items[*]} " == *" $1 "* ]]; }
read -ra kv_base <<< "${RLLM_R6_KV_BASE:-}"
if ((${#kv_base[@]})); then
    # FP8 and BF16 keep their own marks: only a format without any is held to FP8 instead.
    case $asked in fp4 | fp4b) ;; *) echo "RLLM_R6_KV_BASE is for a server in fp4 or fp4b, not $asked" >&2; exit 2 ;; esac
    [[ -z ${RLLM_R6_VLLM:-}${RLLM_R6_BEFORE:-} ]] || { echo 'RLLM_R6_KV_BASE goes without RLLM_R6_VLLM and RLLM_R6_BEFORE' >&2; exit 2; }
    if [[ $mode != speed ]] || ! runs_item r6; then echo 'RLLM_R6_KV_BASE is for speed with r6 (RLLM_SPEED_RUNS)' >&2; exit 2; fi
    for log in "${kv_base[@]}"; do [[ -f $log ]] || { echo "no R6 log $log" >&2; exit 2; }; done
fi
if [[ $mode == refuse && -z $peer ]]; then echo "refuse needs RLLM_FRONT_PEER" >&2; exit 2; fi

newest() { ls -td "$results/$1".*/ 2> /dev/null | sed -n 1p || true; }
fresh() { od -An -N24 -tx1 /dev/urandom | tr -d ' \n'; }
# The server here has the key made below or none, and the default name: those of the environment belong to another server.
unset NINFER_KEY RLLM_MODEL
case $mode in
    smoke) flags+=(--drain 2) NINFER_KEY=$(fresh) ;;
    api) NINFER_KEY=$(fresh) ;;
    speed)
        if [[ ${RLLM_PREFIX:-off} == off ]]; then flags+=(--no-prefix-cache); fi
        turns=${RLLM_TURNS:-$(ls -t "$results"/server-api.*/turns.json 2> /dev/null | sed -n 1p || true)}
        ;;
    refuse) ;;
    *) echo "unknown mode: $mode" >&2; exit 2 ;;
esac
pass=()
if [[ -n ${NINFER_KEY:-} ]]; then
    # By its name only: no command line and no log has the key.
    export NINFER_KEY
    pass=(-e NINFER_KEY)
fi

mkdir -p "$results" "$HOME/rllm"
out=$(mktemp -d "$results/server-$mode.XXXXXXXX")
echo "Server $mode results: $out"
echo "EXPECT $expect, the state $expect_state, the peer card $peer_card${dry:+, DRY RUN}"
# Nothing that this script starts may hold the lock longer than the script: hence 9>&- below.
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another regression or benchmark is running' >&2; exit 1; }
# Both cards, whatever the server is to take.
on_cards() {
    timeout -k 5 30 nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader 9>&- || return 1
    timeout -k 5 30 nvidia-smi -i "$peer_card" --query-compute-apps=pid --format=csv,noheader 9>&-
}
peer_used() { timeout -k 5 30 nvidia-smi -i "$peer_card" --query-gpu=memory.used --format=csv,noheader,nounits 9>&-; }
busy=$(on_cards)
[[ -z $busy ]] || { echo "GPU busy: $busy" >&2; exit 1; }
if (exec 3<> "/dev/tcp/127.0.0.1/$port") 2> /dev/null; then echo "port $port is in use" >&2; exit 1; fi
free=$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)
echo "RAM available before: $free MiB"
[[ $mode == speed || $mode == refuse || $free -ge 40960 ]] || { echo 'less than 40 GiB of RAM is available' >&2; exit 1; }

missed=() missing=()
step='the preparation' current='' id='' hold='' complete=''
jobs=()
# Runs a command in a process group of its own and waits for it. Bash acts on a signal while it
# waits, but not while a command runs in the foreground: then the end of a step, 30 seconds before
# everything is killed, would not be noticed.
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
    if [[ -n $id ]]; then docker kill "$id" > /dev/null 2>&1 9>&-; fi
    if [[ -n $hold ]]; then docker kill "$hold" > /dev/null 2>&1 9>&-; fi
    if [[ -n $current ]]; then end_group "$current"; fi
    if ((${#jobs[@]})); then
        kill "${jobs[@]}" 2> /dev/null
        # By pid, never a bare wait: when a signal to the whole process group has ended a job at the same
        # moment, bash may still list it as running and waits for it for ever, deaf to TERM and with the lock.
        wait "${jobs[@]}" 2> /dev/null
    fi
    [[ -n $complete ]] || missed+=("the run ended early, in $step (exit code $status)")
    echo
    if [[ -n $complete ]]; then echo "SERVER COMPLETE $mode"; fi
    if ((${#missing[@]})); then printf 'NOT MEASURED %s\n' "${missing[@]}"; fi
    if ((${#missed[@]})); then
        printf 'MISSED %s\n' "${missed[@]}"
        exit $((status == 0 ? 1 : status))
    fi
    if ((${#missing[@]})); then exit 1; fi
    if [[ -n $dry ]]; then
        echo "SERVER OK $mode: the data of a dry run"
        echo 'DRY RUN: not evidence'
    else
        echo "SERVER OK $mode"
    fi
    exit 0
}
# What fails a real run is only a line DRY in a dry run: a speed, the budget against the peak, a
# missing log of vLLM.
not_dry() {
    if [[ -n $dry ]]; then echo "DRY $1 (not judged: a dry run)"; else missed+=("$1"); fi
}
trap finish EXIT
trap 'exit 143' TERM INT HUP

# check NAME COMMAND...  with its output in NAME.log. `passed` says how it went.
check() {
    local name=$1 status=0
    shift
    step=$name passed=1
    echo "--- $name"
    # shellcheck disable=SC2016
    attend bash -c 'set -o pipefail; "${@:2}" 2>&1 | tee "$1"' check "$out/$name.log" "$@" || status=$?
    if [[ $status != 0 ]]; then
        echo "MISSED $name (exit code $status)"
        missed+=("$name")
        passed=''
    fi
}
api=(python3 -B)
metric() {
    "${api[@]}" - "$url" "$1" "$here/../api" 9>&- <<< 'import sys; sys.path.insert(0, sys.argv[3]); import client
v = client.metric(sys.argv[1], sys.argv[2], 5); print(-1 if v is None else int(v))' || echo -1
}

label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
# The cases, before the server has the card.
if [[ $mode == speed ]]; then
    prepare=("speed prompts" "batch_speed prompts")
    if runs_item hit; then prepare+=("speed hit-prompts"); fi
    for what in "${prepare[@]}"; do
        read -r script kind <<< "$what"
        file=$script.json
        if [[ $kind == hit-prompts ]]; then file=hit.json; fi
        attend docker run --rm --init --pull=never --network none "${label[@]}" -v "$ckpt:/ckpt:ro" \
            -e "RLLM_HIT_SWEEP_ROUNDS=${RLLM_HIT_SWEEP_ROUNDS:-1}" -e RLLM_SIZE \
            -v "$here/ref:/ref:ro" -v "$out:/out" "${RLLM_REF_IMAGE:-rllm-ref:5.27.1}" \
            python3 "/ref/$script.py" "$kind" "/out/$file"
    done
fi
step='the build'
if [[ -z ${RLLM_NO_BUILD:-} ]]; then
    attend bash "$here/run.sh" cpu bash -ec '
        for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
            cargo clean --release -p "$p"
        done
        cargo build --release --locked --offline -p rllm-server'
else
    echo 'not built: RLLM_NO_BUILD says this tree was built in this session'
fi

# The memory of the peer card before the server, with what holds it: the server may add nothing to
# it when the state is off or absent.
held=0
if [[ -n $hold_mib ]]; then
    step='the holder of the peer card'
    # Built every time: it is small, and RLLM_NO_BUILD is about rllm-server.
    attend bash "$here/run.sh" cpu bash -ec '
        cuda=/usr/local/cuda/targets/x86_64-linux
        gcc -O2 -Wall -Werror -I"$cuda/include" tools/target/peer-hold.c -o /target/release/peer-hold \
            -L"$cuda/lib/stubs" -lcuda'
    hold=$(docker run -d --rm --init --pull=never --network none "${label[@]}" --gpus "device=$peer_card" \
        -v rllm-target:/target:ro "$image" /target/release/peer-hold "$hold_mib" 9>&-)
    for _ in {1..600}; do
        if docker logs "$hold" 2>&1 9>&- | grep -q '^PEER HOLD ready'; then break; fi
        [[ $(docker inspect -f '{{.State.Running}}' "$hold" 2> /dev/null 9>&-) == true ]] || break
        sleep 0.1
    done
    docker logs "$hold" 2>&1 9>&- | grep '^PEER HOLD' || true
    docker logs "$hold" 2>&1 9>&- | grep -q '^PEER HOLD ready' || {
        docker logs "$hold" >&2 9>&-
        echo "the holder of $hold_mib MiB did not get ready on $peer_card" >&2
        exit 1
    }
    held=$(peer_used) || held=''
    if ! [[ $held =~ ^[0-9]+$ ]]; then missing+=("HOLD memory of the peer card"); held=''; fi
    echo "HOLD peer_MiB=${held:-unknown}" | tee "$out/hold.txt"
fi
peer_idle=$(peer_used) || { peer_idle=''; missing+=("first idle memory sample of the peer card"); }
peer_before=$(peer_used) || { peer_before=''; missing+=("second idle memory sample of the peer card"); }
echo "the peer card uses ${peer_before:-unknown} MiB before the server"
# Both cards each second and the peer card each 100 ms, for its peak,
# from before the server starts until the script ends.
cards=(--query-gpu=timestamp,memory.used,temperature.gpu,clocks.sm,power.draw --format=csv,noheader,nounits)
nvidia-smi -i "$card" "${cards[@]}" -l 1 > "$out/card-main.txt" 2> "$out/card-main.err" 9>&- &
jobs+=($!)
nvidia-smi -i "$peer_card" "${cards[@]}" -l 1 > "$out/card-peer.txt" 2> "$out/card-peer.err" 9>&- &
jobs+=($!)
peer_start=$(date +%s.%N)
nvidia-smi -i "$peer_card" --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 100 \
    > "$out/peer-100ms.txt" 2> "$out/peer-100ms.err" 9>&- &
jobs+=($!)

step='the start of the server'
started=$SECONDS
id=$(docker run -d --rm --init --pull=never --network host "${label[@]}" "${gpus[@]}" "${pass[@]}" \
    -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" "$image" \
    "$binary" /ckpt /manifest --listen "127.0.0.1:$port" "${flags[@]}" 9>&-)
docker logs -f "$id" > "$out/server.log" 2>&1 9>&- &
logger=$!
jobs+=("$logger")
# The container is gone with its end, so its code has to be asked for before.
docker wait "$id" > "$out/exit" 2> /dev/null 9>&- &
waiter=$!
jobs+=("$waiter")

if [[ $mode == refuse ]]; then
    # It has to end by itself, before it is ready, with a line that says why.
    step='the refusal of the server'
    while ! [[ -s $out/exit ]] && kill -0 "$waiter" 2> /dev/null; do
        if "${api[@]}" -c "import urllib.request; urllib.request.urlopen('$url/health', timeout=2)" 2> /dev/null 9>&-; then
            missed+=("the server got ready with: ${flags[*]}")
            break
        fi
        if ((SECONDS - started > ${RLLM_LOAD_TIMEOUT:-900})); then
            missed+=("the server neither got ready nor ended within ${RLLM_LOAD_TIMEOUT:-900} s")
            break
        fi
        sleep 1
    done
    if ! [[ -s $out/exit ]] && kill -0 "$waiter" 2> /dev/null; then docker kill "$id" > /dev/null 2>&1 9>&- || true; fi
    wait "$waiter" "$logger" 2> /dev/null || true
    sleep 1
    code=$(cat "$out/exit" 2> /dev/null || true)
    echo "the server ended with ${code:-no code} after $((SECONDS - started)) s"
    tail -n 5 "$out/server.log"
    if [[ ${code:-0} == 0 ]]; then missed+=("the server did not end with an error: ${code:-no code}"); fi
    said=$(grep -iE "${RLLM_REFUSE_RE:-reserve}" "$out/server.log" || true)
    if [[ -n $said ]]; then
        echo "REFUSED: $said"
    else
        missed+=("no line of the server matches '${RLLM_REFUSE_RE:-reserve}'")
    fi
    busy=$(on_cards)
    if [[ -n $busy ]]; then missed+=("processes left on the cards: $busy"); fi
    complete=1
    exit 0
fi

# The process below the init of the container. /proc lets everyone read what it uses.
server_pid() {
    local init
    init=$(docker inspect -f '{{.State.Pid}}' "$id" 2> /dev/null 9>&-) || return 0
    pgrep -P "$init" 2> /dev/null | sed -n 1p || true
}
anon() {
    local kib
    kib=$(sed -n 's/^RssAnon:[^0-9]*\([0-9]*\).*/\1/p' "/proc/${1:-none}/status" 2> /dev/null) || true
    echo $((${kib:-0} / 1024))
}

echo "waiting for $url/health"
until "${api[@]}" -c "import urllib.request; urllib.request.urlopen('$url/health', timeout=2)" 2> /dev/null 9>&-; do
    # An end before `docker wait` began leaves no code, only a waiter that is gone.
    if [[ -s $out/exit ]] || ! kill -0 "$waiter" 2> /dev/null; then
        sleep 1
        cat "$out/server.log" >&2
        echo "the server ended with $(cat "$out/exit")" >&2
        exit 1
    fi
    if ((SECONDS - started > ${RLLM_LOAD_TIMEOUT:-900})); then
        tail -20 "$out/server.log" >&2
        echo 'the server does not get ready' >&2
        exit 1
    fi
    sleep 2
done
echo "ready after $((SECONDS - started)) s"
# The log may come a little later than the answer.
runs=''
for _ in {1..50}; do
    runs=$(sed -n 's/^ready on .*, keys and values in //p' "$out/server.log")
    if [[ -n $runs ]]; then break; fi
    sleep 0.1
done
grep -E '^(KV:|KV arrays|prefix cache:|ready on)' "$out/server.log" || true
if [[ $runs != "$asked" ]]; then
    echo "WRONG KV FORMAT: the server says '$runs', asked for $asked" >&2
    exit 1
fi
pid=$(server_pid)
anon_loaded=$(anon "$pid")
echo "$anon_loaded" > "$out/anon-loaded.txt"
# /metrics as it is now, into a file.
keep_metrics() {
    "${api[@]}" -c "import urllib.request, sys
sys.stdout.write(urllib.request.urlopen('$url/metrics', timeout=10).read().decode())" > "$1" 9>&- \
        || missed+=("/metrics could not be read into $(basename "$1")")
}
# The labels of rllm:front_state at 1 in a kept /metrics, joined by commas: one from
# a server that is right, none when it has no such line.
state_in() {
    awk '/^rllm:front_state[{]/ && $NF + 0 == 1 && match($0, /state="[^"]*"/) {
        s = s (s == "" ? "" : ",") substr($0, RSTART + 7, RLENGTH - 8) } END { print s }' "$1" 2> /dev/null || true
}
# The state that the server reports at NAME of the run, held to the one waited for.
held_to_state() {
    local got
    got=$(state_in "$2")
    echo "FRONT STATE $1: ${got:-none}, expected $expect_state"
    if [[ -z $got ]]; then
        missed+=("/metrics has no rllm:front_state $1")
    elif [[ $got != "$expect_state" ]]; then
        missed+=("the server reports rllm:front_state $got $1, expected $expect_state")
    fi
}
# What the server read on its own before it was ready does not count.
keep_metrics "$out/metrics-from.txt"
grep -E '^rllm:front_(up|layers|state)[{ ]' "$out/metrics-from.txt" || true
held_to_state 'once ready' "$out/metrics-from.txt"
# Whether it reads images, by /metrics, and what its encoder takes of the second card, by its own line at the start and never
# typed in here. /metrics of a server without an encoder has no line rllm:image_*.
images=off
if grep -q '^rllm:image_encoder_up[{ ]' "$out/metrics-from.txt"; then images=on; fi
said=$("${api[@]}" "$here/ref/soak.py" encoder "$out/server.log" 2>&1) \
    || { missed+=("the line of the image encoder: ${said##*$'\n'}"); said='where=wrong mib=0'; }
echo "IMAGES $images $said"
case $said in
    'where=second mib='*) encoder_mib=${said##*mib=} peer_limit=$((peer_limit + encoder_mib)) ;;
    'where=main '*) ;;
    *) if [[ $images == on ]]; then missed+=("the server reads images and does not say what its encoder takes ($said)"); fi ;;
esac
# How the speed is judged: by what the server reports, not by what was asked.
state=$(state_in "$out/metrics-from.txt")
live=''
if [[ $state == live ]]; then live=1; fi
grep -iE 'front' "$out/server.log" | head -n 20 || true
# The line of the choice, printed once before the model is loaded.
select=$(grep -m 1 '^front select: state=' "$out/server.log" || true)
if [[ $expect == one ]]; then
    if [[ $select != 'front select: state=off' ]]; then
        missed+=("with --single-gpu the line of the choice is 'front select: state=off', not '${select:-none}'")
    fi
elif [[ -z $select ]]; then
    if [[ -z $peer ]]; then missed+=("no line 'front select:' in server.log"); fi
elif [[ $expect_state == live ]]; then
    chosen=$(sed -n 's/^front select: .* chosen=\([^ ]*\).*/\1/p' <<< "$select")
    if [[ $chosen != "$peer_card" ]]; then missed+=("the server chose ${chosen:-nothing} as its second card, not $peer_card"); fi
fi
# One line per second: used memory of the card, memory of the server that is not a file, available
# memory of the host, and used memory of the peer card, all in MiB; then the time, seconds since
# 1970 (to set the memory against the sends of hit). Ends with the script, however that
# ends. RssAnon once the server is ready, MiB, is in anon-loaded.txt.
sample() {
    local main_mib peer_mib
    while kill -0 "$$" 2> /dev/null; do
        main_mib=$(timeout -k 5 30 nvidia-smi -i "$card" --query-gpu=memory.used --format=csv,noheader,nounits) || main_mib=unknown
        peer_mib=$(peer_used) || peer_mib=unknown
        echo "$main_mib" \
            "$(anon "$pid")" "$(awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo)" \
            "$peer_mib" "$(date +%s.%N)"
        sleep 1
    done
}
sample > "$out/memory.txt" 9>&- &
jobs+=($!)

# ask NAME SCRIPT ARGUMENTS...  one of tools/api
ask() {
    local name=$1 script=$2
    shift 2
    check "$name" "${api[@]}" "$here/../api/$script.py" --url "$url" "$@"
}
case $mode in
    smoke)
        ask question measure_sessions --lines 60 --gen 200 --json "$out/question.json"
        # Stopped while it reads or draws: more than the two seconds it has to finish.
        step='the request to stop in'
        "${api[@]}" "$here/../api/measure_sessions.py" --url "$url" --lines 2450 --gen 20000 \
            --json "$out/cut-off.json" > "$out/cut-off.log" 2>&1 9>&- &
        jobs+=($!)
        for _ in {1..300}; do
            used=$(metric rllm:kv_pages_used)
            if ((used > 100)); then break; fi
            sleep 0.1
        done
        echo "stopping with $used KV pages in use"
        if ((used <= 100)); then missed+=("a request to stop in"); fi
        ;;
    api)
        # Whether the sessions fit, before anything takes its time.
        IFS=, read -ra runs <<< "$tokens"
        fits=()
        for n in "${!runs[@]}"; do
            read -ra lengths <<< "${runs[n]}"
            ask "pages-$((n + 1))" kv_pages --log "$out/server.log" --gen "$gen" "${lengths[@]}"
            fits[n]=$passed
        done
        mkdir "$out/replies"
        cp "${RLLM_REPLIES:-$gate/api/replies.json}" "$out/replies/replies.json"
        more=${RLLM_REPLIES_MORE:-$(newest witness-more)}
        for name in replies-more.json load.json; do
            if [[ -n $more && -f $more/$name ]]; then
                cp "$more/$name" "$out/replies/"
            else
                missed+=("recorded answers: no $name in '${more:-$results/witness-more.*}', its cases were not checked")
            fi
        done
        ask recorded compare_replies --replies "$out/replies/replies.json" --images "$images"
        # KV is back within a second, also from a prompt of 88,000 tokens that is being read.
        ask functions functional_check --cancel-wait 1 "${cut[@]}"
        ask turns multi_turn --record "$out/turns.json"
        for n in "${!runs[@]}"; do
            read -ra lengths <<< "${runs[n]}"
            name=sessions-$((n + 1))
            if [[ -n ${fits[n]} ]]; then
                ask "$name" measure_sessions --tokens "${lengths[@]}" --gen "$gen" --json "$out/$name.json"
            else
                missed+=("$name: not run, too few KV pages")
            fi
        done
        # A second time, after all that has filled the store and emptied it again.
        ask turns-again multi_turn --record "$out/turns-again.json"
        check metrics "${api[@]}" -c "import urllib.request
print(urllib.request.urlopen('$url/metrics', timeout=5).read().decode())"
        if [[ $(metric rllm:prefix_cache_failed) != 0 ]]; then missed+=("the kept prefixes failed"); fi
        echo "stopping with $(($(metric rllm:prefix_cache_bytes) >> 20)) MiB of kept prefixes"
        ;;
    speed)
        mkdir "$out/answers" "$out/batch-answers"
        # Every request of the tools, for front_metrics.py.
        sent=(--sent "$out/sent.jsonl")
        cold=()
        if [[ ${RLLM_PREFIX:-off} == on ]]; then cold=(--cold); fi
        clients_ok=1
        for item in "${items[@]}"; do
            passed=''
            case $item in
                turns)
                    if [[ ${RLLM_PREFIX:-off} == on ]]; then
                        missed+=("turns: the replay needs a server that keeps nothing, not run")
                    elif [[ -n $turns ]]; then
                        cp "$turns" "$out/turns-replayed.json"
                        ask turns multi_turn --replay "$out/turns-replayed.json"
                    else
                        missed+=("turns: no turns.json of an api run")
                    fi
                    ;;
                r6)
                    # What two runs have to share to be compared by their KV format alone.
                    setup="card=$card state=${state:-none} visible=$visible hold=${hold_mib:-0} binary=$binary flags="
                    for ((i = 0; i < ${#flags[@]}; i++)); do
                        if [[ ${flags[i]} == --kv-format ]]; then ((i += 1)); else setup+=" ${flags[i]}"; fi
                    done
                    check r6 "${api[@]}" "$here/ref/speed.py" http "$out/speed.json" --url "$url" \
                        --engine rllm --answers "$out/answers" "${sent[@]}" "${cold[@]}" --setup "$setup"
                    ;;
                batch)
                    check batch "${api[@]}" "$here/ref/batch_speed.py" http "$out/batch_speed.json" --url "$url" \
                        --engine rllm --answers "$out/batch-answers" --rounds "$rounds" "${sent[@]}"
                    ;;
                pairs)
                    if [[ -n $live ]]; then
                        check pairs "${api[@]}" "$here/ref/speed.py" pairs "$out/speed.json" --url "$url" \
                            --engine rllm --answers "$out/answers" "${sent[@]}"
                    else
                        missed+=("pairs: not run, they need two cards and the server reports ${state:-no state}")
                    fi
                    ;;
                batch-pairs)
                    if [[ -n $live ]]; then
                        check batch-pairs "${api[@]}" "$here/ref/batch_speed.py" pairs "$out/batch_speed.json" \
                            --url "$url" --engine rllm --answers "$out/batch-answers" --rounds "$rounds" "${sent[@]}"
                    else
                        missed+=("batch-pairs: not run, they need two cards and the server reports ${state:-no state}")
                    fi
                    ;;
                hit)
                    if [[ ${RLLM_PREFIX:-off} == on ]]; then
                        check hit "${api[@]}" "$here/ref/speed.py" hit "$out/hit.json" --url "$url" --engine rllm "${sent[@]}" \
                            --pid "$pid"
                    else
                        missed+=("hit: hit then continue needs RLLM_PREFIX=on, not run")
                    fi
                    ;;
            esac
            if [[ -z $passed ]]; then clients_ok=''; fi
        done
        ;;
esac

step='the end of the server'
# The counts of front_metrics.py hold only once no request runs or waits: a cut client may leave
# one in the server for a moment.
for _ in {1..300}; do
    if (($(metric vllm:num_requests_running) <= 0 && $(metric vllm:num_requests_waiting) <= 0)); then break; fi
    sleep 0.1
done
keep_metrics "$out/metrics-end.txt"
grep -E '^rllm:front_' "$out/metrics-end.txt" || true
held_to_state 'at the end' "$out/metrics-end.txt"
if [[ -n $live && $(metric rllm:front_up) != 1 ]]; then missed+=("rllm:front_up is not 1 at the end: the front died"); fi
echo '--- stop'
stopping=$SECONDS
attend docker stop -t 90 "$id" > /dev/null || true
wait "$waiter" "$logger" || true
code=$(cat "$out/exit")
took=$((SECONDS - stopping))
echo "the server ended with ${code:-no code} after $took s"
if [[ $code != 0 ]]; then missed+=("the end of the server: exit code ${code:-unknown}"); fi
# Nobody was left to wait for, except in smoke, where it waits two seconds.
if ((took > 20)); then missed+=("the end of the server took $took s"); fi
if [[ -n $hold ]]; then
    # The holder is no process that the server left.
    docker stop -t 10 "$hold" > /dev/null 2>&1 9>&- || docker kill "$hold" > /dev/null 2>&1 9>&- || true
    hold=''
fi
for _ in {1..10}; do
    busy=$(on_cards)
    [[ -n $busy ]] || break
    sleep 1
done
if [[ -n $busy ]]; then missed+=("processes left on the cards: $busy"); fi
# How long the model took to give back its memory, which has to end within 10 seconds.
grep -E '^(PEAK |the model gave)' "$out/server.log" || true
if grep -E 'panicked|failed, prompt|does not end' "$out/server.log"; then missed+=("errors in server.log"); fi

if grep -qw unknown "$out/memory.txt"; then missing+=("server memory samples: nvidia-smi failed"); fi
read -r vram ram left peer_vram < <(awk 'NF != 5 || $1 !~ /^[0-9]+$/ || $4 !~ /^[0-9]+$/ {next}
    $1 > vram {vram = $1} $2 > ram {ram = $2}
    !left || $3 < left {left = $3} $4 > peer {peer = $4}
    END {print vram + 0, ram + 0, left + 0, peer + 0}' "$out/memory.txt") || missing+=("no memory.txt")
if ((vram == 0 || ram == 0)); then
    missing+=("server memory samples")
else
    echo "Peak VRAM $vram MiB. Peak memory of the server $ram MiB, $anon_loaded when loaded. Least RAM available $left MiB (1 s samples)"
fi
if ((ram - anon_loaded > store_limit)); then
    if [[ ${RLLM_HOST_LIMIT:-} == info ]]; then
        echo "HOST LIMIT (information, not a criterion of this run): $((ram - anon_loaded)) MiB above what it has when loaded, the limit is $store_limit"
    else
        missed+=("host memory: $((ram - anon_loaded)) MiB above what it has when loaded, the limit is $store_limit")
    fi
fi
# Keep a real 0 distinct from a file without a memory reading. Include start and stop.
samples_ok=1 peer_low=''
for sampler in "${jobs[@]:0:3}"; do
    if ! kill -0 "$sampler" 2>/dev/null; then
        missing+=("a card sampler stopped before the end")
        samples_ok=''
        break
    fi
done
for name in card-main card-peer peer-100ms; do
    if [[ $name == peer-100ms ]]; then
        read -r lines low high < <("${api[@]}" -c 'import math, sys
sys.path.insert(0, sys.argv[1])
from soak import number, smi_time
rows = (line.split(",") for line in open(sys.argv[2], encoding="utf-8", errors="replace"))
used = [number(f[1]) for f in rows if len(f) == 2 and smi_time(f[0]) is not None and number(f[1]) is not None]
if used: print(len(used), math.floor(min(used)), math.ceil(max(used)))' "$here/ref" "$out/$name.txt") || lines=0
    else
        read -r lines low high < <(awk -F', *' '$2 ~ /^[0-9]+$/ {
            if (!n || $2 + 0 < lo) lo = $2 + 0
            if (!n || $2 + 0 > hi) hi = $2 + 0
            n++
        } END {print n+0, lo, hi}' "$out/$name.txt") || lines=0
    fi
    echo "SAMPLES $name: $lines lines"
    if ((lines == 0)); then
        missing+=("no memory samples in $name.txt")
        samples_ok=''
        continue
    fi
    if [[ $name == card-main ]]; then
        if ((high > vram)); then vram=$high; fi
    else
        if ((high > peer_vram)); then peer_vram=$high; fi
        if [[ -z $peer_low ]] || ((low < peer_low)); then peer_low=$low; fi
    fi
done
if ((lines > 0)); then
    dense=$("${api[@]}" "$here/ref/soak.py" samples "$out/peer-100ms.txt" --least-rate 8 --most-gap 1 --start "$peer_start" 9>&-) \
        || missed+=("the samples of 100 ms of the peer card are too few: ${dense#SAMPLES }")
    echo "$dense"
fi
if ((vram > vram_limit)); then missed+=("VRAM: $vram MiB, the limit is $vram_limit"); fi
if ((peer_vram > peer_limit)); then missed+=("VRAM of the peer card: $peer_vram MiB, the limit is $peer_limit"); fi
if [[ -n $live ]] && ((peer_vram == 0)); then missing+=("memory of the live peer card"); samples_ok=''; fi
if [[ -n $samples_ok ]]; then
    echo "PEAK main_MiB=$vram peer_MiB=$peer_vram" | tee "$out/peaks.txt"
else
    echo "PEAK NOT MEASURED" | tee "$out/peaks.txt"
fi
case $state in
    off | absent)
        if ! [[ $peer_idle =~ ^[0-9]+$ && $peer_before =~ ^[0-9]+$ && -n $samples_ok ]]; then
            missing+=("idle peer card before and during the run")
        else
            tolerance=$((peer_idle > peer_before ? peer_idle - peer_before : peer_before - peer_idle))
            echo "IDLE peer tolerance $tolerance MiB from two idle samples $peer_idle and $peer_before MiB"
            if ((peer_vram > peer_before + tolerance || peer_low < peer_before - tolerance)); then
                changed=$peer_vram
                if ((peer_low < peer_before - tolerance)); then changed=$peer_low; fi
                missed+=("the peer card went from $peer_before to $changed MiB, and the server reports $state")
            fi
        fi
        if grep -qiF "$peer_card" "$out/server.log"; then missed+=("server.log names the peer card $peer_card, and the server reports $state"); fi
        ;;
esac
if [[ -n $live ]]; then
    # What the server says the band will need on the peer card, when it starts: only the
    # chosen card has a line "front budget:". With a holder, the band is the card less the holder.
    band=unknown
    if [[ -n $samples_ok && -n $held ]]; then band=$((peer_vram - held)); fi
    budget=$(grep -ioE "${RLLM_BUDGET_RE:-^front budget:[^0-9]*[0-9][0-9,]* ?MiB}" "$out/server.log" \
        | sed -n 1p | grep -oE '[0-9][0-9,]* ?MiB' | tr -dc '0-9' || true)
    # The line is about the band alone. With the encoder beside it: 13,632 MiB for a measured peak of 13,528,
    # so the sum is still no lower than the peak.
    if [[ -n $budget ]]; then budget=$((budget + encoder_mib)); fi
    echo "BUDGET peer_MiB=${budget:-none} peak_MiB=$band${hold_mib:+ (the peak of the card $peer_vram less HOLD $held)}$( ((encoder_mib)) && echo ", $encoder_mib of it for the image encoder" || true)" \
        | tee -a "$out/peaks.txt"
    if [[ $budget_check == 1 ]]; then
        if [[ -z $budget ]]; then
            missed+=("no budget of the peer card in server.log (RLLM_BUDGET_RE)")
        elif [[ $band == unknown ]]; then
            echo "BUDGET NOT MEASURED: missing memory samples"
        elif ((budget < band || budget > band + 600)); then
            not_dry "budget of the peer card $budget MiB, the peak was $band: it has to lie between it and 600 MiB above"
        fi
    else
        echo "BUDGET NOT judged: RLLM_BUDGET_CHECK=0 turns off the check of the budget against the peak"
    fi
    replayed=()
    if [[ -f $out/turns-replayed.json ]]; then replayed=(--turns "$out/turns-replayed.json"); fi
    sent_rows=()
    if [[ -f $out/sent.jsonl ]]; then sent_rows=(--sent "$out/sent.jsonl"); fi
    requests=()
    # --sent includes warm-ups. The replay has a count only after its last answer.
    # api also sends cancellations and rejected requests with no complete client log.
    if [[ $mode == speed && -n ${clients_ok:-} && ${#items[@]} -gt 0 ]]; then
        if count=$("${api[@]}" -c 'import json, sys
from pathlib import Path
root, *items = sys.argv[1:]
count = 0
if any(item != "turns" for item in items):
    sent = [json.loads(line) for line in (Path(root) / "sent.jsonl").read_text().splitlines() if line.strip()]
    tools = {"r6" if item == "pairs" else "batch" if item == "batch-pairs" else item for item in items if item != "turns"}
    if {row["tool"] for row in sent} != tools or not all(row["prompt"] > 0 for row in sent):
        sys.exit(1)
    count += len(sent)
if "turns" in items:
    if items.count("turns") != 1:
        sys.exit(1)
    turns = json.loads((Path(root) / "turns-replayed.json").read_text(encoding="utf-8"))
    if not turns or f"{len(turns)} turns OK" not in (Path(root) / "turns.log").read_text(encoding="utf-8").splitlines():
        sys.exit(1)
    count += len(turns)
print(count)' "$out" "${items[@]}" 9>&-); then
            requests=(--requests "$count")
        fi
    fi
    check front-metrics "${api[@]}" "$here/ref/front_metrics.py" check "$out/metrics-from.txt" "$out/metrics-end.txt" \
        --state "$expect_state" "${requests[@]}" "${sent_rows[@]}" "${replayed[@]}" ${RLLM_SEED_CHUNKS:+--rest-chunks "$RLLM_SEED_CHUNKS"}
else
    echo "BUDGET none: the server reports ${state:-no state}, no band to hold to a budget; the ceiling only"
fi

if [[ $mode == speed ]]; then
    # RLLM_R6_VLLM may name several logs of vLLM, space apart: the faster number counts at every size.
    read -ra vllm_logs <<< "${RLLM_R6_VLLM:-}"
    r6=()
    for log in "${vllm_logs[@]}"; do r6+=(--vllm "$log"); done
    if runs_item r6; then
        if ((${#kv_base[@]})); then
            echo "R6 in $asked is held to FP8 of this session (RLLM_R6_KV_BASE), and to no other mark"
            against=()
            for log in "${kv_base[@]}"; do against+=(--against-fp8 "$log"); done
            check r6-report "${api[@]}" "$here/ref/speed.py" report "$out/r6.log" "${against[@]}" --kv "$asked"
        elif [[ -n $live && -z $dry ]]; then
            # Two cards: the hard marks, the logs of vLLM held to this session.
            ((${#r6[@]})) || missed+=("R6 is not judged without RLLM_R6_VLLM")
            # Keep the reasons from speed.py apart from the tables for a caller that reads them.
            check r6-report bash -c 'rc=0; "${@:2}" 2>"$1" || rc=$?; cat "$1" >&2; exit "$rc"' _ \
                "$out/r6-report.err" "${api[@]}" "$here/ref/speed.py" report "$out/r6.log" ${RLLM_R6_BEFORE:+"$RLLM_R6_BEFORE"} \
                "${r6[@]}" --marks --kv "$asked"
        elif [[ -z $dry ]]; then
            # One card: the floors against the last R6 of one card.
            check r6-report "${api[@]}" "$here/ref/speed.py" report "$out/r6.log" \
                ${RLLM_R6_BEFORE:+--one-card-before "$RLLM_R6_BEFORE"} --kv "$asked"
        else
            ((${#r6[@]})) || not_dry "R6: no log of vLLM (RLLM_R6_VLLM)"
            check r6-report "${api[@]}" "$here/ref/speed.py" report "$out/r6.log" \
                ${RLLM_R6_BEFORE:+--one-card-before "$RLLM_R6_BEFORE"} "${r6[@]}" --kv "$asked"
        fi
    fi
    if runs_item batch; then
        batch=()
        if [[ -z $live && -z $dry ]]; then
            echo 'ONE CARD: the sessions are not held to vLLM on one card'
        elif [[ -n ${RLLM_BATCH_VLLM:-} ]]; then
            batch=("$RLLM_BATCH_VLLM")
        else
            not_dry "sessions are not judged without RLLM_BATCH_VLLM"
        fi
        check batch-report "${api[@]}" "$here/ref/batch_speed.py" report "$out/batch.log" "${batch[@]}"
    fi
    if runs_item pairs; then
        if [[ -n ${RLLM_ALONE_R6:-} ]]; then
            check pairs-report "${api[@]}" "$here/ref/speed.py" pair-report "$out/pairs.log" --alone "$RLLM_ALONE_R6"
        else
            missed+=("pairs are not judged without RLLM_ALONE_R6, the base of the drift")
        fi
    fi
    if runs_item batch-pairs; then
        if [[ -n ${RLLM_ALONE_BATCH:-} ]]; then
            check batch-pairs-report "${api[@]}" "$here/ref/batch_speed.py" pair-report "$out/batch-pairs.log" --alone "$RLLM_ALONE_BATCH"
        else
            missed+=("batch-pairs are not judged without RLLM_ALONE_BATCH, the base of the drift")
        fi
    fi
    if runs_item hit && [[ -f $out/hit.log ]]; then
        # Without a second card the header turns off no pipe: times and R are not judged. Which it
        # is, the server says (rllm:front_state), not RLLM_PEER_CARD.
        one_card=()
        if [[ -z $live ]]; then one_card=(--one-card); fi
        check hit-report "${api[@]}" "$here/ref/speed.py" hit-report "$out/hit.log" "${one_card[@]}"
    fi
fi
complete=1
