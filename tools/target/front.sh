#!/usr/bin/env bash
# What reading a prompt on two cards would take: rllm-front on one card, or on two cards at once.
# Each card runs a process of its own and sees itself as device 0, so nothing moves between them.
# The cards must be empty.
#
#   front.sh <GPU UUID> <88k|220k|255k> front K|split K|whole [FLAGS...]
#   front.sh pair <PEER UUID> <MAIN UUID> <88k|220k|255k> K [FLAGS...]
#   front.sh pipe <MAIN UUID> <PEER UUID> <88k|220k|255k> K [FLAGS...]
#   front.sh cards <MAIN UUID> <PEER UUID>
#
# `pipe` and `cards` are one process that sees both cards. `cards` loads
# nothing: rllm-front finds both cards by their UUID and prints them, or refuses. `pipe` reads the
# prompt with the first K layers of every chunk on the peer card; its FLAGS are --alternate,
# --repeat N, --steps N, --tokens N and --probe, and front_pair.py pipe then holds every read of
# the log to the same bits.
#
# FLAGS go to rllm-front: --probe, --keep-prefixes, --repeat N. The prompt is that of
# long_states.py of the same size. `pair` runs `front K` on the peer card and `split K` on the
# main card, loads both, waits until both are READY, then lets both read at the same moment:
# their times are those of two cards that run together. The peer repeats the prompt
# RLLM_PEER_REPEAT times, by default three times as often as the main card, so that it does not
# finish first and leave the main card alone (pick it from the ratio of a first run). With
# --probe it compares the hashes of both (front_pair.py compare). nvidia-smi samples memory,
# temperature and clocks of every card into gpu.csv once a second.
#
# RLLM_KV_FORMAT=fp8 runs it in FP8, and both logs must say so. RLLM_FRONT_BUILT=1 (or RLLM_NO_BUILD=1) skips the
# build: the caller built rllm-front from this very tree.
#
# Codes: 3 the two cards differ, or a read through the pipe differs from one on one card; any
# other one a run failed.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
. "$here/kv-check.sh"
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
usage='front.sh <GPU UUID> <size> front K|split K|whole [FLAGS], front.sh pair <PEER UUID> <MAIN UUID> <size> K [FLAGS], front.sh pipe <MAIN UUID> <PEER UUID> <size> K [FLAGS], or front.sh cards <MAIN UUID> <PEER UUID>'
# The cards a container sees, for each run. One process on two cards sees every card of the
# machine, as ple-speed.sh does, and finds its two by their UUID.
gpus=()
if [[ ${1:-} == cards ]]; then
    main=${2:?$usage} peer=${3:?$usage} size=88k
    shift 3
    cards=("$main" "$peer")
    runs=(cards)
    modes=("cards $main $peer")
    gpus=(all)
elif [[ ${1:-} == pipe ]]; then
    main=${2:?$usage} peer=${3:?$usage} size=${4:?$usage} k=${5:?$usage}
    shift 5
    cards=("$main" "$peer")
    runs=(pipe)
    modes=("pipe $k --main $main --peer $peer")
    gpus=(all)
elif [[ ${1:-} == pair ]]; then
    peer=${2:?$usage} main=${3:?$usage} size=${4:?$usage} k=${5:?$usage}
    shift 5
    cards=("$peer" "$main")
    runs=(peer main)
    modes=("front $k" "split $k")
else
    card=${1:?$usage} size=${2:?$usage} mode=${3:?$usage}
    shift 3
    case $mode in
        front|split) mode="$mode ${1:?$usage}"; shift ;;
        whole) ;;
        *) echo "$usage" >&2; exit 1 ;;
    esac
    cards=("$card")
    runs=(one)
    modes=("$mode")
fi
flags=("$@")
# The peer reads its band in about a third of the time the main card takes for the rest, so it
# repeats the prompt more often and both cards read together until the main card is done.
repeat=1
for ((j = 0; j < ${#flags[@]}; j++)); do
    if [[ ${flags[j]} == --repeat ]]; then repeat=${flags[j + 1]:?--repeat needs a number}; fi
done
peer_repeat=${RLLM_PEER_REPEAT:-$((3 * repeat))}
case $size in 88k|220k|255k) ;; *) echo "$usage" >&2; exit 1 ;; esac
out=$(mktemp -d "$HOME/rllm/front.XXXXXXXX")
echo "Front results: $out"
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another regression or benchmark is running' >&2; exit 1; }
(cd "$gate" && sha256sum --quiet -c "$here/ref/second/gate.sha256")
# `cards` loads nothing, and a UUID that no card has is for rllm-front to refuse, not for nvidia-smi.
if [[ ${runs[0]} != cards ]]; then
    for card in "${cards[@]}"; do
        busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader 9>&-)
        [[ -z $busy ]] || { echo "GPU $card busy: $busy" >&2; exit 1; }
    done
    python3 -B "$here/ref/long_states.py" prompts "$gate" "$out/prompt.json" "$size"
fi

# A session of many runs over one tree builds once and says so with RLLM_FRONT_BUILT=1.
if [[ -z ${RLLM_FRONT_BUILT:-} && -z ${RLLM_NO_BUILD:-} ]]; then
    bash "$here/run.sh" cpu bash -ec '
        for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
            cargo clean --release -p "$p"
        done
        cargo build --release --locked --offline -p rllm-runtime --bin rllm-front' 9>&-
fi
# RLLM_SESSION names the run: whoever started it finds its containers through this label.
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
if [[ ${runs[0]} == cards ]]; then
    # Nothing is loaded and nothing is read: the program names both cards or says which is missing.
    # shellcheck disable=SC2086
    docker run --rm --init --network none "${label[@]}" --gpus "${gpus[0]}" -v rllm-target:/target:ro \
        "$image" /target/release/rllm-front ${modes[0]} 2>&1 9>&- | tee "$out/cards.log"
    exit "${PIPESTATUS[0]}"
fi
nvidia-smi --query-gpu=timestamp,uuid,memory.used,temperature.gpu,clocks.sm,power.draw \
    --format=csv -l 1 > "$out/gpu.csv" 9>&- &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true' EXIT

wait_for=()
if [[ ${#runs[@]} -gt 1 ]]; then wait_for=(--wait-for /out/go); fi
pids=()
for i in "${!runs[@]}"; do
    run_flags=("${flags[@]}")
    # The last --repeat counts.
    if [[ ${runs[$i]} == peer ]]; then run_flags+=(--repeat "$peer_repeat"); fi
    # shellcheck disable=SC2086
    docker run --rm --init --network none "${label[@]}" --gpus "${gpus[$i]:-device=${cards[$i]}}" \
        -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" -v "$out:/out:ro" \
        -e RLLM_KV_FORMAT "$image" /target/release/rllm-front /ckpt /manifest /out/prompt.json \
        ${modes[$i]} "${run_flags[@]}" "${wait_for[@]}" > "$out/${runs[$i]}.log" 2>&1 9>&- &
    pids+=($!)
done
if [[ ${#runs[@]} -gt 1 ]]; then
    # Both loaded and warm, or one of them died on the way.
    began=$SECONDS
    for i in "${!runs[@]}"; do
        until grep -q '^FRONT READY' "$out/${runs[$i]}.log"; do
            if ! kill -0 "${pids[$i]}" 2>/dev/null || (( SECONDS - began > 1800 )); then
                tail -n 20 "$out/${runs[$i]}.log" >&2
                echo "the ${runs[$i]} card did not get ready" >&2
                kill "${pids[@]}" 2>/dev/null || true
                exit 1
            fi
            sleep 1
        done
    done
    touch "$out/go"
fi
failed=0
for i in "${!runs[@]}"; do
    if ! wait "${pids[$i]}"; then
        tail -n 20 "$out/${runs[$i]}.log" >&2
        echo "the ${runs[$i]} run failed" >&2
        failed=1
    fi
done
kill "$sampler" 2>/dev/null || true
[[ $failed == 0 ]] || exit 1
for card in "${cards[@]}"; do
    busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader 9>&-)
    [[ -z $busy ]] || { echo "processes left on $card: $busy" >&2; exit 1; }
done
for run in "${runs[@]}"; do
    kv_ran "$out/$run.log"
    grep -E '^(BAND|RESIDENT|PIPED|FRONT (CARD|MODE|WEIGHTS|HASHES|READ|TOTAL|PEAK|KV|STORE|PEER|FAULT|OK))' "$out/$run.log" | sed "s/^/$run: /"
done
if [[ ${runs[0]} == pipe ]]; then
    python3 -B "$here/ref/front_pair.py" pipe "$out/pipe.log" 2>&1 | tee "$out/compare.txt"
    exit "${PIPESTATUS[0]}"
fi
if [[ ${#runs[@]} -gt 1 && " ${flags[*]} " == *" --probe "* ]]; then
    python3 -B "$here/ref/front_pair.py" compare "$out/peer.log" "$out/main.log" 2>&1 | tee "$out/compare.txt"
    exit "${PIPESTATUS[0]}"
fi
