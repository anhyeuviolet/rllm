#!/usr/bin/env bash
# First program of the rllm container (Dockerfile.runtime). Starts the server and decides what its
# end means. Docker's restart policy sees only the end of the container, not why it ended:
#
#   the server ended by itself with ...      this script
#   a code that a restart cannot cure        keeps the container up without a server ("parked"):
#                                            nothing listens, no card is used, no restart
#   any other error, also a kill             ends with that code, and `restart: unless-stopped`
#                                            starts it again. The fifth such end within 30 minutes
#                                            parks as well, so that nothing loops for ever
#   0 without being asked to stop            as an error: a service does not end by itself
#
# `docker stop` (TERM) goes to the server, and its code is the code of the container. A parked
# container ends at once on TERM with the code of the server. `docker restart` tries again.
#
#   entrypoint.sh SERVER_ARGUMENTS...
#   entrypoint.sh state     what the container is doing: "running pid=N" or "parked code=N why=..."
#
#   RLLM_PERMANENT_CODES    codes of rllm-server that a restart cannot cure
#   RLLM_KEY_FILE           env file with the line NAME=value of the key; NAME is RLLM_KEY_NAME.
#                           Only that line is read, and its value goes to the server and nowhere else
#   RLLM_LD_TRACE=1         the loader writes what the server opens to $state/ld.* (runtime-libs.sh)
set -uo pipefail

state=${RLLM_STATE_DIR:-/var/lib/rllm}
home=${RLLM_HOME:-/opt/rllm}
binary=$home/rllm-server
# crates/rllm-server/src/exit.rs: 10 wrong flags or settings, 13 checkpoint or manifest wrong, 14 wrong
# answer in the self-check. No card (11), no memory (12), port in use (15) and the rest may pass.
permanent=" ${RLLM_PERMANENT_CODES:-10 13 14} "
most=${RLLM_MOST_FAILURES:-5}
window=${RLLM_FAILURE_WINDOW:-1800}
pause=${RLLM_FAILURE_PAUSE:-10}

if [[ ${1:-} == state ]]; then
    cat "$state/now" 2> /dev/null || echo 'starting'
    exit 0
fi

say() { echo "rllm-entrypoint: $*" >&2; }
# For `entrypoint.sh state`. Whoever reads never sees half a line.
now_is() { echo "$*" > "$state/now.new" && mv -f "$state/now.new" "$state/now"; }

server='' stopping='' signalled=''
# shellcheck disable=SC2317,SC2329  # called by the trap
on_term() {
    stopping=1 signalled=1
    if [[ -n $server ]]; then kill -TERM "$server" 2> /dev/null; fi
}
trap on_term TERM INT
# Waits so many seconds, or until TERM. In steps, because a signal between the test and `wait` would
# otherwise be noticed only at the end.
pause_for() {
    local i
    for ((i = 0; i < $1; i++)); do
        [[ -z $stopping ]] || return 0
        sleep 1 &
        wait "$!"
    done
}

# Stays up without a server until TERM. $1 is the code, the rest says why.
park() {
    local code=$1
    shift
    rm -f "$state/failures"
    now_is "parked code=$code why=$*"
    say "PARKED code=$code: $*. No restart. Look at the lines above, then recreate or restart the container"
    server=''
    while [[ -z $stopping ]]; do pause_for 86400; done
    exit "$code"
}

rm -f "$state/now"

# The binary is the one that the image was labelled with.
want=$(cat "$home/binary.sha256" 2> /dev/null)
got=$(sha256sum "$binary" 2> /dev/null | cut -d' ' -f1)
if [[ -z $got || $got != "$want" ]]; then park 10 "the binary has SHA-256 ${got:-none}, the image was built with ${want:-none}"; fi
export RLLM_BINARY_SHA256=$got

if [[ -n ${RLLM_KEY_FILE:-} ]]; then
    name=${RLLM_KEY_NAME:-NINFER_KEY}
    if [[ ! -r $RLLM_KEY_FILE ]]; then park 10 "cannot read the key file $RLLM_KEY_FILE as uid $(id -u)"; fi
    key=$(sed -n "s/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}$name=//p" "$RLLM_KEY_FILE" | tail -n 1 | tr -d '\r')
    # One pair of quotes around the value, as docker compose reads it.
    case $key in
        \"*\") key=${key#\"} key=${key%\"} ;;
        \'*\') key=${key#\'} key=${key%\'} ;;
    esac
    if [[ -z $key ]]; then park 10 "no line $name=... in $RLLM_KEY_FILE"; fi
    export NINFER_KEY=$key
    unset key
fi

if [[ -n $stopping ]]; then exit 0; fi
if [[ -n ${RLLM_LD_TRACE:-} ]]; then
    rm -f "$state"/ld.*
    LD_DEBUG=files LD_DEBUG_OUTPUT="$state/ld" "$binary" "$@" &
else
    "$binary" "$@" &
fi
server=$!
unset NINFER_KEY
now_is "running pid=$server"
# A TERM between the check above and here found no server to tell.
if [[ -n $stopping ]]; then kill -TERM "$server" 2> /dev/null; fi
# A signal ends `wait` early, and then its code is not that of the server.
while :; do
    signalled=''
    wait "$server"
    code=$?
    [[ -n $signalled ]] || break
done
server=''
now_is "ended code=$code"

if [[ -n $stopping ]]; then
    say "the server ended with $code after TERM"
    exit "$code"
fi
if [[ $permanent == *" $code "* ]]; then park "$code" 'an error that a restart cannot cure'; fi

# When the last failures were, one a line. The file outlives a restart, not a new container.
now=$(date +%s)
{ awk -v from=$((now - window)) '$1 > from' "$state/failures" 2> /dev/null; echo "$now"; } > "$state/failures.new"
mv -f "$state/failures.new" "$state/failures"
count=$(wc -l < "$state/failures")
if ((count >= most)); then park "$code" "$count ends within $window s, the last with code $code"; fi
wait_s=$(((count - 1) * pause))
say "the server ended with $code, end $count of $most within $window s: restart in $wait_s s"
pause_for "$wait_s"
# Docker restarts on any code here; 0 would only mislead who reads it.
exit $((code == 0 ? 1 : code))
