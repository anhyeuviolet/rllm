#!/usr/bin/env bash
# Which libraries a running rllm server really opened, against the ones that the image brings.
#
#   runtime-libs.sh [CONTAINER]           default tiny-rllm
#   runtime-libs.sh --files DIR           from DIR/maps, trace, mounts and libs (tests)
#
# From two sources: /proc/PID/maps is what is open now; the trace of the loader (a server started with
# RLLM_LD_TRACE=1) also has what was opened and closed again, as NVRTC may do with its builtins.
#
#   IMAGE path       from /opt/rllm/lib, opened
#   DRIVER path      mounted from the host by the container toolkit
#   SYSTEM path      from the Ubuntu below
#   NOT FOUND name   asked for by name and never opened. cudarc tries several names in a row, so
#                    only a name without any opened variant matters
#   UNUSED path      in /opt/rllm/lib and never opened: it does not belong in the image. Exit code 1
set -euo pipefail
dir=/opt/rllm/lib
tmp=''
if [[ ${1:-} == --files ]]; then
    from=${2:?directory}
else
    name=${1:-tiny-rllm}
    tmp=$(mktemp -d)
    trap 'rm -rf "$tmp"' EXIT
    from=$tmp
    now=$(docker exec "$name" /opt/rllm/entrypoint.sh state)
    [[ $now =~ ^running\ pid=([0-9]+)$ ]] || { echo "$name runs no server: $now" >&2; exit 1; }
    pid=${BASH_REMATCH[1]}
    docker exec "$name" cat "/proc/$pid/maps" > "$from/maps"
    docker exec "$name" cat "/proc/$pid/mountinfo" | awk '{print $5}' > "$from/mounts"
    docker exec "$name" bash -c 'cat /var/lib/rllm/ld.* 2> /dev/null || true' > "$from/trace"
    docker exec "$name" find "$dir" -type f > "$from/libs"
fi
[[ -s $from/maps ]] || { echo 'no maps were read' >&2; exit 1; }
if [[ ! -s $from/trace ]]; then
    echo 'NO TRACE: only what is open now is listed. Start the server with RLLM_LD_TRACE=1 for the rest'
fi
opened=$({
    awk '$6 ~ /\.so([.0-9]*)$/ {print $6}' "$from/maps"
    sed -n 's/.*calling init: \(\/[^ ]*\).*/\1/p' "$from/trace"
} | sort -u)
while read -r path; do
    if [[ $path == "$dir"/* ]]; then echo "IMAGE $path"
    elif grep -qxF -- "$path" "$from/mounts"; then echo "DRIVER $path"
    else echo "SYSTEM $path"
    fi
done <<< "$opened" | sort
sed -n 's/.*file=\([^ ]*\) \[[0-9]*\];  *dynamically loaded by.*/\1/p' "$from/trace" | sort -u | while read -r asked; do
    grep -qE "(^|/)${asked##*/}\$" <<< "$opened" || echo "NOT FOUND $asked"
done
unused=0
while read -r path; do
    if ! grep -qxF -- "$path" <<< "$opened"; then
        echo "UNUSED $path"
        unused=1
    fi
done < "$from/libs"
exit "$unused"
