#!/usr/bin/env bash
# The prefix cache at several caps, one server after another on port 18082 (ref/cache_sweep.py says what
# it sends). Both cards must be free; it does not touch port 8082 and starts nothing at the end.
#
#   cache-sweep.sh <soak.json> [cap in GiB ...]     default caps: 16 7 5
#
# RLLM_IMAGE as rllm-service.sh reads it. The rows, the counters of each server and the peak of host
# memory of its container go to ~/rllm/cache-sweep.<random>.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cases=${1:?the soak.json of soak.py}
shift
caps=("$@")
if [[ ${#caps[@]} == 0 ]]; then caps=(16 7 5); fi
unset RLLM_KEY_ENV_FILE RLLM_KEY_NAME NINFER_KEY RLLM_PORT RLLM_HOST RLLM_ALLOW_8082 RLLM_MODEL
out=$(mktemp -d "$HOME/rllm/cache-sweep.XXXXXXXX")
echo "Cache sweep: $out"
finish() {
    local status=$?
    trap - EXIT
    bash "$here/rllm-service.sh" down > /dev/null 2>&1 || true
    exit "$status"
}
trap finish EXIT
trap 'exit 143' TERM INT HUP
for cap in "${caps[@]}"; do
    echo "### cap $cap GiB, $(date -u +%T)"
    RLLM_SERVER_FLAGS="--prefix-cache-gib $cap" bash "$here/rllm-service.sh" up > "$out/up-$cap.log" 2>&1 || {
        tail -n 20 "$out/up-$cap.log"
        exit 1
    }
    docker logs tiny-rllm 2>&1 | grep -E '^prefix cache' || { echo "no line about the prefix cache" >&2; exit 1; }
    key=$(sed -n 's/^NINFER_KEY=//p' "$HOME/rllm/service/up-key.env" | tail -n 1 | tr -d '\r')
    started=$SECONDS
    NINFER_KEY=$key python3 -B "$here/ref/cache_sweep.py" run "$cases" --cap "$cap" --out "$out/rows.jsonl"
    echo "$((SECONDS - started)) s of load"
    NINFER_KEY=$key python3 -B -c 'import os, sys, urllib.request as u
r = u.Request("http://127.0.0.1:18082/metrics", headers={"Authorization": "Bearer " + os.environ["NINFER_KEY"]})
sys.stdout.write(u.urlopen(r, timeout=10).read().decode())' > "$out/metrics-$cap.txt"
    grep -E '^rllm:(prefix_cache_(bytes|cap_bytes|hits_total|failed)|requests_failed_total)' "$out/metrics-$cap.txt"
    group=/sys/fs/cgroup$(cut -d: -f3 "/proc/$(docker inspect -f '{{.State.Pid}}' tiny-rllm)/cgroup")
    echo "container memory now $(($(cat "$group/memory.current") >> 20)) MiB, peak $(($(cat "$group/memory.peak") >> 20)) MiB, anon $(awk '/^anon /{print int($2 / 1048576)}' "$group/memory.stat") MiB"
    bash "$here/rllm-service.sh" down > /dev/null 2>&1
done
python3 -B "$here/ref/cache_sweep.py" report "$out/rows.jsonl" | tee "$out/report.md"
