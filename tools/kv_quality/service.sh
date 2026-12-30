#!/usr/bin/env bash
# Stops and starts the container tiny-rllm, for run-long.sh, which needs its card for some hours. The container is not removed.
#
#   bash service.sh stop     sets its restart policy to `no`, so that nothing starts it in between, and stops it. The server gets
#                            90 s to end the requests that it has
#   bash service.sh start    starts the same container again. The policy it had is for the caller to set
#
# Another script with the same two words can take its place: RLLM_SERVICE_SWITCH of run-long.sh.
set -u
service=tiny-rllm
case ${1:-} in
    stop) docker update --restart=no "$service" > /dev/null && docker stop -t 90 "$service" > /dev/null && echo "$service is stopped" ;;
    start) docker start "$service" > /dev/null && echo "$service is started" ;;
    *) echo "service.sh: stop or start, not '${1:-}'" >&2; exit 2 ;;
esac
