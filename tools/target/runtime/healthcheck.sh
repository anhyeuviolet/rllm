#!/usr/bin/env bash
# Health check of the rllm container: 0 only when /health answers 200 (the image has no curl).
# RLLM_PORT is the port that compose.rllm.yaml gives to --listen.
exec 3<> "/dev/tcp/127.0.0.1/${RLLM_PORT:-18082}" || exit 1
printf 'GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n' >&3
read -r -t 4 _ status _ <&3 || exit 1
echo "/health $status"
[[ $status == 200 ]]
