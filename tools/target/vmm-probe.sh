#!/usr/bin/env bash
# A probe on both cards: can KV pages be mapped while a session decodes?
# Both GPUs must be idle. Loads no model and takes a few minutes.
#
#   bash tools/target/vmm-probe.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
out=$(mktemp -d "$HOME/rllm/vmm.XXXXXXXX")
echo "VMM probe results: $out"

exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another regression or benchmark is running' >&2; exit 1; }
busy=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv,noheader)
[[ -z $busy ]] || { echo "GPUs must be idle: $busy" >&2; exit 1; }

bash "$here/run.sh" cpu bash -ec '
    for p in rllm-cuda rllm-pool; do cargo clean --release -p "$p"; done
    cargo build --release --locked --offline -p rllm-cuda --example vmm_probe'

label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
# The read test needs twice its size: 8 GiB is what 410,000 BF16 tokens take.
for spec in "RTX PRO 5000:8" "RTX 5070 Ti:6"; do
    name=${spec%:*}
    card=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep -F "$name" | sed 's/.*, //' || true)
    [[ $card == GPU-* && $card != *$'\n'* ]] || { echo "cannot identify $name" >&2; exit 1; }
    docker run --rm --init --network none "${label[@]}" --gpus "device=$card" \
        -v rllm-target:/target:ro "$image" \
        /target/release/examples/vmm_probe "${spec#*:}" | tee "$out/${name// /-}.log"
done
