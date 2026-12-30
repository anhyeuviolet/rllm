#!/usr/bin/env bash
# Rolling 4-layer Tier-2 block gate at CHUNK=2048 on RTX PRO 5000 (Attention + DeltaNet + FP8 MoE).
# Usage: tier2-blocks.sh <GPU UUID> [long_16k|long_64k ...]
# RLLM_KV_FORMAT=fp8 also holds that KV format to the attention blocks, beside BF16, and to every bit
# of BF16 kernels whose keys and values went through it, in prompts and in rows of decode steps.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=${RLLM_SRC:-$(cd "$here/../.." && pwd)}
. "$here/kv-check.sh"
card=${1:?expected GPU UUID}
ref=${RLLM_REF_DIR:-$HOME/rllm/ref/20261215-0558}
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
prompts=("${@:2}")
if (( ! ${#prompts[@]} )); then prompts=(long_16k long_64k); fi

exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo "Another regression is running" >&2; exit 1; }
echo "666b1fd273af586fd51d88364af0c520ae4905c8f410f473857a3359e972b34a  $ref/tolerance.json" | sha256sum -c -
(cd "$gate" && sha256sum --quiet -c "$here/ref/second/gate.sha256")
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "GPU busy: $busy" >&2; exit 1; }

out=$(mktemp -d "$HOME/rllm/tier2.XXXXXXXX")
echo "Tier-2 results: $out"

bash "$here/run.sh" cpu bash -ec '
export CARGO_TARGET_DIR=/target/tier2
for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
    cargo clean --release -p "$p"
done
cargo build --offline --locked --release -p rllm-runtime --features testing --bin rllm-replay-attention --bin rllm-smoke-gemm --bin rllm-replay-rows'

# RLLM_SESSION names the run: whoever started it finds its containers through this label.
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
for name in "${prompts[@]}"; do
    [[ $name == long_16k || $name == long_64k ]] || { echo "invalid prompt: $name" >&2; exit 2; }
    win="$out/win-$name"
    # The same prompt with its last chunk read one token at a time, for the rows of decode steps.
    single="$out/rows-$name"
    mkdir -p "$win" "$single"
    for w in 0 4 8 12 16 20 24 28 32 36; do
        w_end=$((w + 4))
        docker run --rm --init --network none "${label[@]}" --memory 51g --memory-swap 51g \
            --user "$(id -u):$(id -g)" --gpus "device=$card" \
            -e HOME=/tmp -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
            -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            -v "$HOME/rllm/hf-kernels:/hf:ro" -v "$here/ref:/w:ro" -v "$ckpt:/ckpt:ro" \
            -v "$gate:/gate:ro" -v "$ref:/gold:ro" -v "$win:/out" \
            rllm-ref:5.27.1 python3 -u /w/tier2_window.py /gate/long_prompts.json "$name" /out "$w" "$w_end"

        docker run --rm --init --network none "${label[@]}" --gpus "device=$card" \
            -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$win:/ref:ro" -v "$out:/out" \
            -e RLLM_KV_FORMAT "$image" /target/tier2/release/rllm-replay-attention /ckpt /ref \
            --chunk 2048 --layers "$w..$w_end" --summary "/out/${name}_attn_${w}.json" \
            > "$out/${name}_attn_${w}.log" || {
            grep '^MISSED ' "$out/${name}_attn_${w}.log" >&2 && echo 'ONLY LIMITS WERE MISSED' >&2
            exit 1
        }
        kv_ran "$out/${name}_attn_${w}.log"
        grep '^ATTENTION_OK ' "$out/${name}_attn_${w}.log"
        if [[ ${RLLM_KV_FORMAT:-bf16} != bf16 ]]; then
            grep "^KV_FORMAT_OK $RLLM_KV_FORMAT .* judged=[1-9]" "$out/${name}_attn_${w}.log" ||
                { echo "$name layers $w: no output was held to the limit" >&2; exit 1; }
        fi

        # The kernels of decode steps: the last chunk and the cached step, four rows a step.
        docker run --rm --init --network none "${label[@]}" --memory 51g --memory-swap 51g \
            --user "$(id -u):$(id -g)" --gpus "device=$card" \
            -e HOME=/tmp -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
            -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
            -v "$HOME/rllm/hf-kernels:/hf:ro" -v "$here/ref:/w:ro" -v "$ckpt:/ckpt:ro" \
            -v "$gate:/gate:ro" -v "$ref:/gold:ro" -v "$single:/out" \
            rllm-ref:5.27.1 python3 -u /w/tier2_window.py /gate/long_prompts.json "$name" /out "$w" "$w_end" rows
        docker run --rm --init --network none "${label[@]}" --gpus "device=$card" \
            -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$single:/ref:ro" \
            -e RLLM_KV_FORMAT "$image" /target/tier2/release/rllm-replay-rows /ckpt /ref \
            --chunk 2048 --layers "$w..$w_end" > "$out/${name}_rows_${w}.log"
        kv_ran "$out/${name}_rows_${w}.log"
        grep '^ROWS_OK ' "$out/${name}_rows_${w}.log"
        if [[ ${RLLM_KV_FORMAT:-bf16} != bf16 ]]; then
            grep "^KV_FORMAT_OK $RLLM_KV_FORMAT rows cases=[1-9]" "$out/${name}_rows_${w}.log"
        fi

        docker run --rm --init --network none "${label[@]}" --gpus "device=$card" \
            -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$win:/ref:ro" -v "$out:/out" \
            "$image" /target/tier2/release/rllm-smoke-gemm --checkpoint /ckpt --ref-dir /ref \
            --layers "$w,$((w + 1)),$((w + 2)),$((w + 3))" --summary "/out/${name}_mlp_${w}.json" \
            > "$out/${name}_mlp_${w}.log"
        grep '^REPLAY_OK ' "$out/${name}_mlp_${w}.log"

        rm -f "$win/$name/prefill"/layer_*.safetensors "$win/$name/decode"/layer_*.safetensors \
            "$single/$name/prefill"/layer_*.safetensors "$single/$name/decode"/layer_*.safetensors
    done
    rm -f "$win/$name.state.pt" "$single/$name.state.pt"

    python3 - "$out" "$win" "$ref/tolerance.json" "$name" <<'PY'
import json
import re
import sys
from pathlib import Path

out, win, tol_path, name = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
tol = json.loads(tol_path.read_text())["blocks"]
alt = json.loads((win / f"{name}.alt_stats.json").read_text())
assert alt["dropped"] > 10_000, alt

sel_rel_lim = 2.0 * alt["swapped"] / alt["dropped"]
sel_peak_lim = 2.0 * alt["move"]

total_swaps = 0
total_over = 0
max_sel_peak = 0.0
worst_metrics = {}

def track(key, metric):
    cur = worst_metrics.setdefault(key, {"cases": 0, "rel_l2": 0.0, "max_abs_over_max_ref": 0.0})
    cur["cases"] += metric["cases"]
    cur["rel_l2"] = max(cur["rel_l2"], metric["rel_l2"])
    cur["max_abs_over_max_ref"] = max(cur["max_abs_over_max_ref"], metric["max_abs_over_max_ref"])

mlp_map = {
    "experts": "experts.out",
    "shared": "shared_expert.out",
    "gate": "shared_expert.gate",
}

for w in range(0, 40, 4):
    log_text = (out / f"{name}_attn_{w}.log").read_text()
    m = re.search(r"^SELECTION_RAW swaps=(\d+) over_budget=(\d+)$", log_text, re.M)
    if m:
        total_swaps += int(m.group(1))
        total_over += int(m.group(2))
    attn_sum = json.loads((out / f"{name}_attn_{w}.json").read_text())
    for k, v in attn_sum.items():
        if k == "qsa_queries":
            continue
        if k.startswith("kv_format."):  # the replay holds it to a limit of its own
            track(k, v)
            continue
        if k == "self_attn.selection":
            max_sel_peak = max(max_sel_peak, v["max_abs_over_max_ref"])
            continue
        lim = tol[k]["limit"]
        assert v["rel_l2"] <= lim["rel_l2"] and v["max_abs_over_max_ref"] <= lim["max_abs_over_max_ref"], (w, k, v, lim)
        track(k, v)

    mlp_sum = json.loads((out / f"{name}_mlp_{w}.json").read_text())
    for k, v in mlp_sum.items():
        if k in mlp_map:
            lim = tol[mlp_map[k]]["limit"]
            assert v["rel_l2"] <= lim["rel_l2"] and v["max_abs_over_max_ref"] <= lim["max_abs_over_max_ref"], (w, k, v, lim)
            track(mlp_map[k], v)

assert total_over > 10_000, (name, total_over)
sel_share = total_swaps / total_over
assert sel_share <= sel_rel_lim, (name, sel_share, sel_rel_lim)
assert max_sel_peak <= sel_peak_lim, (name, max_sel_peak, sel_peak_lim)

summary = {
    "prompt": name,
    "alt": alt,
    "self_attn.selection": {
        "swaps": total_swaps,
        "over_budget": total_over,
        "share": sel_share,
        "share_limit": sel_rel_lim,
        "peak": max_sel_peak,
        "peak_limit": sel_peak_lim,
    },
    "blocks": worst_metrics,
}
(out / f"{name}_tier2_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
print(f"TIER2_BLOCKS_OK {name}")
PY
    rm -rf "$win"
done
