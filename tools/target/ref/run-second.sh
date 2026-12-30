#!/usr/bin/env bash
# The second gate on the RTX 5070 Ti: 64 greedy tokens, forced positions, long prompts, sampling.
# Every part runs twice in fresh processes and must match bit for bit. vLLM must be off: the
# reference keeps the checkpoint in host memory and both do not fit.
#
#   run-second.sh <out dir with template_cases.py output> [greedy] [long] [sampling]
#
# Templates and long prompts come from template_cases.py, vLLM's side from witness_api.py. RLLM_WITNESS_DIR has
# the answers of vLLM that witness.py recorded, default ~/rllm/witness, and RLLM_REF_DIR the first reference.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
ref=${RLLM_REF_DIR:-$HOME/rllm/ref/20261215-0558}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
out=$(realpath "${1:?output directory}")
shift
parts=${*:-greedy long sampling}
card=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep -F 'RTX 5070 Ti' | sed 's/.*, //')
[[ $card == GPU-* && $card != *$'\n'* ]]
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another run holds the card' >&2; exit 1; }
busy=$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "card busy: $busy" >&2; exit 1; }
[[ -z $(docker ps -q --filter name=tiny-rllm) ]] || { echo 'stop the LLM service first' >&2; exit 1; }
(cd "$ref" && sha256sum -c --quiet "$here/20261215-0558.sha256")
run() {
  docker run --rm --init --network none --memory 51g --memory-swap 51g --user "$(id -u):$(id -g)" \
    --gpus "device=$card" -e HOME=/tmp -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v "$HOME/rllm/hf-kernels:/hf:ro" -v "$here:/w:ro" -v "$ckpt:/ckpt:ro" -v "$out:/out" \
    -v "${RLLM_WITNESS_DIR:-$HOME/rllm/witness}:/witness:ro" -v "$ref:/gold:ro" rllm-ref:5.27.1 python3 -u "$@"
}
for part in $parts; do
  for pass in first repeat; do
    mkdir -p "$out/$part-$pass"
    case $part in
      greedy) run /w/reference64.py "/out/$part-$pass" ;;
      long) run /w/reference_long.py /out/long_prompts.json "/out/$part-$pass" ;;
      sampling) run /w/sampling.py /out/greedy-first "/out/$part-$pass" ;;
      *) echo "unknown part $part" >&2; exit 2 ;;
    esac
  done
  diff -qr "$out/$part-first" "$out/$part-repeat" --exclude=long.json
  echo "PART_REPEATED $part"
done
if [[ " $parts " == *" greedy "* ]]; then python3 "$here/check_second.py" "$out/greedy-first"; fi
echo GATE_RECORDED
