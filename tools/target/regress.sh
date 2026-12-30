#!/usr/bin/env bash
# The regression: R0 the tests without a card, R1 the tests on the card, R2 and R3 the replays and the first tokens
# against the recorded reference, r4.sh the second gate. Run it from a source checkout on the machine with the
# cards. Keep the measured JSON outside the checkout.
# RLLM_CARD="RTX PRO 5000" runs R1 to R3 on the main card, which must be empty. Both cards
# are held to the same baseline.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
. "$here/kv-check.sh"
# The baselines are those of BF16. The GPU tests choose their formats themselves.
export RLLM_KV_FORMAT=bf16
ref=${RLLM_REF_DIR:-$HOME/rllm/ref/20261215-0558}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
out=$(mktemp -d "$HOME/rllm/regress.XXXXXXXX")
echo "Results: $out"
exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another regression is running' >&2; exit 1; }

echo 'R0'
python3 -B "$here/ref/test_measurements.py"
python3 -B "$here/ref/test_store_memory.py"
# The hard marks of the speed, the faults, the soak, and server.sh and soak.sh
# with stand-ins (Linux, which this host is).
python3 -B "$here/ref/test_speed_marks.py"
python3 -B "$here/ref/test_poke.py"
python3 -B "$here/ref/test_soak.py"
python3 -B "$here/ref/test_server_shell.py"
python3 -B "$here/ref/test_kv_scripts.py"
python3 -B "$here/ref/check_second.py" "$here/ref/second"
# Needs numpy and torch, which the reference image has. The host may lack them.
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
for test in fp8_test.py fp4_test.py; do
    docker run --rm --init --network none "${label[@]}" -v "$here/ref:/w:ro" \
        "${RLLM_REF_IMAGE:-rllm-ref:5.27.1}" python3 -B "/w/$test" Codec
done
bash "$here/run.sh" cpu bash -ec '
cargo fmt --all -- --check
# An archive may predate binaries from another checkout in the shared volume.
for p in rllm-runtime rllm-server rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
    cargo clean -p "$p"
    cargo clean --release -p "$p"
done
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo clippy --locked -p rllm-checkpoint --features live --all-targets -- -D warnings
cargo clippy --locked -p rllm-runtime --features profile-live --all-targets -- -D warnings
cargo test --locked --workspace
cargo build --locked --release -p rllm-runtime --bins
' | tee "$out/cpu.log"
awk '/^test result: ok/ {n+=$4} END {print "R0 passed", n; exit(n<104)}' "$out/cpu.log"

name=${RLLM_CARD:-RTX 5070 Ti}
peer=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep -F "$name" | sed 's/.*, //')
[[ $peer == GPU-* && $peer != *$'\n'* ]] || exit 1
busy=$(nvidia-smi -i "$peer" --query-compute-apps=pid --format=csv,noheader)
[[ -z $busy ]] || { echo "$name busy" >&2; exit 1; }
gpu=(docker run --rm --init --network none "${label[@]}" --gpus "device=$peer" -e RLLM_KV_FORMAT
     -v "$RLLM_SRC:/src:ro" -w /src)
echo "R1 on $name"
# A kernel that waits for ever would hold the card and this script. Docker's client may go while its
# container stays, so the container is killed by its ID. The tests run in every KV format, which takes
# about 2 h 30 min on an RTX PRO 5000. On an RTX 5070 Ti 100 minutes were too few.
limit=${RLLM_R1_TIMEOUT:-14400}
# The tests of images read the vision kit: the weights of the encoder and the reference of vision.py.
kit=${RLLM_VISION_KIT:-$HOME/rllm/vision-kit}
for f in visual.safetensors config.json ref/card/images.json ref/cpu/positions.safetensors; do
    [[ -s $kit/$f ]] || { echo "R1 needs $kit/$f (tools/target/ref/vision.py make)" >&2; exit 1; }
done
# What Transformers says of the layer up to 1,048,576 tokens: 42 MB, made by ref/long_attention.py on the CPU, not in git.
long=${RLLM_LONG_REFERENCE:-$HOME/rllm/long-ref/1m-attention.safetensors}
[[ -s $long ]] || { echo "R1 needs $long (tools/target/ref/long_attention.py)" >&2; exit 1; }
rc=0
# The tests of kept prefixes hash and copy gigabytes on the host, which is slow in a debug build.
# They run after the others, in a release build.
timeout --foreground -k 30 "$limit" "${gpu[@]}" --cidfile "$out/r1.cid" \
    -v rllm-target:/target -v rllm-cargo-registry:/opt/cargo/registry \
    -v "$kit:/kit:ro" -e RLLM_VISION_KIT=/kit -e RLLM_VISION_CONFIG=/kit/config.json \
    -v "$ref:/text-ref:ro" -e RLLM_TEXT_REF=/text-ref \
    -v "$long:/long-ref.safetensors:ro" -e RLLM_LONG_REFERENCE=/long-ref.safetensors \
    -e CARGO_TARGET_DIR=/target "$image" bash -ec '
# replay_of_a_file prints a table for a file of rounds that somebody recorded: a tool, it checks nothing.
skip=(--ignored --test-threads=1 --skip gpu_pair_ --skip full_scale_ --skip gpu_time --skip governor::tests::replay_of_a_file)
cargo test --locked --offline --workspace --exclude rllm-text --exclude rllm-server \
    -- "${skip[@]}" --skip tests::reuse::
cargo test --release --locked --offline -p rllm-runtime --lib tests::reuse:: -- "${skip[@]}"
cargo test --release --locked --offline -p rllm-server --test gpu -- "${skip[@]}"
' | tee "$out/gpu.log" || rc=$?
if (( rc )); then
    if [[ -s $out/r1.cid ]]; then docker kill "$(< "$out/r1.cid")" > /dev/null 2>&1 || true; fi
    if (( rc == 124 || rc == 137 )); then echo "R1 did not end within $limit s" >&2; fi
    exit "$rc"
fi
awk '/^test result: ok/ {n+=$4} END {print "R1 passed", n; exit(n<25)}' "$out/gpu.log"

echo 'R2'
echo "666b1fd273af586fd51d88364af0c520ae4905c8f410f473857a3359e972b34a  $ref/tolerance.json" | sha256sum -c -
(cd "$ref" && sha256sum --quiet -c "$here/ref/20261215-0558.sha256")
test -s "$manifest/placement.json"
replay() {
    local name=$1
    shift
    "${gpu[@]}" -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$ref:/ref:ro" \
        -v "$manifest:/manifest:ro" -v "$out:/out" "$image" "/target/release/rllm-$name" \
        "$@" --summary "/out/$name.json" | tee "$out/$name.log"
}
replay loader --checkpoint /ckpt --manifest-dir /manifest --ref-dir /ref --window-layers 8
replay smoke-gemm --self-test --checkpoint /ckpt --ref-dir /ref --layers "$(seq -s, 0 39)"
for block in text decoder attention ple; do
    replay "replay-$block" /ckpt /ref
done
kv_ran "$out/replay-attention.log"
python3 "$here/ref/compare.py" "$out" "$here/ref/baseline.json"

echo R3
bash "$here/first-token.sh" "$peer"
bash "$here/r4.sh" "$peer"

# The two full-length traces require the resident model. The profile script
# takes its own lock and builds into /target/profile, leaving R0-R4 intact.
if [[ $name == *"RTX PRO 5000"* ]]; then
    flock -u 9
    bash "$here/profile-long.sh" "$peer" check
fi

# Decode steps with several rows are held to tolerance.json itself, inside the replay. Their
# reference read the prompts one token at a time too (row_reference.py): a whole prompt at once
# adds up in another order. Last, so that a failure here does not hide the others.
echo 'R2 rows'
rows=${RLLM_ROWS_REF_DIR:-$ref-rows}
(cd "$rows" && sha256sum --quiet -c "$here/ref/20261215-0558-rows.sha256")
"${gpu[@]}" -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$rows:/ref:ro" "$image" \
    /target/release/rllm-replay-rows /ckpt /ref | tee "$out/rows.log"
kv_ran "$out/rows.log"
grep -q '^ROWS_OK layers=40 rows=234 ' "$out/rows.log"
