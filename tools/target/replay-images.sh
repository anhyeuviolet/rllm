#!/usr/bin/env bash
# Holds the text model to references whose prompts have images, with rllm-replay-images: every block from
# its saved input with the limits of the text reference, then the whole model (what enters it to the bit, the tokens where the reference is not near a tie; the drift of
# the layers is printed and has no limit).
#
#   replay-images.sh text     <PEER UUID> <MAIN UUID>    the text reference through the same program: the
#                                                        blocks must give what baseline.json has
#   replay-images.sh images   <PEER UUID> <MAIN UUID>    the reference with images
#   replay-images.sh mistakes <PEER UUID> <MAIN UUID>    one prompt with a mistake put in; each must miss
#   replay-images.sh strip    <PEER UUID> <MAIN UUID>    no reference: prompts with images through the strip on
#                                                        the peer card and on the main card alone leave the same
#                                                        state, and so do prompts with the kept prefixes
#                                                        on and off; the mistakes are in the same run
#
#   RLLM_IMAGE_REF    prompts.json and ref/, made as the header of ref/image_prompts.py says, default ~/rllm/ref-image
#   RLLM_VISION_KIT   ref/card has the vectors of the images, default ~/rllm/vision-kit
#   RLLM_REF_DIR      the text reference, default ~/rllm/ref/20261215-0558
#   RLLM_NO_BUILD=1   the binary in the volume as it is (of a run just before)
#   RLLM_GATE_DIR     strip: the second gate, whose text the prompts are cut from, default ~/rllm/ref4d
#   RLLM_KV_FORMAT    strip: the format of keys and values, default fp8 as the service has it
#   RLLM_STRIP_LONGEST  strip: tokens of the longest prompt, default 88000 of the program
#
# Both cards must be empty. The blocks run on the peer card (the RTX 5070 Ti), which made the references:
# four layers at a time, and for the 2,300 tokens of image_straddle 1.1 GB of logits. About 8 GB
# [estimated]. The whole model runs on the main card and takes about 38 GB there, as the service does.
# Every run goes on after one that misses. A line OK or MISSED for each, and its log beside. A line NOTE
# is something to look into and never a verdict: the tokens of image_straddle, its attention blocks cut at
# 2,048 tokens, a layer that drifts over 10 times as far as the variant alt of the reference.
# strip loads one model of the service: 38 GB on the main card and about 12 GB on the peer card [estimated].
# Codes: 3 something does not hold; 4 (strip) nothing missed, but a case did not happen; any other one: a run
# did not finish, which is no verdict.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export RLLM_SRC=$(cd "$here/../.." && pwd)
what=${1:?text, images, mistakes or strip}
peer=${2:?expected the UUID of the peer card}
main=${3:?expected the UUID of the main card}
case $what in text | images | mistakes | strip) ;; *) echo "unknown: $what" >&2; exit 2 ;; esac
images=${RLLM_IMAGE_REF:-$HOME/rllm/ref-image}/ref
card=${RLLM_VISION_KIT:-$HOME/rllm/vision-kit}/ref/card
text=${RLLM_REF_DIR:-$HOME/rllm/ref/20261215-0558}
manifest=${RLLM_MANIFEST_DIR:-$HOME/rllm-manifest}
ckpt=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
image=${RLLM_IMAGE:-rllm-build:cuda13.0}
prompts=${images%/ref}/prompts.json
ref=$images
if [[ $what == text ]]; then ref=$text; fi
gate=${RLLM_GATE_DIR:-$HOME/rllm/ref4d}
needs=("$ref/run.json" "$ref/tolerance.json" "$manifest/manifest.json" "$ckpt/config.json")
if [[ $what == strip ]]; then
    needs=("$card/text/merger.safetensors" "$gate/long_prompts.json" "$manifest/manifest.json" "$ckpt/config.json")
fi
for file in "${needs[@]}"; do
    test -s "$file" || { echo "missing $file" >&2; exit 1; }
done

if [[ $what == strip ]]; then
    (cd "$gate" && sha256sum --quiet -c "$here/ref/second/gate.sha256")
else
# The limits of the first text reference, for both references. Never measured again, never widened.
echo "666b1fd273af586fd51d88364af0c520ae4905c8f410f473857a3359e972b34a  $ref/tolerance.json" | sha256sum -c -
fi
if [[ $what == text ]]; then
    (cd "$ref" && sha256sum --quiet -c "$here/ref/20261215-0558.sha256")
elif [[ $what != strip ]]; then
    test -d "$card" || { echo "missing $card" >&2; exit 1; }
    test -s "$prompts" || { echo "missing $prompts" >&2; exit 1; }
    # A reference made with RLLM_IMG_KEEP=layers has no inside of a layer to hold a block to.
    header=$(head -c 1000000 "$ref/image_first/prefill/layer_00.safetensors" | tr -d '\0')
    [[ $header == *mlp.experts.out* ]] || { echo "$ref has no inputs and outputs of the blocks" >&2; exit 1; }
fi

exec 9>"$HOME/rllm/regress.lock"
flock -n 9 || { echo 'Another replay or regression is running' >&2; exit 1; }
for gpu in "$peer" "$main"; do
    busy=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader 9>&-)
    [[ -z $busy ]] || { echo "GPU $gpu is busy: $busy" >&2; exit 1; }
done
out=$(mktemp -d "$HOME/rllm/replay-images.XXXXXXXX")
mkdir "$out/summary"
echo "$what replay results: $out"

if [[ -z ${RLLM_NO_BUILD:-} ]]; then
    # The shared volume may hold newer binaries built from another checkout.
    bash "$here/run.sh" cpu bash -ec '
    for p in rllm-runtime rllm-text rllm-checkpoint rllm-pool rllm-cuda; do
        cargo clean --release --locked --offline -p "$p"
    done
    cargo build --release --locked --offline -p rllm-runtime --bin rllm-replay-images' 9>&-
fi

# RLLM_SESSION names the run: whoever started it finds its containers through this label.
label=()
if [[ -n ${RLLM_SESSION:-} ]]; then label=(--label "rllm.session=$RLLM_SESSION"); fi
if [[ $what == strip ]]; then
    python3 -B "$here/ref/long_states.py" prompts "$gate" "$out/prompts.json" 88k
    rc=0
    # Both cards in one process, found by their UUID.
    docker run --rm --init --pull=never --network none "${label[@]}" --gpus all --memory 48g --memory-swap 48g \
        -e RLLM_KV_FORMAT="${RLLM_KV_FORMAT:-fp8}" -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$manifest:/manifest:ro" \
        -v "$card:/card:ro" -v "$out:/out:ro" "$image" \
        /target/release/rllm-replay-images strip /ckpt /out/prompts.json --images /card --manifest /manifest \
        --main "$main" --peer "$peer" ${RLLM_STRIP_LONGEST:+--longest "$RLLM_STRIP_LONGEST"} \
        9>&- > "$out/strip.log" 2>&1 || rc=$?
    grep -E '^(OK|MISSED|NOT JUDGED|KV FORMAT|STRIP|PEAK|HOST|REPLAY_)' "$out/strip.log" || true
    case $rc in
        0) grep -q '^REPLAY_OK strip' "$out/strip.log" && { echo "REPLAY_IMAGES_OK strip $out"; exit 0; } ;;
        3) echo "REPLAY_IMAGES_MISSED strip $out" >&2; exit 3 ;;
        4) echo "REPLAY_IMAGES_NOT_JUDGED strip $out" >&2; exit 4 ;;
    esac
    tail -n 20 "$out/strip.log" >&2
    echo "the replay of the strip did not finish (exit $rc)" >&2
    exit 1
fi
with=()
mounts=()
if [[ $what != text ]]; then
    with=(--images /card)
    # The reference must be that of the whole prompts.json: a run with fewer prompts would pass for all.
    # And reference.py writes the change of a near tie as a bare Infinity when a token left the best 20 of
    # a variant. That is no JSON, and the program refuses the file, so it gets a copy with null there.
    rc=0
    python3 -B -c 'import json, sys
run = json.load(open(sys.argv[1]), parse_constant=lambda _: None)
made = json.load(open(sys.argv[2]))
def of(prompts):
    return sorted((p["name"], p["ids"], json.dumps(p["images"], sort_keys=True)) for p in prompts if p.get("images"))
names = [p["name"] for p in run["run"]["prompts"]]
three = ["image_first", "image_straddle", "image_two"]
if sorted(p["name"] for p in made) != three or len(names) != 3 or of(run["run"]["prompts"]) != of(made):
    print("MISSED prompts: run.json has", names, "and not", three, "as they are in prompts.json")
    sys.exit(3)
json.dump(run, open(sys.argv[3], "w"), allow_nan=False)' "$ref/run.json" "$prompts" "$out/run.json" || rc=$?
    if ((rc)); then echo "REPLAY_IMAGES_MISSED $what $out" >&2; exit "$rc"; fi
    mounts=(-v "$card:/card:ro" -v "$out/run.json:/ref/run.json:ro")
fi

# replay NAME PART [flags]: one run of the program; its exit code.
replay() {
    local name=$1 part=$2 gpu=$peer began=$SECONDS rc=0
    shift 2
    if [[ $part == live ]]; then
        gpu=$main
        set -- --manifest /manifest "$@"
    fi
    docker run --rm --init --pull=never --network none "${label[@]}" --gpus "device=$gpu" \
        --memory 40g --memory-swap 40g \
        -v rllm-target:/target:ro -v "$ckpt:/ckpt:ro" -v "$ref:/ref:ro" -v "$manifest:/manifest:ro" \
        "${mounts[@]}" -v "$out/summary:/out" "$image" \
        /target/release/rllm-replay-images "$part" /ckpt /ref "${with[@]}" "$@" --summary "/out/$name.json" \
        9>&- > "$out/$name.log" 2>&1 || rc=$?
    grep -E '^(NOTE|FIRST_TOKEN|TOKENS|LIVE_DRIFT|LIVE_RATIO|SELECTION|MISSED|REPLAY_|[A-Z_]+_OK )|not judged' "$out/$name.log" || true
    echo "$name: exit $rc after $((SECONDS - began)) s, $out/$name.log"
    return "$rc"
}

failed=0
# judge NAME PART [flags]: a run that must hold.
judge() {
    local rc=0
    replay "$@" || rc=$?
    if ((rc == 0)) && grep -q "^REPLAY_OK $2\$" "$out/$1.log"; then
        echo "OK $what $1"
        return
    fi
    echo "MISSED $what $1 (exit $rc)"
    if ((rc == 3)); then ((failed)) || failed=3; else tail -n 5 "$out/$1.log" >&2; failed=1; fi
}
# note NAME PART [flags]: a run that gives no verdict, whatever it says. It has to finish.
note() {
    local rc=0
    replay "$@" || rc=$?
    case $rc in
        0) echo "NOTE $what $1: within the limits" ;;
        3) echo "NOTE $what $1: NOT within the limits, to look into; no verdict" ;;
        *) echo "MISSED $what $1 (exit $rc): it did not finish"; tail -n 5 "$out/$1.log" >&2; failed=1 ;;
    esac
}
# mistake NAME CHECK PART [flags]: a run that must miss, at the check that the mistake is about.
mistake() {
    local name=$1 check=$2 rc=0
    shift 2
    replay "$name" "$@" --prompt image_first || rc=$?
    if ((rc == 3)) && grep -Eq "^(REPLAY_)?MISSED .*$check" "$out/$name.log"; then
        echo "OK $what $name: seen at '$check'"
    else
        echo "MISSED $what $name (exit $rc): not seen at '$check'"
        if ((rc == 0 || rc == 3)); then ((failed)) || failed=3; else tail -n 5 "$out/$name.log" >&2; failed=1; fi
    fi
}

if [[ $what == mistakes ]]; then
    # Layer 3 is the first that turns by the positions.
    mistake text-vectors 'image_first prefill embedding' text --layers 0..4 --mistake vectors-one-row-off
    mistake attention-index 'image_first prefill positions' attention --layers 0..4 --mistake index-positions
    mistake live-vectors 'image_first prefill: embeds differ' live --mistake vectors-one-row-off
    mistake live-index 'image_first prefill: cos differ' live --mistake index-positions
else
    # In one piece, as the references were read.
    for part in text decoder attention ple; do judge "replay-$part" "$part"; done
    if [[ $what == text ]]; then
        # What the four programs of regress.sh gave: no check less, none worse.
        python3 -B -c 'import json, sys
rows = json.load(open(sys.argv[1]))
names = tuple(f"replay-{part}/" for part in ("text", "decoder", "attention", "ple"))
json.dump({k: v for k, v in rows.items() if k.startswith(names)}, open(sys.argv[2], "w"))' \
            "$here/ref/baseline.json" "$out/baseline.json"
        if python3 -B "$here/ref/compare.py" "$out/summary" "$out/baseline.json"; then
            echo "OK $what baseline"
        else
            echo "MISSED $what baseline"
            ((failed)) || failed=3
        fi
    else
        # And image_straddle cut at 2,048 tokens, as the model reads it, with an image across the cut. A note:
        # the reference read it in one piece, matrix products round differently with another number of rows
        # (only the same chunk size can be compared bit for bit). The two other prompts are shorter than a
        # chunk, so the run above was theirs.
        note attention-chunks attention --chunk 2048 --prompt image_straddle
    fi
    judge live live
fi
if ((failed)); then echo "REPLAY_IMAGES_MISSED $what $out" >&2; exit "$failed"; fi
echo "REPLAY_IMAGES_OK $what $out"
