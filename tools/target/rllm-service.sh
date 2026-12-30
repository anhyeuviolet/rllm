#!/usr/bin/env bash
# rllm as a container that serves: tools/target/Dockerfile.runtime and compose.rllm.yaml.
# docs/en/getting-started.md shows the first start.
#
#   rllm-service.sh build       the image, without a network. The commit comes from git, or from
#                               RLLM_COMMIT and RLLM_DIRTY (0 or 1) in a tree without .git
#   rllm-service.sh up [--one-card]   starts it and waits until it is ready
#   rllm-service.sh create [--one-card]   only makes the container, for `docker start` later: looks at no
#                               card and may run while another server has them
#   rllm-service.sh down        stops it, as `docker stop` does, and removes the container
#   rllm-service.sh status      what runs, from which commit, and what the cards hold
#   rllm-service.sh logs [ARGUMENTS OF docker logs]
#   rllm-service.sh libs        the libraries of the running server against those of the image
#   rllm-service.sh same        the image and today's build give the same greedy answers
#   rllm-service.sh write-self-check   the answers that the image compares itself with at every start:
#                               read the text in the file, then put it into tools/target/runtime/
#   rllm-service.sh drill self-check   with one wrong token in that file the server must not serve
#   rllm-service.sh drill kill  kill -9 in the middle of an answer, time to the next right one
#   rllm-service.sh drill term  TERM with four running requests
#   rllm-service.sh drill all   kill and term, on one server
#
# same, write-self-check and drill start their own server, refuse to begin when a card or the port is
# in use or a container tiny-rllm exists, and take everything down again however they end. Nothing here starts, stops or removes a container of
# another name.
#
#   RLLM_PORT              default 18082. 8082, the port of the service, only with RLLM_ALLOW_8082=yes
#   RLLM_HOST              default 127.0.0.1. Any other needs RLLM_KEY_ENV_FILE
#   RLLM_MODEL             the name clients call the model by (--model), default qwen4-35b-a3b
#   RLLM_KEY_ENV_FILE      env file with NINFER_KEY=..., needed by create. Without it up makes a key up.
#                          same, write-self-check and drill never read it: they always make a key of their
#                          own, listen on 127.0.0.1 only and delete the key at the end
#   RLLM_GPU, RLLM_PEER_GPU   UUIDs, default the RTX PRO 5000 and the RTX 5070 Ti by their names. An
#                          empty RLLM_PEER_GPU is --one-card. Both have to be in this machine: docker does
#                          not start a container with a card that is gone, so the server cannot fall
#                          back to one card by itself
#   RLLM_MTP               on (the default, also when empty) or off. on: the server drafts with the MTP layer,
#                          --mtp --kv-pages 4110 --min-capacity 786432 --workspace-mib 512
#                          before RLLM_SERVER_FLAGS. off: none of them,
#                          the flags from before MTP. Any other value is refused. One request asks for no drafts
#                          with the header x-rllm-mtp: off, whatever this is
#   RLLM_VISION            off (the default, also when empty) or on. off: --no-vision, the server loads no image
#                          encoder and refuses images with a 400. on: the encoder goes on the
#                          second card beside the band, and --prefix-cache-gib 7 instead of the
#                          16 of the server, so that images fit in RLLM_MEMORY. Any other value is refused
#   RLLM_MANIFEST, RLLM_CKPT, RLLM_SERVER_FLAGS, RLLM_DRAIN, RLLM_STOP_GRACE, RLLM_MEMORY   see compose.rllm.yaml
#   RLLM_LOAD_TIMEOUT      seconds until the server has to be ready, default 600
#   RLLM_DRILL_DEADLINE    seconds from the kill to the next right answer, default 300
#   RLLM_IMAGE, RLLM_RUN_BASE   images of the two stages, default rllm-build:cuda13.0 and ubuntu:24.04
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "$here/../.." && pwd)
name=tiny-rllm
old=tiny-rllm-old
export RLLM_RUNTIME_IMAGE=${RLLM_RUNTIME_IMAGE:-tiny-rllm:local}
export RLLM_PORT=${RLLM_PORT:-18082} RLLM_HOST=${RLLM_HOST:-127.0.0.1}
export RLLM_CKPT=${RLLM_CKPT:-/mnt/models/qwen4-35b-a3b-fp8}
export RLLM_MANIFEST=${RLLM_MANIFEST:-$HOME/rllm-manifest}
export RLLM_DRAIN=${RLLM_DRAIN:-30}
export RLLM_MODEL=${RLLM_MODEL:-qwen4-35b-a3b}
[[ $RLLM_MODEL =~ ^[A-Za-z0-9._-]+$ ]] || { echo "RLLM_MODEL is letters, digits, dot, dash and underscore, not '$RLLM_MODEL'" >&2; exit 2; }
build_image=${RLLM_IMAGE:-rllm-build:cuda13.0}
run_base=${RLLM_RUN_BASE:-ubuntu:24.04}
load_timeout=${RLLM_LOAD_TIMEOUT:-600}
url=http://127.0.0.1:$RLLM_PORT
work=$HOME/rllm/service
client=(python3 -B "$here/ref/service_drill.py")
# Where clean writes: a signal may run it inside a command whose output goes to /dev/null.
exec 7>&1 8>&2

die() { echo "rllm-service: $*" >&2; exit 1; }
usage() { sed -n '2,25p' "$0" >&2; exit 2; }
exists() { docker container inspect "$1" > /dev/null 2>&1; }
running() { [[ $(docker container inspect -f '{{.State.Running}}' "$1" 2> /dev/null) == true ]]; }
port_of() { docker container inspect -f '{{range .Config.Env}}{{println .}}{{end}}' "$1" | sed -n 's/^RLLM_PORT=//p'; }
label() { docker image inspect -f "{{index .Config.Labels \"$1\"}}" "$RLLM_RUNTIME_IMAGE"; }
state() { docker exec "$name" /opt/rllm/entrypoint.sh state 2> /dev/null || echo 'not running'; }

# The flags of the MTP layer, for compose.rllm.yaml and the build that `same` compares with. 4,110 pages are three
# sessions of 262,144 tokens, and --min-capacity 786432 says so: a server that would hold fewer
# refuses to start. They take 792 MiB more than the 3,750 pages before, with those of the layer. --workspace-mib 512 gives
# 897 MiB back: the step of a server took 297 MiB at most, of the 1,409 that are planned for the logits of every row.
# The plan of the server takes about 500 MiB more than the peak that is measured, so the
# pages are given outright and --card-ceiling-mib is not. Only where a server is made: a wrong RLLM_MTP does not keep down,
# status or logs from working.
layer_flags() {
    case ${RLLM_MTP:-on} in
        on) export RLLM_LAYER_FLAGS='--mtp --kv-pages 4110 --min-capacity 786432 --workspace-mib 512' ;;
        off) export RLLM_LAYER_FLAGS='' ;;
        *) die "RLLM_MTP is on or off, not '$RLLM_MTP'" ;;
    esac
}
# The flags of images, for compose.rllm.yaml and the build that `same` compares with: none unless
# RLLM_VISION=on. With images the kept prefixes get 7 GiB, the most that fits beside them
# under 48 GiB. As layer_flags, only where a
# server is made.
vision_flags() {
    case ${RLLM_VISION:-off} in
        off) export RLLM_VISION_FLAGS='--no-vision' ;;
        on) export RLLM_VISION_FLAGS='--prefix-cache-gib 7' ;;
        *) die "RLLM_VISION is on or off, not '$RLLM_VISION'" ;;
    esac
}
# Whether the host memory that the flags allow fits in the limit of the container, by the sum beside mem_limit in
# compose.rllm.yaml, in MiB. Over the limit the kernel ends the server in the middle of the work of everybody. The
# last of two equal flags counts, as in the server. A value that is no plain number is left to the server to refuse.
memory_fits() {
    local -a flags
    local i prefixes=16 ram=4096 decode=5120 images=1 limit=${RLLM_MEMORY:-48g} need
    read -ra flags <<< "$RLLM_VISION_FLAGS $RLLM_LAYER_FLAGS ${RLLM_SERVER_FLAGS:-}"
    for i in "${!flags[@]}"; do
        case ${flags[i]} in
            --prefix-cache-gib) prefixes=${flags[i + 1]:-} ;;
            --no-prefix-cache) prefixes=0 ;;
            --image-ram-mib) ram=${flags[i + 1]:-} ;;
            --image-decode-mib) decode=${flags[i + 1]:-} ;;
            --no-vision) images=0 ;;
        esac
    done
    [[ $prefixes =~ ^[0-9]{1,6}$ && $ram =~ ^[0-9]{1,9}$ && $decode =~ ^[0-9]{1,9}$ ]] || return 0
    [[ $limit =~ ^([0-9]{1,9})([gGmM])[bB]?$ ]] || die "RLLM_MEMORY is a number of g or m, such as 48g, not '$limit'"
    limit=$((10#${BASH_REMATCH[1]}))
    if [[ ${BASH_REMATCH[2]} == [gG] ]]; then limit=$((limit * 1024)); fi
    # 1.5 GiB beside the store, 0.8 when loaded, 19.1 of n-gram table, 9.5 of bodies parsed at once.
    need=$((10#$prefixes * 1024 + 1536 + 819 + 19558 + 9728))
    # The patches and vectors, the decoding, and the 256 MiB of kept vectors.
    if [[ $images == 1 ]]; then need=$((need + 10#$ram + 10#$decode + 256)); fi
    if ((need > limit)); then
        die "these flags may take $need MiB of host memory, over the $limit MiB of RLLM_MEMORY: the kernel would end the
server under load. Lower --prefix-cache-gib (now $prefixes) in RLLM_SERVER_FLAGS or raise RLLM_MEMORY"
    fi
}

# The KV format of the server that the flags start. The answers of the self-check are in a file of that name.
kv_format() {
    local -a flags
    local i format=fp8
    read -ra flags <<< "${RLLM_SERVER_FLAGS:-}"
    for i in "${!flags[@]}"; do
        if [[ ${flags[i]} == --kv-format ]]; then format=${flags[i + 1]:-}; fi
    done
    [[ $format =~ ^[a-z0-9]+$ ]] || die "no KV format: '$format'"
    echo "$format"
}

build() {
    local commit dirty dir stage sha source tag format
    format=$(kv_format)
    if git -C "$src" rev-parse --git-dir > /dev/null 2>&1; then
        commit=$(git -C "$src" rev-parse HEAD)
        dirty=0
        if [[ -n $(git -C "$src" status --porcelain) ]]; then dirty=1; fi
    else
        commit=${RLLM_COMMIT:?this tree has no .git: say the commit it was packed from in RLLM_COMMIT}
        # Not said counts as dirty.
        dirty=${RLLM_DIRTY:-1}
    fi
    [[ $commit =~ ^[0-9a-f]{7,40}$ ]] || die "RLLM_COMMIT is no commit: $commit"
    [[ $dirty =~ ^[01]$ ]] || die 'RLLM_DIRTY is 0 or 1'
    # Before docker looks for them on the network.
    for tag in "$build_image" "$run_base"; do
        docker image inspect "$tag" > /dev/null 2>&1 || die "no image $tag on this machine. Nothing is pulled: see docs/en/getting-started.md"
    done
    dir=$(mktemp -d)
    # shellcheck disable=SC2064  # the directory of now
    trap "rm -rf '$dir'" EXIT
    # Only what the build needs: no other file of the tree can get into a layer.
    mkdir -p "$dir/ctx/src/tools/target"
    cp "$src/Cargo.toml" "$src/Cargo.lock" "$dir/ctx/src/"
    cp -r "$src/crates" "$dir/ctx/src/"
    cp -r "$here/runtime" "$dir/ctx/src/tools/target/"
    if [[ -f $src/crates/rllm-server/src/self_check.rs && ! -f $here/runtime/self-check.$format.json ]]; then
        echo "WARNING: no tools/target/runtime/self-check.$format.json: this image refuses to serve without --no-self-check. Make the file with write-self-check"
    fi
    source=$(cd "$dir/ctx/src" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -d' ' -f1)
    docker run --rm --init --pull=never --network none --user "$(id -u):$(id -g)" \
        -v rllm-cargo-registry:/registry:ro -v "$dir/ctx:/ctx" "$build_image" \
        bash /ctx/src/tools/target/runtime/crates.sh /ctx/src/Cargo.lock /registry /ctx/crates
    local args=(--network none -f "$here/Dockerfile.runtime" --build-arg "BUILD_IMAGE=$build_image"
        --build-arg "RUN_IMAGE=$run_base" --build-arg "RLLM_COMMIT=$commit" --build-arg "RLLM_DIRTY=$dirty"
        --build-arg "JOBS=${RLLM_JOBS:-8}")
    # Twice, because the label needs the hash of the binary; the second time the build stage is cached.
    docker build "${args[@]}" --target build --iidfile "$dir/stage" "$dir/ctx"
    stage=$(cat "$dir/stage")
    # The build image greets on stdout from its entrypoint: cat alone answers.
    sha=$(docker run --rm --pull=never --network none --entrypoint cat "$stage" /out/binary.sha256)
    [[ $sha =~ ^[0-9a-f]{64}$ ]] || die "the build stage has no hash of the binary: $sha"
    tag=tiny-rllm:${commit:0:12}
    if [[ $dirty == 1 ]]; then tag+=-dirty; fi
    docker build "${args[@]}" --build-arg "RLLM_TREE=$source" --build-arg "RLLM_BINARY_SHA256=$sha" \
        -t "$tag" -t "$RLLM_RUNTIME_IMAGE" "$dir/ctx"
    echo "BUILT $tag = $RLLM_RUNTIME_IMAGE"
    echo "commit $(label rllm.commit) dirty $(label rllm.dirty) binary $(label rllm.binary.sha256) source $(label rllm.tree.sha256)"
    echo "size $(($(docker image inspect -f '{{.Size}}' "$RLLM_RUNTIME_IMAGE") >> 20)) MiB"
}

gpu_named() {
    timeout -k 5 30 nvidia-smi --query-gpu=name,uuid --format=csv,noheader | grep -F "$1" | sed 's/.*, //' || true
}
find_cards() {
    export RLLM_GPU=${RLLM_GPU:-$(gpu_named "${RLLM_PRIMARY_NAME:-RTX PRO 5000}")}
    [[ $RLLM_GPU =~ ^GPU-[^[:space:]]+$ ]] || die "cannot tell the main card: '$RLLM_GPU'. Set RLLM_GPU"
    if [[ -z ${RLLM_PEER_GPU+set} ]]; then
        RLLM_PEER_GPU=$(gpu_named "${RLLM_PEER_NAME:-RTX 5070 Ti}")
        [[ $RLLM_PEER_GPU =~ ^GPU-[^[:space:]]+$ ]] || peer_gone "the second card: no card named '${RLLM_PEER_NAME:-RTX 5070 Ti}' is in this machine"
    fi
    export RLLM_PEER_GPU
    [[ ${RLLM_PEER_GPU,,} != "${RLLM_GPU,,}" ]] || die 'both cards are the same one'
    cards=("$RLLM_GPU")
    if [[ -n $RLLM_PEER_GPU ]]; then cards+=("$RLLM_PEER_GPU"); fi
    # Before anything asks a card by its UUID: nvidia-smi -i fails on a card that is not here.
    local here
    here=$(timeout -k 5 30 nvidia-smi --query-gpu=uuid --format=csv,noheader) || die 'nvidia-smi does not answer'
    if ! grep -qixF -- "$RLLM_GPU" <<< "$here"; then
        die "the main card $RLLM_GPU is not in this machine. nvidia-smi lists: $(tr "\n" " " <<< "$here")"
    fi
    if [[ -n $RLLM_PEER_GPU ]] && ! grep -qixF -- "$RLLM_PEER_GPU" <<< "$here"; then
        peer_gone "the second card $RLLM_PEER_GPU is not in this machine (dead or taken out)"
    fi
}
peer_gone() {
    die "$1. Docker would not start a container with it at all, so the server never gets to fall back to one
card. Run on the main card alone:
  RLLM_PEER_GPU= tools/target/rllm-service.sh ${command:-up}    (the same as ${command:-up} --one-card)
A container made before with that card has to be made again: rllm-service.sh down, then create --one-card"
}
# Processes on the cards that this server takes, or nothing.
on_cards() {
    local card
    for card in "${cards[@]}"; do
        timeout -k 5 30 nvidia-smi -i "$card" --query-compute-apps=gpu_uuid,pid,used_memory,process_name --format=csv,noheader 9>&- || return 1
    done
}

check_port() {
    [[ $RLLM_PORT =~ ^[0-9]+$ ]] || die "RLLM_PORT is no port: $RLLM_PORT"
    if [[ $RLLM_PORT == 8082 && ${RLLM_ALLOW_8082:-} != yes ]]; then
        die '8082 is the port of the service. RLLM_ALLOW_8082=yes says that this is meant'
    fi
}
# A new random key in the file $1, readable by this user only.
made_key() { (umask 077; echo "NINFER_KEY=$(od -An -N24 -tx1 /dev/urandom | tr -d ' \n')" > "$1"); }
# Exports RLLM_KEY_ENV_FILE for the container and NINFER_KEY for the client. Neither is printed.
check_key() {
    if [[ -z ${RLLM_KEY_ENV_FILE:-} ]]; then
        [[ $RLLM_HOST == 127.0.0.1 ]] || die "$RLLM_HOST needs RLLM_KEY_ENV_FILE, the env file with the key of the service"
        mkdir -p "$work"
        RLLM_KEY_ENV_FILE=$work/up-key.env
        made_key "$RLLM_KEY_ENV_FILE"
    fi
    [[ -f $RLLM_KEY_ENV_FILE && -r $RLLM_KEY_ENV_FILE ]] || die "cannot read RLLM_KEY_ENV_FILE $RLLM_KEY_ENV_FILE"
    export RLLM_KEY_ENV_FILE
    local key wanted=${RLLM_KEY_NAME:-NINFER_KEY}
    key=$(sed -n "s/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}$wanted=//p" "$RLLM_KEY_ENV_FILE" | tail -n 1 | tr -d '\r')
    case $key in \"*\" | \'*\') key=${key:1:${#key}-2} ;; esac
    [[ -n $key ]] || die "no line $wanted=... in $RLLM_KEY_ENV_FILE"
    export NINFER_KEY=$key
}

# One benchmark or drill at a time, with server.sh and the others.
take_lock() {
    mkdir -p "$HOME/rllm"
    exec 9> "$HOME/rllm/regress.lock"
    flock -n 9 || die 'a regression or benchmark is running (regress.lock)'
}

# Nothing runs that would be in the way.
preflight() {
    local busy
    prepare
    if (exec 3<> "/dev/tcp/127.0.0.1/$RLLM_PORT") 2> /dev/null; then die "port $RLLM_PORT is in use"; fi
    if exists "$old"; then die "$old is still here: docker rm -f $old"; fi
    busy=$(on_cards) || die 'nvidia-smi does not answer'
    if [[ -n $busy ]]; then
        echo "$busy" >&2
        docker ps --format '{{.Names}}' | grep '^tiny-' >&2 || true
        die 'a card is in use. This script stops nobody: free the card first'
    fi
}
# What the container needs is there and right. Sets the variables of compose.rllm.yaml.
prepare() {
    local dir
    layer_flags
    vision_flags
    memory_fits
    check_port
    find_cards
    if running "$name"; then die "$name is running already: rllm-service.sh status"; fi
    # The container of the service is not replaced by one for a test.
    if exists "$name" && [[ $(port_of "$name") != "$RLLM_PORT" ]]; then
        die "$name exists for port $(port_of "$name"), not $RLLM_PORT: rllm-service.sh down removes it"
    fi
    docker image inspect "$RLLM_RUNTIME_IMAGE" > /dev/null 2>&1 || die "no image $RLLM_RUNTIME_IMAGE: rllm-service.sh build"
    # Compose would read a relative path from its own directory.
    for dir in RLLM_CKPT RLLM_MANIFEST RLLM_KEY_ENV_FILE; do
        if [[ -n ${!dir:-} ]]; then export "$dir=$(realpath -m -- "${!dir}")"; fi
    done
    # The server runs as this user, who also owns the key file and the manifest.
    RLLM_UID=$(id -u) RLLM_GID=$(id -g)
    if [[ $RLLM_UID == 0 ]]; then RLLM_UID=10001 RLLM_GID=10001; fi
    export RLLM_UID RLLM_GID
    [[ -r $RLLM_CKPT/config.json ]] || die "cannot read the checkpoint in $RLLM_CKPT"
    if [[ ! -d $RLLM_MANIFEST ]] || [[ -n $(find "$RLLM_MANIFEST" ! -readable 2>&1) ]]; then die "cannot read all of the manifest in $RLLM_MANIFEST"; fi
    local grace=${RLLM_STOP_GRACE:-90s}
    if [[ ! $grace =~ ^[0-9]+s$ ]] || ((${grace%s} < RLLM_DRAIN + 30)); then
        die "RLLM_STOP_GRACE $grace is not in seconds, or less than RLLM_DRAIN $RLLM_DRAIN and 30 s: docker would kill the server"
    fi
}

health() {
    python3 -c 'import sys, urllib.request
print(urllib.request.urlopen(sys.argv[1] + "/health", timeout=3).read().decode())' "$url" 2> /dev/null 9>&-
}
# wait_ready CONTAINER  until /health is 200. A parked or ended container ends the wait.
wait_ready() {
    local began=$SECONDS now
    until health > /dev/null; do
        now=$(docker container inspect -f '{{.State.Status}}' "$1" 2> /dev/null || echo gone)
        if [[ $1 == "$name" && $now == running ]]; then now=$(state); fi
        case $now in
            parked* | exited | dead | gone | created)
                docker logs --tail 15 "$1" >&2 || true
                echo "rllm-service: $1 does not serve: $now" >&2
                return 1
                ;;
        esac
        if ((SECONDS - began > load_timeout)); then
            docker logs --tail 15 "$1" >&2 || true
            echo "rllm-service: $1 is not ready after $load_timeout s" >&2
            return 1
        fi
        sleep 1
    done
    echo "ready after $((SECONDS - began)) s: $(health)"
}
create() {
    # A container that has ended keeps the name.
    if exists "$name"; then docker rm "$name" > /dev/null || return 1; fi
    docker compose -f "$here/compose.rllm.yaml" up --no-start --no-build 9>&-
}
start() {
    create || return 1
    docker start "$name" > /dev/null || return 1
    wait_ready "$name"
}
stop() {
    if exists "$name"; then
        docker stop "$name" > /dev/null
        docker rm "$name" > /dev/null
    fi
    rm -f "$work/up-key.env"
}

status() {
    if exists "$name"; then
        docker container inspect -f 'container {{.State.Status}}, health {{if .State.Health}}{{.State.Health.Status}}{{end}}, restarts {{.RestartCount}}, code {{.State.ExitCode}}, since {{.State.StartedAt}}' "$name"
        docker container inspect -f 'image {{.Config.Image}} commit {{index .Config.Labels "rllm.commit"}} dirty {{index .Config.Labels "rllm.dirty"}} binary {{index .Config.Labels "rllm.binary.sha256"}}' "$name"
        docker container inspect -f 'cards {{index .Config.Labels "rllm.cards"}}' "$name"
        echo "server $(state)"
        docker logs "$name" 2>&1 | grep '^rllm-entrypoint: ' | tail -n 3 || true
        url=http://127.0.0.1:$(port_of "$name")
        echo "$url/health $(health || echo 'does not answer 200')"
    else
        echo "container none"
    fi
    timeout -k 5 30 nvidia-smi --query-gpu=name,memory.used,temperature.gpu --format=csv,noheader || true
}

# However a drill ends: nothing of ours runs, and the cards are as empty as before it.
clean() {
    local rc=$? busy
    trap '' TERM INT HUP
    trap - EXIT
    set +e
    exec 1>&7 2>&8
    if [[ $rc != 0 ]] && exists "$name"; then
        mkdir -p "$work"
        docker logs "$name" > "$work/last-failure.log" 2>&1
        echo "the log of the server is in $work/last-failure.log"
    fi
    stop
    if exists "$old"; then docker rm -f "$old" > /dev/null; fi
    if [[ -n $session_key ]]; then rm -f "$session_key"; fi
    for _ in {1..20}; do
        busy=$(on_cards) && [[ -z $busy ]] && break
        sleep 1
    done
    if [[ -n $busy ]] || exists "$name" || exists "$old"; then
        echo "MISSED the machine is not as it was: ${busy:-a container is left}"
        rc=1
    else
        echo 'MACHINE as found: no container of ours, no process on the cards'
    fi
    if [[ $rc == 0 ]]; then echo "OK $what"; else echo "FAILED $what"; fi
    exit "$rc"
}
begin() {
    what=$1
    # A test never sees the key of the service, nor is seen from outside.
    if [[ -n ${RLLM_KEY_ENV_FILE:-} ]]; then echo "a $what uses a key of its own: RLLM_KEY_ENV_FILE is not read"; fi
    if [[ $RLLM_HOST != 127.0.0.1 ]]; then echo "a $what listens on 127.0.0.1, not on $RLLM_HOST"; fi
    export RLLM_HOST=127.0.0.1
    take_lock
    preflight
    if exists "$name"; then die "a container $name exists. What starts its own server would have to remove it: rllm-service.sh down"; fi
    trap clean EXIT
    trap 'exit 143' TERM INT HUP
    mkdir -p "$work"
    session_key=$(mktemp "$work/session-key.XXXXXX")
    made_key "$session_key"
    RLLM_KEY_ENV_FILE=$session_key
    check_key
}

# Without the file the server does not start, so this one starts the program itself.
write_self_check() {
    local format file out
    format=$(kv_format)
    file=self-check.$format.json
    begin write-self-check
    mkdir -p "$work"
    out=$(mktemp -d "$work/self-check.XXXXXX")
    docker run --rm --name "$old" --init --pull=never --network none --label "rllm.session=${RLLM_SESSION:-}" --gpus all \
        --user "$RLLM_UID:$RLLM_GID" -v "$RLLM_CKPT:/ckpt:ro" -v "$RLLM_MANIFEST:/manifest:ro" -v "$out:/out" \
        --entrypoint /opt/rllm/rllm-server "$RLLM_RUNTIME_IMAGE" /ckpt /manifest --gpu "$RLLM_GPU" --kv-format "$format" \
        --write-self-check "/out/$file" 9>&-
    echo "WROTE $out/$file. Read its text, then copy it to tools/target/runtime/$file and build again"
}

same() {
    local dir gpus=(--gpus all)
    begin same
    mkdir -p "$work"
    dir=$(mktemp -d "$work/same.XXXXXX")
    RLLM_SRC=$src bash "$here/run.sh" cpu cargo build --release --locked --offline -p rllm-server 9>&-
    start
    "${client[@]}" answers --url "$url" --out "$dir/image.json"
    docker stop "$name" > /dev/null
    if [[ -z $RLLM_PEER_GPU ]]; then gpus=(--gpus "device=$RLLM_GPU"); fi
    # The flags of the image, as compose.rllm.yaml gives them.
    read -ra flags <<< "$RLLM_VISION_FLAGS $RLLM_LAYER_FLAGS ${RLLM_SERVER_FLAGS:-}"
    # The build of today has no answers beside it, and is what the image is compared with.
    if [[ -f $src/crates/rllm-server/src/self_check.rs ]]; then flags+=(--no-self-check); fi
    docker run -d --name "$old" --init --pull=never --network host --label "rllm.session=${RLLM_SESSION:-}" "${gpus[@]}" \
        -e NINFER_KEY -v rllm-target:/target:ro -v "$RLLM_CKPT:/ckpt:ro" -v "$RLLM_MANIFEST:/manifest:ro" "$build_image" \
        /target/release/rllm-server /ckpt /manifest --listen "127.0.0.1:$RLLM_PORT" --gpu "$RLLM_GPU" "${flags[@]}" 9>&- > /dev/null
    wait_ready "$old"
    "${client[@]}" answers --url "$url" --out "$dir/build.json"
    docker stop -t 90 "$old" > /dev/null
    "${client[@]}" compare "$dir/image.json" "$dir/build.json"
}

# One token of the right answers is changed inside the container before its first start.
drill_self_check() {
    local format file dir
    format=$(kv_format)
    file=/opt/rllm/self-check.$format.json
    dir=$(mktemp -d "$work/self-check.XXXXXX")
    create
    docker cp "$name:$file" "$dir/right.json" || die "the image has no $file"
    "${client[@]}" spoil "$dir/right.json" "$dir/wrong.json"
    docker cp "$dir/wrong.json" "$name:$file"
    docker start "$name" > /dev/null
    "${client[@]}" parked --url "$url" --container "$name" --cards "$list" --code 14 --deadline "$load_timeout"
}

drill() {
    local which=$1 rc=0 list
    case $which in kill | term | all | self-check) ;; *) usage ;; esac
    begin "drill $which"
    mkdir -p "$work"
    if [[ $which == self-check ]]; then
        list=$(IFS=,; echo "${cards[*]}")
        drill_self_check
        return
    fi
    start
    list=$(IFS=,; echo "${cards[*]}")
    "${client[@]}" right --url "$url" --deadline 60
    if [[ $which != term ]]; then
        "${client[@]}" kill --url "$url" --container "$name" --cards "$list" --deadline "${RLLM_DRILL_DEADLINE:-300}" || rc=1
    fi
    if [[ $which != kill ]]; then
        # After a failed kill drill there may be no server to stop.
        wait_ready "$name"
        "${client[@]}" term --url "$url" --container "$name" --cards "$list" --drain "$RLLM_DRAIN" || rc=1
    fi
    return "$rc"
}

cards=() what='' session_key=''
command=${1:-}
if [[ -n $command ]]; then shift; fi
if [[ ${1:-} == --one-card ]]; then
    export RLLM_PEER_GPU=''
    shift
fi
case $command in
    build) build ;;
    up)
        take_lock
        preflight
        check_key
        start || die "not up. The container is left to look at: rllm-service.sh logs, then rllm-service.sh down"
        echo "UP $name on $RLLM_HOST:$RLLM_PORT"
        ;;
    create)
        prepare
        # The container of the service: its key is the one of the service, never one made up here.
        [[ -n ${RLLM_KEY_ENV_FILE:-} ]] || die 'create needs RLLM_KEY_ENV_FILE, the env file with the key of the service'
        check_key
        create
        echo "CREATED $name for $RLLM_HOST:$RLLM_PORT, not started"
        ;;
    down) stop; echo "DOWN $name" ;;
    status) status ;;
    logs) docker logs "$@" "$name" ;;
    libs) bash "$here/runtime-libs.sh" "$name" ;;
    same) same ;;
    write-self-check) write_self_check ;;
    drill)
        which=${1:-}
        if [[ ${2:-} == --one-card ]]; then export RLLM_PEER_GPU=''; fi
        drill "$which"
        ;;
    *) usage ;;
esac
