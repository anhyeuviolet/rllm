#!/usr/bin/env bash
# Copies the crates that Cargo.lock names from a cargo registry, so that `docker build` can use
# them without a network. cargo does not look at the checksum of a crate that is already in its
# cache, so this does, against Cargo.lock.
#
#   crates.sh Cargo.lock REGISTRY OUT     REGISTRY is $CARGO_HOME/registry, OUT gets index/ and cache/
#
# A crate that is not there is only named: cargo fetches none for other systems (Windows), and the
# build itself fails when it needs one.
set -euo pipefail
lock=$1 registry=$2 out=$3
[[ -d $registry/index && -d $registry/cache ]] || { echo "no cargo registry in $registry" >&2; exit 1; }
mkdir -p "$out/cache"
cp -r "$registry/index" "$out/index"
taken=0 absent=()
while read -r name version sum; do
    found=''
    for file in "$registry"/cache/*/"$name-$version.crate"; do
        [[ -f $file ]] || continue
        if [[ $(sha256sum "$file" | cut -d' ' -f1) != "$sum" ]]; then
            echo "$file is not the crate that Cargo.lock names" >&2
            exit 1
        fi
        dir=$out/cache/$(basename "$(dirname "$file")")
        mkdir -p "$dir"
        cp "$file" "$dir/"
        found=1
    done
    if [[ -n $found ]]; then taken=$((taken + 1)); else absent+=("$name-$version"); fi
done < <(tr -d '\r' < "$lock" | awk -F'"' '
    /^\[\[package\]\]/ { name = version = "" }
    /^name = /         { name = $2 }
    /^version = /      { version = $2 }
    /^checksum = /     { print name, version, $2 }')
echo "crates: $taken with the checksums of Cargo.lock, not in the registry: ${absent[*]:-none}"
((taken > 0)) || { echo 'no crate found' >&2; exit 1; }
