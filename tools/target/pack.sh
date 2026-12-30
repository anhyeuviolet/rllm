#!/usr/bin/env bash
# Packs the files git knows about (tracked, plus new files that are not ignored) into
# target/upload/rllm-src.tar.gz and prints a hash of their contents, to compare with the unpacked
# tree on the target. Ignored files, such as local connection settings, never enter the
# archive, and the pack is refused when a file that would enter it looks like one.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
out=target/upload/rllm-src.tar.gz
stage=target/upload/stage

untracked="$(git ls-files -o --exclude-standard)"
if [ -n "$untracked" ]; then
  echo "new files that are not tracked yet:"
  echo "$untracked" | sed 's/^/  /'
fi

# File names, then contents. The pattern is split so this script does not match itself.
names='(^|/)(\.mcp\.json|\.env|id_[a-z0-9]+|.*\.(pem|key|p12|pfx))([.~].*)?$'
secrets='--pass''word|ssh-mcp''-server|PRIVATE'' KEY'
if git ls-files -co --exclude-standard | grep -iE "$names"; then
  echo "refusing: the file above looks like credentials" >&2
  exit 1
fi
if git ls-files -co --exclude-standard -z | xargs -0 grep -lIE -- "$secrets"; then
  echo "refusing: the file above contains connection settings or a private key" >&2
  exit 1
fi
if grep -l $'\r' tools/target/*.sh tools/target/Dockerfile; then
  echo "refusing: the file above has CRLF line endings and would not run on Linux" >&2
  exit 1
fi

rm -rf "$stage"
mkdir -p "$stage"
git ls-files -co --exclude-standard -z | tar --null -T - -czf "$out"
tar -xzf "$out" -C "$stage"
tree="$(cd "$stage" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sed 's/^\([0-9a-f]*\) [ *]/\1  /' | sha256sum | cut -d' ' -f1)"
rm -rf "$stage"
echo "$(tar -tzf "$out" | wc -l) files, tree sha256 $tree"
