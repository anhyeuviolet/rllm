"""Which published file is each file of the checkpoint? source_lock.py <checkpoint> <sha256 file> <out.json>

Standard library only. <sha256 file> comes from running this in the checkpoint directory:
`find . -path ./.cache -prune -o -type f -printf '%P\\0' | sort -z | xargs -0 sha256sum`. The Hub lists a size for every file, a sha256 for the large ones and a git blob hash
for the small ones. Each local file is matched to the oldest revision in REVISIONS that
publishes the same content. The only thing sent out is the public repository name.
"""
import hashlib
import json
import os
import sys
import urllib.request

REPO = "Qwen/Qwen4-35B-A3B-FP8"
REVISIONS = ["4d35041fcd017a5608bd83bb65388757919d029c", "aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c",
             "96ea0a8503cae69ab63ba4710bce595e50d2998e"]


def tree(revision):
    url = f"https://huggingface.co/api/models/{REPO}/tree/{revision}?recursive=true&limit=1000"
    with urllib.request.urlopen(url, timeout=30) as reply:
        assert "next" not in (reply.headers.get("Link") or ""), "more than one page"
        return {f["path"]: f for f in json.load(reply) if f["type"] == "file"}


def main():
    ckpt, sums, out = sys.argv[1:4]
    trees = {r: tree(r) for r in REVISIONS}
    files, bad = {}, []
    for line in open(sums):
        sha256, name = line.split()
        path = os.path.join(ckpt, name)
        size = os.path.getsize(path)
        found = None
        for revision in REVISIONS:
            entry = trees[revision].get(name)
            if entry is None or entry["size"] != size:
                continue
            if "lfs" in entry:
                same = entry["lfs"]["oid"] == sha256
            else:
                data = open(path, "rb").read()
                same = hashlib.sha1(b"blob %d\0" % size + data).hexdigest() == entry["oid"]
            if same:
                found = revision
                break
        if found is None:
            bad.append(name)
        files[name] = {"size": size, "sha256": sha256, "revision": found}
        newest = trees[REVISIONS[-1]].get(name, {})
        current = newest.get("lfs", {}).get("oid", sha256) == sha256 and newest.get("size") == size
        print(name, size, found and found[:7], "" if current else "differs from the newest revision")
    shards = {n for n in trees[REVISIONS[0]] if n.endswith(".safetensors")}
    local = {os.path.relpath(os.path.join(d, n), ckpt) for d, _, names in os.walk(ckpt) for n in names}
    missing = sorted(shards - set(files)) + sorted(
        n for n in local - set(files) if not n.startswith(".cache" + os.sep))
    with open(out, "w", newline="\n") as f:
        json.dump({"repo": REPO, "files": files}, f, indent=1)
        f.write("\n")
    print("SOURCE_OK" if not bad and not missing else f"SOURCE_BAD unmatched {bad} missing {missing}")
    return 1 if bad or missing else 0


if __name__ == "__main__":
    sys.exit(main())
