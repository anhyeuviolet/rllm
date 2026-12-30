"""The files of a checkpoint of your own, such as a fine-tuned one. own_lock.py CHECKPOINT OUT.json

Standard library only, no network. OUT.json is what `checkpoint-manifest --source` reads: size and sha256 of every file.
source_lock.py does the same for the published checkpoint and says which revision each file comes from.
"""
import hashlib
import json
import os
import sys


def lock(checkpoint):
    files = {}
    for folder, inner, names in os.walk(checkpoint):
        inner[:] = [d for d in inner if d != ".cache"]    # what `hf download` keeps for itself
        for name in names:
            path = os.path.join(folder, name)
            with open(path, "rb") as f:
                sha256 = hashlib.file_digest(f, "sha256").hexdigest()
            key = os.path.relpath(path, checkpoint).replace(os.sep, "/")
            files[key] = {"size": os.path.getsize(path), "sha256": sha256, "revision": "local"}
    return {"repo": "local", "files": dict(sorted(files.items()))}


def main():
    checkpoint, out = sys.argv[1:3]
    found = lock(checkpoint)
    for needed in ("config.json", "model.safetensors.index.json"):
        if needed not in found["files"]:
            sys.exit(f"{checkpoint} has no {needed}")
    with open(out, "x", newline="\n") as f:
        json.dump(found, f, indent=1)
        f.write("\n")
    print(len(found["files"]), "files in", out)


if __name__ == "__main__":
    main()
