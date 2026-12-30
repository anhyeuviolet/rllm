"""Counts of the corpus manifest: accepted, refused, accepted after a failed first load."""
import collections
import json
import sys

m = json.load(open(sys.argv[1], encoding="utf-8"))
files = m["files"]
by = collections.Counter()
for name, e in files.items():
    group = name.split("/")[0]
    kind = "error" if "error" in e else "partial" if "partial" in e else "ok"
    by[(group, kind)] += 1
for k in sorted(by):
    print(k, by[k])
show = sys.argv[2] if len(sys.argv) > 2 else ""
for name, e in files.items():
    if show and show in name and ("error" in e or "partial" in e):
        print(name, e)
