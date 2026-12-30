"""Reads all recordings of run_claude.py and prints a summary: paths, names of headers, sets of top keys,
kinds of blocks (with their sets of keys), plain values of some fields.

  python scan.py DIR        # or RLLM_CAPTURES=DIR python scan.py
"""
import collections
import json
import os
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("RLLM_CAPTURES") or sys.exit("name the folder of the recordings, or set RLLM_CAPTURES"))
paths = collections.Counter()
hdr_names = collections.Counter()
hdr_vals = collections.defaultdict(collections.Counter)
tops = collections.Counter()
blocks = collections.defaultdict(collections.Counter)
vals = collections.defaultdict(collections.Counter)
roles = collections.Counter()
msg_keys = collections.Counter()
tool_keys = collections.Counter()
tool_names = collections.Counter()
content_forms = collections.Counter()

SIMPLE = ("thinking", "context_management", "output_config", "max_tokens", "stream", "model", "tool_choice",
          "temperature", "top_p", "top_k", "stop_sequences", "service_tier")


def walk_blocks(c, where):
    if isinstance(c, str):
        content_forms[(where, "str")] += 1
        return
    content_forms[(where, "list")] += 1
    for x in c:
        if isinstance(x, dict):
            blocks[x.get("type")][tuple(sorted(x.keys()))] += 1
            if x.get("type") == "tool_result":
                cc = x.get("content")
                content_forms[("tool_result.content", type(cc).__name__)] += 1
                if isinstance(cc, list):
                    walk_blocks(cc, "tool_result.content[]")


for rq in sorted(root.glob("*/server/*-req.json")):
    r = json.loads(rq.read_text(encoding="utf-8"))
    paths[(r["method"], r["path"])] += 1
    for k, v in r["headers"]:
        hdr_names[k] += 1
        if k.lower() in ("anthropic-beta", "anthropic-version", "user-agent", "x-app", "accept", "content-type",
                         "x-stainless-timeout", "x-stainless-retry-count", "accept-encoding", "connection"):
            hdr_vals[k][v] += 1
    bp = rq.with_name(rq.name.replace("-req", "-body"))
    if not bp.exists():
        continue
    b = json.loads(bp.read_text(encoding="utf-8"))
    tops[tuple(b.keys())] += 1
    for k in SIMPLE:
        if k in b:
            vals[k][json.dumps(b[k], ensure_ascii=False)] += 1
    s = b.get("system")
    content_forms[("system", type(s).__name__ + (f"[{len(s)}]" if isinstance(s, list) else ""))] += 1
    if isinstance(s, list):
        for x in s:
            blocks["system." + x.get("type", "?")][tuple(sorted(x.keys()))] += 1
    for t in b.get("tools", []) or []:
        tool_keys[tuple(sorted(t.keys()))] += 1
        tool_names[t.get("name")] += 1
    for m in b.get("messages", []):
        roles[m["role"]] += 1
        msg_keys[tuple(sorted(m.keys()))] += 1
        walk_blocks(m["content"], "message.content")
    md = b.get("metadata")
    if md:
        vals["metadata.keys"][json.dumps(sorted(md.keys()))] += 1

print("paths:", dict(paths))
print("\nheader names:", dict(hdr_names))
for k, c in hdr_vals.items():
    print(" ", k, dict(c))
print("\ntop-level key orders:")
for k, c in tops.items():
    print(" ", c, list(k))
for k, c in vals.items():
    print(k, dict(c))
print("\ncontent forms:", {f"{a}:{b}": n for (a, b), n in content_forms.items()})
print("roles:", dict(roles), "message keys:", dict(msg_keys))
print("\nblock types (key sets):")
for t, c in blocks.items():
    print(" ", t, {",".join(k): n for k, n in c.items()})
print("\ntool keys:", {",".join(k): n for k, n in tool_keys.items()}, "names:", dict(tool_names))
