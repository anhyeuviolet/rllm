"""Prints the structure of the requests recorded in a folder `server/`, without the long texts.

  python summarize.py $RLLM_CAPTURES/ro-tool/server
"""
import json
import sys
from pathlib import Path

LONG = ("text", "thinking", "signature", "description")


def brief(x, depth=0):
    if isinstance(x, str):
        return f"str[{len(x)}]" if len(x) > 60 else json.dumps(x, ensure_ascii=False)
    if isinstance(x, dict):
        return "{" + ", ".join(f"{k}: {brief(v, depth + 1)}" for k, v in x.items()) + "}"
    if isinstance(x, list):
        return "[" + ", ".join(brief(v, depth + 1) for v in x) + "]" if len(json.dumps(x)) < 200 else f"list[{len(x)}]"
    return json.dumps(x)


def main():
    d = Path(sys.argv[1])
    for rq in sorted(d.glob("*-req.json")):
        r = json.loads(rq.read_text(encoding="utf-8"))
        print(f"== {r['n']:03d} {r['method']} {r['path']}  body={r['body_bytes']}B  {r.get('note', '')}")
        print("   headers:", ", ".join(f"{k}={v}" if k.lower() in (
            "anthropic-version", "anthropic-beta", "content-type", "user-agent", "x-app", "accept",
            "content-encoding", "x-stainless-lang", "x-stainless-package-version", "x-stainless-retry-count",
            "x-stainless-timeout") else k for k, v in r["headers"]))
        bp = rq.with_name(rq.name.replace("-req", "-body"))
        if not bp.exists():
            continue
        b = json.loads(bp.read_text(encoding="utf-8"))
        print("   top-level keys:", list(b.keys()))
        for k, v in b.items():
            if k in ("system", "tools", "messages"):
                continue
            print(f"   {k}: {brief(v)}")
        s = b.get("system")
        if isinstance(s, list):
            print(f"   system: list[{len(s)}]")
            for x in s:
                print("      ", brief(x))
        elif s is not None:
            print(f"   system: str[{len(s)}]")
        print("   tools:", [t.get("name") for t in b.get("tools", [])], "keys:", sorted({k for t in b.get("tools", []) for k in t}))
        for i, m in enumerate(b.get("messages", [])):
            c = m["content"]
            if isinstance(c, str):
                print(f"   msg[{i}] {m['role']} str[{len(c)}]")
            else:
                print(f"   msg[{i}] {m['role']} extra_keys={[k for k in m if k not in ('role', 'content')]}")
                for x in c:
                    print("        ", brief(x))


if __name__ == "__main__":
    main()
