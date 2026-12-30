"""Makes `samples/` from the raw recordings of run_claude.py ($RLLM_CAPTURES): structure, types and the ORDER of the fields
stay, every text of its own is replaced.

  RLLM_CAPTURES=DIR python sanitize.py

  - numbers, true, false and null stay
  - a string stays when its key is in KEEP (type, role, name, model, effort, ...) or it is an item of `required` or `enum`
  - every other string becomes "<text, N characters>", the description of a tool "<description, N characters>"
  - `metadata.user_id` (JSON as text) keeps its keys and gets made-up values of the same length
  - headers: every name stays; a value stays only when it names no machine and no session
  - system: every block becomes "<system[i] kind, N characters>" (FIELDS.md has the formats)
"""
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_server  # noqa: E402

RAW = Path(os.environ.get("RLLM_CAPTURES") or sys.exit("set RLLM_CAPTURES to the folder that run_claude.py wrote"))
OUT = Path(__file__).resolve().parent / "samples"

KEEP = {"type", "role", "name", "model", "effort", "keep", "display", "stop_reason", "id", "tool_use_id",
        "$schema", "format", "cc_entrypoint", "stop_sequence"}
KEEP_HDR = {"accept", "content-type", "user-agent", "x-app", "anthropic-beta", "anthropic-version",
            "anthropic-dangerous-direct-browser-access", "x-stainless-lang", "x-stainless-package-version",
            "x-stainless-retry-count", "x-stainless-runtime", "x-stainless-timeout", "connection",
            "accept-encoding", "anthropic-client-platform", "anthropic-client-version"}
FAKE_UUID = "00000000-0000-4000-8000-000000000000"
BILLING = re.compile(r"^x-anthropic-billing-header: cc_version=([0-9.]+)\.[0-9a-f]+; cc_entrypoint=([\w-]+);$")
FIXED_SYSTEM1 = "You are a Claude agent, built on Anthropic's Claude Agent SDK."


def san(x, key=None, parent_key=None):
    if isinstance(x, dict):
        return {k: san(v, k, key) for k, v in x.items()}
    if isinstance(x, list):
        return [san(v, key, parent_key) for v in x]
    if isinstance(x, str):
        if key in ("required", "enum"):
            return x
        if key == "description":
            return f"<description, {len(x)} characters>"
        if key in KEEP:
            return x
        return f"<text, {len(x)} characters>"
    return x


def san_system(blocks):
    out = []
    for i, blk in enumerate(blocks):
        blk = dict(blk)
        t = blk["text"]
        kind = "billing" if BILLING.match(t) else "fixed" if t == FIXED_SYSTEM1 else "CWD+date" if t.startswith("CWD: ") else "other"
        blk["text"] = f"<system[{i}] {kind}, {len(t)} characters>"
        out.append(blk)
    return out


def san_body(b):
    out = {}
    for k, v in b.items():
        if k == "system" and isinstance(v, list):
            out[k] = san_system(v)
        elif k == "metadata":
            md = {}
            for mk, mv in v.items():
                if mk == "user_id":
                    try:
                        u = json.loads(mv)
                        u = {a: (("d" * 64) if a == "device_id" else FAKE_UUID if a == "session_id"
                                 else (FAKE_UUID if (a == "account_uuid" and c) else c))
                             for a, c in u.items() for c in [u[a]]}
                        md[mk] = json.dumps(u, separators=(",", ":"))
                    except Exception:
                        md[mk] = f"<text, {len(mv)} characters>"
                else:
                    md[mk] = san(mv, mk)
            out[k] = md
        else:
            out[k] = san(v, k)
    return out


def san_headers(h):
    out = []
    for k, v in h:
        lk = k.lower()
        if lk == "authorization" or lk == "x-api-key":
            v = "<hidden>"
        elif lk == "x-claude-code-session-id":
            v = FAKE_UUID
        elif lk == "host":
            v = "127.0.0.1:<port>"
        elif lk == "content-length":
            v = "<n>"
        elif lk not in KEEP_HDR:
            v = "<machine>"
        out.append([k, v])
    return out


def sample(label, n, name, note):
    d = RAW / label / "server"
    req = json.loads((d / f"{n:03d}-req.json").read_text(encoding="utf-8"))
    body = json.loads((d / f"{n:03d}-body.json").read_text(encoding="utf-8"))
    s = {"_note": note, "method": req["method"], "path": req["path"], "headers": dict(san_headers(req["headers"])),
         "body": san_body(body)}
    (OUT / name).write_text(json.dumps(s, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", name)


def main():
    OUT.mkdir(exist_ok=True)
    sample("ro-tool", 1, "req-ro-turn1.json", "Read only, turn 1. The first message is a LIST of blocks, cache_control on the last one.")
    sample("ro-tool", 2, "req-ro-turn2-toolresult.json",
           "Turn 2: thinking (with its signature) + text + tool_use come back; the tool_result of Read. The first message is a STRING now.")
    sample("write-tool", 1, "req-write-turn1.json", "The mode --write: the three tools Bash, Edit, Read.")
    sample("write-multi", 2, "req-write-turn2-two-tool-results.json",
           "Two tool_use in a turn, two tool_result in ONE user message. Bash has is_error, Read has none.")
    sample("ro-tool-nosig", 2, "req-ro-turn2-signature-empty.json",
           "The server sent no signature_delta: the thinking block comes back with an empty signature.")
    sample("ro-readmissing", 2, "req-ro-turn2-tool-error.json", "A tool_result with an error: is_error true, content is a string.")
    sample("ro-error400", 3, "req-retry-after-400.json",
           "The third request after two answers of 400: without context_management and thinking.display, without two betas.")
    sample("ro-cut", 4, "req-retry-after-cut.json", "After a stream that was cut: one more system-reminder block in the user message.")
    sample("write-loop", 4, "req-wrapup-resume.json",
           "A --resume that asks for a report: tools is an empty list, the prompt is in the same message as the tool_result.")
    sample("write-compact", 2, "req-compact-reminder.json",
           "The context is nearly full (usage says 195000): a very long text block that asks for a summary is added to the user message.")
    sample("write-compact", 4, "req-compact-after.json", "After the summary: a single user message that holds it.")
    sample("write-edit", 2, "req-write-turn2-edit-ok.json", "The tool_result of an Edit that worked: a string, no is_error.")
    sample("ro-denied", 2, "req-ro-turn2-denied.json", "The tool_result of a command that was refused: is_error true.")
    sample("ro-tool-noeffort", 1, "req-ro-turn1-no-effort.json", "Without --effort: output_config.effort is medium.")
    sample("ro-tool-inheritenv", 1, "req-ro-turn1-desktop-env.json",
           "With the CLAUDE_CODE_* variables of Claude Desktop: another User-Agent, and two headers anthropic-client-*.")

    # an answer of the stand-in that Claude Code takes, as a stream
    body = {"tools": [{"name": "Read"}], "messages": [{"role": "user", "content": "x"}], "_cwd_hint": "<folder>"}
    blocks, stop = fake_server.build_blocks(body, "tool", False)
    sse = b"".join(fake_server.sse(e, d) for e, d in fake_server.stream_events("qwen4-35b-a3b", blocks, stop))
    (OUT / "resp-stream-tool.sse").write_bytes(sse)
    (OUT / "resp-error-openai-400.json").write_text(json.dumps(fake_server.openai_error(400), indent=1) + "\n")
    print("wrote resp-*")


if __name__ == "__main__":
    main()
