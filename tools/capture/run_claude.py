"""Runs `claude -p` as a script does that gives it one job, against the stand-in of fake_server.py, and records every request.

ANTHROPIC_BASE_URL is the stand-in and ANTHROPIC_AUTH_TOKEN a made-up key. The environment is clean by default: every CLAUDE* and
ANTHROPIC* variable of the caller is left out. No model is asked and nothing leaves this machine.

  RLLM_CAPTURES=DIR python run_claude.py --scenario tool --mode ro --label ro-tool
  RLLM_CAPTURES=DIR python run_claude.py --scenario loop --mode write --max-turns 2 --resume-wrapup --label write-loop

The raw recordings go to DIR/<label>/. They may hold private text: keep DIR out of Git. sanitize.py makes samples of them.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_server import FakeServer  # noqa: E402

FAKE_KEY = "fake-key-not-a-secret-0000"
MODEL = "qwen4-35b-a3b"
CONTEXT_CAP = 200_000

RO_TOOLS = ["Read"] + [f"Bash({c} *)" for c in (
    "ls", "cat", "head", "tail", "wc", "rg", "grep", "find", "git log", "git diff", "git show",
    "git status", "git blame", "git grep")]
RW_TOOLS = ["Read", "Edit", "Bash"]
NO_TOOLS = ["Agent", "Task", "WebFetch", "WebSearch",
            "Bash(git commit *)", "Bash(git push *)", "Bash(git reset *)", "Bash(rm -rf *)"]
WRAP_UP = ("Bạn đã hết số lượt cho phép, không được gọi công cụ nữa. Viết NGAY báo cáo cuối: "
           "việc nào XONG, việc nào DỞ (đang ở bước nào), tệp nào đã sửa, việc nào CHƯA làm.")

PROMPTS = {
    "tool": "Doc tep hello.txt trong thu muc hien tai roi cho biet noi dung cua no.",
    "compact": "Doc tep hello.txt trong thu muc hien tai roi cho biet noi dung cua no.",
    "tool_nosig": "Doc tep hello.txt trong thu muc hien tai roi cho biet noi dung cua no.",
    "multi": "Doc tep hello.txt va liet ke thu muc hien tai, roi bao cao.",
    "notool": "Thu do: chi tra loi mot cau ngan, khong can dung cong cu.",
    "loop": "Doc tep hello.txt trong thu muc hien tai roi cho biet noi dung cua no.",
    "error400": "Thu do: chi tra loi mot cau ngan.",
    "edit": "Tao tep new.txt trong thu muc hien tai.",
    "denied": "Tao tep denied.txt bang lenh touch.",
    "readmissing": "Doc tep khong-co.txt.",
    "error400a":"Thu do: chi tra loi mot cau ngan.",
    "error500":"Thu do: chi tra loi mot cau ngan.",
    "cut": "Doc tep hello.txt trong thu muc hien tai roi cho biet noi dung cua no.",
}


SET_NAMES = {"ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_MODEL", "ANTHROPIC_DEFAULT_HAIKU_MODEL",
             "ANTHROPIC_DEFAULT_SONNET_MODEL", "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_FABLE_MODEL",
             "CLAUDE_CODE_SUBAGENT_MODEL", "CLAUDE_CODE_MAX_CONTEXT_TOKENS", "CLAUDE_CODE_AUTO_COMPACT_WINDOW",
             "CLAUDE_CODE_MAX_OUTPUT_TOKENS", "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
             "CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS"}


def build_env(base_url, inherit):
    if inherit:
        env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    else:
        env = {k: v for k, v in os.environ.items()
               if not (k.startswith("CLAUDE") or k.startswith("ANTHROPIC"))}
    env.update({
        "ANTHROPIC_BASE_URL": base_url,
        "ANTHROPIC_AUTH_TOKEN": FAKE_KEY,
        "ANTHROPIC_MODEL": MODEL,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": MODEL,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": MODEL,
        "ANTHROPIC_DEFAULT_FABLE_MODEL": MODEL,
        "CLAUDE_CODE_SUBAGENT_MODEL": MODEL,
        "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(CONTEXT_CAP),
        "CLAUDE_CODE_AUTO_COMPACT_WINDOW": str(CONTEXT_CAP),
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "32000",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS": "1",
    })
    return env


def build_cmd(sid, write, max_turns, effort="high"):
    base = [shutil.which("claude") or "claude", "-p", "--bare", "--model", MODEL, "--output-format", "json",
            "--permission-mode", "dontAsk"] + (["--effort", effort] if effort else [])
    cmd = base + ["--session-id", sid, "--max-turns", str(max_turns),
                  "--allowedTools", ",".join(RW_TOOLS if write else RO_TOOLS),
                  "--disallowedTools", ",".join(NO_TOOLS),
                  "--tools", "Bash,Read,Edit" if write else "Bash,Read"]
    return base, cmd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", default="tool", choices=sorted(PROMPTS))
    ap.add_argument("--mode", default="ro", choices=["ro", "write"])
    ap.add_argument("--label", required=True)
    ap.add_argument("--max-turns", type=int, default=40)
    ap.add_argument("--prompt")
    ap.add_argument("--inherit-env", action="store_true", help="keep the CLAUDE* and ANTHROPIC* variables of the caller")
    ap.add_argument("--no-effort", action="store_true", help="without --effort, to compare")
    ap.add_argument("--resume-wrapup", action="store_true", help="when the turns are used up, ask for a report with --resume")
    ap.add_argument("--timeout", type=int, default=150)
    a = ap.parse_args()

    if not os.environ.get("RLLM_CAPTURES"):
        sys.exit("set RLLM_CAPTURES to a folder for the raw recordings")
    write = a.mode == "write"
    out = Path(os.environ["RLLM_CAPTURES"]) / a.label
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    cwd = Path(tempfile.mkdtemp(prefix="rllm-capture-")).resolve()   # the long path, not the short form of Windows
    (cwd / "hello.txt").write_text("xin chao tu tep thu\n", encoding="utf-8")
    srv = FakeServer(out / "server", a.scenario, write, str(cwd).replace("\\", "/"))
    base_url = srv.start()
    env = build_env(base_url, a.inherit_env)
    sid = str(uuid.uuid4())
    base, cmd = build_cmd(sid, write, a.max_turns, None if a.no_effort else "high")
    prompt = a.prompt or PROMPTS[a.scenario]
    (out / "meta.json").write_text(json.dumps({
        "scenario": a.scenario, "mode": a.mode, "cmd": cmd[:0] + [c for c in cmd], "stdin_prompt": prompt,
        # The VALUES of the variables set here only; of the others the names, for they may hold a token.
        "env_set": {k: v for k, v in env.items() if k in SET_NAMES and k != "ANTHROPIC_AUTH_TOKEN"},
        "env_inherited_claude_names": sorted(k for k in env if k.startswith(("CLAUDE", "ANTHROPIC"))),
        "cwd_is_temp_dir": True,
        "claude_version": subprocess.run([cmd[0], "--version"], capture_output=True, text=True).stdout.strip(),
        "session_id": sid}, ensure_ascii=False, indent=1), encoding="utf-8")

    t0 = time.time()
    result = {}
    try:
        p = subprocess.run(cmd, input=prompt, env=env, capture_output=True, text=True, encoding="utf-8",
                           timeout=a.timeout, cwd=str(cwd))
        (out / "claude-stdout.json").write_text(p.stdout or "", encoding="utf-8")
        (out / "claude-stderr.txt").write_text(p.stderr or "", encoding="utf-8")
        result["rc"] = p.returncode
        if a.resume_wrapup and '"error_max_turns"' in (p.stdout or ""):
            srv.state["rec"].save("NOTE", "--- the resume begins ---", [], b"", note="resume")
            w = subprocess.run(base + ["--resume", sid, "--max-turns", "1", "--tools", ""], input=WRAP_UP, env=env,
                               capture_output=True, text=True, encoding="utf-8", timeout=a.timeout, cwd=str(cwd))
            (out / "claude-resume-stdout.json").write_text(w.stdout or "", encoding="utf-8")
            (out / "claude-resume-stderr.txt").write_text(w.stderr or "", encoding="utf-8")
            result["resume_rc"] = w.returncode
    except subprocess.TimeoutExpired:
        result["timeout"] = True
    finally:
        srv.stop()
        # The transcript of this very session, by its id.
        removed = 0
        projects = Path.home() / ".claude" / "projects"
        for t in projects.glob(f"*/{sid}.jsonl"):
            t.unlink(missing_ok=True)
            removed += 1
        for t in projects.glob(f"*/{sid}"):      # a summary makes a folder <sid>/subagents/... too
            if t.is_dir():
                shutil.rmtree(t, ignore_errors=True)
                removed += 1
        try:                                     # and an empty folder session-env/<sid>
            (Path.home() / ".claude" / "session-env" / sid).rmdir()
        except OSError:
            pass
        for proj in projects.glob("*rllm-capture-*"):   # the project folder of this temporary folder, once empty
            try:
                proj.rmdir()
            except OSError:
                pass
        result["transcripts_removed"] = removed
        shutil.rmtree(cwd, ignore_errors=True)
    result["seconds"] = round(time.time() - t0, 1)
    result["requests_recorded"] = srv.state["rec"].n

    # Whether a real key is in the recordings: the values of variables that look like one. Only the count is printed.
    secrets = [v for k, v in os.environ.items()
               if any(s in k.upper() for s in ("KEY", "TOKEN", "SECRET", "PASSWORD")) and len(v) >= 8]
    leak = 0
    for f in out.rglob("*"):
        if f.is_file():
            txt = f.read_text(encoding="utf-8", errors="replace")
            leak += sum(1 for s in secrets if s in txt)
    result["real_secret_leaks_in_capture"] = leak
    (out / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
