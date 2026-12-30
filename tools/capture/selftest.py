"""A quick test of the stand-in with urllib, without `claude`: no stream, count_tokens, an unknown path, 400.

  python selftest.py
"""
import json
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_server import FakeServer  # noqa: E402


def post(url, obj):
    req = urllib.request.Request(url, data=json.dumps(obj).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer x"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def main():
    out = tempfile.mkdtemp(prefix="capture-selftest-")
    body = {"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "Read", "description": "x", "input_schema": {"type": "object"}}]}
    ok = True
    for scenario in ("tool", "notool", "error400", "error400a"):
        s = FakeServer(out, scenario)
        base = s.start()
        r1 = post(base + "/v1/messages?beta=true", dict(body, stream=False))
        r2 = post(base + "/v1/messages/count_tokens", body)
        r3 = post(base + "/v1/messages?beta=true", dict(body, stream=True))
        r4 = post(base + "/v1/not-there", {})
        s.stop()
        print(scenario, "non-stream:", r1[0], r1[1][:110])
        print(scenario, "count_tokens:", r2[0], r2[1])
        print(scenario, "stream:", r3[0], r3[1][:60].replace("\n", " "))
        print(scenario, "unknown path:", r4[0])
        if scenario == "tool":
            m = json.loads(r1[1])
            ok &= r1[0] == 200 and m["stop_reason"] == "tool_use" and [b["type"] for b in m["content"]] == [
                "thinking", "text", "tool_use"]
            ok &= r2[0] == 200 and "input_tokens" in json.loads(r2[1])
            ok &= r3[0] == 200 and r3[1].startswith("event: message_start") and r3[1].rstrip().endswith('"message_stop"}')
        if scenario.startswith("error400"):
            ok &= r1[0] == 400
    print("OK" if ok else "WRONG")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
