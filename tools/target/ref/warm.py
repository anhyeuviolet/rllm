"""Warm the main card before a soak: four sessions draw tokens for some time, nothing is judged.

  NINFER_KEY=... python warm.py --url http://127.0.0.1:18082 --seconds 300

Why: the first R6 row of a soak ran on a card of 42 C at its full clock, the last on one of 86 C
that the driver holds back, and rule 7 of soak.py took the difference for a loss
of speed. Standard library only. The key comes from NINFER_KEY and goes nowhere else. Exit code 1
when no request at all was answered.
"""
import argparse
import json
import os
import threading
import time
import urllib.request

PROMPTS = ["Kể một câu chuyện thật dài về một xưởng sơn ở Hải Phòng, nhiều chi tiết.",
           "Viết một chương trình Python quản lý kho sơn, có lớp, có kiểm thử, có chú thích."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--seconds", type=float, required=True)
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--sessions", type=int, default=4)
    args = ap.parse_args()
    headers = {"content-type": "application/json"}
    if os.environ.get("NINFER_KEY"):
        headers["authorization"] = "Bearer " + os.environ["NINFER_KEY"]
    end = time.monotonic() + args.seconds
    done, failed = [0] * args.sessions, [0] * args.sessions

    def session(i):
        while time.monotonic() < end:
            body = {"model": args.model, "messages": [{"role": "user", "content": PROMPTS[i % 2]}],
                    "max_tokens": 1024, "temperature": 0.7}
            request = urllib.request.Request(args.url + "/v1/chat/completions", json.dumps(body).encode(), headers)
            try:
                with urllib.request.urlopen(request, timeout=300) as reply:
                    json.load(reply)
                done[i] += 1
            except Exception:  # noqa: BLE001: nothing is judged here, the count says it
                failed[i] += 1
                time.sleep(1)

    threads = [threading.Thread(target=session, args=(i,)) for i in range(args.sessions)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"WARM {sum(done)} answers and {sum(failed)} failures in {args.seconds:.0f} s of {args.sessions} sessions")
    return 0 if sum(done) else 1


if __name__ == "__main__":
    raise SystemExit(main())
