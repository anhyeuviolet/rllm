"""The long soak without a card: every rule of long_soak_report.py fails on its own fault, and
only that rule; a clean day passes. Then long_soak.py itself against a server on this machine
(stub_server.py, and rllm-server --fake when it is built), killed and resumed, stopped early, with the
server restarted under it. On Linux long-soak.sh too, with stand-ins for docker, nvidia-smi and
journalctl.

python -B test_long_soak.py            # RLLM_FAKE_SERVER=<rllm-server> RLLM_FAKE_CKPT=<its tokenizer>

The numbers of the faults are written here, not read from the report: a limit loosened there makes
its test fail.
"""
import contextlib
import datetime
import functools
import io
import json
import math
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import long_soak  # noqa: E402
import long_soak_report as judge  # noqa: E402
import spec_counts  # noqa: E402

HERE = Path(__file__).resolve().parent
T0 = 1_800_000_000.0
HOUR, MIB = 3600, 2 ** 20
MAIN, PEER = "GPU-11111111-main", "GPU-22222222-peer"
CAP = 16 * 1024 * MIB
LOADED = 797
SERVER = dict(container="c" * 64, pid=4242, start=99)
# A soak of 6.01 hours, 2026-12-21: judge.buckets of its raw host.txt and metrics.jsonl: hours, and MiB
# outside the store.
KEPT_6H = ((.25, 497), (.75, 573), (1.25, 631), (1.75, 649), (2.25, 662), (2.75, 663), (3.25, 646), (3.75, 705),
            (4.25, 691), (4.75, 715), (5.25, 713), (5.75, 710))


@functools.lru_cache(maxsize=None)
def smi(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y/%m/%d %H:%M:%S.%f")[:-3]


class Day:
    """A clean run, every file of its directory. `hours` ran of `planned`."""

    def __init__(self, hours=24.0, planned=24.0):
        self.hours, self.planned, self.rng = hours, planned, random.Random(1)
        self.end = T0 + hours * HOUR
        self.segments = [dict(n=1, pid=1, t0=T0, beat=self.end, t_end=self.end)]
        self.ended = "done"
        self.server = lambda t: SERVER
        self.outside = lambda h: 400 + 77 * math.log(max(h, .1) / .1) / 1.0      # settles as that soak did
        self.pinned = lambda h: 580
        self.vram = lambda role, h: 46_354 if role == "main" else 11_958
        self.temp = lambda role, t: (80 + 8 * math.sin(t / 700)) if role == "main" else 55
        self.reasons = lambda t: 4
        self.limits = dict(main=dict(max_operating=90, slowdown=92, shutdown=97), peer=dict(slowdown=93, shutdown=98))
        self.front, self.health = (lambda t: "live"), (lambda t: 200)
        self.kernel = lambda t: dict(readable=True, xid=[], oom=[])
        self.docker = lambda t: dict(readable=True, running=True, restarts=0, oom_killed=False)
        self.draw = lambda h: 220.0
        self.read = lambda h: 17_900.0
        self.metric = lambda t, m: m
        self.probe = lambda n, row: row
        self.requests, self.events, self.files = [], [], {}
        streams = ["agent0", "agent1", "agent2", "long", "batch", "cancel", "short", "viet"]
        for i in range(int(hours * 60)):
            t, s = T0 + 60 * i, streams[i % len(streams)]
            self.requests.append(dict(id=i, stream=s, kind="x", t=t, prompt=100, max_tokens=64, tokens=64, status=200,
                                      error=None, done=s != "cancel", cancelled=s == "cancel", cached=0, reported=100,
                                      t_first=t + 1, t_last=t + 2, t_end=t + 2, cjk=0, other=0, broken=0, chars=9, talk=i, calls=1))

    def times(self, every):
        return (T0 + every * i for i in range(int(self.hours * HOUR / every)))

    def write(self, path):
        path = Path(path)
        lines = lambda name, rows: (path / f"{name}.jsonl").write_text(  # noqa: E731
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        state = dict(session="s", planned_s=self.planned * HOUR, dry=False, images=False, t_load_start=T0,
                     server=SERVER, segments=self.segments, counters={}, ended=self.ended)
        if self.ended:
            state["t_load_end"] = self.end
        (path / "state.json").write_text(json.dumps(state))
        (path / "anon-loaded.txt").write_text(f"{LOADED}\n")
        (path / "cards.json").write_text(json.dumps(dict(main=MAIN, peer=PEER, utc_offset="+0000", since=T0, limits=self.limits)))
        store = lambda t: int(CAP * (.93 + .06 * ((t // 30) % 5) / 5)) if t > T0 + HOUR else int(CAP * (t - T0) / HOUR * .9)  # noqa: E731
        host = []
        for t in self.times(30):
            h, who = (t - T0) / HOUR, self.server(t)
            row = dict(t=t, container=SERVER["container"], pid=None, start=None, available=40_000)
            if who:
                row.update(who, RssShmem=self.pinned(h), RssFile=40_000,
                           RssAnon=LOADED + store(t) / MIB + self.outside(h) + self.rng.gauss(0, 60))
            host.append(row)
        lines("host", host)
        metrics = []
        for t in self.times(30):
            n = int(t - T0)
            m = {"rllm:requests_failed_total": 0, "rllm:front_deaths_total": 0, "rllm:front_hangs_total": 0,
                 "rllm:front_prompts_total": n, "rllm:front_fell_back_total": 0, "rllm:prefix_cache_failed": 0,
                 "rllm:front_passed_by_total{why=refused}": 0, "rllm:prefix_cache_bytes": store(t),
                 "rllm:prefix_cache_cap_bytes": CAP, "rllm:prefix_cache_hits_total": n, "rllm:prefix_cache_prompts_total": n}
            metrics.append(dict(t=t, health=self.health(t), front=self.front(t), m=self.metric(t, m)))
        lines("metrics", metrics)
        lines("machine", [dict(t=t, kind="machine", kernel=self.kernel(t), docker=self.docker(t)) for t in self.times(60)])
        lines("smaps", [dict(t=t, kinds=dict(anon=17_000, heap=60)) for t in self.times(HOUR)])
        lines("requests", self.requests)
        lines("events", self.events)
        probes = []
        for n in range(int(self.hours * 4) + 1):
            t = min(T0 + 900 * n, self.end - 1)
            h = (t - T0) / HOUR
            probes.append(self.probe(n, dict(t=t, slot=n, outcome="ok", bits="same", piped=1, read=self.read(h),
                                             draw=[self.draw(h) * (1 + .002 * (-1) ** n)] * 2)))
        lines("probes", probes)
        with open(path / "gpu.csv", "w") as f:
            for t in self.times(20):
                h = (t - T0) / HOUR
                for role, uuid in (("main", MAIN), ("peer", PEER)):
                    f.write(f"{smi(t)}, {uuid}, {self.vram(role, h):.0f}, {self.temp(role, t):.0f}, 2050, 295.1, "
                            f"0x{self.reasons(t) if role == 'main' else 0:016x}, 14000, N/A\n")
        for name, text in self.files.items():
            (path / name).write_text(text)


class Verdicts(unittest.TestCase):
    def judged(self, day):
        """({title: state}, exit code, what was printed) of a day."""
        with tempfile.TemporaryDirectory() as tmp:
            day.write(tmp)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = judge.main([tmp])
            text = out.getvalue()
            if os.environ.get("SHOW_DAMAGE"):
                print(f"\n== {self._testMethodName}, exit {code}", *(
                    x for x in text.splitlines() if x.startswith(("MISSED", "NOT ", "LONG SOAK VERDICT"))), sep="\n", file=sys.stderr)
            result = json.loads((Path(tmp) / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(result["code"], code)
        return {r["title"]: r["state"] for r in result["rules"]}, code, text

    def only(self, day, title, code=1, state="MISSED", words=""):
        states, got, text = self.judged(day)
        self.assertEqual({k: v for k, v in states.items() if v != "OK"}, {title: state}, text)
        self.assertEqual(got, code, text)
        self.assertIn(words, text)
        return text

    def test_a_clean_day_passes(self):
        states, code, text = self.judged(Day())
        self.assertEqual((set(states.values()), code), ({"OK"}, 0), text)
        self.assertIn("| 9 | RAM outside the store |", text)

    # -- memory
    def test_a_leak_of_1_mib_a_minute(self):
        day = Day()
        settles = day.outside
        day.outside = lambda h: settles(h) + 60 * h
        self.only(day, "RAM outside the store", words="it grows and does not settle, a leak")

    def test_a_leak_that_starts_late(self):
        day = Day()
        settles = day.outside
        day.outside = lambda h: settles(h) + 40 * max(0, h - 10)
        self.only(day, "RAM outside the store", words="a leak")

    def test_fragments_that_settle_pass_and_are_no_leak_when_the_run_is_short(self):
        day = Day()                              # the clean day settles by 77 MiB an e-fold
        self.assertEqual(self.judged(day)[1], 0)
        day.outside = lambda h: 300 + 900 * (1 - math.exp(-h / 9))     # not yet settled after a day
        self.only(day, "RAM outside the store", 4, "NOT JUDGED", "still settling")

    def test_a_small_leak_is_not_taken_for_ok(self):
        day = Day()
        day.outside = lambda h: 600 + 12 * h     # about the limit: 11.4 MiB an hour
        self.only(day, "RAM outside the store", 4, "NOT JUDGED", "not decided")

    def test_the_recorded_six_hours_do_not_decide(self):
        state, said, numbers = judge.leak(list(KEPT_6H), 6.01)
        self.assertEqual(state, "NOT JUDGED", said)
        self.assertAlmostEqual(numbers["slope"], 21, delta=.5)
        self.assertLess(numbers["low"], 0)
        self.assertGreater(numbers["high"], 11.4)

    def test_the_fit(self):
        slope, half = judge.fit([(x, 3 * x + 1) for x in range(10)])
        self.assertAlmostEqual(slope, 3)
        self.assertEqual(half, 0)
        rng = random.Random(3)
        inside = 0
        for _ in range(300):                     # the 95% interval holds the slope about 95% of the time
            slope, half = judge.fit([(x, 3 * x + rng.gauss(0, 5)) for x in range(24)])
            inside += abs(slope - 3) <= half
        self.assertGreater(inside, 270)

    def test_page_locked_memory_that_grows(self):
        day = Day()
        day.pinned = lambda h: 580 + 5 * h
        self.only(day, "Page-locked RAM", words="rose")

    def test_a_card_that_fills_up(self):
        day = Day()
        day.vram = lambda role, h: 40_000 + 60 * h if role == "main" else 11_958
        self.only(day, "VRAM", words="still grows")
        day.vram = lambda role, h: 46_700 if role == "main" else 11_958
        self.only(day, "VRAM", words="the limit is 46592")

    def test_the_stop_below_8_gib(self):
        day = Day()
        day.files["memavailable-stop.txt"] = "MemAvailable 8000 MiB below 8192 at 1: the server is stopped\n"
        self.only(day, "RAM outside the store", words="MemAvailable 8000")

    # -- answers and speed
    def test_one_wrong_bit(self):
        day = Day()
        day.probe = lambda n, row: dict(row, bits="differ", wrong=["alone"]) if n == 40 else row
        self.only(day, "Same bits", words="window 40 at hour 10.00: alone differ")

    def test_windows_that_never_got_quiet(self):
        day = Day()
        day.probe = lambda n, row: dict(t=row["t"], slot=n, outcome="busy", why="requests still ran") if n % 4 == 1 else row
        self.only(day, "Same bits", 4, "NOT JUDGED", "requests still ran")

    def test_a_slower_last_hour(self):
        day = Day()
        day.draw = lambda h: 220 if h < 22 else 220 * .94
        self.only(day, "Speed, last hour", words="tok/s drawn: 207.2 in the last hour, 220.0 in the first (-5.8%)")
        day.draw = lambda h: 220 if h < 22 else 220 * .96
        self.assertEqual(self.judged(day)[1], 0)
        day.read = lambda h: 17_900 if h < 22 else 16_900
        self.only(day, "Speed, last hour", words="tok/s read")

    def test_a_failed_request(self):
        day = Day()
        day.requests[7 * 8 + 6].update(status=500, done=False, error="boom")
        self.only(day, "Failed requests", words="HTTP 500")

    def test_a_wrong_picture_and_a_broken_character(self):
        day = Day()
        day.requests.append(dict(day.requests[6], id=9, stream="image", right=False))
        self.only(day, "Failed requests")
        day = Day()
        day.requests[7].update(broken=1)
        self.only(day, "Failed requests", words="U+FFFD")

    # -- the machine
    def test_one_xid_line(self):
        day = Day()
        line = "2026-12-23T01:02:03 host kernel: NVRM: Xid (PCI:0000:01:00): 79, GPU has fallen off the bus."
        day.kernel = lambda t: dict(readable=True, xid=[line] if t > T0 + 5 * HOUR else [], oom=[])
        self.only(day, "Kernel log", words="1 Xid lines")

    def test_an_oom_line(self):
        day = Day()
        day.kernel = lambda t: dict(readable=True, xid=[], oom=["kernel: Out of memory: Killed process 1"])
        self.only(day, "Kernel log", words="1 OOM lines")

    def test_an_unreadable_kernel_log_is_missed(self):
        day = Day()
        day.kernel = lambda t: dict(readable=False, why="an empty kernel log")
        self.only(day, "Kernel log", words="could not be read (an empty kernel log)")
        day.kernel = lambda t: dict(readable=t < T0 + 20 * HOUR, why="x", xid=[], oom=[])
        self.only(day, "Kernel log", words="could not be read at the end")

    def test_a_hot_card(self):
        day = Day()
        cool = day.temp
        day.temp = lambda role, t: 91 if role == "main" and T0 + 9000 < t < T0 + 9200 else cool(role, t)
        self.only(day, "Temperature", words="above 90 C for 180 s in a row")
        day.temp = lambda role, t: 91 if role == "main" and T0 + 9000 < t < T0 + 9030 else cool(role, t)
        self.assertEqual(self.judged(day)[1], 0)
        day.temp, day.reasons = cool, lambda t: 0x24 if t < T0 + 600 else 4
        self.only(day, "Temperature", words="slowed down for its temperature in 30 samples")

    def test_a_card_without_limits_gets_the_proposed_one(self):
        day = Day()
        day.limits = {}
        day.temp = lambda role, t: 91
        self.assertIn("90 C (proposed", self.only(day, "Temperature"))

    # -- the process of the server and of the load
    def test_a_server_that_was_restarted(self):
        day = Day()
        day.server = lambda t: SERVER if t < T0 + 9 * HOUR else dict(SERVER, pid=5555, start=1234)
        day.metric = lambda t, m: {k: v - 9 * HOUR if k.endswith("prompts_total") and t >= T0 + 9 * HOUR else v for k, v in m.items()}
        text = self.judged(day)
        self.assertEqual((text[0]["Server process"], text[1]), ("MISSED", 1))
        self.assertIn("counters fell", text[2])

    def test_a_server_that_was_gone_for_a_while(self):
        day = Day()
        day.server = lambda t: None if T0 + 7200 <= t < T0 + 7260 else SERVER
        self.only(day, "Server process", words="no server process in 2 samples")

    def test_docker_restarted_or_killed_it(self):
        day = Day()
        day.docker = lambda t: dict(readable=True, running=True, restarts=1, oom_killed=True)
        self.assertIn("OOMKilled", self.only(day, "Server process", words="restarted the container 1 times"))

    def test_health(self):
        day = Day()
        day.health = lambda t: 503 if t == T0 + 3000 else 200
        self.only(day, "Server process", words="/health 503 in 1 samples")

    def test_the_front_died(self):
        day = Day()
        day.front = lambda t: "reviving" if T0 + 3000 <= t < T0 + 3060 else "live"
        day.metric = lambda t, m: dict(m, **{"rllm:front_deaths_total": int(t >= T0 + 3000)})
        self.only(day, "Second card, prefixes", words="the front died 1 times")

    def test_a_load_that_died_and_went_on(self):
        day = Day()
        gone = T0 + 5 * HOUR
        day.segments = [dict(n=1, pid=1, t0=T0, beat=gone), dict(n=2, pid=2, t0=gone + 43, beat=day.end, t_end=day.end, gap=43, same_server=True)]
        states, code, text = self.judged(day)
        self.assertEqual(code, 0, text)
        self.assertIn("it went on after 43 s with the same server process", text)
        day.segments[1].update(t0=gone + 2 * HOUR, gap=2 * HOUR)
        self.only(day, "Load", 3, "NOT ENOUGH LOAD", "away for 7200 s")

    def test_stopped_early(self):
        day = Day(hours=14, planned=72)
        day.ended = "stopped"
        states, code, text = self.judged(day)
        self.assertEqual(code, 6, text)
        self.assertIn("PARTIAL: 14.00 h of 72 h (stopped), nothing missed", text)
        day.kernel = lambda t: dict(readable=True, xid=["NVRM: Xid 31"], oom=[])
        self.assertEqual(self.judged(day)[1], 1)
        day = Day(hours=3, planned=24)
        day.ended = None                         # still running
        states, code, text = self.judged(day)
        self.assertEqual((code, states["RAM outside the store"]), (6, "NOT JUDGED"), text)

    def test_a_short_plan_is_no_evidence(self):
        self.assertEqual(self.judged(Day(hours=14, planned=14))[1], 5)

    def test_samples_that_are_missing_are_not_ok(self):
        for name, title in (("gpu.csv", "Temperature"), ("host.jsonl", "Server process"), ("metrics.jsonl", "Second card, prefixes"),
                            ("machine.jsonl", "Kernel log"), ("probes.jsonl", "Same bits"), ("anon-loaded.txt", "RAM outside the store")):
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                Day(hours=5).write(tmp)
                (Path(tmp) / name).unlink()
                rules = {r.title: r.state for r in judge.judge(tmp)[0]}
                self.assertNotEqual(rules[title], "OK")


class Parts(unittest.TestCase):
    def test_limits_of_both_forms_of_nvidia_smi(self):
        old = """        GPU Current Temp                  : 35 C
        GPU Shutdown Temp                 : 98 C
        GPU Slowdown Temp                 : 95 C
        GPU Max Operating Temp            : 88 C"""
        self.assertEqual(long_soak.card_limits(old), dict(shutdown=98, slowdown=95, max_operating=88))
        new = """        GPU Current Temp                  : 57 C
        GPU T.Limit Temp                  : 33 C
        GPU Shutdown T.Limit Temp         : -5 C
        GPU Slowdown T.Limit Temp         : -2 C
        GPU Max Operating T.Limit Temp    : 0 C
        GPU Target Temperature            : N/A"""
        self.assertEqual(long_soak.card_limits(new), dict(shutdown=95, slowdown=92, max_operating=90))
        self.assertEqual(long_soak.card_limits("nothing"), {})

    def test_kinds_of_smaps(self):
        text = ("7f00-7f10 rw-p 0 00:00 0 \nSize: 2048 kB\nRss: 2048 kB\n01-02 rw-p 0 00:00 0 [heap]\nRss: 1024 kB\n"
                "03-04 rw-s 0 00:07 805 /dev/nvidiactl\nRss: 4096 kB\n05-06 rw-s 0 00:01 9 /dev/zero (deleted)\nRss: 1024 kB\n"
                "07-08 r--p 0 08:01 7 /ckpt/model 1.safetensors\nRss: 3072 kB\n")
        self.assertEqual(long_soak.smaps_kinds(text), dict(anon=2, heap=1, nvidia=4, pinned=1, files=3))

    def test_phases(self):
        self.assertEqual([long_soak.phase_of(t) for t in (0, 5399, 5400, 6600, 7199, 7200)],
                         ["mixed", "mixed", "busy", "idle", "idle", "mixed"])

    def test_the_drafting_counters(self):
        a = spec_counts.counts([("vllm:spec_decode_num_drafts_total", 10), ("vllm:spec_decode_num_accepted_tokens_total", 5),
                                ("vllm:spec_decode_num_draft_tokens_total", 30),
                                ("vllm:spec_decode_num_accepted_tokens_per_pos_total", 5)])
        self.assertEqual(a, dict(rounds=10, drafted=30, accepted=5))
        self.assertEqual(spec_counts.tokens_per_round(a, dict(rounds=20, accepted=25)), 3)
        self.assertIsNone(spec_counts.counts([("rllm:requests_finished_total", 3)]))
        self.assertEqual(spec_counts.counts([("rllm:mtp_drafts_total", 2), ("rllm:mtp_accepted_tokens_total", 1)])["rounds"], 2)

    def test_the_agent_body_is_the_recorded_one(self):
        body = long_soak.refill(json.loads(long_soak.SAMPLE.read_text(encoding="utf-8"))["body"])
        self.assertEqual([t["name"] for t in body["tools"]], ["Bash", "Edit", "Read"])
        self.assertEqual((body["thinking"]["type"], body["output_config"]["effort"], body["max_tokens"]), ("adaptive", "high", 32000))
        self.assertNotIn("characters>", json.dumps(body["tools"], ensure_ascii=False))
        texts = long_soak.Texts(HERE.parents[2])
        one, two = (long_soak.Talk(body, texts, s, 0, random.Random(s)) for s in ("agent0", "agent1"))
        first, second = (t.messages[0]["content"] for t in (one, two))
        self.assertEqual(first[:20_000], second[:20_000])
        self.assertNotEqual(first, second)
        one.answered(dict(blocks=[dict(type="thinking", thinking="x", signature="s"),
                                  dict(type="tool_use", id="t1", name="Read", input={})], stop="tool_use", prompt=9000))
        sent = one.request()["messages"]
        self.assertEqual([m["role"] for m in sent], ["user", "assistant", "user"])
        self.assertEqual((sent[2]["content"][0]["tool_use_id"], sent[1]["content"][0]["type"]), ("t1", "thinking"))
        self.assertIn("cache_control", sent[2]["content"][-1])
        self.assertNotIn("cache_control", json.dumps(one.messages))

    def test_a_picture_is_a_png(self):
        self.assertEqual(long_soak.picture("red", "blue")[:8], b"\x89PNG\r\n\x1a\n")

    def test_the_sampler(self):
        """Its files as the report reads them, from a machine that is made up; the stop below 8 GiB."""
        class Made(long_soak.Machine):
            killed, left = False, 40_000

            def docker(self):
                return dict(readable=True, id="c1", running=True, init=5, restarts=0, oom_killed=False)

            def server(self, docker):
                return dict(pid=7, start=1, inner=1)

            def memory(self, pid):
                return dict(RssAnon=900.0, RssShmem=5.0)

            def available(self):
                return self.left

            def smaps(self, inner):
                return dict(anon=900.0)

            def kernel(self, since):
                return dict(readable=True, xid=[], oom=[])

            def limits(self, uuid):
                return dict(slowdown=92)

            def gpu(self, path):
                Path(path).write_text("x\n")
                return subprocess.Popen([sys.executable, "-c", "pass"])

            def stop_server(self):
                self.killed = True
        with tempfile.TemporaryDirectory() as tmp:
            machine = Made("name", MAIN, PEER)
            sampler = long_soak.Sampler(tmp, machine, "http://127.0.0.1:9", "s")
            (Path(tmp) / "finish").touch()
            sampler.run()
            host = json.loads((Path(tmp) / "host.jsonl").read_text())
            self.assertEqual((host["container"], host["pid"], host["RssAnon"], host["session"]), ("c1", 7, 900.0, "s"))
            self.assertEqual(json.loads((Path(tmp) / "cards.json").read_text())["limits"]["main"], dict(slowdown=92))
            self.assertTrue(json.loads((Path(tmp) / "machine.jsonl").read_text())["kernel"]["readable"])
            machine.left = 8000
            sampler.host()
            self.assertTrue(machine.killed)
            self.assertIn("8000 MiB", (Path(tmp) / "memavailable-stop.txt").read_text())

    def test_the_kernel_log(self):
        class Told(long_soak.Machine):
            answers = []

            def call(self, *command, timeout=30):
                return self.answers.pop(0)
        m = Told("x")
        m.answers = [(1, "", "No journal files were opened due to insufficient permissions.")]
        self.assertFalse(m.kernel(T0)["readable"])
        m.answers = [(0, "", "")]                # with -q the hint is left out, and the answer empty
        self.assertFalse(m.kernel(T0)["readable"])
        m.answers = [(0, "a line\n", ""), (0, "x kernel: NVRM: Xid (PCI): 79\nx kernel: Out of memory: Killed process 3\nother\n", "")]
        got = m.kernel(T0)
        self.assertEqual((len(got["xid"]), len(got["oom"])), (1, 1))


# ======================================================================= against a server


def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def cases(path):
    """soak.json with made-up token IDs, small: what `soak.py prompts` writes in a dry run."""
    rng = random.Random(5)
    ids = lambda n: [rng.randrange(100, 90_000) for _ in range(n)]  # noqa: E731
    path.mkdir(parents=True, exist_ok=True)
    (path / "soak.json").write_text(json.dumps(dict(
        dry=True, agent=dict(head=ids(3000), pool=ids(40_000), calls=[ids(20)], close=ids(4), after=ids(5)),
        short={k: ids(40) for k in ("code", "explain", "story")},
        long=dict(long=ids(7163), long_220k=ids(9214), long_255k=ids(11_273)), batch=[ids(7100) for _ in range(4)])))
    return path


def wait_for(url, seconds=30):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        with contextlib.suppress(OSError):
            urllib.request.urlopen(url + "/health", timeout=2)
            return
        time.sleep(.1)
    raise AssertionError(f"nothing answers at {url}")


FAKE = os.environ.get("RLLM_FAKE_SERVER")
FAKE_CKPT = os.environ.get("RLLM_FAKE_CKPT")


class Runs(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cases, self.out = cases(self.dir / "cases"), self.dir / "out"
        self.procs, self.samplers = [], []
        self.port = port()
        self.url = f"http://127.0.0.1:{self.port}"

    def tearDown(self):
        for ended, thread in self.samplers:
            ended.set()
            thread.join(15)
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait()
            p.stdout.close()
        for _ in range(20):
            try:
                return self.tmp.cleanup()
            except OSError:                      # Windows frees the files of a killed process late
                time.sleep(.2)

    def start(self, *command):
        p = subprocess.Popen(list(map(str, command)), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                             env=dict(os.environ, PYTHONUTF8="1"))
        self.procs.append(p)
        return p

    def server(self, *more):
        p = self.start(sys.executable, "-B", HERE / "stub_server.py", "--port", self.port, "--accept", "1.4", *more)
        wait_for(self.url)
        return p

    def load(self, seconds, *more):
        return self.start(sys.executable, "-B", HERE / "long_soak.py", "run", self.out, "--cases", self.cases, "--hours",
                          seconds / 3600, "--url", self.url, "--dry", "--scale", 120, *more)

    def sampled(self):
        """Samples of /metrics beside the load, until the test ends."""
        self.out.mkdir(exist_ok=True)
        sampler = long_soak.Sampler(self.out, long_soak.Machine("none"), self.url, "s")
        ended = threading.Event()

        def go():
            while not ended.wait(.5):
                sampler.metrics()
        thread = threading.Thread(target=go, daemon=True)
        thread.start()
        self.samplers.append((ended, thread))

    def verdict(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = judge.main([str(self.out)])
        rules = {r["title"]: r for r in json.loads((self.out / "report.json").read_text(encoding="utf-8"))["rules"]}
        return rules, code, out.getvalue()

    def rows(self, name):
        return [json.loads(x) for x in (self.out / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()]

    def test_a_run_that_is_killed_and_goes_on(self):
        self.server()
        self.sampled()
        first = self.load(45, "--images")
        time.sleep(18)
        first.kill()
        first.wait()
        before = json.loads((self.out / "state.json").read_text(encoding="utf-8"))
        self.assertNotIn("ended", before)
        time.sleep(2)
        second = self.start(sys.executable, "-B", HERE / "long_soak.py", "run", self.out)
        text = second.communicate(timeout=120)[0]
        self.assertEqual(second.returncode, 0, text)
        self.assertRegex(text, r"LONG SOAK RESUMED segment 2 \(the load process before, pid \d+, is gone\) after a gap of \d+ s")
        rules, code, said = self.verdict()
        requests = self.rows("requests")
        self.assertEqual(len({q["id"] for q in requests}), len(requests))
        self.assertEqual({q["stream"] for q in requests}, {"agent0", "agent1", "agent2", "long", "cancel", "short", "viet", "image", "batch"})
        for title in ("Failed requests", "Same bits"):
            self.assertEqual(rules[title]["state"], "OK", said)
        self.assertIn("the load process had died", said)
        # The agents did what agents do: calls, a growing prompt, kept prefixes.
        agents = [q for q in requests if q["stream"] == "agent0" and q["done"]]
        self.assertGreater(sum(q["calls"] for q in agents), 3)
        self.assertGreater(max(q["cached"] for q in agents), 2000)
        # The same reference before and after: the windows of both processes were compared.
        windows = [w for w in self.rows("probes") if w["outcome"] == "ok"]
        self.assertGreater(len(windows), 3)
        # No cold prompt twice: every number of a counter was handed out once.
        state = json.loads((self.out / "state.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(state["counters"]["cold-long"], before["counters"]["cold-long"])
        self.assertEqual([s["n"] for s in state["segments"]], [1, 2])
        self.assertEqual(state["ended"], "done")
        # Once more: it has ended, and says so.
        again = self.start(sys.executable, "-B", HERE / "long_soak.py", "run", self.out)
        self.assertIn("has ended (done)", again.communicate(timeout=30)[0])

    def test_stop_and_one_wrong_word(self):
        control = self.dir / "control.json"
        self.server("--control", control)
        load = self.load(300)
        time.sleep(14)
        control.write_text('{"wrong": true}')
        time.sleep(12)
        control.write_text("{}")
        self.assertEqual(long_soak.main(["stop", str(self.out)]), 0)
        text = load.communicate(timeout=60)[0]
        self.assertEqual(load.returncode, 0, text)
        self.assertIn("LONG SOAK END stopped", text)
        rules, code, said = self.verdict()
        self.assertEqual((code, rules["Same bits"]["state"]), (1, "MISSED"), said)
        self.assertRegex(said, r"MISSED, after 0\.0\d h of 0\.08")

    def test_a_server_that_goes_away(self):
        control = self.dir / "control.json"
        server = self.server("--control", control)
        load = self.load(300)
        time.sleep(6)
        control.write_text('{"die": true}')
        text = load.communicate(timeout=60)[0]
        server.wait(10)
        self.assertEqual(load.returncode, 7, text)
        rules, code, said = self.verdict()
        self.assertEqual((code, rules["Server process"]["state"]), (1, "MISSED"), said)
        self.assertIn("the server was gone", said)

    def test_a_server_that_is_started_again_in_the_middle(self):
        """Its samples see the counters fall; the load goes on and says what failed."""
        server = self.server()
        self.sampled()
        load = self.load(25)
        time.sleep(12)
        server.kill()
        server.wait()
        time.sleep(2)
        self.server()
        text = load.communicate(timeout=60)[0]
        rules, code, said = self.verdict()
        self.assertEqual(code, 1, text + said)
        self.assertIn("counters fell, as after a restart", said)
        # Whether a request or a window of the probe was under way is up to the moment.
        self.assertIn("MISSED", (rules["Failed requests"]["state"], rules["Same bits"]["state"]), said)

    @unittest.skipUnless(FAKE and FAKE_CKPT, "RLLM_FAKE_SERVER and RLLM_FAKE_CKPT name a built rllm-server and a tokenizer")
    def test_against_rllm_server_fake(self):
        p = self.start(FAKE, FAKE_CKPT, "--fake", "--listen", f"127.0.0.1:{self.port}",
                       "--front-gpu", "GPU-22222222-2222-2222-2222-222222222222")
        threading.Thread(target=p.stdout.read, daemon=True).start()
        wait_for(self.url)
        self.sampled()
        load = self.load(40)
        text = load.communicate(timeout=120)[0]
        self.assertEqual(load.returncode, 0, text)
        rules, code, said = self.verdict()
        self.assertEqual({t: rules[t]["state"] for t in ("Failed requests", "Same bits", "Second card, prefixes")},
                         {"Failed requests": "OK", "Same bits": "OK", "Second card, prefixes": "OK"}, said)


# ======================================================================= the script


ON_LINUX = sys.platform.startswith("linux") and all(shutil.which(n) for n in ("bash", "flock", "setsid", "pgrep", "tail"))
DOCKER = r'''#!/usr/bin/env bash
# docker: one container, a stand-in server under a shell that plays its init.
S=$STUB_STATE
echo "docker $*" >> "$S/docker.log"
case $1 in
    run)
        if [[ " $* " != *" -d "* ]]; then
            for a in "$@"; do case $a in *:/out) echo binary > "${a%:/out}/rllm-server" ;; esac; done
            exit 0
        fi
        while (($#)); do case $1 in --name) name=$2 ;; esac; shift; done
        echo "$name" > "$S/name"
        setsid bash -c 'trap "kill -TERM \$p" TERM; "$1" -B "$2" --port "$3" --accept 1.4 --control "$4/control.json" & p=$!
            while :; do wait $p; code=$?; kill -0 $p 2> /dev/null || break; done; echo $code > "$4/code"' _ "$STUB_PYTHON" "$STUB_SERVER" "$RLLM_PORT" "$S" \
            > "$S/server.out" 2>&1 < /dev/null &
        echo $! > "$S/init"; echo 1 > "$S/id" ;;
    inspect)
        [[ -e $S/init ]] || exit 1
        up=false status=exited
        if kill -0 "$(cat "$S/init")" 2> /dev/null; then up=true status=running; fi
        code=$(cat "$S/code" 2> /dev/null || echo 0)
        case ${3:-} in
            *Running*) echo $up ;; *Pid*) cat "$S/init" ;; *ExitCode*) echo "$code false" ;; *Status*) echo "$status, started x" ;;
            *) echo "[{\"Id\":\"c1\",\"RestartCount\":0,\"State\":{\"Status\":\"$status\",\"Running\":$up,\"Pid\":$(cat "$S/init"),\"OOMKilled\":false,\"ExitCode\":$code,\"StartedAt\":\"x\"}}]" ;;
        esac ;;
    image) echo sha256:abc ;;
    exec) pid=$(pgrep -P "$(cat "$S/init")" | sed -n 1p); cat "/proc/$pid/smaps" ;;
    stop) kill -TERM "$(cat "$S/init")"; for _ in {1..50}; do kill -0 "$(cat "$S/init")" 2> /dev/null || break; sleep .1; done ;;
    logs) cat "$S/server.out" ;;
    rm) kill -KILL "$(pgrep -P "$(cat "$S/init")")" 2> /dev/null; exit 0 ;;
esac
'''
SMI = r'''#!/usr/bin/env bash
case "$*" in
    *compute-apps*) cat "$STUB_STATE/busy" 2> /dev/null; exit 0 ;;
    *"-q -d"*) printf '    GPU Current Temp : 57 C\n    GPU T.Limit Temp : 33 C\n    GPU Slowdown T.Limit Temp : -2 C\n    GPU Max Operating T.Limit Temp : 0 C\n' ;;
    *-lms*) while :; do for u in GPU-11111111-main GPU-22222222-peer; do echo "$(date '+%Y/%m/%d %H:%M:%S.000'), $u, 4000, 60, 2000, 250.0, 0x0000000000000004, 14000, N/A"; done; sleep 1; done ;;
    *gpu=uuid*) printf 'GPU-11111111-main\nGPU-22222222-peer\n' ;;
    *) echo 0x0 ;;
esac
'''
JOURNAL = r'''#!/usr/bin/env bash
[[ -e $STUB_STATE/no-journal ]] && exit 1
echo "x kernel: hello"
[[ $* == *since* ]] && cat "$STUB_STATE/kernel" 2> /dev/null
exit 0
'''


@unittest.skipUnless(ON_LINUX, "bash, flock, setsid, pgrep and /proc of a Linux host")
class Script(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.dir = Path(self.tmp.name)
        self.stub, self.results = self.dir / "stub", self.dir / "results"
        (self.dir / "bin").mkdir()
        self.stub.mkdir()
        for name, text in (("docker", DOCKER), ("nvidia-smi", SMI), ("journalctl", JOURNAL)):
            path = self.dir / "bin" / name
            path.write_text(text)
            path.chmod(0o755)
        self.env = dict(os.environ, PATH=f"{self.dir / 'bin'}:{os.environ['PATH']}", HOME=str(self.dir), STUB_STATE=str(self.stub),
                        STUB_PYTHON=sys.executable, STUB_SERVER=str(HERE / "stub_server.py"), RLLM_PORT=str(port()),
                        RLLM_RESULTS=str(self.results), RLLM_SOAK_CASES=str(cases(self.dir / "cases")), RLLM_NO_BUILD="1")
        self.log = open(self.dir / "log", "w+")

    def tearDown(self):
        subprocess.run(["pkill", "-KILL", "-f", str(self.dir)], check=False)
        subprocess.run(["pkill", "-KILL", "-f", f"port {self.env['RLLM_PORT']}"], check=False)
        self.log.close()
        self.tmp.cleanup()

    def soak(self, *args):
        return subprocess.Popen(["bash", str(HERE.parent / "long-soak.sh"), *map(str, args)], env=self.env, stdout=self.log,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)

    def said(self):
        return (self.dir / "log").read_text()

    def until(self, what, seconds=40):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if what():
                return
            time.sleep(.2)
        self.fail(f"waited {seconds} s\n{self.said()}")

    def out(self):
        return next(self.results.glob("long-soak.*"))

    def begun(self):
        self.until(lambda: "LONG SOAK START" in self.said())

    def test_the_load_dies_and_the_script_starts_it_again(self):
        p = self.soak("start", MAIN, "--dry", "--hours", 45 / 3600)
        self.begun()
        time.sleep(8)
        load = int((self.out() / "run.pid").read_text())
        os.kill(load, signal.SIGKILL)
        p.wait(120)
        text = self.said()
        self.assertIn("THE LOAD PROCESS DIED (exit code 137)", text)
        self.assertRegex(text, r"RESUMED segment 2 .* the same server process, container c1 pid \d+")
        self.assertEqual(p.returncode, 5, text)
        self.assertIn("NOT EVIDENCE: a dry run", text)
        rules = {r["title"]: r["state"] for r in json.loads((self.out() / "report.json").read_text())["rules"]}
        for title in ("Failed requests", "Same bits", "Server process", "Kernel log", "Temperature", "Second card, prefixes"):
            self.assertEqual(rules[title], "OK", text)
        ran = json.loads((self.out() / "ran.json").read_text())
        self.assertIn("--gpu", ran["flags"])
        self.assertEqual(ran["image_id"], "sha256:abc")

    def test_the_script_dies_and_resume_takes_over(self):
        p = self.soak("start", MAIN, "--dry", "--hours", 60 / 3600)
        self.begun()
        time.sleep(5)
        os.killpg(p.pid, signal.SIGKILL)         # the script and all of its group
        p.wait()
        sampler, load = (int((self.out() / f"{n}.pid").read_text()) for n in ("sampler", "run"))
        os.kill(sampler, 0)
        os.kill(load, 0)                         # both live on, and so does the server
        os.kill(load, signal.SIGKILL)
        time.sleep(1)
        again = self.soak("resume", self.out())
        self.until(lambda: "RESUMED segment 2" in self.said())
        self.assertIn("the sampler is still alive", self.said())
        self.assertIn("the same server process", self.said())
        again.terminate()                        # TERM: stop early, with a verdict
        again.wait(90)
        text = self.said()
        self.assertIn("LONG SOAK END stopped", text)
        self.assertEqual(again.returncode, 5, text)
        self.assertFalse(Path(f"/proc/{sampler}").exists(), "the sampler ended with the run")
        docker = (self.stub / "docker.log").read_text()
        self.assertEqual(len(re.findall(r"^docker run -d ", docker, re.M)), 1, "the server was started once")

    def test_xid_and_an_unreadable_log(self):
        for name, text, words in (("kernel", "x kernel: NVRM: Xid (PCI:0000:01:00): 79\n", "1 Xid lines"),
                                  ("no-journal", "", "the kernel log could not be read")):
            with self.subTest(name):
                shutil.rmtree(self.results, ignore_errors=True)
                self.log.truncate(0)
                (self.stub / name).write_text(text)
                p = self.soak("start", MAIN, "--dry", "--hours", 10 / 3600)
                p.wait(90)
                (self.stub / name).unlink()
                self.assertEqual(p.returncode, 1, self.said())
                self.assertIn(words, self.said())

    def test_the_server_is_killed(self):
        p = self.soak("start", MAIN, "--dry", "--hours", 200 / 3600)
        self.begun()
        time.sleep(3)
        (self.stub / "control.json").write_text('{"die": true}')
        p.wait(120)
        self.assertEqual(p.returncode, 1, self.said())
        self.assertIn("MISSED the server was gone before the end", self.said())
        self.assertIn("the server ended with 9", self.said())

    def test_a_busy_card_is_left_alone(self):
        (self.stub / "busy").write_text(f"{MAIN}, 77, vllm\n")
        p = self.soak("start", MAIN)
        self.assertEqual(p.wait(20), 1)
        self.assertIn("nothing was started", self.said())
        self.assertNotIn("run -d", (self.stub / "docker.log").read_text() if (self.stub / "docker.log").exists() else "")


if __name__ == "__main__":
    unittest.main()
