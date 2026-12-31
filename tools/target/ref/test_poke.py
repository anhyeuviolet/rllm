"""poke.py, the client of x-rllm-poke: every check misses on its own
fault and on nothing else, on cases built here; the list of cases and its budget of revive tries;
the prompts of a dry run. Without a server.

    python3 -B tools/target/ref/test_poke.py
"""
import copy
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import front_metrics as fm  # noqa: E402
import poke  # noqa: E402

E = 'engine="0",model_name="qwen4-35b-a3b"'
NAMES = {"prompts": "rllm:front_prompts_total", "tokens": "rllm:front_tokens_total",
         "seeded": "rllm:front_seeded_tokens_total", "fell_back": "rllm:front_fell_back_total",
         "waits": "rllm:front_waits_total", "wait_s": "rllm:front_wait_seconds_total",
         "deaths": "rllm:front_deaths_total", "hangs": "rllm:front_hangs_total",
         "tries": "rllm:front_revive_tries_total", "revives": "rllm:front_revives_total",
         "cancelled": "rllm:requests_cancelled_total", "failed": "rllm:requests_failed_total",
         "hits": "rllm:prefix_cache_hits_total", "band": "rllm:front_kv_pages_used", "kv": "rllm:kv_pages_used",
         "running": "vllm:num_requests_running", "waiting": "vllm:num_requests_waiting"}
LONG = 7163
SEEDED = 2 * poke.BLOCK + 6147
P = dict(dry=False, deadline_ms=1000, warm_up_s=poke.WARM_UP_S, revive_s=90, hang_ms=50000, hang_detect_ms=10000)
BASE = dict(prompts=10, tokens=50000, waits=40, wait_s=1.5, why_short=5, why_off=3, band=24)


def text(c, state="live"):
    lines = [f"{NAMES[k]}{{{E}}} {c.get(k, 0)}" for k in NAMES]
    lines += [f'{fm.PASSED}{{{E},why="{w}"}} {c.get("why_" + w, 0)}' for w in fm.REASONS]
    lines += [f'{fm.STATE}{{{E},state="{s}"}} {int(s == state)}' for s in fm.STATES]
    lines.append(f"rllm:front_up{{{E}}} {int(state == 'live')}")
    return "\n".join(lines) + "\n"


def plus(c, **more):
    out = dict(c)
    for k, v in more.items():
        out[k] = out.get(k, 0) + v
    return out


def answer(text_="Mật mã là 4729-XANH.", t0=0., t1=1., error=None, status=200):
    pieces = list(text_)
    return dict(status=status, text=text_, pieces=pieces, times=[], error=error, t0=t0, t1=t1,
                tokens=len(pieces), done=True)


REF = answer()


def busy(t0=-1., t1=70., every=.05, cut=None):
    """The other session: one request whose tokens come every `every` s, with a hole at `cut`."""
    times, t = [], t0
    while t <= t1:
        times.append(t)
        t += every
        if cut and cut[0] <= t < cut[0] + cut[1]:
            t = cut[0] + cut[1]
    return dict(streams=[times], opened=1, closed=1, errors=[])


def record(case, run="alone"):
    """A case that holds every check, as run_case would have seen it."""
    b = BASE
    other = dict(why_short=1, cancelled=1) if run == "busy" else {}
    rec = dict(case=case, run=run, value=case, kill_at=2, ref=REF, count=len(REF["pieces"]), step=.1,
               busy=busy() if run == "busy" else None,
               kv_zero_s=None, t_died=None, t_live=None, t_from=None, limit_s=None, opened=0, quiet=[True] * 3,
               answer=answer(), next=dict(answer=answer(), ref=REF), next_tokens=LONG)
    rec["from"] = ""
    n_busy = 1 if run == "busy" else 0
    if case.startswith("cancel"):
        cancelled = answer("", error=poke.CANCELLED)
        if case == "cancel:seed":
            rec["seeds_left"] = [23]
            b = plus(b, hits=1)
            poked = plus(plus(b, prompts=1, fell_back=1, cancelled=1, hits=1), **other)
            after_next = plus(poked, prompts=1, hits=1, seeded=2 * poke.BLOCK, tokens=SEEDED - 2 * poke.BLOCK)
            rec["next_tokens"] = SEEDED
        else:
            n = int(case.split(":")[1])
            poked = plus(plus(b, prompts=1, waits=n, tokens=n * poke.BLOCK, cancelled=1, band=-24), **other)
            after_next = plus(poked, prompts=1, tokens=LONG, waits=4, band=24)
        rec.update(answer=cancelled, kv_zero_s=.05, seen=[[0., "live", 1, 0, "live"]], opened=2 + n_busy)
        after = poked
    else:
        tries = 2 if case.startswith("revive-") else 1
        poked = plus(b, prompts=1, fell_back=1, deaths=1, hangs=int(case == "hang"), tries=tries, revives=1,
                     waits=2, tokens=2 * poke.BLOCK, **other)
        arm = int(case.startswith("revive-"))
        if arm:
            poked = plus(poked, why_short=1)
        gap = case == "kill" and run == "alone"
        after = plus(poked, why_reviving=1) if gap else poked
        after_next = plus(after, prompts=1, tokens=LONG, waits=4)
        rec["opened"] = 2 + n_busy + arm + int(gap)
        if case == "hang":
            # Watch keeps a sample on a change only.
            rec["seen"] = [[0., "live", 1, 0, "live"], [1., "dead", 0, 0, "dead"], [11.1, "hung", 0, 0, "hung"],
                           [50.1, "reviving", 0, 1, "reviving"], [53., "live", 1, 1, "live"]]
            rec.update(t_died=1., t_from=50., limit_s=60., t_live=53.)
            rec["from"] = "the end of the hang"
        else:
            seen = [[0., "live", 1, 0, "live"], [2., "dead", 0, 0, "dead"], [32., "reviving", 0, 1, "reviving"]]
            if case == "revive-warm-up-fails":
                seen += [[36., "dead", 0, 1, "dead"], [62., "reviving", 0, 2, "reviving"]]
            elif case == "revive-load-fails":
                seen = [[0., "live", 1, 0, "live"], [2., "dead", 0, 0, "dead"], [32., "dead", 0, 1, "dead"],
                        [62., "reviving", 0, 2, "reviving"]]
            seen.append([seen[-1][0] + 8, "live", 1, tries, "live"])
            rec["seen"] = seen
            rec.update(t_died=2., t_from=2., t_live=seen[-1][0], limit_s=90. + 30 * arm)
            rec["from"] = "the death"
        if gap:
            rec["gap_prompt"] = dict(before=text(poked, "reviving"), after=text(after), answer=answer())
    rec.update(before=text(b), after=text(after), after_next=text(after_next))
    return rec


def checks(rec, p=P):
    return {c for crit, c, _ in poke.judge(rec, p) if crit != "DRY"}


def counts_of(rec, which):
    """The counters of one exposition of `rec`, by short name, to change and put back."""
    parsed = fm.parse(rec[which])
    out = {k: parsed.get((name, ()), 0) for k, name in NAMES.items()}
    out.update({f"why_{w}": parsed.get((fm.PASSED, (("why", w),)), 0) for w in fm.REASONS})
    return out


def changed(rec, which, **more):
    """`rec` with counters of `which` changed; a change of "after" also holds in "after_next", so
    that no counter falls between them."""
    rec = copy.deepcopy(rec)
    for name in (which, "after_next") if which == "after" else (which,):
        rec[name] = text(plus(counts_of(rec, name), **more))
    return rec


ALL = [(c, r) for c in poke.CASES for r in poke.RUNS if not (c.startswith("revive-") and r == "busy")]


class Holds(unittest.TestCase):
    def test_every_case_that_went_right_holds_every_check(self):
        for case, run in ALL:
            with self.subTest(case=case, run=run):
                self.assertEqual(poke.judge(record(case, run), P), [])


class EachCheckMissesOnItsFault(unittest.TestCase):
    def test_e7_busy_windows(self):
        self.assertEqual(poke.longest_gap(dict(streams=[[8, 9], [21, 22]]), 10, 20), (0., False))
        rec = record("cancel:2", "busy")
        rec["answer"]["t1"] = 4
        rec["busy"]["streams"] = [[-1, 0, 1], [2.25, 3, 4]]
        self.assertEqual(checks(rec), {"busy"})
        self.assertIn("not measured: streams", poke.judge(rec, P)[0][2])
        rec["busy"]["streams"][1][0] = 2.1
        self.assertEqual(checks(rec), set())
        rec = record("kill", "busy")
        # Live again at 40. Even a short break at 38 loses the measurement.
        for split, want in ((38, {"gap-revive"}), (34, set())):
            rec["busy"]["streams"] = [list(range(-1, split + 1)), list(range(split + 1, 42))]
            self.assertEqual(checks(rec), want)
        rec.update(t_died=37, busy=dict(rec["busy"], streams=[list(range(-1, 37)), [37, 38, 39, 40]]))
        self.assertEqual(checks(rec), set())

    def test_e7_exact_chunks(self):
        for case in ("kill", "cancel:1", "cancel:2", "cancel:3"):
            for change in (-2048, 2048):
                with self.subTest(case=case, change=change):
                    self.assertEqual(checks(changed(record(case, "busy"), "after", tokens=change)), {"tokens"})
        self.assertEqual(checks(changed(record("cancel:2"), "after", waits=1)), {"waits"})
        rec = changed(record("kill"), "after", why_reviving=-1, prompts=1, tokens=LONG)
        rec["gap_prompt"]["after"] = rec["after"]
        self.assertEqual(checks(rec), set())
        rec["kill_at"] = 3
        self.assertEqual(checks(rec), {"tokens"})

    def test_gap_counts_only_while_reviving_or_after_the_front_is_live(self):
        rec = record("kill")
        g = rec["gap_prompt"]
        before = counts_of(g, "before")
        for state, change in (("live", dict(why_dead=1)), ("dead", dict(why_reviving=1)),
                              ("reviving", dict(prompts=1, tokens=LONG)),
                              ("live", dict(prompts=1)), ("live", dict(why_short=1, why_reviving=1))):
            with self.subTest(state=state, change=change):
                g["after"] = text(plus(before, **change), state)
                self.assertEqual(checks(rec), {"gap-prompt"})
        # The new front may be attached by the time the engine opens the prompt.
        g["after"] = text(plus(before, prompts=1, tokens=LONG))
        self.assertEqual(checks(rec), set())
        g["before"] = text(before, "live")
        self.assertEqual(checks(rec), {"gap-prompt"})
        del rec["gap_prompt"]
        self.assertEqual(checks(rec), {"gap-prompt"})

    def test_complete_answers_even_when_only_the_first_piece_is_compared(self):
        for change in (dict(status=503), dict(error="failed"), dict(done=False), dict(tokens=None),
                       dict(pieces=REF["pieces"][:1]),
                       dict(tokens=1, pieces=REF["pieces"][:1], text=REF["pieces"][0])):
            for run in poke.RUNS:
                with self.subTest(change=change, run=run):
                    rec = record("kill", run)
                    rec["answer"].update(change)
                    self.assertIn("answer", checks(rec))
            with self.subTest(change=change):
                rec = record("kill")
                rec["gap_prompt"]["answer"].update(change)
                rec["next"]["answer"].update(change)
                self.assertEqual(checks(rec), {"gap-prompt", "next-revived"})
                rec = record("hang", "busy")
                rec["ref"] = dict(REF, **change)
                self.assertIn("answer", checks(rec))

    def test_stream_counts_tokens_from_usage_and_waits_for_done(self):
        events = [b'data: {"choices":[{"text":"a"}]}\n', b'data: {"choices":[{"text":"b"}]}\n',
                  b'data: {"choices":[{"text":""}]}\n',
                  b'data: {"choices":[],"usage":{"completion_tokens":3}}\n', b'data: [DONE]\n']
        with patch("urllib.request.urlopen") as opened:
            response = opened.return_value.__enter__.return_value
            response.status = 200
            for rows, expected in ((events, True), (events[:-1], False), (events[:2] + events[-1:], False),
                                   (events[:3] + events[-1:], False), (events[:1] + events[-2:], False)):
                response.__iter__.return_value = rows
                got = poke.stream("http://localhost", [1], 3, {})
                self.assertTrue(json.loads(opened.call_args.args[0].data).get("stream_options", {}).get("include_usage"))
                self.assertEqual(poke.complete(got, 3), expected)

    def test_the_other_session_cannot_hide_a_broken_stream(self):
        rec = record("kill", "busy")
        rec["busy"]["errors"] = ["truncated"]
        self.assertEqual(checks(rec), {"busy"})
        with patch("urllib.request.urlopen") as opened:
            response = opened.return_value.__enter__.return_value
            response.status = 200
            response.__iter__.return_value = [b'data: {"choices":[{"text":"a"}]}\n']
            other = poke.Busy("http://localhost", [1], 2)
            other.start()
            other.join(1)
            self.assertTrue(other.stop()["errors"])

    def test_missing_metrics_are_not_zero(self):
        for case, when, name in (("cancel:1", "after_next", NAMES["failed"]),
                                 ("cancel:1", "after", NAMES["deaths"]),
                                 ("kill", "before", NAMES["cancelled"]),
                                 ("kill", "after", NAMES["hangs"]),
                                 ("kill", "after_next", 'why="dead"'),
                                 ("kill", "after", NAMES["wait_s"])):
            with self.subTest(name=name):
                rec = record(case)
                rec[when] = "\n".join(line for line in rec[when].splitlines() if name not in line)
                missed = poke.judge(rec, P)
                self.assertIn("not in /metrics", str(missed))
        with self.assertRaisesRegex(ValueError, "not in /metrics"):
            poke.value({}, poke.BAND_PAGES)
        with patch.object(poke, "get", return_value=""):
            with self.assertRaisesRegex(ValueError, "not in /metrics"):
                poke.quiet("url", limit=0)

    def test_a_server_from_before_a_reason_was_added_has_none_of_it(self):
        for case in ("cancel:1", "kill"):
            rec = record(case)
            for when in ("before", "after", "after_next"):
                rec[when] = "\n".join(line for line in rec[when].splitlines() if 'why="between"' not in line)
            self.assertEqual(poke.judge(rec, P), [])
        self.assertEqual(poke.value(fm.parse(rec["after"]), fm.PASSED, "between"), 0)

    def test_missing_metrics_during_the_cancel_are_reported(self):
        sample = record("cancel:1")
        snaps = [(sample[k], True) for k in ("before", "after", "after_next")]
        data = dict(long=[1] * LONG, count=sample["count"], kill_at=2)
        with patch.object(poke, "Watch") as watch, patch.object(poke, "quiet", side_effect=snaps), \
                patch.object(poke, "stream", side_effect=[sample["answer"], REF]), \
                patch.object(poke, "get", return_value=text(BASE).replace(poke.BAND_PAGES, "missing")):
            watch.return_value.stop.return_value = sample["seen"]
            watch.return_value.missing = None
            rec = poke.run_case("url", data, "cancel:1", "alone", {"long": REF}, .1, P)
        self.assertIsNone(rec["kv_zero_s"])
        self.assertEqual(poke.judge(rec, P), [("fault", "metrics", f"{poke.BAND_PAGES} not in /metrics")])

    def test_the_answer(self):
        rec = record("kill")
        rec["answer"] = answer("Mật mã là 4729-XANH,")
        self.assertEqual(checks(rec), {"answer"})
        # Busy: only the first token is held; a later one may round otherwise beside another row.
        rec = record("kill", "busy")
        rec["answer"] = answer("Mật mã là 4729-XANH,")
        self.assertEqual(checks(rec), set())
        rec["answer"] = answer("Nật mã là 4729-XANH.")
        self.assertEqual(checks(rec), {"answer"})
        # Alone, the pieces too: the same text in other pieces is another stream.
        rec = record("hang")
        rec["answer"] = dict(answer(), pieces=["Mật mã", " là 4729-XANH."])
        self.assertEqual(checks(rec), {"answer"})

    def test_a_cancel_says_why_and_brings_no_other_text(self):
        rec = record("cancel:2")
        rec["answer"] = answer("")
        self.assertEqual(checks(rec), {"cancel-said"})
        rec = record("cancel:2")
        rec["answer"] = answer("Mật mã là 5", error=poke.CANCELLED)
        self.assertEqual(checks(rec), {"answer"})

    def test_a_counter_that_falls(self):
        rec = changed(record("cancel:1"), "after_next", wait_s=-1)
        self.assertEqual(checks(rec), {"fell"})
        rec = record("kill")
        rec["seen"][2][3] = 1
        rec["seen"][3][3] = 0
        self.assertIn("fell", checks(rec))

    def test_a_request_that_failed(self):
        self.assertEqual(checks(changed(record("kill", "busy"), "after_next", failed=1)), {"failed"})

    def test_the_equality_only_when_quiet(self):
        rec = changed(record("cancel:3", "busy"), "after", why_short=1)
        self.assertEqual(checks(rec), {"equality"})
        rec["quiet"] = [True, False, True]
        self.assertEqual(checks(rec), {"quiet"})

    def test_the_cancels_counted(self):
        self.assertEqual(checks(changed(record("cancel:1", "busy"), "after", cancelled=-1)), {"cancelled"})
        self.assertEqual(checks(changed(record("kill"), "after", cancelled=1)), {"cancelled"})

    def test_the_gap_of_the_other_session(self):
        rec = record("cancel:2", "busy")
        rec["busy"] = busy(cut=(.4, 1.3))
        self.assertEqual(checks(rec), {"gap"})
        dry = poke.judge(rec, dict(P, dry=True))
        self.assertEqual([(c, k) for c, k, _ in dry], [("DRY", "gap")])
        rec = record("cancel:2", "busy")
        rec["busy"] = busy(t0=.5)
        self.assertEqual(checks(rec), {"busy"})

    def test_the_gap_while_the_front_comes_back(self):
        rec = record("kill", "busy")
        # W and two steps of 100 ms allow a gap of 1.49 s.
        rec["busy"] = busy(cut=(20., 1.4))
        self.assertEqual(checks(rec), set())
        rec["busy"] = busy(cut=(20., 1.5))
        self.assertEqual(checks(rec), {"gap-revive"})
        rec["busy"] = busy(cut=(20., 30.5))
        self.assertEqual(checks(rec), {"gap-revive"})
        rec["busy"] = busy(t1=30.)
        self.assertEqual(checks(rec), {"gap-revive"})

    def test_the_states_of_a_revival(self):
        rec = record("kill", "busy")
        del rec["seen"][2]
        self.assertEqual(checks(rec), {"states"})
        rec = record("revive-warm-up-fails")
        del rec["seen"][3]
        self.assertEqual(checks(rec), {"states"})

    def test_a_hang_must_say_dead_then_hung(self):
        rec = record("hang")
        del rec["seen"][2]
        self.assertEqual(checks(rec), {"states", "hung-no-try"})
        rec = record("hang")
        del rec["seen"][1]
        self.assertEqual(checks(rec), {"states"})

    def test_a_kill_must_never_say_hung(self):
        rec = record("kill")
        rec["seen"].insert(2, [12., "hung", 0, 0, "hung"])
        self.assertEqual(checks(rec), {"states"})

    def test_live_again_in_time(self):
        rec = record("kill")
        rec["t_live"] = rec["t_from"] + 90.5
        self.assertEqual(checks(rec), {"in-time"})
        rec["t_live"] = None
        self.assertEqual(checks(rec), {"in-time"})

    def test_front_up_and_health_say_the_state(self):
        rec = record("kill")
        rec["seen"][1][2] = 1
        self.assertEqual(checks(rec), {"up"})
        rec = record("kill")
        rec["seen"][2][4] = "dead"
        self.assertEqual(checks(rec), {"health"})

    def test_the_counts_of_a_revival(self):
        self.assertEqual(checks(changed(record("kill"), "after", tries=1)), {"revive-counts"})
        rec = changed(record("hang", "busy"), "after", hangs=-1)
        self.assertEqual(checks(rec), {"revive-counts"})

    def test_no_try_while_hung(self):
        rec = record("hang")
        rec["seen"][2][3] = 1
        self.assertEqual(checks(rec), {"hung-no-try"})
        rec = record("hang")
        rec["seen"].insert(3, [31., "hung", 0, 1, "hung"])
        self.assertEqual(checks(rec), {"hung-no-try"})
        # Hung for less than the 30 s to the first try: "no try while hung" tried nothing.
        rec = record("hang")
        rec["seen"][2][0] = 40.
        self.assertEqual(checks(rec), {"hung-no-try"})

    def test_the_prompt_of_the_gap(self):
        rec = record("kill")
        rec["gap_prompt"]["after"] = text(plus(counts_of(rec, "after"), why_reviving=-1, why_short=1))
        self.assertEqual(checks(rec), {"gap-prompt"})
        rec = record("kill")
        rec["gap_prompt"]["answer"] = answer("khác")
        self.assertEqual(checks(rec), {"gap-prompt"})
        rec = record("kill")
        rec["gap_prompt"] = dict(answer=None)
        self.assertEqual(checks(rec), {"gap-prompt"})

    def test_the_next_prompt_through_the_pipe_bit_for_bit(self):
        rec = changed(record("cancel:1"), "after_next", prompts=-1, why_short=1)
        self.assertEqual(checks(rec), {"next"})
        rec = record("kill")
        rec["next"]["answer"] = answer("Mật mã là 4729-XANH!")
        self.assertEqual(checks(rec), {"next-revived"})
        self.assertEqual(checks(changed(record("hang"), "after_next", tokens=-1)), {"next-revived"})

    def test_the_band_gives_its_pages_back_after_a_cancel(self):
        rec = record("cancel:3")
        rec["kv_zero_s"] = None
        self.assertEqual(checks(rec), {"kv"})

    def test_a_cancel_after_n_chunks_read_them(self):
        self.assertEqual(checks(changed(record("cancel:3", "busy"), "after", waits=-1)), {"waits"})

    def test_a_cancel_leaves_the_front_live(self):
        rec = record("cancel:2")
        rec["seen"].append([1., "dead", 0, 0, "dead"])
        self.assertEqual(checks(rec), {"live"})

    def test_cancel_seed_needs_a_hit_and_seeds_the_next(self):
        self.assertEqual(checks(changed(record("cancel:seed"), "after", hits=-1)), {"hit"})
        rec = changed(record("cancel:seed", "busy"), "after_next", seeded=-2048, tokens=2048)
        self.assertEqual(checks(rec), {"next"})

    def test_the_request_that_sets_a_fault_of_the_revival(self):
        rec = record("revive-load-fails")
        rec["arm_error"] = "400"
        self.assertEqual(checks(rec), {"arm"})

    def test_the_criterion_of_each_check(self):
        rec = record("kill", "busy")
        del rec["seen"][2]
        rec["answer"] = answer("Nật")
        crits = {(c, k) for c, k, _ in poke.judge(rec, P)}
        self.assertEqual(crits, {("revival", "states"), ("fault", "answer")})


class Cases(unittest.TestCase):
    def test_a_list_of_cases(self):
        self.assertEqual(poke.parse_cases("kill/busy, hang ,cancel:seed/busy"),
                         [("kill", "busy"), ("hang", "alone"), ("cancel:seed", "busy")])
        for bad in ("kill/both", "die", "revive-load-fails/busy", "kill,kill/alone", ""):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                poke.parse_cases(bad)

    def test_one_process_has_three_tries_an_hour(self):
        poke.parse_cases("kill/busy,kill/alone,hang/busy," + ",".join(f"cancel:{n}/{r}" for n in (1, 2, 3)
                                                                     for r in poke.RUNS))
        poke.parse_cases("hang/alone,revive-load-fails")
        for bad in ("kill/busy,kill/alone,hang/busy,hang/alone", "revive-load-fails,revive-warm-up-fails"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                poke.parse_cases(bad)

    def test_a_hang_has_to_outlast_the_first_try(self):
        with tempfile.TemporaryDirectory() as d:
            prompts = Path(d, "p.json")
            with patch.dict(os.environ, {"RLLM_SIZE": "dry"}):
                poke.build_prompts(prompts, synthetic=True)
                args = poke.main.__globals__["argparse"].Namespace(
                    prompts=str(prompts), cases="hang", hang_ms=40000, hang_detect_ms=10000, deadline_ms=1000,
                    warm_up_s=poke.WARM_UP_S, revive_s=90, url="http://127.0.0.1:1", log="none", out=None)
                with self.assertRaises(ValueError):
                    poke.run(args)
                args.hang_ms = 45500  # 1 s to die, then 10 s to hang, 30 s hung and 5 s to spare.
                with patch.object(poke, "get", return_value=text(BASE, "off")):
                    with self.assertRaisesRegex(ValueError, "--hang-ms"):
                        poke.run(args)

    def test_the_warm_up_deadline_of_run(self):
        with patch.object(poke, "run", return_value=0) as run:
            poke.main(["run", "url", "prompts", "--cases", "hang", "--log", "server.log"])
            self.assertEqual(run.call_args.args[0].warm_up_s, 1.29)

    def test_dry_prompts_refused_by_a_real_run_and_back(self):
        with tempfile.TemporaryDirectory() as d:
            prompts = Path(d, "p.json")
            with patch.dict(os.environ, {"RLLM_SIZE": "dry"}):
                poke.build_prompts(prompts, synthetic=True)
            with patch.dict(os.environ, {"RLLM_SIZE": ""}):
                self.assertEqual(poke.main(["run", "http://127.0.0.1:1", str(prompts), "--cases", "kill",
                                            "--log", "none"]), 2)


class Prompts(unittest.TestCase):
    def test_the_small_prompts_keep_the_faults_meaningful(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"RLLM_SIZE": "dry"}):
            data = poke.build_prompts(Path(d, "p.json"), synthetic=True)
        self.assertTrue(data["dry"])
        self.assertEqual(len(data["long"]), 7163)
        # kill at chunk 2 and cancel after 3 chunks both fall before the last of 4 chunks.
        self.assertEqual((data["chunks"], data["kill_at"]), (4, 2))
        self.assertGreater(data["chunks"], 3)
        for run in poke.RUNS:
            for what in ("later", "next"):
                p = data["seed"][run][what]
                self.assertEqual(p[:2 * poke.BLOCK], data["long"][:2 * poke.BLOCK])
                rest = len(p) - 2 * poke.BLOCK
                self.assertGreater(rest, 2 * poke.BLOCK)
                self.assertGreaterEqual(-(-rest // poke.BLOCK), poke.SEED_MIN_CHUNKS)
        tails = [tuple(data["seed"][r][w][2 * poke.BLOCK:2 * poke.BLOCK + poke.BLOCK]) for r in poke.RUNS
                 for w in ("later", "next")]
        self.assertEqual(len(set(tails)), 4, "each prompt of cancel:seed finds only the two blocks of the long one")

    def test_the_full_size(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"RLLM_SIZE": ""}):
            data = poke.build_prompts(Path(d, "p.json"), synthetic=True)
        self.assertEqual((len(data["long"]), data["chunks"], data["kill_at"], data["count"]), (87893, 43, 21, 256))


class Store:
    """The block chains and snapshots of token ID prompts, with room for them all."""

    def __init__(self):
        self.blocks = set()
        self.snapshots = set()
        self.requests = []

    def open(self, prompt, cancel):
        # find leaves at least one token to read. A block alone is not a hit.
        chain = [tuple(prompt[:n]) for n in range(poke.BLOCK, len(prompt), poke.BLOCK)]
        common = max((len(k) for k in chain if k in self.blocks), default=0)
        hit = max((len(k) for k in chain if k in self.snapshots), default=0)
        self.requests.append((len(prompt), hit))
        if chain and not cancel:
            # snapshot_marks with shared=None. The cancel ends in the seed, before any save.
            self.blocks.update(chain)
            for mark in (common, len(chain[-1])):
                if mark > hit:
                    self.snapshots.add(tuple(prompt[:mark]))
        return hit


class Prime(unittest.TestCase):
    def try_cases(self, runs, fault=None, lines=None):
        store = Store()
        counters = {}

        def stream(url, prompt, count, headers):
            nonlocal counters
            case = headers.get(poke.POKE)
            if case == "nonsense":
                return answer(status=400)
            reply = answer("a" * count)
            hit = 0
            if headers.get(poke.PREFIX_HEADER) != "off":
                hit = store.open(prompt, case == "cancel:seed")
                counters["hits"] = counters.get("hits", 0) + int(hit > 0)
                if len(store.requests) == 1 and fault == "incomplete":
                    reply["done"] = False
            if headers.get(poke.speed.FRONT_HEADER) == "off":
                counters = plus(counters, why_off=1)
            elif case:
                if case == "cancel:seed" and lines is not None:
                    with log.open("a") as f:
                        f.write("2026-12-20T12:00:00Z front poke: the seed was left after 0 ms\n" * next(lines))
                counters = plus(counters, prompts=1, cancelled=1, waits=1,
                                tokens=poke.BLOCK if case == "cancel:1" else 0)
                return answer("", error=poke.CANCELLED)
            else:
                counters = plus(counters, prompts=1, tokens=len(prompt) - hit, seeded=hit)
            return reply

        def quiet(url):
            # Only the quiet sample reports what was kept.
            metrics = text(counters)
            if fault != "missing":
                blocks = 0 if fault == "no blocks" else len(store.blocks)
                metrics += f"rllm:prefix_cache_blocks{{{E}}} {blocks}\n"
            snapshots = 0 if fault == "no snapshot" else len(store.snapshots)
            metrics += f"rllm:prefix_cache_snapshots{{{E}}} {snapshots}\n"
            return metrics, fault != "not quiet" or bool(counters.get("why_short"))

        def stop_busy():
            nonlocal counters
            counters = plus(counters, why_short=1, cancelled=1)
            return busy()

        cases = "cancel:1/alone," + ",".join(f"cancel:seed/{r}" for r in runs)
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, RLLM_SIZE="dry"), redirect_stdout(out), \
                patch.object(poke, "stream", stream), patch.object(poke, "quiet", quiet), \
                patch.object(poke, "get", lambda url, path: text(counters)), \
                patch.object(poke, "Busy") as other, patch.object(poke, "Watch") as watch:
            other.return_value.stop.side_effect = stop_busy
            watch.return_value.missing = None
            watch.return_value.stop.return_value = [[0., "live", 1, 0, "live"]]
            prompts = Path(d, "p.json")
            poke.build_prompts(prompts, synthetic=True)
            log = Path(d, "server.log")
            if lines is not None:
                log.write_text("front poke: the seed was left after 40 ms\n")
            rc = poke.main(["run", "url", str(prompts), "--cases", cases,
                            "--log", str(log) if lines is not None else "none"])
        return rc, out.getvalue(), store.requests

    def test_e7_one_new_seed_line_per_case(self):
        rc, out, _ = self.try_cases(poke.RUNS, lines=iter([1, 0]))
        self.assertEqual(rc, 1, out)
        self.assertIn("cancel:seed/alone: [seed] the seed had not begun: not measured", out)
        rc, out, _ = self.try_cases(poke.RUNS, lines=iter([2, 1]))
        self.assertEqual(rc, 1, out)
        self.assertIn("cancel:seed/busy: [seed] expected one seed left, saw 2", out)
        self.assertEqual(self.try_cases(poke.RUNS, lines=iter([1, 1]))[0], 0)
        self.assertIn("NOT JUDGED cancel:seed/busy", self.try_cases(poke.RUNS)[1])

    def test_e8_wait_for_each_seed_line_before_the_next_case(self):
        # One old line. The first new line takes two polls, the second takes one.
        with patch.object(poke.time, "sleep") as sleep:
            def delayed(log):
                return [[40], [40], [40, 23], [40, 23, 12]][sleep.call_count]

            with patch.object(poke, "seeds_left", delayed):
                rc, out, _ = self.try_cases(poke.RUNS, lines=iter([0, 0]))
        self.assertEqual(rc, 0, out)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [.1] * 3)

    def test_each_run_hits_first_and_after_the_other_run(self):
        # A completed next prompt can save the common boundary and hide a bad prime.
        for runs in (poke.RUNS, poke.RUNS[::-1]):
            with self.subTest(runs=runs):
                rc, output, requests = self.try_cases(runs)
                self.assertEqual(rc, 0, output)
                self.assertEqual(requests, [(2 * poke.BLOCK + 1, 0)] + [(SEEDED, 2 * poke.BLOCK)] * 4)
                self.assertIn("POKE TOTAL 15 requests opened, 15 counted", output)

    def test_a_bad_prime_is_reported_once_and_only_the_seed_cases_are_left_out(self):
        for fault in ("incomplete", "not quiet", "missing", "no blocks", "no snapshot"):
            with self.subTest(fault=fault):
                rc, output, requests = self.try_cases(poke.RUNS, fault)
                self.assertEqual(rc, 1, output)
                self.assertIn("MISSED fault seed not primed", output)
                self.assertIn("POKE MISSED 1", output)
                self.assertEqual(requests, [(2 * poke.BLOCK + 1, 0)])
                self.assertIn("POKE TOTAL 10 requests opened, 10 counted", output)


class Helpers(unittest.TestCase):
    def test_the_longest_gap_inside_a_window(self):
        b = dict(streams=[[0., 1., 1.5, 4., 4.1], [5., 5.2]], opened=2, closed=1, errors=[])
        self.assertEqual(poke.longest_gap(b, 1.2, 3.), (2.5, True))
        # Across two requests the gap is not one of a session.
        gap, covered = poke.longest_gap(b, 4.2, 5.1)
        self.assertAlmostEqual(gap, .2)
        self.assertTrue(covered)
        self.assertEqual(poke.longest_gap(b, -1., 2.)[1], False)

    def test_w_from_the_log(self):
        with tempfile.TemporaryDirectory() as d:
            log = Path(d, "server.log")
            log.write_text("ready on x\nfront: the band that came back warmed up in 1.25 s\n"
                           "2026-12-20T05:00:00.1Z front: the band that came back warmed up in 0.75 s\n"
                           "front: the band that came back did not warm up: x\n")
            self.assertEqual(poke.warmed_up(log), ([1.25, 0.75], 1))
            self.assertEqual(poke.warmed_up(Path(d, "none")), (None, 0))


if __name__ == "__main__":
    unittest.main()
