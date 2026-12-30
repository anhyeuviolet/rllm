"""The soak with pictures: pictures.py, `soak.py run --pictures` against a stand-in server that
answers from the pixels it is sent, and the rules of the report: rule 5 with the encoder on the second card, rule 6 with
pictures, rule 8 beside them, rule 11; host-limit, encoder and short of soak.py. No card, no docker:

    python3 -B tools/target/ref/test_soak_pictures.py

The numbers of the limits are written here and not read from soak.py: one that is loosened there fails its test.
"""
import argparse
import contextlib
import http.server
import io
import json
import math
import re
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import store_memory
import pictures
import soak
import stub_pictures
import test_soak
from test_soak import LENGTH, LOADED, T0, store_bytes

ROOT = Path(__file__).resolve().parents[3]
FRONT = ("front select: state=live chosen=GPU-peer\nfront budget: the second card is expected to take 11958 MiB at its peak for "
         "the band of layers 0..10, of 15841 MiB less 2700 MiB reserved (total=12538871808)\n")
# As the server says it (Plan::line of crates/rllm-server/src/vision/setup.rs).
ENCODER = ("images: read by an encoder on the second card (card 1) while its front is up: it takes 1674 MiB (852 MiB of weights, "
           "822 MiB of work), 1026 MiB of the 2700 MiB of --front-reserve-mib are left\n")
TOOK = "images: the encoder took 1570 MiB of card 1 (852 MiB of weights, 718 MiB of work)\n"


class Shown(test_soak.Soak):
    """The clean run of test_soak.py with pictures beside the text: a turn every 20 s, every kind of them, and the second card
    at the peak that was measured on the reference machine."""

    def __init__(self, every=20, prelude=True):
        super().__init__()
        self.info["pictures"] = True
        self.turn = 0
        self.log = FRONT + ENCODER + TOOK
        if prelude:
            for k, kind in enumerate(pictures.KINDS):
                self.add_turn(T0 + 1 + 4 * k, *kind, prelude=True)
        for k in range(int((LENGTH - 200) // every)):
            self.add_turn(T0 + 65 + every * k, *pictures.turn_kind(k))
        for m in self.metrics:
            done = [r for r in self.requests if r["stream"] == "picture" and r["t_end"] <= m["t"]]
            m["values"]["images"] = dict(up=1, loads=1, failures=0, encoded=sum(r["ask"] != "again" for r in done),
                                         hits=sum(r["ask"] == "again" for r in done))
            m["values"]["requests_cancelled_total"] = sum(
                1 for r in self.requests if r["cancelled"] and r["t_end"] <= m["t"])

    def peer_at(self, t):
        return 13_528

    def add_turn(self, t, size, api, side, prelude=False):
        """Three requests of a second each, unless the bit watch holds the load then."""
        if any(a <= t + 4 and t <= b for a, b in self.windows):
            return
        self.turn += 1
        tokens = pictures.tokens_of(*pictures.SIZES[size])
        colours = ["red", "blue"]
        for i, ask in enumerate(pictures.ASKS):
            asked = side if ask != "again" else {"left": "right", "right": "left"}[side]
            if ask == "other":
                colours = colours[::-1]
            want = colours[pictures.SIDES.index(asked)]
            self.n += 1
            self.stamps[self.n] = []
            self.requests.append(dict(
                id=self.n, stream="picture", kind=f"{size}-{api}-{ask}", t=t + i, prompt=tokens + 26, max_tokens=24, seed=None,
                front=None, prefix=None, status=200, error=None, reported=tokens + 26,
                cached=tokens // 2048 * 2048 if ask == "again" else 0, tokens=2, events=0, done=True, ttft=None, t_first=None,
                t_last=None, t_end=t + i + .9, cancel=None, cancelled=False, cut_at=None, cut_phase=None, answer="a", pieces=None,
                turn=self.turn, size=size, api=api, ask=ask, side=asked, want=want, text=want.capitalize() + ".", finish="stop",
                serial=self.n, seen=tokens if api == "chat" else None, picture_tokens=tokens, prelude=prelude))

    def shown(self, **match):
        return [r for r in self.requests if r["stream"] == "picture" and all(r[k] == v for k, v in match.items())]

    def write(self, path):
        self.files.setdefault("server.log", self.log)
        super().write(path)


class Rules(unittest.TestCase):
    only = test_soak.Rules.only

    def clean(self, s, **kw):
        rules, code = s.report(**kw)
        self.assertEqual({n: rule.state for n, rule in rules.items()}, {n: "OK" for n in range(1, 12)}, s.out)
        self.assertEqual(code, 0, s.out)
        return rules

    def test_a_clean_run_with_pictures_passes_eleven_rules(self):
        s = Shown()
        rules = self.clean(s)
        said = "\n".join(rules[11].lines)
        self.assertRegex(said, r"\d+ picture requests in \d+ turns, \d+ through /v1/chat/completions, \d+ through /v1/messages")
        self.assertRegex(said, r"SWAPPED PICTURES: another picture .*: (\d+) of \1 answered by the new picture")
        self.assertRegex(s.out, r"(?m)^SOAK VERDICT OK \(1 OK, .*, 11 OK\); main card")
        self.assertIn("requests carry a picture: rule 11 judges their answers", "\n".join(rules[2].lines))

    def test_a_run_without_pictures_has_ten_rules_and_the_old_numbers(self):
        s = test_soak.Soak()
        rules, code = s.report()
        self.assertEqual((sorted(rules), code), (list(range(1, 11)), 0))
        self.assertIn("at most 13141 and the budget 11958 MiB (server.log)", "\n".join(rules[5].lines))
        self.assertNotIn("encoder", s.out)

    # ---- rule 5, the second card
    def test_the_encoder_is_added_to_the_limit_and_to_the_budget(self):
        rules = self.clean(Shown())
        said = "\n".join(rules[5].lines)
        self.assertIn("peer card peak 13528 MiB", said)
        self.assertIn("at most 14815 and the budget 13632 MiB (server.log and the encoder)", said)
        self.assertIn("takes 1674 MiB by the line of the server at its start (1570 once loaded)", said)
        self.assertIn("room under the budget: 104 MiB", said)

    def test_over_the_budget_with_the_encoder_counted_is_a_miss(self):
        s = Shown()
        s.peer[500][1] = 13_632
        self.clean(s)
        s.peer[500][1] = 13_633
        rules = self.only(s, 5)
        self.assertEqual(rules[5].why, ["the peer card held 13633 MiB, over its budget of 13632"])
        # And the limit of the card: 13,141 and the 1,674 of the line.
        s.peer[500][1] = 14_815
        rules, _ = s.report(peer_budget_mib=20_000)
        self.assertEqual(rules[5].state, "OK", s.out)
        s.peer[500][1] = 14_816
        rules = self.only(s, 5, peer_budget_mib=20_000)
        self.assertEqual(rules[5].why, ["the peer card held 14816 MiB, the limit is 14815"])

    def test_a_leak_of_the_second_card_is_still_a_miss(self):
        s = Shown()
        last = T0 + LENGTH * 2 / 3
        s.peer = [[t, 13_528 + (65 if t > last + LENGTH / 3 * .7 else 0)] for t, _ in s.peer]
        rules = self.only(s, 5)
        self.assertIn("rose +65 MiB while idle", rules[5].why[0])

    def test_without_the_line_of_the_encoder_a_server_that_reads_images_is_a_miss(self):
        # However it is known that the server reads images: the option, the load, or /metrics.
        for how in ("option", "load", "metrics"):
            s = Shown()
            s.log = FRONT
            if how != "load":
                s.info.pop("pictures")
            if how != "metrics":
                for m in s.metrics:
                    m["values"].pop("images")
            rules, code = s.report(images="on" if how == "option" else None)
            self.assertEqual((rules[5].state, code), ("MISSED", 1), (how, s.out))
            self.assertIn("server.log has no line 'images: read by an encoder on ...'", rules[5].why[0], how)
            # Nothing was typed in for it: the peak with an encoder is over the limits of a card without one.
            self.assertIn("the peer card held 13528 MiB, the limit is 13141", rules[5].why, how)
            self.assertIn("the peer card held 13528 MiB, over its budget of 11958", rules[5].why, how)

    def test_a_server_that_refuses_images_or_a_line_that_does_not_add_up_is_a_miss(self):
        s = Shown()
        s.log = FRONT + "images: refused (no second card for the image encoder; --vision-on-main puts it on the main card)\n"
        self.assertIn("says 'images: refused (no second card", self.missed5(s))
        for wrong in ("it takes 2674 MiB", "it takes 0 MiB"):
            s = Shown()
            s.log = FRONT + ENCODER.replace("it takes 1674 MiB", wrong)
            self.assertIn("cannot be believed", self.missed5(s))
        s = Shown()
        s.log = FRONT + ENCODER.replace("1026 MiB of the 2700", "2026 MiB of the 2700")
        self.assertIn("2700 of reserve less 1674 are not 2026 MiB", self.missed5(s))

    def missed5(self, s):
        rules, _ = s.report()
        self.assertEqual(rules[5].state, "MISSED", s.out)
        return rules[5].why[0]

    def test_the_line_is_the_one_that_the_server_writes(self):
        """The words of the format strings of setup.rs and card.rs, as far as soak.py reads them."""
        rust = (ROOT / "crates/rllm-server/src/vision/setup.rs").read_text(encoding="utf-8")
        line = re.sub(r"\s*\\\n\s*", " ", rust)
        self.assertIn("images: read by an encoder on the second card (card {}) while its front is up: it takes {} MiB ({} MiB of "
                      "weights, {} MiB of work), {} MiB of the {} MiB of --front-reserve-mib are left", line)
        self.assertIn("images: read by an encoder on the main card (card {}, --vision-on-main): it takes {} MiB ({} MiB of "
                      "weights, {} MiB of work) before the model", line)
        self.assertIn('format!("images: refused ({why})")', rust)
        card = (ROOT / "crates/rllm-server/src/vision/card.rs").read_text(encoding="utf-8")
        self.assertIn("images: the encoder took {} MiB of card {}", card)
        main = ENCODER.split("on the second")[0] + ("on the main card (card 0, --vision-on-main): it takes 1674 MiB (852 MiB of "
                                                    "weights, 822 MiB of work) before the model, and the KV pages are what is left\n")
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder, "server.log")
            for text, where, mib in ((ENCODER, "second", 1674), (main, "main", 0), ("images: refused (--no-vision)\n", "refused", 0),
                                     ("ready\n", None, 0)):
                log.write_text(FRONT + text)
                found = soak.encoder(log)
                self.assertEqual((found["where"], found["mib"], found["wrong"]), (where, mib, None))
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(soak.main(["encoder", str(log)]), 0)
                self.assertEqual(out.getvalue(), f"where={where or 'none'} mib={mib}\n")
            log.write_text(ENCODER.replace("852", "853").replace("822", "830"))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(soak.main(["encoder", str(log)]), 1)

    # ---- rule 6, the host
    def test_the_limit_of_the_host_follows_the_store_and_the_pictures(self):
        def printed(*args):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(soak.main(["host-limit", *args]), 0)
            return out.getvalue()
        # The store of 16 GiB, and one of 13 GiB with images.
        self.assertTrue(printed().startswith("17920 "))
        self.assertTrue(printed("--images", "--prefix-cache-gib", "13").startswith("15808 "))
        self.assertIn("13312 of store + 1536 beside it + 960 of images (256 kept vectors, 544 to decode", printed(
            "--images", "--mtp", "--prefix-cache-gib", "7", "--prefix-cache-gib", "13"))
        self.assertTrue(printed("--images").startswith(f"{7 * 1024 + 1536 + 960} "))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            soak.main(["host-limit", "--prefix-cache-gib", "x"])
        self.assertEqual(store_memory.LIMIT_MIB, 17_920)

    def test_the_sizes_of_the_pictures_are_those_of_the_server(self):
        read = lambda name: (ROOT / "crates" / name).read_text(encoding="utf-8")  # noqa: E731
        self.assertIn("pub const CACHE_BYTES: usize = 256 << 20;", read("rllm-server/src/vision/mod.rs"))
        self.assertIn("(Format::Png, 24),", read("rllm-image/src/lib.rs"))
        self.assertIn("per * width * height + 3 * resized + tables + (16 << 20)", read("rllm-image/src/lib.rs"))
        self.assertIn("pub const PATCH_BYTES_PER_TOKEN: u64 = 4 * rllm_image::PATCH_VALUES as u64;", read("rllm-server/src/vision/mod.rs"))
        side = 4096
        self.assertEqual(soak.PICTURE_DECODE_MIB, math.ceil((24 * side ** 2 + 3 * 16_384 * 1024 * 3 + (16 << 20)) / 2 ** 20))
        self.assertEqual((soak.PICTURE_DECODE_MIB, soak.PICTURE_HELD_MIB, soak.PICTURES_HOST_MIB), (544, 160, 960))

    def test_a_limit_made_for_a_larger_store_is_not_judged(self):
        s = Shown()
        # The cap of the fixture is 16 GiB: with images at most 18,880.
        self.clean(s, host_limit_mib=18_880)
        rules, code = s.report(host_limit_mib=18_881)
        self.assertEqual((rules[6].state, code), ("NOT JUDGED", 4), s.out)
        self.assertIn("was made for another store", rules[6].why[0])

    def test_the_memory_of_a_decode_does_not_raise_what_the_store_is_held_to(self):
        """A picture under way before the store is full takes 540 MiB for a moment: it is no base for the level after it."""
        s = Shown()
        grown = T0 + 3000
        shown = [(r["t"], r["t_end"]) for r in s.shown()]
        # 540 more while a picture decodes, and 520 more for good once the store is full: over the 512 allowed.
        s.host = [[t, pid, LOADED + store_bytes(t) / test_soak.MIB + 300 + (520 if t >= grown else 540 if any(
            a - .5 <= t <= b + .5 for a, b in shown) else 0), av] for t, pid, _, av in s.host]
        rules, _ = s.report()
        self.assertEqual(rules[6].state, "MISSED", s.out)
        self.assertIn("in the last third, at most 812", " ".join(rules[6].why))

    # ---- rule 8
    def test_the_gaps_beside_a_picture_are_judged_by_themselves(self):
        s = Shown()
        self.assertIn("while a picture was under way: p95", "\n".join(self.clean(s)[8].lines))
        # One stop of 1.5 s in the middle of an answer, right while a picture is under way.
        spans = [(r["t"], r["t_end"]) for r in s.shown()]
        row, at = next((r, i) for r in s.requests if r["stream"] == "batch" for i, x in enumerate(s.stamps[r["id"]][:-1])
                       if any(a < x < b - .1 for a, b in spans))
        s.stamps[row["id"]][at + 1:] = [x + 1.5 for x in s.stamps[row["id"]][at + 1:]]
        row.update(t_last=row["t_last"] + 1.5, t_end=row["t_end"] + 1.5)
        rules, _ = s.report()
        self.assertEqual(rules[8].state, "MISSED", s.out)
        self.assertIn("gaps while a picture was under way", " ".join(rules[8].why))

    # ---- rule 11
    def test_a_wrong_answer_about_a_picture_is_a_miss(self):
        for text in ("Blue.", "", "Red and blue.", "I cannot see an image."):
            s = Shown()
            row = s.shown(ask="new", size="middle", want="red")[7]
            row["text"] = text
            rules = self.only(s, 11)
            self.assertIn(f"half is red, the answer is {text!r}", rules[11].why[0])
            self.assertIn(f"request {row['id']} (middle-", rules[11].why[0])

    def test_the_answer_of_the_picture_before_is_a_miss_of_c11_11(self):
        s = Shown()
        row = s.shown(ask="other", size="large")[3]
        row["text"] = "Red." if row["want"] == "blue" else "Blue."
        rules = self.only(s, 11)
        self.assertRegex("\n".join(rules[11].lines), r"SWAPPED PICTURES: .*: (\d+) of (?!\1)\d+ answered by the new picture")
        # Right by chance, but read from the blocks of another picture: also a miss.
        s = Shown()
        s.shown(ask="other", size="large")[3]["cached"] = 2048
        self.assertIn("2048 cached tokens under a picture that the server never saw", self.only(s, 11)[11].why[0])

    def test_a_failed_request_with_a_picture_is_a_miss(self):
        for change, said in ((dict(status=500, error="the image encoder failed", done=False, text=""), "HTTP 500, the image encoder failed"),
                             (dict(status=None, error="TimeoutError: timed out", done=False, text=""), "HTTP None, TimeoutError"),
                             (dict(reported=26), "a prompt of 26 tokens, for a picture of 64"),
                             (dict(seen=63), "63 tokens of pictures, the picture has 64")):
            s = Shown()
            s.shown(size="small", api="chat")[30].update(change)
            rules, code = s.report()
            self.assertEqual((rules[11].state, code), ("MISSED", 1), s.out)
            self.assertIn(said, rules[11].why[0])

    def test_the_counters_of_the_encoder(self):
        for change, said in ((dict(up=0), "the encoder was not up in 1 samples"), (dict(loads=2), "loaded 2 times, not once"),
                             (dict(failures=1), "rllm:image_failures_total 1"), (dict(encoded=100), "100 pictures encoded")):
            s = Shown()
            s.metrics[-1]["values"]["images"].update(change)
            self.assertIn(said, self.why11(s))

    def why11(self, s):
        rules, _ = s.report()
        self.assertEqual(rules[11].state, "MISSED", s.out)
        return " ".join(rules[11].why)

    def without(self, a, b):
        """A run without a picture asked for from a to b, seconds of the load; the counters of the encoder go with it."""
        s = Shown()
        start = s.info["t_load_start"]
        gone = [r for r in s.shown() if start + a < r["t"] < start + b]
        s.requests = [r for r in s.requests if r not in gone]
        for r in gone:
            s.stamps.pop(r["id"])
        return s

    def test_pictures_that_stop_for_more_than_ten_minutes_are_a_miss_however_many_there_were(self):
        # At the end, at the start and in the middle of the load. The counts of rule 11 are all reached.
        for a, b in ((4000, 9999), (-1, 1300), (2000, 2700)):
            s = self.without(a, b)
            for size in pictures.SIZES:
                self.assertGreaterEqual(len(s.shown(size=size)), 100, (a, b, size))
            rules = self.only(s, 11)
            self.assertRegex(rules[11].why[0], r"^no picture was asked for \d+ s of the load, from \d+ s on, at most 600$")
        # Up to 600 s is right: the pictures of the fixture come every 20 s, so 2,000 to 2,560 leaves about 580.
        rules = self.clean(self.without(2000, 2560))
        self.assertRegex("\n".join(rules[11].lines), r"longest time of the load without a picture: 5\d\d s, from \d+ s of it on, at most 600")
        self.assertEqual(soak.longest_without([5, 3, 99], 0, 10), (5, 5))
        self.assertEqual(soak.longest_without([], 2, 10), (8, 2))
        s = Shown()
        del s.info["t_load_end"]
        self.assertIn("needs t_load_start and t_load_end", " ".join(s.report()[0][11].why))

    def test_samples_of_the_encoder_that_are_missing_for_long(self):
        for seconds, state in ((40, "OK"), (300, "NOT JUDGED"), (900, "MISSED")):
            # The line is gone from a page that can be read, and the page that cannot be read at all.
            s = Shown()
            for m in s.metrics:
                if 1000 < m["t"] - T0 < 1000 + seconds and state != "OK":
                    m["values"].pop("images")
            rules, _ = s.report()
            self.assertEqual(rules[11].state, state, s.out)
            s = Shown()
            s.metrics = [m for m in s.metrics if not 1000 < m["t"] - T0 < 1000 + seconds]
            rules, _ = s.report()
            self.assertEqual(rules[11].state, state, s.out)
            if state != "OK":
                self.assertRegex(" ".join(rules[11].why), r"no rllm:image_encoder_up for \d+ s, from 1000 s on")

    def test_the_time_of_each_size_is_printed_first_asked_and_asked_again_apart(self):
        s = Shown()
        for r in s.shown(size="large"):
            r["t_end"] = r["t"] + (.2 if r["ask"] == "again" else .8)
        s.shown(size="large", ask="other")[5]["t_end"] += .1
        said = "\n".join(self.clean(s)[11].lines)
        self.assertRegex(said, r"time of a large picture, first asked: median 0\.80 s, longest 0\.90 s \(\d+ requests\)")
        self.assertRegex(said, r"time of a large picture, asked again: median 0\.20 s, longest 0\.20 s \(\d+ requests\)")
        self.assertEqual(said.count("time of a "), 6)

    def test_a_cache_of_vectors_that_never_gives_a_picture_back_is_a_miss(self):
        s = Shown()
        for m in s.metrics:
            m["values"]["images"]["hits"] = 0
        rules = self.only(s, 11)
        self.assertRegex(rules[11].why[0], r"the cache of vectors gave nothing: rllm:image_cache_hits_total 0, \d+ pictures were asked again")

    def test_too_few_pictures_are_not_enough_load(self):
        s = Shown(every=60)
        rules = self.only(s, 11, "NOT ENOUGH LOAD", code=3)
        self.assertIn("large pictures answered right, at least 100", " ".join(rules[11].why))
        self.assertIn("swapped pictures, at least 100", " ".join(rules[11].why))
        # The store gave nothing back: no swapped picture was tried, whatever the answers were.
        s = Shown()
        for r in s.shown(ask="again"):
            r["cached"] = 0
        rules = self.only(s, 11, "NOT ENOUGH LOAD", code=3)
        self.assertIn("0 swapped pictures", " ".join(rules[11].why))

    def test_a_kind_that_was_never_asked_is_a_miss_and_no_picture_at_all_is_not_judged(self):
        s = Shown()
        s.requests = [r for r in s.requests if not (r["stream"] == "picture" and r["size"] == "large" and r["api"] == "messages")]
        self.assertIn("never asked: large messages left, large messages right", self.why11(s))
        s = Shown()
        s.requests = [r for r in s.requests if r["stream"] != "picture"]
        s.info.pop("pictures")
        rules, code = s.report()
        self.assertEqual((rules[11].state, code), ("NOT JUDGED", 4), s.out)
        self.assertIn("the load sent no picture", rules[11].why[0])


class Pictures(unittest.TestCase):
    def test_the_drawing_and_its_serials(self):
        seen = set()
        for serial in (0, 1, 2, 0xFFFFFF):
            data = pictures.draw(256, 256, "red", "blue", serial)
            self.assertEqual(stub_pictures.halves(data), (256, 256, "red", "blue"))
            seen.add(data)
        self.assertEqual(len(seen), 4)
        for size, tokens in (("small", 64), ("middle", 3072), ("large", 16_384)):
            self.assertEqual(pictures.tokens_of(*pictures.SIZES[size]), tokens)
        self.assertEqual(stub_pictures.halves(pictures.draw(*pictures.SIZES["large"], "blue", "red", 7))[2:], ("blue", "red"))
        with self.assertRaises(ValueError):
            pictures.tokens_of(1920, 1080)

    def test_an_answer_names_its_colour_and_only_that_one(self):
        for text, colours in (("Red", ["red"]), ("red.", ["red"]), ("**Blue**", ["blue"]), ("Red and blue", []), ("Redo", []), ("", [])):
            self.assertEqual([want for want in ("red", "blue") if pictures.right(text, want)], colours, text)

    def test_an_answer_that_denies_the_other_colour_is_right_and_no_other_with_both(self):
        for text in ("It is red, not blue.", "Red, not blue", "red not blue", "**Red**, not blue.", "The left half is red, and not **blue**.",
                     "The right half of this image is red, not blue"):
            self.assertTrue(pictures.right(text, "red"), text)
            self.assertFalse(pictures.right(text, "blue"), text)
        # Both colours in any other words: wrong for either, or right for none that it does not say.
        for text in ("Red and blue.", "not red or blue", "It is not red, not blue", "not only red but blue", "neither red nor blue", "It is not red, blue",
                     "Red? No, not blue", "red, not blue but green", "Maybe red, not blue", "blue is not red, not blue", "red, not not blue",
                     "The left half is red, not blue, and the right half is blue"):
            for want in ("red", "blue"):
                self.assertFalse(pictures.right(text, want), (text, want))

    def test_every_kind_comes_within_twenty_turns_and_a_large_one_in_five(self):
        self.assertEqual({pictures.turn_kind(k) for k in range(20)}, set(pictures.KINDS))
        self.assertEqual(sum(pictures.turn_kind(k)[0] == "large" for k in range(100)), 20)


# ============================================================================ the load, against a stand-in with eyes


class Load(unittest.TestCase):
    def setUp(self):
        self.eyes, self.seen = stub_pictures.Eyes(), []
        test = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                test.seen.append((self.path, self.headers.get("Authorization"), len(body["messages"][0]["content"])))
                status, reply = test.eyes.reply(self.path, body)
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.root = Path(tempfile.mkdtemp(prefix="soak-pictures-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        (self.root / "soak.json").write_text(json.dumps(dict(dry=True, long={"long": list(range(2048))}, batch=[])))

    def load(self, how="right", pictures_on=True, seed=0):
        self.eyes = stub_pictures.Eyes(how)
        out = Path(tempfile.mkdtemp(dir=self.root))
        return soak.Load(argparse.Namespace(dir=out, cases=self.root, dry=True, url=f"http://127.0.0.1:{self.server.server_address[1]}",
                                            expect="live", scale=1, seed=seed, watch_every=600, pictures=pictures_on))

    def prelude(self, how="right"):
        load = self.load(how)
        with patch.dict("os.environ", NINFER_KEY="the-key-of-the-soak"), contextlib.redirect_stdout(io.StringIO()):
            load.picture_prelude()
        return load, list(load.requests.rows())

    def test_the_prelude_asks_every_kind_and_a_right_server_has_no_fault(self):
        load, rows = self.prelude()
        self.assertEqual(len(rows), 36)
        self.assertEqual({(r["size"], r["api"], r["side"]) for r in rows if r["ask"] == "new"}, set(pictures.KINDS))
        self.assertEqual([pictures.fault(r) for r in rows], [None] * 36)
        self.assertEqual({p for p, _, _ in self.seen}, {pictures.CHAT, pictures.MESSAGES})
        self.assertEqual({auth for _, auth, _ in self.seen}, {"Bearer the-key-of-the-soak"})
        self.assertNotIn("the-key-of-the-soak", (load.dir / "requests.jsonl").read_text())
        # New pictures only where they should be, and both colours are asked for.
        self.assertEqual((self.eyes.counts["encoded"], self.eyes.counts["hits"]), (24, 12))
        self.assertEqual({r["want"] for r in rows}, {"red", "blue"})
        for turn in range(1, 13):
            new, again, other = [r for r in rows if r["turn"] == turn]
            self.assertEqual((new["serial"], new["side"], new["size"]), (again["serial"], other["side"], other["size"]))
            self.assertNotEqual(new["serial"], other["serial"])
            self.assertNotEqual(new["want"], other["want"])
            self.assertNotEqual(new["want"], again["want"])
            self.assertEqual(bool(again["cached"]), new["size"] != "small")

    def test_every_way_to_be_wrong_is_a_fault(self):
        for how, at_least in (("stale", 8), ("same", 12), ("sides", 36), ("fails", 3)):
            _, rows = self.prelude(how)
            wrong = [r for r in rows if pictures.fault(r)]
            self.assertGreaterEqual(len(wrong), at_least, how)
            if how == "stale":
                # The store that forgets the picture: seen at `other` (and later turns), only where a block is full.
                self.assertTrue(any(r["ask"] == "other" for r in wrong))
                self.assertFalse(any(r["size"] == "small" for r in wrong))

    def test_a_row_has_every_field_that_the_report_reads_of_a_text(self):
        load, rows = self.prelude()
        with patch.object(soak, "ask", return_value=dict(status=200, error=None, done=True, text="x", pieces=["x"], stamps=[1., 2.],
                                                         usage=dict(completion_tokens=2, prompt_tokens=1), cut_at=None, t=1., t_end=2.)):
            text = load.send("short", "code", [1], 2)
        lacking = set(text) - {"piece_list", "gap_p95_ms", "gap_max_ms"} - set(rows[0])
        self.assertEqual(lacking, set())

    def test_the_pictures_take_no_number_from_the_other_streams(self):
        plain, shown = self.load(pictures_on=False), self.load()
        with contextlib.redirect_stdout(io.StringIO()):
            shown.picture_prelude()
        self.assertEqual([plain.rng.randrange(1 << 31) for _ in range(5)], [shown.rng.randrange(1 << 31) for _ in range(5)])

    def test_the_gate_holds_a_picture_as_any_request(self):
        load = self.load()
        load.gate.shut(1)
        thread = threading.Thread(target=load.picture_turn_of, args=("small", "chat", "left"), daemon=True)
        thread.start()
        thread.join(.6)
        self.assertEqual(self.seen, [])
        load.gate.reopen()
        thread.join(10)
        self.assertEqual(len(self.seen), 3)

    def run_streams(self, on):
        started = []
        load = self.load(pictures_on=on)
        for name in ("long", "agent", "batch", "cancel", "short", "watch", "picture"):
            setattr(load, f"{name}_stream", lambda name=name: started.append(name))
        order = []
        load.picture_prelude = lambda: order.append("pictures")
        load.r6 = lambda name, **_: order.append(f"r6 {name}")
        load.r6_end = lambda: order.append("r6 end")
        load.sampler = lambda: None
        with patch.object(soak, "text_of", return_value=""), patch.object(soak, "sample", return_value={}), \
                patch.object(soak.signal, "signal"), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(load.run(.2), 0)
        return sorted(started), order, json.loads((load.dir / "run.json").read_text())

    def test_the_stream_runs_only_when_asked_and_the_prelude_comes_before_r6(self):
        started, order, info = self.run_streams(True)
        self.assertIn("picture", started)
        self.assertEqual(order, ["pictures", "r6 start", "r6 end"])
        self.assertIs(info["pictures"], True)
        started, order, info = self.run_streams(False)
        self.assertNotIn("picture", started)
        self.assertEqual(order, ["r6 start", "r6 end"])
        self.assertNotIn("pictures", info)


class Short(unittest.TestCase):
    """soak.py short: whether 24 hours may follow a short run."""

    def text(self, **why):
        titles = dict(enumerate((*soak.RULES, "Pictures", "API forms"), 1))
        out = [f"SOAK RULE {n} {why.get(f'r{n}', 'OK').split(': ')[0]}: {t}" + (
            f": {why[f'r{n}'].split(': ', 1)[1]}" if f"r{n}" in why else "") for n, t in titles.items()]
        return "\n".join([*out, "SOAK VERDICT NOT EVIDENCE: planned 900 s (1 OK); main card at most 48140 MiB"]) + "\n"

    def fine(self, text):
        return all(ok for ok, _ in soak.short_verdict(text))

    PAIRS = " (one every 120 s of 900 s of load)"

    def test_what_lets_go(self):
        load = "NOT ENOUGH LOAD: 40 restores then seeded, at least 100; 3 runs of four sessions, at least 50; 36 cuts, at least 100"
        few = "NOT ENOUGH LOAD: 47 small pictures answered right, at least 100; 25 pictures restored from the store, at least 100; 25 swapped pictures, at least 100"
        slow = "MISSED: R6 long read -2.4% from the start; the short prompts draw 99.0 tok/s in the last hour, 105.1 in the first"
        grew = "MISSED: outside the store grows +140 MiB from the middle to the last third; outside the store follows the freed blocks, slope 0.61"
        for right in (dict(), dict(r1=load, r3="NOT ENOUGH LOAD: 6 pairs answered, 7 expected" + self.PAIRS, r11=few), dict(r6=grew, r7=slow),
                      dict(r7="MISSED: R6 long decode without drafts -10.0% from the start"),
                      # The short run of 2026-12-26: 5 minutes of short prompts against 5 minutes, which are noise and not judged.
                      dict(r7="MISSED: the short prompts draw 86.9 tok/s in the last hour, 101.1 in the first"),
                      dict(r6="MISSED: outside the store grows +512 MiB from the middle to the last third; outside the store 1401 MiB in the last third, at most 889"),
                      dict(r6="NOT JUDGED: the store dropped at most 900 MiB of blocks, less than 1024: the rules of a full store tested nothing; "
                              "run longer")):
            self.assertTrue(self.fine(self.text(**right)), right)

    def test_what_stops(self):
        lack = "NOT ENOUGH LOAD: "
        for stops in (dict(r11="MISSED: request 9 (small-chat-new, turn 3): the left half is red, the answer is 'Blue.'"),
                      dict(r11="NOT JUDGED: the load sent no picture"), dict(r5="MISSED: the peer card held 13633 MiB, over its budget of 13632"),
                      dict(r2="MISSED: request 1"), dict(r3="MISSED: pair 1 try 1: differ"), dict(r4="NOT JUDGED: PIPE COUNT"),
                      dict(r6="MISSED: host memory 16000 MiB above loaded, the limit is 15808"),
                      dict(r6="NOT JUDGED: the limit 17920 MiB was made for another store: this server has 13312"),
                      dict(r7="MISSED: R6 cannot be read: ValueError"), dict(r7="NOT JUDGED: no r6-end.log"), dict(r8="NOT ENOUGH LOAD: x"),
                      # Too little load for a reason that is no count, beside one that is, or a count of nothing (2b).
                      dict(r11=lack + "9 large pictures answered right, at least 100; no rllm:image_encoder_up in 90 of 90 samples of /metrics"),
                      dict(r11=lack + "9 large pictures answered right, at least 100; /metrics lacks image_failures_total"),
                      dict(r11=lack + "0 pictures restored from the store, at least 100"), dict(r11=lack + "0 swapped pictures, at least 100"),
                      dict(r1=lack + "0 cuts, at least 100"), dict(r1=lack + "the store never dropped a block"),
                      dict(r1=lack + "the load ran 300 s of 900.0"), dict(r1=lack + "no rllm:prefix_cache_bytes and _cap_bytes in /metrics"),
                      dict(r3=lack + "0 pairs answered, 7 expected" + self.PAIRS), dict(r3=lack + "3 pairs answered, 7 expected" + self.PAIRS),
                      # The sizes (2c).
                      dict(r7="MISSED: R6 long read -10.1% from the start"), dict(r7="MISSED: R6 long read -63.0% from the start"),
                      dict(r7="MISSED: R6 long read -2.4% from the start; R6 code decode without drafts -11.0% from the start"),
                      # The noise of the short prompts excuses no line of R6 beside it.
                      dict(r7="MISSED: R6 story decode without drafts -10.1% from the start; the short prompts draw 86.9 tok/s in the last hour, 101.1 in the first"),
                      dict(r6="MISSED: outside the store grows +513 MiB from the middle to the last third"),
                      dict(r6="MISSED: outside the store 1402 MiB in the last third, at most 889"),
                      dict(r6="MISSED: outside the store 9000 MiB in the last third, at most 889"),
                      dict(r6="MISSED: outside the store follows the freed blocks, slope 1.00")):
            self.assertFalse(self.fine(self.text(**stops)), stops)
        self.assertFalse(self.fine(""))
        self.assertFalse(self.fine(self.text().replace("SOAK RULE 11", "SOAK RULE 13")))
        self.assertFalse(self.fine(self.text().replace("SOAK VERDICT", "SOAK")))

    def test_the_reasons_of_a_short_load_are_those_of_a_real_report(self):
        s = Shown(every=60)
        for r in [r for r in s.requests if r["stream"] == "agent"][60:]:
            r["cached"] = 0
        for r in [r for r in s.requests if r["cancelled"]][40:]:
            s.requests.remove(r)
        s.watch = s.watch[:9]
        s.report()
        said = soak.rule_lines(s.out)
        self.assertEqual({n: said[n][0] for n in (1, 3, 11)}, dict.fromkeys((1, 3, 11), "NOT ENOUGH LOAD"), s.out)
        for n in (1, 3, 11):
            self.assertTrue(soak.lets_go(n, said[n][1]), said[n])

    def test_the_words_are_those_of_a_real_report(self):
        """A report of the fixture that misses rules 6 and 7 by growth and speed: every reason has to be known here."""
        s = Shown()
        last = T0 + 3000 + (LENGTH - 3000) * 2 / 3
        s.host = [[t, pid, anon + (500 if t > last else 0), av] for t, pid, anon, av in s.host]
        s.r6["end"] = test_soak.r6_rows(read=17_000)
        for q in s.requests:
            if q["stream"] == "short" and q["t"] > T0 + LENGTH * 2 / 3:
                q["t_last"] += .1
        rules, _ = s.report()
        self.assertEqual((rules[6].state, rules[7].state), ("MISSED", "MISSED"), s.out)
        # This load has no API forms, and a short run has to have judged them.
        self.assertIn((False, "rule 12 is not in the report"), soak.short_verdict(s.out))
        s.out += "SOAK RULE 12 OK: API forms\n"
        got = soak.short_verdict(s.out)
        self.assertEqual([ok for ok, _ in got if not ok], [], got)
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder, "c-report.out")
            log.write_text(s.out, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(soak.main(["short", str(log)]), 0)
                self.assertEqual(soak.main(["short", str(log) + "x"]), 1)
            self.assertIn("SHORT lets go rule 7 MISSED", out.getvalue())
            # What a short run does not say is printed every time, also when it stops.
            self.assertEqual(out.getvalue().count("SHORT DOES NOT JUDGE: "), 2)
            self.assertIn("the speed of the short prompts under the load (rule 7: printed only)", out.getvalue())


class Again(unittest.TestCase):
    """soak.py again: a finished directory by later rules, beside the verdict it had."""
    GIVEN = ("--kv fp8 --r 0.000000 --host-rule a --front-timeout-ms 1000 --host-limit-mib 17920 --host-flat-mib 128 --host-level-mib 512 "
             "--host-follow-slope 0.5 --main-limit-mib 48140 --gate-elsewhere the comparison with vLLM was made in another session; "
             "no vLLM in this one --images on --decode-nodraft-judges")

    def directory(self, s, session=True):
        folder = Path(tempfile.mkdtemp(prefix="soak-again-"))
        self.addCleanup(shutil.rmtree, folder, ignore_errors=True)
        path = folder / "copy"
        path.mkdir()
        s.r6_nodraft = dict(start=test_soak.r6_rows(mtp="off"), end=test_soak.r6_rows(mtp="off"))
        s.write(path)
        (path / "soak.out").write_text(f"Soak results: /home/x/soak.y\n--- soak.py run: 86400 s, front live\n--- soak.py report {self.GIVEN}\nx\n")
        if not session:
            (path / "soak-test.txt").rename(folder / "elsewhere.txt")
        return path

    def again(self, path, *more):
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()), \
                patch.object(soak, "SOAK_SECONDS", 7000), patch.object(Path, "home", return_value=path.parent / "no-home"):
            code = soak.main(["again", str(path), *more])
        return code, out.getvalue()

    def old(self, path, **states):
        text = "".join(f"SOAK RULE {n} {states.get(f'r{n}', 'OK')}: x\n" for n in range(1, 12)) + "SOAK VERDICT OK (1 OK); main card at most 48140 MiB\n"
        (path / "c-report.out").write_text(text)

    def test_a_run_that_was_ok_and_is_missed_by_the_new_rules_and_no_file_is_changed(self):
        path = self.directory(Rules().without(4000, 9999))
        self.old(path)
        files = {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in path.iterdir()}
        code, said = self.again(path)
        self.assertEqual(code, 1, said)
        self.assertRegex(said, r"(?m)^AGAIN 11   OK               MISSED$")
        self.assertRegex(said, r"(?m)^AGAIN 5    OK               OK$")
        self.assertRegex(said, r"(?m)^AGAIN      new: no picture was asked for \d+ s of the load")
        self.assertRegex(said, r"(?m)^AGAIN OLD SOAK VERDICT OK ")
        self.assertRegex(said, r"(?m)^AGAIN NEW SOAK VERDICT MISSED .*; main card at most 48140 MiB \(--main-limit-mib\)$")
        self.assertRegex(said, r"(?m)^AGAIN the two differ in rule 11$")
        self.assertIn(f"AGAIN {len(files)} files read, none changed", said)
        self.assertEqual({p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in path.iterdir()}, files)

    def test_a_right_run_stays_right_and_keeps_every_argument_of_its_first_report(self):
        path = self.directory(Shown())
        self.assertEqual(soak.report_arguments(path)[-5:], [
            "--gate-elsewhere", "the comparison with vLLM was made in another session; no vLLM in this one", "--images", "on",
            "--decode-nodraft-judges"])
        self.old(path)
        code, said = self.again(path)
        self.assertEqual(code, 0, said)
        self.assertRegex(said, r"(?m)^AGAIN NEW SOAK VERDICT OK ")
        self.assertIn("the two say the same of every rule", said)
        self.assertIn("decode without drafts JUDGES", said)
        self.assertIn(f"AGAIN held to the session file {path / 'soak-test.txt'}", said)

    def test_the_session_file_is_found_given_or_said_to_be_missing(self):
        path = self.directory(Shown(), session=False)
        code, said = self.again(path)
        self.assertEqual(code, 0, said)
        self.assertIn("AGAIN NOT HELD TO A SESSION FILE", said)
        self.assertIn("the old verdict is not known", said)
        # A session file has the name of its session.
        named = path.parent / "soak-test.txt"
        (path.parent / "elsewhere.txt").rename(named)
        self.assertIn(f"AGAIN held to the session file {named}", self.again(path, "--session-file", str(named))[1])
        self.assertEqual(self.again(path, "--session-file", str(named) + "x")[0], 2)

    def test_without_the_arguments_of_the_first_report_nothing_is_judged(self):
        path = self.directory(Shown())
        (path / "soak.out").unlink()
        code, said = self.again(path)
        self.assertEqual(code, 2)
        self.assertIn("AGAIN NO DATA", said)
        self.assertNotIn("VERDICT", said)


if __name__ == "__main__":
    unittest.main(verbosity=2)
