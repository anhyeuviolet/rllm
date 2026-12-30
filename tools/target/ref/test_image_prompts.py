"""Prompts with images for the text reference, on made-up cards and runs. No card, no checkpoint.

  python3 -B test_image_prompts.py

The first half needs numpy only. The second half needs torch, and the functions of Qwen4MoeModel: from
Transformers where it is installed, else from the file named by RLLM_HF_MODELING (modeling_qwen4_moe.py of
5.27.1), cut out of it with `ast`. Without them that half says SKIPPED and the run still counts the first half.
"""
import ast
import contextlib
import io
import itertools
import json
import os
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

import image_prompts as ip

WIDTH = 8
GRIDS = {"halves": [1, 16, 16], "half_even": [1, 4, 64], "text": [1, 32, 44], "wide": [1, 2, 228], "gray": [1, 76, 4]}
SETTINGS = {"image_token_id": ip.IMAGE_PAD, "video_token_id": 248057, "vision_config": {"spatial_merge_size": 2}}


def write_st(path, tensors, alias=None):
    """tensors: {name: (dtype, array)}."""
    header, blobs, at = {}, [], 0
    for name, (dtype, array) in tensors.items():
        data = np.ascontiguousarray(array).tobytes()
        header[name] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [at, at + len(data)]}
        blobs.append(data)
        at += len(data)
    if alias:
        header["__metadata__"] = {"alias": json.dumps(alias)}
    raw = json.dumps(header).encode()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def vectors_of(index, rows):
    """BF16 bits that tell the image, the row and the column."""
    return (index * 5000 + np.arange(rows)[:, None] * 10 + np.arange(WIDTH)[None, :]).astype(np.uint16)


def make_card(root, grids=None, short=None, no_encoder=("over",)):
    """A card as vision.py make leaves it: per image pixels.safetensors (grid_thw) and merger.safetensors (out).
    `short` names an image to give one vector less than its grid asks for."""
    for index, (name, grid) in enumerate((grids or GRIDS).items()):
        rows = ip.tokens_of(grid) - (name == short)
        write_st(Path(root) / name / "pixels.safetensors", {"grid_thw": ("I64", np.array(grid, np.int64))})
        write_st(Path(root) / name / "merger.safetensors", {"in": ("BF16", np.zeros((rows * 4, 4), np.uint16)),
                                                            "out": ("BF16", vectors_of(index, rows))})
    for name in no_encoder:
        write_st(Path(root) / name / "pixels.safetensors", {"grid_thw": ("I64", np.array([1, 8, 8], np.int64))})


def words():
    return {"describe": [7, 8, 9], "compare": [11, 12], "second": [13], "filler": list(range(100_000, 103_000))}


HEAD, TAIL = [1, 2, 3, 4], [5, 6]


def three(card=None):
    return ip.build_prompts(HEAD, TAIL, words(), GRIDS)


def positions_like(ids, entries):
    """The facts of get_vision_position_ids for a test file: text counts on, an image has T at its start and
    H and W count its rows and columns from there, and the text after it goes on from the largest."""
    at, current, spots = 0, 0, []
    for e in entries:
        spots += [[current + i] * 3 for i in range(e["start"] - at)]
        current += e["start"] - at
        _, h, w = e["grid_thw"]
        for r in range(h // 2):
            for c in range(w // 2):
                spots.append([current, current + r, current + c])
        current += max(h // 2, w // 2)
        at = e["start"] + e["tokens"]
    spots += [[current + i] * 3 for i in range(len(ids) - at)]
    return np.array(spots, np.int64).T


class Layout(unittest.TestCase):
    def test_a_grid_takes_h_w_over_four_tokens(self):
        self.assertEqual(ip.tokens_of([1, 32, 44]), 352)
        self.assertEqual(ip.tokens_of([1, 2, 228]), 114)
        for bad in ([1, 3, 4], [1, 4, 5], [0, 4, 4], [1, 0, 4]):
            with self.assertRaises(ValueError):
                ip.tokens_of(bad)

    def test_a_straddling_image_has_the_boundary_inside_a_row_and_off_the_groups_of_four(self):
        for tokens, width in ((352, 22), (64, 32), (114, 114), (1000, 25)):
            start = ip.straddle_start(tokens, width)
            self.assertLess(start, 2048)
            self.assertGreater(start + tokens, 2048)
            self.assertNotEqual((2048 - start) % width, 0)
            self.assertNotEqual(start % 4, 0)

    def test_the_images_are_chosen_by_their_grids_and_none_is_square(self):
        grids = dict(GRIDS)
        self.assertEqual(ip.choose(grids, 16, 128), "half_even")  # halves has 64 tokens as well but is square
        self.assertEqual(ip.choose(grids, 16, 128, avoid=("half_even",)), "gray")
        self.assertEqual(ip.choose(grids, 129, 1024), "text")
        with self.assertRaises(ValueError):
            ip.choose({"sq": [1, 16, 16]}, 16, 128)

    def test_three_prompts(self):
        first, straddle, two = three()
        self.assertEqual([p["name"] for p in (first, straddle, two)], list(ip.NAMES))
        # one small image at the start of the user's turn, straight after the template's head
        (e,) = first["images"]
        self.assertEqual((e["image"], e["start"]), ("half_even", len(HEAD) + 1))
        self.assertEqual(first["ids"][:len(HEAD) + 1], HEAD + [ip.VISION_START])
        # one image across the end of a chunk of 2,048
        (e,) = straddle["images"]
        self.assertEqual((e["image"], e["tokens"]), ("text", 352))
        self.assertLess(e["start"], 2048)
        self.assertGreater(e["start"] + e["tokens"], 2048)
        self.assertEqual(straddle["ids"][:len(HEAD)], HEAD)
        # two images, of two shapes, in one prompt
        self.assertEqual([(e["image"], e["grid_thw"]) for e in two["images"]], [("half_even", [1, 4, 64]), ("text", [1, 32, 44])])
        self.assertLess(two["images"][0]["start"] + two["images"][0]["tokens"], two["images"][1]["start"])
        for p in (first, straddle, two):
            ip.check_prompt(p["ids"], p["images"])
            self.assertEqual(p["ids"][-len(TAIL):], TAIL)
            self.assertEqual(p["ids"].count(ip.IMAGE_PAD), sum(e["tokens"] for e in p["images"]))

    def test_a_prompt_whose_image_does_not_fit_the_template_is_refused(self):
        with self.assertRaises(ValueError):
            ip.build_prompts(list(range(3000)), TAIL, words(), GRIDS)

    def test_pads_outside_an_image_or_unwrapped_are_refused(self):
        ids, entries = three()[0]["ids"], three()[0]["images"]
        stray = list(ids)
        stray[-3] = ip.IMAGE_PAD
        for bad, why in ((stray, "stray pad"), (ids[:entries[0]["start"] - 1] + [9] + ids[entries[0]["start"]:], "no start mark"),
                         (ids[:entries[0]["start"] + 64] + [9] + ids[entries[0]["start"] + 65:], "no end mark")):
            with self.assertRaises(ValueError, msg=why):
                ip.check_prompt(bad, entries)
        with self.assertRaises(ValueError):
            ip.check_prompt(ids, [dict(entries[0], start=entries[0]["start"] - 1)])


class Card(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.card = Path(self.dir.name)
        make_card(self.card)

    def tearDown(self):
        self.dir.cleanup()

    def test_the_vectors_and_the_grid_are_what_the_card_holds(self):
        image = ip.card_image(self.card, "text")
        self.assertEqual((image["grid_thw"], image["tokens"], image["vectors"].shape), ([1, 32, 44], 352, (352, WIDTH)))
        self.assertTrue(np.array_equal(image["vectors"], vectors_of(2, 352)))
        self.assertEqual(ip.card_grids(self.card), GRIDS)  # `over` has no vectors and is not listed

    def test_an_image_without_an_encoder_is_refused(self):
        with self.assertRaises(ValueError) as e:
            ip.card_image(self.card, "over")
        self.assertIn("no output of the encoder", str(e.exception))

    def test_a_vector_count_that_does_not_match_the_grid_is_refused(self):
        make_card(self.card, short="text")
        with self.assertRaises(ValueError) as e:
            ip.card_image(self.card, "text")
        self.assertIn("351 vectors for a grid [1, 32, 44] that takes 352 tokens", str(e.exception))
        prompt = three()[1]
        with self.assertRaises(ValueError):
            ip.Images(prompt["ids"], prompt["images"], self.card)

    def test_a_prompt_that_says_other_than_the_card_is_refused(self):
        p = three()[0]
        for field, value in (("grid_thw", [1, 8, 32]), ("tokens", 63)):
            with self.assertRaises(ValueError, msg=field):
                ip.Images(p["ids"], [dict(p["images"][0], **{field: value})], self.card)

    def test_the_prompt_may_say_nothing_but_the_name_and_the_start(self):
        p = three()[0]
        images = ip.Images(p["ids"], [{"image": "half_even", "start": p["images"][0]["start"]}], self.card)
        self.assertEqual(images.entries[0]["grid_thw"], [1, 4, 64])

    def test_splice_puts_every_vector_on_the_row_of_its_pad_in_the_three_prompts(self):
        for p in three():
            ids, images = p["ids"], ip.Images(p["ids"], p["images"], self.card)
            embeds = (50_000 + np.arange(len(ids))[:, None] % 1000 + np.arange(WIDTH)[None, :]).astype(np.uint16)
            out = ip.splice_rows(embeds, ids, images.vectors)
            self.assertEqual(out.shape, embeds.shape)
            inside = np.zeros(len(ids), bool)
            for e, vectors in zip(images.entries, images.vectors):
                a = e["start"]
                self.assertTrue(np.array_equal(out[a:a + e["tokens"]], vectors), p["name"])
                inside[a:a + e["tokens"]] = True
                # the marks around the image are text and keep their rows
                self.assertTrue(np.array_equal(out[a - 1], embeds[a - 1]) and np.array_equal(out[a + e["tokens"]], embeds[a + e["tokens"]]))
            self.assertTrue(np.array_equal(out[~inside], embeds[~inside]), p["name"])
            self.assertEqual(images.rows(), [i for i, t in enumerate(ids) if t == ip.IMAGE_PAD])

    def test_the_straddling_image_is_the_same_whole_or_in_chunks_of_2048(self):
        p = three()[1]
        images = ip.Images(p["ids"], p["images"], self.card)
        ids = p["ids"]
        embeds = np.zeros((len(ids), WIDTH), np.uint16)
        whole = ip.splice_rows(embeds, ids, images.vectors)
        stack, cut = images.all_vectors(), sum(1 for t in ids[:2048] if t == ip.IMAGE_PAD)
        self.assertTrue(0 < cut < len(stack))  # the image really has rows on both sides
        pieces = [ip.splice_rows(embeds[:2048], ids[:2048], [stack[:cut]]), ip.splice_rows(embeds[2048:], ids[2048:], [stack[cut:]])]
        self.assertTrue(np.array_equal(np.concatenate(pieces), whole))
        start = images.entries[0]["start"]
        self.assertTrue(np.array_equal(whole[2047], stack[2047 - start]) and np.array_equal(whole[2048], stack[2048 - start]))

    def test_splice_refuses_a_count_that_does_not_match(self):
        p = three()[0]
        images = ip.Images(p["ids"], p["images"], self.card)
        embeds = np.zeros((len(p["ids"]), WIDTH), np.uint16)
        with self.assertRaises(ValueError):
            ip.splice_rows(embeds, p["ids"], [images.vectors[0][:-1]])
        with self.assertRaises(ValueError):
            ip.splice_rows(embeds, p["ids"], [])
        with self.assertRaises(ValueError):
            ip.splice_rows(embeds, p["ids"], [np.zeros((64, WIDTH + 1), np.uint16)])
        with self.assertRaises(ValueError):
            ip.splice_rows(embeds, p["ids"][:-1] + [ip.IMAGE_PAD], images.vectors)


class Glue(unittest.TestCase):
    """RunImages passes on what the model's functions give, and puts nothing in a cached step."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        make_card(self.dir.name)
        p = three()[2]
        self.images = ip.Images(p["ids"], p["images"], self.dir.name)
        self.calls, self.sentinel = [], np.arange(3 * 7).reshape(3, 1, 7)
        self.embeds = np.zeros((1, 7, WIDTH), np.uint16)

        def scatter(ids, embeds):
            self.calls.append(("scatter", ids, embeds))
            return embeds + 1

        def rope(step, ids, embeds, cache):
            self.calls.append(("rope", step, ids, embeds, cache))
            return self.sentinel

        self.run = ip.RunImages(self.images, scatter, rope, lambda a, bf16: (a, bf16), lambda: 11)

    def tearDown(self):
        self.dir.cleanup()

    def test_the_prefill_splices_then_asks_for_positions_of_the_spliced_rows_and_passes_them_on_unchanged(self):
        embeds, position = self.run.begin("prefill", "ids", self.embeds, "cache")
        self.assertIs(position, self.sentinel)
        self.assertEqual([c[0] for c in self.calls], ["scatter", "rope"])
        self.assertTrue((embeds == 1).all())
        self.assertIs(self.calls[1][3], embeds)  # the positions are asked for with the spliced rows
        self.assertEqual(self.calls[1][1:3], ("prefill", "ids"))

    def test_the_uncached_recheck_does_the_same(self):
        _, position = self.run.begin("full", "ids", self.embeds, "cache")
        self.assertIs(position, self.sentinel)
        self.assertEqual([c[0] for c in self.calls], ["scatter", "rope"])

    def test_a_cached_step_splices_nothing(self):
        embeds, position = self.run.begin("decode", "ids", self.embeds, "cache")
        self.assertIs(embeds, self.embeds)
        self.assertIs(position, self.sentinel)
        self.assertEqual([c[0] for c in self.calls], ["rope"])
        self.assertEqual(self.calls[0][1], "decode")

    def test_what_is_saved(self):
        saved = self.run.saved("prefill", self.sentinel)
        self.assertEqual(set(saved), {"positions", "image_embeds", "image_rows", "grid_thw", "image_starts", "rope_delta"})
        self.assertTrue(np.array_equal(saved["positions"][0], self.sentinel[:, 0]))
        self.assertTrue(np.array_equal(saved["image_rows"][0], self.images.rows()))
        self.assertTrue(np.array_equal(saved["image_embeds"][0], self.images.all_vectors()) and saved["image_embeds"][1])
        self.assertEqual(saved["grid_thw"][0].tolist(), [[1, 4, 64], [1, 32, 44]])
        self.assertEqual(saved["rope_delta"][0].tolist(), [11])
        later = self.run.saved("decode", self.sentinel)
        self.assertEqual(set(later), {"positions", "rope_delta"})


class Near(unittest.TestCase):
    def run_json(self, folder, prompts, variants=("base", "emulated", "alt")):
        """A made-up run.json. prompts: {name: {step: (margin, change)}}; the best token is 5, the second 9."""
        logits = []
        for name, steps in prompts.items():
            for step, (margin, change) in steps.items():
                for v in variants:
                    gap = margin + (0 if v == "base" else change)
                    logits.append({"prompt": name, "step": step, "variant": v, "token": 5, "gap": margin,
                                   "top": [[5, -1.0], [9, -1.0 - gap]] + [[i, -9.0] for i in range(10, 14)]})
        Path(folder, "run.json").write_text(json.dumps({"logits": logits, "run": {"prompts": []}}))

    def test_a_margin_over_twice_the_change_is_clear_and_a_smaller_one_is_a_near_tie(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_json(d, {"a": {"prefill": (0.50, 0.10), "decode": (0.30, 0.20)}, "b": {"prefill": (0.20, 0.10)}})
            got = ip.first_tokens(d, {"a", "b"})
        self.assertFalse(got["a"]["prefill"]["near_tie"])
        self.assertTrue(got["a"]["decode"]["near_tie"])
        self.assertTrue(got["b"]["prefill"]["near_tie"])  # 0.20 is not above 2 x 0.10
        self.assertEqual(got["a"]["prefill"]["token"], 5)
        self.assertAlmostEqual(got["a"]["prefill"]["margin"], 0.50)

    def test_without_the_other_variants_it_does_not_say(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_json(d, {"a": {"prefill": (0.5, 0.1)}}, variants=("base",))
            got = ip.first_tokens(d, {"a"})
        self.assertIsNone(got["a"]["prefill"]["near_tie"])

    def test_only_the_named_prompts(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_json(d, {"a": {"prefill": (0.5, 0.1)}, "text": {"prefill": (0.5, 0.1)}})
            self.assertEqual(set(ip.first_tokens(d, {"a"})), {"a"})


class Run(unittest.TestCase):
    """check_run reads what reference.py writes, on a run made by this test with the layout of the real one."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.card, self.run = Path(self.dir.name, "card"), Path(self.dir.name, "run")
        make_card(self.card)
        self.prompts = three()
        self.write()

    def tearDown(self):
        self.dir.cleanup()

    def write(self, tamper=None):
        prompts, first = [], {}
        for p in self.prompts:
            images = ip.Images(p["ids"], p["images"], self.card)
            ids, n = p["ids"], len(p["ids"])
            at = positions_like(ids, images.entries)
            delta = int(at.max()) + 1 - n
            embeds = ip.splice_rows(np.full((n, WIDTH), 123, np.uint16), ids, images.vectors)[None]
            cos = np.zeros((1, n, 4), np.uint16)
            prefill = {"input_ids": ("I64", np.array([ids], np.int64)), "embeds": ("BF16", embeds), "cos": ("BF16", cos),
                       "sin": ("BF16", cos), "mask": ("I64", np.arange(n + 1)[None]), "positions": ("I64", at),
                       "image_embeds": ("BF16", images.all_vectors()), "image_rows": ("I64", np.array(images.rows(), np.int64)),
                       "grid_thw": ("I64", np.array(images.grids, np.int64)),
                       "image_starts": ("I64", np.array([e["start"] for e in images.entries], np.int64)),
                       "rope_delta": ("I64", np.array([delta], np.int64))}
            token = 4242
            decode = {"input_ids": ("I64", np.array([[token]], np.int64)), "positions": ("I64", np.full((3, 1), n + delta, np.int64)),
                      "rope_delta": ("I64", np.array([delta], np.int64))}
            if tamper:
                tamper(p["name"], prefill, decode)
            write_st(self.run / p["name"] / "prefill" / "inputs.safetensors", prefill)
            write_st(self.run / p["name"] / "decode" / "inputs.safetensors", decode)
            prompts.append({"name": p["name"], "ids": ids, "images": p["images"], "rope_delta": delta})
            first[p["name"]] = {"prefill": {"token": token, "gap": 0.5, "near_tie": False},
                                "decode": {"token": 7, "gap": 0.1, "near_tie": True}}
        (self.run / "run.json").write_text(json.dumps({"run": {"prompts": prompts}, "first_token": first}))

    def check(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            problems = ip.check_run(self.run, self.card)
        return problems, out.getvalue()

    def test_a_run_as_written_is_accepted(self):
        problems, out = self.check()
        self.assertEqual(problems, [])
        self.assertIn("IMAGE_REF_OK 3 prompts", out)
        self.assertIn("FIRST_TOKEN image_two decode token 7", out)
        self.assertIn("NEAR_TIE", out)

    def test_a_changed_row_of_an_image_is_found(self):
        def tamper(name, prefill, decode):
            if name == "image_straddle":
                e = prefill["embeds"][1].copy()
                e[0, 2047] += 1
                prefill["embeds"] = ("BF16", e)
        self.write(tamper)
        problems, _ = self.check()
        self.assertEqual(len(problems), 1)
        self.assertIn("image_straddle", problems[0])

    def test_height_and_width_swapped_are_found_on_a_grid_that_is_not_square(self):
        def tamper(name, prefill, decode):
            if name == "image_two":
                at = prefill["positions"][1].copy()
                at[[1, 2]] = at[[2, 1]]
                prefill["positions"] = ("I64", at)
        self.write(tamper)
        problems, _ = self.check()
        self.assertTrue(any("image_two" in p and "T=" in p for p in problems), problems)

    def test_a_delta_that_the_positions_do_not_give_is_found(self):
        def tamper(name, prefill, decode):
            decode["positions"] = ("I64", decode["positions"][1] + 1)
        self.write(tamper)
        problems, _ = self.check()
        self.assertEqual(len(problems), 3)

    def test_a_vector_that_is_not_the_cards_is_found(self):
        make_card(self.card, short="half_even")
        problems, _ = self.check()
        self.assertTrue(any("351" in p or "63 vectors" in p for p in problems), problems)

    def test_positions_of_text_rows_must_agree_on_the_axes(self):
        at = positions_like(self.prompts[0]["ids"], self.prompts[0]["images"])
        self.assertEqual(ip.check_positions(at, self.prompts[0]["images"], at.shape[1]), [])
        at[1, 0] += 1
        self.assertTrue(ip.check_positions(at, self.prompts[0]["images"], at.shape[1]))

    def test_the_files_are_read_through_their_aliases(self):
        write_st(self.dir.name + "/a.safetensors", {"x": ("I64", np.arange(4))}, alias={"y": "x"})
        self.assertEqual(ip.read_safetensors(self.dir.name + "/a.safetensors", ["y"])["y"].tolist(), [0, 1, 2, 3])
        with self.assertRaises(KeyError):
            ip.read_safetensors(self.dir.name + "/a.safetensors", ["z"])


# --- the half that needs torch -----------------------------------------------------------------


def modeling():
    """Qwen4MoeModel's methods: Transformers' own if it is installed, else cut out of the file in RLLM_HF_MODELING."""
    try:
        from transformers.models.qwen4_moe import modeling_qwen4_moe as m
        return m
    except Exception:
        pass
    path = os.environ.get("RLLM_HF_MODELING", "")
    if not Path(path).is_file():
        return None
    import torch

    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    cls = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "Qwen4MoeModel")
    keep = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ip.OfficialModel.METHODS]
    assert len(keep) == len(ip.OfficialModel.METHODS)
    for n in keep:
        n.decorator_list = []

    def check(condition, message):
        if not bool(condition):
            raise ValueError(message)
    scope = {"torch": torch, "itertools": itertools, "torch_compilable_check": check}
    module = ast.Module([ast.ClassDef(name="Qwen4MoeModel", bases=[], keywords=[], body=keep, decorator_list=[])], [])
    exec(compile(ast.fix_missing_locations(module), path, "exec"), scope)
    return types.SimpleNamespace(Qwen4MoeModel=scope["Qwen4MoeModel"])


try:
    import torch
    MODELING = modeling()
    import reference
except Exception as e:  # no torch, or no Transformers and no file
    torch, MODELING, reference, WHY = None, None, None, repr(e)
else:
    WHY = "no Qwen4MoeModel: install Transformers or set RLLM_HF_MODELING"


@unittest.skipIf(torch is None or MODELING is None, f"SKIPPED the half with torch: {WHY}")
class WithTorch(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.card = Path(self.dir.name, "card")
        make_card(self.card)

    def tearDown(self):
        self.dir.cleanup()

    def embeds(self, n):
        return torch.arange(n * WIDTH, dtype=torch.float32).reshape(1, n, WIDTH).to(torch.bfloat16)

    def test_the_positions_of_the_three_prompts_come_from_the_models_function_and_go_on_for_a_cached_step(self):
        for p in three():
            images = ip.Images(p["ids"], p["images"], self.card)
            run = ip.torch_run(images, SETTINGS, "cpu", MODELING)
            ids = torch.tensor([p["ids"]])
            embeds, position = run.begin("prefill", ids, self.embeds(len(p["ids"])), ip_cache(0))
            want = positions_like(p["ids"], images.entries)
            self.assertEqual(position.shape, (3, 1, len(p["ids"])))
            self.assertTrue(np.array_equal(position[:, 0].numpy(), want), p["name"])
            delta = int(want.max()) + 1 - len(p["ids"])
            self.assertEqual(run.delta(), delta)
            step, at = run.begin("decode", torch.tensor([[5]]), self.embeds(1), ip_cache(len(p["ids"])))
            self.assertEqual(at[:, 0, 0].tolist(), [len(p["ids"]) + delta] * 3)

    def test_the_rows_of_the_images_are_the_cards_vectors_as_masked_scatter_puts_them(self):
        for p in three():
            images = ip.Images(p["ids"], p["images"], self.card)
            run = ip.torch_run(images, SETTINGS, "cpu", MODELING)
            base = self.embeds(len(p["ids"]))
            out, _ = run.begin("prefill", torch.tensor([p["ids"]]), base, ip_cache(0))
            want = ip.splice_rows(base[0].view(torch.int16).numpy().view(np.uint16), p["ids"], images.vectors)
            self.assertTrue(np.array_equal(out[0].view(torch.int16).numpy().view(np.uint16), want), p["name"])

    def test_a_count_that_does_not_match_is_refused_by_the_models_own_check(self):
        p = three()[0]
        images = ip.Images(p["ids"], p["images"], self.card)
        run = ip.torch_run(images, SETTINGS, "cpu", MODELING)
        ids = torch.tensor([p["ids"][:-1] + [ip.IMAGE_PAD]])
        with self.assertRaises(ValueError):
            run.begin("prefill", ids, self.embeds(len(p["ids"])), ip_cache(0))

    def test_the_settings_must_be_the_ones_the_functions_were_written_for(self):
        with self.assertRaises(ValueError):
            ip.OfficialModel({"vision_config": {"spatial_merge_size": 1}}, MODELING)
        with self.assertRaises(ValueError):
            ip.OfficialModel({"image_token_id": 5, "vision_config": {"spatial_merge_size": 2}}, MODELING)

    def test_saved_keys_are_tensors_of_the_kinds_the_rust_readers_know(self):
        p = three()[1]
        images = ip.Images(p["ids"], p["images"], self.card)
        run = ip.torch_run(images, SETTINGS, "cpu", MODELING)
        _, position = run.begin("prefill", torch.tensor([p["ids"]]), self.embeds(len(p["ids"])), ip_cache(0))
        saved = run.saved("prefill", position)
        self.assertEqual({k: v.dtype for k, v in saved.items()}, {
            "positions": torch.int64, "image_embeds": torch.bfloat16, "image_rows": torch.int64, "grid_thw": torch.int64,
            "image_starts": torch.int64, "rope_delta": torch.int64})
        self.assertEqual(saved["positions"].shape, (3, len(p["ids"])))
        self.assertEqual(saved["image_embeds"].shape, (352, WIDTH))

    def test_check_positions_agrees_with_what_vision_py_saved_and_notices_when_it_does_not(self):
        import vision
        from safetensors.torch import save_file

        holder = types.SimpleNamespace(config=types.SimpleNamespace(vision_config=types.SimpleNamespace(spatial_merge_size=2)))
        holder.get_vision_position_ids = types.MethodType(MODELING.Qwen4MoeModel.get_vision_position_ids, holder)
        kept = {}
        for name, (grids, starts, total) in vision.CASES.items():  # as vision.save_positions does it
            ids, kinds = vision.prompt_with(grids, starts, total)
            at, delta = MODELING.Qwen4MoeModel.get_rope_index(holder, ids[None], kinds[None],
                                                              image_grid_thw=torch.tensor(grids) if grids else None)
            after = (torch.arange(total, total + 3) + delta[0]).view(1, 1, -1).expand(3, 1, -1)
            kept |= {f"{name}.ids": ids, f"{name}.positions": torch.cat([at, after], -1)[:, 0], f"{name}.delta": delta[0]}
        kept = {k: v.contiguous().clone() for k, v in kept.items()}
        card = Path(self.dir.name, "vision")
        card.mkdir()
        save_file(kept, str(card / "positions.safetensors"))
        ckpt = Path(self.dir.name, "ckpt")
        ckpt.mkdir()
        (ckpt / "config.json").write_text(json.dumps(SETTINGS))
        args = types.SimpleNamespace(images=str(card), out=self.dir.name)
        was, reference.CKPT = reference.CKPT, str(ckpt)
        try:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(reference.check_positions(args, MODELING), 0)
            self.assertIn("POSITIONS_OK 5 cases", out.getvalue())  # the sixth, without an image, is not asked
            kept["two.positions"] = kept["two.positions"].clone()
            kept["two.positions"][1, 100] += 1
            save_file(kept, str(card / "positions.safetensors"))
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(reference.check_positions(args, MODELING), 1)
            self.assertIn("POSITIONS_BAD", out.getvalue())
        finally:
            reference.CKPT = was

    def test_the_logits_diff_over_rows_is_the_diff(self):
        torch.manual_seed(1)
        a, b = torch.randn(700, 64).bfloat16(), torch.randn(700, 64).bfloat16()
        whole, rows = reference.diff(a, b), reference.diff_rows(a, b, rows=100)
        for key in whole:
            self.assertAlmostEqual(whole[key], rows[key], places=4)

    def test_keep_layers_saves_the_layer_outputs_the_caches_and_the_ends_only(self):
        keep = reference.BLOCK_KEYS.fullmatch
        for key in ("layers.7.out", "cache.keys", "cache.conv_states.0", "input_ids", "embeds", "cos", "positions", "image_embeds",
                    "last_hidden", "logits", "ple.raw_rows", "layers.1.ple.ple_embedding.out", "hyper_connection_mixer.hc_norm.out"):
            self.assertTrue(keep(key), key)
        for key in ("layers.7.mlp.experts.in.0", "layers.7.out.0", "layers.7.self_attn.out.0", "layers.7"):
            self.assertFalse(keep(key), key)
        capture = reference.Capture("unused", keep)
        capture.put("layers.3.mlp.out", torch.zeros(2))
        capture.put("layers.3.out", torch.zeros(2))
        self.assertEqual(list(capture.store), ["layers.3.out"])
        full = reference.Capture("unused")
        full.put("layers.3.mlp.out", torch.zeros(2))
        self.assertEqual(list(full.store), ["layers.3.mlp.out"])

    def test_a_run_of_a_text_prompt_has_no_image_in_it(self):
        run = reference.Run("p", "base", None, None)
        self.assertIsNone(run.image)


def ip_cache(length):
    class Cache:
        def get_seq_length(self):
            return length
    return Cache()


if __name__ == "__main__":
    if torch is None or MODELING is None:
        print("SKIPPED the half with torch:", WHY)
    unittest.main(verbosity=2)
