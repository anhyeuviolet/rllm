"""`reference.py stream` with images, on a made-up two-layer model with made-up cards. Needs torch and the
functions of Qwen4MoeModel (see test_image_prompts.py: Transformers, or RLLM_HF_MODELING); no card, no checkpoint.

  python3 -B test_reference_images.py

Only the model is made up (layers, tables, cache and the mask functions). `stream`, `sweep`, `Capture`, `Run` and the
image code are the real ones, so what is tested is the wiring: the vectors on the rows of the pads and the positions
reach the layers in the prefill, the cached step and the uncached recheck; the files have the keys that the readers
expect; a text prompt in the same run gets no new key.
"""
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import image_prompts as ip
from test_image_prompts import MODELING, SETTINGS, WIDTH, make_card, positions_like, three, torch, write_st  # noqa: F401

LAYERS, HC, CLASSES = 2, 2, 64


def fakes(seen):
    """The pieces of Transformers that `sweep` and `stream` ask for, made up. `seen` collects what they were given."""
    nn = torch.nn

    class Entry:
        def __init__(self):
            self.keys = self.values = torch.zeros(1, 0, 4, dtype=torch.bfloat16)
            self.compressed_states, self.compression_tails = {"indexer": torch.zeros(1, 1)}, {"indexer": torch.zeros(1, 1)}

    class Cache:
        def __init__(self, config=None):
            self.layers = [Entry() for _ in range(LAYERS)]

        def get_seq_length(self):
            return self.layers[0].keys.shape[1]

    class Experts(nn.Module):
        def forward(self, hidden, index, weights):
            return hidden * 0.25

    class Layer(nn.Module):
        layer_type, ple = "full_attention", None

        def __init__(self, i):
            super().__init__()
            self.i, self.lin = i, nn.Linear(WIDTH, WIDTH, bias=False).to(torch.bfloat16)
            self.mlp = nn.Module()
            self.mlp.experts = Experts()

        def forward(self, hidden, position_embeddings, attention_mask, conv_mask, cache, ple_input_ids):
            cos, _ = position_embeddings
            n, part = hidden.shape[1], hidden[..., :WIDTH]
            seen["layers"].append((self.i, ple_input_ids.clone(), cos.clone()))
            moe = self.mlp.experts(part, torch.zeros(n, 2, dtype=torch.int64), torch.ones(n, 2, dtype=torch.bfloat16))
            entry = cache.layers[self.i]
            entry.keys = torch.cat([entry.keys, part[..., :4].clone()], 1)
            entry.values = entry.keys.clone()
            return hidden + self.lin(part + moe).repeat(1, 1, HC) * 0.1 + cos[..., :1].to(hidden.dtype)

    class Embed(nn.Module):
        def __init__(self):
            super().__init__()
            self.table = nn.Embedding(97, WIDTH).to(torch.bfloat16)

        def forward(self, ids):
            return self.table(ids % 97)

    class Rotary(nn.Module):
        def forward(self, embeds, position):
            seen["positions"].append(position.clone())
            cos = position.float().sum(0)[..., None].expand(-1, -1, 4).to(torch.bfloat16)
            return cos, cos * 0.5

    class Text(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens, self.rotary_emb = Embed(), Rotary()
            self.layers = nn.ModuleList(Layer(i) for i in range(LAYERS))
            self.hyper_connection_mixer = nn.Linear(WIDTH * HC, WIDTH, bias=False).to(torch.bfloat16)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(hc_count=HC, _experts_implementation="grouped", _attn_implementation="sdpa")
            self.model = Text()
            self.lm_head = nn.Linear(WIDTH, CLASSES, bias=False).to(torch.bfloat16)

    class Loader:
        def load(self, prefix, skip=()):
            pass

        def unload(self, prefix):
            pass

    return Model, Loader, Cache


def stub_transformers(cache):
    """The modules that reference.py imports from Transformers, with the real Qwen4MoeModel methods in the one that
    image_prompts reads them from."""
    modeling = types.ModuleType("transformers.models.qwen4_moe.modeling_qwen4_moe")
    modeling.Qwen4MoeModel = MODELING.Qwen4MoeModel
    modeling.causal_conv1d_fn = modeling.causal_conv1d_update = None
    masking = types.ModuleType("transformers.masking_utils")
    masking.create_compression_mask = lambda **kw: torch.arange(kw["inputs_embeds"].shape[1] + 1)[None]
    masking.create_recurrent_attention_mask = lambda **kw: None
    models, qwen, top = (types.ModuleType(n) for n in ("transformers.models", "transformers.models.qwen4_moe", "transformers"))
    qwen.modeling_qwen4_moe, models.qwen4_moe, top.models, top.masking_utils, top.DynamicCache = modeling, qwen, models, masking, cache
    return {"transformers": top, "transformers.models": models, "transformers.models.qwen4_moe": qwen,
            "transformers.models.qwen4_moe.modeling_qwen4_moe": modeling, "transformers.masking_utils": masking}


def read_keys(path):
    with open(path, "rb") as f:
        import struct
        head = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    head.pop("__metadata__", None)
    return set(head)


@unittest.skipIf(torch is None or MODELING is None, "SKIPPED: needs torch and Qwen4MoeModel (RLLM_HF_MODELING)")
class Stream(unittest.TestCase):
    def setUp(self):
        import reference
        self.reference = reference
        self.dir = tempfile.TemporaryDirectory()
        root = Path(self.dir.name)
        self.card = root / "card"
        make_card(self.card)
        self.prompts = three() + [{"name": "text_only", "ids": [3, 1, 4, 1, 5, 9, 2, 6]}]
        (root / "prompts.json").write_text(json.dumps(self.prompts))
        self.root = root
        # a checkpoint's config.json holds the two settings that the model's functions read
        (root / "ckpt").mkdir()
        (root / "ckpt" / "config.json").write_text(json.dumps(SETTINGS))

    def tearDown(self):
        self.dir.cleanup()

    def run_stream(self, name, images=True, keep="all", prompts=None):
        reference, seen = self.reference, {"layers": [], "positions": []}
        Model, Loader, Cache = fakes(seen)
        out = self.root / name
        out.mkdir()
        torch.manual_seed(5)
        model = Model()

        def write_report(args, report, prompts, started):
            report["run"] = {"layers": args.layers, "prompts": prompts}
            (Path(args.out) / "run.json").write_text(json.dumps(report))

        args = types.SimpleNamespace(layers=LAYERS, prompts=str(prompts or self.root / "prompts.json"), out=str(out), only="",
                                     variants=len(reference.VARIANTS), images=str(self.card) if images else None, keep=keep)
        with mock.patch.dict(sys.modules, stub_transformers(Cache)), \
                mock.patch.object(reference, "prepare", lambda layers: (model, Loader(), None, model.config)), \
                mock.patch.object(reference, "write_report", write_report), \
                mock.patch.object(reference, "plain_experts", lambda experts, hidden, index, weights, quantize: hidden * 0.25), \
                mock.patch.object(reference, "DEV", "cpu"), mock.patch.object(reference, "CKPT", str(self.root / "ckpt")), \
                contextlib.redirect_stdout(io.StringIO()) as printed, torch.inference_mode():
            reference.stream(args)
        return out, seen, printed.getvalue()

    def test_the_files_have_the_layout_of_a_text_run_and_the_second_reader_accepts_them(self):
        out, seen, printed = self.run_stream("all")
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            problems = ip.check_run(out, self.card)
        self.assertEqual(problems, [], buffer.getvalue())
        self.assertIn("IMAGE_REF_OK 3 prompts", buffer.getvalue())
        for name in ("image_first", "image_straddle", "image_two", "text_only"):
            for step in ("prefill", "decode"):
                self.assertTrue((out / name / step / "inputs.safetensors").is_file())
                self.assertTrue((out / name / step / "layer_01.safetensors").is_file())
                self.assertTrue((out / name / step / "final.safetensors").is_file())
        self.assertIn("STREAM_DONE", printed)
        self.assertEqual(printed.count("FIRST_TOKEN"), 6)  # three prompts, two steps

    def test_a_text_prompt_in_the_same_run_gets_no_new_key_and_no_new_field(self):
        out, *_ = self.run_stream("all")
        for step in ("prefill", "decode"):
            self.assertEqual(read_keys(out / "text_only" / step / "inputs.safetensors"), {"input_ids", "embeds", "cos", "sin", "mask"})
        report = json.loads((out / "run.json").read_text())
        text = next(p for p in report["run"]["prompts"] if p["name"] == "text_only")
        self.assertEqual(set(text), {"name", "ids"})
        self.assertEqual(set(report["first_token"]), {"image_first", "image_straddle", "image_two"})
        self.assertEqual(set(report["images"]["prompts"]), {"image_first", "image_straddle", "image_two"})
        image = next(p for p in report["run"]["prompts"] if p["name"] == "image_two")
        self.assertEqual({"name", "ids", "images", "rope_delta"}, set(image))
        self.assertIsInstance(image["rope_delta"], int)

    def test_a_run_without_images_is_the_run_as_before(self):
        out, seen, _ = self.run_stream("plain", images=False, prompts=self._text_only())
        self.assertEqual(read_keys(out / "p" / "prefill" / "inputs.safetensors"), {"input_ids", "embeds", "cos", "sin", "mask"})
        report = json.loads((out / "run.json").read_text())
        self.assertNotIn("first_token", report)
        self.assertNotIn("images", report)
        # one dimension: the three axes are the same index
        first = seen["positions"][0]
        self.assertTrue(torch.equal(first, torch.arange(8).view(1, 1, -1).expand(3, 1, -1)))

    def test_a_long_text_prompt_keeps_the_plain_diff_and_the_full_logits(self):
        path = self.root / "long.json"
        path.write_text(json.dumps([{"name": "p", "ids": [(7 * i) % 90 for i in range(self.reference.MANY_ROWS + 20)]}]))
        with mock.patch.object(self.reference, "diff_rows", side_effect=AssertionError("diff_rows used for a text prompt")):
            out, *_ = self.run_stream("long", images=False, prompts=path)
        report = json.loads((out / "run.json").read_text())
        self.assertTrue(any("logits_all" in e for e in report["logits"] if e["prompt"] == "p"))

    def _text_only(self):
        path = self.root / "text.json"
        path.write_text(json.dumps([{"name": "p", "ids": [3, 1, 4, 1, 5, 9, 2, 6]}]))
        return path

    def test_the_layers_get_the_vectors_the_three_axis_positions_and_the_ids_of_the_pads(self):
        out, seen, _ = self.run_stream("all")
        straddle = three()[1]
        n = len(straddle["ids"])
        want = positions_like(straddle["ids"], straddle["images"])
        # every run of the prompt got the same positions in its prefill, and the cached step got index + delta
        mine = [p for p in seen["positions"] if p.shape[-1] == n and p.shape[1] == 1]
        self.assertTrue(len(mine) >= 7)
        for p in mine:
            self.assertTrue(np.array_equal(p[:, 0].numpy(), want))
        delta = int(want.max()) + 1 - n
        later = [p for p in seen["positions"] if p.shape[-1] == 1]
        self.assertTrue(any(p[:, 0, 0].tolist() == [n + delta] * 3 for p in later))
        # the uncached recheck has one token more, and the position of it follows from the prompt
        again = [p for p in seen["positions"] if p.shape[-1] == n + 1]
        self.assertEqual(len(again), 1)
        self.assertEqual(again[0][:, 0, -1].tolist(), [n + delta] * 3)
        self.assertTrue(np.array_equal(again[0][:, 0, :n].numpy(), want))
        # the PLE branch still gets the ids of the file, the pads included
        pads = [ids for i, ids, _ in seen["layers"] if ids.shape[-1] == n and (ids == ip.IMAGE_PAD).any()]
        self.assertTrue(pads and all(torch.equal(i, torch.tensor([straddle["ids"]])) for i in pads))

    def test_what_the_prefill_file_holds_is_what_entered_the_layers(self):
        out, seen, _ = self.run_stream("all")
        straddle = three()[1]
        images = ip.Images(straddle["ids"], straddle["images"], self.card)
        got = ip.read_safetensors(out / "image_straddle" / "prefill" / "inputs.safetensors",
                                  ["embeds", "cos", "sin", "positions", "rope_delta"])
        rows = images.rows()
        self.assertTrue(np.array_equal(got["embeds"][0][rows], images.all_vectors()))
        n = len(straddle["ids"])
        cos = [c for i, ids, c in seen["layers"] if i == 0 and c.shape[1] == n][0]
        self.assertTrue(np.array_equal(got["cos"].view(np.int16), cos.view(torch.int16).numpy()))
        sixth = ip.read_safetensors(out / "image_straddle" / "prefill" / "final.safetensors", ["logits"])["logits"]
        self.assertEqual(sixth.shape, (1, n, CLASSES) if sixth.ndim == 3 else (n, CLASSES))  # all positions, as first_token.rs needs

    def test_many_rows_take_the_chunked_diff_and_the_same_numbers_as_the_plain_one(self):
        out, *_ = self.run_stream("all")
        report = json.loads((out / "run.json").read_text())
        rows = [e for e in report["logits"] if e["prompt"] == "image_straddle" and e["step"] == "prefill" and e["variant"] == "alt"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["same_token_at"][1], len(three()[1]["ids"]))
        self.assertGreater(len(three()[1]["ids"]), self.reference.MANY_ROWS)
        self.assertIn("rel_l2", rows[0]["logits_all"])

    def test_keep_layers_saves_less_and_still_has_what_the_second_reader_needs(self):
        out, *_ = self.run_stream("lean", keep="layers")
        self.assertEqual({k for k in read_keys(out / "image_two" / "prefill" / "layer_01.safetensors") if not k.startswith("cache.")},
                         {"layers.1.out"})
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            self.assertEqual(ip.check_run(out, self.card), [])

    def test_prompts_with_images_and_no_card_are_refused_and_so_is_a_card_without_images(self):
        with self.assertRaises(SystemExit) as e:
            self.run_stream("a", images=False)
        self.assertIn("has images", str(e.exception))
        with self.assertRaises(SystemExit) as e:
            self.run_stream("b", prompts=self._text_only())
        self.assertIn("no prompt has images", str(e.exception))

    def test_a_vector_count_that_does_not_match_the_grid_stops_the_run_before_a_layer(self):
        make_card(self.card, short="text")
        with self.assertRaises(ValueError):
            self.run_stream("c")


if __name__ == "__main__":
    if torch is None or MODELING is None:
        print("SKIPPED: needs torch and Qwen4MoeModel")
    unittest.main(verbosity=2)
