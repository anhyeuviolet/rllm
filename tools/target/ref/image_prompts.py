"""Prompts with images for the text reference. numpy and the standard library only:
`reference.py stream` uses it, and the tests of it run where there is no torch.

  image_prompts.py make-prompts <card> <out.json>    the ids of the three prompts, with the tokenizer of /ckpt
  image_prompts.py check <run dir> <card>            what `reference.py stream --images <card>` left, read by a second reader

The reference that replay-images.sh reads takes three steps in the reference image (Dockerfile here), started as
run-ref.sh starts it, with <card> on /card and the results on /out; the second one needs the card, the others do not:
  image_prompts.py make-prompts /card /out/prompts.json
  reference.py stream --prompts /out/prompts.json --out /out/ref --images /card --keep all
  image_prompts.py check /out/ref /card
Then copy tolerance.json of the text reference to /out/ref: it is not measured again.

<card> is what `vision.py make` left (~/rllm/vision-kit/ref/card): per image a folder with `pixels.safetensors`
(`grid_thw`) and `merger.safetensors` (`out`, the vectors of the encoder, BF16, one per token). Those vectors are
what enters the text model, so the text reference starts from exactly the output of the encoder reference.

Where things come from:
  vectors    the card, byte for byte. Their count must be what the grid says (h * w / 4 for one frame).
  positions  never made here. OfficialModel calls the methods of Transformers' Qwen4MoeModel (get_rope_index,
             get_vision_position_ids and compute_3d_position_ids, the one its forward calls) on a stand-in
             `self` that holds the two settings they read. The image rows of the embeddings go in through
             get_placeholder_mask and masked_scatter, as that forward does.

The prompt file is the list of witness.py's ({name, ids}), and a prompt with images has also
  images: [{image: name in the card, start: index of its first <|image_pad|>, grid_thw, tokens}]
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import types
from pathlib import Path

import numpy as np

IMAGE_PAD, VISION_START, VISION_END = 248056, 248053, 248054
MERGE = 2  # spatial_merge_size: 2 x 2 patches make one token
BOUNDARY = 2048  # a chunk of the engine
NAMES = ("image_first", "image_straddle", "image_two")
DTYPES = {"BF16": "<u2", "F16": "<f2", "F32": "<f4", "I64": "<i8", "I32": "<i4", "U8": "u1"}


# --- safetensors, without the library ----------------------------------------------------------


def read_safetensors(path, names=None):
    """{name: array}. BF16 comes as uint16, the bits. Names that the file stores as aliases are followed."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(size))
        alias = json.loads(head.pop("__metadata__", {}).get("alias", "{}"))
        out = {}
        for name in head if names is None else names:
            entry = head.get(alias.get(name, name))
            if entry is None:
                raise KeyError(f"{path}: no tensor {name}")
            begin, end = entry["data_offsets"]
            f.seek(8 + size + begin)
            out[name] = np.frombuffer(f.read(end - begin), DTYPES[entry["dtype"]]).reshape(entry["shape"])
    return out


# --- the grid and the vectors ------------------------------------------------------------------


def tokens_of(grid):
    """How many <|image_pad|> a grid (T, H, W) of patches takes."""
    t, h, w = grid
    if min(t, h, w) < 1 or h % MERGE or w % MERGE:
        raise ValueError(f"grid {list(grid)}: the sides must be positive and a multiple of {MERGE}")
    return t * (h // MERGE) * (w // MERGE)


def check_vectors(name, grid, vectors):
    want = tokens_of(grid)
    if vectors.ndim != 2 or vectors.shape[0] != want:
        raise ValueError(f"image {name}: {vectors.shape[0] if vectors.ndim else 0} vectors for a grid {list(grid)} "
                         f"that takes {want} tokens")


def card_image(card, name):
    """The grid and the vectors of one image of the card."""
    folder = Path(card) / name
    if not (folder / "merger.safetensors").is_file():
        raise ValueError(f"image {name}: no output of the encoder in {card} (an image that vision.py only drew, "
                         "like `over`, has none)")
    grid = [int(v) for v in read_safetensors(folder / "pixels.safetensors", ["grid_thw"])["grid_thw"]]
    vectors = read_safetensors(folder / "merger.safetensors", ["out"])["out"]
    check_vectors(name, grid, vectors)
    return {"name": name, "grid_thw": grid, "tokens": vectors.shape[0], "vectors": vectors,
            "vectors_sha256": hashlib.sha256(vectors.tobytes()).hexdigest()}


def card_grids(card):
    """{name: grid_thw} of every image of the card that has vectors."""
    return {p.parent.name: [int(v) for v in read_safetensors(p.parent / "pixels.safetensors", ["grid_thw"])["grid_thw"]]
            for p in sorted(Path(card).glob("*/merger.safetensors"))}


# --- an image in a prompt ----------------------------------------------------------------------


def kinds_of(ids):
    """mm_token_type_ids as the processor gives them: 1 on <|image_pad|>, 0 elsewhere."""
    return [int(i == IMAGE_PAD) for i in ids]


def check_prompt(ids, entries):
    """Each image is <|vision_start|>, its pads, <|vision_end|>, in order, and no pad is outside an image."""
    after = 0
    for nth, e in enumerate(entries):
        start, n = e["start"], e["tokens"]
        if start < max(1, after) or start + n >= len(ids):
            raise ValueError(f"image {nth} ({e['image']}): rows {start}..{start + n} do not fit the prompt of {len(ids)} "
                             f"after {after}")
        if ids[start - 1] != VISION_START or ids[start + n] != VISION_END:
            raise ValueError(f"image {nth} ({e['image']}): not wrapped by <|vision_start|> and <|vision_end|>")
        if any(i != IMAGE_PAD for i in ids[start:start + n]):
            raise ValueError(f"image {nth} ({e['image']}): {n} tokens from {start} are not all <|image_pad|>")
        after = start + n + 1
    pads = sum(1 for i in ids if i == IMAGE_PAD)
    if pads != sum(e["tokens"] for e in entries):
        raise ValueError(f"{pads} <|image_pad|> in the prompt, and the images take {sum(e['tokens'] for e in entries)}")


class Images:
    """The images of one prompt, with their vectors from the card. Refuses a prompt whose pads, grids and
    vectors do not agree."""

    def __init__(self, ids, entries, card):
        self.ids, self.entries, self.vectors, self.grids = list(ids), [], [], []
        for e in entries:
            image = card_image(card, e["image"])
            if "grid_thw" in e and list(e["grid_thw"]) != image["grid_thw"]:
                raise ValueError(f"image {e['image']}: the prompt says grid {e['grid_thw']}, the card {image['grid_thw']}")
            if "tokens" in e and e["tokens"] != image["tokens"]:
                raise ValueError(f"image {e['image']}: the prompt has {e['tokens']} tokens, the card {image['tokens']} vectors")
            self.entries.append({"image": e["image"], "start": e["start"], "tokens": image["tokens"],
                                 "grid_thw": image["grid_thw"], "vectors_sha256": image["vectors_sha256"]})
            self.vectors.append(image["vectors"])
            self.grids.append(image["grid_thw"])
        check_prompt(self.ids, self.entries)

    def rows(self):
        """The rows of the prompt that hold vectors, in the order of the vectors."""
        return [r for e in self.entries for r in range(e["start"], e["start"] + e["tokens"])]

    def all_vectors(self):
        return np.concatenate(self.vectors) if self.vectors else np.zeros((0, 0), np.uint16)


def splice_rows(embeds, ids, vectors):
    """embeds [n, width] with the rows of the <|image_pad|> replaced by the vectors in order (what masked_scatter
    does). A count that does not match is refused, as get_placeholder_mask does."""
    rows = [i for i, token in enumerate(ids) if token == IMAGE_PAD]
    stack = np.concatenate(vectors) if vectors else np.zeros((0, embeds.shape[1]), embeds.dtype)
    if len(rows) != stack.shape[0] or (rows and stack.shape[1] != embeds.shape[1]):
        raise ValueError(f"image tokens and image features do not match: {len(rows)} tokens, {stack.shape[0]} features")
    out = embeds.copy()
    out[rows] = stack
    return out


# --- what an image does to a run ---------------------------------------------------------------


class RunImages:
    """The images of one run, for `sweep`. `scatter(ids, embeds)` and `rope(step, ids, embeds, cache)` are the
    model's (OfficialModel); what they return is passed on unchanged. A cached step has no image to put in:
    it only asks for its positions, which are the index plus the delta of the prefill."""

    def __init__(self, images, scatter, rope, convert, delta):
        self.images, self.scatter, self.rope, self.convert, self.delta = images, scatter, rope, convert, delta

    def begin(self, step, ids, embeds, cache):
        if step != "decode":
            embeds = self.scatter(ids, embeds)
        return embeds, self.rope(step, ids, embeds, cache)

    def saved(self, step, position):
        """What `inputs.safetensors` holds beside the text run's keys."""
        out = {"positions": self.convert(position[:, 0], False)}
        if step == "prefill":
            rows = self.images.rows()
            out |= {"image_embeds": self.convert(self.images.all_vectors(), True),
                    "image_rows": self.convert(np.array(rows, np.int64), False),
                    "grid_thw": self.convert(np.array(self.images.grids, np.int64), False),
                    "image_starts": self.convert(np.array([e["start"] for e in self.images.entries], np.int64), False)}
        if self.delta() is not None:
            out["rope_delta"] = self.convert(np.array([self.delta()], np.int64), False)
        return out


class OfficialModel:
    """Transformers' own methods of Qwen4MoeModel on a `self` that holds what they read:
    config.image_token_id, video_token_id, vision_config.spatial_merge_size and rope_deltas.
    One per run: compute_3d_position_ids keeps the delta of the prefill in `rope_deltas`.
    `modeling` is modeling_qwen4_moe; tests give a module that has the same methods."""

    METHODS = ("get_vision_position_ids", "get_rope_index", "compute_3d_position_ids", "get_placeholder_mask")

    def __init__(self, settings, modeling=None):
        if modeling is None:
            from transformers.models.qwen4_moe import modeling_qwen4_moe as modeling
        merge = settings["vision_config"]["spatial_merge_size"]
        if merge != MERGE or settings.get("image_token_id", IMAGE_PAD) != IMAGE_PAD:
            raise ValueError(f"the checkpoint says merge {merge}, image token {settings.get('image_token_id')}")
        config = types.SimpleNamespace(
            image_token_id=IMAGE_PAD, video_token_id=settings.get("video_token_id", -1),
            vision_config=types.SimpleNamespace(spatial_merge_size=merge))
        self.holder = types.SimpleNamespace(config=config, rope_deltas=None)
        for name in self.METHODS:
            setattr(self.holder, name, types.MethodType(getattr(modeling.Qwen4MoeModel, name), self.holder))

    def delta(self):
        d = self.holder.rope_deltas
        return None if d is None else int(d.flatten()[0])

    def positions(self, ids, embeds, cache, grids=None, kinds=None):
        """(3, 1, n) as the forward of the model gets them. For a cached step `grids` and `kinds` are None."""
        position = self.holder.compute_3d_position_ids(
            input_ids=ids.cpu(), inputs_embeds=embeds, image_grid_thw=grids, attention_mask=None, cache=cache,
            mm_token_type_ids=kinds)
        if position is None:
            raise ValueError("the model's own function gave no 3-axis positions")
        return position.to(embeds.device)

    def scatter(self, ids, embeds, features):
        features = features.to(embeds.device, embeds.dtype)
        mask, _ = self.holder.get_placeholder_mask(ids, inputs_embeds=embeds, image_features=features)
        return embeds.masked_scatter(mask, features)


def torch_run(images, settings, device, modeling=None):
    """The RunImages of one run of reference.py, on the model's own functions."""
    import torch

    model = OfficialModel(settings, modeling)
    vectors = torch.from_numpy(images.all_vectors().view(np.int16).copy()).view(torch.bfloat16)
    grids = torch.tensor(images.grids, dtype=torch.int64)

    def rope(step, ids, embeds, cache):
        if step == "decode":
            return model.positions(ids, embeds, cache)
        kinds = (ids.cpu() == IMAGE_PAD).to(torch.int32)
        return model.positions(ids, embeds, cache, grids, kinds)

    def convert(array, bf16):
        if isinstance(array, torch.Tensor):
            return array.to(torch.int64)
        value = torch.from_numpy(np.ascontiguousarray(array.view(np.int16) if bf16 else array))
        return value.view(torch.bfloat16) if bf16 else value

    return RunImages(images, lambda ids, embeds: model.scatter(ids, embeds, vectors.to(device)), rope, convert, model.delta)


# --- the three prompts -------------------------------------------------------------------------


def choose(grids, low, high, avoid=()):
    """The image of the card with the fewest tokens in [low, high] whose grid is not square, so that a swap of
    the height and the width in the positions shows."""
    pool = sorted((tokens_of(g), name) for name, g in grids.items()
                  if name not in avoid and g[1] != g[2] and low <= tokens_of(g) <= high)
    if not pool:
        raise ValueError(f"no image of the card has between {low} and {high} tokens and a grid that is not square")
    return pool[0][1]


def straddle_start(tokens, width, boundary=BOUNDARY):
    """Where an image of `tokens` tokens (`width` tokens in a row) starts so that the boundary of a chunk falls
    inside it, in the middle of a row and not on a group of four."""
    start = boundary - tokens // 2 - 3
    while (boundary - start) % width == 0 or start % 4 == 0:
        start -= 1
    assert start < boundary < start + tokens
    return start


def layout(head, pieces, tail, grids):
    """ids and image entries of a prompt: `pieces` are ("ids", [...]) and ("image", name)."""
    ids, entries = list(head), []
    for kind, value in pieces:
        if kind == "ids":
            ids += value
        else:
            n = tokens_of(grids[value])
            ids.append(VISION_START)
            entries.append({"image": value, "start": len(ids), "grid_thw": list(grids[value]), "tokens": n})
            ids += [IMAGE_PAD] * n + [VISION_END]
    return ids + list(tail), entries


def build_prompts(head, tail, words, grids):
    """The three prompts. head and tail are the ids of the chat template around the user's text; words has the ids
    of "describe", "compare", "second" and a long "filler"; grids is {name: grid_thw} of the card."""
    small = choose(grids, 16, 128)
    other = choose(grids, 129, 1024, avoid=(small,))
    big = choose(grids, 256, 1024)
    start = straddle_start(tokens_of(grids[big]), grids[big][2] // MERGE)
    fill = start - 1 - len(head)
    if fill < 0 or len(words["filler"]) < fill:
        raise ValueError(f"the image must start at {start}: {fill} filler tokens needed, {len(words['filler'])} given")
    plans = {
        "image_first": [("image", small), ("ids", words["describe"])],
        "image_straddle": [("ids", words["filler"][:fill]), ("image", big), ("ids", words["describe"])],
        "image_two": [("ids", words["compare"]), ("image", small), ("ids", words["second"]), ("image", other),
                      ("ids", words["describe"])],
    }
    out = []
    for name, pieces in plans.items():
        ids, entries = layout(head, pieces, tail, grids)
        out.append({"name": name, "ids": ids, "images": entries})
    cut = out[1]["images"][0]
    assert cut["start"] < BOUNDARY < cut["start"] + cut["tokens"]
    return out


# --- near ties ---------------------------------------------------------------------------------


def first_tokens(run_dir, names):
    """Per prompt and step (prefill is the first token): the token of the base run, and whether it is a near tie by
    the rule of margins.py (the margin must exceed twice the largest change of it under `emulated` and `alt`),
    the rule the text reference has. Needs run.json of a run with all variants."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import margins

    report = json.loads(Path(run_dir, "run.json").read_text())
    variants = {e["variant"] for e in report["logits"]}
    judged = {"emulated", "alt"} <= variants
    near = margins.margins(run_dir) if judged else {}
    out = {}
    for e in report["logits"]:
        if e["variant"] != "base" or e["step"] == "full" or e["prompt"] not in names:
            continue
        entry = {"token": e["token"], "gap": e["gap"], "top": e["top"][:5]}
        if judged:
            m = near[e["prompt"], e["step"]]
            entry |= {"margin": m["margin"], "change": m["change"], "near_tie": not m["clear"]}
        else:
            entry |= {"near_tie": None, "why": "emulated and alt were not run: cannot tell"}
        out.setdefault(e["prompt"], {})[e["step"]] = entry
    return out


# --- what a run left ---------------------------------------------------------------------------


def check_positions(positions, entries, total):
    """Facts of the three axes that hold whoever made them (get_vision_position_ids): text rows are equal on all
    axes; an image has its start on T, and H and W count its rows and columns from it. Nothing here makes positions."""
    problems = []
    if positions.shape != (3, total):
        return [f"positions have shape {positions.shape}, not (3, {total})"]
    inside = np.zeros(total, bool)
    for e in entries:
        a, n = e["start"], e["tokens"]
        _, h, w = e["grid_thw"]
        inside[a:a + n] = True
        base = int(positions[0, a])
        want = np.stack([np.full(n, base), base + np.repeat(np.arange(h // MERGE), w // MERGE),
                         base + np.tile(np.arange(w // MERGE), h // MERGE)])
        if not np.array_equal(positions[:, a:a + n], want):
            problems.append(f"image at {a}: the three axes are not T={base}, H=row, W=column from it")
    text = ~inside
    if not (positions[0, text] == positions[1, text]).all() or not (positions[0, text] == positions[2, text]).all():
        problems.append("a text row has different positions on the three axes")
    if int(positions.max()) >= total:
        problems.append(f"a position {int(positions.max())} is not below the {total} tokens")
    return problems


def check_run(run_dir, card):
    """The second reader of a run of reference.py with images. Prints a line per fact; returns the problems."""
    run_dir = Path(run_dir)
    report = json.loads((run_dir / "run.json").read_text())
    problems, judged = [], 0
    for p in report["run"]["prompts"]:
        if not p.get("images"):
            continue
        name, ids, found = p["name"], p["ids"], []
        total = len(ids)

        def need(ok, what):
            if not ok:
                found.append(what)
        try:
            images = Images(ids, p["images"], card)
        except ValueError as e:
            problems.append(f"{name}: {e}")
            continue
        wanted = images.all_vectors()
        got = read_safetensors(run_dir / name / "prefill" / "inputs.safetensors", [
            "input_ids", "embeds", "positions", "cos", "sin", "rope_delta", "image_embeds", "image_rows", "grid_thw", "image_starts"])
        need(got["input_ids"].tolist() == [ids], "input_ids differ from the prompt")
        need(got["embeds"].shape == (1, total, wanted.shape[1]), f"embeds have shape {got['embeds'].shape}")
        if got["embeds"].shape == (1, total, wanted.shape[1]):
            need(np.array_equal(got["embeds"][0][images.rows()], wanted), "the embeddings of the image rows are not the card's vectors")
        need(np.array_equal(got["image_embeds"], wanted), "image_embeds are not the card's vectors")
        need(got["image_rows"].tolist() == images.rows(), "image_rows are not the rows of the pads")
        need(got["grid_thw"].tolist() == images.grids, "grid_thw differs from the card's")
        need(got["image_starts"].tolist() == [e["start"] for e in images.entries], "image_starts differ")
        found += check_positions(got["positions"], images.entries, total)
        delta = int(got["positions"].max()) + 1 - total
        need(got["rope_delta"].tolist() == [delta] and p.get("rope_delta") == delta,
             f"rope_delta is {got['rope_delta'].tolist()} in the file, {p.get('rope_delta')} in run.json, {delta} by the positions")
        need(got["cos"].shape[-2] == total and got["sin"].shape[-2] == total, "cos or sin do not have one row for every token")
        later = read_safetensors(run_dir / name / "decode" / "inputs.safetensors", ["input_ids", "positions", "rope_delta"])
        token = report["first_token"][name]["prefill"]["token"]
        need(later["input_ids"].tolist() == [[token]], "the cached step does not take the first token")
        at = total + delta
        need(later["positions"].tolist() == [[at], [at], [at]] and later["rope_delta"].tolist() == [delta],
             f"the cached step is at {later['positions'].tolist()}, not {at} on three axes")
        judged += 1
        problems += [f"{name}: {f}" for f in found]
        print("FAIL" if found else "PASS", name, f"{total} tokens", [(e["image"], e["start"], e["tokens"]) for e in images.entries])
    if not judged:
        problems.append("no prompt with images in run.json")
    for name, steps in report.get("first_token", {}).items():
        for step, e in steps.items():
            print(f"FIRST_TOKEN {name} {step} token {e['token']} gap {e['gap']:.4f} "
                  f"{'NEAR_TIE' if e['near_tie'] else 'near tie unknown' if e['near_tie'] is None else 'clear'}")
    for line in problems:
        print("PROBLEM", line)
    print("IMAGE_REF_OK" if not problems else "IMAGE_REF_BAD", judged, "prompts")
    return problems


# --- the commands ------------------------------------------------------------------------------

CKPT = os.environ.get("CKPT", "/ckpt")
FILLER = "Kho sơn Hà Nội còn một trăm hai mươi thùng, kho Hồ Chí Minh còn ba mươi thùng. "


def make_prompts(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CKPT, trust_remote_code=True)

    def ids(text):
        return list(tok(text, add_special_tokens=False)["input_ids"])

    for text, want in (("<|vision_start|>", VISION_START), ("<|image_pad|>", IMAGE_PAD), ("<|vision_end|>", VISION_END)):
        assert ids(text) == [want], (text, ids(text), want)
    mark = "@@IMAGE@@"
    whole = tok.apply_chat_template([{"role": "user", "content": mark}], tokenize=False, add_generation_prompt=True,
                                    enable_thinking=False)
    assert whole.count(mark) == 1, whole
    before, after = whole.split(mark)
    print("template before the user's text:", repr(before), "| after:", repr(after))
    words = {"describe": ids("Mô tả ảnh này trong một câu."), "compare": ids("So sánh hai ảnh. Ảnh thứ nhất:"),
             "second": ids(" Ảnh thứ hai:"), "filler": ids(FILLER * 400)}
    prompts = build_prompts(ids(before), ids(after), words, card_grids(args.card))
    # Every image must be one the card holds with vectors, and the grids must agree.
    for p in prompts:
        Images(p["ids"], p["images"], args.card)
        print(p["name"], len(p["ids"]), "tokens", [(e["image"], e["start"], e["tokens"], e["grid_thw"]) for e in p["images"]])
    Path(args.out).write_text(json.dumps(prompts), encoding="utf-8")
    print("IMAGE_PROMPTS_OK", len(prompts))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("make-prompts")
    make.add_argument("card")
    make.add_argument("out")
    check = commands.add_parser("check")
    check.add_argument("run")
    check.add_argument("card")
    args = parser.parse_args()
    if args.command == "make-prompts":
        make_prompts(args)
        return 0
    return 1 if check_run(args.run, args.card) else 0


if __name__ == "__main__":
    sys.exit(main())
