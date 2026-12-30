"""Second token gate. Run twice in independent processes on the 5070 Ti.

Every step records how far the distance between the two best tokens moves under each of the
two other valid computations of reference.py, `alt` and `emulated`, and the token each of them
puts first, which may be neither of the two. Tokens that differ from vLLM are listed with the
same record; judging them is left to check_second.py.
"""
import json
from pathlib import Path
import sys

import torch
from transformers import DynamicCache
from transformers.masking_utils import create_compression_mask, create_recurrent_attention_mask
from safetensors.torch import save_file
import reference as ref


class Layers:
    """Keep packed checkpoint tensors in host memory between GPU sweeps."""
    def __init__(self):
        self.model, self.loader, ckpt, self.config = ref.prepare(40)
        self.table = ref.MappedTable(ckpt, ref.ngram_ids.PREFIX + "ngram_embedding.")
        self.host = {}

    def run(self, prompt, variant, ids):
        return ref.Run(prompt, variant, torch.tensor([ids], device=ref.DEV), DynamicCache(config=self.config))

    def begin(self, run):
        text = self.model.model
        embeds = text.embed_tokens(run.ids)
        past = run.cache.get_seq_length()
        pos = (torch.arange(embeds.shape[1], device=ref.DEV) + past).view(1, 1, -1).expand(3, 1, -1)
        args = dict(config=self.config, inputs_embeds=embeds, attention_mask=None, cache=run.cache)
        run.mask = create_compression_mask(**args)
        assert create_recurrent_attention_mask(**args) is None
        run.position = text.rotary_emb(embeds, pos)
        run.hidden = embeds.repeat(1, 1, self.config.hc_count)

    def load(self, i):
        prefix = f"model.layers.{i}."
        if i not in self.host:
            self.host[i] = {key: self.loader.tensor(key).cpu() for key in self.loader.meta
                            if key.startswith(prefix) and "ngram_embedding." not in key}
        for key, value in self.host[i].items():
            ref.set_tensor(self.model, key, value.to(ref.DEV))
        layer = self.model.model.layers[i]
        if layer.ple is not None:
            layer.ple.ple_embedding.ngram_embedding = self.table
        return layer

    def sweep(self, runs, all_positions=False):
        for r in runs:
            self.begin(r)
        for i in range(40):
            layer = self.load(i)
            for r in runs:
                with ref.variant(r.variant, self.model):
                    r.hidden = layer(r.hidden, position_embeddings=r.position, attention_mask=r.mask,
                                     conv_mask=None, cache=r.cache, ple_input_ids=r.ids)
            self.loader.unload(f"model.layers.{i}.")
        for r in runs:
            with ref.variant(r.variant, self.model):
                hidden = self.model.model.hyper_connection_mixer(r.hidden)
                logits = self.model.lm_head(hidden)[0]
                assert logits.shape == (r.ids.shape[1], 248320) and torch.isfinite(logits).all()
                r.logits = (logits if all_positions else logits[-1:]).cpu()


VARIANTS = ("base", "alt", "emulated")


def measure(base, alt, emulated):
    """One record per position: the chosen token, its lead, and both changes of that lead."""
    rows = []
    for a, e in zip(classify(base, alt), classify(base, emulated)):
        assert (a["id"], a["gap"]) == (e["id"], e["gap"])
        rows.append({"id": a["id"], "gap": a["gap"], "alt": a["change"], "emulated": e["change"],
                     "alt_id": a["other"], "emulated_id": e["other"]})
    return rows


def near(row, variants=("alt", "emulated")):
    """The near-tie rule, see check_second.py."""
    return any(row["gap"] <= 2 * row[v] or row[f"{v}_id"] != row["id"] for v in variants)


def classify(base, alt):
    a = base.float()
    b = alt.float()
    top = a.topk(2, dim=-1)
    gap = top.values[:, 0] - top.values[:, 1]
    other = b.gather(1, top.indices)
    delta = (gap - (other[:, 0] - other[:, 1])).abs()
    return [{"id": token, "gap": g, "change": d, "other": o}
            for token, g, d, o in zip(a.argmax(-1).tolist(), gap.tolist(), delta.tolist(), b.argmax(-1).tolist())]


@torch.inference_mode()
def main(out):
    torch.manual_seed(0)
    torch.set_num_threads(4)
    prompts = {p["name"]: p["ids"] for p in json.loads(Path("/gold/prompts.json").read_text())}
    witness = json.loads(Path("/witness/witness64-0.json").read_text())
    assert witness == json.loads(Path("/witness/witness64-1.json").read_text())
    assert len(prompts) == 8 and prompts.keys() == witness.keys()
    assert all(len(ids) == 64 for ids in witness.values())
    engine = Layers()
    result = {name: {"ids": ids, "greedy": []} for name, ids in prompts.items()}
    runs = [engine.run(name, v, ids) for name, ids in prompts.items() for v in VARIANTS]
    differs = []
    for step in range(64):
        engine.sweep(runs)
        selected = {}
        for base, alt, emulated in zip(runs[::3], runs[1::3], runs[2::3]):
            name = base.prompt
            record = measure(base.logits, alt.logits, emulated.logits)[0]
            result[name]["greedy"].append(record)
            if step in (0, 1, 15, 31, 63):
                selected[name] = base.logits[0].clone()
            if step < 2:
                from gate import saved
                part = ("prefill", "decode")[step]
                old = saved(f"/gold/{name}/{part}/final.safetensors", "logits")[-1]
                assert torch.equal(old.view(torch.uint8), base.logits[0].view(torch.uint8)), (name, part, "old logits")
            # After the first difference the two sequences are different texts.
            if record["id"] != witness[name][step] and name not in {d["prompt"] for d in differs}:
                differs.append({"prompt": name, "step": step, "vllm": witness[name][step], **record})
            base.ids = alt.ids = emulated.ids = torch.tensor([[record["id"]]], device=ref.DEV)
        if selected:
            save_file(selected, out / f"logits-{step:02}.safetensors")
        (out / "tokens.json").write_text(json.dumps(result, indent=1))
        print("greedy", step + 1, flush=True)
    runs = [engine.run(name, v, ids + [x["id"] for x in result[name]["greedy"]])
            for name, ids in prompts.items() for v in VARIANTS]
    engine.sweep(runs, True)
    for base, alt, emulated in zip(runs[::3], runs[1::3], runs[2::3]):
        result[base.prompt]["forced"] = measure(base.logits, alt.logits, emulated.logits)
    (out / "tokens.json").write_text(json.dumps(result, indent=1))
    (out / "differs.json").write_text(json.dumps(differs, indent=1))
    print("first difference from vLLM per prompt:", json.dumps(differs))
    print("TOKENS_RECORDED", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
