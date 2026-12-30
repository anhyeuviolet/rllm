"""row_reference.py <run dir> <new dir>: the reference, reading every prompt one token at a time.

The same model code, weights, prompts and decode tokens as the finished run; only the number of
rows per call differs. Writes the tensors that rllm-replay-rows reads, in the layout of the run.
run.json and tolerance.json are copied as they are. Run in the container of run-ref.sh, with both
directories mounted; the files of the accepted run are listed in 20261215-0558-rows.sha256.
"""
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
import ngram_ids  # noqa: E402
import reference as ref  # noqa: E402
from tolerance import Saved  # noqa: E402

KEEP = ("linear_attn.in.0", "linear_attn.out", "self_attn.in.0", "self_attn.out.0",
        "attn_hyper_connection.in.0", "attn_hyper_connection.out.0", "attn_hyper_connection.out.2",
        "mlp_hyper_connection.in.0", "mlp_hyper_connection.out.0", "mlp_hyper_connection.out.2",
        "mlp.in.0", "mlp.out", "mlp.gate.out.0", "mlp.gate.out.2", "mlp.experts.out",
        "mlp.shared_expert.out", "mlp.shared_expert_gate.out", "ple.ple_embedding.out",
        "ple.norm_query.in.0", "ple.out", "out")


class Watch:
    def __init__(self, root, prefix, keep=None):
        self.prefix, self.keep, self.got, self.handles = prefix, keep, {}, []
        for name, module in root.named_modules():
            def hook(_, args, output, name=name):
                self.put(f"{name}.in".lstrip("."), args)
                self.put(f"{name}.out".lstrip("."), output)
            self.handles.append(module.register_forward_hook(hook))

    def put(self, key, value):
        if isinstance(value, torch.Tensor):
            if self.keep is None or key in self.keep:
                self.got.setdefault(f"{self.prefix}.{key}", []).append(value.detach().cpu())
        elif isinstance(value, (tuple, list)):
            for i, v in enumerate(value):
                self.put(f"{key}.{i}", v)

    def close(self):
        for h in self.handles:
            h.remove()


def join(parts):
    return torch.cat(parts, 1 if parts[0].ndim >= 3 else 0).contiguous()


def save(path, tensors):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({k: v.cpu().contiguous().clone() for k, v in tensors.items()}, path + ".safetensors",
              metadata={"alias": "{}"})


def split(got, n):
    """The rows of the prompt, and the row of the cached step."""
    for parts in got.values():
        assert len(parts) == n + 1, len(parts)
    return {k: join(v[:n]) for k, v in got.items()}, {k: v[n] for k, v in got.items()}


def main():
    from transformers import DynamicCache
    from transformers.masking_utils import create_compression_mask

    run_dir, out = sys.argv[1:]
    report = json.load(open(f"{run_dir}/run.json"))
    layers = report["run"]["layers"]
    model, loader, ckpt, config = ref.prepare(layers)
    text = model.model
    table = ref.MappedTable(ckpt, ngram_ids.PREFIX + "ngram_embedding.")
    for name in ("run.json", "tolerance.json"):
        shutil.copy(f"{run_dir}/{name}", f"{out}/{name}")
    types = [text.layers[i].layer_type for i in range(layers)]
    first = next(i for i, t in enumerate(types) if t != "linear_attention")

    def load(i):
        loader.load(f"model.layers.{i}.", skip=("ngram_embedding.",))
        if text.layers[i].ple is not None:
            text.layers[i].ple.ple_embedding.ngram_embedding = table

    runs = []
    with ref.variant("base", model):
        # Masks depend on the cache, so the layers up to the first one with attention read ahead.
        for i in range(first + 1):
            load(i)
        for p in report["run"]["prompts"]:
            name, n = p["name"], len(p["ids"])
            for step in ("prefill", "decode"):
                os.makedirs(f"{out}/{name}/{step}", exist_ok=True)
                shutil.copy(f"{run_dir}/{name}/{step}/inputs.safetensors", f"{out}/{name}/{step}/")
            decode = Saved(f"{run_dir}/{name}/decode/inputs")
            ids = p["ids"] + decode["input_ids"].reshape(-1).tolist()
            assert len(ids) == n + 1
            ahead, steps = DynamicCache(config=config), []
            for t, token in enumerate(ids):
                token = torch.tensor([[token]], device=ref.DEV)
                embeds = text.embed_tokens(token)
                past = ahead.get_seq_length()
                assert past == t, (past, t)
                position = torch.full((3, 1, 1), t, device=ref.DEV)
                args = {"position_embeddings": text.rotary_emb(embeds, position), "conv_mask": None,
                        "attention_mask": create_compression_mask(config=model.config, inputs_embeds=embeds,
                                                                  attention_mask=None, cache=ahead),
                        "ple_input_ids": token}
                hidden = embeds.repeat(1, 1, model.config.hc_count)
                steps.append([hidden, args])
                for i in range(first + 1):
                    hidden = text.layers[i](hidden, cache=ahead, **args)
            last = steps[-1][1]
            assert torch.equal(last["attention_mask"], decode["mask"]), "mask"
            assert torch.equal(last["position_embeddings"][0], decode["cos"]), "cos"
            assert torch.equal(last["position_embeddings"][1], decode["sin"]), "sin"
            runs.append((name, n, steps, DynamicCache(config=config)))
        for i in range(first + 1):
            loader.unload(f"model.layers.{i}.")
        print("masks and positions agree with the saved cached steps", flush=True)

        for i in range(layers):
            load(i)
            for name, n, steps, cache in runs:
                watch = Watch(text.layers[i], f"layers.{i}", KEEP)
                for t, item in enumerate(steps):
                    if t == n:
                        before = ref.cache_tensors(cache, i)
                    item[0] = text.layers[i](item[0], cache=cache, **item[1])
                watch.close()
                prompt, decode = split(watch.got, n)
                prompt.update({f"cache.{k}": v for k, v in before.items()})
                decode.update({f"cache.{k}": v for k, v in ref.cache_tensors(cache, i).items()})
                save(f"{out}/{name}/prefill/layer_{i:02d}", prompt)
                save(f"{out}/{name}/decode/layer_{i:02d}", decode)
            loader.unload(f"model.layers.{i}.")
            torch.cuda.empty_cache()
            print("layer", i, "saved", flush=True)

        for name, n, steps, _ in runs:
            watch = Watch(text.hyper_connection_mixer, "hyper_connection_mixer", ("hc_norm.out",))
            hidden = [text.hyper_connection_mixer(h) for h, _ in steps]
            watch.close()
            got = dict(watch.got, last_hidden=hidden, logits=[model.lm_head(h)[0] for h in hidden])
            prompt, decode = split(got, n)
            save(f"{out}/{name}/prefill/final", prompt)
            save(f"{out}/{name}/decode/final", decode)
            for step, mine in (("prefill", prompt), ("decode", decode)):
                old = Saved(f"{run_dir}/{name}/{step}/final")["logits"].cpu()
                same = (old.argmax(-1) == mine["logits"].cpu().argmax(-1)).sum().item()
                print(f"CHAIN {name} {step}: same best token at {same} of {len(old)}")
    print("ROW_REFERENCE_DONE")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
