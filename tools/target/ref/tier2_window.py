"""Rolling 4-layer Tier-2 block reference generator at CHUNK=2048 for 16K and 64K prompts.

Usage inside rllm-ref container:
  python3 -u /w/tier2_window.py <prompts_json> <name> <out_dir> <start_layer> <end_layer>
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as modeling

import reference as ref

CHUNK = 2048


def cat_seq(parts):
    if len(parts) == 1:
        return parts[0]
    dim = 1 if parts[0].ndim >= 3 else 0
    return torch.cat(parts, dim=dim)


def save_safetensors_flat(path: Path, tensors: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    alias = {k: k for k in tensors}
    save_file(tensors, str(path), metadata={"alias": json.dumps(alias)})


def pieces(a, b, rows):
    """Tokens read at once. With `rows`, those of the last chunk one at a time, like the steps
    that rllm-replay-rows runs: a whole chunk adds up in another order."""
    single = (b - 1) // CHUNK * CHUNK if rows else b
    out = [(c, min(c + CHUNK, b)) for c in range(a, min(single, b), CHUNK)]
    return out + [(c, c + 1) for c in range(max(a, single), b)]


@torch.inference_mode()
def main(prompts_path: Path, name: str, out_dir: Path, start_layer: int, end_layer: int, rows: bool):
    torch.manual_seed(0)
    torch.set_num_threads(4)

    raw_ids = next(p["ids"] for p in json.loads(prompts_path.read_text()) if p["name"] == name)
    ids = raw_ids[: len(raw_ids) // 4 * 4 - 1]
    last = len(ids) - 1
    assert last > CHUNK and last % 4 == 2, (name, last)

    model, quantizer, config = ref.build(40)
    ckpt = ref.Checkpoint()
    loader = ref.Loader(model, quantizer, ckpt)
    model.model.rotary_emb = type(model.model.rotary_emb)(config=config).to(ref.DEV)

    tokens_cpu = torch.tensor([ids], dtype=torch.long)
    state_file = out_dir / f"{name}.state.pt"
    stats_file = out_dir / f"{name}.alt_stats.json"

    table = None
    if start_layer == 0:
        loader.load("model.embed_tokens.")
        table = ref.MappedTable(ckpt, ref.ngram_ids.PREFIX + "ngram_embedding.")
        chunks = []
        for c0 in range(0, len(ids), CHUNK):
            c1 = min(c0 + CHUNK, len(ids))
            emb = model.model.embed_tokens(tokens_cpu[:, c0:c1].to(ref.DEV))
            chunks.append(emb.repeat(1, 1, config.hc_count).cpu())
        hidden = torch.cat(chunks, dim=1)
        loader.unload("model.embed_tokens.")
        torch.cuda.empty_cache()

        for step, a, b in (("prefill", 0, last), ("decode", last, last + 1)):
            pos = torch.arange(a, b, device=ref.DEV).view(1, 1, -1).expand(3, 1, -1)
            dummy = torch.empty((1, b - a, config.hidden_size), dtype=torch.bfloat16, device=ref.DEV)
            cos, sin = model.model.rotary_emb(dummy, pos)
            mask = torch.arange(0, b + 1, device=ref.DEV)[None]
            save_safetensors_flat(
                out_dir / name / step / "inputs.safetensors",
                {
                    "input_ids": tokens_cpu[:, a:b].contiguous(),
                    "cos": cos.cpu().contiguous(),
                    "sin": sin.cpu().contiguous(),
                    "mask": mask.cpu().contiguous(),
                },
            )
        (out_dir / "run.json").write_text(
            json.dumps({"run": {"layers": 40, "prompts": [{"name": name, "ids": ids[:last]}]}})
        )
        tol = json.loads(Path("/gold/tolerance.json").read_text())
        tol["blocks"]["self_attn.selection"] = {
            "limit": {"rel_l2": 1.0, "max_abs_over_max_ref": 1.0}
        }
        (out_dir / "tolerance.json").write_text(json.dumps(tol, indent=1))
        alt_stats = {"dropped": 0, "swapped": 0, "queries": 0, "move": 0.0}
    else:
        hidden = torch.load(state_file, map_location="cpu", weights_only=True)
        alt_stats = json.loads(stats_file.read_text())
        if any(model.model.layers[i].ple is not None for i in range(start_layer, end_layer)):
            table = ref.MappedTable(ckpt, ref.ngram_ids.PREFIX + "ngram_embedding.")

    scored = []
    orig_select = modeling.select_compression_indices

    def watch_scores(scores, *args, **kwargs):
        scored.append(scores[0].clone())
        return orig_select(scores, *args, **kwargs)

    modeling.select_compression_indices = watch_scores

    steps = (("prefill", 0, last), ("decode", last, last + 1))
    try:
        for i in range(start_layer, end_layer):
            torch.cuda.reset_peak_memory_stats()
            loader.load(f"model.layers.{i}.", skip=("ngram_embedding.",))
            layer = model.model.layers[i]
            if layer.ple is not None:
                layer.ple.ple_embedding.ngram_embedding = table
            linear = layer.layer_type == "linear_attention"
            kind = "linear_attn" if linear else "self_attn"
            block = getattr(layer, kind)
            at = f"layers.{i}.{kind}"
            cache = DynamicCache(config=config)
            other = DynamicCache(config=config)

            for step, a, b in steps:
                n_step = b - a
                attn_in, attn_out, picks_chunks = [], [], []
                exp_in, exp_idx, exp_w, exp_out = [], [], [], []
                sh_in, sh_out, sg_out = [], [], []
                max_groups = 0
                scores_cpu = (
                    None
                    if linear
                    else torch.zeros((n_step, (b + 3) // 4 + 4), dtype=torch.float32)
                )

                for c0, c1 in pieces(a, b, rows):
                    blk_cap = []
                    idx_cap = []
                    mlp_exp_cap = []
                    mlp_sh_cap = []
                    mlp_sg_cap = []
                    hooks = [
                        block.register_forward_hook(
                            lambda _, args, kw, y: blk_cap.append((args, kw, y)),
                            with_kwargs=True,
                        ),
                        layer.mlp.experts.register_forward_hook(
                            lambda _, args, y: mlp_exp_cap.append((args, y))
                        ),
                        layer.mlp.shared_expert.register_forward_hook(
                            lambda _, args, y: mlp_sh_cap.append((args, y))
                        ),
                        layer.mlp.shared_expert_gate.register_forward_hook(
                            lambda _, args, y: mlp_sg_cap.append(y)
                        ),
                    ]
                    if not linear:
                        hooks.append(
                            block.indexer.register_forward_hook(
                                lambda _, args, y: idx_cap.append(y)
                            )
                        )
                    scored.clear()
                    h_dev = hidden[:, c0:c1].to(ref.DEV)
                    pos = torch.arange(c0, c1, device=ref.DEV).view(1, 1, -1).expand(3, 1, -1)
                    rope = model.model.rotary_emb(h_dev, pos)
                    mask = torch.arange(0, c1 + 1, device=ref.DEV)[None]
                    out_h = layer(
                        h_dev,
                        position_embeddings=rope,
                        attention_mask=mask,
                        conv_mask=None,
                        cache=cache,
                        ple_input_ids=tokens_cpu[:, c0:c1].to(ref.DEV),
                    )
                    for h in hooks:
                        h.remove()
                    hidden[:, c0:c1] = out_h.cpu()

                    ((blk_args, blk_kwargs, blk_res),) = blk_cap
                    blk_y = blk_res if linear else blk_res[0]
                    attn_in.append(blk_args[0].cpu())
                    attn_out.append(blk_y.cpu())

                    m_args, m_out = mlp_exp_cap[0]
                    exp_in.append(m_args[0].cpu())
                    exp_idx.append(m_args[1].cpu())
                    exp_w.append(m_args[2].cpu())
                    exp_out.append(m_out.cpu())

                    s_args, s_out = mlp_sh_cap[0]
                    sh_in.append(s_args[0].cpu())
                    sh_out.append(s_out.cpu())
                    sg_out.append(mlp_sg_cap[0].cpu())

                    if not linear:
                        picks = idx_cap[0]
                        picks_chunks.append(picks.to(torch.int32).cpu())
                        (base_scores,) = scored
                        w = base_scores.shape[1]
                        max_groups = max(max_groups, w)
                        scores_cpu[c0 - a : c1 - a, :w] = base_scores.cpu()

                        if rows:
                            continue
                        scored.clear()
                        alt_picks = []
                        alt_hook = block.indexer.register_forward_hook(
                            lambda _, args, y: alt_picks.append(y)
                        )
                        with ref.variant("alt", model):
                            block(*blk_args, **{**blk_kwargs, "cache": other})
                        alt_hook.remove()
                        (alt_scores,) = scored
                        visible = (
                            torch.arange(w, device=ref.DEV)
                            < (torch.arange(c0 + 1, c1 + 1, device=ref.DEV) // 4)[:, None]
                        )
                        over = visible.sum(-1) > 512
                        if over.any():
                            change = ((alt_scores - base_scores).abs() * visible).amax(-1) / (
                                base_scores * visible
                            ).amax(-1).clamp_min(1e-30)
                            alt_stats["move"] = max(alt_stats["move"], float(change[over].max().item()))
                            alt_stats["dropped"] += int(over.sum().item())
                            diff_picks = (
                                picks[0].sort(-1).values != alt_picks[0][0].sort(-1).values
                            ).any(-1)
                            alt_stats["swapped"] += int((diff_picks & over).sum().item())
                        alt_stats["queries"] += c1 - c0

                tensors = {
                    f"{at}.in.0": cat_seq(attn_in).contiguous(),
                    (f"{at}.out" if linear else f"{at}.out.0"): cat_seq(attn_out).contiguous(),
                    f"layers.{i}.mlp.experts.in.0": cat_seq(exp_in).contiguous(),
                    f"layers.{i}.mlp.experts.in.1": cat_seq(exp_idx).to(torch.int64).contiguous(),
                    f"layers.{i}.mlp.experts.in.2": cat_seq(exp_w).contiguous(),
                    f"layers.{i}.mlp.experts.out": cat_seq(exp_out).contiguous(),
                    f"layers.{i}.mlp.shared_expert.in.0": cat_seq(sh_in).contiguous(),
                    f"layers.{i}.mlp.shared_expert.out": cat_seq(sh_out).contiguous(),
                    f"layers.{i}.mlp.shared_expert_gate.out": cat_seq(sg_out).contiguous(),
                }
                for key, val in ref.cache_tensors(cache, i).items():
                    tensors[f"cache.{key}"] = val.cpu().contiguous()
                if not linear:
                    tensors[f"{at}.indexer.out"] = cat_seq(picks_chunks).contiguous()
                    tensors[f"{at}.indexer.scores"] = scores_cpu[:, :max_groups].contiguous()
                    del scores_cpu

                save_safetensors_flat(
                    out_dir / name / step / f"layer_{i:02d}.safetensors", tensors
                )
                del tensors, attn_in, attn_out, picks_chunks
                del exp_in, exp_idx, exp_w, exp_out, sh_in, sh_out, sg_out

            cache.layers[i] = other.layers[i] = None
            loader.unload(f"model.layers.{i}.")
            torch.cuda.empty_cache()
            print(
                f"{name} {at} peak {torch.cuda.max_memory_allocated() >> 20} MiB",
                flush=True,
            )
    finally:
        modeling.select_compression_indices = orig_select

    torch.save(hidden, state_file)
    stats_file.write_text(json.dumps(alt_stats, indent=1))
    print(f"WINDOW_RECORDED {name} {start_layer}..{end_layer}", flush=True)


if __name__ == "__main__":
    main(
        Path(sys.argv[1]),
        sys.argv[2],
        Path(sys.argv[3]),
        int(sys.argv[4]),
        int(sys.argv[5]),
        sys.argv[6:] == ["rows"],
    )
