"""The tables of fp8_kv.json, to choose a format by. Needs no torch.

  fp8_table.py <fp8_kv.json>
"""
import json
import sys
from pathlib import Path


def worst(records, what, at=0):
    """The largest value of one error, and where."""
    r = max(records, key=lambda r: r[what][at])
    return r[what][at], f"L{r['layer']} {r['step']}"


def lines(head, rows):
    rows = [[str(c) for c in r] for r in [head, *rows]]
    width = [max(len(r[i]) for r in rows) for i in range(len(head))]
    return ["  ".join(c.ljust(w) if i < 1 else c.rjust(w) for i, (c, w) in enumerate(zip(r, width))) for r in rows]


def render(report):
    limit, records = report["limit"], report["attention"]
    names = list(dict.fromkeys(r["scheme"] for r in records))
    lengths = sorted({r["tokens"] for r in records})
    out = [f"limit of self_attn.out: rel_l2 {limit['rel_l2']:.6f}, peak {limit['max_abs_over_max_ref']:.6f}", "",
           "BLOCK: each attention block on the input of the base run. Worst over layers, prefill and the cached step."]

    def pick(name, length, mode, **more):
        return [r for r in records if (r["scheme"], r["tokens"], r["mode"]) == (name, length, mode)
                and all(r[k] == v for k, v in more.items())]

    rows = []
    for name in names:
        for length in lengths:
            part = pick(name, length, "block")
            (rel, at), (peak, _) = worst(part, "out"), worst(part, "out", 1)
            fits = rel <= limit["rel_l2"] and peak <= limit["max_abs_over_max_ref"]
            size = report["memory"].get(name)
            single = [r["rows"] for r in part if r["step"] == "prefill"]
            rows.append([name, length, f"{rel:.5f}", at, f"{peak:.5f}", "yes" if fits else "NO",
                         f"{worst(part, 'keys')[0]:.5f}", f"{worst(part, 'values')[0]:.5f}",
                         f"{max(r['median'] for r in single):.5f}", f"{max(r['worst'] for r in single):.5f}",
                         f"{sum(r['beyond'] for r in single) / (len(single) * (length - 1)):.2%}",
                         *([f"{size['scales_mib']:.0f}", f"{size['total_mib']:.0f}"] if size else ["-", "-"])])
    out += lines(["scheme", "tokens", "out rel_l2", "at", "out peak", "within", "K rel_l2", "V rel_l2",
                  "row median", "row worst", "rows beyond", "scales MiB", "KV MiB"], rows)
    plain = report["memory"]["bf16"]["total_mib"]
    out += [f"MiB for {report['memory_tokens']} tokens, KV with scales and the BF16 index; all BF16: {plain:.0f}.",
            "The row columns take every prompt position by itself. They are no gate.",
            f"4 bits have no scale for the whole tensor here: at most {max(r.get('poor_scales', 0) for r in records):.2%} of the "
            "scales of a layer fall outside the normal ones of E4M3.", "",
            "CHAIN: whole runs with this cache in every layer. No limit applies; compare with alt."]

    rows = []
    for name in names:
        for length in lengths:
            part = pick(name, length, "chain")
            over = sum(r["groups"]["over_budget"] for r in part)
            queries, groups = (sum(r["groups"][k] for r in part) for k in ("queries", "groups"))
            (best,) = [r for r in report["logits"] if (r["scheme"], r["tokens"]) == (name, length)]
            rel, at = worst(part, "out")
            rows.append([name, length, f"{rel:.5f}", at, f"{worst(part, 'keys')[0]:.5f}", f"{worst(part, 'values')[0]:.5f}",
                         queries, over, groups, f"{best['best_changed']} ({best['best_changed'] / length:.2%})",
                         "same" if best["last_same"] else "OTHER"])
    out += lines(["scheme", "tokens", "out rel_l2", "at", "K rel_l2", "V rel_l2", "queries with other groups",
                  "of", "groups changed", "best token changed", "last token"], rows)

    for length in lengths:
        for step in ("prefill", "decode"):
            out += ["", f"BLOCK by layer, {length} tokens, {step}: rel_l2 of out / K / V"]
            rows = []
            for layer in sorted({r["layer"] for r in records}):
                cells = []
                for name in names:
                    (r,) = pick(name, length, "block", layer=layer, step=step)
                    cells.append(" ".join(f"{r[k][0]:.5f}" for k in ("out", "keys", "values")))
                rows.append([layer, *cells])
            out += lines(["layer", *names], rows)
        out += ["", f"CHAIN by layer, {length} tokens, prefill: rel_l2 of out, groups changed"]
        rows = []
        for layer in sorted({r["layer"] for r in records}):
            cells = [pick(name, length, "chain", layer=layer, step="prefill")[0] for name in names]
            rows.append([layer, *(f"{r['out'][0]:.5f} {r['groups']['groups']}" for r in cells)])
        out += lines(["layer", *names], rows)
    if report["problems"]:
        out += ["", "FAILED CHECKS", *report["problems"]]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    print(render(json.loads(Path(sys.argv[1]).read_text())))
