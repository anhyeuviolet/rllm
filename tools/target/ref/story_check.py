"""Does the model choose to fall into a loop, or is the decode path of rllm wrong?

  story_check.py vllm OUT [--url URL] [--seeds N]     ask a running vLLM, standard library only
  story_check.py report OUT [--around POSITION]       tables and the verdict, from the files alone

OUT holds what rllm-story-check wrote. `vllm` adds vllm-SEED.json and vllm-answers.json. `report`
uses what is there and prints n/a for the rest, so it can run again later, without a card.

Position `p` is the choice of token `p` of prompt and answer together, so everything before it is
read. Three computations give that token a probability (temperature 1, before the filters):

  decode     rllm, one token at a time, the path that drew the answer
  prefill    rllm, a new session that reads everything before it in one piece
  vllm       vLLM, reading the text as a prompt. Its KV is NVFP4, so it is the roughest of them

`whole` is a second way for rllm to read the text at once. Its distance to `prefill` is what
rounding alone does, and so the yardstick for the distance of `decode`.

A token with at least 5% of the best one can be drawn. The verdict is about the tokens that lead
into the loop. Inside a loop every path agrees, because the text itself asks for more of it.
"""
import argparse
import json
import math
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL = "qwen4-35b-a3b"
STORY = "story"
# Tokens before the start of the loop that are shown, and after it.
BEFORE, AFTER = 20, 10
# The tokens that lead into the loop: these many before it, and the first ones of it.
LEAD, INTO = 12, 2
# Where the answer of 2026-12-17 broke, for a run that does not break.
KNOWN = 374
# A path does not support a token when it gives it under a tenth of what `decode` gives it, and
# under 1%.
TENTH, LITTLE = .1, .01
# So many tokens have to differ from vLLM alike before both paths of rllm are blamed. Rounding alone
# moves the chance of a rare token tenfold now and then: on 2026-12-17 one token had 0.0075 in
# decode, 0.0006 in prefill and 0.0003 in vLLM.
ALIKE = 2


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def checks(out):
    """The examined answers, seed 0 first."""
    found = [read(path) for path in out.glob("check-*.json")]
    return sorted(found, key=lambda c: c["seed"])


# --- vLLM ----------------------------------------------------------------------------------


def post(url, body):
    request = urllib.request.Request(url + "/v1/completions", data=json.dumps(dict(body, model=MODEL)).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def number(key):
    """vLLM names a token `123` or `token_id:123`."""
    return int(str(key).rsplit(":", 1)[-1])


def entry(chances, token):
    """`chances` maps tokens to (log probability, rank or None)."""
    ranked = sorted(chances.items(), key=lambda kv: -kv[1][0])
    top = [[i, math.exp(v[0])] for i, v in ranked[:20]]
    if token not in chances:
        # Only known to be behind the last one listed.
        return {"p": None, "below": top[-1][1], "rank": None, "top": top}
    logprob, rank = chances[token]
    if rank is None:
        rank = 1 + sum(v[0] > logprob for v in chances.values())
    return {"p": math.exp(logprob), "rank": rank, "top": top}


def from_prompt(reply, text, first):
    listed = reply["choices"][0]["prompt_logprobs"]
    if len(listed) != len(text):
        raise ValueError(f"{len(listed)} positions for {len(text)} tokens")
    found = {}
    for p in range(first, len(text)):
        chances = {number(k): (v["logprob"], v.get("rank")) for k, v in listed[p].items()}
        found[str(p)] = entry(chances, text[p])
    return found


GREEDY = dict(temperature=0, min_p=0, top_p=1, top_k=0, max_tokens=1, add_special_tokens=False)


def ask(url, out, check):
    """The probabilities of every position of one answer, in one request if vLLM can."""
    text, first = check["text"][:check["last"] + 1], check["prompt"] + 1
    seed = check["seed"]
    try:
        reply = post(url, dict(GREEDY, prompt=text, prompt_logprobs=20))
        write(out / f"vllm-raw-{seed}.json", reply)
        found = from_prompt(reply, text, first)
        print(f"vllm seed {seed}: {len(found)} positions in one request", flush=True)
    except (urllib.error.HTTPError, KeyError, TypeError, ValueError) as e:
        print(f"vllm seed {seed}: no use of prompt_logprobs ({e!r}), one request per position", flush=True)
        found = {}
        low, high = window(check)
        for p in range(max(first, low), min(high, len(text) - 1) + 1):
            reply = post(url, dict(GREEDY, prompt=text[:p], logprobs=20, return_tokens_as_token_ids=True))
            if reply["usage"]["prompt_tokens"] != p:
                raise ValueError(f"vLLM read {reply['usage']} instead of {p} tokens")
            top = reply["choices"][0]["logprobs"]["top_logprobs"][0]
            found[str(p)] = entry({number(k): (v, None) for k, v in top.items()}, text[p])
    write(out / f"vllm-{seed}.json", found)


def vllm(out, url, seeds):
    failed = []
    case = next(c for c in read(out / "cases.json") if c["name"] == STORY)

    def answer(seed):
        # The request of speed.py, in one piece.
        reply = post(url, dict(prompt=case["prompt"], max_tokens=case["max_tokens"], seed=seed, temperature=1.,
                               top_k=20, top_p=.95, min_p=.05, return_token_ids=True))
        choice = reply["choices"][0]
        return {"seed": seed, "tokens": reply["usage"]["completion_tokens"], "finish": choice["finish_reason"],
                "ids": choice.get("token_ids"), "text": choice["text"]}

    for check in checks(out):
        try:
            ask(url, out, check)
        except Exception as e:  # noqa: BLE001, the answers below are worth having without it
            failed.append(f"positions of seed {check['seed']}: {e!r}")
    try:
        with ThreadPoolExecutor(4) as pool:
            write(out / "vllm-answers.json", list(pool.map(answer, range(seeds))))
    except Exception as e:  # noqa: BLE001
        failed.append(f"answers: {e!r}")
    if failed:
        sys.exit("\n".join(failed))
    print("STORY VLLM DONE")


# --- the report ----------------------------------------------------------------------------


def text_loop(text):
    """Where a text starts to repeat with a period of up to 300 characters, to its end."""
    starts = []
    for period in range(1, min(300, len(text) // 4) + 1):
        same = 0
        while same + period < len(text) and text[-1 - same] == text[-1 - same - period]:
            same += 1
        if same >= max(3 * period, 40):
            starts.append(len(text) - same - period)
    return min(starts, default=None)


def foreign(text):
    """Whether a Vietnamese text has Chinese, Japanese or Korean letters in it."""
    return any("぀" <= c <= "ヿ" or "㐀" <= c <= "鿿" or "가" <= c <= "힯" for c in text)


def fisher(a, n, b, m):
    """Two-sided p-value for `a` of `n` against `b` of `m`."""
    def chance(x):
        return math.comb(n, x) * math.comb(m, a + b - x) / math.comb(n + m, a + b)
    seen = chance(a)
    return min(1., sum(p for p in map(chance, range(max(0, a + b - m), min(n, a + b) + 1)) if p <= seen * (1 + 1e-9)))


def window(check, around=None):
    middle = around or check.get("loop") or KNOWN
    return middle - BEFORE, middle + AFTER


def show(x, digits=4):
    """None is a number that is not finite, since JSON has no other way to say it."""
    if x is None:
        return "NaN"
    return f"{x:.{digits}f}" if x >= 10 ** -digits or x == 0 else f"{x:.0e}"


def chance(side):
    if side is None:
        return "n/a"
    if side.get("not_finite"):
        return "NaN"
    if side["p"] is None:
        return f"<{side['below']:.4f}"
    return f"{show(side['p'])} #{side['rank']}"


def supports(side, decode):
    """Whether another path finds the token of `decode` possible. None when nobody asked it."""
    if side is None or decode.get("not_finite"):
        return None
    if side.get("not_finite"):
        return False
    return not far_below(side, decode)


def far_below(a, b):
    """Whether `a` gives the token so much less than `b` that it does not support it."""
    p = a["below"] if a["p"] is None else a["p"]
    # A chance that is only known to be small is no reason to call the other one smaller.
    return p < min(TENTH * (b["p"] or 0.), LITTLE)


def against_both(sides):
    """Where vLLM stands when it is far from both paths of rllm on the same side, else None."""
    ours, vllm = (sides["decode"], sides["prefill"]), sides["vllm"]
    if vllm is None or any(s.get("not_finite") for s in (*ours, vllm)):
        return None
    if all(far_below(vllm, s) for s in ours):
        return "below"
    return "above" if all(far_below(s, vllm) for s in ours) else None


def reread(r):
    """As `supports`, for the two ways in which rllm reads the text at once. One of them is enough."""
    return supports(r["prefill"], r["decode"]) or supports(r["whole"], r["decode"])


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def inf(x):
    return math.inf if x is None else x


def sides_of(row, vllm_rows):
    return {"decode": row["decode"], "prefill": row["prefill"], "vllm": (vllm_rows or {}).get(str(row["at"]))}


def report_positions(check, words, vllm_rows, around):
    """The short table of the window, then the 20 best tokens of every path in it."""
    def word(i):
        return json.dumps(words[i] if words and i < len(words) else "?", ensure_ascii=False)

    low, high = window(check, around)
    rows = [r for r in check["positions"] if low <= r["at"] <= high]
    if not rows:
        print(f"no positions from {low} to {high}; the answer has {len(check['text'])} tokens")
        return
    print("chance of the token that was taken, and its rank. `off` is how far the probabilities of decode, and of")
    print("the second way to read, are from prefill: 0 alike, 1 nothing in common")
    print(f"{'at':>5} {'token':>7} {'decode':>13} {'prefill':>13} {'vllm':>13} "
          f"{'off':>7} {'whole':>7} {'kept':>4}  text")
    for r in rows:
        sides = sides_of(r, vllm_rows)
        mark = " <- loop" if r["at"] == check.get("loop") else ""
        kept = len(r["decode"].get("kept", []))
        print(f"{r['at']:>5} {r['token']:>7} " + " ".join(f"{chance(s):>13}" for s in sides.values())
              + f" {show(r['distance'][0]):>7} {show(r['distance'][1]):>7} {kept:>4}  {word(r['token'])}{mark}")
    print("\n20 best tokens of every path, ID:text:probability")
    for r in rows:
        print(f"at {r['at']}, taken {r['token']} {word(r['token'])}")
        for name, side in sides_of(r, vllm_rows).items():
            if side is not None:
                best = " ".join(f"{t[0]}:{word(t[0])}:{show(t[1])}" for t in side.get("top", []))
                print(f"  {name:<9} {best or 'not finite'}")


def report_curve(check):
    """Every position in blocks of 32: does the decode path drift, or jump?"""
    print("\nall positions in blocks of 32, the worst of each. rel is |a - b| / |b| of all logits against prefill")
    print(f"{'from':>5} {'decode rel':>10} {'whole rel':>10} {'decode off':>10} {'whole off':>10}")
    blocks = {}
    for r in check["positions"]:
        blocks.setdefault(r["at"] // 32 * 32, []).append(r)
    for start, rows in sorted(blocks.items()):
        worst = [max(inf(r[kind][i]) for r in rows) for kind in ("rel", "distance") for i in (0, 1)]
        print(f"{start:>5} " + " ".join(f"{w:>10.4f}" for w in worst))


KINDS = ("delta", "conv", "keys", "values", "index", "tail", "history")


def report_states(check):
    states = check.get("states")
    if not states:
        print("\nno states were compared")
        return
    print("\nstate of the decode path against a prompt read at once: worst rel_l2 of any layer, and that layer.")
    print("In brackets the same for a prompt read in two pieces, which is another valid computation")
    print(f"{'at':>5} " + " ".join(f"{k:>22}" for k in KINDS) + "  not finite")
    for s in states:
        cells = []
        for kind in KINDS:
            def worst(side):
                return max(((inf(v), k.split(".")[0]) for k, v in s[side].items() if k.endswith("." + kind)),
                           default=(0., "-"))
            (d, layer), (other, _) = worst("decode"), worst("split")
            cells.append(f"{d:.4f} L{layer} ({other:.4f})")
        print(f"{s['at']:>5} " + " ".join(f"{c:>22}" for c in cells) + f"  {s['not_finite']}")
    keys = check.get("keys_by_token")
    if keys:
        print("\nkeys and values by the token they belong to, worst of any layer, decode (two pieces)")
        for at in range(0, len(keys["decode"]), 32):
            a, b = (max(map(inf, keys[side][at:at + 32])) for side in ("decode", "split"))
            print(f"{at:>5} {a:.4f} ({b:.4f})")


def judge(check, repeats, vllm_rows):
    """(a) the model, (b) the decode path, (c) both paths of rllm, with the evidence."""
    rows, broken, notes = check["positions"], [], []
    if check["first_other"] is not None:
        broken.append(f"feeding the same tokens again drew another one at {check['first_other']}")
    if check["sampler_differs"]:
        broken.append(f"the sampler of the card and that of the host differ at {check['sampler_differs'][:5]}")
    bad = [r["at"] for r in rows if r["decode"].get("not_finite")]
    if bad:
        broken.append(f"logits of the decode path are not finite at {bad[:5]}")
    marks = [s["at"] for s in check.get("states") or [] if s["not_finite"][0]]
    if marks:
        broken.append(f"the state of the decode path is not finite at {marks[:5]}")
    for r in repeats or []:
        if r["first_other"] is not None:
            broken.append(f"repeat '{r['name']}' drew another token at {r['first_other']}")
    if repeats and len({r["state"] for r in repeats}) > 1:
        broken.append("the repeats left different states")
    loop = check.get("loop")
    if loop is None:
        if broken:
            return "b", broken
        return None, ["this answer does not loop, so it says nothing about the cause"]
    lead = [r for r in rows if loop - LEAD <= r["at"] <= loop + INTO]
    if not lead:
        return None, ["the tokens that lead into the loop were not measured"]
    against = {"prefill": [], "vllm": []}
    asked, alike = dict.fromkeys(against, 0), {"below": [], "above": []}
    for r in lead:
        sides = sides_of(r, vllm_rows)
        where = against_both(sides)
        if where:
            alike[where].append(r["at"])
        for name in against:
            verdict = reread(r) if name == "prefill" else supports(sides[name], r["decode"])
            asked[name] += verdict is not None
            if verdict is False:
                against[name].append(r["at"])
    # The same test on the tokens before shows how often rounding alone fails it.
    early = [r for r in rows if r["at"] < loop - LEAD]
    usual = sum(reread(r) is False for r in early)
    notes.append(f"before the lead, prefill rejects {usual} of {len(early)} tokens")
    middle = [quantile([inf(r["distance"][i]) for r in rows], .5) for i in (0, 1)]
    notes.append(f"median distance to prefill: decode {middle[0]:.4f}, the second way to read {middle[1]:.4f}")
    limit = 2 * max(inf(quantile([inf(r["distance"][1]) for r in rows], .99)), .05)
    off = [r["at"] for r in lead if inf(r["distance"][0]) > limit]
    if off:
        notes.append(f"decode is further from prefill than twice what rounding does ({limit:.3f}) at {off}")
    for name, where in against.items():
        if asked[name]:
            notes.append(f"{name} rejects {len(where)} of {asked[name]} tokens that lead into the loop {where or ''}".rstrip())
        else:
            notes.append(f"{name} was not asked")
    single = {*against["prefill"], *against["vllm"], *alike["above"]}
    for r in (r for r in lead if r["at"] in single):
        notes.append(f"at {r['at']}: " + ", ".join(f"{k} {chance(v)}" for k, v in sides_of(r, vllm_rows).items()))
    if broken or against["prefill"]:
        return "b", broken + notes
    if not asked["vllm"]:
        return None, ["both paths of rllm agree, and nobody else was asked"] + notes
    for where, at in alike.items():
        if at:
            notes.append(f"vllm is far {where} both paths of rllm at {at}")
    if max(map(len, alike.values())) >= ALIKE:
        return "c", notes
    if len(against["vllm"]) >= ALIKE:
        return None, ["vllm rejects several tokens, but not on the same side of both paths of rllm"] + notes
    return "a", notes


VERDICTS = {
    "a": "(a) THE MODEL CHOOSES THIS: the other paths support the tokens that lead into the loop, but for those in the notes",
    "b": "(b) THE DECODE PATH IS WRONG: it draws what a prompt with the same tokens does not support",
    "c": "(c) BOTH PATHS OF RLLM differ from vLLM alike: look at what they share, not at decoding",
    None: "NO VERDICT",
}


def report_rates(out):
    """Loops and foreign letters over the same seeds in both engines."""
    print("\n=== answers of many seeds")
    rows = {}
    for name, file in (("rllm", "answers.json"), ("vllm", "vllm-answers.json")):
        answers = read(out / file)
        if not answers:
            print(f"{name}: n/a")
            continue
        loops = [a["seed"] for a in answers if a["finish"] == "length" and text_loop(a["text"]) is not None]
        full = [a["seed"] for a in answers if a["finish"] == "length"]
        mixed = sum(foreign(a["text"]) for a in answers)
        middle = sorted(a["tokens"] for a in answers)[len(answers) // 2]
        rows[name] = (len(loops), len(full), mixed, len(answers))
        print(f"{name}: {len(answers)} answers, {len(full)} reach the limit {full}, {len(loops)} loop {loops}, "
              f"{mixed} with foreign letters, median {middle} tokens")
    if len(rows) == 2:
        ours, theirs = rows["rllm"], rows["vllm"]
        for i, what in enumerate(("loops", "answers at the limit", "answers with foreign letters")):
            p = fisher(ours[i], ours[3], theirs[i], theirs[3])
            print(f"{what}: {ours[i]}/{ours[3]} against {theirs[i]}/{theirs[3]}, p={p:.3f}"
                  + (", below 0.05" if p < .05 else ", no clear difference"))
        print("These are three tests and p is not corrected for that: a single one just below 0.05 says little. "
              "Corrected, it would have to be below 0.017")
    return rows


def report(out, around=None):
    words, repeats = read(out / "words.json"), read(out / "repeats.json")
    found = []
    for check in checks(out):
        seed = check["seed"]
        vllm_rows = read(out / f"vllm-{seed}.json")
        answer = len(check["text"]) - check["prompt"]
        print(f"\n=== seed {seed}: {check['prompt']} + {answer} tokens, loop at {check.get('loop')}")
        if seed == 0 and check.get("loop") is None:
            print("NOT REPRODUCED: the answer of seed 0 does not loop any more")
        report_positions(check, words, vllm_rows, around if seed == 0 else None)
        report_curve(check)
        report_states(check)
        found.append((seed, *judge(check, repeats if seed == 0 else None, vllm_rows)))
    if repeats:
        print("\nrepeats of seed 0:")
        for r in repeats:
            print(f"  {r['name']}: {'same tokens' if r['first_other'] is None else 'OTHER at ' + str(r['first_other'])}, "
                  f"state {r['state'][:16]}")
    alone, many = read(out / "story-0.json"), read(out / "answers.json")
    if alone and many:
        print("  beside other sessions:", "same tokens" if alone["ids"] == many[0]["ids"] else "OTHER TOKENS")
    report_rates(out)
    print("\n=== VERDICT")
    if not found:
        print("NO VERDICT: rllm-story-check left no check-SEED.json")
    if alone and many and alone["ids"] != many[0]["ids"]:
        print("seed 0 changes beside other sessions, which is an error of the decode path by itself")
    for seed, verdict, why in found:
        print(f"seed {seed}: {VERDICTS[verdict]}")
        for line in why:
            print(f"  - {line}")
    print("STORY REPORT DONE")
    return [(seed, verdict) for seed, verdict, _ in found]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    server = modes.add_parser("vllm")
    server.add_argument("out", type=Path)
    server.add_argument("--url", default="http://127.0.0.1:8082")
    server.add_argument("--seeds", type=int, default=100)
    tables = modes.add_parser("report")
    tables.add_argument("out", type=Path)
    tables.add_argument("--around", type=int)
    args = parser.parse_args()
    if args.mode == "vllm":
        vllm(args.out, args.url.rstrip("/"), args.seeds)
    else:
        report(args.out, args.around)


if __name__ == "__main__":
    main()
