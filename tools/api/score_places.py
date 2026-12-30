"""The scores of two servers at the same places. Standard library only.

  NINFER_KEY=... python3 score_places.py ask --url http://127.0.0.1:18082 --out rllm-fp8.json
  python3 score_places.py report --ours rllm-bf16.json --theirs vllm-bf16.json --yard vllm-nvfp4.json [--more rllm-fp8.json]
  NINFER_KEY=... python3 score_places.py ask --wide TREE --url ... --out wide-rllm-bf16.json
  python3 score_places.py wide --ours wide-rllm-bf16.json --theirs wide-vllm-bf16.json --yard wide-vllm-nvfp4.json

`sampling_check.py --against` follows two greedy answers and ends where they part. This one gives every server the same tokens: for each
place of fixed texts one request to /v1/completions with the tokens before it, one token, the likeliest five. No answer depends on
the one before, so nothing parts and every place counts.

What a difference may be is measured, not chosen: the yard. It is how far vLLM itself moves at the same places when only the format of
its keys and values changes (nvfp4, as it serves, against bfloat16). `report` prints for every pair the differences of the score of
the token that is likeliest on the one side, looked up on the other, and how often the two disagree on the likeliest and by what gap.

The rule, written before the first run (2026-12-27): RIGHT when ours against theirs, both in bfloat16, has a median and a 95th percentile
no larger than those of the yard, and disagrees on the likeliest token at no more places than the yard does, or at one in a hundred.

`wide`. The first run of that rule (2026-12-27, 260 places) said NOT RIGHT: a median of 0.026 against 0.017 and 26 places against 23,
which so few places cannot tell from no difference at all (+0.009, 95 % -0.005 to +0.020; +1.2 points, -2.8 to +5.0). That result
stays. `wide` asks some 2,400 places of forty other pieces of text, from files of this repository, one in five of them behind the
long list, and judges with intervals (95 %, drawn by pieces, for places of one piece are not independent). Its rule, written before
its first run (2026-12-27), of ours against theirs, both in bfloat16. RIGHT when all three hold:
  moved    the mean difference of the scores that both lists have is at most 1.15 times that of the yard (upper end)
  other    the likeliest token is another one at no more than 3 points more places than in the yard (upper end)
  surer    the score of its own likeliest token is on average within 0.03 of theirs (both ends): no engine is surer than the other
The files are those of WIDE, which named others before 2026-12-30: compare only answers to one list.
NOT RIGHT when an interval lies wholly beyond its limit, and NOT DECIDED in between.
Exit code: 0 RIGHT, 1 not, 2 cannot be judged or not decided.
"""
import argparse
import http.client
import json
import random
import sys
from pathlib import Path

import client

TEXT = "/v1/completions"
TOP = 5
FIRST = 6                               # tokens before the first place that is asked
STOCK = "".join(f"Kho số {i} còn {100 + i * 37 % 900} thùng sơn.\n" for i in range(1, 451))
TEXTS = {
    "prose": "Nghề sơn nhà cần sự kiên nhẫn. Người thợ cạo lớp sơn cũ, trét bột, chờ khô rồi mới lăn lớp lót. Trời ẩm thì lớp sơn "
             "lâu khô và dễ bong, nên nhiều người chỉ nhận việc vào mùa nắng. Một căn phòng nhỏ mất chừng hai ngày.",
    "code": "def merge(left, right):\n    out = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n"
            "            out.append(left[i])\n            i += 1\n        else:\n            out.append(right[j])\n            j += 1\n"
            "    return out + left[i:] + right[j:]\n",
    "english": "The lighthouse had been dark for eleven years when the letter arrived. Nobody in the village remembered who had paid the "
               "keeper, or why the lamp was allowed to go out. Martha read the first line twice, put on her coat, and walked to the harbour.",
    "facts": "Hà Nội là thủ đô của Việt Nam. Water boils at 100 degrees Celsius at sea level. Số nguyên tố nhỏ nhất là 2, tiếp theo là 3, 5, 7, 11. "
             "Paris is the capital of France, and Madrid is the capital of Spain.",
}
WIDE = ("README.md", "docs/en/getting-started.md", "docs/en/server.md", "docs/en/architecture.md", "docs/en/performance.md", "docs/en/contributing.md",
        "crates/rllm-server/src/answer.rs", "tools/api/client.py")
PIECES, PIECE, SKIP = 5, 70, 10          # of each file; tokens of a piece; of them the first are not asked
MOVED, OTHER, SURER = 1.15, 3.0, 0.03    # the limits of `wide`
FAR = 24                                # places after the long list, where keys and values of thousands of tokens are read back


def ask(url, model, token, tree=None):
    def post(path, body):
        reply = client.request(url, path, {"model": model, **body}, token=token, timeout=300)
        if reply.status != 200:
            raise ValueError(f"HTTP {reply.status} from {path}")
        return reply.json()

    def ids(text):
        return post("/tokenize", {"prompt": text, "add_special_tokens": False})["tokens"]

    out = {}
    long = ids(STOCK)
    if tree:
        asked = [(name, (long if far else []) + ids(text)[:PIECE], SKIP + (len(long) if far else 0)) for name, text, far in pieces(tree)]
    else:
        asked = [(name, ids(text), FIRST) for name, text in TEXTS.items()] + [("far", long + ids(TEXTS["prose"])[:FAR], len(long))]
    for name, tokens, first in asked:
        for at in range(first, len(tokens)):
            lists = post(TEXT, {"prompt": tokens[:at], "max_tokens": 1, "temperature": 0, "logprobs": TOP})["choices"][0]["logprobs"]
            out[f"{name} {at}"] = {"token": lists["tokens"][0], "next": tokens[at], "best": lists["top_logprobs"][0]}
        client.say(f"  {name}: {sum(k.startswith(name + ' ') for k in out)} places")
    return out


def pieces(tree):
    """[(name, text, whether it stands behind the long list)]: each from the start of a line, evenly through its file."""
    out = []
    for file in WIDE:
        text = (tree / file).read_text(encoding="utf-8")
        for i in range(PIECES):
            start = text.rfind("\n", 0, i * len(text) // PIECES + 1) + 1
            out.append((f"{file}#{i}", text[start:start + 12 * PIECE], i == PIECES - 1))
    return out


def pair(one, two):
    """The differences at the places of both, and the places where the likeliest token is another one with the smaller gap there."""
    apart, other = [], []
    for place in one:
        a, b = one[place]["best"], two[place]["best"]
        first = max(a, key=a.get)
        if first in b:
            apart.append(abs(a[first] - b[first]))
        if first != max(b, key=b.get):
            gaps = [x[0] - x[1] for x in (sorted(v.values(), reverse=True) for v in (a, b))]
            other.append((place, min(gaps), max(gaps)))
    apart.sort()
    return apart, other


def at(values, share):
    return values[min(len(values) - 1, int(share * len(values)))]


def describe(name, one, two, say):
    apart, other = pair(one, two)
    numbers = dict(places=len(one), median=at(apart, 0.5), p95=at(apart, 0.95), largest=apart[-1], other=len(other))
    say(f"{name:<34} places={len(one)} median={numbers['median']:.4f} p95={numbers['p95']:.4f} largest={numbers['largest']:.4f} "
        f"another likeliest={len(other)}" + (f", there the gaps are at most {max(g for *_, g in other):.3f}" if other else ""))
    return numbers


def load(names, least, say):
    """{path: answers}, or None when they are not of the same places and tokens."""
    kept = {}
    for name in names:
        try:
            kept[name] = json.loads(name.read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            say(f"cannot read {name.name}: {type(e).__name__}")
            return None
    same = {k: v["next"] for k, v in kept[names[0]].items()}
    if len(same) < least or any({k: v["next"] for k, v in one.items()} != same for one in kept.values()):
        say("the files are not of the same places and tokens, or of too few")
        return None
    return kept


def mean(values):
    return sum(values) / len(values)


def wide(a, say, draws=4000):
    kept = load([a.ours, a.theirs, a.yard, *(a.more or [])], 1000, say)
    if kept is None:
        return 2
    ours, theirs, yard = kept[a.ours], kept[a.theirs], kept[a.yard]

    def place(one, two, at):
        x, y = one[at]["best"], two[at]["best"]
        both = [abs(x[t] - y[t]) for t in x if t in y]
        return mean(both) if both else 0.0, max(x, key=x.get) != max(y, key=y.get), max(x.values()) - max(y.values())

    blocks = {}
    for at in theirs:
        blocks.setdefault(at.rsplit(" ", 1)[0], []).append((place(ours, theirs, at), place(yard, theirs, at)))
    blocks = list(blocks.values())
    measures = {
        "moved": lambda rows: mean([o[0] for o, _ in rows]) / (mean([y[0] for _, y in rows]) or 1e-9),
        "other": lambda rows: 100 * (mean([o[1] for o, _ in rows]) - mean([y[1] for _, y in rows])),
        "surer": lambda rows: mean([o[2] for o, _ in rows])}
    draw, every, drawn = random.Random(0), [row for block in blocks for row in block], {name: [] for name in measures}
    for _ in range(draws):
        rows = [row for _ in blocks for row in draw.choice(blocks)]
        for name, measure in measures.items():
            drawn[name].append(measure(rows))
    for name in [a.ours, a.yard]:
        describe(f"{name.stem} / {a.theirs.stem}", kept[name], theirs, say)
    for name in a.more or []:
        describe(f"{name.stem} / {a.ours.stem}", kept[name], ours, say)
        describe(f"{name.stem} / {a.yard.stem}", kept[name], yard, say)
    states = []
    for name, (least, most) in {"moved": (None, MOVED), "other": (None, OTHER), "surer": (-SURER, SURER)}.items():
        got = sorted(drawn[name])
        low, high = got[int(0.025 * draws)], got[int(0.975 * draws)]
        good = high <= most and (least is None or low >= least)
        bad = low > most or (least is not None and high < least)
        states.append("RIGHT" if good else "NOT RIGHT" if bad else "NOT DECIDED")
        limit = f"at most {most:g}" if least is None else f"{least:g} to {most:g}"
        say(f"{name:<6} {measures[name](every):+.4f} (95 % {low:+.4f} to {high:+.4f}), the limit is {limit}: {states[-1]}")
    verdict = next((s for s in ("NOT RIGHT", "NOT DECIDED") if s in states), "RIGHT")
    say(f"WIDE SCORES {verdict} places={len(every)} pieces={len(blocks)}")
    return {"RIGHT": 0, "NOT RIGHT": 1, "NOT DECIDED": 2}[verdict]


def report(a, say):
    kept = load([a.ours, a.theirs, a.yard, *(a.more or [])], 100, say)
    if kept is None:
        return 2
    ours, theirs, yard = kept[a.ours], kept[a.theirs], kept[a.yard]
    measure = describe(f"yard: {a.yard.stem} / {a.theirs.stem}", yard, theirs, say)
    found = describe(f"judged: {a.ours.stem} / {a.theirs.stem}", ours, theirs, say)
    for name in a.more or []:
        describe(f"{name.stem} / {a.ours.stem}", kept[name], ours, say)
        describe(f"{name.stem} / {a.yard.stem}", kept[name], yard, say)
    good = (found["median"] <= measure["median"] and found["p95"] <= measure["p95"]
            and found["other"] <= max(measure["other"], found["places"] // 100))
    say("SCORES " + ("RIGHT" if good else "NOT RIGHT"))
    return 0 if good else 1


def main(argv=None):
    client.utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    do = ap.add_subparsers(dest="do", required=True)
    one = do.add_parser("ask")
    one.add_argument("--url", required=True)
    one.add_argument("--out", type=Path, required=True)
    one.add_argument("--wide", type=Path, metavar="TREE", help="forty pieces of text for `wide`, from the files of this tree")
    for two in (do.add_parser("report"), do.add_parser("wide")):
        for name in ("--ours", "--theirs", "--yard"):
            two.add_argument(name, type=Path, required=True)
        two.add_argument("--more", type=Path, nargs="*")
    a = ap.parse_args(argv)
    if a.do != "ask":
        return (report if a.do == "report" else wide)(a, client.say)
    url, token = a.url.rstrip("/"), client.key()
    try:
        model = client.request(url, "/v1/models", token=token, timeout=30).json()["data"][0]["id"]
        a.out.write_text(json.dumps(ask(url, model, token, a.wide), ensure_ascii=False), encoding="utf-8")
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError) as e:
        client.say(f"cannot ask: {type(e).__name__}: {client.snip(str(e), 200)}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(client.guarded(main))
