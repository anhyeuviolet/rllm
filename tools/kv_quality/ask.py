"""Asks a server the questions of make.py and reads the answers of several servers side by side.
Standard library only.

    python ask.py run CASES.json OUT.json --url URL --arm NAME [--model M] [--only 16k,64k] [--no-think] [--no-cuts] [--plain]
    python ask.py report BASE.json ARM.json ...
    python ask.py run CASES.json OUT.json --url URL --arm NAME --plain --no-cuts --ways think,service      a set of hops (make.py --hops)
    python ask.py hops BASE.json ARM.json                                  the tables and, as the last line, the verdict

`run` sends, for every context, each question four ways: greedy without thinking (with the 20 likeliest first tokens), with
thinking (effort high, temperature 0), with the defaults of the service and thinking (seed 1), and greedy without the code (blind,
variant a only). Then it cuts the text of variant a at given places and asks for the next token there with its 20 likeliest
(/v1/completions): how far the prediction itself moves, on real code, at every depth. --plain leaves the likelihoods out, for a
server that gives none. The key comes from NINFER_KEY and is never written.

`report` compares each ARM with BASE, question by question. It prints numbers and tests and judges nothing: which loss is
acceptable is for the reader to say. An arm that is the same server once more shows the noise. A flip is right when both variants are; a question that is right blind is left out.

The paired table has the difference of the shares of right answers over the same questions, each way of asking apart, with the
95 % interval of it. A flip is one question here as above, both variants together. (Seen with vLLM, 4 against 8 bits, thinking: -1.7,
from -3.8 to +0.4.) The questions of a context, in
both variants, share its text, so they are not independent draws: the interval goes by contexts (cluster-robust). With d the sum of (arm right - base right) and n the questions of a context, C
contexts and N questions, loss = sum d / N, its variance C / (C - 1) * sum (d - loss * n)^2 / N^2, and the interval is loss +- t *
its root, t of Student with C - 1 degrees of freedom. Arms that were asked other questions are refused.

`hops` judges one kind of question alone, the string that takes two steps to find, and it has a rule, written before the run. An
answer is right when its first line is the string; one cut by max_tokens is not right and is counted apart, and
the difference is given again without the questions cut on either side. Read is the way `think`, over all lengths; `service` stands beside it.

    ERROR   a request without an answer, or the two were not asked the same
    OPEN    BASE has fewer than 80 % right
    WORSE   the whole 95 % interval is below 0 and the difference is -3 points or more: the loss is sure, and as large as what was not to be lost
    HOLDS   the lower end is above -3 points. When the interval is below 0 too, a smaller loss is sure, and is said
    OPEN    the rest. When the interval is below 0, a loss is sure and its size is not
"""
import argparse
import concurrent.futures
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

WAYS = ("greedy", "think", "service")
FLOOR = 1e-6
# Points that may not be lost, and right answers of the base in % that make a comparison worth something.
LOSS, BASE_RIGHT = 3.0, 80.0
# With --ways: after so many failures in a row, each sent twice, nothing more is sent.
GONE = 8


def post(url, key, path, body):
    request = urllib.request.Request(url + path, json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    began = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            got = json.loads(response.read())
        choice, usage = got["choices"][0], got["usage"]
        details = usage.get("prompt_tokens_details") or {}
        out = dict(status=200, finish=choice["finish_reason"], prompt=usage["prompt_tokens"], tokens=usage["completion_tokens"], cached=details.get("cached_tokens") or 0)
        if "message" in choice:
            out["reply"] = choice["message"].get("content") or ""
            first = ((choice.get("logprobs") or {}).get("content") or [None])[0]
            if first:
                out["top"] = {t["token"]: round(t["logprob"], 5) for t in first["top_logprobs"]}
        else:
            out["reply"] = choice["text"]
            top = ((choice.get("logprobs") or {}).get("top_logprobs") or [None])[0]
            if top:
                out["top"] = {k: round(v, 5) for k, v in top.items()}
    except urllib.error.HTTPError as e:
        out = dict(status=e.code, error=e.read(400).decode(errors="replace").replace(key or "\0", "KEY"))
    except Exception as e:  # noqa: BLE001 - one request that fails must not lose the others
        out = dict(status=None, error=f"{type(e).__name__}: {e}")
    out["seconds"] = round(time.monotonic() - began, 3)
    return out


def body(model, text, ask, way, plain):
    content = (f"Here is a part of a code base.\n\n{text}\n\n" if way != "blind" else "") + ask
    out = dict(model=model, messages=[dict(role="user", content=content)])
    if way == "service":
        return dict(out, reasoning_effort="high", seed=1, max_tokens=6000)
    if way == "think":
        return dict(out, reasoning_effort="high", temperature=0, max_tokens=6000)
    out.update(reasoning_effort="none", temperature=0, max_tokens=40)
    return out if plain else dict(out, logprobs=True, top_logprobs=20)


def run(args):
    key, url = os.environ.get("NINFER_KEY", ""), args.url.rstrip("/")
    contexts = json.loads(args.cases.read_text(encoding="utf-8"))["contexts"]
    if args.only:
        contexts = [c for c in contexts if c["id"].split("-")[0] in args.only.split(",")]
    rows, lock, began = [], threading.Lock(), time.monotonic()

    chosen = args.ways.split(",") if args.ways else None
    if chosen and not set(chosen) <= {*WAYS, "blind"}:
        print(f"STOPPED: --ways {args.ways}")
        return 2

    in_a_row = [0]

    def one(c, q, way):
        if chosen and in_a_row[0] >= GONE:
            got = dict(status=None, error="not sent: the server is gone", seconds=0)
        else:
            got = post(url, key, "/v1/chat/completions", body(args.model, c["text"], q["ask"], way, args.plain))
        if got["status"] != 200 and chosen and in_a_row[0] < GONE:
            time.sleep(5)
            got = dict(post(url, key, "/v1/chat/completions", body(args.model, c["text"], q["ask"], way, args.plain)), again=got)
        with lock:
            in_a_row[0] = 0 if got["status"] == 200 else in_a_row[0] + 1
            rows.append(dict(id=q["id"], variant=c["variant"], tokens_asked=c["tokens"], kind=q["kind"], depth=q["depth"], way=way, answer=q["answer"], **got))

    def save():
        new = args.out.with_suffix(".new")
        new.write_text(json.dumps(dict(arm=args.arm, seconds=round(time.monotonic() - began, 1), rows=rows), ensure_ascii=False), encoding="utf-8")
        new.replace(args.out)

    with concurrent.futures.ThreadPoolExecutor(args.parallel) as pool:
        for c in contexts:
            at = time.monotonic()
            # The first alone: it reads the context, the others find it kept.
            first = chosen[0] if chosen else "greedy"
            one(c, c["questions"][0], first)
            ways = chosen or [w for w in (*WAYS, "blind") if (w not in ("think", "service") or not args.no_think) and (w != "blind" or c["variant"] == "a")]
            jobs = [(c, q, w) for w in ways for q in c["questions"] if (w, q["id"]) != (first, c["questions"][0]["id"])]
            list(pool.map(lambda j: one(*j), jobs))
            if not args.no_cuts and not args.plain:
                for n, cut in enumerate(c["cuts"]):
                    got = post(url, key, "/v1/completions", dict(model=args.model, prompt=c["text"][:cut], max_tokens=1, temperature=0, logprobs=20))
                    rows.append(dict(id=f"{c['id']}/{n}", variant="a", tokens_asked=c["tokens"], kind="cut", depth=round(cut / len(c["text"]), 3), way="cut", answer="", **got))
            save()
            mine = [x for x in rows if x["id"].split(".")[0].split("/")[0] == c["id"] and x["variant"] == c["variant"]]
            read = sum(x.get("prompt", 0) - x.get("cached", 0) for x in mine)
            print(f"{c['id']}{c['variant']}: {len(mine)} requests, {sum(x['status'] != 200 for x in mine)} failed, longest prompt {max(x.get('prompt', 0) for x in mine)}, "
                  f"read {read}, {time.monotonic() - at:.0f} s", flush=True)
    bad = [r for r in rows if r["status"] != 200]
    print(f"KV ASK {args.arm}: {len(rows)} requests in {time.monotonic() - began:.0f} s, {len(bad)} not 200")
    for r in bad[:3]:
        print("  ", r["id"], r["way"], r["status"], r.get("error"))
    return 1 if bad else 0


def right(row):
    text = re.sub(r"[\s*`\"']", "", row.get("reply", "")).rstrip(".").casefold()
    return text == row["answer"].casefold()


def head(reply):
    """The first line of an answer that is not empty: both servers often say on the next ones where they found it."""
    return reply.strip().split("\n", 1)[0]


def divergence(base, arm):
    """KL of two next-token distributions over the likeliest tokens of BASE; what lies outside is one more outcome."""
    p = {k: math.exp(v) for k, v in base.items()}
    # A token that ARM does not list is at most as likely as the last that it lists.
    least = min(arm.values())
    q = {k: math.exp(arm.get(k, least)) for k in p}
    rest_p, rest_q = max(FLOOR, 1 - sum(p.values())), max(FLOOR, 1 - sum(q.values()))
    return max(0.0, sum(x * math.log(max(x, FLOOR) / max(q[k], FLOOR)) for k, x in p.items()) + rest_p * math.log(rest_p / rest_q))


def sign_test(down, up):
    """Two-sided: the chance of a split at least this uneven if both were alike."""
    n, k = down + up, min(down, up)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def units(rows, way):
    """{unit: right}: a flip is one unit of two variants, the rest are one unit each variant."""
    out = {}
    for r in rows:
        if r["way"] != way:
            continue
        unit = (r["id"],) if r["kind"] == "flip" else (r["id"], r["variant"])
        out.setdefault(unit, []).append((right(r), r["kind"], r["tokens_asked"], r["depth"]))
    return {u: (all(x[0] for x in v), *v[0][1:]) for u, v in out.items() if v[0][1] != "flip" or len(v) == 2}


def student(p, df):
    """The quantile p > 0.5 of Student's t, from its density by Simpson's rule."""
    scale = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def below(t, steps=2000):
        h = t / steps
        area = sum((1 if i in (0, steps) else 4 if i % 2 else 2) * (1 + (i * h) ** 2 / df) ** (-(df + 1) / 2) for i in range(steps + 1))
        return .5 + scale * area * h / 3

    low, high = 0.0, 1.0
    while below(high) < p:
        high *= 2
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if below(middle) < p else (low, middle)
    return high


def paired(base, arm):
    """(questions, contexts, loss, half of its 95 % interval) in percentage points, for {unit: right} of the same units.
    The half is None below two contexts, where nothing says how much they differ."""
    clusters = {}
    for unit in base:
        d, n = clusters.get(context_of(unit[0]), (0, 0))
        clusters[context_of(unit[0])] = (d + arm[unit] - base[unit], n + 1)
    total, count = sum(n for _, n in clusters.values()), len(clusters)
    loss = sum(d for d, _ in clusters.values()) / total
    if count < 2:
        return total, count, 100 * loss, None
    spread = count / (count - 1) * sum((d - loss * n) ** 2 for d, n in clusters.values()) / total ** 2
    return total, count, 100 * loss, 100 * student(.975, count - 1) * math.sqrt(spread)


def context_of(question):
    return question.split(".")[0]


def asked(rows):
    """{(question, variant): (kind, answer)}: what makes two arms comparable."""
    return {(r["id"], r["variant"]): (r["kind"], r["answer"]) for r in rows if r["way"] in WAYS}


def share(rows):
    return f"{sum(x[0] for x in rows)} / {len(rows)}" if rows else "-"


def report(args):
    arms = [json.loads(p.read_text(encoding="utf-8")) for p in [args.base, *args.arms]]
    names = [a["arm"] for a in arms]
    questions = [asked(a["rows"]) for a in arms]
    for name, other in zip(names[1:], questions[1:]):
        differ = sorted(k for k in questions[0].keys() & other.keys() if questions[0][k] != other[k])
        if differ or not questions[0].keys() & other.keys():
            print(f"REFUSED: {name} was asked other questions than {names[0]}: {len(differ)} have another answer, {differ[:3]}")
            return 1
    blind = {r["id"] for a in arms for r in a["rows"] if r["way"] == "blind" and r["kind"] != "flip" and right(r)}
    print(f"arms: {', '.join(names)}; right without the code and left out: {len(blind)}")
    for a in arms:
        bad = sum(r["status"] != 200 for r in a["rows"])
        cut = sum(r.get("finish") == "length" for r in a["rows"] if r["way"] in ("think", "service"))
        print(f"NOTE {a['arm']}: {len(a['rows'])} requests, {bad} failed, {cut} answers with thinking cut by max_tokens, {a['seconds']} s")
    print("\n| Way | Questions | " + " | ".join(names) + " |\n| --- | --- |" + " ---: |" * len(names))
    table = {}
    for way in WAYS:
        got = [{u: x for u, x in units(a["rows"], way).items() if u[0] not in blind} for a in arms]
        # An arm that was not asked this way is left out of it, and does not take the others with it.
        both = set.intersection(*(set(g) for g in got if g)) if got[0] else set()
        table[way] = (got, both)
        if not both:
            continue
        got = [g if g else None for g in got]
        table[way] = (got, both)
        lengths = sorted({got[0][u][2] for u in both})
        for label, keep in [("all", lambda x: True), *((k, lambda x, k=k: x[1] == k) for k in ("flip", "copy", "hop")),
                            *((f"{n // 1000}K", lambda x, n=n: x[2] == n) for n in lengths), *((f"depth {d:.0%}", lambda x, d=d: x[3] == d) for d in (.1, .5, .9))]:
            print(f"| {way} | {label} | " + " | ".join(share([g[u] for u in both if keep(g[u])]) if g else "-" for g in got) + " |")
    print("\n| Against " + names[0] + " | Way | Only it right | Only " + names[0] + " right | p, two-sided |\n| --- | --- | ---: | ---: | ---: |")
    for n, name in enumerate(names[1:], 1):
        for way in WAYS:
            got, both = table[way]
            if both and got[n]:
                up, down = sum(got[n][u][0] and not got[0][u][0] for u in both), sum(got[0][u][0] and not got[n][u][0] for u in both)
                print(f"| {name} | {way} | {up} | {down} | {sign_test(down, up):.3f} |")
    print(f"\n| Against {names[0]}, paired | Way | Questions | Contexts | Difference, points | 95 % interval, by contexts |\n| --- | --- | ---: | ---: | ---: | --- |")
    for n, name in enumerate(names[1:], 1):
        for way, how in (("think", "thinking on, temperature 0"), ("service", "thinking on, defaults of the service"), ("greedy", "thinking off")):
            # Of these two arms: a third one that was cut short takes nothing from them.
            sides = [table[way][0][i] or {} for i in (0, n)]
            both = sides[0].keys() & sides[1].keys()
            if not both:
                continue
            of, contexts, loss, half = paired(*({u: side[u][0] for u in both} for side in sides))
            interval = "-" if half is None else f"{loss - half:+.1f} to {loss + half:+.1f}"
            print(f"| {name} | {how} | {of} | {contexts} | {loss:+.1f} | {interval} |")
            left = len(sides[0].keys() ^ sides[1].keys())
            if left:
                print(f"NOTE {name}, {how}: {left} questions were answered for one of the two only and are left out")
    tops = [{(r["id"], r["variant"], r["way"]): r["top"] for r in a["rows"] if r.get("top")} for a in arms]
    lengths = sorted({r["tokens_asked"] for r in arms[0]["rows"]})
    print("\n| First token against " + names[0] + " | Length | Places | KL mean | KL median | KL 95 % | Same likeliest token |\n| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for n, name in enumerate(names[1:], 1):
        for what in ("cut", "greedy"):
            for length in [*lengths, None]:
                keys = [k for k in tops[0] if k in tops[n] and k[2] == what and (length is None or k[0].startswith(f"{length // 1000}k-"))]
                if not keys:
                    continue
                kl = sorted(divergence(tops[0][k], tops[n][k]) for k in keys)
                same = sum(max(tops[0][k], key=tops[0][k].get) == max(tops[n][k], key=tops[n][k].get) for k in keys)
                label = "next token of the code" if what == "cut" else "answer to a question"
                print(f"| {name}, {label} | {f'{length // 1000}K' if length else 'all'} | {len(kl)} | {sum(kl) / len(kl):.4f} | {kl[len(kl) // 2]:.4f} | {kl[int(.95 * len(kl))]:.4f} | {same / len(kl):.1%} |")
    print()
    for n, name in enumerate(names[1:], 1):
        got, both = table["greedy"]
        if not both or not got[n]:
            continue
        lost = sorted(u for u in both if got[0][u][0] and not got[n][u][0])
        for u in lost[:12]:
            wrong = [f"{r['variant']}: {r['answer']!r} -> {r.get('reply', '')[:40]!r}" for r in arms[n]["rows"] if r["way"] == "greedy" and r["id"] == u[0] and not right(r)]
            print(f"NOTE lost by {name}, greedy: {u[0]} ({got[0][u][1]}, depth {got[0][u][3]:.0%}) {wrong}")
    return 0


def settle(loss, half, base):
    """The rule at the top, from the difference, half of its interval and the right answers of the base in %."""
    if half is None:
        return "OPEN", "one context says nothing about the next"
    ends, sure = f"{loss:+.1f} points, {loss - half:+.1f} to {loss + half:+.1f}", loss + half < 0
    if base < BASE_RIGHT:
        return "OPEN", f"{ends}, but the base has fewer than {BASE_RIGHT:g} % right: {base:.1f} %"
    if sure and loss <= -LOSS:
        return "WORSE", f"{ends}: a loss is sure, and it was measured as {LOSS:g} points or more"
    if loss - half > -LOSS:
        return "HOLDS", f"{ends}: a loss of {LOSS:g} points is out" + (", a smaller one is sure" if sure else "")
    return "OPEN", f"{ends}: a loss of {LOSS:g} points is not out" + (", and a loss is sure" if sure else "")


def hops(args):
    base, arm = (json.loads(p.read_text(encoding="utf-8")) for p in (args.base, args.arm))
    names, rows = [base["arm"], arm["arm"]], []
    why = []
    for a in (base, arm):
        mine = {}
        for x in a["rows"]:
            if (x["id"], x["way"]) in mine or x["kind"] != "hop" or x["variant"] != "a":
                why.append(f"{a['arm']}: {x['id']} {x['way']} stands twice, or is no hop of variant a")
            mine[x["id"], x["way"]] = x
            if x["status"] != 200:
                why.append(f"{a['arm']}: {x['id']} {x['way']} has no answer: {x['status']}")
        rows.append(mine)
    if rows[0].keys() != rows[1].keys() or any(rows[0][k][f] != rows[1][k][f] for k in rows[0].keys() & rows[1].keys() for f in ("answer", "tokens_asked", "prompt") if f in rows[0][k] and f in rows[1][k]):
        why.append("the two were not asked the same")
    if not any(way == "think" for _, way in rows[0]):
        why.append("nothing was asked with thinking")
    if why:
        for w in why[:12]:
            print(f"  {w}")
        print(f"HOP VERDICT ERROR: {names[1]} against {names[0]}: {len(why)} reasons")
        return 1
    fine = [{k: x["finish"] != "length" and right(dict(reply=head(x["reply"]), answer=x["answer"])) for k, x in mine.items()} for mine in rows]
    cut = [{k: x["finish"] == "length" for k, x in mine.items()} for mine in rows]
    lengths = sorted({x["tokens_asked"] for x in rows[0].values()})
    verdict = None
    for way in [w for w in ("think", "service") if any(k[1] == w for k in rows[0])]:
        print(f"\n{way}\n\n| Hops | Of | {names[0]}: right, wrong, cut | {names[1]}: right, wrong, cut | Lost, won | Difference, points | 95 %, by contexts | Without cut ones |\n| --- | ---: | --- | --- | --- | ---: | --- | --- |")
        slices = [("all", lambda x: True), *((f"{n // 1000}K", lambda x, n=n: x["tokens_asked"] == n) for n in lengths),
                  *((f"depth {k}/3", lambda x, k=k: min(2, int(3 * x["depth"])) == k - 1) for k in (1, 2, 3))]
        for label, keep in slices:
            part = [k for k in rows[0] if k[1] == way and keep(rows[0][k])]
            if not part:
                continue

            def measured(keys):
                of, contexts, loss, half = paired(*({(i,): f[i, w] for i, w in keys} for f in fine))
                return of, loss, None if half is None else max(half, 370 / of)
            of, loss, half = measured(part)
            whole = [k for k in part if not cut[0][k] and not cut[1][k]]
            other = "-"
            if whole:
                n, l2, h2 = measured(whole)
                other = f"{l2:+.1f}" + ("" if h2 is None else f" ({l2 - h2:+.1f} to {l2 + h2:+.1f})") + f", {n}"
            tell = [f"{sum(f[k] for k in part)}, {sum(not f[k] and not c[k] for k in part)}, {sum(c[k] for k in part)}" for f, c in zip(fine, cut)]
            down, up = sum(fine[0][k] and not fine[1][k] for k in part), sum(fine[1][k] and not fine[0][k] for k in part)
            print(f"| {label} | {of} | {tell[0]} | {tell[1]} | {down}, {up} | {loss:+.1f} | {'-' if half is None else f'{loss - half:+.1f} to {loss + half:+.1f}'} | {other} |")
            if verdict is None:
                verdict = settle(loss, half, 100 * sum(fine[0][k] for k in part) / of)
        shown = [k for k in rows[0] if k[1] == way and fine[0][k] and not fine[1][k]][:10]
        for k in shown:
            print(f"  lost: {k[0]}, {rows[1][k]['answer']!r} -> {rows[1][k]['reply'][:60]!r}{' (cut)' if cut[1][k] else ''}")
    print(f"\nHOP VERDICT {verdict[0]}: {names[1]} against {names[0]}, think, {verdict[1]}")
    return 0 if verdict[0] == "HOLDS" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ask.py")
    modes = parser.add_subparsers(dest="mode", required=True)
    a = modes.add_parser("run")
    a.add_argument("cases", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--url", required=True)
    a.add_argument("--arm", required=True)
    a.add_argument("--model", default="qwen4-35b-a3b")
    a.add_argument("--parallel", type=int, default=4)
    a.add_argument("--only")
    a.add_argument("--no-think", action="store_true")
    a.add_argument("--no-cuts", action="store_true")
    a.add_argument("--plain", action="store_true")
    a.add_argument("--ways", help="these ways and no other, such as think,service; a request that fails is sent once more")
    b = modes.add_parser("report")
    b.add_argument("base", type=Path)
    b.add_argument("arms", type=Path, nargs="+")
    h = modes.add_parser("hops")
    h.add_argument("base", type=Path)
    h.add_argument("arm", type=Path)
    args = parser.parse_args(argv)
    return dict(run=run, report=report, hops=hops)[args.mode](args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
