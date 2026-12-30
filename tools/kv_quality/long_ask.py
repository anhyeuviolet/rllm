"""Asks a server the questions of long_make.py, and judges one server against another on them; the
set of edits by the same rules. DIR is either set: which one, and what it needs, stands in its files.
Standard library only. An answer is right when its first line is the value: see The judge.

    python long_ask.py trial DIR TRIAL.json --url URL --arm NAME [the choice]   a few requests: does it work, and how long will it take
    python long_ask.py trial DIR TRIAL.json --arm NAME [--note TEXT]            whether there is such a trial already: exit code 0 or 1
    python long_ask.py forecast DIR A.jsonl A-TRIAL.json B.jsonl B-TRIAL.json --hours H [the choice]
    python long_ask.py run DIR OUT.jsonl --url URL --arm NAME [--model M] [the choice] [--budget SECONDS] [--same-as OTHER.jsonl]
                       [--begun] [--trial TRIAL.json] [--allow-rereads] [--note TEXT]
    python long_ask.py left DIR OUT.jsonl [the same choice, --same-as, --begun, --arm, --note]
                       how many requests are still to be sent: exit code 0 for none, 1 for some, 2 when OUT is of other settings
    python long_ask.py check DIR BASE.jsonl ARM.jsonl                           whether the two may be compared
    python long_ask.py report DIR BASE.jsonl ARM.jsonl [--floor 80] [--floor-each 70]             the tables and, as the last line, the verdict
    python long_ask.py estimate [DIR]                                           hours for both servers, and questions for the interval
                       The choice: [--ways think] [--from N] [--each N] [--only 300k,1048k]

`run` sends one request at a time, for a second one beside it would read the whole context once more (seen: four at once, four reads). For
each context: the opening, which is the text before the first sign that differs, as a prompt of its own; the 32 questions on variant a;
the 10 flips on variant b, which begins at the opening again; and the 32 questions without the code (`blind`). A context of the set of
edits has no variant b, so no opening either: its 18 questions, and the same without the code. The ways of asking are those of ask.py: `think` (effort high, temperature 0) is the one that is judged. `service` (seed 1, the defaults of the service) costs no
more reading. `greedy` (no thinking) has another first line in the prompt, so it reads every context anew. All with the same body
for both servers but for the name of the model. The key comes from NINFER_KEY and is never written.

A request that got no answer is sent again before the next context, twice at most and only while /health says 200. One that stays
without an answer does not end the run. OUT.jsonl gets a line for every request at once. A second `run` with the same OUT sends only what
has no answer yet; with other settings, or a server of another --note, it refuses. A budget ends between two contexts, never by what the
answers are. --same-as asks the contexts that the other server was asked, answered or not; --begun those that OUT has already.
Exit codes of `run`: 0 everything is answered; 1 some requests have no answer; 2 other settings; 3 the server is gone; 4 it does not find
a context again (every question would read it: --allow-rereads does that all the same); 5 the budget is used up; 6 so it is, and some
requests have no answer. After 1, 3, 5 and 6 the same command goes on.

`trial` sends a short request and one on the longest context of the choice: its opening, two questions on a and one on b. It fails when a
request does, or when the answers are thoughts or nothing; it says what a context will take, and whether prefixes are kept. On the set of
edits it is three questions on a and no opening: of 8, 16 and 32 edits, for a longer list may take longer thoughts. Two answers of the
three that are cut by max_tokens are a failure too; one is a WARNING, which the forecast says again. `forecast`
puts two trials together: hours for what is left with the answers as long as they were and with 200 and 1,000 tokens each, and how many
contexts fit in --hours.

`check` refuses two files that differ in the set, the prompts, the ways or the settings, in the tokens that the servers counted, in
which contexts were asked, or that have a request without an answer. `report` checks first and says REFUSED instead of a number.

The judge. An answer is right when its first line is the value: the questions ask for the value only, and both servers often give it on a
line of its own and then say where they found it. What follows is not read, and a value that stands further down is not right. (The first
run, 2026-12-27, took the whole answer, and with it about a quarter of the right ones for wrong.) A flip is one question of two answers, both
have to be right. A question that either server answers without the code, in
either variant's answer, is left out for both. An answer cut by max_tokens is not right, whatever it says, is counted on its own, and the
difference is given a second time without the questions that were cut on either side. Nothing is replaced, asked again or guessed. The
difference is that of the shares of right answers over the same questions, its 95 % interval goes by contexts (ask.py, `paired`), and it
is never taken for narrower than what so many questions can show when none differs: 3.7 / questions.

For the set of edits a table more, of each server on its own: which edit a wrong answer gave back, by 8, 16 and 32 edits. It is told and
not judged. `last but one` is one edit behind, `first` is all of them behind; with other old values it says how many edits behind they are.
This table alone also knows a value that is spelt otherwise (35,660 or 35660u32); that is no right answer here either.

The verdict, written before any run, and changed on 2026-12-27 between the first and the second (first line, shape, floors):

    ERROR   no verdict: a server gave no answer at all at some length, or its thoughts stand in the answers (a think tag, or more than one
            answer in ten that comes to its value only on its last line, or whose first line is longer than 200 characters. A value is one
            word with a digit in it, as all of both sets are. An answer that says it found nothing is wrong, and no thought)
    OPEN    the base has fewer than 80 % (--floor) right over all, or fewer than 70 % (--floor-each) at some length: then the two are not
            compared where it matters. (80 % at each length until 2026-12-27; it was changed before the second run)
    WORSE   the upper end is below -3 points, over all questions, for a length, for one side of token 262,144, or for one kind of question
            (flip, copy, hop: a sum can rise while what one kind needs is lost). In the set of edits, where one kind is all there is, 8, 16
            and 32 edits are each judged like a kind. One that is below -3 but not for sure is told beside the verdict
    HOLDS   the lower end over all questions is above -3 points, and at each of the three lengths the difference itself is above -3
    OPEN    none of these: too few questions to say. More contexts are the only way on
    REFUSED the two files cannot be compared
"""
import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import ask
import long_make
from ask import head

LOSS, FLOOR, FLOOR_EACH = 3.0, 80.0, 70.0
# A first line longer than this is no value; and more than this share of answers that have thoughts before them make no verdict.
WORDY, WORDY_SHARE = 200, .1
# Seconds that a server gets to be healthy again, rounds for what was lost, and failures in a row that a healthy server may have.
HEALTH_WAIT, ROUNDS, IN_A_ROW = 60, 2, 8
# Ways that share the first line of the prompt share what a server has read.
GROUPS = (("think", "service"), ("greedy",))
KINDS = ("flip", "copy", "hop", "edits")
EDITED = tuple(f"{n} edits" for n in long_make.COUNTS)
READY = "Reply with the word ready."
FORMAT = 1


def stop(why):
    print(f"STOPPED: {why}")
    raise SystemExit(2)


def load_set(folder, each=None, only=None, since=1):
    index = json.loads((folder / "index.json").read_text(encoding="utf-8"))
    if index["hash"] != long_make.index_hash(index["contexts"]):
        stop("index.json is not what it says it is")
    chosen = [e for e in index["contexts"] if since <= int(e["id"].split("-")[1]) <= (each or 10 ** 9) and (not only or e["id"].split("-")[0] in only.split(","))]
    return index, chosen


def load_context(folder, e):
    c = json.loads((folder / f"{e['id']}.json").read_text(encoding="utf-8"))
    b = long_make.apply(c["text"], c["edits"])
    if (long_make.sha(c["text"]), long_make.sha(b)) != (e["a"], e["b"]):
        stop(f"{e['id']}.json is not the one of index.json")
    return c, dict(a=c["text"], b=b)


def digest(body):
    return hashlib.sha256(json.dumps({k: v for k, v in body.items() if k != "model"}, sort_keys=True).encode()).hexdigest()


def keys_of(e, questions, ways):
    """Every request of a context, in the order in which they go out: (key, variant, way, question or None)."""
    out = []
    for group in GROUPS:
        mine = [w for w in group if w in ways]
        if not mine:
            continue
        if e["opening"]:
            out.append((f"{e['id']}|a|open-{group[0]}", "a", group[0], None))
        for variant in "ab":
            out += [(f"{q['id']}|{variant}|{w}", variant, w, q) for w in mine for q in questions if variant == "a" or q["kind"] == "flip"]
    return out + [(f"{q['id']}|a|blind", "a", "blind", q) for q in questions]


def body_of(model, c, texts, variant, way, q):
    if q is None:
        return dict(ask.body(model, c["text"][:c["opening"]["at"]], READY, way, True), max_tokens=1)
    return ask.body(model, texts[variant], q["ask"], way, True)


def load_run(path):
    """(header, {key: the row that counts}): the last of a key, but an answer is never replaced by a failure. A line that was being
    written when the machine or the program ended is left out."""
    header, rows = None, {}
    if not path.exists():
        return header, rows
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if "set" in row:
            header = header or row
        elif row["key"] not in rows or rows[row["key"]]["status"] != 200:
            rows[row["key"]] = row
    return header, rows


def answered(rows, wanted):
    return [k for k in wanted if rows.get(k, {}).get("status") == 200]


def settings(index, ways):
    return dict(set=index["hash"], ways=[w for g in GROUPS for w in g if w in ways], format=FORMAT, limits={w: ask.body("", "", "", w, True)["max_tokens"] for w in ("think", "service", "greedy")})


def selection(args):
    index, chosen = load_set(args.dir, args.each, args.only, args.since)
    ways = args.ways.split(",")
    if set(ways) - set(ask.WAYS):
        stop(f"the ways are {', '.join(ask.WAYS)}")
    if getattr(args, "same_as", None):
        header, rows = load_run(args.same_as)
        if not header or {k: header[k] for k in ("set", "ways", "format", "limits")} != settings(index, ways):
            stop(f"{args.same_as} is of another set or other ways of asking")
        # Asked from end to end. What got no answer there can still get one, and must not cost this server the context.
        chosen = [e for e in chosen if all(k in rows for k, *_ in keys_of(e, questions_of(args.dir, e), ways))]
    if getattr(args, "begun", False):
        begun = {r["context"] for r in load_run(args.out)[1].values()}
        chosen = [e for e in chosen if e["id"] in begun]
    return index, chosen, ways


def questions_of(folder, e):
    return json.loads((folder / f"{e['id']}.json").read_text(encoding="utf-8"))["questions"]


def other_settings(header, index, ways, arm, note):
    """In what OUT was begun otherwise. The note has the image and the flags of the server: answers of two builds are not one arm."""
    mine = dict(settings(index, ways), **(dict(arm=arm) if arm else {}), **(dict(note=note) if note else {}))
    return [k for k in mine if header and header.get(k) != mine[k]]


def left(args):
    index, chosen, ways = selection(args)
    header, rows = load_run(args.out)
    differ = other_settings(header, index, ways, args.arm, args.note)
    if differ:
        stop(f"{args.out} was begun with another {', '.join(differ)}: move it away to begin anew")
    wanted = [k for e in chosen for k, *_ in keys_of(e, questions_of(args.dir, e), ways)]
    missing = len(wanted) - len(answered(rows, wanted))
    print(f"LEFT {missing} of {len(wanted)} requests in {len(chosen)} contexts")
    return 1 if missing else 0


def healthy(url, wait=None):
    """Whether /health says 200 within `wait` seconds."""
    until = time.monotonic() + (HEALTH_WAIT if wait is None else wait)
    while True:
        try:
            with urllib.request.urlopen(url + "/health", timeout=10) as got:
                if got.status == 200:
                    return True
        except (OSError, urllib.error.URLError, ValueError):
            pass
        if time.monotonic() >= until:
            return False
        time.sleep(1)


class Gone(Exception):
    pass


class NotKept(Exception):
    pass


def run(args):
    index, chosen, ways = selection(args)
    key, url = os.environ.get("NINFER_KEY", ""), args.url.rstrip("/")
    header, rows = load_run(args.out)
    differ = other_settings(header, index, ways, args.arm, args.note)
    if differ:
        stop(f"{args.out} was begun with another {', '.join(differ)}: move it away to begin anew")
    trial = load_trial(args.trial, index, args.arm, args.note) if args.trial else None
    began, seconds, sent, lost, out_of_time = time.monotonic(), {}, 0, 0, False
    # A line that was cut short must not take the next one with it.
    cut = args.out.exists() and args.out.stat().st_size and not args.out.read_bytes().endswith(b"\n")
    with args.out.open("a", encoding="utf-8", newline="\n") as file:
        def put(row):
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
            file.flush()
        if cut:
            file.write("\n")
        if not header:
            put(dict(settings(index, ways), arm=args.arm, note=args.note))
        try:
            for e in chosen:
                plan = keys_of(e, questions_of(args.dir, e), ways)
                missing = [p for p in plan if rows.get(p[0], {}).get("status") != 200]
                if not missing:
                    continue
                if args.budget and len(missing) > len(plan) / 4:
                    guess = max(seconds.get(e["tokens"], [0])) or context_seconds(e, len(plan) - e["questions"], args.arm, trial)
                    rest = args.budget - (time.monotonic() - began)
                    if guess > rest:
                        print(f"BUDGET {args.arm}: {e['id']} would take about {guess:.0f} s, and {rest:.0f} s are left")
                        out_of_time = True
                        break
                c, texts = load_context(args.dir, e)
                at, state = time.monotonic(), dict(read=0, whole=0, row=0, follow=None)

                def one(p):
                    """Sends one request, and keeps the row; whether it got an answer."""
                    k, variant, way, q = p
                    body = body_of(args.model, c, texts, variant, way, q)
                    got = ask.post(url, key, "/v1/chat/completions", body)
                    row = dict(key=k, id=q["id"] if q else e["id"], context=e["id"], variant=variant, way=way if q else "open", sent=digest(body), **got)
                    if got["status"] == 200 or rows.get(k, {}).get("status") != 200:
                        rows[k] = row
                        put(row)
                    if got["status"] != 200:
                        state["row"] += 1
                        state["follow"] = None
                        print(f"  {k}: {got['status']} {str(got.get('error'))[:200]}", flush=True)
                        # A request may be lost, a server may not: without a health check nothing more is sent.
                        # One that lets requests run into the time limit is given three of them, not eight times 15 minutes.
                        if not healthy(url) or state["row"] >= (3 if got["status"] is None else IN_A_ROW):
                            raise Gone(f"{k} got no answer, {state['row']} in a row")
                        return False
                    state["row"] = 0
                    new = got["prompt"] - got["cached"]
                    state["read"] += new
                    if way != "blind" and q:
                        # The first of a variant reads; the next ones should not.
                        here = (variant, group_of(way))
                        state["whole"] += state["follow"] == here and new > got["prompt"] / 2
                        state["follow"] = here
                        if state["whole"] >= 2 and not args.allow_rereads:
                            raise NotKept(f"{k} read {new} of {got['prompt']} tokens anew behind a question on the same text. Each of the {len(plan) - e['questions']} requests on a "
                                          "context would: --allow-rereads, with fewer contexts, or a server that keeps prefixes")
                    return True

                # What a server kept in an earlier run is gone: the opening goes out again before the questions that are left.
                groups = {group_of(p[2]) for p in missing}
                todo = [p for p in plan if p in missing or not p[3] and group_of(p[2]) in groups]
                for turn in range(1 + ROUNDS):
                    if turn:
                        print(f"  {e['id']}: {len(todo)} without an answer are asked again", flush=True)
                    sent += len(todo)
                    one_by_one = [(p, one(p)) for p in todo]
                    todo = [p for p, fine in one_by_one if not fine and rows[p[0]]["status"] != 200]
                    if not todo:
                        break
                lost += len(todo)
                took = time.monotonic() - at
                if len(missing) == len(plan):
                    seconds.setdefault(e["tokens"], []).append(took)
                print(f"{e['id']}: {len(plan)} requests, read {state['read']:,} tokens = {state['read'] / e['end']:.2f} times the context, {took:.0f} s" + (f", {len(todo)} WITHOUT AN ANSWER" if todo else ""), flush=True)
        except Gone as why:
            print(f"SERVER GONE {args.arm}: {why}")
            return 3
        except NotKept as why:
            print(f"NOT KEPT {args.arm}: {why}")
            return 4
    print(f"LONG ASK {args.arm}: {sent} requests in {time.monotonic() - began:.0f} s, {lost} without an answer" + (", the budget is used up" if out_of_time else ""))
    return (6 if lost else 5) if out_of_time else 1 if lost else 0


def group_of(way):
    return next((n for n, g in enumerate(GROUPS) if way in g), None)


# ---------------------------------------------------------------- the trial

def right(row, answer):
    return ask.right(dict(reply=head(row.get("reply", "")), answer=answer))


def shaped(line):
    """Whether a line is something like a value, right or wrong: one word with a digit in it."""
    said = re.sub(r"[*`\"']", "", line).strip()
    return len(said.split()) == 1 and any(c.isdigit() for c in said)


def mutters(reply):
    """Whether thoughts seem to stand before an answer: it comes to a value on its last line only, or begins with a very long line."""
    first, last = head(reply), reply.strip().rsplit("\n", 1)[-1]
    return not shaped(first) and (shaped(last) or len(first) > WORDY)


def spoilt(replies):
    """Why these answers of one server with thinking are no answers, or None."""
    if not any(r.strip() for r in replies):
        return "no answer at all"
    if any("<think>" in r or "</think>" in r for r in replies):
        return "its thoughts stand in the answers"
    given = [r for r in replies if r.strip()]
    odd = sum(map(mutters, given))
    if odd > WORDY_SHARE * len(given):
        return f"{odd} of {len(given)} answers have words before their value: thoughts, it seems"
    return None


def load_trial(path, index, arm, note):
    """The trial of this server on this set, or None."""
    try:
        got = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return got if (got["set"], got["arm"]) == (index["hash"], arm) and (not note or got["note"] == note) else None


def trial_cuts(raw):
    """The questions of a trial whose answer was cut by max_tokens. The opening asks for one token, and the short request may use up its 300."""
    return [name for name, r in raw.items() if name not in ("short", "opening") and r["finish"] == "length"]


def warn(got):
    cut = trial_cuts(got.get("raw", {}))
    if cut:
        print(f"WARNING {got['arm']}: a trial answer was cut by max_tokens ({', '.join(cut)}): in the run such answers are not right")


def trial(args):
    index, chosen, ways = selection(args)
    if not args.url:
        there = load_trial(args.out, index, args.arm, args.note)
        # One on a shorter context says nothing about the longest of this choice. One that found no context again lets nobody go on, unless
        # that is wanted.
        there = there and there["tokens"] >= max((e["tokens"] for e in chosen), default=0) and (there["kept"] or args.allow_rereads)
        print(f"TRIAL {args.arm}: {'done' if there else 'none yet'}")
        return 0 if there else 1
    key, url = os.environ.get("NINFER_KEY", ""), args.url.rstrip("/")
    # Of the longest contexts the one with the longest opening: it shows whether variant b begins there, for the fewest tokens.
    e = max(chosen, key=lambda e: (e["tokens"], e["opening"] / e["end"]))
    c, texts = load_context(args.dir, e)
    flips, qs = [q for q in c["questions"] if q["kind"] == "flip"], c["questions"]
    counting = dict(model=args.model, messages=[dict(role="user", content="Write the numbers from 1 to 120, separated by commas.")], reasoning_effort="none", temperature=0, max_tokens=300)
    if once(e):
        # The first, the middle and the last one are of 8, 16 and 32 edits: what an answer takes grows with them.
        plan = [("a", "a", qs[0]), ("a again", "a", qs[len(qs) // 2]), ("a at last", "a", qs[-1])]
    else:
        plan = [("opening", "a", None), ("a", "a", flips[0]), ("a again", "a", flips[1]), ("b", "b", flips[0])]
    asks = [("short", counting)] + [(name, body_of(args.model, c, texts, variant, ways[0], q)) for name, variant, q in plan]
    got = {}
    for name, body in asks:
        got[name] = r = ask.post(url, key, "/v1/chat/completions", body)
        said = f"{r['seconds']:.1f} s, {r['prompt']:,} tokens, {r['cached']:,} of them kept, {r['tokens']} written, {head(r['reply'])[:40]!r}" if r["status"] == 200 else f"{r['status']} {str(r.get('error'))[:200]}"
        print(f"  trial {args.arm}, {name}: {said}", flush=True)
        if r["status"] != 200:
            print(f"TRIAL FAILED {args.arm}: {name}")
            return 1
    answers = [name for name, _, q in plan if q]
    replies = [got[k]["reply"] for k in answers]
    # Three answers cannot show a share: here it says it when all have words before their value.
    cut = trial_cuts(got)
    why = f"{len(cut)} of {len(answers)} answers were cut by max_tokens: {', '.join(cut)}" if len(cut) > 1 else "no answer at all" if not any(r.strip() for r in replies) else "its thoughts stand in the answers" if any("think>" in r for r in replies) or all(mutters(r) for r in replies if r.strip()) else None
    if why:
        print(f"TRIAL FAILED {args.arm}: {why}")
        return 1
    side, speed = 1 if "vllm" in args.arm else 0, max(1.0, got["short"]["tokens"] / max(.001, got["short"]["seconds"]))
    writing = lambda r: r["tokens"] / speed  # noqa: E731
    new = lambda r: r["prompt"] - r["cached"]  # noqa: E731
    follow = got["a again"]
    kept, opened = new(follow) < follow["prompt"] / 2, not once(e) and new(got["b"]) < got["b"]["prompt"] - e["opening"] / 2
    # Both together read the context once; or twice, when the opening was not found again.
    planned = reading(e["end"])[side] + (0 if once(e) or new(got["a"]) < e["end"] - e["opening"] / 2 else reading(e["opening"])[side])
    slower = max(.05, ((0 if once(e) else got["opening"]["seconds"]) + got["a"]["seconds"] - writing(got["a"])) / planned)
    out = dict(set=index["hash"], arm=args.arm, note=args.note, context=e["id"], tokens=e["tokens"], end=e["end"], kept=kept, opened=opened, slower=round(slower, 4), speed=round(speed, 2),
               again=round(max(.05, follow["seconds"] - writing(follow)) if kept else .4, 3), answer=round(sum(got[k]["tokens"] for k in answers) / 3), raw=got)
    long_make.write(args.out, out)
    warn(out)
    print(f"TRIAL OK {args.arm}: {e['id']}, a read takes {slower:.2f} times the estimate, {speed:.0f} tokens a second, {out['answer']} tokens an answer; a context is {'kept' if kept else 'NOT KEPT'} for the next question, "
          + ("there is no variant b" if once(e) else f"variant b {'begins at the opening' if opened else 'reads everything'}"))
    return 0 if kept or args.allow_rereads else 4


def once(e):
    """Whether a context has no variant b, by its entry in the index."""
    return e["a"] == e["b"]


def reads_of(e):
    return 1 if once(e) else 2 - e["opening"] / e["end"]


def context_seconds(e, requests, arm, got=None, answer=None):
    """Seconds for a whole context: from the trial of that server, or else by the estimate."""
    side = 1 if "vllm" in arm else 0
    if not got:
        return costs(e["tokens"], reads_of(e), requests, answer or 200, e["questions"])[side]
    whole, begin = reading(e["end"])[side], reading(e["opening"])[side] if got["opened"] else 0
    reads = got["slower"] * ((whole if once(e) else 2 * whole - begin) if got["kept"] else requests * whole)
    return reads + requests * (got["again"] * e["end"] / got["end"] + (answer or got["answer"]) / got["speed"]) + e["questions"] * .3


def forecast(args):
    index, chosen, ways = selection(args)
    arms = []
    for out, path in ((args.a, args.a_trial), (args.b, args.b_trial)):
        try:
            got = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            stop(f"no trial {path}")
        rows, todo = load_run(out)[1], []
        for e in chosen:
            keys = [k for k, *_ in keys_of(e, questions_of(args.dir, e), ways)]
            todo.append((e, len(keys) - e["questions"], 1 - len(answered(rows, keys)) / len(keys)))
        arms.append((got, todo))
    limit = args.hours * 3600
    print(f"| Tokens an answer | {arms[0][0]['arm']}, hours | {arms[1][0]['arm']}, hours | Both | Contexts that fit in {args.hours:g} h |\n| --- | ---: | ---: | ---: | ---: |")
    budget = fit = None
    for label, answer in (("as in the trials: " + " and ".join(str(got["answer"]) for got, _ in arms), None), ("200", 200), ("1,000", 1_000)):
        each = [[part * context_seconds(e, n, got["arm"], got, answer) for e, n, part in todo] for got, todo in arms]
        # A tenth is left for the changes of server and for what the trials did not see.
        used, count = 0, 0
        for x in zip(*each):
            used += sum(x)
            if used > .9 * limit:
                break
            count += 1
        print(f"| {label} | {sum(each[0]) / 3600:.1f} | {sum(each[1]) / 3600:.1f} | {sum(map(sum, each)) / 3600:.1f} | {count} of {len(chosen)} |")
        if budget is None:
            fit, both = count, sum(map(sum, each))
            budget = .9 * limit * sum(each[0]) / both if both else 0
    for got, _ in arms:
        warn(got)
    print(f"FORECAST fit={fit} of={len(chosen)} budget={budget:.0f}")
    return 0 if fit or not chosen else 1


# ---------------------------------------------------------------- the judge

def compare(folder, base, arm):
    """Why the two files cannot be compared, and what they hold: (reasons, [headers], [rows], contexts)."""
    index, chosen = load_set(folder)
    (ha, ra), (hb, rb) = load_run(base), load_run(arm)
    if not ha or not hb:
        return ["a file has no answers"], [ha, hb], [ra, rb], []
    why = []
    for name in ("set", "ways", "format", "limits"):
        if ha.get(name) != hb.get(name):
            why.append(f"{name} differs: {ha.get(name)} and {hb.get(name)}")
    if ha["set"] != index["hash"]:
        why.append(f"they were asked the set {ha['set'][:16]}, and {folder} has {index['hash'][:16]}")
    if ha.get("arm") == hb.get("arm"):
        why.append(f"both are of {ha.get('arm')}")
    if why:
        return why, [ha, hb], [ra, rb], []
    contexts, counts, asked = [], 0, {r["context"] for rows in (ra, rb) for r in rows.values()}
    for e in chosen:
        # Of a context that nobody was asked not even the file has to be there.
        if e["id"] not in asked:
            continue
        questions = questions_of(folder, e)
        wanted = [k for k, *_ in keys_of(e, questions, ha["ways"])]
        have = [len(answered(r, wanted)) for r in (ra, rb)]
        if have != [len(wanted)] * 2:
            why.append(f"{e['id']}: {have[0]} and {have[1]} of {len(wanted)} requests are answered")
            continue
        differ = [k for k in wanted if ra[k]["sent"] != rb[k]["sent"]]
        if differ:
            why.append(f"{e['id']}: {len(differ)} prompts differ, first {differ[0]}")
        prompts = {f"{q['id']}|{v}|{w}": n for q in questions for v, n in zip("ab", q["prompts"]) for w in ("think", "service")}
        for k in wanted:
            if ra[k]["prompt"] != rb[k]["prompt"] or prompts.get(k, ra[k]["prompt"]) != ra[k]["prompt"]:
                counts += 1
                if counts == 1:
                    why.append(f"{k}: {ra[k]['prompt']} and {rb[k]['prompt']} tokens as the servers counted, {prompts.get(k, 'not known')} by the set")
        contexts.append((e, questions))
    if counts > 1:
        why.append(f"{counts} prompts in all have other counts")
    if not contexts and not why:
        why.append("no context was asked")
    return why, [ha, hb], [ra, rb], contexts


def check(args):
    why, headers, _, contexts = compare(args.dir, args.base, args.arm)
    for w in why[:12]:
        print(f"  {w}")
    names = " and ".join(str((h or {}).get("arm")) for h in headers)
    print(f"CHECK REFUSED {names}: {len(why)} reasons" if why else f"CHECK OK {names}: {len(contexts)} contexts, the same set, prompts, ways and settings, every request answered")
    return 1 if why else 0


def blind_right(row, q):
    """Whether an answer that was given without the code is one of the answers: of either variant for a flip."""
    return any(right(row, a) for a in q["answers"])


def judge(contexts, rows, way):
    """{question id: (right, cut, question, context)} of one server."""
    out = {}
    for e, questions in contexts:
        for q in questions:
            got = [rows[f"{q['id']}|{v}|{way}"] for v in ("ab" if q["kind"] == "flip" else "a")]
            cut = any(r["finish"] == "length" for r in got)
            fine = not cut and all(right(r, a) for r, a in zip(got, q["answers"]))
            out[q["id"]] = (fine, cut, q, e)
    return out


def interval(base, arm, ids):
    """(questions, contexts, difference, half) in points. Never narrower than what the number of questions alone can show."""
    of, contexts, loss, half = ask.paired({(i,): base[i][0] for i in ids}, {(i,): arm[i][0] for i in ids})
    return of, contexts, loss, None if half is None else max(half, 370 / of)


def plain(value):
    """A value however it is spelt: 35,660 and 35660u32 are 35660, amber_4711 is amber-4711. For the table of edits only."""
    text = re.sub(r"[\s*`\"']", "", value).rstrip(".;").casefold()
    if text[:1].isdigit():
        text = re.sub(r"\.0{1,2}$", "", re.sub(r"_?[ui](8|16|32|64|128|size)$", "", text))
    return re.sub(r"[^a-z0-9]", "", text)


def edit_of(row, q, others):
    """Which edit an answer gave back: ("old", how many edits behind the last one), ("other", None) for a value that another name has or
    had, ("else", None) for anything else. ("else", 0) is the last one in another spelling: no right answer, as everywhere."""
    said = plain(head(row.get("reply", "")))
    for behind, value in enumerate([q["answers"][0], *reversed(q["older"])]):
        if said == plain(value):
            return ("old" if behind or right(row, value) else "else"), behind
    return ("other" if said in map(plain, others) else "else"), None


def edits_table(contexts, rows, names, way, ids):
    """What each server gave back for the last of many edits, by how many there were."""
    counts = {}
    for e, questions in contexts:
        for q in questions:
            if q["kind"] == "edits" and q["id"] in ids:
                others = [v for o in questions if o is not q and o["kind"] == "edits" for v in (*o["answers"], *o["older"])]
                counts.setdefault(q["count"], []).append((q, others))
    if not counts:
        return
    print("\n| Edits | Server | Of | Right | Last but one | An older one | First | A value of another name | Something else | Cut | Older ones, edits behind the last: how often |\n"
          "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
    for count in sorted(counts):
        for name, r in zip(names, rows):
            tally, behind = dict.fromkeys(("right", "before", "older", "first", "other", "else", "cut"), 0), {}
            for q, others in counts[count]:
                row = r[f"{q['id']}|a|{way}"]
                what, far = edit_of(row, q, others)
                if row["finish"] == "length":
                    what = "cut"
                elif what == "old":
                    what = "right" if far == 0 else "first" if far == count - 1 else "before" if far == 1 else "older"
                if what == "older" or what == "else" and far == 0:
                    behind[far] = behind.get(far, 0) + 1
                tally[what] += 1
            print(f"| {count} | {name} | {len(counts[count])} | {' | '.join(map(str, tally.values()))} | {', '.join(f'{k}: {n}' if k else f'the last, spelt otherwise: {n}' for k, n in sorted(behind.items())) or '-'} |")


def slices(e_and_q):
    """[(label, which questions)]: those that the verdict looks at, and those that are only told."""
    lengths = sorted({e["tokens"] for e, _ in e_and_q})
    out = [("all", lambda q, e: True)]
    out += [(f"{n // 1000}K", lambda q, e, n=n: e["tokens"] == n) for n in lengths]
    out += [("before token 262,144", lambda q, e: not q["far"]), ("behind token 262,144", lambda q, e: q["far"])]
    out += [(k, lambda q, e, k=k: q["kind"] == k) for k in KINDS]
    # Of the set of edits only, where the kind is the same as all.
    out += [(label, lambda q, e, n=n: q.get("count") == n) for label, n in zip(EDITED, long_make.COUNTS)]
    eighths = [(f"eighth {n}", lambda q, e, n=n: q["eighth"] == n) for n in range(1, 9)]
    return out, eighths


def report(args):
    why, headers, rows, contexts = compare(args.dir, args.base, args.arm)
    if why:
        for w in why[:12]:
            print(f"  {w}")
        print(f"LONG VERDICT REFUSED: {len(why)} reasons why the two cannot be compared")
        return 1
    names = [h["arm"] for h in headers]
    known = {q["id"]: q for _, questions in contexts for q in questions}
    guessed = sorted(i for i, q in known.items() if any(blind_right(r[f"{i}|a|blind"], q) for r in rows))
    edits = any(q["kind"] == "edits" for q in known.values())
    print(f"{'the set of edits: ' if edits else ''}{names[1]} against {names[0]}: {len(contexts)} contexts, {len(known)} questions, set {headers[0]['set'][:16]}")
    for h in headers:
        print(f"  {h['arm']}: {h.get('note') or 'nothing noted'}")
    print(f"right without the code on either side and left out: {len(guessed)} {guessed[:5]}")
    print("judged: the first line of an answer")
    print(f"rule: HOLDS when the lower end over all is above -{LOSS:g} points and the difference at each length is, with {names[0]} right on at least {args.floor:g} % over all and {args.floor_each:g} % at each length; "
          f"WORSE when an upper end is below -{LOSS:g}, over all, at a length, on one side of token 262,144 or for {'8, 16 or 32 edits' if edits else 'one kind of question'}")
    broken = []
    for way in (w for w in headers[0]["ways"] if w != "greedy"):
        for name, r in zip(names, rows):
            for n in sorted({e["tokens"] for e, _ in contexts}):
                why = spoilt([r[k]["reply"] for e, questions in contexts if e["tokens"] == n for k, _, w, q in keys_of(e, questions, [way]) if q and w == way])
                if why:
                    broken.append(f"{name}, {way}, {n:,} tokens: {why}")
    verdict = None
    for way in headers[0]["ways"]:
        base, arm = (judge(contexts, r, way) for r in rows)
        ids = [i for i in known if i not in guessed]
        main_ones, more = slices(contexts)
        print(f"\n## {way}\n\n| Questions | Of | {names[0]}: right, wrong, cut | {names[1]}: right, wrong, cut | Difference, points | 95 %, by contexts | Without cut ones |\n| --- | ---: | --- | --- | ---: | --- | --- |")
        said = {}
        for label, keep in main_ones + more:
            part = [i for i in ids if keep(known[i], base[i][3])]
            if not part:
                continue
            tell = lambda s: f"{sum(s[i][0] for i in part)}, {sum(not s[i][0] and not s[i][1] for i in part)}, {sum(s[i][1] and not s[i][0] for i in part)}"  # noqa: E731
            of, count, loss, half = interval(base, arm, part)
            said[label] = (loss, half, 100 * sum(base[i][0] for i in part) / of)
            whole = [i for i in part if not base[i][1] and not arm[i][1]]
            other = "-"
            if whole:
                n, _, l2, h2 = interval(base, arm, whole)
                other = f"{l2:+.1f}" + ("" if h2 is None else f" ({l2 - h2:+.1f} to {l2 + h2:+.1f})") + f", {n}"
            print(f"| {label} | {of} | {tell(base)} | {tell(arm)} | {loss:+.1f} | {'-' if half is None else f'{loss - half:+.1f} to {loss + half:+.1f}'} | {other} |")
        print(f"\nonly {names[0]} right: {sum(base[i][0] and not arm[i][0] for i in ids)}; only {names[1]} right: {sum(arm[i][0] and not base[i][0] for i in ids)}; "
              f"p {ask.sign_test(sum(base[i][0] and not arm[i][0] for i in ids), sum(arm[i][0] and not base[i][0] for i in ids)):.3f}")
        for i in [i for i in ids if base[i][0] and not arm[i][0]][:12]:
            q = known[i]
            wrong = [(v, a, head(rows[1][f"{i}|{v}|{way}"].get("reply", ""))[:40]) for v, a in zip("ab", q["answers"]) if not right(rows[1][f"{i}|{v}|{way}"], a)]
            where = f"{q['count']} edits, the last two at tokens {q['needs'][-2:]}" if q["kind"] == "edits" else f"{q['kind']}, needs tokens {q['needs']}"
            print(f"  lost by {names[1]}: {i} ({where}) {wrong}")
        edits_table(contexts, rows, names, way, set(ids))
        if way == headers[0]["ways"][0]:
            word, reason = settle(said, [label for label, _ in main_ones], args.floor, args.floor_each)
            verdict = word, reason + unsure(said)
    word, reason = verdict
    if broken:
        word, reason = "ERROR", f"no verdict: {'; '.join(broken[:4])}"
    print(f"\nLONG VERDICT {word}: {names[1]} against {names[0]}, {headers[0]['ways'][0]}, {reason}")
    return 0 if word == "HOLDS" else 1


def settle(said, labels, floor=FLOOR, floor_each=FLOOR_EACH):
    """HOLDS, WORSE or OPEN by the rule at the top, from {label: (difference, half, right answers of the base in %)}."""
    loss, half, _ = said["all"]
    if half is None:
        return "OPEN", "one context says nothing about the next"
    lengths = [f"{n // 1000}K" for n in long_make.LENGTHS]
    ends = f"{loss:+.1f} points, {loss - half:+.1f} to {loss + half:+.1f}"
    worse = [label for label in labels if label in said and said[label][1] is not None and sum(said[label][:2]) < -LOSS]
    lost = f"more than {LOSS:g} points lost for sure: {', '.join(worse)}"
    low = [f"{n} {said[n][2]:.1f} % of {least:g}" for n, least in (("all", floor), *((n, floor_each) for n in lengths)) if n in said and said[n][2] < least]
    if low:
        return "OPEN", f"{ends}, but the base has too few right: {', '.join(low)}" + (f" ({lost})" if worse else "")
    if worse:
        return "WORSE", f"{ends}; {lost}"
    if loss - half <= -LOSS:
        return "OPEN", f"{ends}, a loss of {LOSS:g} is not out: too few questions"
    missing = [n for n in lengths if n not in said]
    if missing:
        return "OPEN", f"{ends}, but no context of {', '.join(missing)} was asked"
    near = [f"{n} {said[n][0]:+.1f}" for n in lengths if said[n][0] <= -LOSS]
    if near:
        return "OPEN", f"{ends}, but the difference at one length is not above -{LOSS:g}: {', '.join(near)}"
    return "HOLDS", f"{ends}, a loss of {LOSS:g} is out, and no length has one"


def unsure(said):
    """What stands beside the verdict: the kinds, and the counts of edits, that were measured below -LOSS, but not for sure."""
    out = []
    for label in (*KINDS[:3], *EDITED):
        loss, half, _ = said.get(label, (0, None, 0))
        if loss < -LOSS and (half is None or loss + half >= -LOSS):
            out.append(f"{label} {loss:+.1f}" + ("" if half is None else f" ({loss - half:+.1f} to {loss + half:+.1f})"))
    return f"; below -{LOSS:g} but not for sure: {', '.join(out)}" if out else ""


# ---------------------------------------------------------------- how long, and how many

def reading(tokens):
    """Seconds to read a prompt: (rllm, vLLM). A chunk of 2,048 takes longer the further it is, by a straight line. rllm: 112 ms for the
    first and 175 for the last of 1M (measured over HTTP from 88K to 255K). vLLM: measured, 61,743 tokens in 4.68 s and 150,521 in
    11.57, less 0.15 for the answer: 146 ms a chunk, and 0.125 ms more for every chunk of the length. Both are drawn out to four and seven times what was measured."""
    chunks = tokens / 2048
    return chunks * (.112 + .063 / 512 / 2 * chunks), chunks * (.1462 + .0001246 * chunks)


def asking(tokens, answer=200):
    """Seconds for one more question on a text that is kept: (rllm, vLLM). rllm brings it back from host memory, 5.5 ms a block of 2,048
    (measured in FP8, 4 to 7); vLLM has it on the card and reads up to 2,100 tokens. Then the thinking and the answer (seen: 100 tokens on
    average at 160K) at 130 and 66 tokens a second."""
    return tokens / 2048 * .0055 + .3 + answer / 130, .4 + answer / 66


def costs(tokens, reads, requests, answer=200, blind=32):
    """Seconds for a context: (rllm, vLLM)."""
    prompt = (tokens - long_make.LEAVE) // 2048 * 2048
    return tuple(reads * r + requests * a + blind * .3 for r, a in zip(reading(prompt), asking(prompt, answer)))


def needed(variance, half, t=1.96):
    return variance * (t / (half / 100)) ** 2


def estimate(args):
    lengths, requests, questions = long_make.LENGTHS, 42, 32
    if args.dir:
        index, chosen = load_set(args.dir)
        if all(map(once, chosen)):
            requests = questions = chosen[0]["questions"]
        reads = {n: [reads_of(e) for e in chosen if e["tokens"] == n] for n in lengths}
        reads = {n: sum(v) / len(v) if v else 1.53 for n, v in reads.items()}
    else:
        reads = dict.fromkeys(lengths, 1.53)
    for answer in (200, 1_000):
        print(f"\n{answer:,} tokens an answer, thoughts with it:\n\n| Length | Reads of a context | rllm: one read, one question, one context | vLLM: the same | If nothing is kept, one context, rllm and vLLM |\n| --- | ---: | --- | --- | --- |")
        total = {}
        for n in lengths:
            prompt = (n - long_make.LEAVE) // 2048 * 2048
            kept, bare = costs(n, reads[n], requests, answer, questions), costs(n, requests, requests, answer, questions)
            total[n] = kept, bare
            r, a = reading(prompt), asking(prompt, answer)
            print(f"| {n:,} | {reads[n]:.2f} | {r[0]:.0f} s, {a[0]:.1f} s, {kept[0] / 60:.1f} min | {r[1]:.0f} s, {a[1]:.1f} s, {kept[1] / 60:.1f} min | {bare[0] / 60:.0f} min, {bare[1] / 60:.0f} min |")
        print("\n| Contexts of each length | rllm, hours: 300K, 600K, 1M, all | vLLM, hours | Both, with 0.5 h for trials and changes | If vLLM keeps nothing, vLLM alone |\n| ---: | --- | --- | ---: | ---: |")
        for each in (5, 10, 20, 40):
            hours = [[each * total[n][0][s] / 3600 for n in lengths] for s in (0, 1)]
            bare = sum(each * total[n][1][1] / 3600 for n in lengths)
            print(f"| {each} | {', '.join(f'{h:.1f}' for h in hours[0])}, **{sum(hours[0]):.1f}** | {', '.join(f'{h:.1f}' for h in hours[1])}, **{sum(hours[1]):.1f}** | {sum(map(sum, hours)) + .5:.1f} | {bare:.0f} |")
    # The variance of one question, the shared context in it. Seen with thinking: rllm FP8 against vLLM FP8 1.7 % differ (12 contexts, 288
    # questions, half 1.77); fp4b against FP8 (51 contexts, 1,224 questions, half 1.25): 0.047; vLLM, 4 against 8 bits: 4.5 % differ.
    print("\n| Variance of one question | Questions for +-3.0 (no real loss, 50 % chance to show it) | for 80 % chance (+-2.1) | Half of the interval with 5, 10, 20, 40 contexts of each length, " + str(questions) + " questions each | One length alone: the same |\n| --- | ---: | ---: | --- | --- |")
    for variance, label in ((.02, "0.02: servers of one format, up to 160K"), (.047, "0.047: fp4b against FP8, up to 160K"), (.10, "0.10: twice as many differ at 1M (assumed)")):
        half = lambda count: 100 * ask.student(.975, count - 1) * math.sqrt(variance / (questions * count))  # noqa: E731
        print(f"| {label} | {needed(variance, 3):.0f} | {needed(variance, 3 / (1 + .8416 / 1.96)):.0f} | {', '.join(f'{half(3 * n):.1f}' for n in (5, 10, 20, 40))} | {', '.join(f'{half(n):.1f}' for n in (5, 10, 20, 40))} |")
    print("\nAll of this is estimated: nothing was measured above 262,144 tokens.")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="long_ask.py")
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("run", "left", "trial", "forecast"):
        a = modes.add_parser(name)
        a.add_argument("dir", type=Path)
        if name == "forecast":
            for x in ("a", "a_trial", "b", "b_trial"):
                a.add_argument(x, type=Path)
            a.add_argument("--hours", type=float, required=True)
        else:
            a.add_argument("out", type=Path)
            a.add_argument("--arm", required=name != "left")
            a.add_argument("--note", default="")
        a.add_argument("--ways", default="think")
        a.add_argument("--from", dest="since", type=int, default=1, help="the first context of each length that is asked")
        a.add_argument("--each", type=int, help="and the last one")
        a.add_argument("--only")
        if name in ("run", "left"):
            a.add_argument("--same-as", type=Path)
            a.add_argument("--begun", action="store_true")
        if name in ("run", "trial"):
            a.add_argument("--url", required=name == "run")
            a.add_argument("--model", default="qwen4-35b-a3b")
            a.add_argument("--allow-rereads", action="store_true")
        if name == "run":
            a.add_argument("--budget", type=float)
            a.add_argument("--trial", type=Path)
    for name in ("check", "report"):
        b = modes.add_parser(name)
        b.add_argument("dir", type=Path)
        b.add_argument("base", type=Path)
        b.add_argument("arm", type=Path)
        if name == "report":
            b.add_argument("--floor", type=float, default=FLOOR, help="the least share of right answers, in %%, that the base has to have over all")
            b.add_argument("--floor-each", type=float, default=FLOOR_EACH, help="and at each length")
    e = modes.add_parser("estimate")
    e.add_argument("dir", type=Path, nargs="?")
    args = parser.parse_args(argv)
    return dict(run=run, left=left, trial=trial, forecast=forecast, check=check, report=report, estimate=estimate)[args.mode](args)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
