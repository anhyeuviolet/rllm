"""Logs of rllm-front (front.sh): do two runs agree bit for bit, and what would two cards read at?

python front_pair.py compare A.log B.log
python front_pair.py predict FRONT.log SPLIT.log --tokens N --read-ms MS --loop-ms MS [--store-ms MS]
python front_pair.py loop WHOLE.log
python front_pair.py pipe PIPE.log [--whole WHOLE.log --r6-tokens N --r6-ms MS --above TOK_S ...]
python front_pair.py total WHOLE.log [--at-most MS]

compare holds two runs with --probe to each other: the same chunks in every repeat, the same hash of
the hidden rows at the cut in every chunk, the same digest of the band. It ends with 3 and names the
chunk on any difference or any chunk that one log lacks, and with 1 when a log has no chunk at all.

predict tells from two separate runs how long a read by both cards would take. FRONT.log is `front K` on the peer card and SPLIT.log
`split K` on the main card, both with --probe and taken while both ran. f(c) is the front time of
chunk c on the peer, b(c) the back time on the main card, each the median over the repeats. The peer
repeats the prompt more often, to keep reading until the main card is done; only as many of its
repeats as the main card made count, the first ones, which ran while the main card read. The
loop of layers in a pipeline takes f(0) + sum over c of [max(b(c), f(c + 1)) + h], with f after the
last chunk 0, for a hand-over of h = 4 and 8 ms. The read then takes the read time of today
(--read-ms) less the loop of one card without a cut (--loop-ms) plus that. --store-ms adds so much
per chunk for kept prefixes. --tokens is the length of the prompt that --read-ms is of.

loop prints what --loop-ms takes: the layers of every chunk of a `whole` run with --probe, summed.

pipe judges `rllm-front pipe K`, two cards in one process. Every read of the
log, on one card or through the pipe, has to end with the same digest of the session, the same
first token and the same tokens after it; a piped read has to say that every chunk went through the
pipe, and a read on one card that none did. It ends with 3 on any difference or missing read, and
with 1 when the log holds no read. With --whole it then tells the speed over HTTP: the time one card
takes is the median of WHOLE.log, a `whole` run of the same prompt without a second card and
without --probe; the saving is that less the median of the piped reads, scaled to the tokens of
the R6 prompt; the read of R6 over HTTP (--r6-ms) less the saving gives the speed that R6 would
show. Every --above is a speed it has to exceed, or pipe ends with 4. When the reads on one card
inside the pairs give another saving, by more than 1% of a read, the base has drifted: that, or a
speed less than 1% above a mark, is an EDGE and no failure. --r6-log LOG --r6-case NAME take the
read of R6 from the lines of speed.py in LOG instead (its median for that case, and the tokens of
that prompt).

total prints the median and the range of the reads of a run without --probe, and ends with 4 when
the median is above --at-most.

And of the logs of `rllm-front pipe`:

python front_pair.py fault PIPE.log
python front_pair.py layers PIPE.log
python front_pair.py widen --case NAME K10.log K11.log PEER_MIB [--case ...]

fault judges the read that `rllm-front pipe --fault` spoiled on purpose, against the reads on
one card of the same log, which `pipe` holds to each other first. A front that fails at a chunk or
never answers must leave a read that ends on one card with the digest, first token and tokens of
those reads; one that never answers must not hold the read longer than the deadline twice over and
a read on one card and a second. Both must also show that the fault fired: the front dead after it
(live=0), chunks 0..C-1 through the pipe for a failure at chunk C, none for a hang, which takes the
deadline at least. With rule 2 of the pipe broken (crates/rllm-runtime/src/model/front.rs lists
the rules: the order of a chunk waits until its slot has been copied) the read must leave something that differs from one card: another digest,
first token or tokens after it, or an error of logits that no token is drawn from (at the first draw
or at a later step); an error for any other reason is a miss. Ends with 3 when the bits are not what
they must be or the fault did not fire, 4 when the deadline did not hold, 1 when the log has no such
read.

layers compares the layers K..39 of a chunk on the main card, on one card cut before K (--cut-one
--probe) and through the pipe, over the full chunks after the first two. A measurement: it
fails only on a log without both.

widen compares bands of 10 and 11 layers, each case two `pipe --alternate`
logs and the peak of the peer card with the band of 11: 11 is proposed only when it reads at least
2% faster at every case and leaves at least 200 MiB under 13,141 MiB. A measurement: it never fails
on the numbers.
"""
import argparse
import re
import statistics
import sys
from pathlib import Path

HANDOVER_MS = (4.0, 8.0)
FIELD = re.compile(r"(\w+)=(\S+)")


def rows(log, kind):
    """The fields of every line `FRONT KIND k=v ...` of a log, in their order."""
    found = []
    for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(f"FRONT {kind} "):
            found.append(dict(FIELD.findall(line)))
    return found


def shape(log):
    """(chunks, repeats) that the run set out to measure, from its FRONT MODE line."""
    mode = rows(log, "MODE")
    if len(mode) != 1:
        raise ValueError(f"{log}: {len(mode)} FRONT MODE lines")
    return int(mode[0]["chunks"]), int(mode[0]["repeat"])


def chunks(log):
    """{(rep, chunk): (tokens, front_ms, back_ms, cut)}."""
    found = {}
    for row in rows(log, "CHUNK"):
        key = int(row["rep"]), int(row["chunk"])
        if key in found:
            raise ValueError(f"{log}: rep {key[0]} chunk {key[1]} twice")
        found[key] = int(row["tokens"]), float(row["front_ms"]), float(row["back_ms"]), row["cut"]
    return found


def bands(log):
    return {int(row["rep"]): (row["layers"], row["digest"]) for row in rows(log, "BAND")}


def compare(a, b):
    """0 when every repeat of both runs agrees with the first of A, 3 with what differs or is
    missing, 1 when a log holds no chunk. The runs may repeat the prompt a different number of
    times: the faster card repeats it more often, so that both read together throughout."""
    (n, repeat_a), (n_b, repeat_b) = shape(a), shape(b)
    if n != n_b:
        print(f"FRONT PAIR DIFFER: {n} chunks in {a}, {n_b} in {b}")
        return 3
    found = {log: chunks(log) for log in (a, b)}
    for log in (a, b):
        if not found[log]:
            print(f"FRONT PAIR NO CHUNKS in {log}: was it run with --probe?")
            return 1
    band = {log: bands(log) for log in (a, b)}
    differ, first, first_band = [], {}, None
    for log, repeat in ((a, repeat_a), (b, repeat_b)):
        for rep in range(repeat):
            for chunk in range(n):
                got = found[log].get((rep, chunk))
                if got is None:
                    differ.append(f"rep {rep} chunk {chunk}: missing in {log}")
                    continue
                want = first.setdefault(chunk, (got[0], got[3], rep, log))
                if (got[0], got[3]) != want[:2]:
                    differ.append(f"rep {rep} chunk {chunk} of {log}: the hidden rows at the cut "
                                  f"differ from rep {want[2]} of {want[3]}")
            got = band[log].get(rep)
            first_band = first_band or got
            if got is None or got != first_band:
                differ.append(f"rep {rep} of {log}: band digest {got} against {first_band}")
        extra = sorted(key for key in found[log] if key[0] >= repeat or key[1] >= n)
        differ += [f"rep {rep} chunk {chunk} of {log}: not in the run" for rep, chunk in extra]
    if differ:
        print(f"FRONT PAIR DIFFER: {len(differ)} chunks or bands")
        for what in differ:
            print(f"  {what}")
        return 3
    layers, digest = first_band
    print(f"FRONT PAIR OK: {n} chunks, {repeat_a} and {repeat_b} repeats, band of {layers} layers "
          f"{digest}")
    return 0


def medians(log, field, first=None):
    """The median of one time over the repeats, or over the `first` ones, chunk by chunk. Every
    chunk of every repeat has to be there."""
    n, repeat = shape(log)
    repeat = min(repeat, first or repeat)
    found = chunks(log)
    lost = [key for key in ((r, c) for r in range(repeat) for c in range(n)) if key not in found]
    if lost:
        raise ValueError(f"{log}: no chunk {lost[0][1]} in rep {lost[0][0]}")
    return [statistics.median(found[r, c][field] for r in range(repeat)) for c in range(n)]


def loop(whole):
    """The loop of layers of one card without a cut, in ms."""
    mode = rows(whole, "MODE")[0]["mode"]
    if mode != "whole":
        raise ValueError(f"expected a whole run, got {mode}")
    return sum(medians(whole, 1))


def pipeline(f, b, h):
    """The loop of layers with the band of every chunk on the peer card ahead of the rest."""
    ahead = f[1:] + [0.0]
    return f[0] + sum(max(back, nxt) + h for back, nxt in zip(b, ahead))


def predict(front, split, tokens, read_ms, loop_ms, store_ms=None):
    modes = [rows(log, "MODE")[0] for log in (front, split)]
    if [m["mode"] for m in modes] != ["front", "split"] or modes[0]["k"] != modes[1]["k"]:
        raise ValueError(f"expected front K and split K, got {[(m['mode'], m['k']) for m in modes]}")
    # The repeats of the peer after the main card ended ran alone.
    f, b = medians(front, 1, first=shape(split)[1]), medians(split, 2)
    if not f or len(f) != len(b):
        raise ValueError(f"{len(f)} chunks in {front}, {len(b)} in {split}")
    print(f"PREDICT chunks={len(f)} front_ms={sum(f):.1f} back_ms={sum(b):.1f} "
          f"peer_slower={sum(1 for x, y in zip(f[1:], b) if x > y)}")
    out = []
    for h in HANDOVER_MS:
        loop = pipeline(f, b, h)
        for store in (None, store_ms) if store_ms is not None else (None,):
            read = read_ms - loop_ms + loop + (store or 0.0) * len(f)
            speed = tokens / read * 1e3
            kept = "on" if store is not None else "off"
            print(f"PREDICT h={h:g} store={kept} loop_ms={loop:.1f} read_ms={read:.1f} tok_s={speed:.0f}")
            out.append((h, kept, loop, read, speed))
    return out


def reads(log):
    """The FRONT READ lines of a `pipe` run and the chunks of its prompt. ValueError says what the
    log lacks."""
    mode = rows(log, "MODE")
    if len(mode) != 1 or mode[0]["mode"] != "pipe":
        raise ValueError(f"{log}: expected one FRONT MODE line of a pipe run")
    mode = mode[0]
    want = int(mode["repeat"]) * (2 if mode["alternate"] == "1" else 1)
    found = rows(log, "READ")
    if sorted(int(r["rep"]) for r in found) != list(range(want)):
        raise ValueError(f"{log}: {len(found)} reads of {want}, or one of them twice")
    return mode, sorted(found, key=lambda r: int(r["rep"]))


def pipe_bits(log):
    """0 when every read agrees and the pipe ran where it says, 3 with what differs, 1 without a
    read. Prints the verdict."""
    if not rows(log, "READ"):
        print(f"PIPE PAIR NO READS in {log}")
        return 1
    try:
        mode, found = reads(log)
    except ValueError as e:
        print(f"PIPE PAIR DIFFER: {e}")
        return 3
    chunks, differ = int(mode["chunks"]), []
    first = found[0]
    for r in found:
        for field in ("tokens", "digest", "token", "steps"):
            if r[field] != first[field]:
                differ.append(f"rep {r['rep']} ({r['path']}): {field} {r[field]} against {first[field]} of rep 0")
        piped = {"pipe": chunks, "one": 0}.get(r["path"])
        if piped is None or int(r["piped"]) != piped:
            differ.append(f"rep {r['rep']} ({r['path']}): {r['piped']} chunks through the pipe of {chunks}")
    paths = [r["path"] for r in found]
    if "pipe" not in paths or (mode["alternate"] == "1" and paths.count("pipe") != paths.count("one")):
        differ.append(f"the reads were {' '.join(paths)}")
    if int(mode["steps"]) != len([t for t in first["steps"].split(",") if t != "-"]):
        differ.append(f"{first['steps']} is not {mode['steps']} tokens after the read")
    if differ:
        print(f"PIPE PAIR DIFFER: {len(differ)} reads or fields")
        for what in differ:
            print(f"  {what}")
        return 3
    print(f"PIPE PAIR OK: {len(found)} reads, {paths.count('pipe')} of them through the pipe with all "
          f"{chunks} chunks, k={mode['k']} {mode['kv']}, digest {first['digest']}")
    return 0


def spread(values):
    return f"{min(values):.1f}..{max(values):.1f}"


def pipe_speed(log, whole, r6_tokens, r6_ms, above):
    """0 when R6 would exceed every speed in `above`, 4 when not. Prints how it got there."""
    mode, found = reads(log)
    base = rows(whole, "MODE")
    if len(base) != 1 or base[0]["mode"] != "whole" or base[0]["probe"] != "0":
        raise ValueError(f"{whole}: expected a whole run without --probe")
    if (base[0]["tokens"], base[0]["kv"]) != (mode["tokens"], mode["kv"]) or mode["probe"] != "0":
        raise ValueError("the two runs read another prompt or format, or the pipe was probed")
    one = [float(r["ms"]) for r in rows(whole, "TOTAL")]
    two = [float(r["ms"]) for r in found if r["path"] == "pipe"]
    if len(one) < 3 or len(two) < 3:
        raise ValueError(f"{len(one)} reads on one card and {len(two)} through the pipe: too few")
    tokens = int(mode["tokens"])
    scale = r6_tokens / tokens
    if not .99 < scale < 1.01:
        raise ValueError(f"R6 reads {r6_tokens} tokens and this prompt has {tokens}")
    saving = statistics.median(one) - statistics.median(two)
    # The saving of every pair: its read on one card, with the second card attached and idle,
    # less its read through the pipe.
    pairs = {}
    for r in found:
        pairs.setdefault(r["pair"], {})[r["path"]] = float(r["ms"])
    inside = [p["one"] - p["pipe"] for p in pairs.values() if len(p) == 2]
    paired = statistics.median(inside) if inside else None
    drift = paired is not None and abs(paired - saving) > .01 * statistics.median(one)
    implied = r6_ms - saving * scale
    speed = r6_tokens / implied * 1e3
    said = "-" if paired is None else f"{paired:.1f}"
    print(f"PIPE SPEED tokens={tokens} one_ms={statistics.median(one):.1f} one_range={spread(one)} "
          f"two_ms={statistics.median(two):.1f} two_range={spread(two)} saving_ms={saving:.1f} "
          f"paired_saving_ms={said} drift={int(drift)} r6_tokens={r6_tokens} r6_ms={r6_ms:.1f} "
          f"implied_ms={implied:.1f} implied_tok_s={speed:.0f}")
    marks = ", ".join(f"{a:g}" for a in above)
    missed = [a for a in above if speed <= a]
    if missed:
        print(f"PIPE SPEED MISSED: {speed:.0f} tok/s, needed above {marks}")
        return 4
    edge = [f"less than 1% above {a:g}" for a in above if speed < 1.01 * a]
    if drift:
        edge.append("the reads on one card inside the pairs give another saving")
    if edge:
        print(f"PIPE SPEED EDGE: {speed:.0f} tok/s is above {marks}, but {'; '.join(edge)}")
    else:
        print(f"PIPE SPEED OK: {speed:.0f} tok/s, above {marks}")
    return 0


def r6_read(log, case):
    """(tokens, ms) of the read of one long case of R6, the median of its samples in `log`."""
    import contextlib
    import io

    import speed
    with contextlib.redirect_stdout(io.StringIO()):
        medians = speed.summary(Path(log), need=(case,))
    tokens = speed.LONG[case][1]
    return tokens, tokens / medians[case]["read"] * 1e3


def total(argv):
    parser = argparse.ArgumentParser(prog="front_pair.py total")
    parser.add_argument("log")
    parser.add_argument("--at-most", type=float)
    a = parser.parse_args(argv)
    mode = rows(a.log, "MODE")
    if len(mode) != 1 or mode[0]["probe"] != "0":
        raise ValueError(f"{a.log}: expected one run without --probe")
    times = [float(r["ms"]) for r in rows(a.log, "TOTAL")]
    if len(times) != int(mode[0]["repeat"]):
        raise ValueError(f"{a.log}: {len(times)} reads of {mode[0]['repeat']}")
    median = statistics.median(times)
    print(f"TOTAL mode={mode[0]['mode']} tokens={mode[0]['tokens']} reads={len(times)} "
          f"median_ms={median:.1f} range={spread(times)}")
    if a.at_most is not None and median > a.at_most:
        print(f"TOTAL SLOWER: {median:.1f} ms, at most {a.at_most:g}")
        return 4
    return 0


def pipe(argv):
    parser = argparse.ArgumentParser(prog="front_pair.py pipe")
    parser.add_argument("log")
    parser.add_argument("--whole")
    parser.add_argument("--r6-tokens", type=int)
    parser.add_argument("--r6-ms", type=float)
    parser.add_argument("--r6-log")
    parser.add_argument("--r6-case")
    parser.add_argument("--above", type=float, action="append", default=[])
    a = parser.parse_args(argv)
    code = pipe_bits(a.log)
    if code or a.whole is None:
        return code
    if a.r6_log is not None and a.r6_case is not None:
        a.r6_tokens, a.r6_ms = r6_read(a.r6_log, a.r6_case)
    if a.r6_tokens is None or a.r6_ms is None or not a.above:
        parser.error("--whole needs --above, and --r6-tokens with --r6-ms or --r6-log with --r6-case")
    return pipe_speed(a.log, a.whole, a.r6_tokens, a.r6_ms, a.above)


# The margin of a read that waited for a front that never answered.
HANG_SLACK_MS = 1000.0
# With rule 2 broken: what the runtime says when no token can be drawn from the logits, after the prompt
# (TextOps::sample_row) or in a step (Model::draw).
NOT_FINITE = "logits are empty or not finite"
# What a wider band has to gain, and to leave on the peer card.
WIDEN_GAIN = .02
PEER_LIMIT_MIB = 13141
PEER_ROOM_MIB = 200


def fault(log):
    code = pipe_bits(log)
    if code:
        return code
    found = [r for r in rows(log, "FAULT") if "kind" in r]
    if len(found) != 1:
        print(f"FAULT NONE: {len(found)} spoiled reads in {log}")
        return 1
    f = found[0]
    one = [r for r in reads(log)[1] if r["path"] == "one"]
    if not one:
        print("FAULT NONE: no read on one card to compare with")
        return 1
    want = one[0]
    ms_one = statistics.median(float(r["ms"]) for r in one)
    why = [line[len("FRONT FAULT ERROR "):] for line in Path(log).read_text(encoding="utf-8").splitlines()
           if line.startswith("FRONT FAULT ERROR ")]
    said = (f"kind={f['kind']} at={f['at']} result={f['result']} ms={float(f['ms']):.1f} deadline_ms={f['deadline_ms']} "
            f"one_ms={ms_one:.1f} piped={f['piped']} live={f['live']} digest={f['digest']}"
            + (f" error: {why[0]}" if why else ""))
    same = f["result"] == "read" and all(f[k] == want[k] for k in ("digest", "token", "steps"))
    if f["kind"] == "rule2":
        # Breaking rule 2 has to leave something else than one card: other bits (the digest, the
        # first token or the tokens after it), or values that no token is drawn from, at the first
        # draw or at a later step. An error for any other reason says
        # nothing about rule 2. Values without a token count only with a state after the read that
        # differs from one card: rllm-front prints that digest on both paths of an error, and a
        # broken rule 2 has to change it; with no digest, or that of one card, the error alone
        # proves nothing about rule 2.
        if f["result"] == "error":
            if not (why and NOT_FINITE in why[0]):
                print(f"FAULT MISSED: breaking rule 2 ended in an error that is not of values without a token: {said}")
                return 3
            if f["digest"] in ("-", want["digest"]):
                print("FAULT MISSED: breaking rule 2 left no token, but the state after the read is "
                      f"{'not printed' if f['digest'] == '-' else 'that of one card'}: {said}")
                return 3
            print(f"FAULT OK: rule 2 broken, the read differs from one card: other state, no token drawn from its values: {said}")
            return 0
        if f["result"] == "read" and not same:
            print(f"FAULT OK: rule 2 broken, the read differs from one card ({want['digest']}): {said}")
            return 0
        print(f"FAULT MISSED: breaking rule 2 gave the bits of one card: {said}")
        return 3
    if not same:
        print(f"FAULT MISSED: the spoiled read did not end with the bits of one card ({want['digest']}): {said}")
        return 3
    # Equal bits alone would also pass a fault that never fired. Both kinds kill the front; a
    # failure at chunk C leaves chunks 0..C-1 read through the pipe, a hang at chunk 0 none, and it
    # waits out the deadline.
    fired = [f"the front lives after it (live={f['live']})"] if f["live"] != "0" else []
    piped = {"fail": f["at"], "hang": "0"}.get(f["kind"])
    if f["piped"] != piped:
        fired.append(f"{f['piped']} chunks through the pipe, {piped} expected")
    if f["kind"] == "hang" and float(f["ms"]) < float(f["deadline_ms"]):
        fired.append(f"it took {float(f['ms']):.1f} ms, less than the deadline")
    if fired:
        print(f"FAULT MISSED: the fault did not fire as asked: {'; '.join(fired)}: {said}")
        return 3
    if f["kind"] == "hang":
        limit = 2 * float(f["deadline_ms"]) + ms_one + HANG_SLACK_MS
        if float(f["ms"]) > limit:
            print(f"FAULT MISSED: the read waited {float(f['ms']):.1f} ms, at most {limit:.1f}: {said}")
            return 4
    print(f"FAULT OK: the read ended with the bits of one card: {said}")
    return 0


def layers(log):
    """Layers K..39 per full chunk, cut on one card against the pipe."""
    _, found = reads(log)
    paths = {int(r["rep"]): r["path"] for r in found}
    cut = [ms for (rep, chunk), (tokens, _, ms, _) in chunks(log).items()
           if paths.get(rep) == "one" and chunk >= 2 and tokens == 2048]
    piped = [float(r["back_ms"]) for r in rows(log, "PIPE")
             if paths.get(int(r["rep"])) == "pipe" and int(r["chunk"]) >= 2 and int(r["tokens"]) == 2048]
    if not cut or not piped:
        print(f"LAYERS NONE: {len(cut)} cut chunks on one card, {len(piped)} through the pipe: --cut-one --probe?")
        return 1
    a, b = statistics.median(cut), statistics.median(piped)
    print(f"LAYERS one_cut_ms={a:.3f} pipe_ms={b:.3f} pipe_slower_pct={(b / a - 1) * 100:+.1f} "
          f"chunks_one={len(cut)} chunks_pipe={len(piped)}")
    return 0


def widen(argv):
    parser = argparse.ArgumentParser(prog="front_pair.py widen")
    parser.add_argument("--case", nargs=4, action="append", required=True, metavar=("NAME", "K10", "K11", "PEER_MIB"))
    a = parser.parse_args(argv)
    good = True
    for name, ten, eleven, peak in a.case:
        times = []
        for log in (ten, eleven):
            mode, found = reads(log)
            times.append((int(mode["k"]), statistics.median(float(r["ms"]) for r in found if r["path"] == "pipe")))
        (k_a, a_ms), (k_b, b_ms) = times
        gain = 1 - b_ms / a_ms
        room = PEER_LIMIT_MIB - int(peak)
        print(f"WIDEN {name} k{k_a}_ms={a_ms:.1f} k{k_b}_ms={b_ms:.1f} gain_pct={gain * 100:+.1f} "
              f"peer_MiB={peak} room_MiB={room}")
        good &= gain >= WIDEN_GAIN and room >= PEER_ROOM_MIB and int(peak) > 0
    print("WIDEN PROPOSE 11: faster by 2% at every case with room on the peer card" if good
          else "WIDEN KEEP 10")
    return 0


def main(argv):
    if argv[:1] == ["compare"] and len(argv) == 3:
        return compare(argv[1], argv[2])
    if argv[:1] == ["pipe"]:
        return pipe(argv[1:])
    if argv[:1] == ["total"]:
        return total(argv[1:])
    if argv[:1] == ["fault"] and len(argv) == 2:
        return fault(argv[1])
    if argv[:1] == ["layers"] and len(argv) == 2:
        return layers(argv[1])
    if argv[:1] == ["widen"]:
        return widen(argv[1:])
    if argv[:1] == ["loop"] and len(argv) == 2:
        print(f"{loop(argv[1]):.1f}")
        return 0
    parser = argparse.ArgumentParser(prog="front_pair.py predict")
    parser.add_argument("front")
    parser.add_argument("split")
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--read-ms", type=float, required=True)
    parser.add_argument("--loop-ms", type=float, required=True)
    parser.add_argument("--store-ms", type=float)
    if argv[:1] != ["predict"]:
        print(__doc__, file=sys.stderr)
        return 2
    a = parser.parse_args(argv[1:])
    predict(a.front, a.split, a.tokens, a.read_ms, a.loop_ms, a.store_ms)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
