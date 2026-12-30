"""Do sessions of these lengths fit side by side into the KV of a running rllm server?

  python kv_pages.py --url http://127.0.0.1:8082 --log server.log --gen 4000 88000 88000 88000 88000

--log holds what the server said when it started. Its line "KV arrays, bytes of 2048 tokens: ..." gives the size of
every array in the format the server runs with (BF16, FP8), so nothing about a format is written here. The number of
pages comes from rllm:kv_pages_total. Exit code 1 when the sessions need more: they would wait for each other.
"""
import argparse
import re
import sys
from pathlib import Path

import client

PAGE = 2 << 20          # the server says "pages of 2 MiB", in every format
LINE = re.compile(r"^KV arrays, bytes of (\d+) tokens: (\d+ x \d+(?:, \d+ x \d+)*)$", re.M)


def arrays_of(log):
    """(tokens of a block, [(number of arrays, bytes of a block in each)]), or None when the server did not say."""
    found = LINE.findall(log)
    if not found:
        return None
    tokens, sizes = found[-1]
    return int(tokens), [tuple(map(int, s.split(" x "))) for s in sizes.split(", ")]


def pages(arrays, tokens):
    """Every array has pages of its own, the last one in part."""
    block, sizes = arrays
    return sum(count * -(-tokens * size // (block * PAGE)) for count, size in sizes)


def main(argv=None):
    client.utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True)
    ap.add_argument("--log", type=Path, required=True)
    ap.add_argument("--gen", type=int, required=True, help="the longest answer of each session")
    ap.add_argument("lengths", type=int, nargs="+", help="tokens of the prompt of each session")
    a = ap.parse_args(argv)
    arrays = arrays_of(a.log.read_text(encoding="utf-8", errors="replace"))
    if arrays is None:
        client.say(f"{a.log} has no line 'KV arrays, bytes of ...': cannot tell whether the sessions fit")
        return 1
    total = client.metric(a.url.rstrip("/"), "rllm:kv_pages_total")
    if total is None:
        client.say("the server does not report rllm:kv_pages_total")
        return 1
    need = [pages(arrays, n + a.gen) for n in a.lengths]
    text = f"KV pages: {' + '.join(map(str, need))} = {sum(need)} for prompts of {' + '.join(map(str, a.lengths))} " \
           f"tokens with answers of {a.gen}, the server has {int(total)}"
    if sum(need) > total:
        client.say(text + f": {sum(need) - int(total)} TOO FEW. Choose shorter sessions")
        return 1
    client.say(text)
    return 0


if __name__ == "__main__":
    sys.exit(client.guarded(main))
