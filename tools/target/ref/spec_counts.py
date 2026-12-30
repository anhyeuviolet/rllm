"""The drafting counters of /metrics, for any engine that has them: rounds, drafted tokens, accepted
tokens. The names are matched by their words (spec, draft, accept), so that the ones of vLLM
(vllm:spec_decode_num_drafts_total, ..._draft_tokens_total, ..._accepted_tokens_total) and those of
rllm are both found. Counters by position, rates and times are left out.
"""
import re

KEYS = ("rounds", "drafted", "accepted")
NOT_A_COUNT = re.compile("rate|ratio|time|latency|seconds|length|mean|size|per_pos|position|depth")


def key_of(name):
    """rounds, drafted or accepted for a counter of /metrics by its name, None for any other."""
    low = name.lower()
    if not low.endswith("_total") or NOT_A_COUNT.search(low):
        return None
    if "accept" in low and re.search("spec|draft|token|mtp", low):
        return "accepted"
    if "draft" in low:
        return "drafted" if "token" in low else "rounds"
    return None


def counts(pairs):
    """{rounds, drafted, accepted} of (name, value) pairs, summed over labels, or None when one of
    rounds and accepted is missing. Two families of one kind are an error: which one counts is not
    known."""
    families = {}
    for name, value in pairs:
        key = key_of(name)
        if key:
            families.setdefault(key, {}).setdefault(name, 0)
            families[key][name] += value
    twice = {k: sorted(v) for k, v in families.items() if len(v) > 1}
    if twice:
        raise ValueError(f"two drafting counters of one kind in /metrics: {twice}")
    if not {"rounds", "accepted"} <= families.keys():
        return None
    return {k: sum(families[k].values()) if k in families else None for k in KEYS}


def tokens_per_round(before, after):
    """1 + accepted / rounds between two readings, None without counters or without a round. The
    server counts: nothing here comes from the events of a stream."""
    if not before and not after:
        return None
    before = before or dict.fromkeys(KEYS, 0)
    if not after:
        return None
    rounds = after["rounds"] - before["rounds"]
    accepted = after["accepted"] - before["accepted"]
    if rounds < 0 or accepted < 0:
        raise ValueError("a drafting counter fell: the server is another one")
    return 1 + accepted / rounds if rounds else None
