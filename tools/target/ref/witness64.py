"""Record two independent greedy vLLM runs before releasing the main GPU."""
import json
import sys
from pathlib import Path

from witness import MODEL, post


def greedy(ids):
    reply = post("/v1/completions", {
        "model": MODEL, "prompt": ids, "max_tokens": 64, "temperature": 0,
        "min_p": 0, "top_p": 1, "top_k": 0, "ignore_eos": True,
        "logprobs": 1, "return_tokens_as_token_ids": True, "add_special_tokens": False})
    tokens = reply["choices"][0]["logprobs"]["tokens"]
    if reply["usage"]["prompt_tokens"] != len(ids) or len(tokens) != 64:
        raise ValueError(reply["usage"])
    return [int(token.split(":")[1]) for token in tokens]


def main(source, dest):
    prompts = json.loads(Path(source).read_text())
    if len({p["name"] for p in prompts}) != 8:
        raise ValueError("expected eight prompts")
    runs = []
    for i in range(2):
        run = {p["name"]: greedy(p["ids"]) for p in prompts}
        with open(f"{dest}/witness64-{i}.json", "x") as f:
            json.dump(run, f, indent=2)
        runs.append(run)
    if runs[0] != runs[1]:
        raise ValueError("vLLM token sequences changed between runs")
    print("8 x 64 tokens matched twice")


if __name__ == "__main__":
    main(*sys.argv[1:])
