"""Judge the answers of generate.sh with the checkpoint's own tokenizer.

  check_generate.py <second gate dir> <generate.sh output dir>
"""
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from check_second import near

END = (248046, 248044)


def main(gate, out):
    tok = AutoTokenizer.from_pretrained("/ckpt", trust_remote_code=True)
    names = ["essay", "essay_again", "essay_other", "greedy", "stop", "length", "long_4k", "long_16k", "long_64k"]
    runs = {n: json.loads((out / f"{n}.json").read_text(encoding="utf-8")) for n in names}
    for name, r in runs.items():
        ids = r["tokens"]
        ended = ids[-1] in END
        assert not any(i in END for i in ids[:-1]), name
        # The text shown piece by piece must be what decoding all tokens at once gives.
        whole = tok.decode(ids[:-1] if ended else ids)
        if name != "stop":
            assert r["text"] == whole, name
            assert r["finish"] == ("Stop" if ended else "Length"), name

    essay = runs["essay"]
    assert len(essay["tokens"]) >= 500 and "�" not in essay["text"]
    assert essay["tokens"] == runs["essay_again"]["tokens"], "the same seed gave another answer"
    assert essay["tokens"] != runs["essay_other"]["tokens"], "the seed has no effect"

    stop = runs["stop"]
    whole = tok.decode(stop["tokens"])
    assert stop["finish"] == "Stop" and stop["tokens"][-1] not in END
    assert ", 13, 14" in whole and stop["text"] == whole[:whole.index(", 13, 14")] and stop["text"].endswith("12"), stop["text"]
    assert runs["length"]["finish"] == "Length" and len(runs["length"]["tokens"]) == 5

    for name, effort in (("essay", "off"), ("stop", "off"), ("length", "off")):
        text = (out / f"{name}.txt").read_text(encoding="utf-8")
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True,
                                      return_dict=False, reasoning_effort=effort)
        assert runs[name]["prompt"] == list(ids), f"{name}: prompt"

    # This one has no near tie in 64 steps, so every generated token is judged.
    want = json.loads((gate / "greedy-first/tokens.json").read_text())["repeated"]
    got = runs["greedy"]
    assert got["prompt"] == want["ids"] and not any(near(b) for b in want["greedy"])
    assert got["tokens"] == [b["id"] for b in want["greedy"]], "greedy"

    witness = json.loads((gate / "api/long.json").read_text(encoding="utf-8"))
    for p in json.loads((gate / "long_prompts.json").read_text()):
        text, seen = runs[p["name"]]["text"], witness[p["name"]]["text"]
        assert runs[p["name"]]["prompt"] == p["ids"]
        print(p["name"], len(p["ids"]), "tokens:", repr(text), "| vLLM:", repr(seen[:len(p["code"])]))
        assert text.strip() == p["code"] and seen.startswith(p["code"]), p["name"]
    print("essay", len(essay["tokens"]), "tokens, greedy equal at", len(got["tokens"]), "steps")
    print("GENERATE_CHECKED")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
