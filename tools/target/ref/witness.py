"""Fix the prompt set and record what the running vLLM service answers for the same token IDs.

Runs on the target host with the standard library only. The service key is read from
NINFER_KEY in the environment and never printed. Writes <out>/prompts.json.
"""
import json
import os
import sys
import urllib.request

BASE = "http://127.0.0.1:8082"
MODEL = "qwen4-35b-a3b"
EOS = 248044  # the only id that resets the N-gram history
MAX_TOKENS = 128

VIETNAMESE = (
    "Buổi sáng ở Đà Lạt, sương mù phủ kín những đồi thông và con đường nhỏ dẫn xuống hồ. "
    "Người bán hoa xếp từng bó cúc, bó hồng lên chiếc xe đẩy cũ, vừa làm vừa kể chuyện về những mùa mưa "
    "trước đây, khi nước dâng lên tận bậc thềm và cả xóm phải giúp nhau khiêng đồ đạc lên gác. Đến trưa, trời"
)
CHAT = [{"role": "user", "content": "Thủ đô của Việt Nam là thành phố nào? Trả lời đúng một từ."}]


def key():
    value = os.environ.get("NINFER_KEY", "").strip()
    if not value:
        raise SystemExit("set NINFER_KEY to the key of the service")
    return value


def post(path, body):
    request = urllib.request.Request(BASE + path, json.dumps(body).encode(), {
        "Content-Type": "application/json", "Authorization": "Bearer " + key()})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.load(response)


def ids_of(text):
    return post("/tokenize", {"model": MODEL, "prompt": text, "add_special_tokens": False})["tokens"]


def main():
    out = sys.argv[1]
    prompts = [
        ("one_token", ids_of("The")[:1]),
        ("english", ids_of("The capital of France is")),
        ("repeated", ids_of("1 2 1 2 1 2 1 2 1 2 1 2 1 2 1")),
        ("vietnamese", ids_of(VIETNAMESE)),
        ("eos_inside", ids_of("The quick brown fox jumps over the lazy dog.") + [EOS]
         + ids_of("def add(a, b):\n    return a + b\n\ndef sub(a, b):\n    return a -")),
        ("counting", ids_of("one, two, three, four, five, six, seven, eight, nine,")),
        ("vietnamese_list", ids_of("Các ngày trong tuần: thứ hai, thứ ba, thứ tư, thứ năm, thứ sáu, thứ bảy, chủ")),
        ("chat", post("/tokenize", {"model": MODEL, "messages": CHAT, "add_generation_prompt": True})["tokens"]),
    ]
    result = []
    for name, ids in prompts:
        assert 0 < len(ids) <= MAX_TOKENS, (name, len(ids))
        # The service sets min_p 0.05 for requests that do not send one.
        reply = post("/v1/completions", {
            "model": MODEL, "prompt": ids, "max_tokens": 1, "temperature": 0, "min_p": 0, "top_p": 1, "top_k": 0,
            "logprobs": 20, "add_special_tokens": False, "return_tokens_as_token_ids": True, "ignore_eos": True})
        assert reply["usage"]["prompt_tokens"] == len(ids), (name, reply["usage"], len(ids))
        choice = reply["choices"][0]
        top = {int(k.split(":")[1]): v for k, v in choice["logprobs"]["top_logprobs"][0].items()}
        token = int(choice["logprobs"]["tokens"][0].split(":")[1])
        ranked = sorted(top.items(), key=lambda kv: -kv[1])
        result.append({"name": name, "ids": ids, "vllm_token": token, "vllm_top": ranked})
        print(name, "len", len(ids), "token", token, repr(choice["text"]), "top2", ranked[:2])
    with open(os.path.join(out, "prompts.json"), "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
