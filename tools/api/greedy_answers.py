"""The same short Vietnamese questions asked greedily of several servers, then compared pair by pair.

  NINFER_KEY=... python greedy_answers.py run --url http://127.0.0.1:8082 --out fp8.jsonl [--count 200] [--parallel 4]
                 [--max-tokens 3000] [--model qwen4-35b-a3b] [--timeout 900]
  python greedy_answers.py compare fp8.jsonl bf16.jsonl vllm.jsonl

A sampled run at temperature 1.0 is noisy. Here every question is asked with
temperature 0 and seed 1, so two servers that compute alike write the same text, and a server that drifts into
Chinese, Japanese or Korean characters does so on its own questions. The questions are built from the topics and
task kinds below, in an order that mixes both: a smaller --count still has every kind and many topics.

run writes one JSON object per answer, in the order of the questions. A request is tried twice; one that fails both
times is written with "error" and no content, and the run ends with code 1. Empty answers and answers that did not
end by themselves do not fail the run: compare counts them.
compare counts, per file, the answers with CJK characters and with letters of another non-Latin script,
and for every pair of files the questions where only one of the two has them, with the two-sided
sign test on those. A file of a run that was cut off holds fewer questions: its pairs are compared on what both hold.
Exit code 2 when a file cannot be read or an id stands for another prompt text in two files, else 0.
Without NINFER_KEY no key is sent (a vLLM in a test container has none). Standard library only.
"""
import argparse
import http.client
import itertools
import json
import math
import re
import sys
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import client

MODEL = "qwen4-35b-a3b"
CHAT = "/v1/chat/completions"
RETRY_PAUSE = 2.0       # seconds before a failed request is sent again
LISTED = 20             # questions listed per pair where only one side has CJK characters
# Han, Kana, Hangul and the CJK compatibility ideographs.
CJK = re.compile("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff]")

# (topic, who a message about it is written to). Everyday work, school, health, food and travel.
TOPICS = [
    ("cách bảo quản sơn chống thấm trong kho vào mùa mưa", "thủ kho mới"),
    ("cách sắp xếp hàng trên kệ để lấy hàng nhanh hơn", "nhân viên kho"),
    ("việc kiểm kê hàng tồn kho vào cuối tháng", "trưởng ca kho"),
    ("cách chọn màu sơn cho một phòng ngủ nhỏ", "khách hàng"),
    ("sự khác nhau giữa sơn lót và sơn phủ", "đại lý sơn"),
    ("cách xử lý tường bị ẩm mốc trước khi sơn lại", "thợ sơn"),
    ("việc lên lịch giao hàng cho khách ở tỉnh xa", "khách hàng"),
    ("cách đóng gói hàng dễ vỡ khi gửi bằng xe tải", "bộ phận giao nhận"),
    ("việc theo dõi một đơn hàng bị giao chậm", "khách hàng"),
    ("cách tổ chức một cuộc họp nhóm ngắn mỗi sáng", "đồng nghiệp"),
    ("việc lưu trữ hồ sơ giấy tờ trong văn phòng", "nhân viên hành chính"),
    ("cách viết biên bản cuộc họp cho rõ ràng", "thư ký"),
    ("cách sắp xếp thời gian khi có nhiều việc gấp", "đồng nghiệp"),
    ("việc ôn tập trước kỳ thi cuối học kỳ", "phụ huynh học sinh"),
    ("cách giúp học sinh tiểu học đọc sách mỗi ngày", "phụ huynh"),
    ("việc chuẩn bị cho buổi họp phụ huynh đầu năm", "giáo viên chủ nhiệm"),
    ("thói quen uống đủ nước trong ngày", "người thân"),
    ("cách ngủ đủ giấc khi làm việc theo ca", "đồng nghiệp làm ca đêm"),
    ("việc đi bộ nhẹ nhàng sau bữa tối", "bố mẹ"),
    ("cách nấu canh chua cá cho bốn người", "bạn bè"),
    ("cách bảo quản rau xanh trong tủ lạnh", "người thân"),
    ("việc chuẩn bị bữa trưa mang đi làm", "đồng nghiệp"),
    ("cách chuẩn bị hành lý cho chuyến đi Đà Lạt ba ngày", "bạn đồng hành"),
    ("việc đặt phòng khách sạn vào dịp lễ", "khách du lịch"),
    ("cách đi tàu hỏa từ Hà Nội vào Huế", "bạn bè"),
    ("việc giữ an toàn khi lái xe nâng trong kho", "nhân viên lái xe nâng"),
    ("cách ghi phiếu nhập kho cho đúng", "nhân viên kho mới"),
    ("việc kiểm tra hạn sử dụng của sơn trước khi bán", "nhân viên bán hàng"),
    ("cách tư vấn khách chọn sơn ngoại thất cho nhà gần biển", "khách hàng"),
    ("việc tính số thùng sơn cần cho một căn phòng", "khách hàng"),
    ("cách xếp tuyến giao hàng để tiết kiệm nhiên liệu", "tài xế"),
    ("việc bàn giao hàng hóa giữa hai ca làm việc", "trưởng ca"),
    ("cách trả lời khách hàng phàn nàn qua điện thoại", "nhân viên chăm sóc khách hàng"),
    ("việc nhắc khách thanh toán công nợ đúng hạn", "khách hàng"),
    ("cách đặt mật khẩu an toàn cho máy tính văn phòng", "nhân viên văn phòng"),
    ("việc giữ bàn làm việc gọn gàng", "đồng nghiệp"),
    ("cách đón nhân viên mới trong tuần đầu tiên", "trưởng phòng"),
    ("việc phòng cháy chữa cháy trong kho chứa sơn", "nhân viên kho"),
    ("cách chăm sóc cây xanh trong văn phòng", "đồng nghiệp"),
    ("việc tổ chức một buổi dã ngoại cuối tuần cho cả phòng", "đồng nghiệp"),
]

# Task kinds: each asks for a short answer, so that a run of 200 ends in reasonable time.
KINDS = [
    "Trả lời bằng tiếng Việt trong 3 đến 5 câu: cần lưu ý những gì về {topic}?",
    "Viết một đoạn văn tiếng Việt khoảng 80 chữ về {topic}.",
    "Liệt kê 4 gạch đầu dòng ngắn bằng tiếng Việt về {topic}.",
    "Soạn một tin nhắn lịch sự khoảng 60 chữ bằng tiếng Việt gửi {who} về {topic}.",
    "Giải thích cho người mới trong 4 câu, bằng tiếng Việt, về {topic}.",
]


def prompts(count=None):
    """[(id, text)] in a fixed order: round r gives topic t the kind (t + r) mod the number of kinds, so any first
    few questions spread over every kind and over different topics. The id names the topic and the kind."""
    out = []
    for r in range(len(KINDS)):
        for t, (topic, who) in enumerate(TOPICS):
            k = (t + r) % len(KINDS)
            out.append((f"t{t + 1:02d}-k{k + 1}", KINDS[k].format(topic=topic, who=who)))
    return out if count is None else out[:count]


def cjk_count(text):
    return len(CJK.findall(text))


def other_count(text):
    """Letters that are neither Latin nor CJK (Cyrillic, Thai, Arabic, Greek, ...).
    A letter without a Unicode name counts as another script."""
    return sum(1 for c in text if c.isalpha() and not CJK.match(c)
               and (unicodedata.name(c, "").split() or [""])[0] != "LATIN")


def flat(text):
    """The key hidden, then every newline shown as a space. Pieces are cut from this, so no cut can split a key."""
    return re.sub(r"\r\n|[\r\n\t]", " ", client.scrub(text or ""))


def around(text, pattern, size=40):
    """About size characters around the first match of pattern, or '' without one."""
    plain = flat(text)
    found = pattern.search(plain)
    return client.snip(plain[max(0, found.start() - size // 2):], size) if found else ""


# ---- run --------------------------------------------------------------------------------------------------

def answer_of(j):
    """The fields kept from a chat completion. Raises on a body of another shape."""
    choice = j["choices"][0]
    message = choice["message"]
    content = message.get("content") or ""
    reasoning = message.get("reasoning") or ""
    if not isinstance(content, str) or not isinstance(reasoning, str):
        raise TypeError("content or reasoning is not a text")
    return {"content": content, "reasoning_chars": len(reasoning), "finish": choice.get("finish_reason"),
            "usage": j.get("usage")}


def ask(base, token, body, timeout, item):
    """One question, tried twice. Returns (row, seconds); never raises for what the server does."""
    pid, prompt = item
    began, error = time.time(), None
    for attempt in range(2):
        if attempt:
            time.sleep(RETRY_PAUSE)
        try:
            reply = client.request(base, CHAT, {**body, "messages": [{"role": "user", "content": prompt}]},
                                   token=token, timeout=timeout)
        except (OSError, http.client.HTTPException) as e:
            error = f"{type(e).__name__}: {e}"
            continue
        if reply.status != 200:
            error = f"HTTP {reply.status} {reply.text}"
            continue
        try:
            return {"id": pid, "prompt": prompt, **answer_of(reply.json())}, time.time() - began
        except (ValueError, LookupError, TypeError, AttributeError):
            error = "the body is not a chat completion: " + reply.text
    return {"id": pid, "prompt": prompt, "error": client.snip(" ".join(error.split()), 200)}, time.time() - began


def run(a):
    items = prompts(a.count)
    base, token = a.url.rstrip("/"), client.key()
    body = {"model": a.model, "temperature": 0, "seed": 1, "max_tokens": a.max_tokens, "reasoning_effort": "high"}
    began, rows = time.time(), []
    with open(a.out, "w", encoding="utf-8", newline="\n") as f, ThreadPoolExecutor(a.parallel) as ex:
        for row, seconds in ex.map(lambda item: ask(base, token, body, a.timeout, item), items):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            rows.append(row)
            state = f"ERROR {row['error']}" if "error" in row else row["finish"]
            client.say(f"[{len(rows)}/{len(items)}] {row['id']} {seconds:.1f} s {state}")
    errors = sum("error" in r for r in rows)
    empty = sum("error" not in r and not r["content"].strip() for r in rows)
    cut = sum("error" not in r and r["finish"] != "stop" for r in rows)
    client.say(f"{a.out}: {len(rows)} answers of {a.count}, {errors} errors, {empty} empty, {cut} did not end by "
               f"themselves, {time.time() - began:.0f} s")
    return 1 if errors or len(rows) < a.count else 0


# ---- compare ----------------------------------------------------------------------------------------------

class Unreadable(Exception):
    pass


def load(path):
    """{id: row} in the order of the file. Raises Unreadable on anything that is not a file written by run."""
    try:
        lines = Path(path).read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as e:
        raise Unreadable(f"{path}: cannot be read ({type(e).__name__})")
    rows = {}
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise Unreadable(f"{path} line {n}: not JSON")
        if not (isinstance(row, dict) and isinstance(row.get("id"), str) and isinstance(row.get("prompt"), str)
                and isinstance(row.get("content", ""), str)):
            raise Unreadable(f"{path} line {n}: not a row with a text id, prompt and content")
        if row["id"] in rows:
            raise Unreadable(f"{path} line {n}: the id {row['id']} comes twice")
        rows[row["id"]] = row
    return rows


def answered(row):
    """The text of an answer that has some, else None (an error row or an empty answer)."""
    text = row.get("content") or ""
    return text if "error" not in row and text.strip() else None


def tally(rows):
    ok = [r for r in rows.values() if "error" not in r]
    texts = [r.get("content") or "" for r in ok]
    return {"answers": len(ok), "errors": len(rows) - len(ok), "empty": sum(not t.strip() for t in texts),
            "cut": sum(r.get("finish") != "stop" for r in ok), "cjk": sum(cjk_count(t) > 0 for t in texts),
            "other": sum(other_count(t) > 0 for t in texts), "cjk_chars": sum(map(cjk_count, texts)),
            "words": sum(len(t.split()) for t in texts)}


def sign_p(first, second):
    """Exact two-sided sign test: the chance, if each discordant pair fell either way with 1/2, of a split at least
    this uneven. 1.0 without discordant pairs."""
    n = first + second
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(first, second) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def table(pairs, has):
    """2x2 counts of has() over (text one, text two) pairs, and the sign test on the discordant ones."""
    both = sum(has(x) and has(y) for x, y in pairs)
    first = sum(has(x) and not has(y) for x, y in pairs)
    second = sum(not has(x) and has(y) for x, y in pairs)
    return {"both": both, "first": first, "second": second, "neither": len(pairs) - both - first - second,
            "p": sign_p(first, second)}


def check_same_questions(files):
    """An id must stand for the same prompt text in every file that has it. A file may hold fewer questions,
    as one of a run that was cut off does: the pairs are then compared on what both hold, and a line says so."""
    notes = []
    for (name0, rows0), (name, rows) in itertools.combinations(files, 2):
        for pid in rows.keys() & rows0.keys():
            if rows[pid]["prompt"] != rows0[pid]["prompt"]:
                raise Unreadable(f"{pid}: the prompt text differs between {name0} and {name}")
        if rows.keys() != rows0.keys():
            notes.append(f"NOTE {name0} holds {len(rows0)} questions and {name} {len(rows)}, "
                         f"{len(rows.keys() & rows0.keys())} of them the same: only those are compared")
    return notes


def compare(a):
    try:
        files = [(Path(p).name, load(p)) for p in a.files]
        notes = check_same_questions(files)
    except Unreadable as e:
        client.say(f"FAIL {e}")
        return 2
    for note in notes:
        client.say(note)
    width = max(24, *(len(name) for name, _ in files))
    client.say("cut: did not end by themselves; CJK / other: answers with Han, Kana or Hangul / with letters of "
               "another non-Latin script")
    client.say(f"{'file':<{width}} {'answers':>7} {'errors':>6} {'empty':>5} {'cut':>4} {'CJK':>4} {'other':>5} "
               f"{'CJK chars':>9} {'words':>7}")
    for name, rows in files:
        t = tally(rows)
        client.say(f"{name:<{width}} {t['answers']:>7} {t['errors']:>6} {t['empty']:>5} {t['cut']:>4} {t['cjk']:>4} "
                   f"{t['other']:>5} {t['cjk_chars']:>9} {t['words']:>7}")
    for (one, rows1), (two, rows2) in itertools.combinations(files, 2):
        ids = [pid for pid in rows1 if pid in rows2 and answered(rows1[pid]) is not None
               and answered(rows2[pid]) is not None]
        pairs = [(rows1[pid]["content"], rows2[pid]["content"]) for pid in ids]
        same = sum(x == y for x, y in pairs)
        client.say(f"\n{one} vs {two}: {len(ids)} questions answered by both, {same} answers identical")
        for label, count in (("has CJK", cjk_count), ("has another script", other_count)):
            t = table(pairs, lambda text: count(text) > 0)
            client.say(f"  {label:<18}: both {t['both']}, only {one} {t['first']}, only {two} {t['second']}, "
                       f"neither {t['neither']}, sign test p = {t['p']:.4g}")
        lone = [(pid, one, x) if cjk_count(x) else (pid, two, y) for pid, (x, y) in zip(ids, pairs)
                if (cjk_count(x) > 0) != (cjk_count(y) > 0)]
        if lone:
            client.say(f"  CJK on one side only ({min(len(lone), LISTED)} of {len(lone)} listed):")
        for pid, side, text in lone[:LISTED]:
            client.say(f"    {pid} only {side}: {around(text, CJK)!r}")
    return 0


def main(argv=None):
    client.utf8_stdout()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    modes = ap.add_subparsers(dest="mode", required=True)
    r = modes.add_parser("run", help="ask every question of one server and write the answers")
    r.add_argument("--url", required=True, help="base address of the server, e.g. http://127.0.0.1:8082")
    r.add_argument("--out", required=True, help="the JSON lines file to write")
    r.add_argument("--count", type=int, default=len(TOPICS) * len(KINDS), help="the first COUNT questions")
    r.add_argument("--parallel", type=int, default=4, help="requests at a time")
    r.add_argument("--max-tokens", type=int, default=3000, help="max_tokens of each request, thinking included")
    r.add_argument("--model", default=MODEL)
    r.add_argument("--timeout", type=float, default=900, help="seconds one request may take")
    c = modes.add_parser("compare", help="count CJK and other scripts per file and compare the files pair by pair")
    c.add_argument("files", nargs="+", help="JSON lines files written by run")
    a = ap.parse_args(argv)
    if a.mode == "compare":
        return compare(a)
    if not 1 <= a.count <= len(TOPICS) * len(KINDS):
        ap.error(f"--count must be between 1 and {len(TOPICS) * len(KINDS)}")
    if a.parallel < 1:
        ap.error("--parallel must be at least 1")
    return run(a)


if __name__ == "__main__":
    sys.exit(client.guarded(main))
