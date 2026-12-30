"""A stand-in for the Messages API of Anthropic, on 127.0.0.1 only. Standard library only.

It records what `claude -p` really sends: method, path with its query, the headers (the value of a header with a key is hidden)
and the raw body. The recordings go to `out_dir`; they may hold private text and do not belong in Git.

Scenarios (`scenario`):
  tool       turn 1: thinking + text + tool_use; a turn with a tool_result: the last sentence
  tool_nosig as `tool`, but the thinking block has NO signature_delta
  multi      turn 1: thinking + two tool_use at once; then the end
  edit       (--write) a tool_use of Edit that makes a new file with an empty old_string
  denied     (read only) a tool_use of Bash `touch`, a command that writes and is not in allowedTools. `echo` would be let through
  readmissing  a tool_use of Read for a file that is not there
  notool     thinking + one sentence, no tool
  loop       always a tool_use, to reach --max-turns; a request without tools gets text
  error400   every /v1/messages gets a 400 in the form of OpenAI {"error": {message,type,param,code}}
  error400a  as error400, in the form of Anthropic {"type":"error","error":{type,message}}
  error500   every /v1/messages gets a 500 in the form of OpenAI
  cut        the stream ends in the middle and the connection closes
"""
import gzip
import json
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REDACT_HEADERS = {"authorization", "x-api-key", "proxy-authorization", "cookie"}
INPUT_TOKENS = [1000]       # the input tokens that usage names; `compact` sets many, so that the client asks for a summary
SIGNATURE = "FAKESIG-" + "A" * 56
THINK_TEXT = "Toi can doc tep roi tra loi. (suy nghi gia cua may chu gia)"
FINAL_TEXT = "Xong. Day la cau tra loi cuoi cua may chu gia."

ID_COUNTER = 0
ID_LOCK = threading.Lock()


def next_id(prefix):
    global ID_COUNTER
    with ID_LOCK:
        ID_COUNTER += 1
        return f"{prefix}FAKE{ID_COUNTER:04d}"


def sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n".encode()


def last_user_has_tool_result(body):
    msgs = body.get("messages") or []
    if not msgs:
        return False
    c = msgs[-1].get("content")
    return isinstance(c, list) and any(isinstance(b, dict) and b.get("type") == "tool_result" for b in c)


def tool_names(body):
    return [t.get("name") for t in (body.get("tools") or []) if isinstance(t, dict)]


def pick_tool_calls(body, scenario, write):
    """[(name, input)] for turn 1, or [] when the last sentence is due."""
    names = tool_names(body)
    if scenario in ("tool", "tool_nosig", "loop", "cut", "compact"):
        if write and "Bash" in names:
            return [("Bash", {"command": "echo capture-ok", "description": "echo thu"})]
        if "Read" in names:
            return [("Read", {"file_path": body["_cwd_hint"] + "/hello.txt"})]
        if "Bash" in names:
            return [("Bash", {"command": "ls -a .", "description": "liet ke thu muc"})]
    if scenario == "edit" and "Edit" in names:      # a new file: an empty old_string
        return [("Edit", {"file_path": body["_cwd_hint"] + "/new.txt", "old_string": "", "new_string": "moi\n"})]
    if scenario == "denied" and "Bash" in names:    # read only: `touch` is not in allowedTools
        return [("Bash", {"command": "touch denied.txt", "description": "thu bi tu choi"})]
    if scenario == "readmissing" and "Read" in names:
        return [("Read", {"file_path": body["_cwd_hint"] + "/khong-co.txt"})]
    if scenario == "multi":
        out = []
        if "Read" in names:
            out.append(("Read", {"file_path": body["_cwd_hint"] + "/hello.txt"}))
        if "Bash" in names:
            out.append(("Bash", {"command": "ls -a .", "description": "liet ke thu muc"}))
        return out
    return []


def build_blocks(body, scenario, write):
    """The blocks of the answer, and its stop_reason."""
    has_res = last_user_has_tool_result(body)
    calls = [] if (has_res and scenario != "loop") else pick_tool_calls(body, scenario, write)
    if scenario == "notool":
        calls = []
    blocks = []
    with_sig = scenario != "tool_nosig"
    if not has_res or scenario == "loop":
        blocks.append({"type": "thinking", "thinking": THINK_TEXT, "signature": SIGNATURE if with_sig else None})
    if calls:
        blocks.append({"type": "text", "text": "Toi se goi cong cu."})
        for name, inp in calls:
            blocks.append({"type": "tool_use", "id": next_id("toolu_"), "name": name, "input": inp})
        return blocks, "tool_use"
    if has_res:
        blocks.append({"type": "thinking", "thinking": "Da co ket qua, viet cau cuoi.",
                       "signature": SIGNATURE if with_sig else None})
    blocks.append({"type": "text", "text": FINAL_TEXT})
    return blocks, "end_turn"


def message_dict(model, blocks, stop_reason):
    content = []
    for b in blocks:
        b = dict(b)
        if b["type"] == "thinking" and b.get("signature") is None:
            b.pop("signature")
        content.append(b)
    return {"id": next_id("msg_"), "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": stop_reason, "stop_sequence": None,
            "usage": {"input_tokens": INPUT_TOKENS[0], "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
                      "output_tokens": 50}}


def stream_events(model, blocks, stop_reason, cut_after=None):
    """The events of a stream in the order of Anthropic. cut_after: stop after so many (`cut`)."""
    msg = message_dict(model, [], None)
    msg["usage"]["output_tokens"] = 1
    evs = [("message_start", {"type": "message_start", "message": msg}),
           ("ping", {"type": "ping"})]
    for i, b in enumerate(blocks):
        if b["type"] == "thinking":
            evs.append(("content_block_start", {"type": "content_block_start", "index": i,
                                                "content_block": {"type": "thinking", "thinking": ""}}))
            half = len(b["thinking"]) // 2
            for part in (b["thinking"][:half], b["thinking"][half:]):
                evs.append(("content_block_delta", {"type": "content_block_delta", "index": i,
                                                    "delta": {"type": "thinking_delta", "thinking": part}}))
            if b.get("signature") is not None:
                evs.append(("content_block_delta", {"type": "content_block_delta", "index": i,
                                                    "delta": {"type": "signature_delta", "signature": b["signature"]}}))
        elif b["type"] == "text":
            evs.append(("content_block_start", {"type": "content_block_start", "index": i,
                                                "content_block": {"type": "text", "text": ""}}))
            half = len(b["text"]) // 2
            for part in (b["text"][:half], b["text"][half:]):
                evs.append(("content_block_delta", {"type": "content_block_delta", "index": i,
                                                    "delta": {"type": "text_delta", "text": part}}))
        elif b["type"] == "tool_use":
            evs.append(("content_block_start", {"type": "content_block_start", "index": i,
                                                "content_block": {"type": "tool_use", "id": b["id"],
                                                                  "name": b["name"], "input": {}}}))
            js = json.dumps(b["input"], ensure_ascii=False, separators=(",", ":"))
            half = len(js) // 2
            for part in (js[:half], js[half:]):
                evs.append(("content_block_delta", {"type": "content_block_delta", "index": i,
                                                    "delta": {"type": "input_json_delta", "partial_json": part}}))
        evs.append(("content_block_stop", {"type": "content_block_stop", "index": i}))
    evs.append(("message_delta", {"type": "message_delta",
                                  "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                                  "usage": {"input_tokens": INPUT_TOKENS[0], "cache_creation_input_tokens": 0,
                                            "cache_read_input_tokens": 0, "output_tokens": 50}}))
    evs.append(("message_stop", {"type": "message_stop"}))
    if cut_after is not None:
        evs = evs[:cut_after]
    return evs


def openai_error(status):
    if status == 400:
        return {"error": {"message": "Unsupported field: fake_field (capture server test)",
                          "type": "BadRequestError", "param": "fake_field", "code": 400}}
    return {"error": {"message": "fake internal error", "type": "InternalServerError", "param": None, "code": 500}}


class Recorder:
    def __init__(self, out_dir):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n = 0
        self.lock = threading.Lock()

    def save(self, method, path, headers, raw_body, note=""):
        with self.lock:
            self.n += 1
            n = self.n
        hdrs = []
        for k, v in headers:
            if k.lower() in REDACT_HEADERS:
                v = f"<hidden, {len(v)} characters>"
            hdrs.append([k, v])
        (self.dir / f"{n:03d}-req.json").write_text(json.dumps(
            {"n": n, "time": time.strftime("%H:%M:%S"), "method": method, "path": path, "headers": hdrs,
             "body_bytes": len(raw_body), "note": note}, ensure_ascii=False, indent=1), encoding="utf-8")
        if raw_body:
            (self.dir / f"{n:03d}-body.json").write_bytes(raw_body)
        return n


def make_handler(state):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _read(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            enc = (self.headers.get("Content-Encoding") or "").lower()
            try:
                if enc == "gzip":
                    raw = gzip.decompress(raw)
                elif enc == "deflate":
                    raw = zlib.decompress(raw)
            except Exception:
                pass
            return raw

        def _json(self, status, obj):
            data = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.state_handle("GET")

        def do_POST(self):
            self.state_handle("POST")

        def do_HEAD(self):
            self.state_handle("HEAD")

        def do_OPTIONS(self):
            self.state_handle("OPTIONS")

        def state_handle(self, method):
            raw = self._read()
            path_only = self.path.split("?")[0]
            n = state["rec"].save(method, self.path, self.headers.items(), raw)
            scenario, write = state["scenario"], state["write"]
            if path_only.endswith("/v1/messages/count_tokens"):
                return self._json(200, {"input_tokens": 1234})
            if path_only.endswith("/v1/messages") and method == "POST":
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception:
                    return self._json(400, openai_error(400))
                if scenario == "error400a":
                    return self._json(400, {"type": "error", "error": {
                        "type": "invalid_request_error", "message": "Unsupported field: fake_field (capture)"}})
                if scenario in ("error400", "error500"):
                    return self._json(400 if scenario == "error400" else 500, openai_error(400 if scenario == "error400" else 500))
                body["_cwd_hint"] = state["cwd_hint"]
                blocks, stop = build_blocks(body, scenario, write)
                model = body.get("model", "fake-model")
                if body.get("stream"):
                    cut = 9 if scenario == "cut" else None
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for ev, data in stream_events(model, blocks, stop, cut):
                        self.wfile.write(sse(ev, data))
                        self.wfile.flush()
                    if cut:
                        self.close_connection = True
                        return
                    self.close_connection = True
                    return
                return self._json(200, message_dict(model, blocks, stop))
            # another path (such as /v1/models): recorded, and answered with a 404 of Anthropic
            return self._json(404, {"type": "error", "error": {"type": "not_found_error", "message": "fake: " + path_only}})

    return H


class FakeServer:
    def __init__(self, out_dir, scenario="tool", write=False, cwd_hint="."):
        INPUT_TOKENS[0] = 195000 if scenario == "compact" else 1000
        self.state = {"rec": Recorder(out_dir), "scenario": scenario, "write": write, "cwd_hint": cwd_hint}
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.state))
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self):
        self.thread.start()
        return f"http://127.0.0.1:{self.port}"

    def stop(self):
        self.httpd.shutdown()
        self.httpd.server_close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scenario", default="tool")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--cwd-hint", default=".")
    a = ap.parse_args()
    s = FakeServer(a.out, a.scenario, a.write, a.cwd_hint)
    print(s.start(), flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        s.stop()
