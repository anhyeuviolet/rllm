"""Small HTTP helpers shared by compare_replies.py, functional_check.py and measure_sessions.py. Standard library only.

The service key comes from the NINFER_KEY environment variable and from nowhere else. It is never
printed: every text that may reach the screen or a file goes through scrub().
"""
import http.client
import json
import os
import re
import sys
import threading
import time
import urllib.parse

KEY_ENV = "NINFER_KEY"
CONTROL = re.compile(r"[\x00-\x1f\x7f]+")


def key():
    """The key without surrounding blanks (a trailing CR from a Windows shell is common). A control character
    inside it is refused without showing the value: http.client would put the whole key into its error text."""
    value = (os.environ.get(KEY_ENV) or "").strip()
    if CONTROL.search(value):
        raise SystemExit(f"{KEY_ENV} contains a control character; fix the variable (the value is not shown)")
    return value or None


def scrub(text):
    """Hide the key, and its pieces split at control characters, in a text. Always cut a text AFTER scrubbing it."""
    raw = os.environ.get(KEY_ENV) or ""
    if not isinstance(text, str):
        return text
    for secret in sorted({raw, raw.strip(), *CONTROL.split(raw)}, key=len, reverse=True):
        if secret:
            text = text.replace(secret, "***")
    return text


def snip(text, size):
    return scrub(text)[:size]


def say(*parts, sep=" ", end="\n", file=None, flush=True):
    """The only way the three tools print: whatever reaches the screen, a pipe or a log goes through scrub()."""
    print(scrub(sep.join(str(p) for p in parts)), end=end, file=file or sys.stdout, flush=flush)


def recount(base, token, model, text, completion):
    """The tokens of a text that the server wrote, counted again by the server's own /tokenize, against the
    completion_tokens it reported. A few tokens differ: the tag that closes the thinking and the end token are in
    the count and not in the text. Returns (True | False | None, line); None when /tokenize cannot say."""
    try:
        reply = request(base, "/tokenize", {"model": model, "prompt": text, "add_special_tokens": False}, token=token, timeout=120)
        if reply.status != 200:
            return None, f"no /tokenize (HTTP {reply.status})"
        counted = len(reply.json()["tokens"])
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return None, "/tokenize cannot be read"
    if type(completion) is not int:
        return False, f"completion_tokens {completion!r} is not a count"
    slack = max(8, -(-completion // 50))
    return abs(counted - completion) <= slack, f"{counted} tokens counted again, {completion} reported, slack {slack}"


def guarded(main, argv=None):
    """Run main so that no traceback, in the main thread or any other, can carry the key to the screen."""
    def hook(args):
        print(f"thread error: {args.exc_type.__name__}: {snip(str(args.exc_value), 300)}", file=sys.stderr)
    threading.excepthook = hook
    try:
        return main(argv)
    except (SystemExit, KeyboardInterrupt):
        raise
    except Exception as e:
        print(f"error: {type(e).__name__}: {snip(str(e), 300)}", file=sys.stderr)
        return 1


def utf8_stdout():
    """Vietnamese text must not crash a Windows console (and stays harmless when stdout is replaced)."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")


def media(kind):
    return (kind or "").split(";")[0].strip().lower() or None


class Reply:
    def __init__(self, status, kind, body, seconds):
        self.status, self.kind, self.body, self.seconds = status, kind, body, seconds

    @property
    def text(self):
        return self.body.decode("utf-8", "replace")

    def json(self):
        return json.loads(self.body)


def connect(base, timeout):
    """A direct connection (no system proxy: the key must go to this host only)."""
    parts = urllib.parse.urlsplit(base)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise SystemExit(f"bad --url {base!r}: expected http://host:port")
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    return cls(parts.hostname, parts.port, timeout=timeout), parts.path.rstrip("/")


def headers_for(token, style, extra):
    head = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
    if token and style == "bearer":
        head["Authorization"] = "Bearer " + token
    elif token and style == "x-api-key":
        head["x-api-key"] = token
    head.update(extra or {})
    return head


def encode(body):
    if body is None or isinstance(body, bytes):
        return body
    return json.dumps(body, ensure_ascii=False).encode()


def open_stream(base, path, body, token=None, style="bearer", extra=None, timeout=600):
    """POST and return (connection, response) with the headers read; the caller reads lines and closes.
    conn.stream_sock is the socket (http.client drops conn.sock once a close-delimited answer starts)."""
    conn, prefix = connect(base, timeout)
    conn.request("POST", prefix + path, encode(body), headers_for(token, style, extra))
    conn.stream_sock = conn.sock
    return conn, conn.getresponse()


def request(base, path, body=None, token=None, style="bearer", extra=None, timeout=600, method=None):
    """One whole call. A missing body means GET. token=None sends no credentials at all."""
    conn, prefix = connect(base, timeout)
    began = time.time()
    try:
        conn.request(method or ("GET" if body is None else "POST"), prefix + path, encode(body),
                     headers_for(token, style, extra))
        response = conn.getresponse()
        data = response.read()
        return Reply(response.status, response.getheader("Content-Type"), data, time.time() - began)
    finally:
        conn.close()


def sse_blocks(text):
    """Split a server-sent-event body into (event name or None, data string) pairs."""
    blocks = []
    for raw in text.replace("\r\n", "\n").split("\n\n"):
        event, data = None, []
        for line in raw.split("\n"):
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].lstrip())
        if data or event:
            blocks.append((event, "\n".join(data)))
    return blocks


def metrics(base, timeout=10):
    """{name: sum over its samples} from /metrics, or None when it cannot be read (a network error is not a number)."""
    try:
        reply = request(base, "/metrics", timeout=timeout)
        if reply.status != 200:
            return None
        found = {}
        for line in reply.text.splitlines():
            if not line or line.startswith("#"):
                continue
            head, _, value = line.rpartition(" ")
            found[head.split("{")[0]] = found.get(head.split("{")[0], 0.0) + float(value)
        return found
    except (OSError, http.client.HTTPException, ValueError):
        return None


def metric(base, name, timeout=10):
    """One metric (summed over its labels), or None when /metrics cannot be read or lacks it."""
    return (metrics(base, timeout) or {}).get(name)
