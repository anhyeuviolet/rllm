"""run-long.sh with the real long_ask.py and made-up servers that answer from the prompts they get: only docker, the switch of the service and curl are
stubs. Six contexts of 300K, 600K and 1M tokens of one byte each. Linux only, some minutes. python3 test_run_long_whole.py"""
import contextlib
import json
import os
import signal
import socket
import sys
import unittest

import test_long
import test_run_long as stubs

# `docker run -d` starts long_fake.py of the kind in $STUB/kind.<rllm|vllm>; everything that runs long_ask.py runs it here.
DOCKER = stubs.DOCKER.replace('''case "$all" in
''', '''here() { local a=(); for x in "$@"; do case $x in /q/long_ask.py) x=$HERE/long_ask.py ;; /q/*) x=$DIR/${x#/q/} ;; /out/*) x=$OUT/${x#/out/} ;; http://127.0.0.1:8082) x=http://127.0.0.1:$PORT ;; esac; a+=("$x"); done; exec python3 -B "${a[@]}"; }
OUT=$(sed -n 's/.* -v \\([^ ]*\\):\\/out .*/\\1/p' <<< "$all")
halt() { local f; for f in "$STUB"/pid.*; do [[ -e $f ]] || continue; kill "$(cat "$f")" 2> /dev/null; rm -f "$f"; done; }
case "$all" in
    "stop kv"*|"stop -t"*|"rm -f kv"*) halt; for n in "$@"; do rm -f "$STUB/run.$n"; done; exit 0 ;;
    "run -d "*)
        if [[ -e $STUB/service ]]; then echo 'two servers on one card' >> "$STUB/fault"; fi
        kind=$(head -n 1 "$STUB/kind.${name#kv-long-}"); [[ $(wc -l < "$STUB/kind.${name#kv-long-}") == 1 ]] || sed -i 1d "$STUB/kind.${name#kv-long-}"
        # shellcheck disable=SC2086
        python3 -B "$HERE/long_fake.py" "$TOKENIZER" $kind --port "$PORT" > "$STUB/fake.log" 2>&1 < /dev/null 8>&- 9>&- &
        echo "$!" > "$STUB/pid.$name"; touch "$STUB/run.$name"; exit 0 ;;
    *"urllib.request"*) (exec 3<> "/dev/tcp/127.0.0.1/$PORT") 2> /dev/null; exit ;;
    *"long_ask.py "*) while [[ $1 != /q/long_ask.py ]]; do shift; done; here "$@" ;;
''', 1)


@unittest.skipUnless(sys.platform.startswith("linux"), "needs bash and paths of Linux")
class Whole(stubs.Long):
    # A server that is gone gets 60 s to be healthy again.
    LIMIT = 400

    # The tests of the class above ran on their own.
    for _name in [n for n in dir(stubs.Long) if n.startswith("test_")]:
        locals()[_name] = None
    del _name

    def setUp(self):
        super().setUp()
        test_long.Base.setUpClass()
        (self.root / "bin/docker").write_text(DOCKER)
        for name, folder in (("set", test_long.Base.set), ("set-edits", test_long.Base.edits_set)):
            for f in folder.iterdir():
                (self.dir / name / f.name).write_bytes(f.read_bytes())
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.servers(vllm="right", rllm="right")
        self.addCleanup(self.halt)

    def halt(self):
        for f in self.stub.glob("pid.*"):
            with contextlib.suppress(OSError, ValueError):
                os.kill(int(f.read_text()), signal.SIGKILL)

    def servers(self, **kinds):
        """The kinds of each server, one for every time that it is started; the last one stays."""
        for name, kind in kinds.items():
            (self.stub / f"kind.{name}").write_text(kind + "\n")

    def run_it(self, *args, **more):
        self.runs = getattr(self, "runs", 0) + 1
        return super().run_it("--each", "2", *args, HERE=str(stubs.HERE), DIR=str(self.dir), PORT=str(self.port), TOKENIZER=str(test_long.Base.dir / "tokenizer"), **more)

    def rows(self, arm, out="out"):
        return [json.loads(x) for x in (self.dir / f"{out}/{arm}.jsonl").read_text().splitlines()]

    def test_it_holds_and_going_on_costs_nothing(self):
        code, said = self.run_it()
        self.assertEqual(code, 0, said)
        self.assertRegex(said.splitlines()[-1], r"^LONG RUN HOLDS: rllm-fp4b against vllm-nvfp4, think, \+0\.0 points, .* service=up$")
        self.assertIn("variant b begins at the opening", said)
        self.assertRegex(said, r"FORECAST fit=6 of=6 budget=\d+")
        self.assertEqual([len(self.rows(a)) for a in ("vllm-nvfp4", "rllm-fp4b")], [451, 451])
        self.as_before()
        before = self.switched()
        self.assertEqual(self.run_it()[0], 0)
        self.assertEqual(self.switched(), before)
        # Another build of rllm does not go on with these answers.
        code, said = self.run_it(RLLM_LONG_FLAGS="--workspace-mib 704")
        self.assertEqual(code, 2)
        self.assertIn("was begun with another note", said)

    def test_the_fault_is_worse_and_two_broken_servers_have_no_verdict(self):
        self.servers(rllm="far")
        code, said = self.run_it("--only", "300k")
        self.assertEqual(code, 1, said)
        self.assertRegex(said.splitlines()[-1], r"^LONG RUN WORSE: .*behind token 262,144.* service=up$")
        for f in (self.dir / "out").iterdir():
            f.unlink()
        self.servers(vllm="broken", rllm="broken")
        said = self.run_it("--only", "300k")[1]
        self.assertRegex(said.splitlines()[-1], r"^LONG RUN OPEN: .*the base has too few right: all 0.0 % of 80, 300K 0.0 % of 70 service=up$")

    def test_the_set_of_edits_and_a_server_that_gives_the_edit_before(self):
        self.servers(rllm="before")
        code, said = self.run_it("--edits")
        self.assertEqual(code, 1, said)
        self.assertRegex(said.splitlines()[-1], r"^LONG RUN WORSE: rllm-fp4b against vllm-nvfp4, .*behind token 262,144, edits.* service=up$")
        self.assertIn("there is no variant b", said)
        self.assertRegex(said, r"FORECAST fit=6 of=6 budget=\d+")
        self.assertIn("| 32 | rllm-fp4b | 36 | 0 | 36 | 0 | 0 | 0 | 0 | 0 | - |", said)
        self.assertEqual([len(self.rows(a, "out-edits")) for a in ("vllm-nvfp4", "rllm-fp4b")], [6 * 36 + 1] * 2)
        self.assertFalse((self.dir / "out").exists())
        self.as_before()

    def test_thoughts_in_the_answers_end_it_at_the_trial(self):
        self.servers(vllm="thinks")
        code, said = self.run_it()
        self.assertEqual((code, said.splitlines()[-1]), (1, "LONG RUN INCOMPLETE: the trial of vllm-nvfp4 failed service=up"), said)
        self.assertFalse((self.dir / "out/vllm-nvfp4.jsonl").exists())
        self.as_before()

    def test_a_server_that_dies_is_started_again_and_ends_whole(self):
        # The trial is five requests; it dies in the middle of the second context.
        self.servers(vllm="dies --after 125\nright")
        code, said = self.run_it("--only", "300k,600k")
        self.assertIn("vllm-nvfp4 is gone: it is started once more", said)
        self.assertRegex(said.splitlines()[-1], r"^LONG RUN OPEN: .*no context of 1048K was asked service=up$", said)
        self.assertTrue(all(sum(r.get("status") == 200 for r in self.rows(a)) >= 300 for a in ("vllm-nvfp4", "rllm-fp4b")))


if __name__ == "__main__":
    unittest.main()
