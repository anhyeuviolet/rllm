"""run.sh with a made-up docker: which answers get which name. Linux only. python3 test_run.py"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The container tiny-rllm as the variables describe it. An arm "answers" by leaving a file.
DOCKER = r'''#!/usr/bin/env bash
printf '%s\n' "$*" >> "$STUB/docker.log"
case "$1 $*" in
    image*) exit 0 ;;
    inspect*State.Running*) echo "${RUNNING:-true}" ;;
    inspect*Config.Cmd*) printf '%s\n' /ckpt /manifest --listen "0.0.0.0:${PORT:-8082}" ${FLAGS:-} ;;
    inspect*tiny-rllm*) echo "id-$(cat "$STUB/id" 2> /dev/null || echo 1) image" ;;
    logs*) printf '%b' "${LOG:-}" ;;
    ps*) ;;
    run*"ask.py run"*)
        arm=$(sed -n 's/.*--arm \([^ ]*\) .*/\1/p' <<< "$*")
        echo '{}' > "$DIR/out/$arm.json"
        if [[ -n ${REPLACED:-} ]]; then echo 2 > "$STUB/id"; fi
        exit "${ASK_CODE:-0}" ;;
    run*"ask.py report"*) echo "REPORT $*" | sed 's/.*ask.py //' ;;
    *) echo "docker stub: $*" >&2; exit 9 ;;
esac
'''


@unittest.skipUnless(sys.platform.startswith("linux"), "needs bash and paths of Linux")
class Arms(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.dir = self.root / "q"
        for d in ("bin", "home/rllm/service", "q", "stub"):
            (self.root / d).mkdir(parents=True)
        (self.root / "home/rllm/service/up-key.env").write_text("NINFER_KEY=x\n")
        (self.root / "bin/docker").write_text(DOCKER)
        (self.root / "bin/docker").chmod(0o755)
        for name in ("ask.py", "cases.json"):
            (self.dir / name).write_text("{}")

    def run_it(self, *args, says="fp4", **env):
        log = f"ready on 0.0.0.0:8082, keys and values in {says}\\n" if says else "nothing of a format\\n"
        env = {"PATH": f"{self.root}/bin:/usr/bin:/bin", "HOME": f"{self.root}/home", "STUB": f"{self.root}/stub", "DIR": str(self.dir), "LOG": log, **env}
        done = subprocess.run(["bash", str(HERE / "run.sh"), str(self.dir), *args], env=env, capture_output=True, text=True, timeout=60)
        return done.returncode, done.stdout + done.stderr

    def asked(self):
        file = self.root / "stub/docker.log"
        return [line for line in file.read_text().splitlines() if "ask.py run" in line] if file.exists() else []

    def test_the_arm_of_the_format_that_is_served_is_asked_and_compared(self):
        (self.dir / "out").mkdir()
        (self.dir / "out/rllm-fp8.json").write_text("{}")
        code, said = self.run_it("--arm", "rllm-fp4", "--rllm-only", FLAGS="--kv-format fp8 --kv-format fp4")
        self.assertEqual(code, 0, said)
        self.assertEqual(len(self.asked()), 1)
        self.assertRegex(self.asked()[0], r"timeout 14400 python3 -B /q/ask.py run /q/cases.json /out/rllm-fp4.json --url http://127.0.0.1:8082 --arm rllm-fp4 --model qwen4-35b-a3b ")
        self.assertIn("report /q/out/rllm-fp8.json /q/out/rllm-fp4.json", (self.dir / "out/report-rllm-fp4.md").read_text())
        # Nothing here may stop or start a service.
        self.assertNotRegex((self.root / "stub/docker.log").read_text(), r"(?m)^(stop|start|update|rm) ")

    def test_an_arm_of_another_format_is_refused_before_anything_is_asked(self):
        for arm, says, flags in (("rllm-fp8", "fp4", "--kv-format fp4"), ("rllm-fp4", "fp8", ""), ("rllm-fp4", "fp4b", "--kv-format fp4b"),
                                 ("rllm-fp4", "fp8", "--kv-format fp4"), ("rllm-fp4", "fp4", ""), ("rllm-fp4", "", "")):
            code, said = self.run_it("--arm", arm, "--rllm-only", says=says, FLAGS=flags)
            self.assertEqual(code, 2, (arm, says, flags, said))
            self.assertIn("STOPPED before anything was touched", said)
        self.assertEqual(self.asked(), [])

    def test_without_the_line_of_the_log_an_explicit_flag_says_it(self):
        code, said = self.run_it("--arm", "rllm-fp4", "--rllm-only", "--check", says="", FLAGS="--kv-format fp4")
        self.assertEqual((code, said.splitlines()[-1]), (0, "CHECK_OK"), said)

    def test_the_last_start_counts(self):
        log = "ready on x, keys and values in fp4\\nready on x, keys and values in fp8\\n"
        self.assertEqual(self.run_it("--arm", "rllm-fp8", "--rllm-only", "--check", LOG=log)[0], 0)

    def test_what_is_asked_wrong_stops(self):
        flags = dict(FLAGS="--kv-format fp4")
        for args, env in (((), {}), (("--arm", "fp4"), {}), (("--arm",), {}), (("--arm", "rllm-fp5"), {}), (("--arm", "rllm-fp4", "--more"), {}),
                          (("--arm", "rllm-fp4", "--rllm-only"), dict(PORT="18082")), (("--arm", "rllm-fp4", "--rllm-only"), dict(RUNNING="false"))):
            code, said = self.run_it(*args, **flags, **env)
            self.assertEqual(code, 2, (args, env, said))
        self.assertEqual(self.asked(), [])

    def test_a_request_without_an_answer_or_another_container_is_no_success(self):
        flags = dict(FLAGS="--kv-format fp4")
        code, said = self.run_it("--arm", "rllm-fp4", "--rllm-only", ASK_CODE="1", **flags)
        self.assertEqual(code, 1, said)
        code, said = self.run_it("--arm", "rllm-fp4", "--rllm-only", REPLACED="1", **flags)
        self.assertEqual(code, 1, said)
        self.assertIn("the container changed while it was asked", said)


if __name__ == "__main__":
    unittest.main()
