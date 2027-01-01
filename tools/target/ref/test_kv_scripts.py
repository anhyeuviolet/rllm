"""What replay-mtp.sh and regress.sh do with a KV format in 4 bits, with stand-ins for docker and the cards. Linux only.

    python3 -B tools/target/ref/test_kv_scripts.py

server.sh and soak.sh are in test_server_shell.py, the judge of speed.py in test_speed_marks.py.
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TARGET = Path(__file__).resolve().parents[1]
LOGGED = '#!/usr/bin/env bash\nprintf \'%s\\n\' "$*" >> "$STUB/{0}.log"\n'
# The stand-in for sha256sum reads what it is sent: one that ends before the script has written to it ends the script by the pipe.
SUM = LOGGED.format("sha256sum") + 'if [[ " $* " == *" - "* ]]; then cat > /dev/null; fi\n'
DOCKER = LOGGED.format("docker") + r'''
if [[ -n ${FAILS:-} && $* == *"$FAILS"* ]]; then exit 1; fi
kv=$(sed -n 's/.* --kv \([^ ]*\).*/\1/p' <<< "$*")
if [[ -n $kv ]]; then echo "MTP_OK kv=$kv cases=15 rounds=330 "; fi
'''


@unittest.skipUnless(sys.platform.startswith("linux"), "needs flock and paths of Linux")
class Scripts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.stub = self.root / "stub"
        for d in ("bin", "home/rllm", "stub"):
            (self.root / d).mkdir(parents=True)
        for name, text in (("docker", DOCKER), ("sha256sum", SUM), ("nvidia-smi", LOGGED.format("nvidia-smi")),
                           ("python3", LOGGED.format("python"))):
            self.program(self.root / "bin" / name, text)

    def program(self, path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)

    def bash(self, *args, **env):
        env = {"PATH": f"{self.root}/bin:/usr/bin:/bin", "HOME": f"{self.root}/home", "STUB": str(self.stub), **env}
        done = subprocess.run(["bash", *map(str, args)], env=env, capture_output=True, text=True, timeout=60)
        return done.returncode, done.stdout + done.stderr

    def lines(self, name, having=""):
        file = self.stub / f"{name}.log"
        return [x for x in file.read_text().splitlines() if having in x] if file.exists() else []

    # --- replay-mtp.sh ---

    def replay(self, formats):
        files = {"raw/cases.json": "{}", "gate/blocks/tolerance.json": "{}", "manifest/manifest.json": "{}", "ckpt/config.json": "{}"}
        for name, text in files.items():
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            (self.root / name).write_text(text)
        (self.root / "raw/answers").mkdir(exist_ok=True)
        (self.stub / "docker.log").unlink(missing_ok=True)
        code, said = self.bash(TARGET / "replay-mtp.sh", "GPU-1", self.root / "raw", RLLM_KV=formats, RLLM_ARBITER="none",
                               RLLM_GATE_DIR=f"{self.root}/gate", RLLM_MANIFEST_DIR=f"{self.root}/manifest", RLLM_CKPT=f"{self.root}/ckpt")
        self.assertEqual(code, 0, said)
        runs = self.lines("docker", "rllm-replay-mtp /ckpt")
        return [(x.split(" --kv ")[1].split()[0], "--attention /out/attention" in x) for x in runs]

    def test_every_format_after_bf16_gets_its_attention(self):
        self.assertEqual(self.replay("bf16 fp8 fp4 fp4b"), [(kv, True) for kv in ("bf16", "fp8", "fp4", "fp4b")])
        self.assertEqual(self.replay("bf16 fp4"), [("bf16", True), ("fp4", True)])
        self.assertEqual(self.replay("bf16 fp8"), [("bf16", True), ("fp8", True)])

    def test_without_bf16_before_it_a_format_gets_none(self):
        # There is nothing to read, and the program would end with an error.
        self.assertEqual(self.replay("fp4"), [("fp4", False)])
        self.assertEqual(self.replay("fp4 bf16 fp4b"), [("fp4", False), ("bf16", True), ("fp4b", True)])
        self.assertEqual(self.replay("bf16"), [("bf16", False)])

    # --- regress.sh ---

    def test_regress_checks_both_codecs_and_ends_with_a_wrong_one(self):
        for fails in ("fp4_test.py", "fp8_test.py"):
            (self.stub / "docker.log").unlink(missing_ok=True)
            code, said = self.bash(TARGET / "regress.sh", FAILS=fails)
            self.assertNotEqual(code, 0, said)
            self.assertIn(f"/w/{fails} Codec", self.lines("docker")[-1], "nothing may run after a codec that is wrong")
        self.assertTrue(self.lines("docker", "/w/fp8_test.py Codec"))
        (self.stub / "docker.log").unlink()
        self.bash(TARGET / "regress.sh", FAILS="cargo fmt")
        self.assertEqual([x.split("/w/")[-1] for x in self.lines("docker", "/w/fp")], ["fp8_test.py Codec", "fp4_test.py Codec"])


if __name__ == "__main__":
    unittest.main()
