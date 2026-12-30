"""Dockerfile.runtime and compose.rllm.yaml with a real docker, a stand-in for the toolchain image and a fake
server. No card, no network, nothing pulled:

    RLLM_TEST_DOCKER=1 RLLM_TEST_CC_IMAGE=<a local image with bash and gcc> python -B tools/target/ref/test_service_docker.py

rllm-build:cuda13.0 is an image with gcc. ubuntu:24.04 has to be here too (RLLM_TEST_RUN_IMAGE). Runs on
Linux and on Windows with Docker Desktop. The container gets a published port instead of the network of the host and no
card, by an override; everything else is compose.rllm.yaml as it is. Everything made here is named rllm-service-test
and removed, except a container called tiny-rllm: with one of that name present, nothing runs.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TARGET = HERE.parent
sys.path[:0] = [str(HERE), str(TARGET.parent / "api")]
import service_drill  # noqa: E402

NAME, IMAGE, FAKE, VOLUME = "tiny-rllm", "rllm-service-test:run", "rllm-service-test:build", "rllm-service-test-cache"
CC, RUN_IMAGE = os.environ.get("RLLM_TEST_CC_IMAGE", ""), os.environ.get("RLLM_TEST_RUN_IMAGE", "ubuntu:24.04")
COMMIT = "0123456789abcdef0123456789abcdef01234567"
# What rllm-service.sh gives compose.rllm.yaml unless RLLM_MTP=off.
MTP_FLAGS = ["--mtp", "--kv-pages", "4110", "--min-capacity", "786432", "--workspace-mib", "512"]
OVERRIDE = f"""services:
  rllm:
    network_mode: !reset null
    deploy: !reset null
    ports: ["127.0.0.1:${{RLLM_PORT}}:${{RLLM_PORT}}"]
volumes:
  cache:
    name: {VOLUME}
"""


def docker(*args, env=None, ok=True, timeout=600):
    # Docker Desktop reads paths itself: MSYS must not change those of the container.
    done = subprocess.run(["docker", *map(str, args)], capture_output=True, text=True, encoding="utf-8", timeout=timeout,
                          env={**os.environ, "MSYS_NO_PATHCONV": "1", **(env or {})})
    if ok and done.returncode:
        raise AssertionError(f"docker {args[:3]}: {done.stdout[-1500:]}\n{done.stderr[-3000:]}")
    return done


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(os.environ.get("RLLM_TEST_DOCKER") and CC, "set RLLM_TEST_DOCKER=1 and RLLM_TEST_CC_IMAGE")
class RealDocker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if docker("container", "inspect", NAME, ok=False).returncode == 0:
            raise unittest.SkipTest(f"a container {NAME} is here already")
        for image in (CC, RUN_IMAGE):
            docker("image", "inspect", image)
        cls.root = Path(tempfile.mkdtemp(prefix="rllm-service-docker-"))
        cls.addClassCleanup(shutil.rmtree, cls.root, ignore_errors=True)
        cls.addClassCleanup(lambda: docker("rmi", IMAGE, FAKE, ok=False))
        cls.addClassCleanup(lambda: docker("volume", "rm", VOLUME, ok=False))
        for name in ("ckpt", "manifest", "ctx/crates/cache", "ctx/src/tools/target"):
            (cls.root / name).mkdir(parents=True)
        (cls.root / "override.yaml").write_text(OVERRIDE)
        (cls.root / "key.env").write_text("OTHER_SECRET=other-s3cret\nNINFER_KEY=s3cret-key\n")
        docker("build", "--network", "none", "-t", FAKE, "--build-arg", f"CC_IMAGE={CC}", "-f",
               HERE / "fixtures/service/Dockerfile.fake-build", HERE / "fixtures/service")
        (cls.root / "ctx/src/Cargo.lock").write_text("")
        shutil.copytree(TARGET / "runtime", cls.root / "ctx/src/tools/target/runtime")
        docker(*cls.build_args(), "--target", "build", "--iidfile", cls.root / "stage", cls.root / "ctx")
        cls.stage = (cls.root / "stage").read_text()
        cls.sha = docker("run", "--rm", "--network", "none", "--entrypoint", "cat", cls.stage, "/out/binary.sha256").stdout.strip()
        docker(*cls.build_args(cls.sha), "-t", IMAGE, cls.root / "ctx")

    @staticmethod
    def build_args(sha=None, run_image=RUN_IMAGE):
        args = ["build", "--network", "none", "-f", TARGET / "Dockerfile.runtime"]
        for arg in (f"BUILD_IMAGE={FAKE}", f"RUN_IMAGE={run_image}", f"RLLM_COMMIT={COMMIT}", "RLLM_DIRTY=0", *([f"RLLM_BINARY_SHA256={sha}"] if sha else [])):
            args += ["--build-arg", arg]
        return args

    def setUp(self):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.env = dict(RLLM_RUNTIME_IMAGE=IMAGE, RLLM_PORT=str(self.port), RLLM_HOST="0.0.0.0", RLLM_GPU="GPU-a", RLLM_PEER_GPU="GPU-b",
                        RLLM_CKPT=str(self.root / "ckpt"), RLLM_MANIFEST=str(self.root / "manifest"), RLLM_UID="1000", RLLM_GID="1000",
                        RLLM_KEY_ENV_FILE=str(self.root / "key.env"), RLLM_LAYER_FLAGS=" ".join(MTP_FLAGS),
                        RLLM_VISION_FLAGS="--no-vision")
        os.environ["NINFER_KEY"] = "s3cret-key"
        self.addCleanup(os.environ.pop, "NINFER_KEY")
        self.addCleanup(lambda: docker("rm", "-f", NAME, ok=False))

    def compose(self, *args, ok=True, override=True, **more):
        files = ["-f", TARGET / "compose.rllm.yaml"] + (["-f", self.root / "override.yaml"] if override else [])
        return docker("compose", *files, *args, env={**self.env, **more}, ok=ok)

    def up(self, **more):
        self.compose("up", "-d", "--no-build", **more)

    def ready(self):
        until = time.time() + 30
        while service_drill.front(self.url) is None:
            self.assertLess(time.time(), until, docker("logs", NAME).stderr)
            time.sleep(0.2)

    def inspect(self):
        return json.loads(docker("container", "inspect", NAME).stdout)[0]

    def until_parked(self):
        until = time.time() + 40
        while time.time() < until:
            said = docker("exec", NAME, "/opt/rllm/entrypoint.sh", "state", ok=False).stdout.strip()
            if said.startswith("parked"):
                return said
            time.sleep(0.3)
        self.fail(docker("logs", NAME).stderr)

    def drill(self, function, **more):
        """A drill of service_drill.py on the real container. Only what the cards say is made up."""
        service_drill.missed.clear()
        seen = iter(({"GPU-a": (9000, {"1"})}, {"GPU-a": (9000, {"2"})})) if function is service_drill.kill else iter(lambda: {"GPU-a": (2, set())}, 0)
        real, service_drill.cards = service_drill.cards, lambda _: next(seen)
        try:
            function(argparse.Namespace(url=self.url, container=NAME, cards=["GPU-a"], deadline=60, drain=3, **more))
        finally:
            service_drill.cards = real
        return list(service_drill.missed)

    def test_the_image_says_what_it_is_and_has_no_toolchain(self):
        image = json.loads(docker("image", "inspect", IMAGE).stdout)[0]["Config"]
        self.assertEqual((image["Labels"]["rllm.commit"], image["Labels"]["rllm.dirty"], image["Labels"]["rllm.binary.sha256"]), (COMMIT, "0", self.sha))
        self.assertEqual(image["User"], "10001:10001")
        listed = docker("run", "--rm", "--network", "none", "--entrypoint", "bash", IMAGE, "-c",
                        "cd /opt/rllm; ls . lib; stat -c %a /cache; command -v cargo rustc nvcc gcc || echo no toolchain").stdout.split("\n")
        for name in ("rllm-server", "libnvrtc.so.13", "libnvrtc-builtins.so.13.0", "libcublasLt.so.13", "1777", "no toolchain"):
            self.assertIn(name, listed)
        self.assertNotIn("libnvrtc.so", listed)

    def test_a_label_that_is_not_true_or_a_toolchain_in_the_run_stage_stops_the_build(self):
        done = docker(*self.build_args("0" * 64), self.root / "ctx", ok=False)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("rllm-server: FAILED", done.stderr)
        done = docker(*self.build_args(self.sha, FAKE), self.root / "ctx", ok=False)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("is in the run stage", done.stderr)

    def test_the_compose_file_asks_for_what_it_should(self):
        both = json.loads(self.compose("config", "--format", "json", override=False).stdout)
        self.assertEqual((both["name"], list(both["services"]), both["services"]["rllm"]["container_name"]), (NAME, ["rllm"], NAME))
        s = both["services"]["rllm"]
        self.assertEqual(s["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"], ["GPU-a,GPU-b"])
        self.assertEqual(s["command"], ["/ckpt", "/manifest", "--listen", f"0.0.0.0:{self.port}", "--model", "qwen4-35b-a3b", "--gpu", "GPU-a", "--no-vision",
                                        "--drain", "30",
                                        *MTP_FLAGS])
        # RLLM_MTP=off: the flags from before MTP.
        off = json.loads(self.compose("config", "--format", "json", override=False, RLLM_LAYER_FLAGS="").stdout)["services"]["rllm"]
        self.assertEqual(off["command"][-2:], ["--drain", "30"])
        self.assertEqual((s["network_mode"], s["restart"], s["mem_limit"], s["stop_grace_period"]), ("host", "unless-stopped", str(48 << 30), "1m30s"))
        self.assertTrue(all(v.get("read_only") for v in s["volumes"] if v["type"] == "bind"))
        self.assertEqual(sum(v["type"] == "bind" for v in s["volumes"]), 3)
        one = json.loads(self.compose("config", "--format", "json", override=False, RLLM_PEER_GPU="", RLLM_SERVER_FLAGS="--kv-format bf16").stdout)["services"]["rllm"]
        self.assertEqual(one["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"], ["GPU-a"])
        self.assertEqual(one["command"][-2:], ["--kv-format", "bf16"])
        # Tests by default: neither the port nor the address of the service without being told.
        env = {k: v for k, v in self.env.items() if k not in ("RLLM_PORT", "RLLM_HOST")}
        plain = json.loads(docker("compose", "-f", TARGET / "compose.rllm.yaml", "config", "--format", "json", env=env).stdout)["services"]["rllm"]
        self.assertIn("127.0.0.1:18082", plain["command"])
        for name in ("RLLM_GPU", "RLLM_PEER_GPU", "RLLM_MANIFEST", "RLLM_KEY_ENV_FILE", "RLLM_LAYER_FLAGS", "RLLM_VISION_FLAGS"):
            env = {k: v for k, v in self.env.items() if k != name}
            done = docker("compose", "-f", TARGET / "compose.rllm.yaml", "config", env=env, ok=False)
            self.assertNotEqual(done.returncode, 0, name)
            self.assertIn(name, done.stderr)

    def test_a_killed_server_comes_back_and_a_stopped_one_ends_in_time(self):
        self.up()
        self.ready()
        now = self.inspect()
        self.assertEqual((now["HostConfig"]["Memory"], now["Config"]["StopTimeout"], now["Config"]["User"]), (48 << 30, 90, "1000:1000"))
        self.assertEqual(now["HostConfig"]["LogConfig"], {"Type": "json-file", "Config": {"max-size": "50m", "max-file": "5"}})
        self.assertIn(f"commit={COMMIT} binary_sha256={self.sha}", docker("logs", NAME).stderr)
        for text in (json.dumps(now), docker("logs", NAME).stderr, self.compose("config").stdout):
            self.assertNotIn("s3cret", text)
        until = time.time() + 40
        while self.inspect()["State"]["Health"]["Status"] != "healthy":
            self.assertLess(time.time(), until, self.inspect()["State"]["Health"])
            time.sleep(1)
        self.assertEqual(self.drill(service_drill.kill), [])
        self.assertEqual(self.inspect()["RestartCount"], 1)
        self.assertEqual(self.drill(service_drill.term), [])
        self.assertEqual((self.inspect()["State"]["ExitCode"], self.inspect()["State"]["Status"]), (0, "exited"))
        # As a person starts it by hand.
        docker("start", NAME)
        self.ready()

    def test_an_error_that_a_restart_cannot_cure_does_not_loop(self):
        self.up(RLLM_SERVER_FLAGS="--fake-exit 14")
        self.assertIn("parked code=14", self.until_parked())
        self.assertEqual(self.drill(service_drill.parked, code=14, watch=8), [])
        self.assertEqual(docker("logs", NAME).stderr.count("rllm-server fake"), 1)
        docker("stop", NAME)
        self.assertEqual(self.inspect()["State"]["ExitCode"], 14)
        # And the drill sees one that does loop.
        docker("rm", NAME)
        self.up(RLLM_SERVER_FLAGS="--fake-exit 1")
        self.assertRegex(" ".join(self.drill(service_drill.parked, code=14, watch=1)), "for good|started again|between two starts|ended with")

    def test_an_error_that_may_pass_is_tried_a_few_times(self):
        self.up(RLLM_SERVER_FLAGS="--fake-exit 12")
        time.sleep(3)
        self.assertGreaterEqual(self.inspect()["RestartCount"], 1)
        self.assertIn("restart in 0 s", docker("logs", NAME).stderr)

    def test_the_libraries_that_the_server_opened_are_those_of_the_image(self):
        bash = shutil.which("bash") if os.name != "nt" else r"C:\Program Files\Git\bin\bash.exe"
        # MSYS2_ARG_CONV_EXCL: `docker exec tiny-rllm /opt/...` means a path in the container.
        env = {**os.environ, "MSYS_NO_PATHCONV": "1", "MSYS2_ARG_CONV_EXCL": "*"}
        libs = lambda: subprocess.run([bash, (TARGET / "runtime-libs.sh").as_posix(), NAME], capture_output=True, text=True, env=env, timeout=60)
        self.up(RLLM_LD_TRACE="1")
        self.ready()
        done = libs()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        for line in ("IMAGE /opt/rllm/lib/libnvrtc.so.13", "IMAGE /opt/rllm/lib/libcublasLt.so.13", "NOT FOUND libnvrtc.so",
                     "IMAGE /opt/rllm/lib/libnvrtc-builtins.so.13.0"):
            self.assertIn(line, done.stdout.splitlines())
        docker("rm", "-f", NAME)
        # The fake closes the builtins again, as NVRTC may: only the trace shows them.
        self.up()
        self.ready()
        done = libs()
        self.assertEqual(done.returncode, 1)
        self.assertIn("UNUSED /opt/rllm/lib/libnvrtc-builtins.so.13.0", done.stdout)
        self.assertIn("NO TRACE", done.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
