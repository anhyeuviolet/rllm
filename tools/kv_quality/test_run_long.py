"""run-long.sh with a made-up docker, switch of the service and curl: that the service always comes back as it was, that a run that was cut goes on,
that one lost question costs no night, and that the last line says how it ended. Linux only. python3 test_run_long.py"""
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMIT = "0123456789abcdef0123456789abcdef01234567"
# The state is in files of $STUB: `service` holds the id of the container of the service while it runs, `policy` its restart policy;
# run.<name> is there while a server of ours runs. What the client is to do for an arm is in $STUB/<arm>: the exit codes of `run`, one
# line for each call, 0 when there is none; those of its trial in $STUB/trial.<arm>.
DOCKER = r'''#!/usr/bin/env bash
all="$*"
printf '%s\n' "$all" >> "$STUB/docker.log"
name=$(sed -n 's/.*--name \(kv-long-[a-z]*\).*/\1/p' <<< "$all")
arm=$(sed -n 's/.*--arm \([^ ]*\) .*/\1/p' <<< "$all")
next() { local code; code=$(head -n 1 "$STUB/$1" 2> /dev/null); sed -i 1d "$STUB/$1" 2> /dev/null; echo "${code:-0}"; }
case "$all" in
    "image inspect -f {{.Id}}"*) echo "sha256:0123456789abcdef" ;;
    "image inspect -f"*) echo "${LABELS:-$COMMIT 0}" ;;
    "image inspect"*) ;;
    "inspect -f {{.State.Running}} tiny-rllm") if [[ -e $STUB/service ]]; then echo true; else echo false; fi ;;
    "inspect -f {{.State.Running}} kv-long-"*) if [[ -e $STUB/run.${all##* } ]]; then echo true; else echo false; fi ;;
    "inspect -f {{.Id}} {{.Image}} tiny-rllm") echo "$(cat "$STUB/service" 2> /dev/null || echo id-1) image" ;;
    "inspect -f {{.HostConfig.RestartPolicy"*) cat "$STUB/policy" ;;
    "update --restart="*) new=${2#--restart=}; [[ $new == *:* ]] || new=$new:0; echo "$new" > "$STUB/policy" ;;
    "ps -aq"*) ls "$STUB" | grep '^run\.' ;;
    "start tiny-rllm") if [[ -z ${NO_START:-} ]]; then echo id-1 > "$STUB/service"; fi ;;
    "stop -t 90 tiny-rllm") rm -f "$STUB/service" ;;
    "stop "*|"rm -f "*) if [[ $1 == stop && -n ${SLOW_STOP:-} ]]; then touch "$STUB/stopping"; /bin/sleep "$SLOW_STOP"; fi; for n in "$@"; do rm -f "$STUB/run.$n"; done ;;
    "logs "*) echo "GPU KV cache size: 1,200,000 tokens" ;;
    "run -d "*)
        if [[ -e $STUB/service ]] || ls "$STUB" | grep -q '^run\.'; then echo 'two servers on one card' >> "$STUB/fault"; fi
        if [[ ${NO_SERVER:-} == "$name" ]]; then exit 1; fi
        touch "$STUB/run.$name"
        if [[ -n ${SLOW_START:-} ]]; then /bin/sleep "$SLOW_START"; fi ;;
    *"urllib.request"*) ;;
    *"long_ask.py left"*)
        if [[ ${OTHER:-} == "$arm" ]]; then echo "STOPPED: /out/$arm.jsonl was begun with another note: move it away to begin anew"; exit 2; fi
        if [[ -e $STUB/done.$arm ]] || [[ $all == *--begun* && ! -e $STUB/lost.$arm ]]; then echo 'LEFT 0 of 5'; exit 0; fi
        echo 'LEFT 5 of 5'; exit 1 ;;
    *"long_ask.py trial"*)
        if [[ $all != *--url* ]]; then [[ -e $STUB/tried.$arm ]]; exit; fi
        code=$(next "trial.$arm"); if [[ $code == 0 ]]; then touch "$STUB/tried.$arm"; fi; exit "$code" ;;
    *"long_ask.py forecast"*) echo '| hours |'; echo "FORECAST fit=${FIT:-30} of=30 budget=7000"; [[ ${FIT:-30} != 0 ]] ;;
    *"long_ask.py run"*)
        if [[ ! -e $STUB/run.kv-long-${arm%%-*} ]]; then echo 'asked without its server' >> "$STUB/fault"; fi
        if [[ -n ${SLOW:-} ]]; then /bin/sleep "$SLOW"; fi
        code=$(next "$arm")
        case $code in
            0) rm -f "$STUB/lost.$arm"; [[ $all == *--begun* ]] || touch "$STUB/done.$arm" ;;
            1|6) touch "$STUB/lost.$arm" ;;
            3) rm -f "$STUB/run.kv-long-${arm%%-*}"; touch "$STUB/lost.$arm" ;;
        esac
        exit "$code" ;;
    *"long_ask.py report"*) echo '| a table |'; echo "LONG VERDICT ${SAYS:-HOLDS: rllm against vllm}"; [[ ${SAYS:-HOLDS} == HOLDS* ]] ;;
    *) echo "docker stub: $all" >&2; exit 9 ;;
esac
'''
# In place of service.sh: `stop` leaves the restart policy at no, and `start` here sets unless-stopped.
SWITCH = r'''#!/usr/bin/env bash
echo "$*" >> "$STUB/switch.log"
case $1 in
    stop) if [[ -n ${STOP_FAILS:-} ]]; then echo 'switch: no'; exit 1; fi
         if [[ -n ${SLOW_SWITCH:-} ]]; then /bin/sleep "$SLOW_SWITCH"; fi
         echo "the stop goes on"
         touch "$STUB/stops"
         echo no:0 > "$STUB/policy"; rm -f "$STUB/service" ;;
    start) if [[ -n ${START_FAILS:-} ]]; then echo 'switch: no'; exit 1; fi
          for i in 1 2 3 4 5; do echo "line $i"; done; echo "${COMES:-id-1}" > "$STUB/service"; echo unless-stopped:0 > "$STUB/policy" ;;
esac
'''
OTHERS = {"curl": '#!/usr/bin/env bash\nif [[ -e $STUB/service ]]; then echo -n 200; else echo -n 000; exit 7; fi\n', "nvidia-smi": '#!/usr/bin/env bash\necho "GPU-1, NVIDIA RTX PRO 5000 Blackwell"\n',
          "sleep": "#!/usr/bin/env bash\nexec /bin/sleep 0.05\n"}


@unittest.skipUnless(sys.platform.startswith("linux"), "needs bash and paths of Linux")
class Long(unittest.TestCase):
    LIMIT = 60

    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.dir, self.stub = self.root / "q", self.root / "stub"
        for d in ("bin", "home", "q/set", "q/set-edits", "stub", "ckpt", "manifest"):
            (self.root / d).mkdir(parents=True)
        for name, text in {"bin/docker": DOCKER, "bin/switch": SWITCH, **{f"bin/{k}": v for k, v in OTHERS.items()}}.items():
            (self.root / name).write_text(text)
            (self.root / name).chmod(0o755)
        for name in ("ask.py", "long_ask.py", "long_make.py", "qwen_tokens.py", "set/index.json", "set-edits/index.json"):
            (self.dir / name).write_text("{}")
        (self.stub / "service").write_text("id-1\n")
        (self.stub / "policy").write_text("unless-stopped:0\n")

    def command(self, *args, folder=None, **env):
        env = {"PATH": f"{self.root}/bin:/usr/bin:/bin", "HOME": f"{self.root}/home", "STUB": str(self.stub), "COMMIT": COMMIT, "RLLM_CKPT": f"{self.root}/ckpt",
               "RLLM_MANIFEST_DIR": f"{self.root}/manifest", "RLLM_SERVICE_SWITCH": f"{self.root}/bin/switch", "LONG_BACK_TRIES": "3", **env}
        return ["bash", str(HERE / "run-long.sh"), str(folder or self.dir), COMMIT, *args], env

    def run_it(self, *args, **more):
        command, env = self.command(*args, **more)
        done = subprocess.run(command, env=env, capture_output=True, text=True, timeout=self.LIMIT)
        self.assertFalse((self.stub / "fault").exists(), done.stdout + done.stderr)
        return done.returncode, done.stdout + done.stderr

    def calls(self, what):
        file = self.stub / "docker.log"
        return [x for x in file.read_text().splitlines() if what in x] if file.exists() else []

    def switched(self):
        file = self.stub / "switch.log"
        return file.read_text().split() if file.exists() else []

    def as_before(self, policy="unless-stopped:0"):
        """The service runs, the very container with its policy, and nothing of ours is left."""
        self.assertEqual((self.stub / "service").read_text() if (self.stub / "service").exists() else None, "id-1\n")
        self.assertEqual((self.stub / "policy").read_text().strip(), policy)
        self.assertEqual([p.name for p in [*self.stub.glob("run.*"), *self.dir.glob("out*/down.*")]], [])

    def ends(self, code, line, *args, **more):
        got, said = self.run_it(*args, **more)
        self.assertEqual((got, said.splitlines()[-1]), (code, line), said)
        return said

    def test_contexts_from_a_number_on(self):
        self.ends(0, "LONG RUN HOLDS: rllm against vllm service=up", "--from", "11", "--each", "20")
        for what in ("trial", "forecast", "run", "left"):
            calls = self.calls(f"long_ask.py {what}")
            self.assertTrue(calls, what)
            for c in calls:
                self.assertIn(" --each 20 --ways think --from 11 ", c + " ")

    def test_both_are_tried_then_asked_and_the_verdict_is_the_last_line(self):
        said = self.ends(0, "LONG RUN HOLDS: rllm against vllm service=up", "--each", "20", "--hours", "9")
        self.as_before()
        self.assertEqual(self.switched(), ["stop", "start"])
        # rllm shows that it can before vLLM gets hours, and the forecast stands before the long part.
        steps = [x.split(" --")[0] for x in ("".join(c.split("long_ask.py ")[1:]) for c in self.calls("--name kv-long-client"))]
        self.assertEqual(steps, ["trial /q/set /out/trial-rllm-fp4b.json", "trial /q/set /out/trial-vllm-nvfp4.json", "run /q/set /out/vllm-nvfp4.jsonl", "run /q/set /out/rllm-fp4b.jsonl"])
        self.assertLess(said.index("FORECAST fit=30"), said.index("+ARM vllm" if "+ARM vllm" in said else "ARM vllm"))
        self.assertEqual((len(self.calls("--name kv-long-vllm")), len(self.calls("--name kv-long-rllm"))), (1, 2))
        self.assertRegex(self.calls("long_ask.py forecast")[0], r"/out/vllm-nvfp4.jsonl /out/trial-vllm-nvfp4.json /out/rllm-fp4b.jsonl /out/trial-rllm-fp4b.json --each 20 --ways think --hours 9.00")
        runs = self.calls("long_ask.py run")
        self.assertRegex(runs[0], r"--each 20 --ways think --budget (7000|6999) --trial /out/trial-vllm-nvfp4.json --arm vllm-nvfp4 --note vllm/vllm-openai:qwen4 0123456789ab /.*/ckpt --trust")
        self.assertRegex(runs[1], r"--each 20 --ways think --budget 32[34]\d\d --trial .* --arm rllm-fp4b .*--same-as /out/vllm-nvfp4.jsonl$")
        self.assertRegex(self.calls("--name kv-long-vllm")[0], r"--max-model-len 1048576 --max-num-seqs 1 .*--kv-cache-dtype nvfp4 ")
        self.assertRegex(self.calls("--name kv-long-rllm")[0], r"--context 1048576 --kv-format fp4b .*--prefix-cache-gib 13 ")
        self.assertIn("| a table |", (self.dir / "out/report-rllm-fp4b.md").read_text())

    def test_the_set_of_edits_has_folders_of_its_own(self):
        self.ends(0, "LONG RUN HOLDS: rllm against vllm service=up")
        self.assertFalse((self.dir / "out-edits").exists())
        first = {p.name: p.read_bytes() for p in (self.dir / "out").iterdir()}
        (self.stub / "docker.log").unlink()
        self.fresh()
        self.ends(0, "LONG RUN HOLDS: rllm against vllm service=up", "--edits")
        asked = self.calls("long_ask.py ")
        self.assertGreater(len(asked), 8)
        for line in asked:
            self.assertRegex(line, rf"-v {self.dir}/out-edits:/out .*long_ask\.py \w+ /q/set-edits ")
        self.assertEqual({p.name: p.read_bytes() for p in (self.dir / "out").iterdir()}, first)
        self.assertIn("| a table |", (self.dir / "out-edits/report-rllm-fp4b.md").read_text())
        self.as_before()
        # A run of either set says what a restart of the machine cut in the other, and clears it when the service is back.
        note = self.dir / "out-edits/down.77"
        note.write_text("id-1 image policy=unless-stopped\n")
        (self.stub / "service").unlink()
        code, said = self.run_it()
        self.assertEqual(code, 2)
        self.assertRegex(said, r"the machine restarted in the middle of a run: .*/out-edits/down.77 says what ran")
        (self.stub / "service").write_text("id-1\n")
        self.assertEqual(self.run_it("--check")[0], 0)
        self.assertFalse(note.exists())
        (self.dir / "set-edits/index.json").unlink()
        self.assertRegex(self.run_it("--edits", "--check")[1], r"no .*/set-edits/index\.json")

    def test_check_touches_nothing(self):
        code, said = self.run_it("--check")
        self.assertEqual((code, said.splitlines()[-1]), (0, "CHECK_OK"), said)
        self.assertEqual((self.switched(), self.calls("run -d")), ([], []))

    def test_what_is_not_there_or_wrong_stops_before_anything(self):
        cases = [(("--each", "x"), {}), (("--from", "x"), {}), (("--from", "11"), {}), (("--only", "big"), {}), (("--hours", "-1"), {}), (("--more",), {}), (("--ways", "greedy"), {}), ((), dict(LABELS=f"{COMMIT} 1")), ((), dict(LABELS="other 0")), ((), dict(RLLM_LONG_KV="fp5")), ((), dict(RLLM_CKPT="/nowhere")),
                 # Answers of another build or other flags.
                 ((), dict(OTHER="vllm-nvfp4")), ((), dict(OTHER="rllm-fp4b"))]
        for args, env in cases:
            code, said = self.run_it(*args, **env)
            self.assertEqual(code, 2, (args, env, said))
            self.assertIn("STOPPED before anything was touched", said)
        self.assertIn("was begun with another note", said)
        (self.stub / "service").unlink()
        (self.dir / "out/down.77").write_text("id-1 image policy=unless-stopped\n")
        code, said = self.run_it()
        self.assertEqual(code, 2)
        self.assertRegex(said, r"the machine restarted in the middle of a run: .*/down.77 says what ran, and bash .*/switch start starts it")
        self.assertEqual(self.switched(), [])

    def test_a_verdict_that_does_not_hold_is_no_success(self):
        for says in ("WORSE: x", "OPEN: y", "ERROR: no verdict", "REFUSED: z"):
            self.ends(1, f"LONG RUN {says} service=up", SAYS=says)
            self.as_before()

    def test_a_server_that_does_not_start_or_fails_its_trial_ends_it_before_the_long_part(self):
        for name, arm in (("kv-long-rllm", "rllm-fp4b"), ("kv-long-vllm", "vllm-nvfp4")):
            self.ends(1, f"LONG RUN INCOMPLETE: {arm} does not get ready service=up", NO_SERVER=name)
            self.as_before()
        # rllm did well above; its trial is not made again.
        self.assertEqual(len([x for x in self.calls("long_ask.py trial") if "--url" in x]), 1)
        (self.stub / "trial.vllm-nvfp4").write_text("1\n4\n")
        self.ends(1, "LONG RUN INCOMPLETE: the trial of vllm-nvfp4 failed service=up")
        self.ends(1, "LONG RUN INCOMPLETE: vllm-nvfp4 does not find a context again: every question would read it service=up")
        self.assertEqual(self.calls("long_ask.py run"), [])
        self.ends(1, "LONG RUN INCOMPLETE: not one context fits in the hours that are left service=up", FIT="0")
        self.assertEqual(self.calls("long_ask.py run"), [])
        self.as_before()
        self.run_it("--allow-rereads")
        self.assertTrue(all("--allow-rereads" in x for x in self.calls("long_ask.py run")))

    def test_a_lost_question_costs_no_night_and_the_same_command_repairs_it(self):
        (self.stub / "vllm-nvfp4").write_text("1\n")
        self.ends(1, "LONG RUN INCOMPLETE: vllm-nvfp4 has requests without an answer: the same command asks them again service=up")
        # rllm was asked all the same.
        self.assertEqual(len(self.calls("long_ask.py run")), 2)
        self.ends(0, "LONG RUN HOLDS: rllm against vllm service=up")
        self.assertEqual([x.split("/out/")[1].split(".")[0] for x in self.calls("long_ask.py run")], ["vllm-nvfp4", "rllm-fp4b", "vllm-nvfp4"])
        self.as_before()

    def test_hours_that_are_up_with_something_lost(self):
        (self.stub / "vllm-nvfp4").write_text("6\n0\n")
        self.assertEqual(self.run_it()[0], 1)
        self.assertEqual(self.run_it()[0], 0)
        runs = self.calls("--arm vllm")
        # Repaired, and asked for no context more; another number of hours asks for more.
        self.assertIn("--begun", [x for x in runs if "long_ask.py run" in x][-1])
        self.run_it("--hours", "9")
        self.assertNotIn("--begun", [x for x in self.calls("--arm vllm") if "long_ask.py run" in x][-1])

    def test_hours_that_are_up_are_no_failure(self):
        (self.stub / "vllm-nvfp4").write_text("5\n")
        self.ends(0, "LONG RUN HOLDS: rllm against vllm service=up")

    def test_a_server_that_is_gone_is_started_once_more_and_then_left(self):
        (self.stub / "vllm-nvfp4").write_text("3\n0\n")
        self.ends(0, "LONG RUN HOLDS: rllm against vllm service=up")
        self.assertEqual(len(self.calls("--name kv-long-vllm")), 2)
        for name in ("done.rllm-fp4b", "docker.log"):
            (self.stub / name).unlink()
        (self.stub / "rllm-fp4b").write_text("3\n3\n")
        self.ends(1, "LONG RUN INCOMPLETE: rllm-fp4b has requests without an answer: the same command asks them again service=up")
        self.as_before()
        self.ends(0, "LONG RUN HOLDS: rllm against vllm service=up")
        # With everything answered the service is not stopped at all.
        before = self.switched()
        self.ends(0, "LONG RUN HOLDS: rllm against vllm service=up")
        self.assertEqual(self.switched(), before)

    def test_the_service_comes_back_without_the_switch_and_with_the_policy_it_had(self):
        self.ends(0, "LONG RUN HOLDS: rllm against vllm service=up", START_FAILS="1")
        self.as_before()
        (self.stub / "policy").write_text("on-failure:5\n")
        self.ends(0, "LONG RUN HOLDS: rllm against vllm service=up", "--each", "11", START_FAILS="1")
        self.as_before("on-failure:5")

    def test_the_switch_that_comes_with_it(self):
        self.ends(0, "LONG RUN HOLDS: rllm against vllm service=up", RLLM_SERVICE_SWITCH="")
        self.assertEqual(self.calls("update --restart"), ["update --restart=no tiny-rllm", "update --restart=unless-stopped tiny-rllm"])
        self.assertEqual((len(self.calls("stop -t 90 tiny-rllm")), len(self.calls("start tiny-rllm"))), (1, 1))
        self.as_before()

    def fresh(self):
        for p in self.stub.glob("done.*"):
            p.unlink()

    def test_another_container_on_the_port_and_none_are_failures(self):
        said = self.ends(1, "LONG RUN HOLDS: rllm against vllm service=OTHER", COMES="id-2")
        self.assertIn("not served by the container of before (id-1 image) but by id-2 image", said)
        self.fresh()
        (self.stub / "service").write_text("id-1\n")
        self.ends(1, "LONG RUN HOLDS: rllm against vllm service=DOWN", START_FAILS="1", NO_START="1")

    def test_a_note_that_cannot_be_written_stops_it_before_the_service_stops(self):
        # `cat` sees another text than the one that was written, as on a full disk.
        (self.root / "bin/cat").write_text('#!/usr/bin/env bash\ncase $1 in */down.*) exit 0 ;; esac\nexec /bin/cat "$@"\n')
        (self.root / "bin/cat").chmod(0o755)
        code, said = self.run_it()
        self.assertEqual(code, 2, said)
        self.assertRegex(said.splitlines()[-1], r"^LONG RUN INCOMPLETE: nothing was touched, for .*/out cannot be written to service=up$")
        self.assertEqual(self.switched(), [])
        self.as_before()

    def begin(self, there, **env):
        """A run of its own process group; it returns when there() is true."""
        command, env = self.command(**env)
        with (self.root / "log").open("w") as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=log, start_new_session=True)
        for _ in range(400):
            if there():
                return process
            time.sleep(.05)
        self.fail((self.root / "log").read_text())

    def test_kill_while_the_service_is_still_stopping(self):
        process = self.begin(lambda: self.switched() == ["stop"], SLOW_SWITCH="2")
        os.kill(process.pid, signal.SIGKILL)
        process.wait(timeout=30)
        # The stop still waits for the requests of the service, which looks well; it stops it only after that.
        time.sleep(1)
        self.assertEqual((self.switched(), (self.stub / "service").exists(), len(list((self.dir / "out").glob("down.*")))), (["stop"], True, 1))
        for _ in range(200):
            if "start" in self.switched() and not list((self.dir / "out").glob("down.*")):
                break
            time.sleep(.05)
        self.assertEqual(self.switched(), ["stop", "start"])
        self.as_before()

    def test_a_service_that_was_not_stopped_is_seen_even_when_health_is_late(self):
        # The first question after the stop gets no answer.
        (self.root / "bin/curl").write_text(OTHERS["curl"].replace("if [[ -e", 'if [[ ! -e $STUB/late ]]; then touch "$STUB/late"; echo -n 000; exit 28; fi\nif [[ -e', 1))
        self.ends(1, "LONG RUN INCOMPLETE: the service was not stopped service=up", STOP_FAILS="1")
        self.assertTrue((self.stub / "late").exists())
        self.assertEqual(self.calls("run -d"), [])
        self.as_before()

    def test_a_signal_to_the_whole_group_does_not_cut_the_stop_of_the_service(self):
        for how in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            for name in ("switch.log", "stops"):
                (self.stub / name).unlink(missing_ok=True)
            process = self.begin(lambda: self.switched() == ["stop"], SLOW_SWITCH="1")
            os.killpg(process.pid, how)
            process.wait(timeout=60)
            said = (self.root / "log").read_text()
            # It was stopped to the end, and only then started again.
            self.assertTrue((self.stub / "stops").exists(), how)
            self.assertEqual((process.returncode, said.splitlines()[-1], self.switched()), (1, "LONG RUN INCOMPLETE: it ended before the report service=up", ["stop", "start"]), said)
            self.as_before()

    def test_a_signal_while_a_server_is_created_keeps_the_last_line(self):
        process = self.begin(lambda: self.calls("run -d"), SLOW_START="1")
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=60)
        said = (self.root / "log").read_text()
        self.assertEqual((process.returncode, said.splitlines()[-1]), (1, "LONG RUN INCOMPLETE: it ended before the report service=up"), said)
        self.as_before()

    def test_a_signal_while_a_server_stops_keeps_the_last_line(self):
        process = self.begin((self.stub / "stopping").exists, SLOW_STOP="5")
        os.kill(process.pid, signal.SIGTERM)
        process.wait(timeout=60)
        said = (self.root / "log").read_text()
        self.assertEqual((process.returncode, said.splitlines()[-1]), (1, "LONG RUN INCOMPLETE: it ended before the report service=up"), said)
        self.as_before()

    def start(self, seconds):
        """A run whose client takes so long; it returns when the client runs."""
        command, env = self.command(SLOW=str(seconds))
        with (self.root / "log").open("w") as log:
            process = subprocess.Popen(command, env=env, stdout=log, stderr=log, start_new_session=True)
        for _ in range(400):
            if self.calls("long_ask.py run"):
                break
            time.sleep(.05)
        self.assertFalse((self.stub / "service").exists())
        return process

    def test_a_signal_to_the_script_alone_brings_the_service_back_within_seconds(self):
        for how in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            process, at = self.start(25), time.monotonic()
            os.kill(process.pid, how)
            process.wait(timeout=60)
            self.assertLess(time.monotonic() - at, 5, how)
            said = (self.root / "log").read_text()
            self.assertEqual((process.returncode, said.splitlines()[-1]), (1, "LONG RUN INCOMPLETE: it ended before the report service=up"), said)
            self.as_before()
            (self.stub / "docker.log").unlink()

    def test_even_kill_brings_the_service_back_and_nobody_starts_before(self):
        process = self.start(25)
        (self.root / "bin/curl").write_text(OTHERS["curl"].replace("if [[", "/bin/sleep 0.3\nif [[", 1))
        os.kill(process.pid, signal.SIGKILL)
        process.wait(timeout=30)
        code, said = self.run_it("--check")
        self.assertEqual(code, 2, said)
        for _ in range(200):
            if (self.stub / "service").exists() and not list((self.dir / "out").glob("down.*")):
                break
            time.sleep(.05)
        self.as_before()

    def test_one_run_at_a_time_on_the_machine(self):
        other = self.root / "q2"
        subprocess.run(["cp", "-r", str(self.dir), str(other)], check=True)
        process = self.start(2)
        (self.stub / "service").write_text("id-1\n")
        code, said = self.run_it(folder=other)
        (self.stub / "service").unlink()
        self.assertEqual(code, 2, said)
        self.assertIn("regress.lock is held", said)
        process.wait(timeout=60)
        self.as_before()


if __name__ == "__main__":
    unittest.main()
