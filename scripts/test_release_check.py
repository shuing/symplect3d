"""Run the release check against small fake builds. Nothing is rendered."""
import getpass
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("release_check.py")
VERSION = next(line.split('"')[1] for line in
               (SCRIPT.parent.parent / "Cargo.toml").read_text().splitlines()
               if line.startswith("version = "))
# Behaves like the CLI as far as the checks look. FAULT selects one thing to get wrong.
FAKE = """#!{python}
import os, sys
from pathlib import Path
FAULT, VERSION = {fault!r}, {version!r}
command, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ("help", [])
args = dict(zip(rest[::2], rest[1::2]))

def stop(code, message="bad input"):
    print("symplect3d: " + message, file=sys.stderr)
    sys.exit(code)

if command in ("--help", "-h", "help") or "--help" in rest or "-h" in rest:
    print("USAGE\\nEXIT CODES:")
elif command in ("--version", "-V"):
    print("symplect3d " + VERSION)
elif command == "list-scenes":
    print("sunset_pole_clouds\\nsnow_shore_macro")
elif command == "render":
    scene = args.get("--scene", "sunset_pole_clouds")
    valid = scene != "bad" and args.get("--width") != "0" and len(rest) % 2 == 0
    valid = valid and args.get("--pass") != "bad" and "--unknown" not in args
    valid = valid and args.get("--frame") != "900"
    if not valid:
        stop(0 if FAULT == "accepts_invalid" else 2)
    if FAULT == "slow":
        sum(range(5_000_000))
    frame, frames = int(args.get("--frame", 0)), int(args.get("--frames", 1))
    out = Path(args.get("--out", "out"))
    try:
        out.mkdir(parents=True, exist_ok=True)
        for number in range(frame, frame + frames):
            clay = 240 <= number < 390 or 630 <= number < 750
            if FAULT == "late_cut":
                clay = 241 <= number < 390 or 630 <= number < 750
            names = ["beauty", "clay"]
            if args.get("--pass") == "timeline":
                names = ["timeline"]
            for name in names:
                shown = ("clay" if clay else "beauty") if name == "timeline" else name
                text = scene + shown + str(number)
                if FAULT == "threads" and shown == "beauty":
                    text += os.environ.get("RAYON_NUM_THREADS", "")
                if FAULT == "new_pixels" and shown == "beauty":
                    text += "new"
                (out / f"{{name}}_{{number:04d}}.png").write_text(text)
            if "--qa-json" in args:
                report = Path(args["--qa-json"])
                if frames > 1:
                    report = report.with_name(f"qa_{{number:04d}}.json")
                report.write_text('{{"pass": true, "geometry_parity_mismatch_px": %d, '
                                  '"clay_max_chroma_diff": 0, "clay_non_neutral_px": 0, '
                                  '"geometry_hash": "00"}}' % (FAULT == "parity"))
    except OSError as error:
        if FAULT != "claims_success":
            stop(1, str(error))
    print("Rendered scene in 12.5 ms | pass=true")
elif command == "audio":
    if args.get("--duration") in ("0", "NaN"):
        stop(2)
    out = Path(args["--out"])
    text = args.get("--scene", "") + args["--duration"]
    if FAULT == "audio":
        text += str(os.getpid())
    try:
        out.write_text(text)
    except OSError as error:
        # An error that names private places, to check that the record hides them.
        stop(1, f"{{error}} {home} /home/somebody/x {user} {host}")
    if FAULT == "audio_error":
        stop(1, f"{{Path(__file__).resolve()}} {home}/secret /home/somebody/x {user} {host}")
    print("Synthesized")
else:
    stop(2)
"""
CARGO = """#!{python}
print("symplect3d v0.0.0 (/somewhere)\\nrayon v1.12.0\\n{extra}")
"""


@unittest.skipIf(os.name == "nt", "the fake builds are scripts with a shebang line")
class ReleaseCheckTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        (self.dir / "tools").mkdir()
        self.cargo("")

    def script(self, path, text):
        path.write_text(text)
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def cargo(self, extra):
        self.script(self.dir / "tools" / "cargo",
                    CARGO.format(python=sys.executable, extra=extra))

    def fake(self, name="build", fault=""):
        text = FAKE.format(python=sys.executable, fault=fault, version=VERSION,
                           home=Path.home(), user=getpass.getuser(), host=socket.gethostname())
        return self.script(self.dir / name, text)

    def check(self, *args, binary=None, fault="", path=None):
        out = self.dir / "record"
        command = [sys.executable, SCRIPT, "--binary", binary or self.fake(fault=fault),
                   "--out", out, *args]
        path = path or f"{self.dir / 'tools'}{os.pathsep}{os.environ['PATH']}"
        env = {**os.environ, "PATH": str(path)}
        done = subprocess.run([str(a) for a in command], capture_output=True, text=True,
                              env=env)
        record = out / "record.json"
        data = json.loads(record.read_text()) if record.is_file() else None
        return done, data

    def verdicts(self, data):
        return {check["id"]: check["verdict"] for check in data["checks"]}

    def assert_only_fails(self, fault, failing):
        done, data = self.check(fault=fault)
        failed = [name for name, verdict in self.verdicts(data).items() if verdict == "fail"]
        self.assertEqual(failed, [failing], done.stdout + done.stderr)
        self.assertEqual(done.returncode, 1)
        self.assertFalse(data["required_passed"])

    def test_a_good_build_passes_and_skipped_checks_are_not_passes(self):
        done, data = self.check()
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        verdicts = self.verdicts(data)
        self.assertEqual(verdicts.pop("P02"), "not run")
        self.assertEqual(verdicts.pop("P03"), "not run")
        self.assertEqual(set(verdicts.values()), {"pass"}, verdicts)
        self.assertTrue(data["required_passed"])
        reasons = {c["id"]: c["measured"] for c in data["checks"]}
        self.assertIn("--full", reasons["P02"][0])
        self.assertIn("--baseline", reasons["P03"][0])
        self.assertTrue(all(c["expected"] and c["kind"] for c in data["checks"]))
        markdown = (self.dir / "record" / "record.md").read_text()
        self.assertIn("| P02 | budget | not run |", markdown)
        for key in ["checkout commit", "Cargo.lock SHA-256", "rustc", "CPU", "logical cores", "date"]:
            self.assertIn(key, data["environment"])

    def test_parity_mismatch_fails_only_the_pass_check(self):
        self.assert_only_fails("parity", "Q01")

    def test_a_late_cut_fails_only_the_pass_check(self):
        self.assert_only_fails("late_cut", "Q01")

    def test_output_that_depends_on_threads_fails_only_the_thread_check(self):
        # R04 has nothing to record then.
        done, data = self.check(fault="threads")
        verdicts = self.verdicts(data)
        self.assertEqual(verdicts["R02"], "fail", done.stdout)
        self.assertEqual(verdicts["R04"], "not run")
        self.assertEqual([n for n, v in verdicts.items() if v == "fail"], ["R02"])
        self.assertEqual(done.returncode, 1)

    def test_changing_audio_fails_only_the_audio_check(self):
        self.assert_only_fails("audio", "R05")

    def test_accepted_invalid_arguments_fail_only_that_check(self):
        self.assert_only_fails("accepts_invalid", "U02")

    def test_success_reported_for_a_failed_write_fails_only_that_check(self):
        self.assert_only_fails("claims_success", "U03/L01")

    def test_a_gpu_dependency_fails_only_the_dependency_check(self):
        self.cargo("wgpu v26.0.1")
        self.assert_only_fails("", "C01")

    def test_a_required_check_that_did_not_run_is_not_a_pass(self):
        (self.dir / "tools" / "cargo").unlink()
        done, data = self.check(path=self.dir / "tools")
        self.assertEqual(self.verdicts(data)["C01"], "not run", done.stdout)
        self.assertNotIn("fail", self.verdicts(data).values(), done.stderr)
        self.assertEqual(done.returncode, 1)
        self.assertFalse(data["required_passed"])

    def test_a_slower_build_fails_the_budget_without_failing_the_run(self):
        done, data = self.check("--baseline", self.fake("old"), binary=self.fake(fault="slow"))
        self.assertEqual(self.verdicts(data)["P03"], "fail", done.stdout)
        self.assertEqual(done.returncode, 0, done.stderr)
        measured = next(c for c in data["checks"] if c["id"] == "P03")["measured"]
        self.assertIn("CPU ratio", measured[0])

    def test_a_build_of_another_version_fails_the_usage_check(self):
        binary = self.fake()
        binary.write_text(binary.read_text().replace(repr(VERSION), "'9.9.9'"))
        done, data = self.check(binary=binary)
        self.assertEqual(self.verdicts(data)["U01"], "fail", done.stdout)

    @unittest.skipUnless(sys.platform in ("darwin", "linux"), "needs os.wait4")
    def test_full_measures_memory_and_keeps_a_budget_out_of_the_exit_code(self):
        done, data = self.check("--full")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.verdicts(data)["P02"], "pass")
        measured = next(c for c in data["checks"] if c["id"] == "P02")["measured"]
        # The fake is a Python process of some megabytes, far from 2 GB.
        used = int(measured[0].split()[1])
        self.assertTrue(1_000_000 < used < 500_000_000, used)

    def test_changed_output_is_recorded_and_does_not_fail(self):
        done, data = self.check("--baseline", self.fake("old"),
                                binary=self.fake(fault="new_pixels"))
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        measured = next(c for c in data["checks"] if c["id"] == "P03")["measured"]
        text = "\n".join(measured)
        # The verdict also depends on CPU time, which two equal fakes can miss under load.
        self.assertIn("CHANGED", text)
        self.assertIn("beauty_0000.png", text)
        self.assertIn("CHANGELOG", text)
        self.assertIn("median CPU", text)

    def test_a_baseline_that_cannot_render_fails_only_the_budget(self):
        broken = self.script(self.dir / "broken", "#!/bin/sh\nexit 1\n")
        done, data = self.check("--baseline", broken)
        self.assertEqual(self.verdicts(data)["P03"], "fail")
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_the_record_names_no_user_host_or_home(self):
        done, data = self.check(fault="audio_error")
        self.assertEqual(self.verdicts(data)["R05"], "fail")
        text = "".join((self.dir / "record" / name).read_text()
                       for name in ["record.json", "record.md"])
        for secret in [str(Path.home()), str(self.dir), "/home/somebody"]:
            self.assertNotIn(secret, text)
        for name in [getpass.getuser(), socket.gethostname()]:
            if len(name) >= 3:
                self.assertNotRegex(text, rf"(?i)(?<![A-Za-z0-9_]){name}(?![A-Za-z0-9_])")
        self.assertIn("$BINARY", text)
        self.assertIn("~/secret", text)

    def test_invalid_arguments_exit_2(self):
        done, data = self.check(binary=self.dir / "missing")
        self.assertEqual((done.returncode, data), (2, None))
        done, _ = self.check("--baseline", self.dir)
        self.assertEqual(done.returncode, 2)
        blocker = self.dir / "file"
        blocker.write_text("keep")
        done, _ = self.check("--out", blocker)
        self.assertEqual(done.returncode, 2)
        self.assertEqual(blocker.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
