"""Run the benchmark against small fake renderers."""
import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BENCH = Path(__file__).with_name("bench.py")
# Writes {beauty} into the Beauty image, where the text may depend on the environment.
FAKE = """#!{python}
import os, sys
from pathlib import Path
args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
out, frame = Path(args["--out"]), int(args["--frame"])
threads = os.environ["RAYON_NUM_THREADS"]
if {skip}: sys.exit("no image")
(out / f"beauty_{{frame:04d}}.png").write_text({beauty})
(out / f"clay_{{frame:04d}}.png").write_text("clay")
Path(args["--qa-json"]).write_text("qa")
print("Rendered scene in 12.5 ms | pass=true")
"""


class BenchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def fake(self, name, beauty="'same'", skip="False"):
        path = self.dir / name
        path.write_text(FAKE.format(python=sys.executable, beauty=beauty, skip=skip))
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def bench(self, *args):
        command = [sys.executable, BENCH, "--runs", 2, "--threads", 1, 2, *args]
        return subprocess.run([str(a) for a in command], capture_output=True, text=True)

    def test_identical_builds_pass_and_report_both(self):
        report = self.dir / "new" / "report.json"
        done = self.bench("--binary", self.fake("a"), "--baseline", self.fake("b"),
                          "--json", report)
        self.assertEqual(done.returncode, 0, done.stderr)
        data = json.loads(report.read_text())
        self.assertTrue(data["identical"])
        self.assertEqual(len(data["results"]), 8)
        self.assertEqual({row["build"] for row in data["results"]}, {"baseline", "current"})
        self.assertTrue(all(row["median_ms"] == 12.5 for row in data["results"]))
        if sys.platform != "win32":
            # Clock ticks of 10 ms would make every median of two runs a multiple of 5 ms.
            self.assertTrue(any(row["median_cpu_ms"] % 5 for row in data["results"]))

    def test_output_that_depends_on_the_thread_count_fails(self):
        done = self.bench("--binary", self.fake("a", beauty="threads"))
        self.assertEqual(done.returncode, 1)
        self.assertIn("MISMATCH sunset_pole_clouds beauty_0000.png", done.stderr)
        self.assertIn("identical output: false", done.stdout)

    def test_a_build_that_differs_from_the_baseline_fails(self):
        done = self.bench("--binary", self.fake("a"), "--baseline", self.fake("b", "'old'"))
        self.assertEqual(done.returncode, 1)
        self.assertIn("MISMATCH", done.stderr)

    def test_failed_renders_and_invalid_paths_are_reported(self):
        done = self.bench("--binary", self.fake("a", skip="threads == '2'"))
        self.assertEqual(done.returncode, 1)
        self.assertIn("no image", done.stderr)
        self.assertEqual(self.bench("--binary", self.dir / "missing").returncode, 2)

        # Reject a directory before running the renderer, even one that would fail.
        done = self.bench("--binary", self.fake("b", skip="True"), "--json", self.dir)
        self.assertEqual(done.returncode, 2)
        self.assertIn("--json", done.stderr)
        self.assertNotIn("no image", done.stderr)

        # A file where a parent directory should be prevents saving the report.
        parent = self.dir / "file"
        parent.write_text("keep")
        done = self.bench("--binary", self.fake("c"), "--json", parent / "report.json")
        self.assertEqual(done.returncode, 1)
        self.assertIn("JSON report", done.stderr)
        self.assertNotIn("Traceback", done.stderr)
        self.assertNotIn("identical output:", done.stdout)
        self.assertEqual(parent.read_text(), "keep")


if __name__ == "__main__":
    unittest.main()
