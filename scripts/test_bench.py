"""Run the benchmark against small fake renderers."""
import csv
import getpass
import hashlib
import itertools
import json
import platform
import re
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

# Running this file by path puts the repository root on sys.path, not this directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench import Case, compare, perf_counts, quartiles, summarize  # noqa: E402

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
print("Rendered scene in {ms} ms | pass=true")
"""
# Prints the row of the chosen kernel, with the actual steps and thread count filled in.
KERNEL_BENCH = """#!{python}
import os, sys
rows, args = {rows}, sys.argv[1:]
if args == ["--list"]: sys.exit(print(*rows, sep="\\n"))
row = rows[args[1]] or sys.exit("the cloth tore")
steps = args[3] if args[2:3] == ["--steps"] else "50"
print(row.replace("STEPS", steps).replace("THREADS", os.environ["RAYON_NUM_THREADS"]))
"""
# Two lines of a real kernel_bench.
CLOTH = ('{"kernel":"cloth","unit":"vertex","updates":65536,"steps":STEPS,"threads":THREADS,'
         '"median_ms":28.8871,"min_ms":23.2354,"updates_per_second":2268696,'
         '"hash":"658285ea57d1f032"}')
SEA = ('{"kernel":"sea","unit":"texel","updates":278528,"steps":STEPS,"threads":THREADS,'
       '"median_ms":11.9681,"min_ms":11.8113,"updates_per_second":23272484,'
       '"hash":"97f82ff875063f66"}')
# Takes the arguments of shower_film and prints lines like it.
SHOWER_FILM = """#!{python}
import sys
from pathlib import Path
frames, width, height, samples, out = sys.argv[1:]
for name in ["beauty.png", "clay.png", "qa.json"]:
    (Path(out) / name).write_text(" ".join([name, frames, width, height, samples]))
for name, state in [("wet", "0123456789abcdef"), ("lotion", "{state}")]:
    print(f"{{name:8}} 72x144 cells  9.98 ms/frame (median, min 9.12)  state hash {{state}}")
print(f"render {{width}}x{{height}} at {{samples}} spp 41.3 ms")
"""


class BenchTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def script(self, path, template, **values):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(template.format(python=sys.executable, **values))
        path.chmod(path.stat().st_mode | stat.S_IXUSR)
        return path

    def fake(self, name, beauty="'same'", skip="False", ms=12.5):
        return self.script(self.dir / name, FAKE, beauty=beauty, skip=skip, ms=ms)

    def kernels(self, build, **rows):
        """A build with these kernels. Its renderer is never needed."""
        self.script(self.dir / build / "examples" / "kernel_bench", KERNEL_BENCH, rows=rows)
        return self.dir / build / "symplect3d"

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

        # The image of one build must not stand in for the missing image of the other.
        silent = self.fake("silent", beauty="sys.exit(print(' in 1 ms'))")
        done = self.bench("--baseline", self.fake("good"), "--binary", silent)
        self.assertEqual(done.returncode, 1)
        self.assertIn("beauty_0000.png", done.stderr)
        self.assertNotIn("identical output:", done.stdout)

        parent = self.dir / "file"
        parent.write_text("keep")
        for option, name in [("--json", "JSON"), ("--csv", "CSV")]:
            # Reject a directory before running the renderer, even one that would fail.
            done = self.bench("--binary", self.fake("b", skip="True"), option, self.dir)
            self.assertEqual(done.returncode, 2)
            self.assertIn(f"{option} requires a filename", done.stderr)
            self.assertNotIn("no image", done.stderr)

            # A file where a parent directory should be prevents saving the report.
            done = self.bench("--binary", self.fake("c"), option, parent / "report")
            self.assertEqual(done.returncode, 1)
            self.assertIn(f"could not write {name} report", done.stderr)
            self.assertNotIn("Traceback", done.stderr)
            self.assertNotIn("identical output:", done.stdout)
            self.assertEqual(parent.read_text(), "keep")

    def test_every_combination_of_frame_size_and_samples_is_run(self):
        keys = ["frame", "width", "height", "samples"]
        shown = f"' '.join(args['--' + key] for key in {keys})"
        report = self.dir / "report.json"
        done = self.bench("--binary", self.fake("a", beauty=shown), "--threads", 1,
                          "--scenes", "snow_shore_macro", "--frames", 0, 7,
                          "--sizes", "8x4", "4x8", "--samples", 1, 2, "--json", report)
        self.assertEqual(done.returncode, 0, done.stderr)
        data = json.loads(report.read_text())
        wanted = [(frame, *size, samples) for frame, size, samples in
                  itertools.product([0, 7], [(8, 4), (4, 8)], [1, 2])]
        self.assertEqual([tuple(row[key] for key in keys) for row in data["results"]], wanted)
        self.assertFalse(set(keys) & set(data))
        for frame, width, height, samples in wanted:
            label = f"snow_shore_macro/frame{frame}/{width}x{height}/{samples}spp"
            self.assertIn(label, done.stdout)
            image = f"{frame} {width} {height} {samples}".encode()
            self.assertEqual(data["sha256"][label][f"beauty_{frame:04d}.png"],
                             hashlib.sha256(image).hexdigest())

        for wrong in [["--sizes", "8"], ["--sizes", "0x4"], ["--frames", -1], ["--samples", 0]]:
            self.assertEqual(self.bench("--binary", self.fake("a"), *wrong).returncode, 2)

    def test_noise_compares_a_build_with_itself(self):
        report = self.dir / "report.json"
        done = self.bench("--baseline", self.fake("a", ms=20), "--binary", self.fake("b", ms=15),
                          "--scenes", "snow_shore_macro", "--threads", 1, "--noise",
                          "--json", report)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertRegex(done.stdout, r"current   against baseline:  "
                                      r"time -25\.00% \[-25\.00, -25\.00\]  CPU [+-]")
        self.assertRegex(done.stdout, r"same      against baseline:  time \+0\.00% ")
        data = json.loads(report.read_text())
        self.assertEqual([(row["build"], row["median_ms"]) for row in data["results"]],
                         [("baseline", 20), ("current", 15), ("same", 20)])
        self.assertEqual([(row["build"], row["ms"]["median"]) for row in data["differences"]],
                         [("current", -25), ("same", 0)])

    def test_kernels_are_recorded_run_by_run_without_private_names(self):
        report, table = self.dir / "report.json", self.dir / "new" / "runs.csv"
        done = self.bench("--kernels", "--steps", 4, "--json", report, "--csv", table,
                          "--baseline", self.kernels("old", cloth=CLOTH, sea=SEA),
                          "--binary", self.kernels("new", cloth=CLOTH, sea=SEA),
                          "--baseline-commit", "1234abc", "--commit", "5678def")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("identical output: true", done.stdout)
        data = json.loads(report.read_text())
        self.assertEqual([(row["kernel"], row["threads"], row["build"]) for row in data["results"]],
                         list(itertools.product(["cloth", "sea"], [1, 2], ["baseline", "current"])))
        cloth = data["results"][0]
        self.assertEqual([cloth[key] for key in ["median_ms", "min_ms", "steps", "unit"]],
                         [28.8871, 23.2354, 4, "vertex"])
        self.assertEqual(data["sha256"]["sea"], {"state": "97f82ff875063f66"})
        self.assertEqual(data["commits"], {"baseline": "1234abc", "current": "5678def"})
        self.assertEqual(set(data["environment"]),
                         {"machine", "cores", "arch", "os", "rustc", "load"})

        with table.open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 16)
        # The builds take turns, so their order changes with every run.
        self.assertEqual([(row["run"], row["build"], row["commit"]) for row in rows[:4]],
                         [("1", "baseline", "1234abc"), ("1", "current", "5678def"),
                          ("2", "current", "5678def"), ("2", "baseline", "1234abc")])
        self.assertEqual({(row["name"], row["ms"], row["steps"]) for row in rows},
                         {("cloth", "28.8871", "4"), ("sea", "11.9681", "4")})
        for saved in [report.read_text(), table.read_text()]:
            for path in [self.dir, Path.home()]:
                self.assertNotIn(str(path), saved)
            # Whole words, because the system of a computer named "Mac" can end in "Mach-O".
            for name in [platform.node(), getpass.getuser()]:
                self.assertNotRegex(saved, rf"\b{re.escape(name)}\b")

    def test_a_changed_kernel_result_fails(self):
        report = self.dir / "report.json"
        changed = SEA.replace("97f82ff875063f66", "97f82ff875063f67")
        done = self.bench("--kernels", "--json", report,
                          "--baseline", self.kernels("old", cloth=CLOTH, sea=SEA),
                          "--binary", self.kernels("new", cloth=CLOTH, sea=changed))
        self.assertEqual(done.returncode, 1)
        self.assertIn("MISMATCH sea state: current build, 1 threads, run 1", done.stderr)
        self.assertIn("RESULT CHANGED: sea (current)", done.stdout)
        self.assertNotIn("RESULT CHANGED: cloth", done.stdout)
        self.assertIn("identical output: false", done.stdout)
        self.assertFalse(json.loads(report.read_text())["identical"])

        by_threads = SEA.replace("97f82ff875063f66", "THREADS")
        done = self.bench("--kernels", "sea", "--binary", self.kernels("a", sea=by_threads))
        self.assertEqual(done.returncode, 1)
        self.assertIn("MISMATCH sea state: current build, 2 threads, run 1", done.stderr)

    def test_a_kernel_that_only_one_build_has_is_named(self):
        old, new = self.kernels("old", cloth=CLOTH), self.kernels("new", cloth=CLOTH, sea=SEA)
        report = self.dir / "report.json"
        for first, second, owner in [(old, new, "current"), (new, old, "baseline")]:
            done = self.bench("--kernels", "--baseline", first, "--binary", second,
                              "--threads", 1, "--noise", "--json", report)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertRegex(done.stdout, f"sea +only in {owner}\n")
            self.assertNotRegex(done.stdout, "cloth +only in")
            data = json.loads(report.read_text())
            self.assertEqual(data["only_in"], {"sea": owner})
            self.assertEqual({row["build"] for row in data["results"] if row["kernel"] == "sea"},
                             {"current"} if owner == "current" else {"baseline", "same"})
        done = self.bench("--kernels", "rain", "--baseline", old, "--binary", new)
        self.assertEqual(done.returncode, 2)
        self.assertIn("no build has the kernel rain", done.stderr)

    def test_broken_kernel_results_are_reported(self):
        broken = {"cut off": CLOTH[:-30], "empty": " ", "not an object": "[1, 2]",
                  "another kernel": SEA, "no hash": CLOTH.replace('"hash"', '"state"'),
                  "no number": CLOTH.replace("28.8871", '"fast"'), "failed": ""}
        for name, row in broken.items():
            with self.subTest(name):
                done = self.bench("--kernels", "--binary", self.kernels("a", cloth=row))
                self.assertEqual(done.returncode, 1)
                self.assertIn("the cloth tore" if name == "failed" else
                              "printed a broken result for cloth", done.stderr)
                self.assertNotIn("Traceback", done.stderr)
                self.assertNotIn("identical output", done.stdout)

    def test_examples_compare_images_and_states(self):
        def build(name, state, template=SHOWER_FILM):
            self.script(self.dir / name / "examples" / "shower_film", template, state=state)
            return self.dir / name / "symplect3d"

        report = self.dir / "report.json"
        old, new = build("old", "a" * 16), build("new", "b" * 16)
        done = self.bench("--examples", "shower_film", "--baseline", old, "--binary", old,
                          "--width", 8, "--height", 4, "--samples", 3, "--json", report)
        self.assertEqual(done.returncode, 0, done.stderr)
        data = json.loads(report.read_text())
        self.assertEqual({row["median_ms"] for row in data["results"]}, {41.3})
        self.assertEqual([data[key] for key in ["width", "height", "samples"]], [8, 4, 3])
        self.assertEqual(data["sha256"]["shower_film"], {
            **{name: hashlib.sha256(f"{name} 10 8 4 3".encode()).hexdigest()
               for name in ["beauty.png", "clay.png", "qa.json"]},
            "state": "0123456789abcdef " + "a" * 16})

        silent = build("silent", "", SHOWER_FILM.replace("state hash", "hash"))
        for first, second in [(old, new), (old, silent), (silent, old)]:
            done = self.bench("--examples", "shower_film", "--baseline", first, "--binary", second)
            self.assertEqual(done.returncode, 1)
            self.assertIn("MISMATCH shower_film state: current build", done.stderr)
            self.assertNotIn("beauty.png", done.stderr)
            self.assertIn("RESULT CHANGED: shower_film (current)", done.stdout)


class TableTest(unittest.TestCase):
    """The arithmetic of the tables, against values worked out by hand."""

    def test_rows_hold_medians_quartiles_means_and_minima(self):
        runs = [{"ms": ms, "cpu_ms": 2 * ms, "wall_ms": ms + 1, "min_ms": ms - 5, "cycles": 9 * ms,
                 "unit": "vertex", "updates": 600, "steps": 4} for ms in [100, 10, 40, 20, 30]]
        times = {"median_ms": 30, "min_ms": 10, "mean_ms": 40, "q1_ms": 20, "q3_ms": 40,
                 "median_cpu_ms": 60, "min_cpu_ms": 20, "mean_cpu_ms": 80, "q1_cpu_ms": 40,
                 "q3_cpu_ms": 80, "median_wall_ms": 31, "median_cycles": 270}
        scene = Case("scene", "snow_shore_macro", {"frame": 7}, "", {})
        self.assertEqual(summarize(scene, 4, "current", runs), {
            "scene": "snow_shore_macro", "frame": 7, "threads": 4, "build": "current", **times})
        # 600 vertices in 30 ms. The minimum is that of the steps, not of the medians.
        self.assertEqual(summarize(Case("kernel", "cloth", {}, "", {}), 4, "current", runs), {
            "kernel": "cloth", "threads": 4, "build": "current", **times, "min_ms": 5,
            "unit": "vertex", "updates": 600, "steps": 4, "updates_per_second": 20_000})
        self.assertEqual(quartiles([1, 2, 3, 4]), [1.75, 2.5, 3.25])
        self.assertEqual(quartiles([3]), [3, 3, 3])

    def test_changes_are_taken_run_by_run(self):
        runs, others = ([{"ms": ms} for ms in row] for row in [[10, 40, 90], [20, 30, 100]])
        # -50%, +33.3% and -10%, while the medians of the two rows differ by +33.3%.
        self.assertEqual(compare(runs, others), {"ms": {"median": -10, "q1": -30, "q3": 11.67}})

    def test_perf_output_counts_only_if_every_counter_worked(self):
        text = ("1820396408,,instructions:u,122398341,100.00,4.11,insn per cycle\n"
                "442411497,,cycles:u,122398341,100.00,3.614,GHz\n"
                "122.40,msec,task-clock,122398341,100.00,0.985,CPUs utilized\n")
        self.assertEqual(perf_counts(text), {"instructions": 1820396408, "cycles": 442411497,
                                             "cpu_ms": 122.4})
        self.assertEqual(perf_counts(text.replace("442411497", "<not supported>")), {})


if __name__ == "__main__":
    unittest.main()
