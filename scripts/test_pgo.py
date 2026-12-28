"""Run pgo.py with the builds and the measurements replaced by fakes."""
import contextlib
import io
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pgo  # noqa: E402

VERSION = "rustc 1.0.0\nhost: test-host\nLLVM version: 1.0.0\n"


class PgoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()
        self.out = self.dir / "pgo"
        self.result = self.out / "symplect3d"
        self.profile = self.out / "symplect3d.profdata"
        self.cpu = (0.0, 0.0)
        self.fail = False

    def build(self, host, directory, *flags):
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "symplect3d").write_text("optimized" if flags else "plain")
        return directory / "symplect3d"

    def output_of(self, *command, **env):
        if "merge" in command:
            Path(command[3]).write_text("profile")
        return VERSION

    def compare(self, plain, optimized, runs, work):
        if self.fail:
            raise pgo.Failed("the output differs")
        return [{"scene": "scene", "threads": 1, "median_cpu_ms": ms} for ms in self.cpu]

    def pgo(self):
        argv = ["pgo.py", "--out", str(self.out), "--llvm-profdata", "profdata"]
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(sys, "argv", argv), \
                mock.patch.multiple(pgo, build=self.build, output_of=self.output_of,
                                    compare=self.compare), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = pgo.main()
        return code, out.getvalue(), err.getvalue()

    def test_no_cpu_time_is_not_compared(self):
        for self.cpu in [(0.0, 0.0), (0.0, 5.0), (5.0, 0.0), (-1.0, 5.0)]:
            code, out, err = self.pgo()
            self.assertEqual((code, err), (0, ""), self.cpu)
            self.assertIn("CPU time not measured", out)
        self.assertEqual(self.result.read_text(), "optimized")
        self.assertEqual(self.profile.read_text(), "profile")

    def test_cpu_time_is_compared(self):
        self.cpu = (200.0, 190.0)
        code, out, _ = self.pgo()
        self.assertEqual(code, 0)
        self.assertIn("CPU time -5.0%", out)

    def test_a_failed_run_keeps_the_earlier_result(self):
        self.out.mkdir()
        self.result.write_text("earlier")
        self.fail = True
        code, _, err = self.pgo()
        self.assertEqual(code, 1)
        self.assertEqual(self.result.read_text(), "earlier")
        self.assertIn("earlier run", err)

    @unittest.skipIf(sys.platform == "win32", "making a symbolic link needs a privilege")
    def test_links_are_not_written_through(self):
        other = self.dir / "other"
        other.write_text("untouched")
        directory = self.dir / "directory"
        directory.mkdir()
        self.out.mkdir()
        for link, target in [(self.result, other), (self.profile, other),
                             (self.out / "plain", directory),
                             (self.out / "instrumented", directory)]:
            shutil.rmtree(link, ignore_errors=True)  # A directory of an earlier case
            link.symlink_to(target)
            code, _, err = self.pgo()
            self.assertEqual(code, 1, link)
            self.assertIn("symbolic link", err)
            self.assertTrue(link.is_symlink())
            link.unlink()
        self.assertEqual(other.read_text(), "untouched")
        self.assertEqual(list(directory.iterdir()), [])

    @unittest.skipIf(sys.platform == "win32", "making a symbolic link needs a privilege")
    def test_the_output_directory_must_not_be_a_link(self):
        directory = self.dir / "directory"
        directory.mkdir()
        self.out.symlink_to(directory)
        code, _, err = self.pgo()
        self.assertEqual(code, 1)
        self.assertIn("symbolic link", err)
        self.assertEqual(list(directory.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
