"""Run farm.py with a small fake renderer. No network and no build."""
import contextlib
import copy
import functools
import hashlib
import io
import itertools
import json
import math
import os
import random
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import tracemalloc
import types
import unittest
import zlib
from pathlib import Path
from unittest import mock

SCRIPTS = str(Path(__file__).resolve().parent)
sys.path.insert(0, SCRIPTS)
import farm  # noqa: E402

# Draws each pixel from its place in the whole frame, as the renderer does. The scene selects
# what goes wrong with a job. The reference region is narrower than a frame and always works.
FAKE = r'''
import os, struct, sys, time, zlib
VERSION, SHIFT = "fake 1.0", 0
if sys.argv[1:] == ["--version"]:
    print(VERSION)
    sys.exit()
args = dict(zip(sys.argv[2::2], sys.argv[3::2]))
scene, frame, out = args["--scene"], int(args["--frame"]), args["--out"]
full = [int(args["--width"]), int(args["--height"])]
region = [int(n) for n in args["--region"].split(",")] if "--region" in args else [0, 0, *full]
left, top, width, height = region
here, name = os.path.dirname(__file__), f"started-{frame}-{top}"

def started():
    return [entry for entry in os.listdir(here) if entry.startswith("started-")]

def until(condition):
    end = time.monotonic() + 20
    while not condition() and time.monotonic() < end:
        time.sleep(0.005)

if width == full[0]:
    first = name not in started()
    open(os.path.join(here, name), "w").close()
    if scene == "wait":
        until(lambda: os.path.exists(os.path.join(here, "go")))
    if scene == "meet":  # The first job ends only when somebody renders another one.
        until(lambda: len(started()) > 1)
    if (scene == "broken" or scene == "bad2" and frame == 2 or scene == "odd" and frame % 2
            or scene == "flaky" and first):
        sys.exit(f"cannot write {out}")
report = [frame, region]
for kind in ("beauty", "clay"):
    rows = []
    for y in range(top, top + height):
        row = bytes((x * (7 + c) + y * 13 + frame * 31 + len(kind) + SHIFT) % 256
                    for x in range(left, left + width) for c in range(3))
        rows.append(b"\1" + row[:3] + bytes((a - b) % 256 for a, b in zip(row[3:], row)))
    report.append(zlib.crc32(b"".join(rows)))
    png = b"\x89PNG\r\n\x1a\n"
    for name, body in [(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)),
                       (b"IDAT", zlib.compress(b"".join(rows))), (b"IEND", b"")]:
        png += struct.pack(">I", len(body)) + name + body
        png += struct.pack(">I", zlib.crc32(name + body))
    with open(os.path.join(out, f"{kind}_{frame:04d}.png"), "wb") as file:
        file.write(png)
with open(args["--qa-json"], "w") as file:
    print(report, file=file)
'''


def fake_command(path):
    return [sys.executable, "-I", "-S", path]


# The fake renderer is not a program, so other processes need the same small change, too.
LAUNCH = f"""
import os, signal, sys
sys.path.insert(0, {SCRIPTS!r})
import farm
farm.renderer_command = lambda path: [sys.executable, "-I", "-S", path]
exec(os.environ.get("FARM_TEST", ""))
sys.exit(farm.main(sys.argv[1:]))
"""
# Ends the process like a power cut before or after one of the renames.
CRASH = """
left, rename = int(os.environ["CRASH_AT"]), farm.replace
def crash():
    global left
    left -= 1
    if left == 0:
        os._exit(9)
def replace(*names):
    crash()
    rename(*names)
    crash()
farm.replace = replace
"""


def remembered(method):
    """The same answer without another process, if the program and its arguments are the same."""
    known = {}

    def ask(renderer, *args):
        key = Path(renderer.binary).read_text(), json.dumps(args)
        if key not in known:
            known[key] = method(renderer, *args)
        return known[key]
    return ask


VERSION, HASHES = remembered(farm.Renderer.version), remembered(farm.Renderer.hashes)


@functools.cache
def single(frame):
    """The files of a frame of 24x11 pixels that one process renders as a whole."""
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder, "renderer.py")
        script.write_text(FAKE)
        out = Path(folder, "out")
        out.mkdir()
        subprocess.run([*fake_command(script), "render", "--scene", "plain", "--width", "24",
                        "--height", "11", "--frame", str(frame), "--out", out,
                        "--qa-json", out / "qa.json"], check=True)
        return {path.name: path.read_bytes() for path in out.iterdir()}


def png(*chunks):
    return farm.PNG_SIGNATURE + b"".join(farm.png_chunk(kind, body) for kind, body in chunks)


def encode(width, rows, filters):
    """A PNG whose rows use the given filters, straight from the PNG specification."""
    packed, above = b"", bytes(3 * width)
    for row, kind in zip(rows, filters):
        packed += bytes([kind]) + bytes(
            (value - predict(kind, row, above, i)) % 256 for i, value in enumerate(row))
        above = row
    return png((b"IHDR", farm.png_header(width, len(rows))), (b"IDAT", zlib.compress(packed)),
               (b"IEND", b""))


def predict(kind, row, above, i):
    left, up, corner = (row[i - 3], above[i], above[i - 3]) if i >= 3 else (0, above[i], 0)
    if kind == 4:
        p = left + up - corner
        return min((left, up, corner), key=lambda value: abs(p - value))
    return [0, left, up, (left + up) // 2][kind]


def decode(data):
    """The pixels of a PNG as a list of rows. Shares no code with farm.py."""
    at, packed = 8, b""
    while at < len(data):
        size, kind = struct.unpack_from(">I4s", data, at)
        body = data[at + 8:at + 8 + size]
        if kind == b"IHDR":
            width, height = struct.unpack_from(">II", body)
        elif kind == b"IDAT":
            packed += body
        at += 12 + size
    raw, stride = zlib.decompress(packed), 1 + 3 * width
    rows, above = [], bytes(3 * width)
    for y in range(height):
        kind, *line = raw[y * stride:(y + 1) * stride]
        for i, value in enumerate(line):
            line[i] = (value + predict(kind, line, above, i)) % 256
        above = bytes(line)
        rows.append(above)
    return rows


class Untyped:
    """An entry of a listing without a type, as some network file systems give it. A real one
    then asks for the type in C, where no test can make that fail."""

    def __init__(self, path):
        self.path, self.name = path, os.path.basename(path)

    def has(self, kind, follow_symlinks):
        try:
            return kind((os.stat if follow_symlinks else os.lstat)(self.path).st_mode)
        except FileNotFoundError:
            return False

    def is_dir(self, *, follow_symlinks=True):
        return self.has(stat.S_ISDIR, follow_symlinks)

    def is_file(self, *, follow_symlinks=True):
        return self.has(stat.S_ISREG, follow_symlinks)


@contextlib.contextmanager
def silent_about(ending, failures=math.inf, gone=(), error=OSError(5, "Input/output error")):
    """List the marks without types, and let the first requests for names with this ending fail.
    The first listing has the names in `gone`, too."""
    scandir, lstat, gone = os.scandir, os.lstat, list(gone)

    def listing(path):
        if os.path.basename(str(path)) != "marks":
            return scandir(path)
        names = os.listdir(path) + gone
        gone.clear()
        return contextlib.nullcontext([Untyped(os.path.join(path, name)) for name in names])

    def asked(path, **options):
        nonlocal failures
        if str(path).endswith(ending) and failures:
            failures -= 1
            raise error
        return lstat(path, **options)

    with mock.patch.object(os, "scandir", listing), mock.patch.object(os, "lstat", asked):
        yield


class FarmTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(temporary.cleanup)
        self.dir = Path(temporary.name)
        self.share = self.dir / "share"
        self.share.mkdir()
        self.manifest = self.dir / "manifest.json"
        self.binary = self.fake("first")
        self.addCleanup(os.umask, os.umask(0o22))
        for patch in (mock.patch.object(farm, "renderer_command", fake_command),
                      mock.patch.object(farm.Renderer, "version", VERSION),
                      mock.patch.object(farm.Renderer, "hashes", HASHES),
                      mock.patch.object(farm, "RETRIES", (0.01,)),
                      mock.patch.object(signal, "signal")):
            patch.start()
            self.addCleanup(patch.stop)

    def fake(self, name, old="", new=""):
        folder = self.dir / name
        folder.mkdir()
        path = folder / "renderer.py"
        path.write_text(FAKE.replace(old, new))
        return path

    def farm(self, *args):
        """Run a command in this process. Returns the exit code and everything it printed."""
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            try:
                code = farm.main([str(arg) for arg in args])
            except SystemExit as exit:
                code = exit.code
        return code, printed.getvalue()

    def plan(self, *args, out=None):
        code, printed = self.farm("plan", "--binary", self.binary, "--out", out or self.manifest,
                                  "--width", 24, "--height", 11, *args)
        self.assertEqual(code, 0, printed)

    def queue(self, command, *args):
        return self.farm(command, self.manifest, "--folder", self.share, *args)

    def work(self, *args, binary=None):
        return self.queue("work", "--binary", binary or self.binary, "--beat", 0.1, *args)

    def start(self, test="", beat=0.1, **environment):
        """Start a worker in a process of its own."""
        command = [sys.executable, "-c", LAUNCH, "work", self.manifest, "--folder", self.share,
                   "--binary", self.binary, "--beat", beat]
        process = subprocess.Popen(
            [str(part) for part in command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env={**os.environ, "FARM_TEST": test, "TMPDIR": str(self.dir), **environment})
        self.addCleanup(process.stdout.close)
        self.addCleanup(farm.stop, process)
        return process

    def until(self, condition):
        end = time.monotonic() + 10
        while not condition():
            self.assertLess(time.monotonic(), end, "nothing happened")
            time.sleep(0.005)

    def folder(self):
        return farm.Folder(self.share, farm.Manifest.load(self.manifest))

    def worker(self, renderer=None, **options):
        folder = self.folder()
        return farm.Worker(folder.manifest, folder, renderer or farm.Renderer(self.binary),
                           **options)

    def rendered(self):
        """The paths of the files of a finished render of frame 0."""
        out = Path(tempfile.mkdtemp(dir=self.dir))
        for name, data in single(0).items():
            (out / name.replace("_0000", "")).write_bytes(data)
        return {path.name: path for path in out.iterdir()}

    def files(self, pattern):
        return sorted(path.name for path in self.share.glob(f"farm-*/{pattern}"))

    def status(self):
        code, printed = self.queue("status", "--json")
        self.assertEqual(code, 0, printed)
        return json.loads(printed)

    def assert_joined(self, frames, bands=1):
        """The joined frames have the pixels of a render that was not split."""
        out = Path(tempfile.mkdtemp(dir=self.dir))
        code, printed = self.queue("join", "--out", out)
        self.assertEqual(code, 0, printed)
        names = []
        for frame in frames:
            for name, data in single(frame).items():
                if name.endswith(".png"):
                    self.assertEqual(decode((out / name).read_bytes()), decode(data), name)
                elif bands > 1:
                    continue
                else:
                    name = f"qa_{frame:04d}.json"
                if bands == 1:
                    self.assertEqual((out / name).read_bytes(), data, name)
                names.append(name)
        self.assertEqual(sorted(path.name for path in out.iterdir()), sorted(names))

    def test_plan_writes_the_same_bytes_for_the_same_arguments(self):
        again = self.dir / "again.json"
        for path in (self.manifest, again):
            self.plan("--frame", 5, "--frames", 2, "--bands", 3, "--shutter", 180, out=path)
        self.assertEqual(self.manifest.read_bytes(), again.read_bytes())
        data = json.loads(self.manifest.read_text())
        self.assertEqual((data["format"], data["renderer"]), (1, "fake 1.0"))
        self.assertEqual(data["jobs"], [
            {"first_row": top, "frame": frame, "rows": rows}
            for frame in (5, 6) for top, rows in [(0, 3), (3, 4), (7, 4)]])
        self.assertEqual(data["reference"]["region"], [8, 0, 8, 11])
        self.assertEqual(sorted(data["reference"]["files"]), ["beauty.png", "clay.png", "qa.json"])
        code, printed = self.farm("plan", "--binary", self.binary, "--out", "-", "--frames", 2)
        self.assertEqual((code, len(json.loads(printed)["jobs"])), (0, 2))
        for wrong in (["--bands", 12], ["--frames", 0], ["--frame", 2**32 - 1, "--frames", 2],
                      ["--shutter", 7], ["--scene", "../x"], ["--attempts", 0],
                      ["--pass", "timeline", "--fps", farm.MAX_U32 // 30 + 1]):
            code, _ = self.farm("plan", "--binary", self.binary, "--out", self.dir / "wrong.json",
                                "--height", 11, *wrong)
            self.assertEqual((code, (self.dir / "wrong.json").exists()), (2, False), wrong)

    def test_two_workers_give_the_pixels_of_one_render(self):
        for bands in (1, 3):
            with self.subTest(bands=bands):
                self.binary = self.fake(f"meet-{bands}")
                self.plan("--scene", "meet", "--frame", 9999, "--frames", 3, "--bands", bands)
                workers = [self.start() for _ in range(2)]
                for worker in workers:
                    printed = worker.communicate(timeout=20)[0].decode()
                    self.assertEqual(worker.returncode, 0, printed)
                folder = self.folder()
                records = [folder.record(job, entry.attempt)
                           for job, entry in zip(folder.manifest.jobs, folder.board())]
                self.assertEqual(len({record["worker"] for record in records}), 2)
                self.assertEqual(self.queue("check")[0], 0)
                self.assert_joined(range(9999, 10002), bands)

    def test_a_killed_worker_loses_no_frame(self):
        self.plan("--scene", "wait", "--frames", 3)
        worker = self.start()
        self.until(lambda: list(self.binary.parent.glob("started-*")))
        worker.kill()
        worker.wait()
        self.assertEqual((self.files("results/*"), len(self.files("marks/*"))), ([], 1))
        state = self.status()
        self.assertEqual([state[name] for name in ("done", "working", "free")], [0, 1, 2])
        (self.binary.parent / "go").touch()  # Also ends the render that the worker left behind.
        with mock.patch.object(farm, "PATIENCE", 2):
            code, printed = self.work()
        self.assertEqual(code, 0, printed)
        self.assertIn("no sign of life from", printed)
        self.assertEqual(self.queue("check")[0], 0)
        self.assert_joined(range(3))

    def test_a_crash_at_any_step_leaves_only_whole_files(self):
        self.plan()
        whole = {name.replace("_0000", ""): data for name, data in single(0).items()}
        root, crashes, renderer = self.share, [], farm.Renderer(self.binary)
        for step in range(1, 9):  # Before and after the renames of three files and the mark.
            self.share = root / str(step)
            self.share.mkdir()
            crashes.append((step, self.share, self.start(CRASH, CRASH_AT=str(step))))
        for step, self.share, process in crashes:
            with self.subTest(step=step):
                self.assertEqual(process.wait(20), 9)
                names = [name for name in self.files("results/*") if not name.startswith("~")]
                self.assertEqual(len(names), min(step // 2, 3))
                for path in self.share.glob("farm-*/results/f*"):
                    self.assertEqual(path.read_bytes(), whole[path.name.split(".", 2)[2]])
                self.assertEqual(self.status()["done"], int(step == 8))
                with contextlib.redirect_stdout(io.StringIO()):
                    later = itertools.count(0, 100).__next__  # Each look is 100 s later.
                    worker = self.worker(renderer, every=0.1, clock=later)
                    worker.run()
                self.assertEqual(worker.waiting, 0 if step == 8 else 100)
                self.assertEqual(self.status()["done"], 1)
                self.assertEqual(self.queue("check")[0], 0)

    def test_check_finds_one_changed_byte_and_the_job_is_rendered_again(self):
        self.plan("--frames", 2, "--bands", 2)
        self.assertEqual(self.work()[0], 0)
        folder = self.folder()
        job = folder.manifest.jobs[3]
        for attempt, name in enumerate(["beauty.png", "clay.png", "qa.json", "done"], 1):
            path = Path(folder.mark(job, attempt, name) if name == "done" else
                        folder.result(job, attempt, name))
            data = bytearray(path.read_bytes())
            data[len(data) // 2] ^= 1
            path.write_bytes(data)
            self.assertEqual(self.queue("join", "--out", self.dir / "part")[0], 1)
            code, printed = self.queue("check")
            self.assertEqual(code, 1)
            self.assertIn("f0001y0005: ", printed)
            self.assertEqual((self.status()["done"], self.status()["free"]), (3, 1))
            self.assertEqual(self.work()[0], 0)
            self.assertEqual(self.queue("check")[0], 0)
            self.assert_joined(range(2), bands=2)
        with open(folder.result(job, 5, "qa.json"), "ab") as file:
            file.write(b" ")
        self.assertIn("qa.json is not a file of the recorded size", self.queue("check")[1])
        files = folder.record(job, 5)["files"]
        for attempt, wrong in enumerate([{}, [], {**files, "qa.json": None},
                                         {**files, "qa.json": {**files["qa.json"], "bytes": "9"}},
                                         {**files, "qa.json": {"bytes": 9}}], 6):
            folder.write_mark(job, attempt, "done", {"files": wrong})
            code, printed = self.queue("check")
            self.assertEqual(code, 1)
            self.assertIn("the record of its hashes is damaged", printed)

    def test_join_gives_no_damaged_file_its_final_name(self):
        self.plan()
        self.assertEqual(self.work()[0], 0)
        folder, out = self.folder(), self.dir / "out"
        path = Path(folder.result(folder.manifest.jobs[0], 1, "clay.png"))
        path.write_bytes(path.read_bytes()[:-1] + b"x")
        code, printed = self.queue("join", "--out", out)
        self.assertEqual(code, 1)
        self.assertIn("clay.png does not match its hash", printed)
        self.assertEqual([path.name for path in out.iterdir()], ["beauty_0000.png"])

    def test_a_result_that_is_larger_than_its_image_is_refused(self):
        self.plan()
        folder = self.folder()
        folder.create()
        job = folder.manifest.jobs[0]
        mark = Path(folder.mark(job, 1, "done"))  # Of a mark only the start is read.
        mark.write_bytes(bytes(farm.MAX_MARK + 1))
        self.assertEqual(len(farm.read_mark(mark)), farm.MAX_MARK)
        # A row has a byte for the filter and 24 pixels. Deflate adds at most one bit to a byte.
        for name, most in [("qa.json", 2**16), ("clay.png", 2**16 + 11 * 73 * 9 // 8)]:
            path = Path(folder.result(job, 1, name))
            for size in (most, most + 1):
                path.write_bytes(bytes(size))
                entry = {"bytes": size, "sha256": hashlib.sha256(bytes(size)).hexdigest()}
                files = dict.fromkeys(farm.outputs(folder.manifest.render), entry)
                folder.write_mark(job, 1, "done", {"files": files})
                if size == most:
                    self.assertEqual(folder.read(job, 1, name), bytes(size))
            message = f"{name} is larger than {most} bytes"
            with self.assertRaisesRegex(farm.Failed, message):
                folder.read(job, 1, name)
            with self.assertRaisesRegex(farm.Failed, message):
                folder.publish(job, 2, {name: path}, {})
        self.assertEqual(self.files("results/*.2.*"), [])
        self.assertEqual(self.queue("check")[0], 1)

    def test_check_and_join_do_not_need_memory_for_a_whole_frame(self):
        width, height = 2048, 1024
        size, noise = height * (1 + 3 * width), random.Random(1)
        # A manifest is read into a buffer that would hold the largest one.
        small = mock.patch.object(farm, "MAX_MANIFEST", 2**16)
        small.start()
        self.addCleanup(small.stop)
        # For two bands the limit holds only if the first one is gone before the second is read.
        for bands, most in ((1, size / 2), (2, 2 * size), (32, size / 2)):
            with self.subTest(bands=bands):
                self.plan("--width", width, "--height", height, "--bands", bands)
                folder, out = self.folder(), self.dir / f"out-{bands}"
                folder.create()
                image, frame = self.dir / "image.png", []
                for job in folder.manifest.jobs:
                    rows = b"".join(b"\0" + noise.randbytes(3 * width) for _ in range(job.rows))
                    frame.append(rows)
                    image.write_bytes(png((b"IHDR", farm.png_header(width, job.rows)),
                                          (b"IDAT", zlib.compress(rows, 0)), (b"IEND", b"")))
                    folder.publish(job, 1, {"beauty.png": image, "clay.png": image,
                                            "qa.json": self.binary}, {"worker": "any"})
                for command in (["check"], ["join", "--out", out]):
                    tracemalloc.start()
                    code, printed = self.queue(*command)
                    peak = tracemalloc.get_traced_memory()[1]
                    tracemalloc.stop()
                    self.assertEqual(code, 0, printed)
                    self.assertLess(peak, most, command)
                for kind in ("beauty", "clay"):
                    joined = (out / f"{kind}_0000.png").read_bytes()
                    self.assertTrue(farm.read_png(joined, width, height) == b"".join(frame))

    def test_check_again_finds_a_worker_with_wrong_pixels(self):
        self.plan("--frames", 3)
        self.assertEqual(self.work()[0], 0)
        folder = self.folder()
        job = folder.manifest.jobs[2]
        with mock.patch.object(folder, "guard"):  # A result and a record that agree.
            folder.publish(job, 1, dict.fromkeys(farm.outputs(folder.manifest.render), self.binary),
                           {"worker": "bad"})
        self.assertEqual(self.queue("check")[0], 0)
        self.assertEqual(self.queue("check", "--again", 1)[0], 2)  # It needs a renderer.
        code, printed = self.queue("check", "--again", 0.01, "--binary", self.binary)
        self.assertEqual(code, 1)
        self.assertIn("f0002y0000: beauty.png and clay.png and qa.json of bad differs", printed)
        self.assertIn("2 jobs were rendered a second time", printed)
        self.assertEqual(self.work()[0], 0)
        self.assertEqual(self.queue("check", "--again", 1, "--binary", self.binary)[0], 0)
        self.assert_joined(range(3))

    def test_only_one_worker_gets_a_claim_and_two_may_still_finish_it(self):
        self.plan()
        workers = [self.worker() for _ in range(8)]
        workers[0].folder.create()
        job, barrier, taken = workers[0].manifest.jobs[0], threading.Barrier(8), []
        paths = self.rendered()

        def race(worker):
            barrier.wait()
            taken.append(farm.Claim(worker.folder, job, 1, worker).take())
            barrier.wait()
            worker.folder.publish(job, 1, paths, {"worker": worker.name})

        threads = [threading.Thread(target=race, args=(worker,)) for worker in workers]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sorted(taken), [False] * 7 + [True])
        self.assertEqual(self.queue("check")[0], 0)
        self.assertEqual(self.files("results/~*") + self.files("marks/~*"), [])
        self.assert_joined([0])

    def test_a_late_result_does_not_replace_a_finished_one(self):
        self.plan("--frames", 2)
        # The bytes of the slow worker differ, so that a mix-up shows in the frames.
        other = farm.Renderer(self.fake("other", '"fake 1.0", 0', '"fake 1.0", 1'))
        folder, slow = self.folder(), self.worker(other)
        folder.create()
        claims = [farm.Claim(slow.folder, job, 1, slow) for job in folder.manifest.jobs]
        for claim in claims:
            self.assertTrue(claim.take())
            folder.write_mark(claim.job, 1, "failed", {})  # The others think that it is gone.
        replace = farm.replace

        def asleep(source, target):
            """The slow worker falls asleep at the last moment, and the others go on."""
            if target == folder.mark(claims[0].job, 1, "done"):
                self.assertEqual(self.work()[0], 0)
                self.assertEqual(self.queue("check")[0], 0)
            replace(source, target)

        with mock.patch.object(farm, "replace", asleep):
            said = [slow.attempt(claims[0].job, 1, claims[0])]
        self.assertEqual(self.queue("check")[0], 0)
        self.assert_joined(range(2))
        # The other job was over before its render ended. Nothing is copied for nothing.
        said.append(slow.attempt(claims[1].job, 1, claims[1]))
        self.assertEqual(said, [farm.SUPERSEDED] * 2)
        self.assertEqual(len(self.files("results/*.1.*")), 3)
        self.assertEqual(self.files("marks/~*"), [])
        self.assertEqual(self.queue("check")[0], 0)
        self.assert_joined(range(2))

    def test_a_result_that_comes_before_a_second_render_counts(self):
        self.plan()
        folder, paths, take = self.folder(), self.rendered(), farm.Claim.take
        folder.create()
        job = folder.manifest.jobs[0]
        self.assertTrue(farm.Claim(folder, job, 1, self.worker(every=0.1)).take())
        watcher = self.worker(clock=itertools.count(0, 100).__next__)  # Each look is 100 s later.
        with contextlib.redirect_stdout(io.StringIO()):
            looks = [watcher.close_silent(folder.board()) for _ in range(2)]
        self.assertEqual((looks, folder.board()), ([False, True], [("free", 1, 1)]))

        def late(claim):  # Another worker has seen that the job is free, but not this result.
            self.assertTrue(folder.publish(job, 1, paths, {"worker": "slow"}))
            return take(claim)

        with mock.patch.object(farm.Claim, "take", late):
            code, printed = self.work()
        self.assertEqual(code, 0, printed)
        self.assertEqual(self.files("marks/*.2.*"), [])
        self.assertEqual(list(self.binary.parent.glob("started-*")), [])
        self.assertEqual(self.queue("check")[0], 0)
        self.assert_joined([0])

    def test_a_retry_returns_no_result_that_comes_before_it(self):
        self.plan("--attempts", 1)
        paths, board = self.rendered(), farm.Folder.board
        for comes in (True, False):
            with self.subTest(comes=comes):
                self.share = self.dir / f"share-{comes}"
                self.share.mkdir()
                folder = self.folder()
                folder.create()
                job = folder.manifest.jobs[0]
                self.assertTrue(farm.Claim(folder, job, 1, self.worker()).take())
                folder.write_mark(job, 1, "failed", {})

                def listed(seen):
                    """The slow worker ends after `check` has seen that the job has failed."""
                    found = board(seen)
                    if comes:
                        self.assertTrue(folder.publish(job, 1, paths, {"worker": "slow"}))
                    return found

                with mock.patch.object(farm.Folder, "board", listed):
                    code, printed = self.queue("check", "--retry")
                self.assertEqual((code, "Returned to the queue" in printed), (0, not comes))
                # After the return it is too late, even if nobody has begun again.
                self.assertEqual(folder.publish(job, 1, paths, {"worker": "slow"}), comes)
                self.assertEqual(self.status()["done"], int(comes))
                self.assertEqual(self.queue("check")[0], 0)

    def test_the_last_attempt_decides_about_a_job(self):
        self.plan()
        folder, worker = self.folder(), self.worker()
        folder.create()
        job = folder.manifest.jobs[0]
        kinds = {"c": "claim", "d": "done", "D": "done", "f": "failed", "r": "released",
                 "x": "returned"}
        # The marks of each attempt, D for a folder in place of a result, and the state.
        for marks, state in [
                ("", ("free", 0, 0)),
                ("c", ("working", 1, 0)),
                ("cd", ("done", 1, 0)),
                ("cf", ("free", 1, 1)),
                ("cr", ("free", 1, 0)),
                # The worker was only slow, or it was stopped just after it had finished.
                ("cfd", ("done", 1, 0)),
                ("cdr", ("done", 1, 0)),
                # The attempt was closed, but the next worker vanished before its claim.
                ("cfD", ("free", 1, 1)),
                ("crD", ("free", 1, 0)),
                ("cfD c", ("working", 2, 1)),
                ("crD c", ("working", 2, 0)),
                ("cfD cd", ("done", 2, 0)),
                ("cfD cr", ("free", 2, 1)),
                ("cfD cf", ("free", 2, 2)),
                ("cfD cfD c", ("working", 3, 2)),
                ("cfD crD cf", ("free", 3, 2)),
                ("cfD cfD cf", ("failed", 3, 3)),
                ("cfD cfD cfD", ("failed", 3, 3)),
                ("cfD cfD cfd", ("done", 3, 0)),
                # A listing may miss the mark that tells why. The folder is enough.
                ("D", ("free", 1, 1)),
                ("cD", ("free", 1, 1)),
                ("D c", ("working", 2, 1)),
                ("cfD D", ("free", 2, 2)),
                ("cfD cfD D", ("failed", 3, 3)),
                # `check` voids what came before.
                ("cdx", ("free", 1, 0)),
                ("cdx c", ("working", 2, 0)),
                ("cfD cdx", ("free", 2, 0)),
                ("cfD cdx cf", ("free", 3, 1)),
                ("cfD cfD cfDx", ("free", 3, 0)),
                # A sync tool lets two machines that do not see each other do both.
                ("cfd c", ("working", 2, 1)),
                ("cfd cd", ("done", 2, 0)),
                ("cfd cf", ("free", 2, 2))]:
            with self.subTest(marks=marks):
                paths = [(letter, Path(folder.mark(job, attempt, kinds[letter])))
                         for attempt, letters in enumerate(marks.split(), 1) for letter in letters]
                for letter, path in paths:
                    path.mkdir() if letter == "D" else path.touch()
                self.assertEqual(folder.board(), [state])
                # The next claim closes the last attempt, which changes nothing about the state.
                # A result that counts stays, and then there is no next claim.
                kind, last, _ = state
                if last and kind != "working":
                    done = Path(folder.mark(job, last, "done"))
                    before = done.is_file()
                    claim = farm.Claim(folder, job, last + 1, worker)
                    self.assertEqual(claim.take(), kind != "done")
                    self.assertEqual((done.is_file(), done.is_dir()), (before, not before))
                    Path(claim.path).unlink(missing_ok=True)
                    self.assertEqual(folder.board(), [state])
                for path in Path(folder.marks).iterdir():
                    path.rmdir() if path.is_dir() else path.unlink()

    def test_a_closed_attempt_never_counts_as_a_result(self):
        # A worker closed the first attempt and vanished before its own claim.
        self.plan()
        shares = itertools.count()

        def closed(*kinds):
            self.share = self.dir / f"share-{next(shares)}"
            self.share.mkdir()
            folder = self.folder()
            folder.create()
            for kind in kinds:
                folder.write_mark(folder.manifest.jobs[0], 1, kind, {})
            self.assertTrue(folder.close(folder.manifest.jobs[0], 1))
            return folder, self.files("marks/*")

        for kinds in (["claim", "failed"], ["claim"], []):
            for view in (contextlib.nullcontext(), silent_about(".done", 0),
                         silent_about(".done", 1)):
                with self.subTest(kinds=kinds, view=view):
                    _, before = closed(*kinds)
                    with view:
                        code, printed = self.work()
                    self.assertEqual(code, 0, printed)
                    self.assertEqual(self.files("marks/*"), sorted(
                        [*before, "f0000y0000.2.claim", "f0000y0000.2.done"]))
                    self.assertEqual(self.queue("check")[0], 0)
                    self.assert_joined([0])
        # As long as the folder does not tell what the mark is, nobody says anything about it.
        out = self.dir / "none"
        for kinds in (["claim", "failed"], []):
            for ending in (".done", "marks"):
                folder, before = closed(*kinds)
                for command in (["work", "--binary", self.binary], ["status"], ["check"],
                                ["join", "--out", out]):
                    with self.subTest(kinds=kinds, ending=ending, command=command[0]):
                        with silent_about(ending):
                            code, printed = self.queue(*command)
                        self.assertEqual(code, 1, printed)
                        self.assertIn("farm: cannot use the shared folder: [Errno 5]", printed)
                        self.assertEqual(self.files("marks/*"), before)
        self.assertFalse(out.exists())
        # A folder that seems gone at the first question and is there at the next one.
        expected = folder.board()
        with silent_about(".done", 1, error=FileNotFoundError()):
            self.assertEqual(folder.board(), expected)
        with silent_about(".done", error=FileNotFoundError()):
            self.assertRaises(FileNotFoundError, folder.board)
        job, paths = folder.manifest.jobs[0], self.rendered()
        with silent_about(".done"):
            self.assertRaises(OSError, folder.close, job, 1)
            self.assertRaises(OSError, folder.over, job, 1)
            self.assertRaises(OSError, folder.publish, job, 1, paths, {})
        # Nor is it a result if the name is gone as soon as somebody asks.
        self.share = self.dir / "gone"
        self.share.mkdir()
        with silent_about(".done", 0, ["f0000y0000.1.done"]):
            self.assertEqual(self.work()[0], 0)
        self.assertEqual(self.files("marks/*"), ["f0000y0000.1.claim", "f0000y0000.1.done"])
        self.assert_joined([0])

    def test_the_attempts_of_a_job_come_to_an_end(self):
        # A mark with more digits would not be recognized, and its worker would wait for ever.
        self.plan("--frames", 2)
        last = farm.MAX_ATTEMPT
        for attempt, kind in [(last, "failed"), (last, "released"), (last, "returned"),
                              (last - 1, "failed")]:
            with self.subTest(attempt=attempt, kind=kind):
                self.share = self.dir / f"{attempt}-{kind}"
                self.share.mkdir()
                folder = self.folder()
                job = folder.manifest.jobs[0]
                folder.create()
                folder.write_mark(job, attempt, kind, {})
                with mock.patch.object(time, "sleep", side_effect=AssertionError("it waits")):
                    code, printed = self.work()
                if attempt < last:
                    # The last one is as good as any other until its result is damaged.
                    self.assertEqual(code, 0, printed)
                    self.assertEqual(self.queue("check")[0], 0)
                    Path(folder.result(job, last, "clay.png")).write_bytes(b"")
                else:
                    self.assertEqual(self.files("marks/f0000*"), [f"f0000y0000.{last}.{kind}"])
                    self.assertEqual(code, 1)
                    self.assertIn(f"1 jobs failed 3 times or reached attempt {last}, the last "
                                  "one, and were skipped: f0000y0000\n", printed)
                code, printed = self.queue("check", "--retry")
                self.assertEqual(code, int(attempt < last))
                self.assertRegex(printed, rf"\Af0000y0000: .*\. Attempt {last} was the last one\n")
                self.assertEqual((self.status()["done"], self.status()["failed"]), (1, 1))
        # For Python the digits of other scripts are numbers, too, but no mark contains them.
        self.assertIsNone(farm.MARK.fullmatch("f0000y0000.1\u0663.claim"))

    def test_a_failing_job_is_tried_again_and_then_skipped(self):
        self.plan("--scene", "flaky", "--frames", 3)
        code, printed = self.work()
        self.assertEqual((code, len(self.files("marks/*.2.done"))), (0, 3), printed)
        self.assert_joined(range(3))

        self.plan("--scene", "bad2", "--frames", 4, "--attempts", 2)
        code, printed = self.work()
        self.assertEqual(code, 1)
        self.assertIn("1 jobs failed 2 times and were skipped: f0002y0000", printed)
        state = self.status()
        self.assertEqual((state["done"], state["failed"]), (3, 1))
        # The reason names no local path.
        self.assertEqual(state["failures"], [{"job": "f0002y0000",
                                              "reason": "exit code 1: cannot write"}])
        code, printed = self.queue("join", "--out", self.dir / "part")
        self.assertEqual(code, 1)
        self.assertIn("frame 0002: 1 of 1 jobs are not finished", printed)
        self.assertEqual(len(list((self.dir / "part").iterdir())), 9)
        self.assertEqual(self.queue("check")[0], 0)
        self.assertEqual(self.status()["failed"], 1)
        self.assertEqual(self.queue("check", "--retry")[0], 0)
        self.assertEqual((self.status()["failed"], self.status()["free"]), (0, 1))

    def test_workers_spread_over_the_free_jobs(self):
        self.plan("--frames", 20)
        worker, free = self.worker(), farm.Status("free", 0, 0)
        self.assertGreater(len({worker.pick([free] * 20) for _ in range(50)}), 1)
        worker.following = 7
        self.assertEqual(worker.pick([free] * 20), 7)
        # Another worker has the claim, but this folder does not list it yet.
        worker.tried.add((7, 1))
        self.assertNotEqual(worker.pick([free] * 20), 7)
        # A job that has failed waits until the others had their turn.
        worker.following = 3
        self.assertEqual(worker.pick([farm.Status("free", 1, 1)] * 19 + [free]), 19)
        # A claim can get lost with its machine. Then the job is not lost, too.
        self.plan()
        worker = self.worker(every=0.1)
        worker.tried.add((0, 1))
        with contextlib.redirect_stdout(io.StringIO()):
            worker.run()
        self.assertEqual(self.status()["done"], 1)

    def test_a_folder_that_does_not_answer_is_asked_again(self):
        self.plan()
        replace, fails = os.replace, [True] * 2  # One more than the times to try again.

        def unsteady(*names):
            if fails and fails.pop(0):
                raise OSError(5, "Input/output error")
            return replace(*names)

        with mock.patch.object(farm, "replace", unsteady):
            code, printed = self.work()
            self.assertEqual(code, 1)
            self.assertIn("cannot use the shared folder: [Errno 5]", printed)
            self.assertEqual(self.files("marks/*"), ["f0000y0000.1.claim"])  # No job is to blame.
            self.assertEqual(self.files("results/*"), [])
            self.share = self.dir / "other"
            self.share.mkdir()
            fails[:] = [False] * 3 + [True]  # The mark comes after three files.
            self.assertEqual(self.work()[0], 0)
            self.assertEqual(fails, [])
            self.assertEqual(self.files("marks/*"), ["f0000y0000.1.claim", "f0000y0000.1.done"])
        self.assert_joined([0])

        # It may also not tell whether somebody else has finished the job in the meantime.
        for failures, code, kinds in [(1, 0, ["claim", "done"]), (2, 1, ["claim"])]:
            self.share = self.dir / f"silent-{failures}"
            self.share.mkdir()
            with silent_about(".done", failures):
                self.assertEqual(self.work("--beat", 9)[0], code)
            self.assertEqual(self.files("marks/*"), [f"f0000y0000.1.{kind}" for kind in kinds])

        # The folder may also do what it is asked for while its answer gets lost.
        self.share = self.dir / "third"
        self.share.mkdir()
        folder, lost = self.folder(), []
        folder.create()
        folder.write_mark(folder.manifest.jobs[0], 1, "failed", {})

        def unheard(action):
            def act(*names):
                action(*names)
                marks = [os.path.basename(name) for name in names
                         if str(name).endswith((".done", ".returned"))]
                if marks and marks[0] not in lost:
                    lost.extend(marks)
                    raise OSError(5, "Input/output error")
            return act

        with mock.patch.object(farm, "replace", unheard(replace)), \
                mock.patch.object(os, "mkdir", unheard(os.mkdir)):
            code, printed = self.work()
            self.assertEqual(code, 0, printed)
            self.assertNotIn(farm.SUPERSEDED, printed)  # The result is its own.
            self.assertEqual(self.files("marks/*"), [f"f0000y0000.{mark}" for mark in (
                "1.done", "1.failed", "2.claim", "2.done")])
            self.assert_joined([0])
            for attempt in (3, 4, 5):
                folder.write_mark(folder.manifest.jobs[0], attempt, "failed", {})
            code, printed = self.queue("check", "--retry")
            self.assertEqual(code, 0, printed)
        self.assertEqual(lost, [f"f0000y0000.{mark}" for mark in (
            "1.done", "2.done", "5.done", "5.returned")])
        self.assertEqual(self.status()["free"], 1)

    def test_a_machine_that_fails_every_job_stops(self):
        self.plan("--scene", "broken", "--frames", 9)
        code, printed = self.work()
        self.assertEqual(code, 1)
        self.assertIn("5 different jobs in a row failed on this machine", printed)
        state = self.status()
        self.assertEqual((state["free"], state["failed"]), (9, 0))
        self.assertEqual(len(self.files("marks/*.failed")), 5)
        # A machine that only fails some of its jobs goes on.
        self.plan("--scene", "odd", "--frames", 12, "--attempts", 1)
        self.assertEqual(self.work()[0], 1)
        self.assertEqual((self.status()["done"], self.status()["failed"]), (6, 6))

    def test_a_worker_with_other_pixels_or_another_version_does_not_take_part(self):
        self.plan("--frames", 2)
        for name, old, new, message in [
                ("pixels", "SHIFT = \"fake 1.0\", 0", "SHIFT = \"fake 1.0\", 1", "gives another"),
                ("version", "fake 1.0", "fake 1.1", "the manifest needs 'fake 1.0'")]:
            code, printed = self.work(binary=self.fake(name, old, new))
            self.assertEqual(code, 1)
            self.assertIn(message, printed)
            self.assertEqual(list(self.share.iterdir()), [])
        # A new build that replaces the program during the work is noticed, too.
        renderer = farm.Renderer(self.binary)
        renderer.prove(self.folder().manifest)
        self.binary.write_text(FAKE.replace('"fake 1.0", 0', '"fake 1.0", 10'))
        with self.assertRaisesRegex(farm.Failed, "gives another"):
            renderer.prove(self.folder().manifest)

    def test_the_clocks_of_other_machines_do_not_matter(self):
        now = [0.0]
        watch, path = farm.Watch(lambda: now[0]), self.dir / "claim"

        def silent(seconds, beat, date):
            now[0] += seconds
            path.write_text(json.dumps({"beat": beat, "every": 2}))
            os.utime(path, (date, date))
            return watch.silent(path)

        year = 365 * 86400
        # As long as the content changes, a date in the past or the future changes nothing.
        looks = [silent(100, beat, time.time() + (-1) ** beat * year) for beat in range(6)]
        self.assertEqual(looks, [False] * 6)
        # Without a change, only the time on our own clock counts: six beats of 2 s.
        self.assertFalse(silent(12, 5, time.time() + 2 * year))
        self.assertTrue(silent(0.1, 5, time.time() + 3 * year))
        path.write_text("")  # The worker died before it wrote anything.
        self.assertFalse(watch.silent(path))
        now[0] += farm.PATIENCE * farm.BEAT + 1
        self.assertTrue(watch.silent(path))

    def test_a_worker_stops_a_render_that_another_one_has_taken_over(self):
        self.plan("--scene", "wait", "--frames", 2)
        folder, worker = self.folder(), self.worker(name="mine")
        folder.create()
        job = folder.manifest.jobs[0]
        claim = farm.Claim(folder, job, 1, worker)
        self.assertTrue(claim.take())
        self.assertTrue(claim.beat())
        with mock.patch.object(farm, "is_link", lambda info: stat.S_ISREG(info.st_mode)):
            self.assertFalse(claim.beat())
        Path(claim.path).write_text("dam")  # A beat that was cut off.
        self.assertTrue(claim.beat())
        self.assertEqual(json.loads(Path(claim.path).read_text())["worker"], worker.name)
        folder.write_mark(job, 1, "failed", {})  # Somebody thinks that we are gone.
        self.assertTrue(claim.beat())  # The result still counts if it comes soon enough.
        second = farm.Claim(folder, job, 2, worker)
        self.assertTrue(second.take())
        self.assertFalse(claim.beat())
        self.assertTrue(second.beat())
        folder.write_mark(job, 2, "done", {})
        self.assertFalse(second.beat())
        # A sync tool kept the claim of another machine.
        job = folder.manifest.jobs[1]
        other = farm.Claim(folder, job, 1, worker)
        self.assertTrue(other.take())
        Path(other.path).write_text(json.dumps({"worker": "other"}))
        self.assertFalse(other.beat())

        began = time.monotonic()  # The render would go on for 20 s.
        self.assertEqual(self.worker(every=0.05).attempt(job, 1, other), farm.SUPERSEDED)
        self.assertLess(time.monotonic() - began, 10)
        self.assertEqual(self.files("results/*"), [])

    def test_the_time_limit_holds_while_the_shared_folder_hangs(self):
        self.plan("--scene", "wait")
        answers = threading.Event()
        self.addCleanup(answers.set)
        claim = mock.Mock()
        claim.beat.side_effect = answers.wait  # Like a call to a server that is gone.
        worker = self.worker(farm.Renderer(self.binary, timeout=0.5), every=0.01)
        began = time.monotonic()  # The render would go on for 20 s.
        with mock.patch.object(farm, "stop", wraps=farm.stop) as stop:
            # The folder may take long to answer, so the render ends before it is asked again.
            worker.folder.over = lambda *_: stop.assert_called_once()
            with self.assertRaisesRegex(farm.Failed, "no result after 0.5 s"):
                worker.attempt(worker.manifest.jobs[0], 1, claim)
        self.assertLess(time.monotonic() - began, 10)
        claim.beat.assert_called_once()

    def test_the_time_limit_holds_for_the_reference_region_and_a_second_render(self):
        self.plan()
        slow = self.fake("slow", "if width == full[0]:", "time.sleep(20)\nif width == full[0]:")
        began = time.monotonic()
        with self.assertRaisesRegex(farm.Failed, "no result after 0.1 s for region 8,0,8,11"):
            farm.Renderer(slow, timeout=0.1).prove(self.folder().manifest)
        self.assertLess(time.monotonic() - began, 10)
        limits = []

        def hashes(renderer, *args):
            limits.append(renderer.timeout)
            return HASHES(renderer, *args)

        with mock.patch.object(farm.Renderer, "hashes", hashes):
            self.assertEqual(self.work("--timeout", 7)[0], 0)
            code, printed = self.queue("check", "--again", 1, "--binary", self.binary,
                                       "--timeout", 8)
        self.assertEqual(code, 0, printed)
        self.assertEqual(limits, [7, 8, 8])

    @unittest.skipIf(os.name == "nt", "Windows ends a process without a signal")
    def test_a_stopped_worker_gives_its_job_back(self):
        self.plan("--scene", "wait", "--frames", 2)
        started = lambda: list(self.binary.parent.glob("started-*"))  # noqa: E731
        worker = self.start(beat=60)
        self.until(started)
        worker.send_signal(signal.SIGTERM)
        self.assertEqual(worker.wait(10), 1)
        self.assertEqual(len(self.files("marks/*.released")), 1)
        self.assertEqual({(entry.state, entry.failures) for entry in self.folder().board()},
                         {("free", 0)})
        for path in started():
            path.unlink()
        # Under nohup it goes on after the terminal has closed.
        worker = self.start("signal.signal(signal.SIGHUP, signal.SIG_IGN)", beat=60)
        self.until(started)
        worker.send_signal(signal.SIGHUP)
        (self.binary.parent / "go").touch()
        self.assertEqual(worker.wait(10), 0)
        self.assert_joined(range(2))

    def test_status_estimates_the_time_left_from_the_measured_speed(self):
        self.plan("--frames", 6)
        self.assertEqual(self.status(), {
            "claims": [], "done": 0, "failed": 0, "failures": [], "free": 6, "jobs": 6,
            "seconds_left_estimate": None, "working": 0})
        self.assertEqual(list(self.share.iterdir()), [])
        worker = self.worker(name="\x1b[2Jfast")  # A name that would clear the terminal.
        worker.folder.create()
        for index, (finished, seconds) in enumerate([(3, 2.0), (1, 2.0), (0, 0.0), (1e99, -1)]):
            worker.finished, worker.seconds = finished, seconds
            farm.Claim(worker.folder, worker.manifest.jobs[index], 1, worker).take()
        state = self.status()
        self.assertEqual((state["working"], state["free"]), (4, 2))
        self.assertEqual(state["seconds_left_estimate"], (2 + 4 / 2) / (3 / 2 + 1 / 2))
        code, printed = self.queue("status")
        self.assertIn("an estimate from the measured speed", printed)
        self.assertIn("f0000y0000 claimed by [2Jfast", printed)
        self.assertNotIn("\x1b", printed)

    def test_manifests_with_anything_unexpected_are_refused(self):
        self.plan("--frames", 2, "--bands", 2)
        good = json.loads(self.manifest.read_text())
        digest = good["reference"]["files"]["qa.json"]
        job, many = good["jobs"][0], [{"first_row": 0, "frame": n, "rows": 11}
                                      for n in range(farm.MAX_JOBS + 1)]
        whole = [0, None, True, "1", 1.0, -1, 10**19]  # None of them is a valid count.
        cases = {
            "format": [2, "1", True], "attempts": [*whole, 101], "command": ["sh", ["sh", "-c"]],
            "renderer": [None, "", "a\n", "x" * 81, ["sh"]],
            "render": [None, [], {}], "render.out": ["/tmp"], "render.binary": ["/bin/sh"],
            "render.scene": [None, "", "..", "../x", "/x", "a/b", "a\\b", "C:x", "--out", "a b",
                             "a\n", "a\0", "é", "x" * 65, ["plain"]],
            "render.pass": [None, "all", "both\n", "beauty|clay", ["both"]],
            "render.width": [*whole, 32_769], "render.height": [*whole, 32_769],
            "render.fps": [*whole, 2**32], "render.samples": [*whole, 2**24 + 1],
            "render.shutter": [0, True, "180", 7, 720, 180.0],
            "reference.frame": [None, -1, 2**32], "reference.path": ["../x"],
            "reference.region": [None, [0, 0, 8], [0, 0, 25, 11], [23, 0, 2, 11], [-1, 0, 2, 2],
                                 [0, 0, 0, 11], [0, 0, "8 --out /", 11], "0,0,8,11"],
            "reference.files": [None, {}, {"../x": digest}, {"qa.json": digest}],
            "reference.files.qa.json": [None, digest[1:], digest.upper(), "../" + digest],
            "jobs": [None, [], {}, [None], [job], [job] * 2, good["jobs"][::-1], many],
            "jobs.0.frame": [None, -1, True, 2**32, "../0"], "jobs.0.name": ["../../x"],
            "jobs.0.first_row": [None, 1, -1, False], "jobs.0.rows": [*whole, 4, 6, 12],
        }
        texts = ["", "[]", "null", "{", "\x00", "[" * 100_000, '{"format": NaN}',
                 json.dumps(good).replace('"format": 1', '"format": 1, "format": 1'),
                 json.dumps(good).replace('"format": 1', '"format": ' + "1" * 5000)]
        for path, values in cases.items():
            parts = path.split(".", 2)
            for value in values:
                bad = copy.deepcopy(good)
                target = bad
                for part in parts[:-1]:
                    target = target[int(part) if part.isdigit() else part]
                target[parts[-1]] = value
                texts.append(json.dumps(bad))
        # Values that are valid alone can still be too much together.
        texts.append(json.dumps({**good, "render": {**good["render"], "shutter": 1,
                                                    "samples": 2**24}}))
        large = {**good, "render": {**good["render"], "width": 2**15, "height": 2048},
                 "jobs": [{"first_row": 0, "frame": 0, "rows": 2048}]}
        farm.Manifest(json.dumps(large))  # The most pixels that the renderer accepts.
        texts.append(json.dumps(large).replace("2048", "2049"))
        fps = farm.MAX_U32 // 30  # More frames than 32 bits can count would be in 30 s.
        timeline = json.dumps({**good, "render": {**good["render"], "pass": "timeline", "fps": fps},
                               "reference": {**good["reference"], "files": {
                                   "timeline.png": digest, "qa.json": digest}}})
        farm.Manifest(timeline)
        texts.append(timeline.replace(str(fps), str(fps + 1)))
        farm.Manifest(json.dumps({**good, "render": {**good["render"], "fps": farm.MAX_U32}}))
        with mock.patch.object(subprocess, "Popen", side_effect=AssertionError("it ran")):
            for text in texts:
                self.manifest.write_text(text, encoding="utf-8")
                code, printed = self.work()
                self.assertEqual(code, 2, f"{text[:300]}\n{printed}")
                if "1" * 100 in text:
                    self.assertIn("a number is too long", printed)
            self.assertEqual(list(self.share.iterdir()), [])
            self.manifest.write_text(json.dumps(good) + " " * 10**6)
            tracemalloc.start()
            self.addCleanup(tracemalloc.stop)
            with mock.patch.object(farm, "MAX_MANIFEST", len(json.dumps(good))):
                self.assertEqual(self.work()[0], 2)
            self.assertLess(tracemalloc.get_traced_memory()[1], 10**6)
            tracemalloc.stop()
        self.assertEqual(self.work()[0], 0)  # And the original is still accepted.

    def test_the_renderer_gets_only_a_fixed_form_of_arguments(self):
        render = {"fps": 30, "height": 360, "pass": "both", "samples": 4, "scene": "plain",
                  "shutter": None, "width": 640}
        start = ["render", "--scene", "plain", "--pass", "both", "--width", "640", "--height",
                 "360", "--fps", "30", "--samples", "4"]
        end = ["--out", "tmp", "--qa-json", os.path.join("tmp", "qa.json")]
        self.assertEqual(farm.render_arguments(render, 7, [0, 0, 640, 360], "tmp"),
                         [*start, "--frame", "7", *end])
        self.assertEqual(
            farm.render_arguments({**render, "shutter": 180}, 7, [0, 90, 640, 90], "tmp"),
            [*start, "--shutter", "180", "--frame", "7", "--region", "0,90,640,90", *end])

    def test_a_junction_counts_as_a_link_and_a_folder_in_the_cloud_does_not(self):
        folder = types.SimpleNamespace(st_mode=stat.S_IFDIR, st_reparse_tag=0)
        self.assertFalse(farm.is_link(folder))
        folder.st_reparse_tag = 0xA0000003  # IO_REPARSE_TAG_MOUNT_POINT
        self.assertTrue(farm.is_link(folder))
        folder.st_reparse_tag = 0x9000001A  # IO_REPARSE_TAG_CLOUD, a folder of OneDrive
        self.assertFalse(farm.is_link(folder))

    def test_nothing_is_written_through_a_link(self):
        self.plan()
        outside, victim = self.dir / "outside", self.dir / "victim"
        outside.mkdir()
        victim.write_text("keep")
        try:
            (self.dir / "link").symlink_to(self.share, target_is_directory=True)
            os.link(victim, self.dir / "hard link")
        except OSError:
            self.skipTest("this account may not create links")
        folder = self.folder()
        for name in ("", "marks", "results"):
            base = Path(folder.base)
            if name:
                base.mkdir()
            (base / name).symlink_to(outside, target_is_directory=True)
            code, printed = self.work()
            self.assertEqual(code, 2, printed)
            self.assertIn("is a link", printed)
            (base / name).unlink()
            for path in base.iterdir() if name else []:
                path.rmdir()
            if name:
                base.rmdir()
        # A folder can also turn into a link during the work.
        folder.create()
        job = folder.manifest.jobs[0]
        for path, write in [
                (folder.marks, farm.Claim(folder, job, 1, self.worker()).take),
                (folder.marks, lambda: folder.write_mark(job, 1, "failed", {})),
                (folder.marks, lambda: folder.close(job, 1)),
                (folder.files, lambda: folder.publish(job, 1, {"qa.json": victim}, {}))]:
            Path(path).rmdir()
            Path(path).symlink_to(outside, target_is_directory=True)
            self.assertRaises(farm.Refused, write)
            Path(path).unlink()
            Path(path).mkdir()
        # A beat writes to a file that exists, so this link leads to one with the same name.
        claim, marks = farm.Claim(folder, job, 1, self.worker()), Path(folder.marks)
        twin = outside / Path(claim.path).name
        twin.write_text("{}")
        marks.rmdir()
        marks.symlink_to(outside, target_is_directory=True)
        self.assertTrue(claim.beat())
        self.assertEqual(twin.read_text(), "{}")
        twin.unlink()
        marks.unlink()
        marks.mkdir()
        os.link(victim, claim.path)
        self.assertFalse(claim.beat())
        self.assertEqual(victim.read_text(), "keep")
        Path(claim.path).unlink()
        self.assertEqual(list(outside.iterdir()), [])
        # The names of files may be links, too. The claim is skipped and the result replaced.
        Path(folder.mark(job, 1, "claim")).symlink_to(self.dir / "created")
        Path(folder.result(job, 2, "clay.png")).symlink_to(victim)
        with mock.patch.object(farm, "BEAT", 0.05):  # Of a claim that cannot be read.
            code, printed = self.work()
        self.assertEqual(code, 0, printed)
        self.assertEqual((victim.read_text(), (self.dir / "created").exists()), ("keep", False))
        # A link closes no attempt, not even one to a folder, because a file can replace it. It
        # counts as a result that `check` returns.
        link = Path(folder.mark(job, 8, "done"))
        folder.write_mark(job, 8, "failed", {})
        for target in (outside, victim, self.dir / "created"):
            link.symlink_to(target)
            self.assertFalse(folder.close(job, 8))
            self.assertEqual(folder.board(), [("done", 8, 0)])
            self.assertRaises(farm.Failed, folder.record, job, 8)
            link.unlink()
        # Nor is a result read through a link, even if its record fits the file at the end.
        private, report = self.dir / "private", Path(folder.result(job, 9, "qa.json"))
        private.write_bytes(b"x" * len(str(private)))  # The size of the link itself.
        folder.publish(job, 9, dict.fromkeys(farm.outputs(folder.manifest.render), private), {})
        self.assertEqual(folder.read(job, 9, "qa.json"), private.read_bytes())
        report.unlink()
        report.symlink_to(private)
        with self.assertRaisesRegex(farm.Failed, "not a file"):
            folder.read(job, 9, "qa.json")
        # The folder itself is the choice of the user.
        self.share = self.dir / "link"
        self.assertEqual(self.queue("check")[0], 1)
        self.assertEqual(self.work()[0], 0)
        self.assertEqual(self.queue("check")[0], 0)
        self.share = self.dir / "missing"
        self.assertEqual(self.work()[0], 2)

    @unittest.skipIf(os.name == "nt", "Windows has rights of another kind")
    def test_whoever_may_use_the_shared_folder_may_use_the_queue(self):
        self.plan()
        for rights, mask, folders, files in [
                (0o775, 0o22, 0o775, 0o664), (0o755, 0o77, 0o755, 0o644),
                (0o700, 0o22, 0o755, 0o644)]:  # The last one is private at its root.
            with self.subTest(rights=oct(rights)):
                self.share = self.dir / oct(rights)
                self.share.mkdir()
                self.share.chmod(rights)
                os.umask(mask)
                self.assertEqual(self.work()[0], 0)
                modes = {(path.is_dir(), path.stat().st_mode & 0o777)
                         for path in self.share.rglob("*")}
                self.assertEqual(modes, {(True, folders), (False, files)})

    def test_bands_join_whatever_filters_their_rows_use(self):
        width = 5
        rows = [bytes((x * x * 31 + y * 57) % 256 for x in range(3 * width)) for y in range(12)]
        for first in range(5):
            bands = [encode(width, rows[top:top + 6], [first, 0, 1, 2, 3, 4]) for top in (0, 6)]
            self.assertEqual(decode(bands[1]), rows[6:])
            parts = (farm.read_png(data, width, 6) for data in bands)
            self.assertEqual(decode(b"".join(farm.joined_png(parts, width, 12))), rows)

    def test_damaged_or_unexpected_images_are_refused(self):
        rows = [bytes(range(y, y + 15)) for y in range(4)]
        good = encode(5, rows, [1] * 4)
        self.assertEqual(len(farm.read_png(good, 5, 4)), 4 * 16)

        start, end = (b"IHDR", farm.png_header(5, 4)), (b"IEND", b"")

        def image(*bodies, header=start[1]):
            return png((b"IHDR", header), *((b"IDAT", body) for body in bodies), end)

        packed, bomb = zlib.compress(b"\1" * 64), zlib.compress(bytes(10**7))
        self.assertEqual(farm.read_png(image(packed), 5, 4), b"\1" * 64)
        self.assertEqual(farm.read_png(image(packed[:5], b"", packed[5:], b""), 5, 4), b"\1" * 64)
        bad = [good[:size] for size in range(len(good))]
        bad += [good[:i] + bytes([good[i] ^ 1]) + good[i + 1:] for i in range(len(good))]
        bad += [good + b"x", b"x" + good, image(packed[:-1]), image(zlib.compress(b"\1" * 63)),
                image(bomb), image(*(bytes([byte]) for byte in bomb)),
                image(zlib.compress(b"\5" * 64)), image(),
                image(packed, header=struct.pack(">IIBBBBB", 5, 4, 8, 6, 0, 0, 0)),
                image(packed, header=struct.pack(">IIBBBBB", 5, 4, 8, 2, 0, 0, 1)),
                encode(4, [row[:12] for row in rows], [1] * 4), png(), png(start), png(end),
                png((b"IDAT", packed), end), png(start, start, (b"IDAT", packed), end),
                png(start, (b"tEXt", b""), (b"IDAT", packed), end), png(start, (b"IDAT", packed)),
                png(start, (b"IDAT", packed), end, end),
                # Something after the end of the image data or inside the end of the file.
                image(packed + b"x"), image(packed, b"x"), image(packed, b"", b"x"),
                image(packed, packed), png(start, (b"IDAT", packed), (b"IEND", b"x"))]
        tracemalloc.start()
        self.addCleanup(tracemalloc.stop)
        for data in bad:
            with self.assertRaises(farm.Failed):
                farm.read_png(data, 5, 4)
        self.assertLess(tracemalloc.get_traced_memory()[1], 10**6)


if __name__ == "__main__":
    unittest.main()
