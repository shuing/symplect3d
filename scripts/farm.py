#!/usr/bin/env python3
"""Render one sequence on several machines that share a folder.

  plan    write a manifest: the settings and the list of jobs (frames, or bands of frames)
  work    take free jobs of a manifest, render them and put the results into the folder
  status  count the finished, claimed and failed jobs and estimate the time left
  check   compare the results with their hashes and return broken ones to the queue
  join    check the results again and write the finished frames, with their bands joined

There is no server. Whoever creates the claim file of a job first renders it. See
docs/distributed-rendering.md.
Exit codes: 0 success, 1 a job, a check or the renderer failed, 2 invalid arguments, an
invalid manifest or an unsafe folder."""

import argparse
import collections
import errno
import hashlib
import io
import json
import math
import os
import platform
import random
import re
import secrets
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib

FORMAT = 1
PASSES = {"beauty": ["beauty"], "clay": ["clay"], "both": ["beauty", "clay"],
          "split": ["split"], "timeline": ["timeline"]}
# The limits of the renderer. A manifest beyond them is refused before anything runs.
MAX_SIDE = 32_768
MAX_PIXELS = 67_108_864
MAX_SAMPLES = 16_777_216
MAX_U32 = 2**32 - 1
MAX_JOBS = 100_000
MAX_MANIFEST = 32 * 2**20  # bytes
MAX_MARK = 64 * 2**10  # bytes
BLOCK = 2**20  # bytes of a file that are in memory at once

# Seconds between two signs of life. Syncthing holds back a file that changes every 10 s for up
# to a minute, and that looked like a dead worker.
BEAT = 30.0
MAX_BEAT = 600.0
PATIENCE = 6  # beats without a sign of life after which a job is taken over
MAX_TIMEOUT = 1e6  # seconds. Windows cannot wait longer than 49 days
RETRIES = (1, 5, 15)  # seconds to wait for a shared folder that does not answer
BAD_JOBS = 5  # different jobs that may fail in a row before the machine is suspected
SUPERSEDED = "another worker has it"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
MAX_ATTEMPT = 999_999  # of a job. The names of the marks have room for six digits
MARK = re.compile(r"(f\d{4,10}y\d{4,5})\.([1-9]\d{0,5})\.(claim|done|failed|released|returned)",
                  re.ASCII)

Job = collections.namedtuple("Job", "frame first_row rows")
Status = collections.namedtuple("Status", "state attempt failures")


class Refused(Exception):
    """The arguments, the manifest or the folder are not acceptable."""


class Failed(Exception):
    pass


class Unreachable(Failed):
    """The shared folder does not answer. No job is to blame."""


# The manifest. It may come from someone else, so it holds numbers and a few checked names,
# but no command, no path and no file name.

def fields(value, names, what):
    if type(value) is not dict or set(value) != set(names):
        raise Refused(f"{what} must have exactly these fields: {', '.join(sorted(names))}")


def integer(value, low, high, what):
    # In Python True is an int, and 1.0 would reach the renderer as another argument.
    if type(value) is not int or not low <= value <= high:
        raise Refused(f"{what} must be an integer from {low} to {high}")
    return value


def string(value, pattern, what):
    if type(value) is not str or not re.fullmatch(pattern, value):
        raise Refused(f"{what} is missing or not acceptable")
    return value


def check_render(render):
    fields(render, ["fps", "height", "pass", "samples", "scene", "shutter", "width"], "render")
    string(render["scene"], r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", "scene")
    string(render["pass"], "|".join(PASSES), "pass")
    width = integer(render["width"], 1, MAX_SIDE, "width")
    height = integer(render["height"], 1, MAX_SIDE, "height")
    if width * height > MAX_PIXELS:
        raise Refused(f"width times height must be at most {MAX_PIXELS}")
    # The timeline is 30 seconds long, and the renderer counts its frames in 32 bits.
    integer(render["fps"], 1, MAX_U32 // 30 if render["pass"] == "timeline" else MAX_U32, "fps")
    integer(render["samples"], 1, MAX_SAMPLES, "samples")
    if render["shutter"] is not None and 360 % integer(render["shutter"], 1, 360, "shutter"):
        raise Refused("shutter must divide 360")


def check_last_frame(render, last):
    """The limits of the renderer that depend on the frame number."""
    if render["shutter"] is not None:
        moments = render["samples"] * (360 // render["shutter"])
        if max(last * moments + render["samples"] - 1, render["fps"] * moments) > MAX_U32:
            raise Refused("frame or fps times samples and shutter is too large")
    if render["pass"] == "timeline" and last >= 30 * render["fps"]:
        raise Refused(f"the timeline pass has the frames 0 to {30 * render['fps'] - 1}")


def check_jobs(jobs, height):
    """The bands of a frame follow each other, so every pixel belongs to exactly one job."""
    if type(jobs) is not list or not 1 <= len(jobs) <= MAX_JOBS:
        raise Refused(f"jobs must be a list of 1 to {MAX_JOBS} jobs")
    checked, frame, row = [], -1, height
    for value in jobs:
        fields(value, ["first_row", "frame", "rows"], "a job")
        if row == height:
            frame, row = integer(value["frame"], frame + 1, MAX_U32, "the next frame"), 0
        integer(value["frame"], frame, frame, "the frame of the next band")
        integer(value["first_row"], row, row, "first_row of the next band")
        rows = integer(value["rows"], 1, height - row, "rows")
        checked.append(Job(frame, row, rows))
        row += rows
    if row != height:
        raise Refused(f"the last band of frame {frame} is missing")
    return checked


def check_reference(reference, render):
    fields(reference, ["files", "frame", "region"], "reference")
    integer(reference["frame"], 0, MAX_U32, "the reference frame")
    region = reference["region"]
    if type(region) is not list or len(region) != 4:
        raise Refused("the reference region must be a list of four numbers")
    x = integer(region[0], 0, render["width"] - 1, "x of the reference region")
    y = integer(region[1], 0, render["height"] - 1, "y of the reference region")
    integer(region[2], 1, render["width"] - x, "the width of the reference region")
    integer(region[3], 1, render["height"] - y, "the height of the reference region")
    fields(reference["files"], outputs(render), "the reference files")
    for value in reference["files"].values():
        string(value, "[0-9a-f]{64}", "a reference hash")


def unique(pairs):
    # Of two values for one name a reader could see one and the script use the other.
    if len({name for name, _ in pairs}) != len(pairs):
        raise ValueError("a field appears twice")
    return dict(pairs)


def short_integer(digits):
    # The time to convert a number grows with the square of its length.
    if len(digits) > 20:
        raise ValueError("a number is too long")
    return int(digits)


class Manifest:
    """The settings of a sequence and the list of its jobs, with every value checked."""

    def __init__(self, data):
        try:
            value = json.loads(data, object_pairs_hook=unique, parse_int=short_integer)
        except (ValueError, RecursionError) as error:
            raise Refused(f"the manifest is not valid JSON: {error}") from None
        fields(value, ["attempts", "format", "jobs", "reference", "render", "renderer"],
               "the manifest")
        integer(value["format"], FORMAT, FORMAT, "format")
        self.attempts = integer(value["attempts"], 1, 100, "attempts")
        self.renderer = string(value["renderer"], "[ -~]{1,80}", "renderer")
        self.render, self.reference = value["render"], value["reference"]
        check_render(self.render)
        check_reference(self.reference, self.render)
        self.jobs = check_jobs(value["jobs"], self.render["height"])
        check_last_frame(self.render, max(self.jobs[-1].frame, self.reference["frame"]))
        self.value = value
        # Of the content instead of the file, so that other line ends do not make a new queue.
        self.digest = hashlib.sha256(self.dump().encode()).hexdigest()

    def dump(self):
        """The same bytes for the same content, with one job per line."""
        head = {name: value for name, value in self.value.items() if name != "jobs"}
        jobs = ",\n".join("    " + json.dumps(job, sort_keys=True) for job in self.value["jobs"])
        head = json.dumps(head, indent=2, sort_keys=True).removesuffix("\n}")
        return f'{head},\n  "jobs": [\n{jobs}\n  ]\n}}\n'

    @classmethod
    def load(cls, path):
        try:
            with open(path, "rb") as file:
                data = file.read(MAX_MANIFEST + 1)
        except OSError as error:
            raise Refused(f"cannot read the manifest: {error}") from None
        if len(data) > MAX_MANIFEST:
            raise Refused(f"the manifest is larger than {MAX_MANIFEST} bytes")
        return cls(data)

    def region(self, job):
        return [0, job.first_row, self.render["width"], job.rows]


def outputs(render):
    return [f"{kind}.png" for kind in PASSES[render["pass"]]] + ["qa.json"]


def job_name(job):
    return f"f{job.frame:04d}y{job.first_row:04d}"


def render_arguments(render, frame, region, out):
    """The only command this script runs: numbers and checked names in a fixed form."""
    arguments = ["render", "--scene", render["scene"], "--pass", render["pass"]]
    for name in ("width", "height", "fps", "samples", "shutter"):
        if render[name] is not None:
            arguments += [f"--{name}", str(render[name])]
    arguments += ["--frame", str(frame)]
    if region != [0, 0, render["width"], render["height"]]:
        arguments += ["--region", ",".join(str(number) for number in region)]
    return arguments + ["--out", out, "--qa-json", os.path.join(out, "qa.json")]


# The renderer.

def renderer_command(binary):
    return [binary]


def stop(process):
    if process.poll() is None:
        process.kill()
        process.wait()


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(BLOCK):
            digest.update(block)
    return digest.hexdigest()


class Renderer:
    """The program of this machine. Its path comes from the command line, never from a manifest."""

    def __init__(self, binary, threads=None, timeout=None):
        self.binary = os.path.abspath(binary)
        if not os.path.isfile(self.binary):
            raise Refused(f"--binary {binary} is not a file")
        self.command = renderer_command(self.binary)
        self.environment = dict(os.environ)
        if threads:
            self.environment["RAYON_NUM_THREADS"] = str(threads)
        self.timeout, self.proven = timeout, None

    def identity(self):
        try:
            info = os.stat(self.binary)
        except OSError as error:
            raise Failed(f"cannot find the renderer: {error}") from None
        return info.st_ino, info.st_size, info.st_mtime_ns

    def version(self):
        try:
            done = subprocess.run([*self.command, "--version"], capture_output=True, timeout=60,
                                  stdin=subprocess.DEVNULL, env=self.environment)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise Failed(f"cannot run the renderer: {error}") from None
        return done.stdout.decode("utf-8", "replace").strip()

    def start(self, render, frame, region, out):
        with open(os.path.join(out, "stderr.txt"), "wb") as errors:
            try:
                return subprocess.Popen(
                    [*self.command, *render_arguments(render, frame, region, out)],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors,
                    env=self.environment)
            except OSError as error:
                raise Failed(f"cannot run the renderer: {error.strerror}") from None

    def results(self, code, render, frame, out):
        """The paths of the files of a render that ended with `code`, by their output name."""
        if code != 0:
            with open(os.path.join(out, "stderr.txt"), "rb") as file:
                file.seek(max(0, os.fstat(file.fileno()).st_size - 2000))
                said = file.read(2000).decode("utf-8", "replace")
            raise Failed(f"exit code {code}: {' '.join(said.replace(out, '').split())}")
        found = {}
        for name in outputs(render):
            kind, extension = os.path.splitext(name)
            path = os.path.join(out, f"{kind}_{frame:04d}.png" if extension == ".png" else name)
            if not os.path.isfile(path):
                raise Failed(f"the renderer wrote no {name}")
            found[name] = path
        return found

    def hashes(self, render, frame, region):
        """Render a region and return the hash of each file."""
        with tempfile.TemporaryDirectory(prefix="farm-") as out:
            process = self.start(render, frame, region, out)
            try:
                code = process.wait(self.timeout)
            except subprocess.TimeoutExpired:
                raise Failed(f"no result after {self.timeout:g} s for region "
                             f"{','.join(map(str, region))} of frame {frame}") from None
            finally:
                stop(process)
            files = self.results(code, render, frame, out)
            return {name: file_hash(path) for name, path in files.items()}

    def prove(self, manifest):
        """Fail unless this machine renders the reference region with the same bytes."""
        # A new build that replaces the program during a long sequence is proven again.
        identity = self.identity()
        if identity == self.proven:
            return
        version = self.version()
        if version != manifest.renderer:
            raise Failed(f"the manifest needs {manifest.renderer!r}, but this is {version!r}")
        reference = manifest.reference
        ours = self.hashes(manifest.render, reference["frame"], reference["region"])
        wrong = [name for name in ours if ours[name] != reference["files"][name]]
        if wrong:
            raise Failed(f"this machine gives another {' and '.join(wrong)} for the reference "
                         "region, so its frames would not match the others")
        self.proven = identity


# The shared folder. The names of its files tell the state of every job:
#   marks/<job>.<attempt>.claim     a worker renders it and changes the claim regularly
#   marks/<job>.<attempt>.done      the results are complete. Holds their hashes
#   marks/<job>.<attempt>.failed    the renderer failed, or its worker gave no sign of life
#   marks/<job>.<attempt>.released  the worker was stopped and gave the job back
#   marks/<job>.<attempt>.returned  `check` declared this attempt and those before it void
#   results/<job>.<attempt>.<file>  an image or a QA report
# Nothing is removed, and only the owner of a claim changes it. A job goes on under the next
# attempt number, so two workers can never remove or overwrite each other's marks.
#
# The worker of an attempt that was given up may only have been slow. Before the next attempt
# begins, a folder therefore takes the name of the `done` mark of the one before. A file cannot
# replace a folder, nor a folder a file, so a job never has two results that count.

def is_link(info):
    # A junction of Windows leads elsewhere like a symbolic link, but Python does not call it
    # one. This bit is set for everything that stands for another name.
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_reparse_tag", 0) & 0x20000000)


def refuse_link(path):
    info = os.lstat(path)
    if is_link(info) or not stat.S_ISDIR(info.st_mode):
        raise Refused(f"{path} is a link or not a folder")


def kind_of(path):
    """The type of what has this name, or None if nothing has it. An error is neither of these
    and goes to the caller, or a job without a result could count as done."""
    try:
        return stat.S_IFMT(os.lstat(path).st_mode)
    except FileNotFoundError:
        return None


def is_folder(entry):
    """Whether an entry of a listing is a folder. A link to one is not, since a file can still
    replace it."""
    # Most listings contain the type. To ask for that of each name takes long on a network.
    if entry.is_dir(follow_symlinks=False):
        return True
    if not entry.is_file(follow_symlinks=False):
        # Neither: ask again, since a name that was gone for a moment may be back, and as a
        # folder. One that stays gone is an error.
        return stat.S_ISDIR(os.lstat(entry.path).st_mode)
    return False


def replace(source, target):
    # On Windows a virus scanner or a sync tool can hold a new file for a moment.
    for wait in (0.05, 0.2, 1, None):
        try:
            return os.replace(source, target)
        except PermissionError:
            if wait is None or os.name != "nt":
                raise
            time.sleep(wait)


def write_whole(target, blocks):
    """Write a file under a temporary name and then give it its final name."""
    folder, name = os.path.split(target)
    temporary = os.path.join(folder, f"~{name}.{secrets.token_hex(4)}.tmp")
    digest, size = hashlib.sha256(), 0
    try:
        # Nobody can put a link in the way of a random name, and a rename replaces one.
        with open(temporary, "xb") as file:
            for block in blocks:
                file.write(block)
                digest.update(block)
                size += len(block)
            file.flush()
            os.fsync(file.fileno())
        replace(temporary, target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return {"bytes": size, "sha256": digest.hexdigest()}


def open_regular(path):
    """Open a file to read it, but nothing that leads elsewhere or blocks."""
    if stat.S_ISREG(os.lstat(path).st_mode):  # Windows has no O_NOFOLLOW.
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
        file = os.fdopen(os.open(path, flags), "rb")
        if stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            return file
        file.close()
    raise OSError(errno.EINVAL, "it is not a file")


def read_mark(path):
    """The content of a small file, or nothing."""
    try:
        with open_regular(path) as file:
            return file.read(MAX_MARK)
    except OSError:
        return b""


def parse_mark(data):
    """The fields of a mark, without the control characters that a terminal would obey."""
    try:
        value = json.loads(data)
    except (ValueError, RecursionError):
        value = None
    if type(value) is not dict:
        return {}
    return {name: "".join(filter(str.isprintable, field)) if type(field) is str else field
            for name, field in value.items()}


def positive(value, high):
    """The number, or None for anything else that a damaged mark may hold."""
    return value if type(value) in (int, float) and 0 < value <= high else None


def patiently(action, *arguments):
    """Try again for a while when the shared folder does not answer."""
    for wait in (*RETRIES, None):
        try:
            return action(*arguments)
        except OSError as error:
            if wait is None:
                raise Unreachable(f"cannot use the shared folder: {error}") from None
            time.sleep(wait)


class Folder:
    """The queue of one manifest inside the shared folder."""

    def __init__(self, root, manifest):
        # The root is the user's choice and may be a link. Nothing below it may be one.
        root = os.path.realpath(root)
        if not os.path.isdir(root):
            # A share that is not mounted must not turn into a local folder.
            raise Refused(f"--folder {root} does not exist")
        self.manifest, self.root = manifest, root
        self.base = os.path.join(root, f"farm-{manifest.digest[:16]}")
        self.marks = os.path.join(self.base, "marks")
        self.files = os.path.join(self.base, "results")
        self.index = {job_name(job): index for index, job in enumerate(manifest.jobs)}

    def create(self):
        # Whoever may use the shared folder may use the queue, whatever the umask of this user.
        # From now on this process writes only there and into private directories.
        mask = os.umask(0)
        os.umask(mask & ~os.stat(self.root).st_mode)
        for path in (self.base, self.marks, self.files):
            try:
                os.mkdir(path)
            except FileExistsError:
                pass
            refuse_link(path)  # Before anything is created inside.

    def guard(self):
        """Refuse to write where a link would lead to another place."""
        for path in (self.base, self.marks, self.files):
            refuse_link(path)

    def mark(self, job, attempt, kind):
        return os.path.join(self.marks, f"{job_name(job)}.{attempt}.{kind}")

    def result(self, job, attempt, name):
        return os.path.join(self.files, f"{job_name(job)}.{attempt}.{name}")

    def write_mark(self, job, attempt, kind, content):
        self.guard()
        data = json.dumps(content, sort_keys=True).encode() + b"\n"
        write_whole(self.mark(job, attempt, kind), [data])

    def publish(self, job, attempt, paths, about):
        """Copy the files of a finished job into the folder, and its mark as the last one.
        Returns False if the attempt was closed in the meantime."""
        self.guard()
        entries = {}
        for name, path in paths.items():
            self.check_size(job, name, os.path.getsize(path))  # Or `check` always returns it.
            with open(path, "rb") as source:
                entries[name] = write_whole(self.result(job, attempt, name),
                                            iter(lambda: source.read(BLOCK), b""))
        try:
            self.write_mark(job, attempt, "done", {**about, "files": entries})
        except OSError:
            if kind_of(self.mark(job, attempt, "done")) != stat.S_IFDIR:
                raise
            return False
        return True

    def close(self, job, attempt):
        """Keep an attempt that was given up from getting a result after all.
        Returns False if it already has one that counts."""
        self.guard()
        place = self.mark(job, attempt, "done")
        try:
            os.mkdir(place)
        except FileExistsError:
            return (kind_of(place) == stat.S_IFDIR
                    or kind_of(self.mark(job, attempt, "returned")) is not None)
        return True

    def over(self, job, attempt):
        """Whether an attempt has a result or is closed."""
        return kind_of(self.mark(job, attempt, "done")) is not None

    def board(self):
        """The status of every job, from the names of its marks."""
        found = [{} for _ in self.manifest.jobs]
        if kind_of(self.marks) is not None:  # Before the first worker there is no folder.
            with os.scandir(self.marks) as entries:
                for entry in entries:
                    match = MARK.fullmatch(entry.name)
                    if match and match[1] in self.index:
                        kind = "closed" if match[3] == "done" and is_folder(entry) else match[3]
                        found[self.index[match[1]]].setdefault(int(match[2]), set()).add(kind)
        return [self.status(marks) for marks in found]

    def status(self, marks):
        void = max((attempt for attempt, kinds in marks.items() if "returned" in kinds), default=0)
        last = max(marks, default=0)
        failures = sum(attempt > void and "released" not in kinds
                       for attempt, kinds in marks.items())
        if last > void:
            if "done" in marks[last]:
                return Status("done", last, 0)
            # The folder is enough. A listing may miss the mark that tells why it is there.
            if not marks[last] & {"failed", "released", "closed"}:
                return Status("working", last, failures - 1)
        spent = failures >= self.manifest.attempts or last >= MAX_ATTEMPT
        return Status("failed" if spent else "free", last, failures)

    def record(self, job, attempt):
        """What the worker wrote about a finished job."""
        value = parse_mark(read_mark(self.mark(job, attempt, "done")))
        files = value.get("files")
        if (type(files) is not dict or set(files) != set(outputs(self.manifest.render))
                or not all(type(entry) is dict and type(entry.get("bytes")) is int
                           and type(entry.get("sha256")) is str for entry in files.values())):
            raise Failed("the record of its hashes is damaged")
        return value

    def check_size(self, job, name, size):
        """Fail if a result is larger than the renderer can have written it."""
        limit = MAX_MARK
        if name != "qa.json":
            # The worst case of deflate is 9 bits for a byte.
            limit += job.rows * (1 + 3 * self.manifest.render["width"]) * 9 // 8
        if size > limit:
            raise Failed(f"{name} is larger than {limit} bytes")

    def blocks(self, job, attempt, name):
        """The bytes of a result, piece by piece. Fails after the last one if they do not match
        the recorded hash."""
        entry, digest = self.record(job, attempt)["files"][name], hashlib.sha256()
        left = entry["bytes"]
        self.check_size(job, name, left)  # A wrong record may fit a file that is just as wrong.
        try:
            with open_regular(self.result(job, attempt, name)) as file:
                if os.fstat(file.fileno()).st_size != left:
                    raise Failed(f"{name} is not a file of the recorded size")
                while block := file.read(min(BLOCK, left)):
                    left -= len(block)
                    digest.update(block)
                    yield block
        except OSError as error:
            raise Failed(f"{name} cannot be read: {error.strerror}") from None
        if digest.hexdigest() != entry["sha256"]:
            raise Failed(f"{name} does not match its hash")

    def verify(self, job, attempt, name):
        for _ in self.blocks(job, attempt, name):
            pass

    def read(self, job, attempt, name):
        data = bytearray()  # Joining a list of blocks would need twice the memory.
        for block in self.blocks(job, attempt, name):
            data += block
        return data


class Claim:
    """Shows that a worker renders a job. The content changes with every beat."""

    def __init__(self, folder, job, attempt, worker):
        self.folder, self.job, self.attempt, self.worker = folder, job, attempt, worker
        self.path = folder.mark(job, attempt, "claim")
        self.beats = 0

    def content(self):
        self.beats += 1
        return json.dumps({"beat": self.beats, "every": self.worker.every,
                           "finished": self.worker.finished, "seconds": self.worker.seconds,
                           "worker": self.worker.name}, sort_keys=True).encode() + b"\n"

    def take(self):
        """Create the claim. Only one worker succeeds, and none if the job is done after all."""
        if self.attempt > 1 and not self.folder.close(self.job, self.attempt - 1):
            return False
        self.folder.guard()
        try:
            with open(self.path, "xb") as file:
                file.write(self.content())
        except FileExistsError:
            return False
        return True

    def beat(self):
        """Give a sign of life. Returns False when somebody else has the job."""
        mine = self.worker.name
        try:
            if self.folder.over(self.job, self.attempt):
                return False
            self.folder.guard()
            if is_link(os.lstat(self.path)):
                return False  # Windows has no O_NOFOLLOW.
            flags = os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
            with os.fdopen(os.open(self.path, flags), "r+b") as file:
                if os.fstat(file.fileno()).st_nlink > 1:
                    return False  # A hard link. The file may belong to another folder.
                # A sync tool lets two machines create the same claim and keeps one of them.
                if parse_mark(file.read(MAX_MARK)).get("worker", mine) != mine:
                    return False
                file.seek(0)
                file.write(self.content())
                file.truncate()
        except (OSError, Refused):
            pass  # The folder may answer again at the next beat. Publishing refuses a link.
        return True


class Watch:
    """Tells which claims have stopped changing.

    Times from another machine, inside a file or as its date, are never compared with the clock
    of this one. All that counts is how long the content stays the same while we look."""

    def __init__(self, clock):
        self.clock = clock
        self.seen = {}

    def silent(self, path):
        content, now = read_mark(path), self.clock()
        digest = hashlib.sha256(content).digest()
        before, since = self.seen.get(path, (None, now))
        if digest != before:
            self.seen[path] = digest, now
            return False
        every = positive(parse_mark(content).get("every"), MAX_BEAT) or BEAT
        return now - since > PATIENCE * every


# The worker.

class Worker:
    def __init__(self, manifest, folder, renderer, name=None, every=BEAT, clock=time.monotonic):
        self.manifest, self.folder, self.renderer = manifest, folder, renderer
        self.every, self.clock = every, clock
        # No host or user name, because the folder and its marks may be passed on.
        system = f"{platform.system()}-{platform.machine()}".lower()
        self.name = f"{name or re.sub('[^a-z0-9]+', '-', system)}-{secrets.token_hex(4)}"
        self.watch = Watch(clock)
        self.finished, self.seconds = 0, 0.0  # of the jobs of this worker
        self.rendering, self.waiting = 0.0, 0.0
        self.tried = set()
        self.following = None
        self.bad = set()

    def run(self):
        """Render free jobs until every job is done or has failed for good."""
        self.renderer.prove(self.manifest)
        patiently(self.folder.create)
        self.say(f"{len(self.manifest.jobs)} jobs in {self.folder.base}")
        began = self.clock()
        while True:
            self.renderer.prove(self.manifest)  # Does nothing unless the program changed.
            board = patiently(self.folder.board)
            if self.close_silent(board):
                continue
            index = self.pick(board)
            if index is not None:
                self.render(index, board[index].attempt + 1)
            elif any(status.state in ("free", "working") for status in board):
                # The worker of the last job may vanish. Then the job becomes free again.
                since = self.clock()
                time.sleep(min(self.every / 2, 2))
                self.waiting += self.clock() - since
                self.tried.clear()  # The folder should list those claims by now, or lost them.
            else:
                break
        sharing = self.clock() - began - self.rendering - self.waiting
        self.say(f"{self.finished} jobs, {self.rendering:.2f} s rendering, {sharing:.2f} s "
                 f"sharing, {self.waiting:.2f} s waiting")
        return board

    def say(self, message):
        print(f"{self.name}: {message}", flush=True)

    def close_silent(self, board):
        """Mark the attempts of workers that vanished as failed, which frees their jobs."""
        closed = False
        for job, status in zip(self.manifest.jobs, board):
            if status.state == "working":
                path = self.folder.mark(job, status.attempt, "claim")
                if self.watch.silent(path):
                    owner = parse_mark(read_mark(path)).get("worker", "its worker")
                    self.say(f"{job_name(job)}: no sign of life from {owner}")
                    patiently(self.folder.write_mark, job, status.attempt, "failed",
                              {"reason": f"no sign of life from {owner}", "worker": self.name})
                    closed = True
        return closed

    def pick(self, board):
        """The next job in the list, or a random one. Workers that start together, or do not
        see each other's claims at once, then seldom choose the same job."""
        # A folder may still list a job as free whose claim we already failed to create.
        free = {index: status.failures for index, status in enumerate(board)
                if status.state == "free" and (index, status.attempt + 1) not in self.tried}
        # A failed job waits until the others had their turn.
        fewest = min(free.values(), default=0)
        if free.get(self.following) == fewest:
            return self.following
        choice = [index for index, failures in free.items() if failures == fewest]
        return random.choice(choice) if choice else None

    def render(self, index, attempt):
        job = self.manifest.jobs[index]
        self.tried.add((index, attempt))
        claim = Claim(self.folder, job, attempt, self)
        if not patiently(claim.take):
            return  # Another worker was faster.
        self.following = index + 1
        try:
            self.say(f"{job_name(job)}: {self.attempt(job, attempt, claim)}")
            self.bad.clear()
        except Unreachable:
            raise
        except (Failed, OSError) as error:  # What the folder raises arrives as Unreachable.
            self.say(f"{job_name(job)}: attempt {attempt} failed: {error}")
            # The folder gets no local path.
            reason = error.strerror if isinstance(error, OSError) else str(error)
            patiently(self.folder.write_mark, job, attempt, "failed",
                      {"reason": reason, "worker": self.name})
            self.bad.add(index)
            if len(self.bad) >= BAD_JOBS:
                # A machine with a full disk would otherwise use up the attempts of every job.
                raise Failed(f"{BAD_JOBS} different jobs in a row failed on this machine, so it "
                             "may be the cause and takes no more") from None
        except KeyboardInterrupt:
            self.folder.write_mark(job, attempt, "released", {"worker": self.name})
            raise

    def attempt(self, job, attempt, claim):
        """Render a claimed job and publish its files. Returns what to tell the user."""
        began, ended, lost = self.clock(), threading.Event(), threading.Event()
        with tempfile.TemporaryDirectory(prefix="farm-", ignore_cleanup_errors=True) as out:
            process = self.renderer.start(self.manifest.render, job.frame,
                                          self.manifest.region(job), out)
            try:
                threading.Thread(target=self.keep_alive, args=(claim, process, ended, lost),
                                 daemon=True).start()
                # Here and not in the thread, which waits as long as the shared folder hangs.
                try:
                    code = process.wait(self.renderer.timeout)
                except subprocess.TimeoutExpired:
                    code = None
                    stop(process)
                rendered = self.clock() - began
                self.rendering += rendered
                if lost.is_set() or patiently(self.folder.over, job, attempt):
                    return SUPERSEDED
                if code is None:
                    raise Failed(f"no result after {self.renderer.timeout:g} s")
                paths = self.renderer.results(code, self.manifest.render, job.frame, out)
                if not patiently(self.folder.publish, job, attempt, paths,
                                 {"seconds": round(rendered, 3), "worker": self.name}):
                    return SUPERSEDED
            finally:
                ended.set()
                stop(process)
        self.finished += 1
        self.seconds += self.clock() - began
        return f"{rendered:.2f} s"

    def keep_alive(self, claim, process, ended, lost):
        """Renew the claim until the job ends, and stop a render that is no longer needed."""
        while not ended.wait(self.every):
            if not claim.beat():
                lost.set()
                return process.kill()


# PNG files, in the one form that the renderer writes: RGB, 8 bits, not interlaced.

def png_chunk(kind, body):
    return b"".join([struct.pack(">I", len(body)), kind, body,
                     struct.pack(">I", zlib.crc32(body, zlib.crc32(kind)))])


def png_header(width, height):
    return struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)


def png_chunks(data):
    """The kind and the body of each chunk of a PNG."""
    if not data.startswith(PNG_SIGNATURE):
        return
    data, at = memoryview(data), len(PNG_SIGNATURE)
    while at < len(data):
        try:
            size, kind = struct.unpack_from(">I4s", data, at)
            body = data[at + 8:at + 8 + size]
            code, = struct.unpack_from(">I", data, at + 8 + size)
        except struct.error:
            raise Failed("the PNG is cut off") from None
        if code != zlib.crc32(body, zlib.crc32(kind)):
            raise Failed("a chunk is damaged")
        yield kind, body
        at += 12 + size


def read_png(data, width, height):
    """The rows of a PNG, still filtered: one byte for the filter and then the pixels."""
    form = f"not an RGB image of {width}x{height} in the form of the renderer"
    chunks = png_chunks(data)
    if next(chunks, None) != (b"IHDR", png_header(width, height)):
        raise Failed(form)
    size, rows, unpack, chunk = height * (1 + 3 * width), bytearray(), zlib.decompressobj(), None
    try:
        for chunk in chunks:
            if chunk[0] != b"IDAT" or len(rows) > size:
                break
            # One byte more than expected is enough to notice an image that would fill the memory.
            rows += unpack.decompress(chunk[1], size + 1 - len(rows))
            if unpack.unused_data:
                raise Failed("the image data goes on after its end")
    except zlib.error as error:
        raise Failed(f"the image data is damaged: {error}") from None
    if chunk != (b"IEND", b"") or next(chunks, None):
        raise Failed(form)
    if len(rows) != size or not unpack.eof or max(rows[::1 + 3 * width]) > 4:
        raise Failed("the image data does not fit the size of the image")
    return rows


def without_row_above(row):
    """Filter the first row of a band so that it does not depend on the row above.

    The renderer filtered it as the first row of an image, where the row above counts as zero.
    All other rows of the band have their own row above them in the joined image, too."""
    kind = row[0]
    if kind == 2:  # Up: adds nothing.
        return b"\0" + row[1:]
    if kind == 4:  # Paeth: with zeros above it predicts the left pixel, as Sub does.
        return b"\1" + row[1:]
    if kind == 3:  # Average: half of the left pixel.
        row = bytearray(row)
        row[0] = 0
        for i in range(4, len(row)):
            row[i] = (row[i] + row[i - 3] // 2) & 255
        return bytes(row)
    return row


def joined_png(bands, width, height):
    """One PNG, piece by piece, from the rows of each band, from the top to the bottom."""
    pack, stride = zlib.compressobj(), 1 + 3 * width
    yield PNG_SIGNATURE + png_chunk(b"IHDR", png_header(width, height))
    for rows in bands:
        rows[:stride] = without_row_above(rows[:stride])
        for at in range(0, len(rows), BLOCK):
            if packed := pack.compress(rows[at:at + BLOCK]):
                yield png_chunk(b"IDAT", packed)
        del rows  # Before the next band is read.
    yield png_chunk(b"IDAT", pack.flush()) + png_chunk(b"IEND", b"")


# The commands.

def plan(args):
    render = {"fps": args.fps, "height": args.height, "pass": args.passes, "samples": args.samples,
              "scene": args.scene, "shutter": args.shutter, "width": args.width}
    check_render(render)
    integer(args.bands, 1, args.height, "--bands")
    integer(args.frames, 1, MAX_JOBS // args.bands, "--frames")
    integer(args.frame, 0, MAX_U32 + 1 - args.frames, "--frame")
    check_last_frame(render, args.frame + args.frames - 1)
    edges = [args.height * i // args.bands for i in range(args.bands + 1)]
    jobs = [{"first_row": top, "frame": frame, "rows": bottom - top}
            for frame in range(args.frame, args.frame + args.frames)
            for top, bottom in zip(edges, edges[1:])]
    # A column in the middle crosses the sky, the horizon and the ground of a landscape.
    wide = min(args.width, max(8, args.width // 120))
    region = [(args.width - wide) // 2, 0, wide, args.height]
    renderer = Renderer(args.binary)
    manifest = Manifest(json.dumps({
        "attempts": args.attempts, "format": FORMAT, "jobs": jobs, "render": render,
        "renderer": renderer.version(),
        "reference": {"files": renderer.hashes(render, args.frame, region),
                      "frame": args.frame, "region": region}}))
    if args.out == "-":
        sys.stdout.write(manifest.dump())
    else:
        write_whole(args.out, [manifest.dump().encode()])
        print(f"{args.out}: {len(jobs)} jobs for {manifest.renderer}")
    return 0


def work(args):
    manifest = Manifest.load(args.manifest)
    folder = Folder(args.folder, manifest)
    worker = Worker(manifest, folder, Renderer(args.binary, args.threads, args.timeout),
                    args.name, args.beat)

    def interrupt(*_):
        raise KeyboardInterrupt

    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        number = getattr(signal, name, None)
        # Under nohup the worker goes on after its terminal has closed.
        if number and signal.getsignal(number) != signal.SIG_IGN:
            signal.signal(number, interrupt)
    board = worker.run()
    failed = [job_name(job) for job, status in zip(manifest.jobs, board)
              if status.state == "failed"]
    if failed:
        times = f"{manifest.attempts} times"
        if any(status.attempt >= MAX_ATTEMPT for status in board):
            times += f" or reached attempt {MAX_ATTEMPT}, the last one,"
        raise Failed(f"{len(failed)} jobs failed {times} and were skipped: "
                     f"{', '.join(failed[:10])}")
    return 0


def status(args):
    manifest = Manifest.load(args.manifest)
    folder = Folder(args.folder, manifest)
    board = list(zip(manifest.jobs, patiently(folder.board)))
    count = collections.Counter(entry.state for _, entry in board)
    claims, failures, speed = [], [], 0
    for job, entry in board:
        if entry.state == "working":
            claim = parse_mark(read_mark(folder.mark(job, entry.attempt, "claim")))
            claims.append({"beat": claim.get("beat"), "job": job_name(job),
                           "worker": claim.get("worker")})
            finished = positive(claim.get("finished"), MAX_JOBS)
            seconds = positive(claim.get("seconds"), 1e12)
            speed += finished / seconds if finished and seconds else 0
        elif entry.state == "failed":
            mark = parse_mark(read_mark(folder.mark(job, entry.attempt, "failed")))
            failures.append({"job": job_name(job), "reason": mark.get("reason")})
    # A claimed job is half finished on average.
    left = (count["free"] + count["working"] / 2) / speed if speed else None
    if count["free"] + count["working"] == 0:
        left = 0
    if args.json:
        print(json.dumps({"claims": claims, "done": count["done"], "failed": count["failed"],
                          "failures": failures, "free": count["free"], "jobs": len(board),
                          "seconds_left_estimate": left, "working": count["working"]},
                         indent=2, sort_keys=True))
        return 0
    print(f"{folder.base}\n{len(board)} jobs: {count['done']} done, {count['working']} in "
          f"progress, {count['failed']} failed, {count['free']} free")
    for claim in claims:
        print(f"  {claim['job']} claimed by {claim['worker']}")
    for failure in failures:
        print(f"  {failure['job']} failed: {failure['reason']}")
    if left:
        print(f"about {left / 60:.1f} min left, an estimate from the measured speed of the "
              "workers that hold a claim")
    elif left is None:
        print("no estimate yet: no worker with a claim has finished a job")
    return 0


def check(args):
    if args.again and not args.binary:
        raise Refused("--again needs --binary")
    manifest = Manifest.load(args.manifest)
    folder = Folder(args.folder, manifest)
    intact, returned = collections.defaultdict(list), 0

    def give_back(job, attempt, reason):
        patiently(folder.write_mark, job, attempt, "returned", {"reason": reason})
        print(f"{job_name(job)}: {reason}. " + ("Returned to the queue" if attempt < MAX_ATTEMPT
                                                else f"Attempt {attempt} was the last one"))

    for job, entry in zip(manifest.jobs, patiently(folder.board)):
        if entry.state == "done":
            try:
                for name in outputs(manifest.render):
                    folder.verify(job, entry.attempt, name)
                record = folder.record(job, entry.attempt)
                hashes = {name: file["sha256"] for name, file in record["files"].items()}
                intact[str(record.get("worker"))[:64]].append((job, entry.attempt, hashes))
            except Failed as error:
                give_back(job, entry.attempt, str(error))
                returned += 1
        elif (entry.state == "failed" and args.retry
              and patiently(folder.close, job, entry.attempt)):
            give_back(job, entry.attempt, "failed before")
    total = sum(len(jobs) for jobs in intact.values())
    print(f"{total} of {len(manifest.jobs)} jobs are finished and match their hashes")
    if args.again and total:
        renderer = Renderer(args.binary, args.threads, args.timeout)
        renderer.prove(manifest)
        compared = 0
        # At least one job of every worker, because one bad machine is what this looks for.
        for worker, jobs in sorted(intact.items()):
            for job, attempt, hashes in random.sample(jobs, math.ceil(args.again * len(jobs))):
                ours = renderer.hashes(manifest.render, job.frame, manifest.region(job))
                wrong = [name for name in ours if ours[name] != hashes[name]]
                compared += 1
                if wrong:
                    give_back(job, attempt, f"{' and '.join(wrong)} of {worker} differs from a "
                                            "second render")
                    returned += 1
        print(f"{compared} jobs were rendered a second time")
    return 1 if returned else 0


def join(args):
    manifest = Manifest.load(args.manifest)
    folder = Folder(args.folder, manifest)
    width, height = manifest.render["width"], manifest.render["height"]
    frames = collections.defaultdict(list)
    for job, entry in zip(manifest.jobs, patiently(folder.board)):
        frames[job.frame].append((job, entry))
    os.makedirs(args.out, exist_ok=True)
    written = 0
    for frame, bands in frames.items():
        missing = sum(entry.state != "done" for _, entry in bands)
        if missing:
            print(f"frame {frame:04d}: {missing} of {len(bands)} jobs are not finished")
            continue
        try:
            for name in outputs(manifest.render):
                kind, extension = os.path.splitext(name)
                target = os.path.join(args.out, f"{kind}_{frame:04d}{extension}")
                if len(bands) == 1:
                    job, entry = bands[0]
                    write_whole(target, folder.blocks(job, entry.attempt, name))
                elif extension == ".png":
                    # One band after the other. All of them may not fit into the memory.
                    rows = (read_png(folder.read(job, entry.attempt, name), width, job.rows)
                            for job, entry in bands)
                    write_whole(target, joined_png(rows, width, height))
                else:
                    # The report of a band says nothing about the frame.
                    for job, entry in bands:
                        folder.verify(job, entry.attempt, name)
            written += 1
        except Failed as error:
            print(f"frame {frame:04d}: {error}. Run `check` and then `work` again")
    print(f"{written} of {len(frames)} frames written to {args.out}")
    return 0 if written == len(frames) else 1


def number_in(low, high, kind=float):
    def parse(value):
        number = kind(value)
        if not low <= number <= high:
            raise ValueError
        return number
    parse.__name__ = f"number from {low} to {high},"
    return parse


def worker_name(value):
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,32}", value):
        raise ValueError
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="farm.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    sub = commands.add_parser("plan", help="write a manifest")
    sub.set_defaults(run=plan)
    sub.add_argument("--binary", required=True,
                     help="the renderer, for its version and the reference region")
    sub.add_argument("--out", required=True, help="the manifest to write, or - for standard output")
    sub.add_argument("--scene", default="sunset_pole_clouds")
    sub.add_argument("--pass", dest="passes", default="both", choices=sorted(PASSES))
    sub.add_argument("--width", type=int, default=640)
    sub.add_argument("--height", type=int, default=360)
    sub.add_argument("--fps", type=int, default=30)
    sub.add_argument("--samples", type=int, default=1)
    sub.add_argument("--shutter", type=int, help="motion blur in degrees, a divisor of 360")
    sub.add_argument("--frame", type=int, default=0, help="the first frame (default 0)")
    sub.add_argument("--frames", type=int, default=1, help="how many frames (default 1)")
    sub.add_argument("--bands", type=int, default=1,
                     help="split each frame into this many jobs (default 1, whole frames)")
    sub.add_argument("--attempts", type=int, default=3,
                     help="how often a job may fail before it is skipped (default 3)")

    def queue_command(name, run, description):
        sub = commands.add_parser(name, help=description)
        sub.set_defaults(run=run)
        sub.add_argument("manifest")
        sub.add_argument("--folder", required=True, help="the shared folder. It has to exist")
        return sub

    sub = queue_command("work", work, "render free jobs until none is left")
    sub.add_argument("--binary", required=True, help="the renderer of this machine")
    sub.add_argument("--threads", type=number_in(1, 4096, int), help="threads for the renderer")
    sub.add_argument("--name", type=worker_name,
                     help="a name for this machine in the marks (default: system and processor)")
    sub.add_argument("--beat", type=number_in(0.1, MAX_BEAT), default=BEAT,
                     help=f"seconds between two signs of life (default {BEAT:g}). Others take a "
                          f"job over after {PATIENCE} of them")
    sub.add_argument("--timeout", type=number_in(1, MAX_TIMEOUT),
                     help="seconds after which a render has failed (default: none)")

    sub = queue_command("status", status, "show the progress")
    sub.add_argument("--json", action="store_true")

    sub = queue_command("check", check, "compare the results with their hashes")
    sub.add_argument("--again", type=number_in(0, 1), default=0, metavar="SHARE",
                     help="also render this share of each worker's jobs a second time, 0 to 1")
    sub.add_argument("--binary", help="the renderer of this machine, for --again")
    sub.add_argument("--threads", type=number_in(1, 4096, int), help="threads for --again")
    sub.add_argument("--timeout", type=number_in(1, MAX_TIMEOUT),
                     help="seconds after which a render for --again has failed (default: none)")
    sub.add_argument("--retry", action="store_true", help="also return failed jobs to the queue")

    sub = queue_command("join", join, "write the finished frames")
    sub.add_argument("--out", required=True, help="the directory for the frames")

    args = parser.parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):
        # A name that the terminal cannot show must not stop a worker.
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        return args.run(args)
    except Refused as error:
        print(f"farm: {error}", file=sys.stderr)
        return 2
    except (Failed, OSError) as error:
        print(f"farm: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("farm: stopped", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
