#!/usr/bin/env python3
"""Run the release acceptance checks against a release build and write a record.

The record (record.json and record.md in --out) names each command, the expected
condition, the measured value and a verdict: pass, fail or not run. See
docs/release-checks.md.
Exit codes: 0 every required check passed, 1 a required check failed or did not run,
2 invalid arguments."""

import argparse
import datetime
import getpass
import hashlib
import json
import os
import platform
import re
import shlex
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = Path(__file__).resolve().with_name("bench.py")
SCENES = ["sunset_pole_clouds", "snow_shore_macro"]
# The first frame after each cut of the 30-second timeline at 30 fps, and whether it is Clay.
CUTS = [(240, True), (390, False), (630, True), (750, False)]
RSS_LIMIT = 2_000_000_000  # bytes
CPU_RATIO_LIMIT = 1.10  # Room for the noise of a shared host.
TIMEOUT = 900  # seconds, so that a hung build cannot hang the check


class Failed(Exception):
    pass


class NotRun(Exception):
    pass


def require(condition, message):
    if not condition:
        raise Failed(message)


def tail(text):
    # Whole lines: a cut inside a path or name would slip past the redaction.
    return " ".join(text.strip().splitlines()[-3:])


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Redactor:
    """Replace paths and names that identify the machine or its user."""

    def __init__(self, paths):
        spellings = []
        for path, label in paths + [(Path.home(), "~")]:
            for spelling in {str(path), os.path.realpath(path)}:
                if len(spelling) > 1:
                    spellings.append((spelling, label))
        # Longest first, so that a directory inside the home directory keeps its own label.
        self.paths = sorted(spellings, key=lambda item: len(item[0]), reverse=True)
        names = []
        host = socket.gethostname()
        names += [(host, "<host>"), (host.split(".")[0], "<host>")]
        try:
            names.append((getpass.getuser(), "<user>"))
        except (OSError, KeyError, ImportError):
            pass
        self.names = [(name, label) for name, label in names if len(name) >= 3]

    def __call__(self, text):
        for path, label in self.paths:
            text = text.replace(path, label)
        # Home directories of other accounts, for example in a message from a build.
        text = re.sub(r"(/Users|/home|[A-Za-z]:\\Users)[/\\][^/\\\s:'\"]+", "~", text)
        for name, label in self.names:
            text = re.sub(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])",
                          label, text, flags=re.IGNORECASE)
        return text


class Check:
    """Runs the commands of one check and remembers them."""

    def __init__(self, redact, work):
        self.redact = redact
        self.work = work
        self.commands = []

    def note(self, command, threads=None, shown=None):
        line = shlex.join(str(part) for part in (shown or command))
        # Quoting would hide the labels from a reader who wants to substitute them.
        line = re.sub(r"'(\$[A-Z]+[^' ]*)'", r"\1", self.redact(line))
        if threads:
            line = f"RAYON_NUM_THREADS={threads} {line}"
        self.commands.append(line)

    def run(self, command, threads=None, cwd=None, shown=None):
        self.note(command, threads, shown)
        env = dict(os.environ)
        if threads:
            env["RAYON_NUM_THREADS"] = str(threads)
        return subprocess.run([str(part) for part in command], capture_output=True, text=True,
                              errors="replace", env=env, cwd=cwd, timeout=TIMEOUT)

    def succeed(self, command, **options):
        done = self.run(command, **options)
        require(done.returncode == 0,
                f"exit code {done.returncode}: {tail(done.stderr)}")
        return done

    def directory(self, name):
        path = self.work / name
        path.mkdir(parents=True)
        return path


def render(check, binary, scene, out, *options, threads=None):
    check.succeed([binary, "render", "--scene", scene, *options,
                   "--out", out, "--qa-json", out / "qa.json"], threads=threads)


def read_qa(path):
    report = json.loads(path.read_text(encoding="utf-8"))
    require(report["pass"] is True
            and report["geometry_parity_mismatch_px"] == 0
            and report["clay_max_chroma_diff"] == 0
            and report["clay_non_neutral_px"] == 0,
            f"{path.name}: pass={report['pass']}, "
            f"parity mismatch={report['geometry_parity_mismatch_px']} px, "
            f"Clay chroma={report['clay_max_chroma_diff']}")
    return report


def check_passes(check, args):
    measured = []
    for scene in SCENES:
        out = check.directory(f"q01/{scene}")
        render(check, args.binary, scene, out, "--pass", "both",
               "--width", 640, "--height", 360)
        report = read_qa(out / "qa.json")
        require(digest(out / "beauty_0000.png") != digest(out / "clay_0000.png"),
                f"{scene}: Beauty and Clay are the same file")
        measured.append(f"{scene}: QA pass, parity 0 px, Clay chroma 0, "
                        f"geometry_hash {report['geometry_hash']}")
        for boundary, enters_clay in CUTS:
            frames = [boundary - 1, boundary]
            options = ["--width", 160, "--height", 90, "--frame", frames[0], "--frames", 2]
            both = check.directory(f"q01/{scene}/{boundary}/both")
            timeline = check.directory(f"q01/{scene}/{boundary}/timeline")
            render(check, args.binary, scene, both, "--pass", "both", *options)
            render(check, args.binary, scene, timeline, "--pass", "timeline", *options)
            for frame in frames:
                is_clay = (frame == boundary) == enters_clay
                beauty = digest(both / f"beauty_{frame:04d}.png")
                clay = digest(both / f"clay_{frame:04d}.png")
                require(beauty != clay, f"{scene}: frame {frame} has Beauty equal to Clay")
                require(digest(timeline / f"timeline_{frame:04d}.png")
                        == (clay if is_clay else beauty),
                        f"{scene}: timeline frame {frame} is not "
                        f"{'Clay' if is_clay else 'Beauty'}")
                for directory in (both, timeline):
                    read_qa(directory / f"qa_{frame:04d}.json")
        measured.append(f"{scene}: cuts before frames "
                        f"{', '.join(str(frame) for frame, _ in CUTS)} switch in one frame")
    return measured


def check_threads(check, args, hashes):
    measured = []
    for scene in SCENES:
        first = None
        for threads in args.thread_counts:
            out = check.directory(f"r02/{scene}/{threads}")
            render(check, args.binary, scene, out, "--pass", "both",
                   "--width", 640, "--height", 360, threads=threads)
            found = {name: digest(out / name)
                     for name in ["beauty_0000.png", "clay_0000.png", "qa.json"]}
            first = first or found
            changed = [name for name in found if found[name] != first[name]]
            require(not changed,
                    f"{scene}: {', '.join(changed)} differ at {threads} threads")
        hashes[scene] = first
        measured.append(f"{scene}: one SHA-256 per file at "
                        f"{'/'.join(map(str, args.thread_counts))} threads")
    return measured


def check_hashes(hashes):
    if len(hashes) != len(SCENES):
        raise NotRun("R02 did not finish, so there are no hashes to record")
    return [f"{scene} {name}: {value}"
            for scene, files in hashes.items() for name, value in files.items()]


def check_audio(check, args):
    measured = []
    for scene in SCENES:
        for seconds in [3, 30]:
            path = check.directory(f"r05/{scene}/{seconds}") / "ambience.wav"
            found = []
            for _ in range(3):
                check.succeed([args.binary, "audio", "--scene", scene,
                               "--duration", seconds, "--out", path])
                found.append(digest(path))
                # Remove it, so that a later run cannot pass with this file.
                path.unlink()
            require(len(set(found)) == 1, f"{scene} {seconds} s: repeats differ")
            measured.append(f"{scene} {seconds} s, 3 runs: {found[0]}")
    return measured


def peak_rss(check, command):
    """Peak resident set size of one child process in bytes."""
    check.note(command)
    log = check.work / "p02.log"
    with open(log, "wb") as errors:
        child = subprocess.Popen([str(part) for part in command],
                                 stdout=subprocess.DEVNULL, stderr=errors)
        _, status, usage = os.wait4(child.pid, 0)
    child.returncode = os.waitstatus_to_exitcode(status)
    require(child.returncode == 0,
            f"exit code {child.returncode}: {tail(log.read_text(errors='replace'))}")
    # Linux counts in KiB, macOS in bytes.
    return usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)


def check_memory(check, args):
    if not args.full:
        raise NotRun("--full was not given")
    if sys.platform not in ("darwin", "linux") or not hasattr(os, "wait4"):
        raise NotRun(f"peak memory is not measured on {sys.platform}")
    measured = []
    for scene in SCENES:
        out = check.directory(f"p02/{scene}")
        used = peak_rss(check, [args.binary, "render", "--scene", scene, "--pass", "both",
                                "--width", 3840, "--height", 2160, "--out", out])
        for name in ["beauty_0000.png", "clay_0000.png"]:
            require((out / name).is_file(), f"{scene}: {name} was not written")
        measured.append(f"{scene}: {used} bytes ({used / 2**20:.0f} MiB)")
        require(used < RSS_LIMIT, f"{scene}: {used} bytes is not below {RSS_LIMIT}")
    return measured


def check_baseline(check, args):
    if not args.baseline:
        raise NotRun("no --baseline was given")
    report = check.work / "bench.json"
    command = [sys.executable, BENCH, "--binary", args.binary, "--baseline", args.baseline,
               "--json", report]
    done = check.run(command, shown=["python3", "scripts/bench.py", *command[2:]])
    require(report.is_file(),
            f"bench.py exit code {done.returncode}: {tail(done.stderr)}")
    data = json.loads(report.read_text(encoding="utf-8"))
    rows = {(row["scene"], row["threads"], row["build"]): row for row in data["results"]}
    cases = sorted({key[:2] for key in rows})
    measured, ratios = [], []
    for scene, threads in cases:
        old = rows[scene, threads, "baseline"]["median_cpu_ms"]
        new = rows[scene, threads, "current"]["median_cpu_ms"]
        require(old > 0, f"{scene}: the baseline used no measurable CPU time")
        ratios.append(new / old)
        measured.append(f"{scene}, {threads} threads: median CPU {old} -> {new} ms "
                        f"(ratio {new / old:.3f})")
    for scene, files in data["sha256"].items():
        measured += [f"reference {scene} {name}: {value}" for name, value in files.items()]
    if data["identical"]:
        measured.insert(0, "output: identical to the baseline")
    else:
        # bench.py compares every run with the first baseline run. A file that changed on
        # purpose differs in all current runs, one that varies between runs only in some.
        wrong = re.findall(r"MISMATCH (\S+) (\S+): current build", done.stderr)
        for scene, name in sorted(set(wrong)):
            runs = data["runs"] * sum(case[0] == scene for case in cases)
            require(wrong.count((scene, name)) == runs,
                    f"{scene} {name}: the current build does not repeat its own output")
        require("baseline build" not in done.stderr,
                "the baseline build does not repeat its own output")
        require(wrong, f"bench.py reported a mismatch: {tail(done.stderr)}")
        changed = ", ".join(f"{scene} {name}" for scene, name in sorted(set(wrong)))
        measured.insert(0, f"output: CHANGED from the baseline in {changed}. "
                           "Check that CHANGELOG.md says so.")
    require(max(ratios) <= CPU_RATIO_LIMIT,
            "; ".join([f"worst CPU ratio {max(ratios):.3f} is above {CPU_RATIO_LIMIT}",
                       *measured]))
    return measured


def check_dependencies(check, args):
    command = ["cargo", "tree", "--locked", "--target", "all", "--edges", "normal,build",
               "--prefix", "none"]
    try:
        done = check.run(command, cwd=ROOT)
    except FileNotFoundError:
        raise NotRun("cargo was not found")
    require(done.returncode == 0,
            f"exit code {done.returncode}: {tail(done.stderr)}")
    names = {line.split()[0] for line in done.stdout.splitlines() if line.strip()}
    require("symplect3d" in names, "cargo tree did not list symplect3d")
    found = sorted(name for name in names
                   if "cuda" in name.lower() or name in ("cust", "naga")
                   or name.startswith("wgpu"))
    require(not found, f"default dependencies include {', '.join(found)}")
    return [f"{len(names) - 1} external packages, none for CUDA or wgpu"]


def check_usage(check, args):
    cwd = check.directory("u01")
    for options in [["--help"], ["-h"], ["help"], ["render", "--help"], ["audio", "-h"]]:
        done = check.succeed([args.binary, *options], cwd=cwd)
        require("EXIT CODES" in done.stdout, f"{' '.join(options)} printed no exit codes")
    version = re.search(r'^version = "([^"]+)"', (ROOT / "Cargo.toml").read_text(), re.M)[1]
    for flag in ["--version", "-V"]:
        done = check.succeed([args.binary, flag], cwd=cwd)
        require(done.stdout.strip() == f"symplect3d {version}",
                f"{flag} printed {done.stdout.strip()!r}, Cargo.toml has {version}")
    done = check.succeed([args.binary, "list-scenes"], cwd=cwd)
    require(all(scene in done.stdout for scene in SCENES), "list-scenes misses a scene")
    require(not any(cwd.iterdir()), "a help or version command wrote a file")
    return [f"help, version {version} and scene list: exit 0, no files"]


INVALID = [
    ["render", "--width", "0"],
    ["render", "--width"],
    ["render", "--scene", "bad"],
    ["render", "--pass", "bad"],
    ["render", "--unknown", "1"],
    ["render", "--pass", "timeline", "--frame", "900"],
    ["audio", "--duration", "0"],
    ["audio", "--duration", "NaN"],
    ["info", "--unknown"],
    ["unknown"],
]


def check_invalid(check, args):
    for number, options in enumerate(INVALID):
        cwd = check.directory(f"u02/{number}")
        done = check.run([args.binary, *options], cwd=cwd)
        name = " ".join(options)
        require(done.returncode == 2, f"{name}: exit code {done.returncode}, expected 2")
        require(done.stderr.startswith("symplect3d: ")
                and len(done.stderr.split()) > 1, f"{name}: no reason on stderr")
        require(not any(cwd.iterdir()), f"{name}: files were written")
    return [f"{len(INVALID)} invalid commands: exit 2 with a reason, no files"]


def check_unwritable(check, args):
    cwd = check.directory("u03")
    # A file where a directory must be fails on every system, also for an administrator.
    (cwd / "blocker").write_text("keep")
    (cwd / "out" / "beauty_0000.png").mkdir(parents=True)
    size = ["--width", "8", "--height", "4"]
    cases = [
        ["render", *size, "--out", "blocker"],
        ["render", *size, "--out", "out", "--qa-json", "report.json"],
        ["audio", "--duration", "0.01", "--out", "blocker/a.wav"],
    ]
    for options in cases:
        done = check.run([args.binary, *options], cwd=cwd)
        name = " ".join(options)
        require(done.returncode == 1, f"{name}: exit code {done.returncode}, expected 1")
        require(done.stderr.startswith("symplect3d: "), f"{name}: no reason on stderr")
        require("Rendered" not in done.stdout and "Synthesized" not in done.stdout,
                f"{name}: reported success")
        require(not (cwd / "report.json").exists(), f"{name}: published a QA report")
    require((cwd / "blocker").read_text() == "keep", "the blocking file was changed")
    return [f"{len(cases)} unwritable destinations: exit 1, no success line or QA report"]


def output_of(command):
    try:
        done = subprocess.run(command, capture_output=True, text=True, errors="replace",
                              cwd=ROOT, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def cpu_name():
    if sys.platform == "darwin":
        return output_of(["sysctl", "-n", "machdep.cpu.brand_string"])
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def environment(args):
    status = output_of(["git", "status", "--porcelain"])
    rustc = output_of(["rustc", "-vV"]) or ""
    host = re.search(r"^host: (.+)$", rustc, re.M)
    lock = ROOT / "Cargo.lock"
    info = {
        "version": output_of([str(args.binary), "--version"]),
        # The commit of the source tree. It does not prove how the binary was built.
        "checkout commit": output_of(["git", "rev-parse", "HEAD"]),
        "working tree changed": None if status is None else ("yes" if status else "no"),
        "Cargo.lock SHA-256": digest(lock) if lock.is_file() else None,
        "binary SHA-256": digest(args.binary),
        "rustc": rustc.splitlines()[0] if rustc else None,
        "target": host[1] if host else None,
        "system": f"{platform.system()} {platform.release()} {platform.machine()}",
        "CPU": cpu_name(),
        "logical cores": os.cpu_count(),
        "render threads": os.environ.get("RAYON_NUM_THREADS") or os.cpu_count(),
        "R02 thread counts": ", ".join(map(str, args.thread_counts)),
        "date": datetime.date.today().isoformat(),
    }
    if args.baseline:
        version = output_of([str(args.baseline), "--version"])
        found = re.fullmatch(r"symplect3d (\S+)", version or "")
        tag = f"v{found[1]}" if found else None
        commit = tag and output_of(["git", "rev-parse", "--verify", f"{tag}^{{commit}}"])
        info["baseline version"] = version
        # The tag is inferred from the version. It does not prove how the file was built.
        info["baseline tag"] = f"{tag} ({commit})" if commit else None
        info["baseline SHA-256"] = digest(args.baseline)
    return {key: "unknown" if value is None else value for key, value in info.items()}


def checks():
    hashes = {}  # R02 leaves them for R04.
    return [
        ("Q01", "required", "Both scenes: QA pass, 0 px parity mismatch, Clay chroma 0, "
         "and the four timeline cuts take one frame", check_passes),
        ("R02", "required", "Both PNGs and the QA JSON have the same SHA-256 at 1, 2 and "
         "all threads", lambda check, args: check_threads(check, args, hashes)),
        ("R04", "informational", "SHA-256 of the six output files of R02, to compare across systems",
         lambda check, args: check_hashes(hashes)),
        ("R05", "required", "Repeated WAV files of 3 s and 30 s have the same SHA-256",
         check_audio),
        ("P02", "budget", "Peak resident memory of a 3840x2160 Beauty and Clay pair is below "
         f"{RSS_LIMIT} bytes", check_memory),
        ("P03", "budget", "Median CPU time is at most "
         f"{CPU_RATIO_LIMIT:.2f} times the baseline. Changed output is recorded",
         check_baseline),
        ("C01", "required", "The default dependency tree has no CUDA or wgpu",
         check_dependencies),
        ("U01", "required", "Help, version and scene list exit 0", check_usage),
        ("U02", "required", "Invalid arguments exit 2 with a reason and write no file",
         check_invalid),
        ("U03/L01", "required", "Unwritable destinations exit 1 and report no success",
         check_unwritable),
    ]


def run_checks(args, work):
    paths = [(work, "$WORK"), (ROOT, "."), (Path(sys.executable), "python3")]
    for path, label in [(args.binary, "$BINARY"), (args.baseline, "$BASELINE")]:
        # A build inside the repository has a path that means the same everywhere.
        if path and ROOT not in path.parents:
            paths.append((path, label))
    redact = Redactor(paths)
    results = []
    for name, kind, expected, function in checks():
        check = Check(redact, work)
        try:
            verdict, measured = "pass", function(check, args)
        except NotRun as reason:
            verdict, measured = "not run", [str(reason)]
        except Failed as reason:
            verdict, measured = "fail", [str(reason)]
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
            verdict, measured = "fail", [f"{type(error).__name__}: {error}"]
        results.append({"id": name, "kind": kind, "verdict": verdict, "expected": expected,
                        "measured": [" ".join(redact(line).split()) for line in measured],
                        "commands": check.commands})
        print(f"{name:<8} {kind:<13} {verdict}", flush=True)
        if verdict == "fail":
            print(f"         {redact(measured[0])}", file=sys.stderr)
    info = {key: redact(value) if isinstance(value, str) else value
            for key, value in environment(args).items()}
    return info, results


def markdown(info, results):
    lines = ["# symplect3d release check", ""]
    lines += [f"- {key}: {value}" for key, value in info.items()]
    lines += ["", "| ID | Kind | Verdict | Expected |", "| --- | --- | --- | --- |"]
    lines += [f"| {r['id']} | {r['kind']} | {r['verdict']} | {r['expected']} |"
              for r in results]
    lines += ["", "`$BINARY` is the checked build, `$BASELINE` the older one and `$WORK` an "
              "empty scratch directory.", "U01 to U03 run inside an empty directory. U03 first "
              "makes a file `blocker` and a directory `out/beauty_0000.png` there."]
    for r in results:
        lines += ["", f"## {r['id']}: {r['verdict']}", ""]
        lines += [f"- {line}" for line in r["measured"]]
        if r["commands"]:
            lines += ["", "```bash", *r["commands"], "```"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path, default=Path("target/release/symplect3d"))
    parser.add_argument("--out", type=Path, required=True, help="directory for the record")
    parser.add_argument("--baseline", type=Path, help="older build to compare against")
    parser.add_argument("--full", action="store_true", help="also measure memory at 4K")
    args = parser.parse_args()
    for name in ["binary", "baseline"]:
        path = getattr(args, name)
        if path is None:
            continue
        if not os.access(path, os.X_OK) or path.is_dir():
            parser.error(f"--{name}: {path} is not an executable file")
        setattr(args, name, path.resolve())
    try:
        args.out.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        parser.error(f"--out: {error}")
    args.thread_counts = sorted({1, 2, os.cpu_count() or 2})

    with tempfile.TemporaryDirectory(prefix="symplect3d-release-check-") as tmp:
        info, results = run_checks(args, Path(tmp).resolve())
    passed = all(r["verdict"] == "pass" for r in results if r["kind"] == "required")
    record = {"environment": info, "required_passed": passed, "checks": results}
    try:
        (args.out / "record.json").write_text(json.dumps(record, indent=2) + "\n",
                                              encoding="utf-8")
        (args.out / "record.md").write_text(markdown(info, results), encoding="utf-8")
    except OSError as error:
        print(f"release_check: could not write the record: {error}", file=sys.stderr)
        return 1
    print(f"required checks passed: {str(passed).lower()}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
