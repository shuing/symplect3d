#!/usr/bin/env python3
"""Time release builds and check that every run gives the same result.

By default this renders the built-in scenes. Every run must reproduce the same Beauty PNG,
Clay PNG and QA JSON byte for byte at every thread count. With --baseline, both builds
alternate and must also match each other. --kernels does the same with the simulations of
examples/kernel_bench.rs, and --examples with three heavy examples. Build them with
`cargo build --release --examples`. They are expected in `examples` next to each binary.
Exit codes: 0 identical, 1 mismatch or failed run or report, 2 invalid arguments."""

import argparse
import csv
import ctypes
import functools
import hashlib
import io
import itertools
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

try:
    import resource
except ImportError:  # Windows
    resource = None

SCENES = ["sunset_pole_clouds", "snow_shore_macro"]
# Marching past thin threads, light in a volume, and ten frames of flowing liquids.
EXAMPLES = {
    "thread_curtain": "200 1 {out} {width} {height} {samples}",
    "ground_cloud": "{width} {height} {samples} {out}",
    "shower_film": "10 {width} {height} {samples} {out}",
}
EXE = ".exe" if os.name == "nt" else ""
PERF = ["perf", "stat", "-x,", "-e", "instructions:u,cycles:u,task-clock"]
COLUMNS = ["kind", "name", "frame", "width", "height", "samples", "unit", "updates", "steps",
           "threads", "build", "commit", "run", "ms", "min_ms", "cpu_ms", "wall_ms",
           "instructions", "cycles", "identical", "load", "machine", "cores", "arch", "os",
           "rustc"]


class Case(NamedTuple):
    kind: str
    name: str
    at: dict  # frame, size and samples of a picture, steps of a kernel
    label: str
    tools: dict  # the executable of each build that has this case


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def frame_number(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return number


def image_size(value):
    width, _, height = value.partition("x")
    return positive(width), positive(height)


def is_executable(path):
    return os.access(path, os.X_OK) and not path.is_dir()


def child_cpu_ms():
    """CPU time of all finished child processes in ms. os.times only counts ticks of 10 ms."""
    if resource is None:
        used = os.times()
        return (used.children_user + used.children_system) * 1000
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (used.ru_utime + used.ru_stime) * 1000


def mac_counts(pid):
    """Wait for the end of a child on macOS and read its instructions and cycles. They are
    gone once the child has been reaped, and older Pythons have no os.waitid on macOS."""
    libc = ctypes.CDLL(None, use_errno=True)
    p_pid, wexited, wnowait, eintr = 1, 0x4, 0x20, 4
    while libc.waitid(p_pid, pid, ctypes.create_string_buffer(256), wexited | wnowait) != 0:
        if ctypes.get_errno() != eintr:
            return {}
    usage = (ctypes.c_uint64 * 37)()  # struct rusage_info_v4
    if libc.proc_pid_rusage(pid, 4, usage) != 0 or usage[31] == 0:
        return {}
    return {"instructions": usage[31], "cycles": usage[32]}


def perf_counts(text):
    """Read the output of PERF. Empty unless every counter worked."""
    found = {name: float(value) for value, name in
             re.findall(r"^([\d.]+),[^,]*,(instructions|cycles|task-clock)\b", text, re.M)}
    if len(found) < 3:
        return {}
    # The task clock leaves out the CPU time of perf itself.
    return {"instructions": int(found["instructions"]), "cycles": int(found["cycles"]),
            "cpu_ms": found["task-clock"]}


@functools.cache
def perf_works():
    """Many virtual machines and containers have no counters or do not let us read them."""
    if sys.platform != "linux":
        return False
    try:
        done = subprocess.run([*PERF, "true"], capture_output=True, text=True)
    except OSError:
        return False
    return bool(perf_counts(done.stderr))


def load_average():
    return round(os.getloadavg()[0], 2) if hasattr(os, "getloadavg") else None


def launch(command, threads, what):
    """Run a command. Return its standard output and what it used."""
    with tempfile.TemporaryDirectory() as tmp:
        out, errors, counts = (Path(tmp) / name for name in ["out", "errors", "counts"])
        prefix = [*PERF, "-o", counts, "--"] if perf_works() else []
        used = {"load": load_average()}
        with out.open("wb") as stdout, errors.open("wb") as stderr:
            cpu, start = child_cpu_ms(), time.perf_counter()
            child = subprocess.Popen([str(part) for part in [*prefix, *command]],
                                     stdout=stdout, stderr=stderr,
                                     env={**os.environ, "RAYON_NUM_THREADS": str(threads)})
            if sys.platform == "darwin":
                used.update(mac_counts(child.pid))
            child.wait()
            used["wall_ms"] = round((time.perf_counter() - start) * 1000, 3)
            used["cpu_ms"] = round(child_cpu_ms() - cpu, 3)
        if child.returncode != 0:
            problem = errors.read_text(encoding="utf-8", errors="replace").strip()
            raise RuntimeError(f"{command[0]} failed on {what}: {problem}")
        if prefix:
            used.update(perf_counts(counts.read_text()))
        return out.read_text(encoding="utf-8", errors="replace"), used


def printed_ms(pattern, text, tool, what):
    shown = re.search(pattern, text)
    if not shown:
        raise RuntimeError(f"{tool} failed on {what}: it printed no time")
    return float(shown[1])


def hash_files(out, names):
    return {name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in names}


def run_scene(tool, case, threads, out):
    """Render one pair. Return its output hashes and what it used."""
    at = case.at
    text, used = launch(
        [tool, "render", "--scene", case.name, "--pass", "both", "--width", at["width"],
         "--height", at["height"], "--frame", at["frame"], "--samples", at["samples"],
         "--out", out, "--qa-json", out / "qa.json"], threads, case.name)
    used["ms"] = printed_ms(r" in ([0-9.]+) ms", text, tool, case.name)
    images = [f"{name}_{at['frame']:04d}.png" for name in ["beauty", "clay"]]
    return hash_files(out, [*images, "qa.json"]), used


def run_example(tool, case, threads, out):
    """Run a heavy example. Its time is that of the render, its CPU time that of everything."""
    options = [part.format(out=out, **case.at) for part in EXAMPLES[case.name].split()]
    text, used = launch([tool, *options], threads, case.name)
    used["ms"] = printed_ms(r" spp ([0-9.]+) ms", text, tool, case.name)
    hashes = hash_files(out, ["beauty.png", "clay.png", "qa.json"])
    states = re.findall(r"\bstate (?:hash )?([0-9a-f]{16})\b", text)
    return {**hashes, **({"state": " ".join(states)} if states else {})}, used


def run_kernel(tool, case, threads, _out):
    """Run one simulation. Its time is the median of its steps, without the preparation."""
    steps = ["--steps", case.at["steps"]] if case.at else []
    text, used = launch([tool, "--items", case.name, *steps], threads, case.name)
    try:
        row = json.loads(text)
        if row["kernel"] != case.name:
            raise ValueError("another kernel")
        used.update(ms=float(row["median_ms"]), min_ms=float(row["min_ms"]),
                    unit=str(row["unit"]), updates=int(row["updates"]), steps=int(row["steps"]))
        return {"state": str(row["hash"])}, used
    except (KeyError, TypeError, ValueError):
        raise RuntimeError(f"{tool} printed a broken result for {case.name}: "
                           f"{text.strip()[:200]!r}") from None


RUNNERS = {"scene": run_scene, "kernel": run_kernel, "example": run_example}


def find_tools(kind, names, binary, error):
    """The executable behind each name that a build can run. No names stand for all."""
    if kind == "example":
        paths = {name: binary.parent / "examples" / (name + EXE) for name in names or EXAMPLES}
        return {name: path for name, path in paths.items() if is_executable(path)}
    tool = binary if kind == "scene" else binary.parent / "examples" / ("kernel_bench" + EXE)
    if not is_executable(tool):
        error(f"{tool} is not an executable file")
    if kind == "kernel":
        listed = launch([tool, "--list"], 1, "--list")[0].split()
        names = [name for name in names or listed if name in listed]
    return {name: tool for name in names}


def settings(kind, args):
    """Every combination of frame, size and samples, and a name for what varies."""
    if kind == "kernel":
        return [({"steps": args.steps} if args.steps else {}, [])]
    sizes = args.sizes or [(args.width, args.height)]
    frames = (args.frames or [args.frame]) if kind == "scene" else [None]
    found = []
    for frame, (width, height), samples in itertools.product(frames, sizes, args.samples):
        at = {"width": width, "height": height, "samples": samples}
        if kind == "scene":
            at["frame"] = frame
        names = {f"frame{frame}": frames, f"{width}x{height}": sizes, f"{samples}spp": args.samples}
        found.append((at, [name for name, values in names.items() if len(values) > 1]))
    return found


def plan(args, builds, error):
    """Everything to time, in order."""
    chosen = {"scene": args.scenes, "kernel": args.kernels, "example": args.examples}
    if all(names is None for names in chosen.values()):
        chosen["scene"] = SCENES
    cases = []
    for kind, names in chosen.items():
        if names is None:
            continue
        found = {build: find_tools(kind, names, path, error) for build, path in builds.items()}
        for name in names or dict.fromkeys(itertools.chain(*found.values())):
            tools = {build: paths[name] for build, paths in found.items() if name in paths}
            if not tools:
                error(f"no build has the {kind} {name}")
            cases += [Case(kind, name, at, "/".join([name, *parts]), tools)
                      for at, parts in settings(kind, args)]
    if not cases:
        error("there is nothing to run")
    return cases


def check(label, hashes, reference, where):
    """Compare a run with the first run of its case and print every difference."""
    expected = reference.setdefault(label, hashes)
    wrong = [file for file in {**expected, **hashes} if hashes.get(file) != expected.get(file)]
    for file in wrong:
        print(f"MISMATCH {label} {file}: {where}", file=sys.stderr)
    return not wrong


def quartiles(values):
    """First quartile, median and third quartile."""
    if len(values) == 1:
        return values * 3
    return statistics.quantiles(values, n=4, method="inclusive")


def summarize(case, threads, build, runs):
    """One row of the table, from all runs of a build."""
    row = {case.kind: case.name, **case.at, "threads": threads, "build": build}
    for key, digits in [("ms", 4 if case.kind == "kernel" else 1), ("cpu_ms", 1)]:
        values = [run[key] for run in runs]
        q1, median, q3 = quartiles(values)
        found = {"median": median, "min": min(values), "mean": statistics.fmean(values),
                 "q1": q1, "q3": q3}
        row.update({f"{name}_{key}": round(value, digits) for name, value in found.items()})
    row["median_wall_ms"] = round(statistics.median(run["wall_ms"] for run in runs), 1)
    for key in ["instructions", "cycles"]:
        if all(key in run for run in runs):
            row[f"median_{key}"] = round(statistics.median(run[key] for run in runs))
    if case.kind == "kernel":
        row.update({key: runs[0][key] for key in ["unit", "updates", "steps"]},
                   min_ms=min(run["min_ms"] for run in runs))
        if row["median_ms"] > 0:
            row["updates_per_second"] = round(row["updates"] / row["median_ms"] * 1000)
    return row


def compare(runs, others):
    """Change of each run against the same run of another build, in percent."""
    changes = {}
    for key in ["ms", "cpu_ms", "instructions", "cycles"]:
        pairs = [(run.get(key), other.get(key)) for run, other in zip(runs, others)]
        if all(new is not None and old for new, old in pairs):
            q1, median, q3 = quartiles([100 * (new / old - 1) for new, old in pairs])
            changes[key] = {"median": round(median, 2), "q1": round(q1, 2), "q3": round(q3, 2)}
    return changes


def show(label, row):
    digits = 4 if "kernel" in row else 1
    line = (f"{label} {row['threads']} threads  {row['build']:<8}  "
            f"median {row['median_ms']:8.{digits}f} ms  min {row['min_ms']:8.{digits}f} ms  "
            f"CPU {row['median_cpu_ms']:8.1f} ms")
    if "updates_per_second" in row:
        line += f"  {row['updates_per_second'] / 1e6:.3f} M {row['unit']}/s"
    print(line, flush=True)


def show_change(label, row):
    parts = [f"{label} {row['threads']} threads  {row['build']:<8}  against {row['against']}:"]
    for key, name in [("ms", "time"), ("cpu_ms", "CPU")]:
        if key in row:
            parts.append("{} {median:+.2f}% [{q1:+.2f}, {q3:+.2f}]".format(name, **row[key]))
    parts += [f"{key} {row[key]['median']:+.2f}%" for key in ["cycles", "instructions"]
              if key in row]
    print("  ".join(parts), flush=True)


def output_of(*command):
    try:
        done = subprocess.run(command, capture_output=True, text=True,
                              env={**os.environ, "LC_ALL": "C"})
    except OSError:
        return ""
    return done.stdout.strip()


def describe_machine():
    """What the times depend on, without the names of the host and the user."""
    name = output_of("sysctl", "-n", "machdep.cpu.brand_string")
    if sys.platform == "linux":
        shown = re.search(r"^Model name:\s*(.+)", output_of("lscpu"), re.M)
        name = shown[1] if shown else ""
    return {"machine": name or platform.processor() or platform.machine(),
            "cores": os.cpu_count(), "arch": platform.machine(), "os": platform.platform(),
            "rustc": output_of("rustc", "--version")}


def save(path, name, text):
    """Write a report. Return whether that worked."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as error:
        print(f"bench: could not write {name} report: {error}", file=sys.stderr)
        return False
    return True


def parse_arguments():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path, default=Path("target/release/symplect3d"))
    parser.add_argument("--baseline", type=Path, help="older build to compare against")
    parser.add_argument("--scenes", nargs="+", choices=SCENES)
    parser.add_argument("--kernels", nargs="*", metavar="NAME",
                        help="simulations of kernel_bench, all if no name is given")
    parser.add_argument("--examples", nargs="*", choices=EXAMPLES, metavar="NAME",
                        help=f"heavy examples, all if no name is given: {', '.join(EXAMPLES)}")
    parser.add_argument("--threads", nargs="+", type=positive, default=[1, 2, 4])
    parser.add_argument("--runs", type=positive, default=5, help="runs per build and thread count")
    parser.add_argument("--noise", action="store_true",
                        help="run one build twice, as `same`, and print all differences")
    parser.add_argument("--width", type=positive, default=640)
    parser.add_argument("--height", type=positive, default=360)
    parser.add_argument("--sizes", nargs="+", type=image_size, metavar="WxH",
                        help="several sizes instead of --width and --height")
    parser.add_argument("--frame", type=frame_number, default=0)
    parser.add_argument("--frames", nargs="+", type=frame_number, metavar="FRAME",
                        help="several frames instead of --frame")
    parser.add_argument("--samples", nargs="+", type=positive, default=[1])
    parser.add_argument("--steps", type=positive, help="steps of each kernel")
    parser.add_argument("--json", type=Path, help="write the results to this file")
    parser.add_argument("--csv", type=Path, help="write one line per run to this file")
    parser.add_argument("--commit", help="commit of --binary, for the reports")
    parser.add_argument("--baseline-commit", help="commit of --baseline, for the reports")
    args = parser.parse_args()
    for option, path in [("--json", args.json), ("--csv", args.csv)]:
        try:
            if path and path.is_dir():
                parser.error(f"{option} requires a filename, got directory {path}")
        except OSError as error:
            parser.error(f"{option}: {error}")
    return parser, args


def main():
    parser, args = parse_arguments()
    builds = {"baseline": args.baseline, "current": args.binary}
    builds = {build: path.resolve() for build, path in builds.items() if path}
    commits = {"baseline": args.baseline_commit, "current": args.commit}
    first = next(iter(builds))
    if args.noise:
        builds["same"], commits["same"] = builds[first], commits[first]

    results, differences, lines, only_in, reference = [], [], [], {}, {}
    changed, started = {}, load_average()
    try:
        cases = plan(args, builds, parser.error)
        width = max(20, *(len(case.label) for case in cases))
        for case, threads in itertools.product(cases, args.threads):
            label = f"{case.label:<{width}}"
            if len(case.tools) < len(builds) and case.label not in only_in:
                only_in[case.label] = next(iter(case.tools))
                print(f"{label} only in {only_in[case.label]}", flush=True)
            runs = {build: [] for build in case.tools}
            for number in range(1, args.runs + 1):
                # Alternate the order, so a drifting load affects all builds.
                for build in sorted(runs, reverse=number % 2 == 0):
                    # A new directory, so that no run can pass with the output of another.
                    with tempfile.TemporaryDirectory() as out:
                        hashes, used = RUNNERS[case.kind](case.tools[build], case, threads,
                                                          Path(out))
                    used["identical"] = check(case.label, hashes, reference,
                                              f"{build} build, {threads} threads, run {number}")
                    if not used["identical"]:
                        changed.setdefault((case.kind, case.label), set()).add(build)
                    runs[build].append(used)
                    lines.append({"kind": case.kind, "name": case.name, **case.at,
                                  "threads": threads, "build": build, "commit": commits[build],
                                  "run": number, **used})
            for build in runs:
                results.append(summarize(case, threads, build, runs[build]))
                show(label, results[-1])
            for build in runs:
                if build != first and first in runs:
                    differences.append({case.kind: case.name, **case.at, "threads": threads,
                                        "build": build, "against": first,
                                        **compare(runs[build], runs[first])})
                    if args.noise:
                        show_change(label, differences[-1])
    except (OSError, RuntimeError) as error:
        print(f"bench: {error}", file=sys.stderr)
        return 1

    machine = describe_machine() if args.json or args.csv else {}
    if args.json:
        report = {"runs": args.runs}
        for key in ["width", "height", "frame", "samples"]:
            # A setting that varies is only in the rows.
            values = {row[key] for row in results if key in row}
            if len(values) == 1:
                report[key] = values.pop()
        report.update(identical=not changed, sha256=reference, results=results,
                      differences=differences, only_in=only_in,
                      commits={build: commits[build] for build in builds},
                      environment={**machine, "load": [started, load_average()]})
        if not save(args.json, "JSON", json.dumps(report, indent=2) + "\n"):
            return 1
    if args.csv:
        text = io.StringIO()
        writer = csv.DictWriter(text, COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows({**line, **machine} for line in lines)
        if not save(args.csv, "CSV", text.getvalue()):
            return 1
    for (kind, label), wrong in changed.items():
        if kind != "scene":
            print(f"RESULT CHANGED: {label} ({', '.join(sorted(wrong))})")
    print(f"identical output: {str(not changed).lower()}")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
