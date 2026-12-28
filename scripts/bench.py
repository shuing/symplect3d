#!/usr/bin/env python3
"""Time release renders of the built-in scenes and check that every run is identical.

Each run must reproduce the same Beauty PNG, Clay PNG and QA JSON byte for byte at every
thread count. With --baseline, both builds alternate and must also match each other.
Exit codes: 0 identical, 1 mismatch or render/report failure, 2 invalid arguments."""

import argparse
import hashlib
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    import resource
except ImportError:  # Windows
    resource = None

SCENES = ["sunset_pole_clouds", "snow_shore_macro"]


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def child_cpu_ms():
    """CPU time of all finished child processes in ms. os.times only counts ticks of 10 ms."""
    if resource is None:
        used = os.times()
        return (used.children_user + used.children_system) * 1000
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    return (used.ru_utime + used.ru_stime) * 1000


def render(binary, scene, threads, args, out):
    """Render one pair. Return its output hashes, render time and CPU time in ms."""
    command = [binary, "render", "--scene", scene, "--pass", "both",
               "--width", args.width, "--height", args.height, "--frame", args.frame,
               "--samples", args.samples, "--out", out, "--qa-json", out / "qa.json"]
    before = child_cpu_ms()
    done = subprocess.run([str(part) for part in command], capture_output=True, text=True,
                          env={**os.environ, "RAYON_NUM_THREADS": str(threads)})
    cpu = child_cpu_ms() - before
    shown = re.search(r" in ([0-9.]+) ms", done.stdout)
    if done.returncode != 0 or not shown:
        raise RuntimeError(f"{binary} failed on {scene}: {done.stderr.strip()}")
    # Remove each file after reading, so a later run cannot pass with stale output.
    hashes = {}
    for name in [f"beauty_{args.frame:04d}.png", f"clay_{args.frame:04d}.png", "qa.json"]:
        path = out / name
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        path.unlink()
    return hashes, float(shown[1]), cpu


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--binary", type=Path, default=Path("target/release/symplect3d"))
    parser.add_argument("--baseline", type=Path, help="older build to compare against")
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=SCENES)
    parser.add_argument("--threads", nargs="+", type=positive, default=[1, 2, 4])
    parser.add_argument("--runs", type=positive, default=5, help="runs per build and thread count")
    parser.add_argument("--width", type=positive, default=640)
    parser.add_argument("--height", type=positive, default=360)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--samples", type=positive, default=1)
    parser.add_argument("--json", type=Path, help="write the results to this file")
    args = parser.parse_args()
    builds = {"baseline": args.baseline, "current": args.binary}
    builds = {name: path.resolve() for name, path in builds.items() if path}
    for path in builds.values():
        if not os.access(path, os.X_OK) or path.is_dir():
            parser.error(f"{path} is not an executable file")
    if args.frame < 0:
        parser.error("--frame must not be negative")
    try:
        if args.json and args.json.is_dir():
            parser.error(f"--json requires a filename, got directory {args.json}")
    except OSError as error:
        parser.error(f"--json: {error}")

    results, reference, identical = [], {}, True
    with tempfile.TemporaryDirectory() as tmp:
        for scene in args.scenes:
            for threads in args.threads:
                times = {name: [] for name in builds}
                for run in range(args.runs):
                    # Alternate the order, so a drifting load affects both builds.
                    for name in sorted(builds, reverse=run % 2 == 1):
                        try:
                            hashes, ms, cpu = render(builds[name], scene, threads, args, Path(tmp))
                        except (OSError, RuntimeError) as error:
                            print(f"bench: {error}", file=sys.stderr)
                            return 1
                        times[name].append((ms, cpu))
                        expected = reference.setdefault(scene, hashes)
                        for file in hashes:
                            if hashes[file] != expected[file]:
                                identical = False
                                print(f"MISMATCH {scene} {file}: {name} build, "
                                      f"{threads} threads, run {run + 1}", file=sys.stderr)
                for name, samples in times.items():
                    ms, cpu = zip(*samples)
                    row = {"scene": scene, "threads": threads, "build": name,
                           "median_ms": round(statistics.median(ms), 1),
                           "min_ms": round(min(ms), 1),
                           "median_cpu_ms": round(statistics.median(cpu), 1)}
                    results.append(row)
                    print(f"{scene:<20} {threads} threads  {name:<8}  "
                          f"median {row['median_ms']:8.1f} ms  min {row['min_ms']:8.1f} ms  "
                          f"CPU {row['median_cpu_ms']:8.1f} ms", flush=True)
    if args.json:
        settings = {key: getattr(args, key)
                    for key in ["runs", "width", "height", "frame", "samples"]}
        report = {**settings, "identical": identical, "sha256": reference, "results": results}
        try:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(report, indent=2) + "\n")
        except OSError as error:
            print(f"bench: could not write JSON report: {error}", file=sys.stderr)
            return 1
    print(f"identical output: {str(identical).lower()}")
    return 0 if identical else 1


if __name__ == "__main__":
    sys.exit(main())
