#!/usr/bin/env python3
"""Build symplect3d with profile-guided optimization (PGO) on this machine.

Renders small images of the built-in scenes with an instrumented build and compiles again
with the recorded profile. bench.py then compares the result with an ordinary release
build: the output must be the same byte for byte, and the times show what the profile
gained. The binary is left in target/pgo/. Flags in RUSTFLAGS, such as
"-C target-cpu=native", apply to every build. Code that the profile does not cover can
become slower, so do not reuse the profile for programs that render other scenes.
Exit codes: 0 built and identical, 1 a step failed or the output differs, 2 invalid arguments."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = Path(__file__).resolve().with_name("bench.py")
SCENES = ["sunset_pole_clouds", "snow_shore_macro"]
# Frames and sizes other than those that bench.py measures.
TRAINING = [
    "render --pass both --width 320 --height 180 --frame 100",
    "render --pass both --width 400 --height 225 --frame 300 --samples 2",
    "render --pass both --width 256 --height 144 --frame 600 --samples 4",
    "render --pass timeline --width 160 --height 90 --frame 389 --frames 2",
    "audio --duration 2",
]


class Failed(Exception):
    pass


def output_of(*command, **env):
    """Run a command in the repository and return what it prints."""
    command = [str(part) for part in command]
    try:
        done = subprocess.run(command, capture_output=True, text=True, errors="replace",
                              cwd=ROOT, env={**os.environ, **env})
    except OSError as error:
        raise Failed(f"could not run {command[0]}: {error}")
    if done.returncode != 0:
        raise Failed(f"{' '.join(command)}: exit code {done.returncode}\n{done.stderr.strip()}")
    return done.stdout


def llvm_major(text):
    """The LLVM version in the output of a tool. Apple numbers its LLVM differently."""
    found = re.search(r"(?<!Apple )LLVM version:? (\d+)", text)
    return int(found[1]) if found else None


def find_profdata(rustc, host, major):
    """Return an llvm-profdata of the LLVM in rustc: others may not read the raw profiles."""
    sysroot = Path(output_of(rustc, "--print", "sysroot").strip())
    places = [sysroot / "lib" / "rustlib" / host / "bin", None]  # None searches PATH
    places += [Path(f"/usr/lib/llvm-{major}/bin")]
    places += [Path(prefix, "opt", formula, "bin") for prefix in ["/opt/homebrew", "/usr/local"]
               for formula in ["llvm", f"llvm@{major}"]]
    for place in places:
        for name in ["llvm-profdata", f"llvm-profdata-{major}"]:
            tool = shutil.which(name, path=place and str(place))
            try:
                if tool and llvm_major(output_of(tool, "--version")) == major:
                    return tool
            except Failed:
                pass  # It does not start. Another one may.
    raise Failed(f"found no llvm-profdata of LLVM {major}, the version in {rustc}. "
                 "Install it with one of\n"
                 "  rustup component add llvm-tools\n"
                 f"  apt install llvm-{major}\n"
                 "  brew install llvm    (for the Rust of Homebrew)\n"
                 "or give its path with --llvm-profdata.")


def build(host, directory, *flags):
    """Build the binary in its own target directory and return its path."""
    encoded = os.environ.get("CARGO_ENCODED_RUSTFLAGS")
    given = encoded.split("\x1f") if encoded else os.environ.get("RUSTFLAGS", "").split()
    command = ["cargo", "build", "--release", "--locked", "--bin", "symplect3d",
               # With a target, the flags do not reach build scripts.
               "--target", host, "--target-dir", str(directory)]
    # The encoded form allows spaces in paths.
    env = {**os.environ, "CARGO_ENCODED_RUSTFLAGS": "\x1f".join([*given, *flags])}
    try:
        code = subprocess.run(command, cwd=ROOT, env=env).returncode
    except OSError as error:
        raise Failed(f"could not run cargo: {error}")
    if code != 0:
        raise Failed(f"cargo build: exit code {code}")
    suffix = ".exe" if "windows" in host else ""
    return directory / host / "release" / f"symplect3d{suffix}"


def refuse_links(*paths):
    """Fail if an output is a symbolic link: writing through it would change another place."""
    for path in paths:
        if path.is_symlink():
            raise Failed(f"{path} is a symbolic link. Remove it or choose another --out.")


def train(binary, profdata, out, work):
    """Record what the instrumented binary executes. Return the path of the profile."""
    raw, profile = [], out / "symplect3d.profdata"
    for scene in SCENES:
        for options in TRAINING:
            raw.append(work / f"{len(raw)}.profraw")
            written = work / ("audio.wav" if options.startswith("audio") else "images")
            # The counters are not atomic: more threads would lose counts.
            output_of(binary, *options.split(), "--scene", scene, "--out", written,
                      LLVM_PROFILE_FILE=str(raw[-1]), RAYON_NUM_THREADS="1")
    merged = work / profile.name
    output_of(profdata, "merge", "-o", merged, *raw)
    os.replace(merged, profile)  # All at once, and a link there is replaced, not followed.
    return profile


def compare(plain, optimized, runs, work):
    """Fail unless both builds write the same bytes. Return the results of bench.py."""
    for scene in SCENES:
        found = set()
        for binary in [plain, optimized]:
            path = work / "audio.wav"
            output_of(binary, "audio", "--scene", scene, "--duration", "3", "--out", path)
            found.add(hashlib.sha256(path.read_bytes()).hexdigest())
            path.unlink()
        if len(found) != 1:
            raise Failed(f"the audio of {scene} differs from the ordinary build")
    report = work / "bench.json"
    command = [sys.executable, BENCH, "--baseline", plain, "--binary", optimized,
               "--runs", runs, "--json", report]
    code = subprocess.run([str(part) for part in command]).returncode
    if code != 0:
        raise Failed("bench.py did not confirm the same output as the ordinary build")
    return json.loads(report.read_text(encoding="utf-8"))["results"]


def cpu_change(old, new):
    """The difference in CPU time. bench.py reports no CPU time of child processes on Windows."""
    if old <= 0 or new <= 0:
        return "not measured"
    return f"{new / old - 1:+.1%}"


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llvm-profdata", metavar="PATH",
                        help="use this tool without looking for one")
    parser.add_argument("--runs", type=int, default=5,
                        help="runs per build and thread count in the comparison (default: 5)")
    parser.add_argument("--out", type=Path, default=ROOT / "target" / "pgo",
                        help="directory of the builds and the result (default: target/pgo)")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be a positive integer")
    out = args.out.resolve()
    rustc = os.environ.get("RUSTC", "rustc")
    result = None
    try:
        # args.out, because resolve() follows the link that is to be found.
        refuse_links(args.out, out / "plain", out / "instrumented", out / "symplect3d.profdata")
        version = output_of(rustc, "-vV")
        host = re.search(r"^host: (.+)$", version, re.M)[1]
        profdata = args.llvm_profdata or find_profdata(rustc, host, llvm_major(version))
        print(f"pgo: {version.splitlines()[0]}, {profdata}", flush=True)
        plain = build(host, out / "plain")
        result = out / plain.name
        refuse_links(result)
        with tempfile.TemporaryDirectory(dir=out) as tmp:
            work = Path(tmp)
            instrumented = build(host, out / "instrumented", "-Cprofile-generate")
            profile = train(instrumented, profdata, out, work)
            # In a new directory, because cargo does not notice a change inside the profile.
            optimized = build(host, work / "optimized", f"-Cprofile-use={profile}")
            rows = compare(plain, optimized, args.runs, work)
            os.replace(optimized, result)
    except (Failed, OSError) as error:
        print(f"pgo: {error}", file=sys.stderr)
        if result and result.is_file() and not result.is_symlink():
            print(f"pgo: {result} is still the result of an earlier run", file=sys.stderr)
        return 1
    for old, new in zip(rows[::2], rows[1::2]):
        change = cpu_change(old["median_cpu_ms"], new["median_cpu_ms"])
        print(f"{old['scene']:<20} {old['threads']} threads  CPU time {change}")
    print(f"pgo: wrote {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
