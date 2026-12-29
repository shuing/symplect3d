#!/usr/bin/env python3
"""Hash one native CPU run or compare artifacts.json files from multiple hosts.

Use --emit RUN_DIR --input-set FILE on each host, then --compare FILE FILE ...
with the same --input-set to check coverage. See docs/release-checks.md.
Exit codes: 0 match or written, 1 missing or conflicting evidence, 2 usage or schema.
"""

import argparse
import getpass
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = {("linux", "x86_64"), ("macos", "aarch64")}
KEY = ("case", "tick", "threads", "repeat", "kind")
COMMON = ("commit", "cargo_lock_sha256", "input_set_sha256")
SHA256 = r"[0-9a-f]{64}"
COMMIT = r"[0-9a-f]{40}"


class GateFailure(Exception):
    """Required evidence is missing or disagrees."""


class SchemaError(Exception):
    """The input does not follow the public schema."""


def fields(obj, names):
    if not isinstance(obj, dict):
        raise SchemaError("expected a JSON object")
    for name in names:
        if name not in obj:
            raise SchemaError(f"missing field {name}")
    if len(obj) != len(names):
        raise SchemaError("unexpected field")


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise SchemaError("duplicate JSON field")
    return obj


def load_json(data):
    try:
        return json.loads(data.decode("utf-8"), object_pairs_hook=unique_object)
    except (ValueError, RecursionError) as error:
        raise SchemaError("invalid JSON") from error


def check_string(value, pattern, name):
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise SchemaError(f"invalid {name}")


def public_id(value):
    # File names, command output and free-form labels never enter the record.
    check_string(value, r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", "public identifier")
    try:
        account = getpass.getuser()
    except (OSError, KeyError, ImportError) as error:
        raise GateFailure("could not check account name") from error
    if any(name and name.casefold() in value.casefold() for name in (account, Path.home().name)):
        raise SchemaError("private identifier")


def describe(key):
    return " ".join(f"{name}={value}" for name, value in zip(KEY, key))


def index_artifacts(rows, *, inputs=False):
    if not isinstance(rows, list):
        raise SchemaError("expected an artifacts list")
    if not rows:
        raise GateFailure("no artifacts")
    index = {}
    repeated = None
    for row in rows:
        fields(row, (*KEY, "path") if inputs else (*KEY, "size", "sha256"))
        public_id(row["case"])
        public_id(row["kind"])
        for name in ("tick", "threads", "repeat"):
            if type(row[name]) is not int or row[name] < 0:
                raise SchemaError(f"invalid {name}")
        key = tuple(row[name] for name in KEY)
        repeated = repeated or (key if key in index else None)
        if inputs:
            path = row["path"]
            if (not isinstance(path, str) or not path or "\\" in path or ":" in path
                    or Path(path).is_absolute() or ".." in Path(path).parts or "\0" in path):
                raise SchemaError("expected a relative artifact path")
        else:
            if type(row["size"]) is not int or row["size"] < 0:
                raise SchemaError("invalid size")
            check_string(row["sha256"], SHA256, "artifact SHA-256")
        index[key] = row
    # Raised last, so that a later malformed row is still a schema error.
    if repeated:
        raise GateFailure(f"duplicate artifact {describe(repeated)}")
    return index


def read_input_set(path):
    data = path.read_bytes()
    definition = load_json(data)
    fields(definition, ("artifacts", "settings"))
    if not isinstance(definition["settings"], dict):
        raise SchemaError("invalid settings")
    return hashlib.sha256(data).hexdigest(), index_artifacts(definition["artifacts"], inputs=True)


def run(*command):
    try:
        return subprocess.check_output(command, cwd=ROOT, stderr=subprocess.DEVNULL,
                                       timeout=60, text=True).strip()
    except (OSError, UnicodeError, subprocess.SubprocessError) as error:
        raise GateFailure(f"could not collect {command[0]} metadata") from error


def host_metadata():
    if run("git", "status", "--porcelain"):
        raise GateFailure("expected a clean checkout")
    info = dict(line.split(": ", 1) for line in run("rustc", "-Vv").splitlines() if ": " in line)
    # Retain only typed fields. The banner may contain arbitrary local build notes.
    rustc = {name: info.get(name) for name in
             ("release", "commit-hash", "commit-date", "LLVM version", "host")}
    arch = platform.machine().lower()
    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "cargo_lock_sha256": hashlib.sha256((ROOT / "Cargo.lock").read_bytes()).hexdigest(),
        "rustc": rustc,
        "os": {"Darwin": "macos", "Linux": "linux"}.get(platform.system(), "unsupported"),
        "arch": {"arm64": "aarch64", "amd64": "x86_64"}.get(arch, arch),
        "target": os.environ.get("CARGO_BUILD_TARGET", rustc["host"]),
    }


def validate(manifest):
    fields(manifest, ("schema_version", "os", "arch", "target", "rustc", *COMMON,
                      "features", "artifacts"))
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
        raise SchemaError("unsupported schema version")
    check_string(manifest["commit"], COMMIT, "commit")
    for name in ("cargo_lock_sha256", "input_set_sha256"):
        check_string(manifest[name], SHA256, name)
    rustc = manifest["rustc"]
    fields(rustc, ("release", "commit-hash", "commit-date", "LLVM version", "host"))
    check_string(rustc["release"], r"\d+\.\d+\.\d+(-nightly|-beta(\.\d+)?)?", "rustc release")
    check_string(rustc["commit-hash"], COMMIT, "rustc commit")
    check_string(rustc["commit-date"], r"\d{4}-\d{2}-\d{2}", "rustc date")
    check_string(rustc["LLVM version"], r"\d+\.\d+\.\d+", "LLVM version")
    # Every type before any judgement: a wrong one is a schema error, not a host that fails.
    for name, value in [("os", manifest["os"]), ("arch", manifest["arch"]),
                        ("target", manifest["target"]), ("rustc host", rustc["host"])]:
        if not isinstance(value, str):
            raise SchemaError(f"invalid {name}")
    features = manifest["features"]
    if not isinstance(features, list):
        raise SchemaError("expected a features list")
    for feature in features:
        public_id(feature)
    if len(set(features)) != len(features):
        raise SchemaError("duplicate feature")
    index = index_artifacts(manifest["artifacts"])
    arch, system = manifest["arch"], manifest["os"]
    if arch not in ("x86_64", "aarch64") or system not in ("linux", "macos"):
        raise GateFailure("missing or unsupported CPU architecture or OS")
    targets = ([f"{arch}-apple-darwin"] if system == "macos" else
               [f"{arch}-unknown-linux-gnu", f"{arch}-unknown-linux-musl"])
    if manifest["target"] not in targets or rustc["host"] != manifest["target"]:
        raise GateFailure("target, rustc host and native platform disagree")
    return index


def hash_artifacts(directory, inputs):
    """Hash each expected file below directory. Return the rows and the file of each key."""
    root = directory.resolve()
    rows = []
    paths = {}
    seen = set()
    for key, row in sorted(inputs.items()):
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise GateFailure(f"missing or invalid artifact {describe(key)}")
        if path in seen:
            raise GateFailure(f"reused artifact file {describe(key)}")
        seen.add(path)
        paths[key] = path
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
                size += len(chunk)
        rows.append({**dict(zip(KEY, key)), "size": size, "sha256": digest.hexdigest()})
    return rows, paths


def make_manifest(directory, input_set, features):
    input_hash, inputs = read_input_set(input_set)
    rows, _ = hash_artifacts(directory, inputs)
    manifest = {"schema_version": 1, **host_metadata(), "features": sorted(features),
                "input_set_sha256": input_hash, "artifacts": rows}
    validate(manifest)
    return manifest


def check_keys(expected, actual, label):
    diff = expected.keys() ^ actual.keys()
    if diff:
        key = min(diff)
        problem = "missing" if key in expected else "extra"
        raise GateFailure(f"{label}: {problem} artifact {describe(key)}")


def compare(manifests, input_set=None):
    """Validate every host against the first and optionally a reviewed input set."""
    if len(manifests) < 2:
        raise GateFailure("need at least two native runs")
    first = manifests[0]
    reference = validate(first)
    if input_set is not None:
        input_hash, inputs = read_input_set(input_set)
        if first["input_set_sha256"] != input_hash:
            raise GateFailure("input_set_sha256 differs from reviewed inputs")
        check_keys(inputs, reference, "first run")
    hosts = {(first["os"], first["arch"])}
    for i, other in enumerate(manifests[1:], start=2):
        actual = validate(other)
        host = other["os"], other["arch"]
        if host in hosts:
            raise GateFailure("duplicate host architecture for the same OS")
        hosts.add(host)
        label = f"run 1 vs run {i}"
        for field in COMMON:
            if first[field] != other[field]:
                raise GateFailure(f"{label}: {field} differs")
        if set(first["features"]) != set(other["features"]):
            raise GateFailure(f"{label}: features differ")
        for field in first["rustc"]:
            if field != "host" and first["rustc"][field] != other["rustc"][field]:
                raise GateFailure(f"{label}: rustc {field} differs")
        check_keys(reference, actual, label)
        for key in sorted(reference):
            a, b = reference[key], actual[key]
            if a["sha256"] != b["sha256"] or a["size"] != b["size"]:
                raise GateFailure(f"{label}: {describe(key)} differs: "
                                  f"{a['sha256']} ({a['size']} bytes) vs "
                                  f"{b['sha256']} ({b['size']} bytes)")
    if not REQUIRED <= hosts:
        raise GateFailure("need native Linux x86_64 and macOS aarch64")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--emit", type=Path, metavar="RUN_DIR")
    mode.add_argument("--compare", type=Path, nargs="+", metavar="MANIFEST")
    parser.add_argument("--input-set", type=Path, help="reviewed JSON inventory and settings")
    parser.add_argument("--feature", action="append", default=[], help="enabled Cargo feature")
    args = parser.parse_args(argv)
    try:
        if args.emit is not None:
            if args.input_set is None:
                parser.error("--emit requires --input-set")
            manifest = make_manifest(args.emit, args.input_set, args.feature)
            with (args.emit / "artifacts.json").open("x", encoding="utf-8") as out:
                json.dump(manifest, out, indent=2)
                out.write("\n")
            print("wrote artifacts.json")
        else:
            if args.feature or len(args.compare) < 2:
                parser.error("--compare needs at least two manifests and no --feature")
            compare([load_json(path.read_bytes()) for path in args.compare], args.input_set)
            print("cross-host artifact digests match")
    except SchemaError as error:
        parser.error(str(error))
    except GateFailure as error:
        print(f"compare_artifacts: {error}", file=sys.stderr)
        return 1
    except (OSError, RuntimeError) as error:
        print(f"compare_artifacts: file operation failed ({type(error).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
