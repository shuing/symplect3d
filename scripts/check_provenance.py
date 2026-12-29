#!/usr/bin/env python3
"""Check source-tree provenance and regenerate credits offline.

This profile covers bundled MIT texts, assets and design references. New license
choices and dedications need review. Cargo dependencies and release archives
are outside this source-tree check.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile


REGISTER = "compliance/sources.json"
NOTICES = "THIRD_PARTY_NOTICES.md"
LICENSES = {"SYM": "LICENSE", "ARM": "LICENSES/Arm-MIT.txt"}
REFERENCES = ("PHY", "INT", "NAT")
SOURCE_TYPES = {".rs", ".py", ".cpp", ".h", ".ispc", ".md", ".toml", ".lock", ".yml"}
ASSET_TYPES = {".jpg", ".webp", ".svg", ".csv", ".json", ".wgsl"}
LOCAL_DIRS = {".git", ".serena", "out", "target", "tmp", "benchmarks/languages/target"}
LOCAL_PATH = re.compile(r"/(?:Users|home)/[^/\s]+", re.I)
GPL = re.compile(
    r"\b[AL]?GPL[- v]?\d|GNU\s+(?:AFFERO\s+|LESSER\s+)?GENERAL\s+PUBLIC\s+LICENSE"
    r"|SPDX-License-Identifier:\s*[AL]?GPL\b",
    re.I,
)
DEDICATION = re.compile(r"\bCC0\b|creativecommons\.org/publicdomain/zero/", re.I)
FORBIDDEN = re.compile(r"\b(?:blender|engine/third_party)/|\b(?:import|from)\s+bpy\b|\bbpy\.", re.I)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_object(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result), "duplicate register key")
    return result


def check_markers(name, text):
    # Exempt only the documented shared folder and the existing redaction fixture.
    if name == "docs/distributed-rendering.md":
        text = text.replace("\x60/Users" + "/Shared/farm\x60", "")
    if name == "scripts/test_release_check.py":
        text = re.sub(r'/home[/]somebody(?=/x |")', "", text)
    normalized = re.sub(r"[\\/]+", "/", text)
    require(not LOCAL_PATH.search(normalized), f"{name}: local home path")
    require(not FORBIDDEN.search(normalized), f"{name}: prohibited source")
    require(not DEDICATION.search(text), f"{name}: no approved public-domain dedication")
    # A mention in documentation isn't a license header.
    if name.endswith(".md"):
        text = "\n".join(line for line in text.splitlines() if "spdx-license-identifier" in line.lower())
    require(not GPL.search(text), f"{name}: prohibited GPL license")
    require("version https://" + "git-lfs.github.com/spec/v1" not in text, f"{name}: LFS pointer")


def fail_walk(error):
    raise error


def checkout_files(root):
    for directory, dirs, files in os.walk(root, onerror=fail_walk):
        base = Path(directory)
        for item in dirs.copy():
            path = base / item
            name = path.relative_to(root).as_posix()
            if name in LOCAL_DIRS or item == "__pycache__":
                dirs.remove(item)
                continue
            require(not path.is_symlink(), f"{name}: symlink")
            require(item != ".git", "nested repository")
        for item in files:
            path = base / item
            name = path.relative_to(root).as_posix()
            if name == ".git" or item == ".DS_Store":
                continue
            require(not path.is_symlink() and path.is_file(), f"{name}: expected a regular file")
            require(item != ".git", "nested repository")
            yield name, path


def check_tree(root, inventory):
    remaining = set(inventory)
    for name, path in checkout_files(root):
        check_markers("file name", name)
        if name == NOTICES:
            continue  # Compared byte for byte after rendering, or replaced on --generate.
        suffix = path.suffix.lower()
        require(suffix not in {".zip", ".whl", ".gz", ".tar", ".exe", ".dylib", ".so"},
                f"{name}: prohibited archive or binary")
        require(path.stat().st_size <= 16 * 1024 * 1024, f"{name}: too large for source review")
        data = path.read_bytes()
        if name in inventory:
            require(suffix in ASSET_TYPES, f"{name}: unsupported asset type")
            remaining.remove(name)
            require(hashlib.sha256(data).hexdigest() == inventory[name], f"{name}: asset hash mismatch")
        elif name not in LICENSES.values() and name != REGISTER and path.name != ".gitignore":
            require(suffix in SOURCE_TYPES, f"{name}: unregistered file")
        if suffix == ".jpg":
            require(data.startswith(b"\xff\xd8\xff"), f"{name}: invalid JPEG signature")
        elif suffix == ".webp":
            require(data[:4] == b"RIFF" and data[8:12] == b"WEBP", f"{name}: invalid WebP signature")
        else:
            require(b"\0" not in data, f"{name}: unexpected binary")
            text = data.decode("utf-8")
            svg = re.match(r"\s*(?:<\?xml.*?\?>\s*)?<svg\b", text, re.I | re.S)
            require(bool(svg) == (suffix == ".svg"), f"{name}: unexpected SVG content")
            check_markers(name, text)
    require(not remaining, "missing inventory files: " + ", ".join(sorted(remaining)))


def validate(root):
    path = root / REGISTER
    require(not path.parent.is_symlink() and not path.is_symlink() and path.is_file(),
            "expected a regular register file")
    record = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
    # Check decoded strings as well as raw files, including escaped paths.
    check_markers(REGISTER, json.dumps(record, ensure_ascii=False).replace("\\/", "/"))
    require(record["version"] == 1, "unsupported register version")
    sources = record["sources"]
    require(set(sources) == set(LICENSES) | set(REFERENCES), "unexpected or missing source IDs")
    inventory = record["inventory"]
    require(inventory["source"] == "SYM" and re.fullmatch("[0-9a-f]{40}", inventory["revision"])
            and isinstance(inventory["files"], dict) and isinstance(inventory["history"], dict),
            "invalid inventory origin")
    for name in inventory["files"]:
        require(any(name.startswith(prefix) and history.strip()
                    for prefix, history in inventory["history"].items()),
                f"{name}: missing inventory history")
    check_tree(root, inventory["files"])
    for key, source in sources.items():
        require(source["name"].strip(), f"{key}: missing name")
        require(re.fullmatch(r"Copyright \(c\) \d{4}(?:-\d{4})? \S.*", source.get("copyright", ""))
                and not re.search(r"\b(unknown|tbd|anonymous)\b", source["copyright"], re.I),
                f"{key}: missing copyright or owner")
        require(re.fullmatch("[0-9a-f]{64}", source["sha256"]), f"{key}: invalid license digest")
        if key in LICENSES:
            require(source["kind"] == ("original" if key == "SYM" else "port")
                    and source["selected"] == source["spdx"] == "MIT"
                    and source["license"] == LICENSES[key], f"{key}: unapproved license")
            license_path = root / LICENSES[key]
            require(license_path.is_file(), f"{key}: missing license text")
            data = license_path.read_bytes()
            require(source["copyright"] in data.decode().splitlines(), f"{key}: missing copyright line")
            require(hashlib.sha256(data).hexdigest() == source["sha256"], f"{key}: license hash mismatch")
        else:
            require(source["kind"] == "inspiration" and "selected" not in source,
                    f"{key}: reference only")
            require(source["spdx"] == ("MIT OR Apache-2.0" if key == "PHY" else "MIT"),
                    f"{key}: unexpected upstream license")
            require(re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", source["url"])
                    and re.fullmatch("[0-9a-f]{40}", source["commit"])
                    and source["license"] == ("engine/LICENSE-MIT" if key == "PHY" else "LICENSE"),
                    f"{key}: invalid upstream reference")
    arm = sources["ARM"]
    require(arm["source"] == "src/math/portable.rs"
            and arm["copyright"] in (root / arm["source"]).read_text(encoding="utf-8"),
            "ARM: missing source copyright")
    return sources


def render(sources):
    project, arm = sources["SYM"], sources["ARM"]
    lines = [
        "# Third-party notices and credits",
        "",
        "<!-- Generated by python3 scripts/check_provenance.py --generate -->",
        "",
        f'{project["name"]} code is licensed under [MIT]({project["license"]}).',
        project["copyright"],
        "",
        f'## ARM — {arm["name"]}',
        "",
        f'{arm["copyright"]} · [MIT license]({arm["license"]})',
        "",
        f'[{arm["source"]}]({arm["source"]}) — {arm["description"]}',
        "",
        "## Design references",
        "",
        "No code, add-ons, binaries, data or media from the following projects are bundled.",
        "No upstream endorsement is implied.",
    ]
    for key in REFERENCES:
        ref = sources[key]
        base = f'{ref["url"]}/blob/{ref["commit"]}'
        lines.extend([
            "",
            f"### {key} — design credit",
            "",
            f'[{ref["name"]}]({base}/README.md)',
            "",
            f'{ref["copyright"]} · {ref["scope"]} under {ref["spdx"]} '
            f'([upstream license]({base}/LICENSE))',
            "",
            ref["description"],
        ])
    return ("\n".join(lines) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--generate", action="store_true", help="write the validated notices")
    mode.add_argument("--check", action="store_true", help="fail if notices differ")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = root / NOTICES
    try:
        expected = render(validate(root))
        if args.generate:
            with tempfile.TemporaryDirectory(dir=root) as work:
                temp = Path(work) / NOTICES
                temp.write_bytes(expected)
                temp.replace(output)
        else:
            require(output.is_file() and output.read_bytes() == expected,
                    f"{NOTICES}: missing or stale, run --generate")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        message = error.strerror if isinstance(error, OSError) else str(error)
        print(f"provenance: {message}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
