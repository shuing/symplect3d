#!/usr/bin/env python3
"""Rebuilds the pictures of the README in docs/images.

    python3 docs/figures/build.py [--plates-only] [--works DIR] [--pair BEAUTY CLAY]

Needs Cargo, numpy and OpenCV 5 (opencv-python-headless), and cwebp for --pair. The
plates and the stages come from this repository alone. The works of the owner and the 4K
pair are not part of it, so those pictures stay as they are unless their sources are given.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True

from plates import PLATES, dependencies  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def example(name, *args):
    subprocess.run(["cargo", "run", "--locked", "--release", "--example", name, "--",
                    *map(str, args)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--works", type=Path, help="folder with 1.jpg to 8.jpg")
    parser.add_argument("--pair", type=Path, nargs=2, metavar=("BEAUTY", "CLAY"))
    parser.add_argument("--plates-only", action="store_true", help="skip the rendered stages")
    args = parser.parse_args()

    images = ROOT / "docs" / "images"
    (images / "plates").mkdir(parents=True, exist_ok=True)
    work = ROOT / "out" / "figures"
    example("figure_data", work / "figure_data.json")
    data = json.loads((work / "figure_data.json").read_text())
    data["uses"] = dependencies(ROOT / "src")
    for name, draw in PLATES.items():
        for theme in ("light", "dark"):
            draw(data, theme, False).save(images / "plates" / f"{name}-{theme}.svg")
            draw(data, theme, True).save(images / "plates" / f"{name}-narrow-{theme}.svg")
    if args.plates_only and not args.works and not args.pair:
        return
    import photos  # needs OpenCV; the plates need only NumPy

    if not args.plates_only:
        example("render_stages", 1600, 900, 4, work / "stages")
        photos.stages(work / "stages", images)
    if args.works:
        photos.cover(args.works / "6.jpg", images)
        photos.works(args.works, images)
    if args.pair:
        photos.versus(*args.pair, images)


if __name__ == "__main__":
    main()
