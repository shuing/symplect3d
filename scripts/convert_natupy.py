# SPDX-License-Identifier: MIT
# Source data from mino-minomushi/NatuPy · MIT · Copyright (c) 2026 るー (@ru__ru__ru__ru)
# Repack 400_bra.json for adult avatars only. No medical or garment performance claims.
# See LICENSES/NatuPy-MIT.txt.
"""Pack only NatuPy 400_bra for the opt-in adult-motion feature.

Run python3 scripts/convert_natupy.py PATH_TO_NATUPY from the repository root.
Use https://github.com/mino-minomushi/NatuPy at dfc65a6cee27d32ca167632c95808764f6039b1a.
The source hashes pin the complete schema, values and key order. The output
is a single row-major stream of little-endian binary64 values, without padding.
No Python or conversion step is needed to build or run the Rust library.
"""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

HASHES = {
    "LICENSE": "d5f37752b272687b9acb9d6a70fb906e200059ebe286591945eafba28901c951",
    "src/natupy/model.py": "bdd95a8cceef6e2f5a76a3939b2ce20ed06d7ac295e50812f5c0f0720f9bae4f",
    "src/natupy/data/400_bra.json": "38571186f892e1bde2129ff3b19ea008bbe9af98587819f7fa10dde4065e5567",
}


def numbers(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from numbers(item)
    elif isinstance(value, list):
        for item in value:
            yield from numbers(item)
    elif math.isfinite(value):
        yield float(value)
    else:
        raise ValueError("non-finite coefficient")


def convert(root):
    files = {}
    for name, expected in HASHES.items():
        data = (root / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"unexpected NatuPy source: {name}")
        files[name] = data
    if files["LICENSE"] != Path("LICENSES/NatuPy-MIT.txt").read_bytes():
        raise ValueError("MIT notice mismatch")

    # Only metadata is omitted. The decoder follows the pinned object's order.
    case = json.loads(files["src/natupy/data/400_bra.json"])
    del case["volume_ml"], case["condition"], case["readout400"]["kind"]
    values = list(numbers(case))
    packed = struct.pack(f"<{len(values)}d", *values)
    pairs = zip(values, struct.iter_unpack("<d", packed), strict=True)
    if any(x.hex() != y.hex() for x, (y,) in pairs):
        raise ValueError("binary64 conversion changed a coefficient")
    path = Path("src/soft_tissue/400_bra.bin")
    path.write_bytes(packed)
    print(path, len(values), len(packed), hashlib.sha256(packed).hexdigest())


if __name__ == "__main__":
    convert(Path(sys.argv[1]))
