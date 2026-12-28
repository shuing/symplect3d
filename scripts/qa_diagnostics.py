#!/usr/bin/env python3
"""Inspect symplect3d Beauty/Clay PNGs and optionally verify their Rust QA report.

Chroma and RGB8 exposure are measured directly. Canny overlap and Sobel
correlation describe shading-dependent edges. Only the engine has access to
the common primary hits that establish geometry parity.
"""

import argparse
import json
from pathlib import Path
import re
import sys
import zlib

import cv2
import numpy as np

# Clipped white means every channel of a Beauty pixel reaches this code value, as in
# src/qa.rs. The engine's tone curve keeps the darkest channel at or below 252.35
# before dithering, so 255 is out of reach, and from 250 up highlight detail is gone.
CLIPPED_WHITE = 250


def read_rgb8(path: str) -> np.ndarray:
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"could not read image: {path}")
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"expected an 8-bit, three-channel image: {path}")
    return image  # OpenCV stores BGR


def rgb_crc32(bgr: np.ndarray) -> int:
    return zlib.crc32(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def mean_luma(bgr: np.ndarray) -> float:
    """Match the Rust Rec.709 weights on sRGB bytes, including tinted Clay."""
    blue, green, red, _ = cv2.mean(bgr)
    return round(0.2126 * red + 0.7152 * green + 0.0722 * blue, 3)


def sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(dx, dy)


def gradient_correlation(beauty: np.ndarray, clay: np.ndarray) -> float | None:
    """Pearson correlation of Sobel magnitudes, undefined for a constant map."""
    b = sobel_magnitude(beauty)
    c = sobel_magnitude(clay)
    b_mean, b_std = cv2.meanStdDev(b)
    c_mean, c_std = cv2.meanStdDev(c)
    scale = b_std.item() * c_std.item()
    if scale == 0.0:
        return None
    product = np.einsum("ij,ij->", b, c, dtype=np.float64) / b.size
    corr = (product - b_mean.item() * c_mean.item()) / scale
    return round(float(np.clip(corr, -1.0, 1.0)), 6)


def read_engine_report(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or type(data.get("pass")) is not bool:
        raise ValueError("expected a Rust QA object with a boolean pass field")
    for key in ("width", "height", "beauty_crc32", "clay_crc32",
                "geometry_parity_mismatch_px", "clay_max_chroma_diff", "clay_non_neutral_px"):
        if type(data.get(key)) is not int or data[key] < 0:
            raise ValueError(f"missing or invalid Rust QA field: {key}")
    digest = data.get("geometry_hash")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{16}", digest):
        raise ValueError("invalid Rust geometry_hash")
    return data


def edge_overlap(b_edges: np.ndarray, c_edges: np.ndarray) -> float | None:
    """Fraction of Clay edges within a 3x3 neighborhood of any Beauty edge."""
    dilated = cv2.dilate(b_edges, np.ones((3, 3), np.uint8))
    count = cv2.countNonZero(c_edges)
    matched = cv2.countNonZero(cv2.bitwise_and(c_edges, dilated))
    return round(matched / count, 4) if count else None


def write_maps(directory: str, beauty: np.ndarray, clay: np.ndarray,
               b_edges: np.ndarray, c_edges: np.ndarray, chroma: np.ndarray) -> list[str]:
    dest = Path(directory)
    dest.mkdir(parents=True, exist_ok=True)
    written = []

    def save(name: str, image: np.ndarray) -> None:
        path = str(dest / name)
        if not cv2.imwrite(path, image):
            raise OSError(f"could not write diagnostic PNG: {path}")
        written.append(path)

    overlay = np.zeros_like(beauty)
    overlay[:, :, 1] = c_edges
    overlay[:, :, 2] = b_edges
    save("diag_edge_overlay.png", overlay)

    heat = cv2.applyColorMap(cv2.convertScaleAbs(chroma, alpha=32), cv2.COLORMAP_INFERNO)
    heat[chroma == 0] = 0
    save("diag_clay_chroma_heatmap.png", heat)

    width = beauty.shape[1]
    mid = width // 2
    split = beauty.copy()
    split[:, mid:] = clay[:, mid:]
    if width >= 4:
        split[:, mid - 1:mid + 1] = 220
    save("diag_split_beauty_clay.png", split)
    return written


def analyze_pair(beauty_path: str, clay_path: str, qa_json_path: str | None = None,
                 out_dir: str | None = None, clay_behind_path: str | None = None) -> dict:
    beauty = read_rgb8(beauty_path)
    clay = read_rgb8(clay_path)
    if beauty.shape != clay.shape:
        raise ValueError(f"resolution mismatch: beauty={beauty.shape} vs clay={clay.shape}")
    h, w, _ = beauty.shape
    total_px = h * w
    chroma = np.ptp(clay, axis=2)  # max channel minus min channel, in [0, 255]
    max_chroma = int(chroma.max())
    non_neutral = int(np.count_nonzero(chroma))

    b_gray = cv2.cvtColor(beauty, cv2.COLOR_BGR2GRAY)
    c_gray = cv2.cvtColor(clay, cv2.COLOR_BGR2GRAY)
    correlation = gradient_correlation(b_gray, c_gray)
    b_edges = cv2.Canny(b_gray, 50, 150)
    c_edges = cv2.Canny(c_gray, 50, 150)
    overlap = edge_overlap(b_edges, c_edges)
    white = cv2.countNonZero(cv2.inRange(beauty, (CLIPPED_WHITE,) * 3, (255, 255, 255)))

    passed = non_neutral == 0
    engine_matches = parity = digest = None
    if qa_json_path is not None:
        engine = read_engine_report(qa_json_path)
        engine_matches = (
            (engine["width"], engine["height"]) == (w, h)
            and engine["beauty_crc32"] == rgb_crc32(beauty)
            and engine["clay_crc32"] == rgb_crc32(clay)
        )
        if engine_matches:
            parity = engine["geometry_parity_mismatch_px"]
            digest = engine["geometry_hash"]
        passed = (
            passed and engine_matches and engine["pass"] and parity == 0
            and engine["clay_max_chroma_diff"] == max_chroma
            and engine["clay_non_neutral_px"] == non_neutral
        )

    # The third image gets its own fields. The engine report has no checksum for it.
    extra = {}
    if clay_behind_path is not None:
        behind = read_rgb8(clay_behind_path)
        if behind.shape != beauty.shape:
            raise ValueError(f"resolution mismatch: beauty={beauty.shape} vs clay_behind={behind.shape}")
        behind_chroma = np.ptp(behind, axis=2)
        behind_edges = cv2.Canny(cv2.cvtColor(behind, cv2.COLOR_BGR2GRAY), 50, 150)
        extra = {
            "clay_behind_max_chroma_diff": int(behind_chroma.max()),
            "clay_behind_non_neutral_px": int(np.count_nonzero(behind_chroma)),
            "clay_behind_edge_overlap_ratio": edge_overlap(b_edges, behind_edges),
        }
        passed = passed and extra["clay_behind_non_neutral_px"] == 0

    maps = write_maps(out_dir, beauty, clay, b_edges, c_edges, chroma) if out_dir else []
    return {
        "resolution": f"{w}x{h}",
        "total_pixels": total_px,
        "clay_max_chroma_diff": max_chroma,
        "clay_non_neutral_px": non_neutral,
        "clay_pct_neutral": round(100.0 * (1.0 - non_neutral / total_px), 6),
        "engine_matches_images": engine_matches,
        "geometry_parity_mismatch_px": parity,
        "geometry_hash": digest,
        "sobel_gradient_correlation": correlation,
        "clay_edge_overlap_ratio": overlap,
        "beauty_mean_luma": mean_luma(beauty),
        "clay_mean_luma": mean_luma(clay),
        "beauty_clipped_white_pct": round(white / total_px * 100.0, 4),
        "diagnostic_maps": maps,
        "pass": passed,
        **extra,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="symplect3d OpenCV visual QA diagnostics")
    parser.add_argument("--beauty", required=True, help="Path to Beauty PNG")
    parser.add_argument("--clay", required=True, help="Path to Clay PNG")
    parser.add_argument("--clay-behind", help="Path to a Clay PNG of what lies behind clear surfaces")
    parser.add_argument("--qa-json", help="Rust QA report for this exact pair")
    parser.add_argument("--diag-out", help="Directory for diagnostic PNG maps")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    try:
        report = analyze_pair(args.beauty, args.clay, args.qa_json, args.diag_out,
                              args.clay_behind)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, RecursionError, cv2.error) as error:
        parser.error(str(error))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
