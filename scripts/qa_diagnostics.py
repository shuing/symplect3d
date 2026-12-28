#!/usr/bin/env python3
"""Inspect symplect3d Beauty/Clay PNGs and optionally verify their Rust QA report.

Chroma and RGB8 exposure are measured directly. Canny overlap and Sobel
correlation describe shading-dependent edges. Only the engine has access to
the common primary hits that establish geometry parity.

Optional checks, which leave the report and the exit code as they are:
--next-beauty with --motion (a .flo file of `symplect3d render --motion`, beside
its _mask.png and _ids.png) brings the next frame back along the exact motion and
reports the mean difference for each surface ID, in steps of 1/255. Compare two
pictures of the same pass, not the two sides of a timeline cut.
--overlay-out draws the Clay edges over Beauty. --grid lays labelled pictures side
by side, with or without a Beauty and Clay pair.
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
# Visibility values of the motion mask, as in src/motion.rs.
UNKNOWN, OUTSIDE, HIDDEN, VISIBLE = 0, 64, 128, 255
# BGR colours of the edge overlay.
EDGE_MATCHED = (0, 255, 0)      # Clay edge that Beauty shows too
EDGE_UNMATCHED = (0, 0, 255)    # Clay edge without a Beauty edge nearby
EDGE_SILHOUETTE = (0, 255, 255)  # Clay edge on the border between two surface IDs
ID_BORDER = (255, 255, 0)       # border between IDs where Clay has no edge
GRID_LABEL_HEIGHT = 24
GRID_MAX_PIXELS = 8192 * 8192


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


def read_ids(path: str) -> np.ndarray:
    ids = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if ids is None or ids.dtype != np.uint16 or ids.ndim != 2:
        raise ValueError(f"expected a 16-bit, one-channel surface ID image: {path}")
    return ids


def motion_paths(flo_path: str) -> tuple[str, str]:
    """The mask and ID images that `render --motion` writes beside a .flo file."""
    flo = Path(flo_path)
    return tuple(str(flo.with_name(f"{flo.stem}_{kind}.png")) for kind in ("mask", "ids"))


def read_motion(flo_path: str, shape: tuple[int, int]):
    flow = cv2.readOpticalFlow(flo_path)
    if flow is None or flow.ndim != 3 or flow.shape[2] != 2:
        raise ValueError(f"could not read optical flow: {flo_path}")
    mask_path, ids_path = motion_paths(flo_path)
    mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if mask is None or mask.dtype != np.uint8 or mask.ndim != 2:
        raise ValueError(f"expected an 8-bit, one-channel visibility mask: {mask_path}")
    ids = read_ids(ids_path)
    if not flow.shape[:2] == mask.shape == ids.shape == shape:
        raise ValueError(f"motion files and pictures differ in size: {flo_path}")
    if not np.isin(mask, (UNKNOWN, OUTSIDE, HIDDEN, VISIBLE)).all():
        raise ValueError(f"unknown value in the visibility mask: {mask_path}")
    if not np.all(np.abs(flow[mask == VISIBLE]) < 1e9):
        raise ValueError(f"a visible pixel has no motion: {flo_path}")
    return flow, mask, ids


def temporal_difference(beauty: np.ndarray, following: np.ndarray, flow: np.ndarray,
                        mask: np.ndarray, ids: np.ndarray):
    """Differences after bringing `following` back along `flow`, and the pixels that count.

    A pixel counts if it and its eight neighbours are visible and show the same surface,
    and if its point stays between the pixel centres of the next picture. Borders would
    otherwise mix two surfaces.
    """
    h, w = mask.shape
    kernel = np.ones((3, 3), np.uint8)
    visible = mask == VISIBLE
    interior = cv2.erode(visible.astype(np.uint8), kernel).astype(bool)
    interior &= (cv2.erode(ids, kernel) == ids) & (cv2.dilate(ids, kernel) == ids)
    columns, rows = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    map_x = columns + np.where(visible, flow[:, :, 0], 0.0).astype(np.float32)
    map_y = rows + np.where(visible, flow[:, :, 1], 0.0).astype(np.float32)
    interior &= (map_x >= 0) & (map_x <= w - 1) & (map_y >= 0) & (map_y <= h - 1)
    warped = cv2.remap(following.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    difference = np.abs(warped - beauty.astype(np.float32)).mean(axis=2)
    return difference, interior


def temporal_report(beauty: np.ndarray, following: np.ndarray, flow: np.ndarray,
                    mask: np.ndarray, ids: np.ndarray):
    difference, compared = temporal_difference(beauty, following, flow, mask, ids)
    surfaces = {}
    for surface in np.unique(ids):
        if surface == 0:
            continue
        own = ids == surface
        picked = difference[own & compared]
        surfaces[str(surface)] = {
            "pixels": int(np.count_nonzero(own)),
            "compared": int(picked.size),
            "mean_abs_diff": round(float(picked.mean(dtype=np.float64)), 4) if picked.size else None,
        }
    counts = {f"{name}_px": int(np.count_nonzero(mask == value)) for name, value in
              (("visible", VISIBLE), ("hidden", HIDDEN), ("outside", OUTSIDE),
               ("unknown", UNKNOWN))}
    return {**counts, "surfaces": surfaces}, difference, compared


def write_temporal_map(directory: str, difference: np.ndarray, compared: np.ndarray) -> str:
    """Eight times the difference where pixels were compared, dark blue elsewhere."""
    grey = np.clip(difference * 8.0, 0, 255).astype(np.uint8)
    image = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    image[~compared] = (64, 0, 0)
    Path(directory).mkdir(parents=True, exist_ok=True)
    path = str(Path(directory) / "diag_temporal_diff.png")
    save_image(path, image)
    return path


def save_image(path: str, image: np.ndarray) -> None:
    if not cv2.imwrite(path, image):
        raise OSError(f"could not write diagnostic PNG: {path}")


def edge_overlay(beauty: np.ndarray, clay: np.ndarray, ids: np.ndarray | None):
    """Beauty with the Clay edges on top, in the colours of EDGE_* and ID_BORDER."""
    gray = [cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for image in (beauty, clay)]
    b_edges, c_edges = (cv2.Canny(image, 50, 150) > 0 for image in gray)
    kernel = np.ones((3, 3), np.uint8)
    matched = c_edges & (cv2.dilate(b_edges.astype(np.uint8), kernel) > 0)
    silhouette = np.zeros_like(c_edges)
    border = np.zeros_like(c_edges)
    if ids is not None:
        # One pixel on each side of a horizontal or vertical change of ID.
        border[:, :-1] |= ids[:, :-1] != ids[:, 1:]
        border[:-1, :] |= ids[:-1, :] != ids[1:, :]
        near = cv2.dilate(border.astype(np.uint8), kernel) > 0
        silhouette = c_edges & near
        border &= ~(cv2.dilate(c_edges.astype(np.uint8), kernel) > 0)
    image = beauty.copy()
    layers = {
        "id_border_only_px": (border, ID_BORDER),
        "matched_px": (matched & ~silhouette, EDGE_MATCHED),
        "unmatched_px": (c_edges & ~matched & ~silhouette, EDGE_UNMATCHED),
        "silhouette_px": (silhouette, EDGE_SILHOUETTE),
    }
    for pixels, colour in layers.values():
        image[pixels] = colour
    return image, {name: int(np.count_nonzero(pixels)) for name, (pixels, _) in layers.items()}


def comparison_grid(items: list[tuple[str, np.ndarray]], columns: int | None = None) -> np.ndarray:
    """Pictures with their labels, row by row. Smaller ones are padded, never scaled."""
    if not items:
        raise ValueError("a grid needs at least one picture")
    if columns is None:
        columns = int(np.ceil(np.sqrt(len(items))))
    if columns < 1:
        raise ValueError("a grid needs at least one column")
    columns = min(columns, len(items))
    for label, _ in items:
        if not (label.isascii() and label.isprintable() and label):
            raise ValueError(f"grid labels must be printable ASCII: {label!r}")
    cell_w = max(image.shape[1] for _, image in items)
    cell_h = max(image.shape[0] for _, image in items) + GRID_LABEL_HEIGHT
    rows = (len(items) + columns - 1) // columns
    gap = 4
    width = columns * cell_w + (columns - 1) * gap
    height = rows * cell_h + (rows - 1) * gap
    if width * height > GRID_MAX_PIXELS:
        raise ValueError("the grid would exceed 67108864 pixels")
    grid = np.full((height, width, 3), 96, np.uint8)
    for i, (label, image) in enumerate(items):
        row, column = divmod(i, columns)
        x, y = column * (cell_w + gap), row * (cell_h + gap)
        cell = grid[y:y + cell_h, x:x + cell_w]
        cell[:] = 0
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.5
        text_w = cv2.getTextSize(label, font, scale, 1)[0][0]
        if text_w > cell_w - 8:
            scale *= max(cell_w - 8, 1) / text_w
        cv2.putText(cell, label, (4, 17), font, scale, (255, 255, 255), 1, cv2.LINE_AA)
        top = GRID_LABEL_HEIGHT
        cell[top:top + image.shape[0], :image.shape[1]] = image
    return grid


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


def add_checks(report: dict, args: argparse.Namespace) -> None:
    """The fields and files of the optional checks."""
    beauty = read_rgb8(args.beauty)
    ids = read_ids(args.surface_ids) if args.surface_ids else None
    if args.motion:
        following = read_rgb8(args.next_beauty)
        if following.shape != beauty.shape:
            raise ValueError("resolution mismatch between --beauty and --next-beauty")
        flow, mask, motion_ids = read_motion(args.motion, beauty.shape[:2])
        report["temporal"], difference, compared = temporal_report(
            beauty, following, flow, mask, motion_ids)
        if args.diag_out:
            report["diagnostic_maps"].append(
                write_temporal_map(args.diag_out, difference, compared))
        if ids is None:
            ids = motion_ids
    if args.overlay_out:
        if ids is not None and ids.shape != beauty.shape[:2]:
            raise ValueError("resolution mismatch between --beauty and --surface-ids")
        image, counts = edge_overlay(beauty, read_rgb8(args.clay), ids)
        save_image(args.overlay_out, image)
        report["edge_overlay"] = {"path": args.overlay_out, **counts}


def add_grid(report: dict, args: argparse.Namespace) -> None:
    items = []
    for spec in args.grid:
        label, separator, path = spec.partition("=")
        if not separator or not path:
            raise ValueError(f"--grid expects LABEL=PATH, got {spec!r}")
        items.append((label, read_rgb8(path)))
    save_image(args.grid_out, comparison_grid(items, args.grid_columns))
    report["grid"] = {"path": args.grid_out, "cells": len(items)}


def main() -> int:
    parser = argparse.ArgumentParser(description="symplect3d OpenCV visual QA diagnostics")
    parser.add_argument("--beauty", help="Path to Beauty PNG")
    parser.add_argument("--clay", help="Path to Clay PNG")
    parser.add_argument("--clay-behind", help="Path to a Clay PNG of what lies behind clear surfaces")
    parser.add_argument("--qa-json", help="Rust QA report for this exact pair")
    parser.add_argument("--diag-out", help="Directory for diagnostic PNG maps")
    parser.add_argument("--next-beauty", help="Beauty PNG of the next frame, needs --motion")
    parser.add_argument("--motion", help="Exact motion to the next frame, a .flo file")
    parser.add_argument("--surface-ids", help="16-bit surface ID PNG for --overlay-out")
    parser.add_argument("--overlay-out", help="PNG of the Clay edges over Beauty")
    parser.add_argument("--grid", action="append", metavar="LABEL=PATH",
                        help="Picture of a comparison grid, repeat for each")
    parser.add_argument("--grid-out", help="PNG of the comparison grid")
    parser.add_argument("--grid-columns", type=int, help="Columns of the grid")
    args = parser.parse_args()
    missing = [f"--{name}" for name in ("beauty", "clay") if getattr(args, name) is None]
    grid_only = bool(args.grid) and len(missing) == 2
    if missing and not grid_only:
        parser.error(f"the following arguments are required: {', '.join(missing)}")
    if bool(args.next_beauty) != bool(args.motion):
        parser.error("--next-beauty and --motion need each other")
    if bool(args.grid) != bool(args.grid_out) or (args.grid_columns is not None and not args.grid):
        parser.error("--grid and --grid-out need each other")
    if args.surface_ids and not args.overlay_out:
        parser.error("--surface-ids needs --overlay-out")
    pair_options = (args.clay_behind, args.qa_json, args.diag_out, args.motion, args.overlay_out)
    if grid_only and any(pair_options):
        parser.error("these checks need --beauty and --clay")
    cv2.setNumThreads(2)
    try:
        if grid_only:
            report = {"pass": True}
        else:
            report = analyze_pair(args.beauty, args.clay, args.qa_json, args.diag_out,
                                  args.clay_behind)
            add_checks(report, args)
        if args.grid:
            add_grid(report, args)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, RecursionError, cv2.error) as error:
        parser.error(str(error))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
