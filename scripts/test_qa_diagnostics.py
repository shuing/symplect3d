"""Run from the repository root with python3 -m unittest scripts/test_qa_diagnostics.py."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

# Running this file by path puts the repository root on sys.path, not this directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qa_diagnostics as qa  # noqa: E402


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.b = str(self.root / "beauty.png")
        self.c = str(self.root / "clay.png")
        self.report = self.root / "qa.json"
        self.image = np.zeros((12, 16, 3), np.uint8)
        self.image[:, 8:] = 255
        self.assertTrue(cv2.imwrite(self.b, self.image))
        self.assertTrue(cv2.imwrite(self.c, self.image))

    def write_report(self, **changes):
        data = {
            "width": 16, "height": 12, "geometry_hash": "0123456789abcdef",
            "geometry_parity_mismatch_px": 0, "pass": True,
            "beauty_crc32": qa.rgb_crc32(self.image), "clay_crc32": qa.rgb_crc32(self.image),
            "clay_non_neutral_px": 0, "clay_max_chroma_diff": 0,
        }
        data.update(changes)
        self.report.write_text(json.dumps(data), encoding="utf-8")
        return qa.analyze_pair(self.b, self.c, str(self.report))

    def run_cli(self, *args):
        stdout = io.StringIO()
        with (patch.object(sys, "argv", ["qa_diagnostics.py", *args]),
              contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO())):
            try:
                code = qa.main()
            except SystemExit as error:
                code = error.code
        return code, stdout.getvalue()

    def test_exit_codes_separate_failed_qa_from_bad_input(self):
        self.write_report()
        pair = ("--beauty", self.b, "--clay", self.c)
        code, text = self.run_cli(*pair, "--qa-json", str(self.report))
        self.assertEqual((code, json.loads(text)["pass"]), (0, True))
        self.write_report(beauty_crc32=0)
        code, text = self.run_cli(*pair, "--qa-json", str(self.report))
        self.assertEqual((code, json.loads(text)["pass"]), (1, False))
        self.report.write_text("{", encoding="utf-8")
        for args in ((*pair, "--qa-json", str(self.report)), (*pair, "--diag-out", self.b), pair[:2]):
            self.assertEqual(self.run_cli(*args), (2, ""))
        self.report.write_text("[" * 100_000, encoding="utf-8")
        self.assertEqual(self.run_cli(*pair, "--qa-json", str(self.report)), (2, ""))

    def test_a_third_image_adds_its_own_fields_and_changes_nothing_else(self):
        pair = ("--beauty", self.b, "--clay", self.c)
        code, without = self.run_cli(*pair)
        self.assertEqual(code, 0)
        self.assertNotIn("clay_behind", without)
        behind = str(self.root / "behind.png")
        # One vertical edge, far from the Beauty edge: none of it overlaps.
        image = np.zeros_like(self.image)
        image[:, 3:] = 255
        self.assertTrue(cv2.imwrite(behind, image))
        code, text = self.run_cli(*pair, "--clay-behind", behind)
        report = json.loads(text)
        self.assertEqual(code, 0)
        self.assertEqual(report.pop("clay_behind_edge_overlap_ratio"), 0.0)
        self.assertEqual(report.pop("clay_behind_max_chroma_diff"), 0)
        self.assertEqual(report.pop("clay_behind_non_neutral_px"), 0)
        self.assertEqual(report, json.loads(without))
        self.assertEqual(report["clay_edge_overlap_ratio"], 1.0)
        # The same edge as Beauty overlaps entirely.
        self.assertEqual(qa.analyze_pair(self.b, self.c, clay_behind_path=self.b)
                         ["clay_behind_edge_overlap_ratio"], 1.0)

    def test_a_third_image_must_be_neutral_and_of_the_same_size(self):
        behind = str(self.root / "behind.png")
        image = self.image.copy()
        image[0, 0, 0] = 7
        self.assertTrue(cv2.imwrite(behind, image))
        result = qa.analyze_pair(self.b, self.c, clay_behind_path=behind)
        self.assertFalse(result["pass"])
        self.assertEqual(result["clay_behind_non_neutral_px"], 1)
        self.assertEqual(result["clay_behind_max_chroma_diff"], 7)
        self.assertEqual(result["clay_non_neutral_px"], 0)
        self.assertTrue(cv2.imwrite(behind, self.image[:2]))
        with self.assertRaises(ValueError):
            qa.analyze_pair(self.b, self.c, clay_behind_path=behind)
        with self.assertRaises(ValueError):
            qa.analyze_pair(self.b, self.c, clay_behind_path=str(self.root / "absent.png"))

    def test_matching_edges_and_maps(self):
        result = qa.analyze_pair(self.b, self.c, out_dir=str(self.root))
        self.assertTrue(result["pass"])
        self.assertEqual(result["sobel_gradient_correlation"], 1.0)
        self.assertEqual(result["clay_edge_overlap_ratio"], 1.0)
        self.assertEqual(result["beauty_clipped_white_pct"], 50.0)
        self.assertEqual(len(result["diagnostic_maps"]), 3)
        overlay, heat, split = map(cv2.imread, result["diagnostic_maps"])
        self.assertTrue((overlay == [0, 255, 255]).all(axis=2).any())
        self.assertFalse(heat.any())
        self.assertTrue((split[:, 7:9] == 220).all())

    def test_clipped_white_needs_every_channel_at_250_or_more(self):
        clay = np.zeros((1, 1, 3), dtype=np.uint8)
        self.assertTrue(cv2.imwrite(self.c, clay))
        for pixel, expected in (((250, 250, 250), 100.0), ((249, 249, 249), 0.0),
                                ((249, 255, 255), 0.0), ((255, 249, 255), 0.0),
                                ((255, 255, 249), 0.0)):
            self.assertTrue(cv2.imwrite(self.b, np.array([[pixel]], dtype=np.uint8)))
            result = qa.analyze_pair(self.b, self.c)
            self.assertEqual(result["beauty_clipped_white_pct"], expected, pixel)

    def test_flat_one_pixel_images_have_no_edges_or_unverified_geometry_values(self):
        self.assertTrue(cv2.imwrite(self.b, np.array([[[0, 0, 255]]], dtype=np.uint8)))
        self.assertTrue(cv2.imwrite(self.c, np.zeros((1, 1, 3), dtype=np.uint8)))
        result = qa.analyze_pair(self.b, self.c)
        self.assertEqual(result["beauty_mean_luma"], 54.213)
        for key in ("sobel_gradient_correlation", "clay_edge_overlap_ratio",
                    "geometry_parity_mismatch_px", "geometry_hash", "engine_matches_images"):
            self.assertIsNone(result[key])
        json.dumps(result, allow_nan=False)

    def test_a_single_channel_error_fails_and_lights_up_the_heatmap(self):
        for difference in (1, 255):
            self.image[0, 0, 0] = difference
            self.assertTrue(cv2.imwrite(self.c, self.image))
            result = qa.analyze_pair(self.b, self.c, out_dir=str(self.root))
            self.assertFalse(result["pass"])
            self.assertEqual(result["clay_non_neutral_px"], 1)
            self.assertEqual(result["clay_max_chroma_diff"], difference)
            heat = cv2.imread(result["diagnostic_maps"][1])
            self.assertEqual(np.count_nonzero(heat.any(axis=2)), 1)

    def test_engine_checksums_bind_both_pngs_and_reject_stale_reports(self):
        result = self.write_report()
        self.assertTrue(result["pass"] and result["engine_matches_images"])
        self.assertEqual(result["geometry_parity_mismatch_px"], 0)
        for bad in ({"width": 17}, {"beauty_crc32": 0}, {"clay_crc32": 0}):
            result = self.write_report(**bad)
            self.assertFalse(result["pass"])
            self.assertFalse(result["engine_matches_images"])
            self.assertIsNone(result["geometry_parity_mismatch_px"])
            self.assertIsNone(result["geometry_hash"])
        for bad in ({"pass": False}, {"geometry_parity_mismatch_px": 1}, {"clay_non_neutral_px": 1}):
            self.assertFalse(self.write_report(**bad)["pass"])

    def test_missing_and_malformed_reports_are_errors(self):
        with self.assertRaises(FileNotFoundError):
            qa.analyze_pair(self.b, self.c, str(self.report))
        for bad in ({"geometry_hash": "abc"}, {"pass": "false"},
                    {"geometry_parity_mismatch_px": False}, {"clay_crc32": None}):
            with self.assertRaises(ValueError):
                self.write_report(**bad)

    def test_invalid_images_and_failed_writes_are_errors(self):
        for invalid in (self.image[:2], self.image.astype(np.uint16)):
            self.assertTrue(cv2.imwrite(self.c, invalid))
            with self.assertRaises(ValueError):
                qa.analyze_pair(self.b, self.c)
        with patch.object(cv2, "imwrite", return_value=False):
            with self.assertRaises(OSError):
                qa.analyze_pair(self.b, self.b, out_dir=str(self.root))

    def motion_files(self, flow, mask, ids, name="motion_0000"):
        flo = str(self.root / f"{name}.flo")
        self.assertTrue(cv2.writeOpticalFlow(flo, flow.astype(np.float32)))
        mask_path, ids_path = qa.motion_paths(flo)
        self.assertTrue(cv2.imwrite(mask_path, mask))
        self.assertTrue(cv2.imwrite(ids_path, ids))
        return flo

    def sliding_scene(self, slide):
        """Two surfaces with a pattern. The next picture is the first one moved by
        (5, 2) pixels, with the pattern of surface 2 moved `slide` pixels further."""
        rng = np.random.default_rng(1)
        pattern = cv2.GaussianBlur(rng.integers(0, 256, (80, 120), np.uint8), (0, 0), 2)
        pattern = cv2.cvtColor(cv2.equalizeHist(pattern), cv2.COLOR_GRAY2BGR)
        now = pattern[10:58, 10:74]
        following = pattern[8:56, 5:69].copy()
        following[:, 32:] = pattern[8:56, 37 - slide:69 - slide]
        ids = np.full((48, 64), 1, np.uint16)
        ids[:, 27:] = 2
        flow = np.zeros((48, 64, 2))
        flow[:] = (5, 2)
        mask = np.full((48, 64), qa.VISIBLE, np.uint8)
        return now, following, flow, mask, ids

    def test_exact_motion_cancels_movement_and_a_sliding_pattern_shows(self):
        correct, _, _ = qa.temporal_report(*self.sliding_scene(0))
        slid, _, _ = qa.temporal_report(*self.sliding_scene(3))
        for surface in ("1", "2"):
            self.assertEqual(correct["surfaces"][surface]["mean_abs_diff"], 0.0)
        self.assertEqual(slid["surfaces"]["1"]["mean_abs_diff"], 0.0)
        self.assertGreater(slid["surfaces"]["2"]["mean_abs_diff"], 10.0)

    def test_borders_hidden_and_unknown_pixels_are_left_out(self):
        now, following, flow, mask, ids = self.sliding_scene(0)
        mask[:, :4] = qa.UNKNOWN
        flow[:, :4] = 1e10
        mask[20:24, 10:14] = qa.HIDDEN
        following[20:30, 0:64] = 255 - following[20:30, 0:64]
        mask[18:32] = np.where(mask[18:32] == qa.VISIBLE, qa.OUTSIDE, mask[18:32])
        report, _, compared = qa.temporal_report(now, following, flow, mask, ids)
        for surface in ("1", "2"):
            self.assertEqual(report["surfaces"][surface]["mean_abs_diff"], 0.0)
        # Columns 26 and 27 touch the other surface, column 4 an unknown pixel.
        self.assertFalse(compared[:, [0, 3, 4, 26, 27]].any())
        self.assertTrue(compared[5, 5] and compared[5, 25] and compared[5, 28])
        self.assertEqual(report["hidden_px"], 16)
        self.assertEqual(report["unknown_px"], 4 * 48)

    def test_opencv_reads_the_flo_layout_of_the_engine(self):
        # The bytes that MotionField::save_flo writes, by the Middlebury definition.
        values = np.array([[[1.5, -2.25], [1e10, 1e10], [0.0, 3.0]]], "<f4")
        path = self.root / "layout.flo"
        path.write_bytes(b"PIEH" + np.array([3, 1], "<i4").tobytes() + values.tobytes())
        np.testing.assert_array_equal(cv2.readOpticalFlow(str(path)), values)

    def test_temporal_fields_are_added_and_nothing_else_changes(self):
        now, following, flow, mask, ids = self.sliding_scene(3)
        self.assertTrue(cv2.imwrite(self.b, now))
        self.assertTrue(cv2.imwrite(self.c, cv2.cvtColor(
            cv2.cvtColor(now, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)))
        next_path = str(self.root / "next.png")
        self.assertTrue(cv2.imwrite(next_path, following))
        flo = self.motion_files(flow, mask, ids)
        pair = ("--beauty", self.b, "--clay", self.c)
        code, without = self.run_cli(*pair)
        code_with, text = self.run_cli(*pair, "--next-beauty", next_path, "--motion", flo,
                                       "--diag-out", str(self.root / "maps"))
        report = json.loads(text)
        self.assertEqual((code, code_with), (0, 0))
        temporal = report.pop("temporal")
        self.assertGreater(temporal["surfaces"]["2"]["mean_abs_diff"], 10.0)
        maps = report.pop("diagnostic_maps")
        self.assertEqual(Path(maps[-1]).name, "diag_temporal_diff.png")
        before = json.loads(without)
        before.pop("diagnostic_maps")
        self.assertEqual(report, before)
        for bad in (("--motion", flo), ("--next-beauty", next_path),
                    ("--next-beauty", self.c, "--motion", str(self.root / "absent.flo"))):
            self.assertEqual(self.run_cli(*pair, *bad), (2, ""))
        self.motion_files(flow[:10], mask[:10], ids[:10])
        self.assertEqual(self.run_cli(*pair, "--next-beauty", next_path, "--motion", flo),
                         (2, ""))

    def test_edge_overlay_colours_matched_unmatched_and_silhouette_edges(self):
        beauty = np.zeros((20, 40, 3), np.uint8)
        beauty[:, 10:] = 200
        clay = beauty.copy()
        clay[:, 25:] = 0
        image, counts = qa.edge_overlay(beauty, clay, None)
        columns = lambda colour: set(np.nonzero((image == colour).all(axis=2))[1].tolist())
        self.assertTrue(columns(qa.EDGE_MATCHED) <= {9, 10})
        self.assertTrue(columns(qa.EDGE_UNMATCHED) <= {24, 25})
        self.assertGreater(min(counts["matched_px"], counts["unmatched_px"]), 0)
        self.assertEqual(counts["silhouette_px"] + counts["id_border_only_px"], 0)
        ids = np.ones((20, 40), np.uint16)
        ids[:, 25:] = 2
        ids[:, 35:] = 3
        image, counts = qa.edge_overlay(beauty, clay, ids)
        self.assertEqual(counts["unmatched_px"], 0)
        self.assertGreater(counts["silhouette_px"], 0)
        # Clay shows nothing where surface 3 starts.
        self.assertEqual(columns(qa.ID_BORDER), {34})
        self.assertEqual(counts["id_border_only_px"], 20)

    def test_grid_places_labelled_pictures_without_scaling(self):
        red = np.full((10, 30, 3), (0, 0, 255), np.uint8)
        small = np.full((6, 20, 3), (0, 255, 0), np.uint8)
        grid = qa.comparison_grid([("angle 0", red), ("angle 90", small), ("spp 16", red)])
        top = qa.GRID_LABEL_HEIGHT
        cell = top + 10
        self.assertEqual(grid.shape, (2 * cell + 4, 2 * 30 + 4, 3))
        np.testing.assert_array_equal(grid[top:cell, :30], red)
        np.testing.assert_array_equal(grid[top:top + 6, 34:54], small)
        np.testing.assert_array_equal(grid[cell + 4 + top:, :30], red)
        self.assertGreater(int(grid[:top, :30].max()), 128, "no label")
        # The fourth cell is empty.
        self.assertTrue((grid[cell + 4:, 34:] == 96).all())
        out = str(self.root / "grid.png")
        red_path = str(self.root / "red.png")
        self.assertTrue(cv2.imwrite(red_path, red))
        args = ("--grid", f"a={red_path}", "--grid", f"b={red_path}", "--grid-out", out)
        code, text = self.run_cli(*args, "--grid-columns", "1")
        self.assertEqual((code, json.loads(text)), (0, {"pass": True, "grid": {
            "path": out, "cells": 2}}))
        self.assertEqual(cv2.imread(out).shape, (2 * cell + 4, 30, 3))
        for bad in (args[:2], ("--grid", "no-path", "--grid-out", out),
                    ("--grid", f"\u00e9={red_path}", "--grid-out", out),
                    (*args, "--grid-columns", "0"), (*args, "--diag-out", str(self.root))):
            self.assertEqual(self.run_cli(*bad), (2, ""), bad)


if __name__ == "__main__":
    unittest.main()
