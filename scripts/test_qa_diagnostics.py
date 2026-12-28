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


if __name__ == "__main__":
    unittest.main()
