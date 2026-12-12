"""Checks for the exploratory paired history-by-mask audit."""
import json
from pathlib import Path
import unittest

import numpy as np

from scripts.audit_wave120_paired_history_masks import infer


class PairedMasks(unittest.TestCase):
    def test_site_weights_and_differencing(self):
        s = np.array(list("AABBBB"))
        u = np.array(list("abcdef"))
        x = np.zeros((4, 6, 2, 3))
        x[0, :2] = 4
        x[0, 2:] = 8
        x[3] = 1
        x[0, 0, 0, 1] += 2
        p, lo, hi, valid, positive = infer(x, s, u, draws=1000)
        self.assertEqual(p.shape, (3, 2, 3))
        self.assertAlmostEqual(p[0, 1, 2], 5.)
        self.assertAlmostEqual(p[0, 0, 1], 5.5)
        self.assertFalse(valid[0, 1, 2])
        self.assertTrue(valid[0, 0, 1])
        self.assertGreater(hi[0, 0, 1], lo[0, 0, 1])
        self.assertEqual(p[1, 1, 1], -1.)
        self.assertEqual(positive[0, 1, 1], 2)
        self.assertEqual(positive[1, 1, 1], 0)
        shifts = np.arange(6)[None, :, None, None]
        for a, b in zip((p, lo, hi, valid, positive), infer(x + shifts, s, u, draws=1000)):
            np.testing.assert_array_equal(a, b)

    def test_against_w120_all_directions_and_lengths(self):
        root = Path(__file__).resolve().parents[1] / "results"
        original = json.loads((root / "wave120_factorial_occlusion.json").read_text())
        derived = json.loads((root / "wave120_paired_history_masks.json").read_text())
        self.assertEqual(derived["windows"], 1482)
        self.assertEqual(derived["conditions"], 22)
        self.assertEqual(len(derived["rows"]), 288)
        seen = set()
        for r in derived["rows"]:
            t = r["short"]
            j = int(r["pose_neighbors_action"], 2)
            k = original["cases"].index([r["side"], r["percentage"]])
            self.assertTrue(t in (2, 3, 4) and j in (4, 5, 6, 7) and k > 0)
            seen.add((t, j, k))
            def change(length):
                return original["lengths"][str(length)]["macro"]["all_1482"]["models"][j]["mean_change"][k]
            self.assertAlmostEqual(change(t) - change(5), r["difference_cm"], delta=.00011)
            if r["family95_cm"] is not None:
                lower, upper = r["family95_cm"]
                self.assertLessEqual(lower, r["difference_cm"])
                self.assertLessEqual(r["difference_cm"], upper)
        self.assertEqual(len(seen), 288)
