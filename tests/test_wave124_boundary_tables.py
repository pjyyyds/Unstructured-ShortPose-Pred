"""Cross-check the public aggregate results without datasets or model caches."""
import json
import unittest
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def result(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


class BoundaryTables(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.factor = result("wave116_full_factorial.json")
        cls.mask = result("wave120_factorial_occlusion.json")
        cls.loss = result("wave122_trailing_loss.json")

    def test_paired_contrasts_use_the_same_reference(self):
        report = self.factor
        self.assertEqual(len(set(report["labels"])), 32)
        self.assertEqual(len(report["changes"]), 72)
        self.assertEqual(report["control_order"][1], "source_cap_shrink")
        self.assertEqual(report["seeds"], self.mask["seeds"])
        for site, rows in report["breakdown"].items():
            for name, row in rows.items():
                if not row["n"]:
                    self.assertNotIn("models", row)
                    continue
                self.assertEqual(sum(row["sites"].values()), row["n"])
                self.assertEqual(len(row["changes"]), 72)
                ade = [r["ade_fde"][-1][0] for r in row["models"]]
                self.assertEqual(len(ade), 32)
                for j, r in enumerate(row["models"]):
                    self.assertAlmostEqual(ade[j] - row["controls_cm"][1][0], r["d"], delta=0.0002)
                    if row["conditions"] == len(row["sites"]):
                        self.assertIsNone(r["family95"])
                        self.assertIsNone(r["point95"])
                for (i, j, _), r in zip(report["changes"], row["changes"]):
                    self.assertAlmostEqual(ade[i] - ade[j], r["d"], delta=0.0002)

    def test_masks_have_clean_endpoints_and_negative_controls(self):
        self.assertEqual(len(self.mask["cases"]), 25)
        self.assertEqual(set(self.mask["lengths"]), set("2345"))
        self.assertEqual(self.mask["cases"][12], ["bottom", 100])
        self.assertEqual(self.mask["cases"][-1], ["left", 100])
        for t, sites in self.mask["lengths"].items():
            for site, groups in sites.items():
                for name, row in groups.items():
                    ref = self.factor["breakdown"][site][name]
                    self.assertEqual(row["n"], ref["n"])
                    self.assertEqual(len(row["models"]), 8)
                    for i, r in enumerate(row["models"]):
                        key = ref["models"][8 * (int(t) - 2) + i]
                        self.assertEqual(r["ade_fde"][0], key["ade_fde"][-1])
                        self.assertEqual(r["n_good"], r["kept"][0])
                        self.assertEqual(r["ade_fde"][12], r["ade_fde"][-1])
                        self.assertEqual(r["active"][-1], 0)
                        for j, (ade, _) in enumerate(r["ade_fde"]):
                            self.assertLessEqual(r["kept"][j], r["n_good"])
                            self.assertLessEqual(r["became_good"][j] + r["n_good"], row["n"])
                            self.assertAlmostEqual(ade - r["ade_fde"][0][0], r["mean_change"][j], delta=0.0002)
                        if i < 4:
                            self.assertEqual(r["mean_change"], [0.] * 25)

    def test_trailing_loss_and_full_history_agree(self):
        self.assertEqual(self.loss["zero_visible"]["n_predicted"], 0)
        self.assertEqual(self.loss["checkpoint_count"], 160)
        for group, row in self.loss["groups"].items():
            stationary = row["visible"]["1"]["macro"]
            self.assertEqual(len(set(tuple(r) for r in stationary.values())), 1)
            for site, groups in self.factor["breakdown"].items():
                ref = groups[group]
                if not ref["n"]:
                    continue
                v = row["visible"]["5"]
                clean = v["macro"] if site == "macro" else v["by_site"][site]
                for j in range(8):
                    for x, y in zip(clean[f"{j:03b}"][2:], ref["models"][24 + j]["ade_fde"][-1]):
                        self.assertAlmostEqual(x, y, delta=0.0002)

    def test_real_occlusion_labels_close(self):
        g = result("wave123_kitti_occlusion_levels.json")["groups"]
        self.assertEqual(g["disjoint"]["t0_0_1_2_3"], [145, 61, 42, 1])
        self.assertEqual(g["clear_now_earlier_8"]["n"], 63)
        self.assertEqual(g["initial_occluded_still_not_clear"]["n"], 29)
        self.assertEqual(g["prior_or_initial_occlusion"]["n"], 92)
