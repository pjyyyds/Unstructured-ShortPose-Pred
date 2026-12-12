"""Small regression cases for observation clocks, site support and stale caches."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts.run_wave92_unseen_intersection_blind_emergence_20seed import (
    clear_after_occlusion, fixed_sind_clock,
)
from scripts.run_wave106_module_boundaries import (
    delete_preserving_sites, estimable, summarize_group,
)
from scripts.run_wave108_speed_control import compare
from scripts.run_wave116_full_factorial import (
    BITS, input_digest, read_short_inputs, reject_previous_run,
)
from scripts import run_wave120_factorial_occlusion as mask_audit


class TestObservedClock(unittest.TestCase):
    def test_current_frame_must_be_explicitly_clear(self):
        for old in (1, 2):
            self.assertTrue(clear_after_occlusion([old, 0, 0, 0], 0))
            for current in (1, 2, 3, -1):
                self.assertFalse(clear_after_occlusion([old, 0, 0, 0], current))
        for past in ([], [0, 0], [3, -1]):
            self.assertFalse(clear_after_occlusion(past, 0))

    def test_occlusion_lookback_has_eight_frame_limit(self):
        self.assertTrue(clear_after_occlusion([1] + [0] * 7, 0))
        self.assertFalse(clear_after_occlusion([1] + [0] * 8, 0))

    def test_sind_network_queries_do_not_follow_timestamp_noise(self):
        times = 12345.0 + np.arange(35) / 10.0
        noisy = times.copy()
        noisy[2::3] += 1e-6
        dt, future = fixed_sind_clock(noisy)
        np.testing.assert_array_equal(dt, np.full(4, 0.1))
        np.testing.assert_allclose(future, np.arange(1, 31) / 10.0, atol=1e-12, rtol=0)
        for actual, original in zip((dt, future), fixed_sind_clock(times)):
            np.testing.assert_array_equal(actual, original)

    def test_sind_rejects_bad_grid_even_if_endpoints_match(self):
        times = np.arange(35) / 10.0
        for invalid in (times[:-1], times[:, None], times * 2):
            with self.assertRaises(ValueError):
                fixed_sind_clock(invalid)
        for index, value in ((2, 0.1), (6, 0.61), (19, np.nan), (34, np.inf)):
            invalid = times.copy()
            invalid[index] = value
            with self.assertRaises(ValueError):
                fixed_sind_clock(invalid)


class TestPairedSupport(unittest.TestCase):
    @staticmethod
    def reports(sites, units, delta):
        # Same paired ADE contrast on both interfaces. FDE is deliberately distinct.
        n = len(sites)
        arms = ("full cv ols anchor motion motion_ray neighbors_ray pose_ray "
                "mask_pose mask_neighbors mask_both ungated_pose no_ray").split()
        errors = {k: np.zeros((5, n, 3, 2)) for k in arms}
        errors["full"][:, :, -1, 0] = delta
        clips = np.array([f"{u}_{i}" for i, u in enumerate(units)])
        w106 = summarize_group(errors, sites, clips)["contrasts"]["full_vs_cv"]
        names = "ip cv tuned cap_only fixed15 speed_switch length_switch no_graph no_pose".split()
        values = {k: np.zeros((n, 2)) for k in names}
        values["ip"] = np.column_stack((delta, 3 * delta))
        w108 = compare(values, sites, units)["paired_cm"]["ip_vs_tuned"]
        return w106, w108

    def test_many_clips_or_sites_with_one_condition_each_have_no_interval(self):
        for s, u in (("AAA", "xxx"), ("AAB", "xxy")):
            sites, units = np.array(list(s)), np.array(list(u))
            delta = np.array([2., 4., 9.])
            self.assertFalse(estimable(sites, units))
            self.assertIsNone(delete_preserving_sites(delta, sites, units))
            first, second = self.reports(sites, units, delta)
            for key in ("ci", "pooled_ci", "range_deleting_one_condition"):
                self.assertIsNone(first[key])
            for key in ("ade_fde_macro_95", "ade_fde_pooled_95"):
                self.assertIsNone(second[key])
            self.assertEqual(first["site_equal"], second["macro"][0])
            self.assertEqual(first["pooled"], 5.)

    def test_only_drop_conditions_preserving_original_sites(self):
        sites = np.array(list("AAAB"))
        units = np.array(list("xxyz"))
        delta = np.array([1., 3., 8., 100.])
        self.assertTrue(estimable(sites, units))
        # x and y are deletable. Removing z would remove all of site B.
        rows = delete_preserving_sites(delta[:, None], sites, units)
        np.testing.assert_array_equal(np.sort(rows[:, 0]), [51., 54.])
        first, second = self.reports(sites, units, delta)
        self.assertEqual(first["range_deleting_one_condition"], [51., 54.])
        self.assertEqual(first["site_equal"], 52.)
        self.assertEqual(first["pooled"], 28.)
        self.assertEqual(first["ci"], [51., 54.])
        self.assertEqual(second["ade_fde_macro_95"], [[51., 54.], [153., 162.]])
        self.assertEqual(second["ade_fde_pooled_95"][0], first["pooled_ci"])


class TestFactorialCache(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)
        self.inputs = dict(quality=np.array([[1, 2]], dtype=np.float32),
                           edges=np.zeros((1, 2, 9), dtype=np.float32))
        self.signature = input_digest(self.inputs)

    def test_prepare_allows_paired_sources_but_rejects_previous_outputs(self):
        (self.folder / "paired_42.npz").touch()
        reject_previous_run(self.folder)
        for name in ("short_input_5.npz", "factor_42_2_site.npz",
                     "fit_42_5_site_110.pt", "masked_42_3_site.npz"):
            target = self.folder / name
            target.touch()
            with self.assertRaises(FileExistsError):
                reject_previous_run(self.folder)
            target.unlink()

    def test_fit_guard_is_scoped_to_seed_and_history(self):
        (self.folder / "short_input_3.npz").touch()
        for name in ("factor_42_3_site.npz", "fit_42_3_site_110.pt", "masked_42_3_site.npz"):
            target = self.folder / name
            target.touch()
            reject_previous_run(self.folder, 42, (2, 4, 5))
            reject_previous_run(self.folder, 1024, (3,))
            with self.assertRaises(FileExistsError):
                reject_previous_run(self.folder, 42, (2, 3))
            target.unlink()

    def test_digest_binds_names_types_shapes_and_values_but_not_order(self):
        q, e = self.inputs["quality"], self.inputs["edges"]
        self.assertEqual(self.signature, input_digest(dict(edges=e, quality=q)))
        for changed in (dict(edges=e, confidence=q), dict(edges=e, quality=q.view(np.int32)),
                        dict(edges=e, quality=q.T), dict(edges=e, quality=q + 1)):
            self.assertNotEqual(self.signature, input_digest(changed))

    def test_missing_digest_rejected_for_inputs_scores_and_weights(self):
        path = self.folder / "short_input_5.npz"
        np.savez(path, **self.inputs)
        with self.assertRaises(ValueError):
            read_short_inputs(path)
        np.savez(path, input_sha256=self.signature, **self.inputs)
        from scripts.wave116_report import load_errors
        seed = mask_audit.SEEDS[0]
        np.savez(self.folder / f"factor_{seed}_5_A.npz", errors=np.zeros(1))
        with self.assertRaisesRegex(ValueError, "disagree"):
            load_errors(np.array(["A"]), np.zeros(1), self.folder, [5])
        with patch.object(mask_audit.torch, "load", return_value={"cfg": {}}):
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                mask_audit.model(self.folder / "unverified.pt", 0, 0, self.signature, ())

    def test_read_short_input_detects_modified_array(self):
        path = self.folder / "short_input_5.npz"
        np.savez(path, input_sha256=self.signature, **self.inputs)
        self.assertEqual(input_digest(read_short_inputs(path)), self.signature)
        self.inputs["edges"][0, 0, 0] = 7
        np.savez(path, input_sha256=self.signature, **self.inputs)
        with self.assertRaises(ValueError):
            read_short_inputs(path)

    def test_stale_mask_shard_is_rejected_before_reading_scores(self):
        # Only the fold digest reads these bytes. No model is deserialized.
        seed = mask_audit.SEEDS[0]
        path = self.folder / "short_input_5.npz"
        np.savez(path, input_sha256=self.signature, **self.inputs)
        weights = []
        for pose, graph, action in BITS:
            f = self.folder / f"fit_{seed}_5_site_{pose}{graph}{action}.pt"
            f.write_bytes(bytes((pose, graph, action)))
            weights.append(f)

        def token():
            return mask_audit.provenance(self.folder, 5, seed, "site", self.signature)

        original = token()
        np.savez(self.folder / f"masked_{seed}_5_site.npz", provenance=original)

        def check_stale():
            self.assertNotEqual(token(), original)
            with self.assertRaisesRegex(ValueError, "stale"):
                mask_audit.load_scores({"grp": np.array(["site"])}, self.folder, 5)

        baseline = weights[-1].read_bytes()
        weights[-1].write_bytes(b"changed")
        check_stale()
        weights[-1].write_bytes(baseline)
        self.assertEqual(token(), original)
        self.assertNotEqual(original, mask_audit.provenance(self.folder, 5, seed, "site", "other"))
        with patch.object(mask_audit, "CASES", [*mask_audit.CASES, ("bottom", 35)]):
            check_stale()

        def different_mask(kp, boxes, direction, percent):
            return kp

        with patch.object(mask_audit, "spatial_mask", different_mask):
            check_stale()
        self.assertEqual(token(), original)
