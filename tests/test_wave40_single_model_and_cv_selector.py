"""Unit tests for Wave 40 5-point OLS CV, 3-signal O(2)-invariant CV selector, & horizon blend."""
from __future__ import annotations

import unittest

import numpy as np

from src.models.cv_fallback_selector import (
    apply_horizon_adaptive_cv_blend,
    apply_three_signal_cv_selector,
    compute_five_point_ols_cv,
    compute_last2_cv,
    compute_three_observable_cv_signals,
    fit_oof_horizon_adaptive_cv_blend,
    fit_oof_three_signal_cv_selector,
)


class TestWave40CVSelector(unittest.TestCase):
    def test_ols_cv_exact_line_under_irregular_clock(self) -> None:
        rng = np.random.default_rng(42)
        n = 16
        obs_dt = rng.uniform(0.06, 0.16, size=(n, 4))
        fut_s = np.cumsum(rng.uniform(0.08, 0.14, size=(n, 30)), axis=1)
        p0 = rng.normal(size=(n, 2))
        vel = rng.normal(scale=1.2, size=(n, 2))
        rel_t = np.zeros((n, 5), dtype=np.float64)
        rel_t[:, :-1] = -np.cumsum(obs_dt[:, ::-1], axis=1)[:, ::-1]
        hist = p0[:, None, :] + vel[:, None, :] * rel_t[:, :, None]
        truth = p0[:, None, :] + vel[:, None, :] * fut_s[:, :, None]

        pred_ols, v_ols = compute_five_point_ols_cv(hist, obs_dt, fut_s)
        pred_l2, v_l2 = compute_last2_cv(hist, obs_dt, fut_s)
        np.testing.assert_allclose(v_ols, vel, atol=1e-12)
        np.testing.assert_allclose(v_l2, vel, atol=1e-12)
        np.testing.assert_allclose(pred_ols, truth, atol=1e-11)
        np.testing.assert_allclose(pred_l2, truth, atol=1e-11)

    def test_three_signals_and_selector_strict_o2_equivariance(self) -> None:
        rng = np.random.default_rng(1024)
        n = 48
        hist = rng.normal(scale=0.35, size=(n, 5, 2))
        obs_dt = np.full((n, 4), 0.1, dtype=np.float64)
        fut_s = np.arange(1, 31, dtype=np.float64)[None, :] * 0.1
        qual = rng.uniform(0.3, 1.0, size=(n, 4))
        m_pose = (rng.uniform(size=n) > 0.2).astype(np.float64)
        pv = rng.normal(scale=0.25, size=(n, 5, 2, 2))
        bh = rng.uniform(45.0, 140.0, size=(n, 5))
        edges = rng.normal(scale=2.0, size=(n, 6, 9))
        is_car = (rng.uniform(size=(n, 6)) > 0.6).astype(np.float64)
        nbr_m = (rng.uniform(size=(n, 6)) > 0.3).astype(np.float64)
        grp = np.array(["s0", "s1", "s2"][0:1] * 16 + ["s1"] * 16 + ["s2"] * 16)

        pred_cv, _ = compute_last2_cv(hist, obs_dt, fut_s)
        pred_full = pred_cv + rng.normal(scale=0.12, size=pred_cv.shape)
        truth = np.where((np.linalg.norm(np.diff(hist, axis=1), axis=-1).sum(1) < 0.45)[:, None, None], pred_cv, pred_full)

        sig0 = compute_three_observable_cv_signals(hist, obs_dt, fut_s, qual, m_pose, pv, bh, edges, is_car, nbr_m)
        cfg = fit_oof_three_signal_cv_selector(pred_cv, pred_full, truth, sig0, grp)
        bcfg = fit_oof_horizon_adaptive_cv_blend(pred_cv, pred_full, truth, sig0, grp)
        out0, uf0, _ = apply_three_signal_cv_selector(pred_cv, pred_full, sig0, cfg)
        bout0, _ = apply_horizon_adaptive_cv_blend(pred_cv, pred_full, sig0, bcfg)

        th = 1.13
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.array([[1.0, 0.0], [0.0, -1.0]])
        edges_r = edges.copy()
        edges_r[:, :, 0:2] = edges[:, :, 0:2] @ rot.T
        edges_r[:, :, 2:4] = edges[:, :, 2:4] @ rot.T
        sig_r = compute_three_observable_cv_signals(hist @ rot.T, obs_dt, fut_s, qual, m_pose, pv @ rot.T, bh, edges_r, is_car, nbr_m)
        for k in ("s_vel_cons", "vel_diff_mps", "spd_mean_mps", "d_hist_m", "s_joint", "s_veh"):
            np.testing.assert_allclose(sig0[k], sig_r[k], atol=1e-12)
        np.testing.assert_allclose(sig0["c_turn"], sig_r["c_turn"], atol=1e-6)
        out_r, uf_r, _ = apply_three_signal_cv_selector(pred_cv @ rot.T, pred_full @ rot.T, sig_r, cfg)
        bout_r, _ = apply_horizon_adaptive_cv_blend(pred_cv @ rot.T, pred_full @ rot.T, sig_r, bcfg)
        np.testing.assert_array_equal(uf0, uf_r)
        np.testing.assert_allclose(out_r @ rot, out0, atol=1e-12)
        np.testing.assert_allclose(bout_r @ rot, bout0, atol=1e-12)

    def test_new_site_start_and_direction_o2_equivariance(self) -> None:
        from src.models.new_site_start_direction import (
            build_causal_start_features,
            calibrate_source_lolo_fpr_thresholds,
            compute_initial_start_direction,
            evaluate_end_to_end_start_and_direction,
            fit_balanced_logistic_start,
            fit_o2_equivariant_direction_weights,
            predict_logistic_prob,
            predict_start_directions,
        )

        rng = np.random.default_rng(2025)
        n = 60
        hist = rng.normal(scale=0.04, size=(n, 5, 2))
        hist[:, -1] = 0.0
        truth = np.cumsum(rng.normal(loc=0.07, scale=0.03, size=(n, 10, 2)), axis=1)
        y_st = rng.uniform(size=n) > 0.55
        onset = np.where(y_st, rng.integers(0, 3, size=n), -1)
        be = rng.normal(scale=0.3, size=(n, 5, 11))
        pv = rng.normal(scale=0.15, size=(n, 5, 2, 2))
        qual = rng.uniform(0.5, 1.0, size=(n, 4))
        mp = np.ones(n, dtype=np.float64)
        grp = np.array(["g0"] * 20 + ["g1"] * 20 + ["g2"] * 20)

        u_true, meas = compute_initial_start_direction(truth, onset, y_st, dt=0.1)
        xm = build_causal_start_features(hist, None, None, None, be, pv, qual, mp, 0.1, False)
        xp = build_causal_start_features(hist, None, None, None, be, pv, qual, mp, 0.1, True)
        thrs, oof_p = calibrate_source_lolo_fpr_thresholds(xp, y_st, grp)
        self.assertLessEqual(float((oof_p[~y_st] >= thrs["fpr_05pct"]).mean()), 0.05 + 1e-9)

        mod_p = fit_balanced_logistic_start(xp, y_st, grp)
        cm = fit_o2_equivariant_direction_weights(hist, pv, mp, u_true, meas, grp, 0.1, False)
        cp = fit_o2_equivariant_direction_weights(hist, pv, mp, u_true, meas, grp, 0.1, True)
        dirs0 = predict_start_directions(hist, pv, mp, cm, cp, 0.1)

        th = -0.87
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]) @ np.array([[1.0, 0.0], [0.0, -1.0]])
        xp_r = build_causal_start_features(hist @ rot.T, None, None, None, be, pv @ rot.T, qual, mp, 0.1, True)
        np.testing.assert_allclose(xp, xp_r, atol=1e-12)
        np.testing.assert_allclose(predict_logistic_prob(xp, mod_p), predict_logistic_prob(xp_r, mod_p), atol=1e-12)
        dirs_r = predict_start_directions(hist @ rot.T, pv @ rot.T, mp, cm, cp, 0.1)
        for k in dirs0:
            np.testing.assert_array_equal(dirs0[k][1], dirs_r[k][1])
            np.testing.assert_allclose(dirs_r[k][0] @ rot, dirs0[k][0], atol=1e-12)

        e2e = evaluate_end_to_end_start_and_direction(
            predict_logistic_prob(xp, mod_p) >= thrs["fpr_05pct"],
            dirs0["pose_equivariant"][0], dirs0["pose_equivariant"][1],
            y_st, onset, u_true, meas, grp, dt=0.1,
        )
        self.assertIn("joint_pre_onset_and_within_45deg_over_all_starts", e2e)

    def test_wave40_runner_synthetic_end_to_end(self) -> None:
        import torch
        from scripts.run_wave40_single_version_and_cv_selector import (
            build_retention_verdict,
            run_jrdb_w40_shard,
            run_pinns_w40_shard,
            summarize_jrdb_w40,
            summarize_pinns_w40,
        )

        rng = np.random.default_rng(7)
        dev = torch.device("cpu")
        n = 24
        hist = rng.normal(scale=0.18, size=(n, 5, 2))
        hist[:, -1] = 0.0
        truth = np.cumsum(rng.normal(scale=0.05, size=(n, 30, 2)), axis=1)
        grp = np.array(["us"] * 8 + ["jp"] * 8 + ["it"] * 4 + ["th"] * 4)
        unit = np.array([f"{g}_c{i%2}" for i, g in enumerate(grp)])
        ya = rng.uniform(size=(n, 5)) > 0.6
        va = np.ones((n, 5), dtype=bool)
        onset = np.where(ya, 2, -1).astype(np.int64)
        gd = {
            "history": torch.from_numpy(hist),
            "truth": torch.from_numpy(truth),
            "bio_even": torch.randn(n, 5, 11),
            "pose_vec_world": torch.randn(n, 5, 2, 2, dtype=torch.float64) * 0.1,
            "signed_knee": torch.randn(n, 5, 1),
            "quality": torch.rand(n, 4),
            "m_pose": torch.ones(n),
            "edges": torch.randn(n, 12, 9),
            "is_car": (torch.rand(n, 12) > 0.5).float(),
            "nbr_mask": (torch.rand(n, 12) > 0.3).float(),
            "obs_dt": torch.full((n, 4), 0.1, dtype=torch.float64),
            "fut_s": torch.arange(1, 31, dtype=torch.float64)[None].expand(n, -1) * 0.1,
            "y_act": torch.from_numpy(ya),
            "valid_act": torch.from_numpy(va),
            "bbox_h": torch.full((n, 5), 80.0),
            "ank_conf": torch.full((n, 5), 0.7),
        }
        b = {
            "grp": grp, "unit": unit, "gd": gd,
            "kpts": torch.rand(n, 5, 17, 3), "bbox": torch.full((n, 5, 4), 80.0),
            "jac": torch.eye(2, dtype=torch.float64)[None, None].expand(n, 5, 2, 2).clone() * 0.01,
            "hist": hist, "truth": truth, "ya": ya, "va": va, "onset": onset,
            "strata": {
                "all_1482": np.ones(n, bool),
                "core_explicit_short_phys_lt0p5m": np.ones(n, bool),
                "explicit_phys_emergence_turn_only": np.array([True] * 12 + [False] * 12),
            },
        }
        p_sh = run_pinns_w40_shard(b, [42], epochs=1, epochs_w29=1, device=dev)
        p_sum = summarize_pinns_w40(b, p_sh)
        self.assertIn("per_site_breakdown", p_sum["strata"]["core_explicit_short_phys_lt0p5m"])

        jh = rng.normal(scale=0.15, size=(n, 2, 2)); jh[:, -1] = 0.0
        jt = np.cumsum(rng.normal(scale=0.08, size=(n, 7, 2)), axis=1)
        jdata = {
            "history": torch.from_numpy(jh), "truth": torch.from_numpy(jt),
            "boxes_2d": np.full((n, 2, 4), 75.0, dtype=np.float32),
            "bio_even": torch.randn(n, 5, 11),
            "pose_vec_world": torch.randn(n, 5, 2, 2) * 0.1,
            "signed_knee": torch.randn(n, 5, 1),
            "quality": torch.rand(n, 4), "m_pose": torch.ones(n),
            "edges": torch.randn(n, 12, 9), "is_car": torch.zeros(n, 12),
            "nbr_mask": torch.ones(n, 12), "y_act": ya, "valid_act": va, "onset": onset,
            "scene": np.array(["s0"] * 8 + ["s1"] * 8 + ["b0"] * 4 + ["b1"] * 4),
            "location": np.array(["l0"] * 8 + ["l1"] * 8 + ["bl0"] * 4 + ["bl1"] * 4),
            "actors": np.array([f"a{i}" for i in range(n)]),
            "is_blind": np.array([False] * 16 + [True] * 8),
            "e_true": np.ones(n, bool),
        }
        j_sh = run_jrdb_w40_shard(jdata, [42], epochs=1, device=dev)
        j_sum = summarize_jrdb_w40(jdata, j_sh)
        verd = build_retention_verdict(p_sum, j_sum, {})
        self.assertIn("retain_selector_on_prospective_blind_rule", verd)
        self.assertIn("composite_neighbor_closing_ge0p08", p_sum["strata"])
        self.assertIn("true_car_ttc_le4s", p_sum["strata"])

    def test_exact_clopper_pearson_and_true_car_ttc_separation(self) -> None:
        from src.models.new_site_start_direction import _cluster_boot_rate_ci, _exact_clopper_pearson_ci

        ci03 = _exact_clopper_pearson_ci(0, 3)
        self.assertIsNotNone(ci03)
        self.assertAlmostEqual(ci03[0], 0.0, places=12)
        self.assertAlmostEqual(ci03[1], 1.0 - 0.025 ** (1.0 / 3.0), places=10)
        deg = _cluster_boot_rate_ci(
            np.array([False, False, False]),
            np.array([True, True, True]),
            np.array(["r0", "r1", "r1"]),
        )
        self.assertEqual(deg["ci95"], [0.0, 0.0])
        self.assertTrue(deg["cluster_boot_degenerate_small_clusters"])
        self.assertAlmostEqual(deg["exact_binomial_ci95"][1], ci03[1], places=10)

        # Pedestrian closing fast within 2 m gives s_veh >= 0.08 (0.35 weight) but MUST NOT trigger true_car_ttc_le4s
        hist = np.zeros((2, 5, 2), dtype=np.float64)
        obs_dt = np.full((2, 4), 0.1, dtype=np.float64)
        fut_s = np.arange(1, 6, dtype=np.float64)[None, :] * 0.1
        ed = np.zeros((2, 2, 9), dtype=np.float64)
        ed[:, 0, 0] = 2.0
        ed[:, 0, 2] = -1.5  # closing at 1.5 m/s => TTC = 1.33 s <= 4.0 s
        is_car = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        nbr_m = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float64)
        sig = compute_three_observable_cv_signals(hist, obs_dt, fut_s, None, None, None, None, ed, is_car, nbr_m)
        self.assertGreaterEqual(float(sig["s_veh"][0]), 0.08)
        self.assertFalse(bool(sig["true_car_ttc_le4s"][0]))
        self.assertTrue(bool(sig["true_car_ttc_le4s"][1]))


if __name__ == "__main__":
    unittest.main()
