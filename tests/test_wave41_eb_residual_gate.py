"""Unit tests for Wave 41 Empirical-Bayes residual shrinkage and roughness dual-CV anchor."""
from __future__ import annotations

import unittest
import numpy as np

from src.models.empirical_bayes_residual_gate import (
    apply_eb_residual_shrinkage,
    compute_roughness_dual_cv_anchor,
    compute_slot_consensus_invariants,
    compute_von_neumann_roughness_np,
    fit_oof_eb_residual_shrinkage,
)


class TestWave41EBResidualGate(unittest.TestCase):
    def test_exact_o2_equivariance_in_float64(self) -> None:
        rng = np.random.default_rng(41)
        n, tf, k = 18, 12, 6
        hist = rng.normal(0.0, 0.4, size=(n, 5, 2))
        obs_dt = np.full((n, 4), 0.1, dtype=np.float64)
        fut_s = np.arange(1, tf + 1, dtype=np.float64)[None, :] * 0.1
        paths_k = hist[:, -1:, None, :] + rng.normal(0.0, 0.5, size=(n, k, tf, 2)).transpose(0, 2, 1, 3)
        paths_k = paths_k.transpose(0, 2, 1, 3)
        logits = rng.normal(0.0, 1.0, size=(n, k))
        pred = paths_k[:, 0]
        signals = {
            "d_hist_m": np.linalg.norm(np.diff(hist, axis=1), axis=-1).sum(axis=1),
            "s_vel_cons": rng.uniform(0.0, 1.0, size=n),
            "s_joint": rng.uniform(0.0, 1.0, size=n),
            "s_veh": rng.uniform(0.0, 1.0, size=n),
        }
        params = {"eta_max_5pt": 0.65, "lambda_0": 0.035, "d_thr": 0.55, "c_0": 0.14, "alpha_min": 0.1, "beta_veh": 0.85, "beta_pose_turn": 0.55, "gamma_spread": 0.50}
        anc, w5 = compute_roughness_dual_cv_anchor(hist, obs_dt, fut_s, eta_max_5pt=0.65)
        cons = compute_slot_consensus_invariants(pred, anc, fut_s, paths_k=paths_k, logits=logits)
        out, alpha = apply_eb_residual_shrinkage(pred, anc, fut_s, signals, cons, params)
        r_vn = compute_von_neumann_roughness_np(hist, obs_dt)

        th = 1.137
        q_rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=np.float64)
        q_ref = np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
        for q in (q_rot, q_ref, q_ref @ q_rot):
            hist_q = hist @ q.T
            pk_q = paths_k @ q.T
            pred_q = pred @ q.T
            anc_q, w5_q = compute_roughness_dual_cv_anchor(hist_q, obs_dt, fut_s, eta_max_5pt=0.65)
            cons_q = compute_slot_consensus_invariants(pred_q, anc_q, fut_s, paths_k=pk_q, logits=logits)
            out_q, alpha_q = apply_eb_residual_shrinkage(pred_q, anc_q, fut_s, signals, cons_q, params)
            self.assertLess(float(np.max(np.abs(compute_von_neumann_roughness_np(hist_q, obs_dt) - r_vn))), 1e-12)
            self.assertLess(float(np.max(np.abs(w5_q - w5))), 1e-12)
            self.assertLess(float(np.max(np.abs(alpha_q - alpha))), 1e-12)
            self.assertLess(float(np.max(np.abs(out_q - (out @ q.T)))), 1e-12)

    def test_oof_shrinkage_improves_low_disp_while_preserving_maneuvers(self) -> None:
        rng = np.random.default_rng(7)
        n, tf = 80, 10
        obs_dt = np.full((n, 4), 0.1, dtype=np.float64)
        fut_s = np.arange(1, tf + 1, dtype=np.float64)[None, :] * 0.1
        grp = np.array(["s0"] * 40 + ["s1"] * 40)
        hist = np.zeros((n, 5, 2), dtype=np.float64)
        # First 50 windows: low-disp linear motion with jitter; model adds spurious small residual noise
        v_true = np.zeros((n, 2), dtype=np.float64)
        v_true[:50, 0] = 0.45
        v_true[50:, 0] = 1.25
        for t in range(5):
            hist[:, t, :] = (t - 4) * 0.1 * v_true + rng.normal(0.0, 0.015, size=(n, 2))
        truth = hist[:, -1:, :] + fut_s[:, :, None] * v_true[:, None, :]
        # Last 30 windows: strong lateral turn maneuvers accurately captured by neural model
        truth[50:, :, 1] += 0.45 * (fut_s[:, :] ** 1.4)
        pred = truth.copy()
        pred[:50] += rng.normal(0.0, 0.12, size=(50, tf, 2))
        signals = {
            "d_hist_m": np.linalg.norm(np.diff(hist, axis=1), axis=-1).sum(axis=1),
            "s_vel_cons": np.concatenate([np.full(50, 0.85), np.full(30, 0.25)]),
            "s_joint": np.full(n, 0.80),
            "s_veh": np.concatenate([np.zeros(50), np.full(30, 0.60)]),
        }
        cfg = fit_oof_eb_residual_shrinkage(pred, hist, obs_dt, fut_s, truth, signals, grp)
        self.assertGreater(cfg["lambda_0"], 0.0)
        anc, _ = compute_roughness_dual_cv_anchor(hist, obs_dt, fut_s, eta_max_5pt=cfg["eta_max_5pt"])
        cons = compute_slot_consensus_invariants(pred, anc, fut_s)
        out, _ = apply_eb_residual_shrinkage(pred, anc, fut_s, signals, cons, cfg)
        low_before = float(np.linalg.norm(pred[:50] - truth[:50], axis=-1).mean())
        low_after = float(np.linalg.norm(out[:50] - truth[:50], axis=-1).mean())
        man_after = float(np.linalg.norm(out[50:] - truth[50:], axis=-1).mean())
        self.assertLess(low_after, low_before - 0.02)
        self.assertLess(man_after, 0.003)

    def test_wave41_runner_separates_dualcv_and_vnrimm_weights_and_jrdb_cis(self) -> None:
        import torch
        from scripts.run_wave41_eb_consensus_and_dual_cv import (
            run_jrdb_w41_shard,
            summarize_jrdb_w41,
        )

        rng = np.random.default_rng(410)
        n = 20
        jh = rng.normal(scale=0.15, size=(n, 2, 2))
        jh[:, -1] = 0.0
        jt = np.cumsum(rng.normal(scale=0.08, size=(n, 7, 2)), axis=1)
        ya = rng.uniform(size=(n, 5)) > 0.6
        va = np.ones((n, 5), dtype=bool)
        onset = np.where(ya, 2, -1).astype(np.int64)
        jdata = {
            "history": torch.from_numpy(jh),
            "truth": torch.from_numpy(jt),
            "boxes_2d": np.full((n, 2, 4), 75.0, dtype=np.float32),
            "bio_even": torch.randn(n, 5, 11),
            "pose_vec_world": torch.randn(n, 5, 2, 2) * 0.1,
            "signed_knee": torch.randn(n, 5, 1),
            "quality": torch.rand(n, 4),
            "m_pose": torch.ones(n),
            "edges": torch.randn(n, 12, 9),
            "is_car": torch.zeros(n, 12),
            "nbr_mask": torch.ones(n, 12),
            "y_act": ya,
            "valid_act": va,
            "onset": onset,
            "scene": np.array(["s0"] * 6 + ["s1"] * 6 + ["b0"] * 4 + ["b1"] * 4),
            "location": np.array(["l0"] * 6 + ["l1"] * 6 + ["bl0"] * 4 + ["bl1"] * 4),
            "actors": np.array([f"a{i}" for i in range(n)]),
            "is_blind": np.array([False] * 12 + [True] * 8),
            "e_true": np.ones(n, dtype=bool),
        }
        sh = run_jrdb_w41_shard(jdata, [42], epochs=1, device=torch.device("cpu"))
        self.assertIn("j_alpha_dual", sh)
        self.assertIn("j_alpha", sh)
        jsum = summarize_jrdb_w41(jdata, sh)
        all_b = jsum["strata"]["all_blind_windows"]
        self.assertIn("mean_eb_dualcv_neural_weight", all_b)
        self.assertIn("mean_eb_vnrimm_neural_weight", all_b)
        self.assertIn("eb_dualcv_minus_last2_cv", all_b["paired_ci"])
        self.assertIn("eb_dualcv_minus_primary_top1", all_b["paired_ci"])


if __name__ == "__main__":
    unittest.main()
