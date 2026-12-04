"""Unit tests for Wave 43 fixes: Track-B indeterminate anchors, untruncated ankle proxy,
TNT candidate-pool parity + O(2)-equivariant 5-frame PoseLR cues, and neighbor-type masking.
"""
from __future__ import annotations

import unittest
import numpy as np
import torch

from src.models.cephalocaudal_and_car_gaze import (
    extract_causal_5f_pose_lr_cues,
    mask_neighbors_by_type,
)
from src.models.multi_anchor_onset_benchmark import (
    compute_blazepose_sequence_multi_anchors,
    score_two_track_human_annotations,
    summarize_multi_anchor_alarm_hits,
)
from src.models.tnt_candidate_scorer import (
    build_tnt_candidate_features,
    fit_oof_tnt_parity_scorer,
    predict_tnt_parity_top1,
)


class TestWave43FixesAndParityScorer(unittest.TestCase):
    def test_track_b_missing_anchors_classified_as_indeterminate(self) -> None:
        res = score_two_track_human_annotations(
            {"C1": "will_start", "C2": "will_start", "C3": "will_start", "N1": "stay_still"},
            {
                "C1": {},  # both prep and step missing -> MUST be indeterminate, NOT pre_prep!
                "C2": {"first_visible_prep_rel_frame": "", "first_visible_step_rel_frame": 3.0},  # prep missing, before step
                "C3": {"first_visible_prep_rel_frame": 2.0, "first_visible_step_rel_frame": 5.0},  # strictly pre_prep
            },
            {"C1": True, "C2": True, "C3": True, "N1": False},
            {"C1": True, "C2": True, "C3": True, "N1": False},
        )
        self.assertEqual(res["model_hits_indeterminate_missing_anchors"], 1)
        self.assertEqual(res["model_hits_before_step_prep_missing"], 1)
        self.assertEqual(res["model_hits_pre_visible_prep"], 1)
        self.assertEqual(res["model_hits_during_visible_prep_before_step"], 0)
        self.assertEqual(res["model_hits_after_visible_step_started"], 0)

    def test_untruncated_ankle_proxy_captures_post_speed_negative_lag(self) -> None:
        j = np.zeros((20, 33, 3))
        ts = np.linspace(-0.4, 1.5, 20)
        # Ankle proxy crosses 8cm at +0.90s AFTER speed_onset_s = +0.40s
        j[ts >= 0.90, 27, 0] = 0.12
        rec = compute_blazepose_sequence_multi_anchors(j, ts, speed_onset_s=0.40)
        self.assertTrue(np.isnan(rec["t_step_3d_s"]))
        self.assertTrue(rec["ankle_proxy_occurs_after_speed"])
        self.assertLess(float(rec["lag_speed_minus_ankle_proxy_untruncated_s"]), 0.0)
        sm = summarize_multi_anchor_alarm_hits([rec], np.array([True]), np.array([True]))
        self.assertEqual(sm["n_measurable_pre_speed_ankle_proxy"], 0)
        self.assertEqual(sm["n_measurable_untruncated_ankle_proxy"], 1)
        self.assertEqual(sm["n_ankle_proxy_occurs_after_speed"], 1)
        self.assertLess(float(sm["median_lag_speed_minus_ankle_proxy_untruncated_ms"]), 0.0)

    def test_tnt_parity_pose_lr_exact_o2_invariance_and_turn_recovery(self) -> None:
        rng = np.random.default_rng(123)
        n, tf = 48, 20
        ts = np.arange(1, tf + 1)[None, :] * 0.1
        dt = np.full((n, 4), 0.1)
        h = np.zeros((n, 5, 2))
        h[:, :, 0] = np.arange(5)[None, :] * 0.12  # moving along +x at 1.2 m/s
        sign_lr = rng.choice([-1.0, 1.0], size=n)  # +1 left (+y), -1 right (-y)

        # Shoulders rotated toward true turn side (+y or -y) in causal 5 frames
        pv = np.zeros((n, 5, 2, 2))
        pv[:, :, 0, 0] = 0.80
        pv[:, :, 0, 1] = 0.60 * sign_lr[:, None]
        pv[:, :, 1, 1] = 0.15 * sign_lr[:, None]
        mp = np.ones(n)
        ug = pv[:, :, 0, :].copy()
        gv = np.ones((n, 5), dtype=bool)
        cues, u_fwd = extract_causal_5f_pose_lr_cues(h, dt, pv, mp, ug, gv, mp, act_turn_diff=0.7 * sign_lr, return_u_fwd=True)

        cv2 = h[:, -1:] + np.stack([1.2 * ts, np.zeros_like(ts)], axis=-1)
        turn_l = h[:, -1:] + np.stack([1.0 * ts, +0.45 * (ts ** 1.3)], axis=-1)
        turn_r = h[:, -1:] + np.stack([1.0 * ts, -0.45 * (ts ** 1.3)], axis=-1)
        gt = np.where((sign_lr > 0)[:, None, None], turn_l, turn_r)

        # Pool-7: [0=Actual(straightish), 1..3=straight/start/stop, 4=TurnL, 5=TurnR, 6=Slow]
        cand6 = np.stack([cv2, cv2 * 1.05, cv2 * 0.5, turn_l, turn_r, cv2 * 0.7], axis=1)
        pool7 = np.concatenate([cv2[:, None], cand6], axis=1)
        act_m = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        f0 = build_tnt_candidate_features(
            pool7, np.zeros((n, 7)), h, dt, ts, cv2, cv2,
            pose_lr_cues=cues, is_actual_slot_mask=act_m, u_ref_fwd=u_fwd,
        )

        # Improper mirror reflection M in O(2)\SO(2): swaps TurnL (idx 4) <-> TurnR (idx 5)
        rmat = np.array([[0.6, -0.8], [-0.8, -0.6]])
        cues_r, u_fwd_r = extract_causal_5f_pose_lr_cues(
            h @ rmat.T, dt, pv @ rmat.T, mp, ug @ rmat.T, gv, mp, act_turn_diff=-0.7 * sign_lr, return_u_fwd=True
        )
        pool7_r = (pool7 @ rmat.T)[:, [0, 1, 2, 3, 5, 4, 6]]
        f_r = build_tnt_candidate_features(
            pool7_r, np.zeros((n, 7)), h @ rmat.T, dt, ts, cv2 @ rmat.T, cv2 @ rmat.T,
            pose_lr_cues=cues_r, is_actual_slot_mask=act_m, u_ref_fwd=u_fwd_r,
        )
        self.assertLess(float(np.max(np.abs(f0[:, [0, 1, 2, 3, 5, 4, 6]] - f_r))), 1e-10)

        grp = np.repeat([0, 1, 2, 3], 12)
        md = fit_oof_tnt_parity_scorer(f0, pool7, gt, grp, allow_anchor_margin=True)
        sel, _, _ = predict_tnt_parity_top1(f0, pool7, md)
        ade_sel = float(np.linalg.norm(sel - gt, axis=-1).mean())
        ade_act = float(np.linalg.norm(cv2 - gt, axis=-1).mean())
        self.assertLess(ade_sel, ade_act * 0.25)

    def test_neighbor_type_masking_partitions_cars_and_pedestrians(self) -> None:
        gd = {
            "edges": torch.ones(3, 6, 8),
            "is_car": torch.tensor([[1.0, 0.0, 1.0, 0.0, 0.0, 1.0]] * 3),
            "nbr_mask": torch.tensor([[1.0, 1.0, 0.0, 1.0, 0.0, 1.0]] * 3),
        }
        gv = mask_neighbors_by_type(gd, "vehicle_only")
        gp = mask_neighbors_by_type(gd, "ped_only")
        gn = mask_neighbors_by_type(gd, "none")
        self.assertEqual(float(gn["nbr_mask"].sum()), 0.0)
        self.assertTrue(torch.allclose(gv["nbr_mask"] + gp["nbr_mask"], gd["nbr_mask"]))
        self.assertTrue(torch.allclose(gv["edges"] + gp["edges"], gd["edges"] * gd["nbr_mask"][:, :, None]))


if __name__ == "__main__":
    unittest.main()
