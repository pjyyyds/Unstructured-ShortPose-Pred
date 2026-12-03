"""Unit tests for Wave 42 modules: TNT candidate scorer, Kalantarov body parts, Wang-Tian anchors, & Kooij car gaze."""
from __future__ import annotations

import unittest
import numpy as np
import torch

from src.models.cephalocaudal_and_car_gaze import (
    O2KooijCarGazeRIMMNet,
    classify_visibility_strata,
    extract_blazepose33_cephalocaudal_and_gaze,
    extract_coco17_cephalocaudal_and_gaze,
    mask_anatomical_pose_tensors,
)
from src.models.multi_anchor_onset_benchmark import (
    build_two_track_human_kit_csvs,
    compute_blazepose_sequence_multi_anchors,
    score_two_track_human_annotations,
    summarize_multi_anchor_alarm_hits,
)
from src.models.tnt_candidate_scorer import (
    build_tnt_candidate_features,
    decompose_candidate_oracle_headroom,
    fit_oof_tnt_lightweight_scorer,
    predict_tnt_scorer_top1,
)


class TestWave42Modules(unittest.TestCase):
    def test_tnt_decomposition_and_o2_invariant_scorer(self) -> None:
        rng = np.random.default_rng(42)
        h = rng.normal(size=(32, 5, 2))
        dt = np.full((32, 4), 0.1)
        ts = np.arange(1, 31)[None, :] * 0.1
        gt = h[:, -1:] + rng.normal(scale=0.35, size=(32, 30, 2))
        c6 = gt[:, None] + rng.normal(scale=0.25, size=(32, 6, 30, 2))
        cv2 = h[:, -1:] + ((h[:, -1] - h[:, -2]) / 0.1)[:, None, :] * ts[:, :, None]

        dec = decompose_candidate_oracle_headroom(c6[:, 0], c6, cv2, cv2, gt)
        self.assertTrue(np.all(dec["oracle_out_plus_6_ade"] <= dec["actual_ade"] + 1e-12))
        self.assertTrue(np.all(dec["oracle_out_plus_6_plus_last2cv_ade"] <= dec["oracle_out_plus_6_ade"] + 1e-12))

        pool7 = np.concatenate([c6, cv2[:, None]], axis=1)
        ed = rng.normal(size=(32, 4, 8))
        ic = (rng.uniform(size=(32, 4)) > 0.5).astype(float)
        nm = np.ones((32, 4))
        f0 = build_tnt_candidate_features(pool7, np.zeros((32, 7)), h, dt, ts, cv2, cv2, ed, ic, nm)

        # Improper mirror reflection R in O(2) \ SO(2)
        rmat = np.array([[0.6, -0.8], [-0.8, -0.6]])
        ed_r = ed.copy()
        ed_r[:, :, 0:2] = ed[:, :, 0:2] @ rmat.T
        ed_r[:, :, 2:4] = ed[:, :, 2:4] @ rmat.T
        f_r = build_tnt_candidate_features(pool7 @ rmat.T, np.zeros((32, 7)), h @ rmat.T, dt, ts, cv2 @ rmat.T, cv2 @ rmat.T, ed_r, ic, nm)
        self.assertLess(float(np.max(np.abs(f0 - f_r))), 1e-10)

        md = fit_oof_tnt_lightweight_scorer(f0, pool7, gt, np.repeat([0, 1, 2, 3], 8))
        sel, ix, _ = predict_tnt_scorer_top1(f0, pool7, md)
        self.assertEqual(sel.shape, (32, 30, 2))
        self.assertTrue(np.all((ix >= 0) & (ix < 7)))

    def test_cephalocaudal_masking_and_kooij_o2_equivariance(self) -> None:
        torch.manual_seed(7)
        gd = {
            "bio_even": torch.ones(4, 5, 11),
            "pose_vec_world": torch.ones(4, 5, 2, 2, dtype=torch.float64),
            "signed_knee": torch.ones(4, 5, 1),
            "m_pose": torch.ones(4),
        }
        sc = {
            "q_upper": torch.ones(4),
            "q_lower": torch.ones(4),
            "d_bio5": torch.ones(4, 5),
            "d_fc": torch.ones(4, 2, dtype=torch.float64),
            "d_fl": torch.ones(4, 2, dtype=torch.float64),
            "d_knee": torch.ones(4),
            "head_front": torch.ones(4),
        }
        gu, su = mask_anatomical_pose_tensors(gd, sc, "upper")
        self.assertEqual(float(gu["signed_knee"].abs().max()), 0.0)
        self.assertEqual(float(su["q_lower"].abs().max()), 0.0)
        self.assertEqual(float(gu["bio_even"][:, :, 4].min()), 1.0)

        gl, sl = mask_anatomical_pose_tensors(gd, sc, "lower")
        self.assertEqual(float(gl["pose_vec_world"].abs().max()), 0.0)
        self.assertEqual(float(sl["q_upper"].abs().max()), 0.0)
        self.assertEqual(float(gl["bio_even"][:, :, 0].min()), 1.0)

        net = O2KooijCarGazeRIMMNet()
        for p in net.parameters():
            if p.ndim >= 1:
                torch.nn.init.normal_(p, std=0.08)
        h = torch.randn(5, 5, 2) * 0.4 + torch.arange(5)[None, :, None] * 0.2
        ug = torch.nn.functional.normalize(torch.randn(5, 5, 2), dim=-1)
        gv = torch.ones(5, 5, dtype=torch.bool)
        vu = torch.full((5,), 0.85)
        ed = torch.randn(5, 12, 8)
        ed[:, :, 4] = torch.linalg.vector_norm(ed[:, :, 0:2], dim=-1)
        ic = (torch.rand(5, 12) > 0.4).float()
        nm = (torch.rand(5, 12) > 0.2).float()
        out0 = net(h, ug, gv, vu, edges=ed, is_car=ic, nbr_mask=nm)

        rmat = torch.tensor([[0.6, -0.8], [-0.8, -0.6]])
        ed_r = ed.clone()
        ed_r[:, :, 0:2] = ed[:, :, 0:2] @ rmat.T
        ed_r[:, :, 2:4] = ed[:, :, 2:4] @ rmat.T
        out_r = net(h @ rmat.T, ug @ rmat.T, gv, vu, edges=ed_r, is_car=ic, nbr_mask=nm)
        swapped = (out0["paths"] @ rmat.double().T)[:, [0, 1, 2, 4, 3, 5]]
        self.assertLess(float((swapped - out_r["paths"]).detach().abs().max()), 1e-5)

    def test_multi_anchor_onset_and_two_track_kit(self) -> None:
        j = np.zeros((16, 33, 3))
        ts = np.linspace(-0.4, 0.8, 16)
        j[ts >= 0.05, 0, 0] = 0.07
        j[ts >= 0.05, 11:13, 0] = 0.07
        j[ts >= 0.25, 27, 0] = 0.11
        rec = compute_blazepose_sequence_multi_anchors(j, ts, speed_onset_s=0.50)
        self.assertEqual(rec["regime_at_t0"], "truly_pre_preparatory_at_t0")
        sm = summarize_multi_anchor_alarm_hits([rec], np.array([True]), np.array([True]))
        self.assertEqual(sm["hits_truly_pre_preparatory"], 1)
        ca, cb = build_two_track_human_kit_csvs(["S01"])
        self.assertIn("S01", ca)
        self.assertIn("S01", cb)
        sc = score_two_track_human_annotations(
            {"S01": "will_start"},
            {"S01": {"first_visible_prep_rel_frame": -1.0, "first_visible_step_rel_frame": 2.0}},
            {"S01": True},
            {"S01": True},
        )
        self.assertEqual(sc["model_hits_during_visible_prep_before_step"], 1)
        vs = classify_visibility_strata(np.array([0.8, 0.8, 0.2]), np.array([0.8, 0.2, 0.8]))
        self.assertEqual(vs["upper_clear_lower_occluded"].tolist(), [False, True, False])
        kp2 = np.ones((2, 5, 17, 3))
        bb2 = np.tile([100.0, 100.0, 40.0, 120.0], (2, 5, 1))
        c2 = extract_coco17_cephalocaudal_and_gaze(kp2, bb2, np.ones((2, 5, 2, 2)), np.ones((2, 5, 11)), np.zeros((2, 5, 1)))
        c3 = extract_blazepose33_cephalocaudal_and_gaze(np.ones((2, 5, 33, 3)), np.ones((2, 5, 2, 2)), np.ones((2, 5, 11)), np.zeros((2, 5, 1)))
        self.assertEqual(c2["upper_feat10"].shape, (2, 10))
        self.assertEqual(c3["lower_feat8"].shape, (2, 8))


if __name__ == "__main__":
    unittest.main()
