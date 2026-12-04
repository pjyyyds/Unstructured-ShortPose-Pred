"""Unit tests for Wave 44 audit closure:
1. Track-B prep-seen/step-missing bug fix & exhaustive 9-branch partition.
2. Blinded JRDB-24 dual-rater annotation templates, Cohen's kappa, & consensus scorer.
3. Missing-3D-pose vs. pose-present-subthreshold-8cm separation in ankle proxy audit.
4. End-to-end O(2) mirror equivariance (without manual prob-diff sign flipping) & factor isolation.
"""
from __future__ import annotations

import unittest
import numpy as np
import torch

from src.models.cephalocaudal_and_car_gaze import extract_causal_5f_pose_lr_cues
from src.models.cond_precursor_ranker import ParityExactCondPrecursorNet, build_conditioned_precursor_features
from src.models.emergence_maneuver_6slot import compute_symmetric_turn_prob_diff, fit_symmetric_lr_platt_pair
from src.models.multi_anchor_onset_benchmark import (
    build_jrdb24_blind_dual_rater_kit,
    compute_blazepose_sequence_multi_anchors,
    score_dual_rater_jrdb24_blind_annotations,
    score_two_track_human_annotations,
    summarize_multi_anchor_alarm_hits,
)
from src.models.tnt_candidate_scorer import (
    build_tnt_candidate_features,
    fit_oof_tnt_parity_scorer,
    predict_tnt_parity_top1,
)


class TestWave44AuditFixesAndJrdb24Kit(unittest.TestCase):
    def test_track_b_prep_seen_step_missing_never_counted_pre_step(self) -> None:
        cids = [f"C{i}" for i in range(1, 8)]
        res = score_two_track_human_annotations(
            {c: "will_start" for c in cids},
            {
                "C1": {},  # both missing -> indeterminate_missing_anchors
                "C2": {"first_visible_prep_rel_frame": -2.0, "first_visible_step_rel_frame": ""},  # BUG FIX: prep<=0, step missing!
                "C3": {"first_visible_prep_rel_frame": 2.0, "first_visible_step_rel_frame": None},  # prep>0, step missing!
                "C4": {"first_visible_prep_rel_frame": "", "first_visible_step_rel_frame": 3.0},  # prep missing, step>0
                "C5": {"first_visible_prep_rel_frame": -1.0, "first_visible_step_rel_frame": 4.0},  # true during_prep_before_step
                "C6": {"first_visible_prep_rel_frame": 1.0, "first_visible_step_rel_frame": 5.0},  # true pre_visible_prep
                "C7": {"first_visible_prep_rel_frame": 5.0, "first_visible_step_rel_frame": 2.0},  # inconsistent order tp > ts
            },
            {c: True for c in cids},
            {c: True for c in cids},
        )
        self.assertEqual(res["model_hits_indeterminate_missing_anchors"], 1)
        self.assertEqual(res["model_hits_prep_seen_step_missing_indeterminate"], 1)
        self.assertEqual(res["model_hits_pre_prep_step_missing_indeterminate"], 1)
        self.assertEqual(res["model_hits_before_step_prep_missing"], 1)
        self.assertEqual(res["model_hits_during_visible_prep_before_step"], 1)
        self.assertEqual(res["model_hits_pre_visible_prep"], 1)
        self.assertEqual(res["model_hits_inconsistent_anchor_order_count"], 1)

    def test_jrdb24_dual_rater_blind_kit_and_consensus_scorer(self) -> None:
        cids = [f"J{i:02d}" for i in range(1, 7)]
        csv1, csv2 = build_jrdb24_blind_dual_rater_kit(cids)
        self.assertNotIn("alarm", csv1.lower())
        self.assertEqual(len(csv1.strip().splitlines()), 7)
        self.assertEqual(len(csv2.strip().splitlines()), 7)

        r1 = {
            "J01": {"first_visible_prep_rel_frame": 2, "first_visible_step_rel_frame": 6},
            "J02": {"first_visible_prep_rel_frame": -1, "first_visible_step_rel_frame": 4},
            "J03": {"first_visible_prep_rel_frame": -3, "first_visible_step_rel_frame": -1},
            "J04": {"first_visible_prep_rel_frame": -2, "first_visible_step_rel_frame": ""},
            "J05": {"first_visible_prep_rel_frame": "", "first_visible_step_rel_frame": ""},
            "J06": {"first_visible_prep_rel_frame": 1, "first_visible_step_rel_frame": 5},
        }
        r2 = {
            "J01": {"first_visible_prep_rel_frame": 3, "first_visible_step_rel_frame": 7},
            "J02": {"first_visible_prep_rel_frame": 0, "first_visible_step_rel_frame": 5},
            "J03": {"first_visible_prep_rel_frame": -2, "first_visible_step_rel_frame": 0},
            "J04": {"first_visible_prep_rel_frame": -1, "first_visible_step_rel_frame": 3},
            "J05": {"first_visible_prep_rel_frame": "", "first_visible_step_rel_frame": ""},
            "J06": {"first_visible_prep_rel_frame": -1, "first_visible_step_rel_frame": 0},
        }
        alarms = {"J01": True, "J02": True, "J03": True, "J04": True, "J05": False, "J06": True}
        out = score_dual_rater_jrdb24_blind_annotations(r1, r2, alarms, frame_tol=2)
        self.assertEqual(out["n_model_hits_before_speed"], 5)
        self.assertEqual(out["consensus_confirmed_pre_step_hits"], 2)  # ONLY J01 and J02!
        self.assertEqual(out["consensus_8_model_hits"]["step_already_started_either_rater"], 2)  # J03 and J06
        self.assertEqual(out["consensus_8_model_hits"]["indeterminate_or_disagreed"], 1)  # J04 (R1 step missing)
        self.assertEqual(out["either_rater_indeterminate_count"], 2)  # J04, J05

    def test_ankle_proxy_separates_no_pose_from_subthreshold_8cm(self) -> None:
        ts = np.linspace(-0.4, 1.6, 21)
        j_none = np.full((21, 33, 3), np.nan)
        j_cont = np.zeros((21, 33, 3))
        j_cont[ts >= 0.2, 27, 0] = 0.045  # continuous 3D pose, max swing 4.5cm < 8cm!
        j_part = np.full((21, 33, 3), np.nan)
        j_part[[0, 5, 10], :, :] = 0.0
        j_part[10, 27, 0] = 0.03  # sparse <80% 3D pose, max swing 3.0cm < 8cm

        recs = [
            compute_blazepose_sequence_multi_anchors(j_none, ts, speed_onset_s=1.0),
            compute_blazepose_sequence_multi_anchors(j_cont, ts, speed_onset_s=1.0),
            compute_blazepose_sequence_multi_anchors(j_part, ts, speed_onset_s=1.0),
        ]
        sm = summarize_multi_anchor_alarm_hits(recs, np.array([True, True, False]), np.array([True, True, True]))
        self.assertEqual(sm["starters_pose_missing_or_subthreshold"], 3)
        self.assertEqual(sm["starters_no_3d_pose_baseline_or_future"], 1)
        self.assertEqual(sm["starters_pose_present_subthreshold_8cm"], 2)
        self.assertEqual(sm["starters_pose_continuous_ge80pct_subthreshold_8cm"], 1)
        self.assertEqual(sm["starters_pose_partial_lt80pct_subthreshold_8cm"], 1)
        self.assertEqual(sm["hits_no_3d_pose_baseline_or_future"], 1)
        self.assertEqual(sm["hits_pose_present_subthreshold_8cm"], 1)

    def test_end_to_end_mirror_equivariance_and_isolated_pose_switches(self) -> None:
        torch.manual_seed(7)
        rng = np.random.default_rng(7)
        n, tf = 36, 15
        ts = np.arange(1, tf + 1)[None, :] * 0.1
        dt = np.full((n, 4), 0.1)
        h = np.zeros((n, 5, 2))
        h[:, :, 0] = np.arange(5)[None, :] * 0.15 + rng.normal(0.0, 0.005, size=(n, 5))
        h[:, :, 1] = rng.normal(0.0, 0.005, size=(n, 5))
        pv = rng.normal(0.0, 0.4, size=(n, 5, 2, 2))
        sk = rng.normal(0.0, 0.2, size=(n, 5, 1))
        be = np.abs(rng.normal(0.5, 0.1, size=(n, 5, 11)))
        qual = np.full((n, 2), 0.9)
        mp = np.ones(n)
        ed = rng.normal(0.0, 1.5, size=(n, 4, 4))
        ic = np.array([[1.0, 0.0, 1.0, 0.0]] * n)
        nm = np.ones((n, 4))
        ug = pv[:, :, 0, :].copy()
        gv = np.ones((n, 5), dtype=bool)

        # Deliberately imbalanced left (22) vs right (5) training labels to test symmetric Platt + tied slot bias!
        ya = np.zeros((n, 5), dtype=bool)
        ya[:22, 2] = True
        ya[22:27, 3] = True
        va = np.ones((n, 5), dtype=bool)

        head = ParityExactCondPrecursorNet().eval()
        f20 = build_conditioned_precursor_features(
            torch.from_numpy(h), torch.from_numpy(be), torch.from_numpy(pv), torch.from_numpy(sk),
            torch.from_numpy(qual), torch.from_numpy(mp), torch.from_numpy(ed), torch.from_numpy(ic),
            torch.from_numpy(nm), torch.from_numpy(dt),
        )
        base_lg = torch.zeros((n, 5), dtype=torch.float32)
        with torch.inference_mode():
            act_lg = head(f20, base_lg).numpy()
        a_lr, b_lr = fit_symmetric_lr_platt_pair(act_lg, ya, va)
        td0 = compute_symmetric_turn_prob_diff(act_lg, a_lr, b_lr)

        # Isolated factor switch check: fixed velocity axis & fixed td0, toggling ONLY body pose cues
        c_no_body, uf_v1 = extract_causal_5f_pose_lr_cues(h, dt, pv, mp, ug, gv, mp, act_turn_diff=td0, return_u_fwd=True, use_coronal_axis_fallback=False, use_body_pose_cues=False)
        c_with_body, uf_v2 = extract_causal_5f_pose_lr_cues(h, dt, pv, mp, ug, gv, mp, act_turn_diff=td0, return_u_fwd=True, use_coronal_axis_fallback=False, use_body_pose_cues=True)
        self.assertTrue(np.allclose(uf_v1, uf_v2))
        self.assertTrue(np.allclose(c_no_body[:, 4], c_with_body[:, 4]))
        self.assertEqual(float(np.abs(c_no_body[:, :4]).max()), 0.0)
        self.assertGreater(float(np.abs(c_with_body[:, :4]).max()), 0.05)

        cv2 = h[:, -1:] + np.stack([1.2 * ts, np.zeros_like(ts)], axis=-1)
        tl = h[:, -1:] + np.stack([1.0 * ts, +0.45 * (ts ** 1.2)], axis=-1)
        tr = h[:, -1:] + np.stack([1.0 * ts, -0.45 * (ts ** 1.2)], axis=-1)
        pool7 = np.stack([cv2, cv2 * 1.04, cv2 * 0.5, cv2 * 0.2, tl, tr, cv2 * 0.7], axis=1)
        act_m = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        cues0, uf0 = extract_causal_5f_pose_lr_cues(h, dt, pv, mp, ug, gv, mp, act_turn_diff=td0, return_u_fwd=True)
        feat0 = build_tnt_candidate_features(pool7, np.zeros((n, 7)), h, dt, ts, cv2, cv2, ed, ic, nm, pose_lr_cues=cues0, is_actual_slot_mask=act_m, u_ref_fwd=uf0)
        gt = np.where((td0 >= 0)[:, None, None], tl, tr)
        md = fit_oof_tnt_parity_scorer(feat0, pool7, gt, np.repeat([0, 1, 2], 12), allow_anchor_margin=False, symmetric_turn_pair=(4, 5))
        sel0, _, _ = predict_tnt_parity_top1(feat0, pool7, md)

        # Improper reflection M in O(2)\SO(2) applied to ALL raw inputs, ZERO manual flip of td!
        rmat = np.array([[0.6, -0.8], [-0.8, -0.6]])
        ed_r = np.concatenate([ed[:, :, :2] @ rmat.T, ed[:, :, 2:4] @ rmat.T], axis=-1)
        f20_r = build_conditioned_precursor_features(
            torch.from_numpy(h @ rmat.T), torch.from_numpy(be), torch.from_numpy(pv @ rmat.T), torch.from_numpy(-sk),
            torch.from_numpy(qual), torch.from_numpy(mp), torch.from_numpy(ed_r), torch.from_numpy(ic),
            torch.from_numpy(nm), torch.from_numpy(dt),
        )
        with torch.inference_mode():
            act_lg_r = head(f20_r, base_lg).numpy()
        td_r = compute_symmetric_turn_prob_diff(act_lg_r, a_lr, b_lr)
        self.assertLess(float(np.max(np.abs(td0 + td_r))), 1e-6)
        cues_r, uf_r = extract_causal_5f_pose_lr_cues(h @ rmat.T, dt, pv @ rmat.T, mp, ug @ rmat.T, gv, mp, act_turn_diff=td_r, return_u_fwd=True)
        pool7_r = (pool7 @ rmat.T)[:, [0, 1, 2, 3, 5, 4, 6]]
        feat_r = build_tnt_candidate_features(pool7_r, np.zeros((n, 7)), h @ rmat.T, dt, ts, cv2 @ rmat.T, cv2 @ rmat.T, ed_r, ic, nm, pose_lr_cues=cues_r, is_actual_slot_mask=act_m, u_ref_fwd=uf_r)
        sel_r, _, _ = predict_tnt_parity_top1(feat_r, pool7_r, md)
        self.assertLess(float(np.max(np.abs((sel0 @ rmat.T) - sel_r))), 1e-6)


if __name__ == "__main__":
    unittest.main()
