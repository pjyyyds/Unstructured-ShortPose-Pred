"""Unit tests for Wave 37: strictly causal PIE vehicle speed, strict first-alarm scoring, & O(2) pose-trust gate."""
from __future__ import annotations

import unittest

import numpy as np

from scripts.run_wave36_pie_set03_blind_holdout import _pie_obd_to_veh_map, _score_events_at_thresholds
from src.models.pose_trust_gate import (
    apply_disp_only_pose_trust,
    apply_foot_turn_pose_trust,
    compute_pose_trust_observables,
    fit_source_pose_trust_rules,
)


class TestWave37PoseTrustAndCausalPie(unittest.TestCase):
    def test_pie_obd_veh_map_strictly_causal_zero_future_leak(self) -> None:
        xml_a = b"<vehicle><frame id='0' OBD_speed='15.0'/><frame id='15' OBD_speed='15.0'/><frame id='30' OBD_speed='15.0'/></vehicle>"
        xml_b = b"<vehicle><frame id='0' OBD_speed='15.0'/><frame id='15' OBD_speed='15.0'/><frame id='30' OBD_speed='99.0'/></vehicle>"
        ma = _pie_obd_to_veh_map(xml_a)
        mb = _pie_obd_to_veh_map(xml_b)
        self.assertEqual(ma[0], mb[0])
        self.assertEqual(ma[15], mb[15], "Frame 15 vehicle feature must not depend on future frame 30!")

    def test_first_alarm_scoring_rejects_premature_occluded_alarm(self) -> None:
        # Event 1: fires at t0=94 (still occluded before f_reappear=100) AND again at t0=103 (visible < f_onset=109)
        # Event 2: silent during occlusion, first alarm at t0=103 (visible, 100 <= 103 < 109) -> TRUE hit!
        slide_ds = {
            "split": np.array(["test"] * 7),
            "is_neg": np.array([True, False, False, False, False, False, False]),
            "event_id": np.array([999, 1, 1, 1, 2, 2, 2]),
            "event_cls": np.array([-1, 2, 2, 2, 2, 2, 2]),
            "tau_s": np.array([0.0, -0.5, -0.2, 0.0, -0.5, -0.2, 0.0]),
            "t0_30hz": np.array([50, 94, 103, 109, 94, 103, 109]),
            "f_onset_30hz": np.array([50, 109, 109, 109, 109, 109, 109]),
            "f_reappear_30hz": np.array([-1, 100, 100, 100, 100, 100, 100]),
            "occ_at_t0": np.array(["none", "full", "none", "none", "full", "none", "none"]),
            "vid": np.array(["v1"] * 7),
            "pid": np.array(["p1"] * 7),
            "is_deocc_strict_recovered": np.array([False, True, True, True, True, True, True]),
        }
        scores = np.zeros((7, 3), dtype=np.float64)
        scores[1, 2] = 0.9  # Event 1 premature occluded alarm!
        scores[2, 2] = 0.9  # Event 1 later visible alarm
        scores[5, 2] = 0.9  # Event 2 clean post-reappearance first alarm!
        res = _score_events_at_thresholds(scores, np.array([0.5, 0.5, 0.5]), slide_ds)["Cross"]
        self.assertEqual(res["strict_post_reappear_pre_onset_hits"], 1)
        self.assertEqual(res["premature_occluded_first_alarm_count"], 1)
        self.assertEqual(res["legacy_filtered_visible_pre_hits"], 2)
        self.assertFalse(res["events"][0]["hit_strict_post_reappear_pre_onset"])
        self.assertTrue(res["events"][1]["hit_strict_post_reappear_pre_onset"])

    def test_pose_trust_observables_exact_o2_invariance_and_calibration(self) -> None:
        rng = np.random.default_rng(37)
        h = rng.normal(0.0, 0.25, size=(24, 5, 2))
        pv = rng.normal(0.0, 1.0, size=(24, 5, 2, 2))
        obs0 = compute_pose_trust_observables(h, pv)
        for th in (0.0, 0.73, np.pi / 2, -1.41):
            c, s = np.cos(th), np.sin(th)
            rot = np.array([[c, -s], [s, c]])
            for ref in (np.eye(2), np.array([[1.0, 0.0], [0.0, -1.0]])):
                op = rot @ ref
                obs_t = compute_pose_trust_observables(h @ op.T, pv @ op.T)
                for k in ("d_hist", "s_foot", "c_turn"):
                    self.assertLess(float(np.max(np.abs(obs0[k] - obs_t[k]))), 1e-6, f"O(2) swing on {k}")

        cv = rng.normal(0.0, 0.4, size=(24, 10, 2))
        p_np = cv + rng.normal(0.0, 0.05, size=(24, 10, 2))
        p_po = p_np + rng.normal(0.0, 0.08, size=(24, 10, 2))
        gt = p_np.copy()
        grp = np.array(["s0"] * 8 + ["s1"] * 8 + ["s2"] * 8)
        cfgs = fit_source_pose_trust_rules(cv, p_np, p_po, gt, obs0, grp)
        pr_d, wd = apply_disp_only_pose_trust(p_np, p_po, obs0, cfgs["disp_only_pose"])
        pr_f, wf = apply_foot_turn_pose_trust(p_np, p_po, obs0, cfgs["foot_turn_pose"])
        self.assertEqual(pr_d.shape, (24, 10, 2))
        self.assertEqual(pr_f.shape, (24, 10, 2))
        self.assertTrue(np.all((wd >= 0.0) & (wd <= 1.0) & (wf >= 0.0) & (wf <= 1.0)))

    def test_jrdb_blind_pose_trust_pipeline_smoke(self) -> None:
        import torch
        from scripts.run_jrdb_rc1_pose_quality_and_initiation_5seed import build_jrdb_3d_pose_o2_features
        from scripts.run_wave37_pose_trust_same_predictor import evaluate_jrdb_blind_pose_trust

        rng = np.random.default_rng(71)
        n = 30
        hist = rng.normal(0.0, 0.25, size=(n, 2, 2))
        hist[:, -1] = 0.0
        truth = rng.normal(0.0, 0.4, size=(n, 7, 2))
        truth[-6:] *= 0.02  # standing subset
        pf = build_jrdb_3d_pose_o2_features(rng.normal(0.0, 0.4, size=(n, 5, 33, 3)))
        is_b = np.zeros(n, dtype=bool)
        is_b[18:] = True
        ya = np.zeros((n, 5), dtype=bool)
        ya[:, 2] = rng.random(n) > 0.5
        sc = np.array([f"tr_{i % 3}" if i < 18 else f"bl_{i % 3}" for i in range(n)])
        data = {
            "history": torch.from_numpy(hist), "truth": torch.from_numpy(truth),
            "boxes_2d": np.abs(rng.normal(80.0, 10.0, size=(n, 2, 4))).astype(np.float32), **pf,
            "edges": torch.zeros((n, 12, 9), dtype=torch.float32),
            "is_car": torch.zeros((n, 12), dtype=torch.float32),
            "nbr_mask": torch.zeros((n, 12), dtype=torch.float32),
            "y_act": ya, "valid_act": np.ones((n, 5), dtype=bool), "onset": np.zeros((n, 5), dtype=np.int64),
            "scene": sc, "location": sc, "actors": np.array([f"{sc[i]}:{i}" for i in range(n)]),
            "is_blind": is_b, "e_true": rng.random(n) > 0.3,
        }
        res = evaluate_jrdb_blind_pose_trust(data, epochs=2, device=torch.device("cpu"), seeds=(42,))
        self.assertIn("blind_true_standing_gt_lt0p25m", res["strata"])
        self.assertIn("SamePred_FootTurn_PoseTrust", res["strata"]["all_blind_windows"]["models_scene_equal"])

    def test_wave37_verified_archives_and_manuscript_reconciliation(self) -> None:
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        j83 = json.loads((root / "results/wave37_pose_trust_same_predictor_5seed_verified.json").read_text())
        j84 = json.loads((root / "results/wave37_pie_set03_causal_blind_holdout_5seed_verified.json").read_text())

        self.assertEqual(j83["provenance"]["kaggle_script_version_id"], "376191605")
        self.assertEqual(len(j83["provenance"]["outer_zip_sha256"]), 64)
        self.assertEqual(j84["provenance"]["kaggle_script_version_id"], "376191907")
        self.assertEqual(len(j84["provenance"]["outer_zip_sha256"]), 64)
        self.assertEqual(j84["preregistration_sha256"], "a00c2bc0dc9b80f6394937756cc3ac1d077f70f772f4c6d1a813baa8bb7fd061")

        st_p = j83["pinns_4site_loso_same_predictor"]["strata"]["true_standing_gt_lt0p25m"]["mean_pred_disp_m_pooled"]
        st_j = j83["jrdb_untouched_blind_same_predictor"]["strata"]["blind_true_standing_gt_lt0p25m"]["mean_pred_disp_m_pooled"]
        self.assertAlmostEqual(st_p["SamePred_AlwaysPose"], 0.0955, places=4)
        self.assertAlmostEqual(st_p["SamePred_FootTurn_PoseTrust"], 0.0921, places=4)
        self.assertAlmostEqual(st_j["SamePred_AlwaysPose"], 0.0209, places=4)
        self.assertAlmostEqual(st_j["SamePred_FootTurn_PoseTrust"], 0.0196, places=4)
        self.assertEqual(j83["pinns_4site_loso_same_predictor"]["strata"]["core_74_true_standing"]["n_windows"], 1)
        self.assertAlmostEqual(
            j83["jrdb_untouched_blind_same_predictor"]["strata"]["blind_turn_active_maneuvers"]["models_scene_equal"]["SamePred_FootTurn_PoseTrust"]["ade1_full_m"],
            0.8645, places=4,
        )

        tj84 = j84["blind_dashcam_scale_ray_trajectory"]["strata"]["all_pie_set03_windows"]["models"]
        self.assertAlmostEqual(tj84["J28_SameArch_NoPose_Veh"]["ade_2s"], 0.3055, places=4)
        self.assertAlmostEqual(tj84["J28_AutoPose17_ScaleRay_Veh"]["ade_2s"], 0.3207, places=4)
        iso84 = j84["blind_action_early_warning"]["secondary_diagnostic_retrospective_iso_pie_fpr_0p050"]["models"]["SPRT_Occ24_TrainCamGate"]
        self.assertEqual(iso84["Stop"]["strict_post_reappear_pre_onset_hits"], 30)
        self.assertEqual(iso84["Cross"]["strict_post_reappear_pre_onset_hits"], 22)

        docs = [
            "paper/IEEE_TITS_ShortPose_Manuscript.md",
            "paper/ieee_tits_latex/main.tex",
            "paper/ShortPose_Unstructured_Pedestrian_Paper.md",
            "paper/thuthesis_latex/main.tex",
            "paper/PPT_20Slides_Defense_Evidence_Map.md",
            "reviews/PROJECT_REVIEW_SUMMARY.md",
        ]
        for rel in docs:
            txt = (root / rel).read_text(encoding="utf-8")
            for tok in ("9.21", "1.96", "0.8645", "0.3665", "0.3207", "30/82", "22/60"):
                self.assertIn(tok, txt, f"Missing Wave 37 token {tok!r} in {rel}")


if __name__ == "__main__":
    unittest.main()
