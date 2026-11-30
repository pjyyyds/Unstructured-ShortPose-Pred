"""End-to-end synthetic smoke and pre-registration lock tests for Wave 36 blind holdout."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import torch

from scripts.run_jrdb_rc1_pose_quality_and_initiation_5seed import build_jrdb_3d_pose_o2_features
from scripts.run_wave36_jrdb_untouched_blind_holdout import (
    _load_official_st_2_7_class,
    evaluate_jrdb_blind_holdout_5seed,
)
from scripts.run_wave36_pie_set03_blind_holdout import (
    _collect_specs_from_tracks,
    _materialize_dashcam_tensors,
    evaluate_pie_blind_alarms,
    evaluate_pie_blind_trajectories,
)


class TestWave36BlindHoldout(unittest.TestCase):
    def test_preregistration_json_and_official_st_2_7(self) -> None:
        root = Path(__file__).resolve().parents[1]
        prereg = json.loads((root / "data/annotations/wave36_blind_holdout_preregistration.json").read_text())
        self.assertEqual(prereg["protocol_id"], "wave36_one_shot_independent_blind_holdout_v1")
        self.assertTrue(prereg["no_post_hoc_retuning"])
        self.assertEqual(len(prereg["track_a_jrdb_untouched_vault"]["untouched_blind_recordings"]), 3)

        cls = _load_official_st_2_7_class(root)
        net = cls(
            tok_dim=11, nhid=128, nhead=4, dim_feedfwd=1024, nlayers_local=6, nlayers_global=3,
            dropout=0.1, output_scale=1, obs_and_pred=9, num_tokens=2, device="cpu",
        ).eval()
        with torch.no_grad():
            out = net(torch.randn(3, 2, 2, 4), torch.zeros(3, 1, dtype=torch.bool))
        self.assertEqual(tuple(out.shape), (3, 9, 1, 2))

    def test_jrdb_blind_holdout_pipeline_smoke(self) -> None:
        root = Path(__file__).resolve().parents[1]
        rng = np.random.default_rng(36)
        n = 36
        hist = rng.normal(0.0, 0.3, size=(n, 2, 2))
        hist[:, -1] = 0.0
        truth = rng.normal(0.0, 0.5, size=(n, 7, 2))
        joints = rng.normal(0.0, 0.4, size=(n, 5, 33, 3))
        pf = build_jrdb_3d_pose_o2_features(joints)
        is_b = np.zeros(n, dtype=bool)
        is_b[24:] = True
        ya = np.zeros((n, 5), dtype=bool)
        ya[:, 2] = rng.random(n) > 0.4
        va = np.ones((n, 5), dtype=bool)
        on = np.zeros((n, 5), dtype=np.int64)
        sc = np.array([f"tr_{i % 3}" if i < 24 else f"bl_{i % 3}" for i in range(n)])
        data = {
            "history": torch.from_numpy(hist), "truth": torch.from_numpy(truth), "joints_3d": joints,
            "boxes_2d": np.abs(rng.normal(80.0, 15.0, size=(n, 2, 4))).astype(np.float32), **pf,
            "edges": torch.zeros((n, 12, 9), dtype=torch.float32),
            "is_car": torch.zeros((n, 12), dtype=torch.float32),
            "nbr_mask": torch.zeros((n, 12), dtype=torch.float32),
            "y_act": ya, "valid_act": va, "onset": on, "scene": sc, "location": sc,
            "actors": np.array([f"{sc[i]}:{i}" for i in range(n)]),
            "is_blind": is_b, "e_true": rng.random(n) > 0.3,
        }
        res = evaluate_jrdb_blind_holdout_5seed(data, root, epochs=2, device=torch.device("cpu"), seeds=(42,))
        blob = json.dumps(res, allow_nan=False)
        self.assertIn("EKR6_Full_Slot0", blob)
        self.assertIn("Official_SocialTransmotion", blob)

    def test_pie_blind_alarms_and_trajectories_smoke(self) -> None:
        rng = np.random.default_rng(77)
        tracks = []
        kpt_map = {}
        for sp_idx, sp in enumerate(("train", "val", "test")):
            for t_i in range(4):
                vid = f"{sp}_v{t_i}"
                trk_k = f"{t_i}:p{t_i}"
                boxes = {}
                for fr in range(120):
                    occ = "part" if 30 <= fr < 45 else "none"
                    walk = 0 if (t_i == 0 and fr < 54) else (1 if (t_i == 1 and fr < 54) else (1 if t_i == 0 else (0 if t_i == 1 else 1)))
                    cross = 1.0 if (t_i == 2 and fr >= 54) else 0.0
                    fcx = 400.0 + 1.5 * fr + (12.0 if fr > 60 else 0.0)
                    boxes[fr] = {"fcx": fcx, "cy": 500.0, "fby": 560.0, "w": 45.0, "h": 120.0, "occ": occ, "walk": walk, "cross": cross}
                    kpt_map[(vid, trk_k, fr)] = np.dstack([
                        np.full((17,), fcx, np.float32) + rng.normal(0, 4, 17).astype(np.float32),
                        np.linspace(450.0, 558.0, 17, dtype=np.float32),
                        np.full((17,), 0.85, np.float32),
                    ])[0]
                tracks.append((vid, sp, trk_k, f"p{t_i}", boxes, {fr: 0.5 for fr in range(120)}))
        tr_sp, sl_sp, _ = _collect_specs_from_tracks(tracks, traj_stride=30, max_neg_per_track=3)
        traj_d, slide_d = _materialize_dashcam_tensors(tr_sp, sl_sp, kpt_map)
        al = evaluate_pie_blind_alarms(slide_d, [42], torch.device("cpu"))
        tj = evaluate_pie_blind_trajectories(traj_d, [42], torch.device("cpu"))
        s_json = json.dumps({"al": al, "tj": tj}, allow_nan=False)
        self.assertIn("SPRT_Occ24_TrainCamGate", s_json)
        self.assertIn("PedGT_GraphTransformer_IV2025", s_json)
        self.assertIn("J28_AutoPose17_ScaleRay_Veh", s_json)

    def test_wave36_verified_archives_and_manuscript_reconciliation(self) -> None:
        import hashlib

        root = Path(__file__).resolve().parents[1]
        prereg_bytes = (root / "data/annotations/wave36_blind_holdout_preregistration.json").read_bytes()
        expected_sha = hashlib.sha256(prereg_bytes).hexdigest()
        self.assertEqual(expected_sha, "a00c2bc0dc9b80f6394937756cc3ac1d077f70f772f4c6d1a813baa8bb7fd061")

        j81 = json.loads((root / "results/wave36_jrdb_untouched_blind_holdout_5seed_verified.json").read_text())
        j82 = json.loads((root / "results/wave36_pie_set03_blind_holdout_5seed_verified.json").read_text())
        self.assertEqual(j81["preregistration_sha256"], expected_sha)
        self.assertEqual(j82["preregistration_sha256"], expected_sha)
        self.assertEqual(j81["provenance"]["kaggle_script_version_id"], "376040748")
        self.assertEqual(j82["provenance"]["kaggle_script_version_id"], "376040167")

        st_all = j81["results"]["strata"]["all_blind_windows"]["models_scene_equal"]
        self.assertAlmostEqual(st_all["EKR6_Full_Slot0"]["ade1_full_m"], 0.2396, places=4)
        self.assertAlmostEqual(st_all["Last2_CV"]["ade1_full_m"], 0.2552, places=4)
        self.assertAlmostEqual(st_all["Official_SocialTransmotion"]["ade1_full_m"], 0.2653, places=4)

        lk = j82["blind_action_early_warning"]["primary_locked_jaad_val_np_thresholds"]
        sprt = lk["models"]["SPRT_Occ24_TrainCamGate"]
        self.assertEqual(sprt["Cross"]["strict_post_reappear_pre_onset_hits"], 11)
        self.assertEqual(sprt["Stop"]["strict_post_reappear_pre_onset_hits"], 7)
        self.assertEqual(sprt["Start"]["strict_post_reappear_pre_onset_hits"], 6)
        self.assertAlmostEqual(
            lk["paired_mcnemar"]["occ24_camgate_vs_pedgt"]["Cross"]["strict_post_reappear_pre_onset"]["exact_two_sided_p"],
            0.0224609375,
            places=6,
        )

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
            for token in ("0.2396", "0.2552", "0.2653", "0.3552", "11/60", "1/60", "0.00635", "7/82", "20/82", "0.3055", "0.3206"):
                self.assertIn(token, txt, f"Missing {token!r} in {rel}")


if __name__ == "__main__":
    unittest.main()
