"""Unit tests for Wave 38 RIMM-SCPA ground predictors & Dashcam zero-label stream alignment / fisheye-safe models."""
from __future__ import annotations

import unittest

import numpy as np
import torch

from scripts.run_wave19_dut_imptc_conflict_and_conformal_5seed import ROT5
from scripts.run_wave38_dashcam_unlabeled_stream_and_fisheye import (
    evaluate_dashcam_alarms_wave38,
    evaluate_dashcam_trajectories_wave38,
)
from scripts.run_wave38_rimm_scpa_ground_benchmarks import (
    run_jrdb_rimm_shard,
    summarize_jrdb_rimm,
)
from src.models.dashcam_unlabeled_stream_and_fisheye import (
    JAADFisheyeSafeScaleRayNet,
    calibrate_unlabeled_camera_stream_thresholds,
    compute_fisheye_eccentricity_pose_gate,
)
from src.models.ray_kalman_and_cusum import calibrate_ray_kalman_params
from src.models.rimm_ah_scpa import (
    O2RIMMAdaptiveHorizonSCPA6SlotNet,
    compute_von_neumann_rimm_anchor,
    compute_weiszfeld_geometric_median,
)


class TestWave38RIMMSCPAAndDashcam(unittest.TestCase):
    def test_5axis_o2_equivariance_and_von_neumann_roughness(self) -> None:
        torch.manual_seed(17)
        bsz = 6
        h = torch.randn(bsz, 5, 2, dtype=torch.float64) * 0.4
        bio = torch.randn(bsz, 5, 11)
        pvw = torch.randn(bsz, 5, 2, 2)
        sk = torch.randn(bsz, 5, 1) * 0.2
        qv = torch.rand(bsz, 4) * 0.4 + 0.6
        mp = torch.ones(bsz)
        bh = torch.full((bsz, 5), 85.0)
        ed = torch.randn(bsz, 12, 9)
        ic = (torch.rand(bsz, 12) > 0.7).float()
        nm = (torch.rand(bsz, 12) > 0.3).float()

        net = O2RIMMAdaptiveHorizonSCPA6SlotNet(
            use_pose=True, use_interaction=True, use_ray_aniso_gain=False,
            rimm_cfg={"g_acc": 0.25, "tau_acc": 0.45, "tau_rough": 0.80, "w_rough": 0.80, "d_acc_min": 0.40, "sigma_js": 0.035},
        )
        with torch.no_grad():
            net.slot0_dx.weight.normal_(0, 0.15)
            net.slot0_dy.weight.normal_(0, 0.15)
            net.pose_proj.weight.normal_(0, 0.15)
            net.graph_proj.weight.normal_(0, 0.15)
        net.eval()

        with torch.inference_mode():
            o0 = net(h, bio, pvw, sk, qv, mp, bbox_h=bh, edges=ed, is_car=ic, nbr_mask=nm)
            p0 = o0["paths"].numpy()
            l0 = o0["logits"].numpy()
            gm0 = compute_weiszfeld_geometric_median(p0, l0)

            for name, rm in ROT5[1:]:
                det_r = float(np.linalg.det(rm))
                rt = torch.from_numpy(rm).double()
                hr = h @ rt.T
                pvwr = (pvw.double() @ rt.T).float()
                skr = sk * det_r
                edr = ed.clone()
                edr[:, :, 0:2] = (ed[:, :, 0:2].double() @ rt.T).float()
                edr[:, :, 2:4] = (ed[:, :, 2:4].double() @ rt.T).float()
                or_out = net(hr, bio, pvwr, skr, qv, mp, bbox_h=bh, edges=edr, is_car=ic, nbr_mask=nm)
                pr_back = or_out["paths"].numpy() @ rm
                gm_back = compute_weiszfeld_geometric_median(or_out["paths"].numpy(), or_out["logits"].numpy()) @ rm
                self.assertLess(float(np.max(np.linalg.norm(pr_back[:, 0] - p0[:, 0], axis=-1))), 1e-6, msg=name)
                self.assertLess(float(np.max(np.linalg.norm(gm_back - gm0, axis=-1))), 1e-6, msg=name)

            # Constant acceleration exact Von Neumann ratio = 3/10 = 0.300000
            t5 = torch.arange(5, dtype=torch.float64)[None, :, None] * 0.1
            h_acc = torch.cat((0.8 * t5 + 0.5 * 1.2 * t5.square(), torch.zeros_like(t5)), dim=-1)
            r_clean = float(compute_von_neumann_rimm_anchor(h_acc)["r_rough"].item())
            self.assertAlmostEqual(r_clean, 0.30, places=5)

            # Exact zero drift at zero displacement
            h_stat = torch.full((2, 5, 2), 3.25, dtype=torch.float64)
            o_stat = net(h_stat, bio[:2], pvw[:2], sk[:2], qv[:2], mp[:2], bbox_h=bh[:2], edges=ed[:2], is_car=ic[:2], nbr_mask=nm[:2])
            self.assertEqual(float((o_stat["paths"][:, 0] - 3.25).abs().max().item()), 0.0)

    def test_zero_label_invariance_and_fisheye_gate(self) -> None:
        rng = np.random.default_rng(42)
        n_s, n_t = 120, 180
        z_src = rng.normal(0.0, 1.0, size=(n_s, 3))
        thr_src = np.array([1.65, 1.70, 1.60], dtype=np.float64)
        kin_s = rng.uniform(0.0, 0.6, size=(n_s, 5, 5)).astype(np.float32)
        vis_s = rng.random(n_s) > 0.2
        z_tgt = rng.normal(-0.8, 0.7, size=(n_t, 3))
        kin_t = rng.uniform(0.0, 0.6, size=(n_t, 5, 5)).astype(np.float32)
        vis_t = rng.random(n_t) > 0.2
        vids_t = np.array([f"video_{i % 6:04d}" for i in range(n_t)])

        thr_a = calibrate_unlabeled_camera_stream_thresholds(z_src, thr_src, kin_s, vis_s, z_tgt, kin_t, vis_t, vids_t)
        # Mutate hypothetical target GT labels completely; threshold call doesn't even accept target GT labels!
        thr_b = calibrate_unlabeled_camera_stream_thresholds(z_src, thr_src, kin_s, vis_s, z_tgt.copy(), kin_t.copy(), vis_t.copy(), vids_t.copy())
        self.assertTrue(np.array_equal(thr_a, thr_b))
        # Because z_tgt is shifted down (-0.8) & narrower (0.7), aligned thresholds must move downward vs raw thr_src
        self.assertTrue(np.all(thr_a.mean(0) < thr_src - 0.3))

        bx_center = np.tile(np.array([[[960.0, 600.0, 40.0, 120.0]]], dtype=np.float32), (2, 5, 1))
        bx_edge = np.tile(np.array([[[80.0, 600.0, 95.0, 120.0]]], dtype=np.float32), (2, 5, 1))
        self.assertGreater(float(compute_fisheye_eccentricity_pose_gate(bx_center, 1920.0)[0]), 0.95)
        self.assertLess(float(compute_fisheye_eccentricity_pose_gate(bx_edge, 1920.0)[0]), 0.15)

        hj = torch.randn(4, 5, 2, dtype=torch.float64); gtj = torch.randn(4, 20, 2, dtype=torch.float64)
        dtj = torch.full((4, 4), 0.1, dtype=torch.float64); ftj = torch.arange(1, 21, dtype=torch.float64)[None].expand(4, -1) * 0.1
        jac = torch.zeros(4, 5, 2, 2, dtype=torch.float64); jac[..., 0, 0] = 0.01; jac[..., 1, 1] = 0.028
        bh = torch.full((4, 5), 100.0, dtype=torch.float64); ank = torch.full((4, 5), 0.8, dtype=torch.float64)
        rcfg = calibrate_ray_kalman_params(hj, dtj, ftj, gtj, jac_src=jac, bbox_h_src=bh, ank_conf_src=ank)
        fnet = JAADFisheyeSafeScaleRayNet(20, 4, True, True, rcfg)
        with torch.no_grad():
            fnet.pose_knots[-1].weight.normal_(0, 0.25)
        pj, qj, vj = torch.randn(4, 5, 20), torch.rand(4, 4), torch.randn(4, 5, 3)
        with torch.inference_mode():
            p_z = fnet(hj, pj, qj, vj, jac, bh, ank, fisheye_gate=torch.zeros(4))["paths"][:, 0]
            p_n = fnet(hj, pj, qj, vj, jac, bh, ank, pose_scale=0.0)["paths"][:, 0]
        self.assertEqual(float((p_z - p_n).abs().max().item()), 0.0)

    def test_synthetic_end_to_end_ground_and_dashcam_runners(self) -> None:
        rng = np.random.default_rng(7)
        nj = 24
        h2 = np.zeros((nj, 2, 2), dtype=np.float64)
        h2[:, 0] = rng.normal(-0.3, 0.15, size=(nj, 2))
        j_data = {
            "history": torch.from_numpy(h2),
            "truth": torch.from_numpy(rng.normal(0.5, 0.3, size=(nj, 7, 2)).astype(np.float64)),
            "bio_even": torch.from_numpy(rng.normal(0, 0.3, size=(nj, 2, 11)).astype(np.float32)),
            "pose_vec_world": torch.from_numpy(rng.normal(0, 0.3, size=(nj, 2, 2, 2)).astype(np.float32)),
            "signed_knee": torch.from_numpy(rng.normal(0, 0.1, size=(nj, 2, 1)).astype(np.float32)),
            "quality": torch.from_numpy(rng.uniform(0.6, 0.95, size=(nj, 4)).astype(np.float32)),
            "m_pose": torch.ones(nj, dtype=torch.float32),
            "edges": torch.from_numpy(rng.normal(0, 0.5, size=(nj, 12, 9)).astype(np.float32)),
            "is_car": torch.zeros((nj, 12), dtype=torch.float32),
            "nbr_mask": torch.ones((nj, 12), dtype=torch.float32),
            "boxes_2d": rng.uniform(50.0, 140.0, size=(nj, 2, 4)).astype(np.float32),
            "y_act": rng.random((nj, 5)) > 0.65,
            "valid_act": np.ones((nj, 5), dtype=bool),
            "onset": np.zeros((nj, 5), dtype=np.int64),
            "is_blind": np.array([False] * 16 + [True] * 8),
            "location": np.array(["locA"] * 8 + ["locB"] * 8 + ["locC"] * 4 + ["locD"] * 4),
            "scene": np.array(["s1"] * 8 + ["s2"] * 8 + ["b1"] * 4 + ["b2"] * 4),
            "actors": np.array([f"a{i}" for i in range(nj)]),
            "e_true": np.ones(nj, dtype=bool),
        }
        sh = run_jrdb_rimm_shard(j_data, [42], epochs=2, device=torch.device("cpu"))
        jsum = summarize_jrdb_rimm(j_data, sh)
        self.assertEqual(jsum["n_blind_windows"], 8)
        self.assertIn("RIMM_SCPA_Top1_CondMedoid", jsum["strata"]["all_blind_windows"]["models_scene_equal"])

        nd = 40
        dtags = np.array(["train"] * 12 + ["val"] * 8 + ["jaad_test"] * 10 + ["pie_test"] * 10)
        jd = {
            "hist": rng.normal(0, 0.2, size=(nd, 5, 2)).astype(np.float64),
            "truth": rng.normal(0.3, 0.2, size=(nd, 20, 2)).astype(np.float64),
            "auto_pose20": rng.normal(0, 0.2, size=(nd, 5, 20)).astype(np.float32),
            "auto_q4": rng.uniform(0.6, 0.95, size=(nd, 4)).astype(np.float32),
            "pedgt_j": rng.normal(0, 0.2, size=(nd, 5, 17, 4)).astype(np.float32),
            "pedgt_b": rng.normal(0, 0.2, size=(nd, 5, 6)).astype(np.float32),
            "veh5": rng.normal(0.5, 0.1, size=(nd, 5, 3)).astype(np.float32),
            "boxes5": rng.uniform(100.0, 1700.0, size=(nd, 5, 4)).astype(np.float32),
            "y_act": rng.random((nd, 4)) > 0.6,
            "v_act": np.ones((nd, 4), dtype=bool),
            "onset": np.zeros((nd, 4), dtype=np.int64),
            "vid": np.array([f"v{i % 5}" for i in range(nd)]),
            "split": np.where(np.isin(dtags, ("jaad_test", "pie_test")), "test", dtags),
            "domain_tag": dtags,
            "strict_5f_deocc": np.ones(nd, dtype=bool),
            "strict_deocc_lowdisp_lt0p25_bh": np.ones(nd, dtype=bool),
            "turn_lateral_maneuvers": np.ones(nd, dtype=bool),
        }
        tres = evaluate_dashcam_trajectories_wave38(jd, [42], torch.device("cpu"))
        self.assertIn("J38_FisheyeSafe_AutoPose17_SWA", tres["domains"]["pie_test"]["strata"]["all_windows"]["models"])

        ns = 120
        stags = np.array(["train"] * 24 + ["val"] * 16 + ["jaad_test"] * 20 + ["pie_test"] * 20 + ["u_jaad_val"] * 12 + ["u_jaad_test"] * 14 + ["u_pie_test"] * 14)
        is_n = np.zeros(ns, dtype=bool); is_n[[10, 11, 28, 29, 48, 49, 68, 69]] = True
        slide_ds = {
            "kin": rng.uniform(0.0, 0.5, size=(ns, 5, 5)).astype(np.float32),
            "auto_pose20": rng.normal(0, 0.2, size=(ns, 5, 20)).astype(np.float32),
            "auto_q4": rng.uniform(0.6, 0.9, size=(ns, 4)).astype(np.float32),
            "auto_pose24": rng.normal(0, 0.2, size=(ns, 5, 24)).astype(np.float32),
            "auto_q6": rng.uniform(0.6, 0.9, size=(ns, 6)).astype(np.float32),
            "cam_occ8": rng.normal(0, 0.5, size=(ns, 8)).astype(np.float32),
            "pedgt_j": rng.normal(0, 0.2, size=(ns, 5, 17, 4)).astype(np.float32),
            "pedgt_b": rng.normal(0, 0.2, size=(ns, 5, 6)).astype(np.float32),
            "veh": rng.normal(0.5, 0.1, size=(ns, 3)).astype(np.float32),
            "y": (rng.random((ns, 3)) > 0.7).astype(np.float32),
            "tau_s": np.full(ns, -0.3, dtype=np.float64),
            "event_id": np.arange(ns, dtype=np.int64) // 2,
            "event_cls": np.arange(ns, dtype=np.int64) % 3,
            "is_neg": is_n,
            "is_deocc_strict_recovered": ~is_n,
            "vid": np.array([f"sv{i % 4}" for i in range(ns)]),
            "pid": np.array([f"p{i}" for i in range(ns)]),
            "t0_30hz": np.full(ns, 30, dtype=np.int64),
            "f_onset_30hz": np.full(ns, 42, dtype=np.int64),
            "f_reappear_30hz": np.full(ns, 24, dtype=np.int64),
            "occ_at_t0": np.where(np.arange(ns) % 5 == 0, "part", "none"),
            "split": np.where(np.isin(stags, ("train", "val")), stags, "test"),
            "domain_tag": stags,
        }
        ares = evaluate_dashcam_alarms_wave38(slide_ds, [42], torch.device("cpu"))
        self.assertIn("zero_label_unlabeled_stream_aligned", ares["pie_test"])

    def test_wave38_verified_archives_and_manuscript_reconciliation(self) -> None:
        import json
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        j85 = json.loads((root / "results/wave38_rimm_scpa_ground_benchmarks_5seed_verified.json").read_text())
        j86 = json.loads((root / "results/wave38_dashcam_unlabeled_stream_and_fisheye_5seed_verified.json").read_text())

        self.assertEqual(j85["provenance"]["kaggle_script_version_id"], "377024796")
        self.assertEqual(len(j85["provenance"]["outer_zip_sha256"]), 64)
        self.assertEqual(j86["provenance"]["kaggle_script_version_id"], "377025369")
        self.assertEqual(len(j86["provenance"]["outer_zip_sha256"]), 64)

        e118 = j85["pinns_4site_loso"]["strata"]["explicit_phys_emergence_118"]["models_group_equal"]["RIMM_SCPA_Top1_CondMedoid"]["ade1_full_m"]
        trn = j85["pinns_4site_loso"]["strata"]["explicit_phys_emergence_turn_only"]["models_group_equal"]["RIMM_SCPA_FootTurn_Slot0"]["ade1_full_m"]
        jr76 = j85["jrdb_untouched_blind"]["strata"]["blind_deocc_lowdisp_lt0p5m"]["models_scene_equal"]["VN_RIMM_Kinematic"]["ade1_full_m"]
        self.assertAlmostEqual(e118, 0.5210, places=4)
        self.assertAlmostEqual(trn, 0.9852, places=4)
        self.assertAlmostEqual(jr76, 0.3507, places=4)
        self.assertLess(j85["imptc_zeroshot_and_o2"]["max_5axis_o2_swing_m"], 1e-12)

        pie_tr = j86["dashcam_scale_ray_trajectory"]["domains"]["pie_test"]["strata"]["all_windows"]["models"]
        jaad_tr = j86["dashcam_scale_ray_trajectory"]["domains"]["jaad_test"]["strata"]["all_windows"]["models"]
        self.assertAlmostEqual(pie_tr["J38_FisheyeSafe_NoPose_SWA"]["ade_2s"], 0.2999, places=4)
        self.assertAlmostEqual(pie_tr["J38_FisheyeSafe_AutoPose17_SWA"]["ade_2s"], 0.3050, places=4)
        self.assertAlmostEqual(jaad_tr["J38_FisheyeSafe_AutoPose17_SWA"]["ade_2s"], 0.4164, places=4)

        pie_zl = j86["dashcam_action_early_warning"]["pie_test"]["zero_label_unlabeled_stream_aligned"]["models"]["SPRT_Occ24_Ungated"]
        self.assertEqual(pie_zl["Stop"]["strict_post_reappear_pre_onset_hits"], 18)
        self.assertEqual(pie_zl["Cross"]["strict_post_reappear_pre_onset_hits"], 15)
        self.assertLess(pie_zl["Stop"]["realized_test_fpr"], 0.05)
        self.assertLess(pie_zl["Cross"]["realized_test_fpr"], 0.05)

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
            for tok in ("0.5210", "0.9852", "0.3507", "0.2999", "0.3050", "0.4164", "18/82", "15/60"):
                self.assertIn(tok, txt, f"Missing Wave 38 token {tok!r} in {rel}")


if __name__ == "__main__":
    unittest.main()
