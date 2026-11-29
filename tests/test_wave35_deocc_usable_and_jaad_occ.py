"""Unit tests for Wave 35 PINNS Usable-Deocc SCPA (24,299 params) & JAAD Pure-Camera Occlusion/Mondrian NP."""
from __future__ import annotations

import math
import unittest
import numpy as np
import torch

from src.models.deocc_usable_scpa import (
    O2UsableDeoccSocialCPAPassivityRay6SlotNet,
    compute_deocc_jump_filtered_velocity,
)
from src.models.jaad_occ_aware_alarms import (
    compute_mondrian_ego_nonconformity,
    compute_zero_label_anatomical_vis_mask,
    fit_train_camera_unoccluded_classifier,
    kpts5_to_occ_aware_full17_autopose,
    predict_camera_unoccluded_mask,
)


class TestWave35DeoccUsableAndJaadOcc(unittest.TestCase):
    def test_param_parity_small_box_shutoff_and_o2_equivariance(self) -> None:
        torch.manual_seed(7)
        jcfg = {"kappa_jump": 5.0, "w_ray_damp": 0.65, "sigma_ray_js": 0.06, "d_ref": 0.55}
        m_full = O2UsableDeoccSocialCPAPassivityRay6SlotNet(use_pose=True, jump_cfg=jcfg).eval()
        m_nop = O2UsableDeoccSocialCPAPassivityRay6SlotNet(use_pose=False, jump_cfg=jcfg).eval()
        m_nop.load_state_dict(m_full.state_dict(), strict=False)
        self.assertEqual(sum(p.numel() for p in m_full.parameters()), 24299)

        b = 4
        hist = torch.randn(b, 5, 2, dtype=torch.float64) * 0.15
        bio = torch.randn(b, 5, 11)
        pvw = torch.randn(b, 5, 2, 2, dtype=torch.float64)
        sk = torch.randn(b, 5, 1)
        qv = torch.tensor([[0.90, 0.9, 0.9, 0.9], [0.92, 0.9, 0.9, 0.9], [0.65, 0.9, 0.9, 0.9], [0.95, 0.9, 0.9, 0.9]])
        mp = torch.ones(b)
        bh_small = torch.full((b, 5), 42.0)  # < 48px -> must produce exact 0.0m pose swing!
        ac = torch.full((b, 5), 0.8)
        jac = torch.randn(b, 5, 2, 2, dtype=torch.float64) * 0.04
        edges = torch.randn(b, 12, 7)
        edges[:, :, 4] = edges[:, :, :2].norm(dim=-1)
        is_car = (torch.rand(b, 12) > 0.5).float()
        nmask = (torch.rand(b, 12) > 0.3).float()

        with torch.no_grad():
            o_s = m_full(hist, bio, pvw, sk, qv, mp, None, jac, bh_small, ac, edges, is_car, nmask)
            o_0 = m_nop(hist, bio, pvw, sk, qv, mp, None, jac, bh_small, ac, edges, is_car, nmask)
        self.assertLess((o_s["paths"][:, 0] - o_0["paths"][:, 0]).abs().max().item(), 1e-12)

        bh_big = torch.full((b, 5), 78.0)
        th = 1.13
        rot = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], dtype=torch.float64)
        ref = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.float64)
        for qm, sgn in ((rot, 1.0), (ref @ rot, -1.0)):
            edges_q = edges.clone()
            edges_q[:, :, 0:2] = (edges[:, :, 0:2].double() @ qm.T).float()
            edges_q[:, :, 2:4] = (edges[:, :, 2:4].double() @ qm.T).float()
            with torch.no_grad():
                o1 = m_full(hist, bio, pvw, sk, qv, mp, None, jac, bh_big, ac, edges, is_car, nmask)["paths"][:, 0] @ qm.T
                o2 = m_full(hist @ qm.T, bio, pvw @ qm.T, sk * sgn, qv, mp, None, jac @ qm.T, bh_big, ac, edges_q, is_car, nmask)["paths"][:, 0]
            self.assertLess((o1 - o2).abs().max().item(), 1e-6)

    def test_deocc_jump_filter_and_jaad_camera_occ_and_mondrian_np(self) -> None:
        # 1) Viewing-ray jump suppression
        h = torch.tensor([[[0.0, 0.0], [0.0, 0.02], [0.0, 0.04], [0.0, 0.06], [0.18, 0.08]]], dtype=torch.float64)
        jac = torch.zeros(1, 5, 2, 2, dtype=torch.float64)
        jac[:, :, 0, 1] = 0.02
        jac[:, :, 1, 0] = 0.08  # viewing ray along +X!
        bh = torch.tensor([[60.0, 60.0, 61.0, 60.0, 82.0]], dtype=torch.float64)
        ac = torch.tensor([[0.15, 0.15, 0.20, 0.20, 0.85]], dtype=torch.float64)
        out = compute_deocc_jump_filtered_velocity(h, None, jac, bh, ac, kappa_jump=8.0, w_ray_damp=0.8, sigma_ray_js=0.05)
        self.assertLess(abs(float(out["v_filt"][0, 0])), 0.6 * abs(float(out["v_last"][0, 0])))
        self.assertAlmostEqual(float(out["v_filt"][0, 1]), 0.20, places=2)

        # 2) Pure-camera occlusion detector separates car-occluded lower body from visible pedestrian
        rng = np.random.default_rng(11)
        feats, ys = [], []
        for i in range(80):
            k5 = np.zeros((5, 17, 3), dtype=np.float32)
            bx5 = np.tile(np.array([100.0, 200.0, 36.0, 100.0], dtype=np.float32), (5, 1))
            k5[:, :13, 2] = 0.82
            k5[:, 5:7, 1] = 125.0; k5[:, 11:13, 1] = 155.0
            if i < 40:  # unoccluded
                k5[:, 13:17, 2] = 0.78; k5[:, 15:17, 1] = 196.0; ys.append(1.0)
            else:  # lower-body occluded behind car
                k5[:, 13:17, 2] = 0.08; k5[:, 15:17, 1] = 158.0; ys.append(0.0)
            _, _, co8 = kpts5_to_occ_aware_full17_autopose(k5 + rng.normal(0, 0.01, k5.shape), bx5, 100.0)
            feats.append(co8)
        cam_arr, y_arr = np.asarray(feats), np.asarray(ys)
        anat_m = compute_zero_label_anatomical_vis_mask(cam_arr)
        self.assertGreater(float((anat_m == (y_arr > 0.5)).mean()), 0.95)
        clf = fit_train_camera_unoccluded_classifier(cam_arr, y_arr)
        _, pred_m = predict_camera_unoccluded_mask(clf, cam_arr)
        self.assertGreater(float((pred_m == (y_arr > 0.5)).mean()), 0.95)

        # 3) Standing negative Stop noise is suppressed by Mondrian ego nonconformity
        p_ref = np.column_stack([rng.uniform(0.02, 0.2, 60), rng.uniform(0.02, 0.2, 60), rng.uniform(0.02, 0.2, 60)])
        kin_ref = np.zeros((60, 5, 5), dtype=np.float32)
        kin_ref[:30, 1:, 4] = 0.05  # standing
        kin_ref[30:, 1:, 4] = 0.90  # walking
        dh_ref = rng.normal(0, 0.05, 60)
        z = compute_mondrian_ego_nonconformity(p_ref, kin_ref, dh_ref, p_ref, kin_ref, dh_ref)
        self.assertLess(float(z[:30, 1].mean()), float(z[30:, 1].mean()) - 1.5)

    def test_wave35_pinns_and_jaad_runner_pipelines_smoke(self) -> None:
        from scripts.run_wave35_jaad_auto_occ_and_fpr import (
            JAADIntra5FSPRTPrecursorNet,
            audit_mondrian_and_video_oof_conformal,
            fit_train_video_oof_probs,
            summarize_visible_strictly_pre_onset_starts,
        )
        from scripts.run_wave35_pinns_deocc_usable_scpa import run_shard, summarize_merged

        # Smoke test PINNS Wave 35A runner (1 seed, 2 epochs, 18 windows across 3 sites)
        n = 18
        gd = {
            "history": torch.randn(n, 5, 2, dtype=torch.float64) * 0.1,
            "truth": torch.randn(n, 30, 2, dtype=torch.float64) * 0.3,
            "bio_even": torch.randn(n, 5, 11),
            "pose_vec_world": torch.randn(n, 5, 2, 2, dtype=torch.float64),
            "signed_knee": torch.randn(n, 5, 1),
            "quality": torch.full((n, 4), 0.85),
            "m_pose": torch.ones(n),
            "edges": torch.randn(n, 12, 7) * 0.5,
            "is_car": torch.zeros(n, 12),
            "nbr_mask": torch.ones(n, 12),
            "obs_dt": torch.full((n, 4), 0.1, dtype=torch.float64),
            "fut_s": torch.arange(1, 31, dtype=torch.float64)[None].expand(n, -1) * 0.1,
            "y_act": torch.zeros(n, 5, dtype=torch.bool),
            "valid_act": torch.ones(n, 5, dtype=torch.bool),
            "bbox_h": torch.cat([torch.full((6, 5), 40.0), torch.full((12, 5), 75.0)], dim=0),
            "ank_conf": torch.full((n, 5), 0.75),
        }
        gd["edges"][:, :, 4] = gd["edges"][:, :, :2].norm(dim=-1)
        gd["y_act"][:2, 0] = True
        b_pinns = {
            "grp": np.array(["s1"] * 6 + ["s2"] * 6 + ["s3"] * 6),
            "unit": np.array([f"c{i // 2}" for i in range(n)]),
            "gd": gd,
            "kpts": torch.ones(n, 5, 17, 3) * 0.8,
            "bbox": torch.cat([torch.full((6, 5, 4), 40.0), torch.full((12, 5, 4), 75.0)], dim=0),
            "jac": torch.randn(n, 5, 2, 2, dtype=torch.float64) * 0.03,
            "hist": gd["history"].numpy(),
            "truth": gd["truth"].numpy(),
            "ya": gd["y_act"].numpy(),
            "va": gd["valid_act"].numpy(),
            "onset": np.full((n, 5), 4, dtype=np.int64),
            "strata": {"all_1482": np.ones(n, dtype=bool), "core_explicit_short_phys_lt0p5m": np.ones(n, dtype=bool)},
        }
        es = run_shard(b_pinns, [42], epochs=2, device=torch.device("cpu"))
        sm = summarize_merged(b_pinns, es)
        self.assertIn("ud_scpa_pose_minus_deocc_m2b", sm["strata"]["core_explicit_short_phys_lt0p5m"]["paired_ci"])

        # Smoke test JAAD Wave 35B OOF + Mondrian conformal + full 8-arm audit_per_event_timestamps_and_visible_alarms
        from scripts.run_wave25_jaad_reappearance_per_event_audit import audit_per_event_timestamps_and_visible_alarms
        from scripts.run_wave35_jaad_auto_occ_and_fpr import compute_occ24_mcnemar_summary
        m = 36
        sp = np.array(["train"] * 20 + ["val"] * 8 + ["test"] * 8)
        vid = np.array([f"v{i // 4}" for i in range(m)])
        kin = np.random.default_rng(3).normal(0, 0.2, (m, 5, 5)).astype(np.float32)
        kin[:, 1:, 4] = np.abs(kin[:, 1:, 4])
        p24 = np.random.default_rng(4).normal(0, 0.2, (m, 5, 24)).astype(np.float32)
        q6 = np.full((m, 6), 0.8, dtype=np.float32)
        veh = np.zeros((m, 3), dtype=np.float32)
        is_neg = np.array(([True] * 14 + [False] * 6) + ([True] * 6 + [False] * 2) + ([True] * 5 + [False] * 3))
        y = np.zeros((m, 3), dtype=np.float32); y[~is_neg, 0] = 1.0
        tau_s = np.where(is_neg, 0.0, -0.2)
        arm_names = [
            "Lead_M0_kin_only", "Lead_AutoPose_CovisSafe", "Lead_AutoPose_rtmpose17",
            "Lead_AutoPose_OccAware24", "Lead_M2_kin_veh", "Lead_AutoPose_veh",
            "Lead_AutoPose_OccAware24_veh", "Lead_HumanAttr_orient_gaze",
        ]
        arms = [(nm, p24, q6, True, False) for nm in arm_names]
        oof = fit_train_video_oof_probs(kin, arms, veh, y, tau_s, is_neg, vid, sp, [42], torch.device("cpu"), net_cls=JAADIntra5FSPRTPrecursorNet, n_folds=3, epochs=2)
        ev_cls = np.full(m, -1, dtype=np.int64)
        ev_cls[~is_neg] = np.arange((~is_neg).sum()) % 3
        sds = {
            "split": sp, "is_neg": is_neg, "tau_s": tau_s, "event_id": np.arange(m, dtype=np.int64),
            "event_cls": ev_cls, "is_deocc_strict_recovered": ~is_neg,
            "kin": kin, "dh_rate": np.zeros(m),
        }
        meta = {
            "vid": vid, "pid": np.array([f"p{i}" for i in range(m)]), "event_id": sds["event_id"],
            "event_cls": ev_cls, "t0_frame_30hz": np.full(m, 15, dtype=np.int64),
            "f_onset_30hz": np.full(m, 21, dtype=np.int64), "f_last_occ_30hz": np.full(m, 9, dtype=np.int64),
            "f_reappear_30hz": np.full(m, 12, dtype=np.int64), "occ_at_t0": np.full(m, "none"),
            "all_5f_none": np.ones(m, dtype=bool),
        }
        p_va = {nm: np.full((8, 3), 0.2) for nm in arm_names}
        p_te = {nm: np.full((8, 3), 0.3) for nm in arm_names}
        ev_a = audit_per_event_timestamps_and_visible_alarms(p_va, p_te, sds, meta)
        mc_a = compute_occ24_mcnemar_summary(ev_a)
        self.assertIn("occ24_vs_kin_iso", mc_a["Start"])
        cf = audit_mondrian_and_video_oof_conformal(oof, oof, p_va, p_te, sds)
        self.assertIn("video_oof_plus_val_mondrian_ego", cf)
        vis_s = summarize_visible_strictly_pre_onset_starts(ev_a)
        self.assertIn("Lead_AutoPose_OccAware24", vis_s)


if __name__ == "__main__":
    unittest.main()
