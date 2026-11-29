"""Unit tests for Wave 32 AID-VCCPA O(2)-equivariant model, deadzone pose, & vehicle-corridor CPA gate."""
from __future__ import annotations

import math
import unittest

import torch

from src.models.aid_vccpa_pcr6 import (
    O2AIDPoseVehicleCPAPassivityRay6SlotNet,
    compute_aid_pose_precursor,
    compute_vehicle_corridor_cpa_gate,
)
from src.models.passivity_ray_pcr6 import O2PassivityRay6SlotNet


class TestWave32AIDVCCPA(unittest.TestCase):
    def test_param_count_and_o2_equivariance_and_zero_pose_swing(self) -> None:
        torch.manual_seed(3201)
        m_aid = O2AIDPoseVehicleCPAPassivityRay6SlotNet().eval()
        m_pcr = O2PassivityRay6SlotNet().eval()
        self.assertEqual(sum(p.numel() for p in m_aid.parameters()), sum(p.numel() for p in m_pcr.parameters()))
        for p in m_aid.parameters():
            p.data.normal_(0.0, 0.08)

        b, t = 4, 5
        hist = torch.randn(b, t, 2, dtype=torch.float64)
        hist[:, -1] = hist[:, 0] + torch.tensor([0.35, 0.12], dtype=torch.float64)
        bio = torch.randn(b, t, 11)
        pvw = torch.randn(b, t, 2, 2) * 0.35
        sk = torch.randn(b, t, 1) * 0.25
        qv = torch.rand(b, 4).clamp(0.4, 0.95)
        mp = torch.ones(b)
        jac = torch.randn(b, t, 2, 2, dtype=torch.float64) * 0.02
        edges = torch.zeros(b, 12, 8)
        edges[:, :3, 0:4] = torch.randn(b, 3, 4) * 1.5
        edges[:, :3, 4] = torch.linalg.vector_norm(edges[:, :3, 0:2], dim=-1)
        edges[:, :3, 5] = 0.8
        edges[:, :3, 6] = 1.0
        is_car = torch.zeros(b, 12); is_car[:, 0] = 1.0
        nbr_mask = torch.zeros(b, 12); nbr_mask[:, :3] = 1.0

        out0 = m_aid(hist, bio, pvw, sk, qv, mp, jac_uv_world=jac, edges=edges, is_car=is_car, nbr_mask=nbr_mask)
        ang = 1.13
        rot = torch.tensor([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]], dtype=torch.float64)
        refl = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.float64)
        for op, is_ref in ((rot, False), (refl, True)):
            op_f = op.float()
            e_op = edges.clone()
            e_op[:, :, 0:2] = e_op[:, :, 0:2] @ op_f.T
            e_op[:, :, 2:4] = e_op[:, :, 2:4] @ op_f.T
            sk_op = -sk if is_ref else sk
            jac_op = torch.einsum("ij,btkj->btki", op, jac)
            out1 = m_aid(hist @ op.T, bio, pvw @ op_f.T, sk_op, qv, mp, jac_uv_world=jac_op, edges=e_op, is_car=is_car, nbr_mask=nbr_mask)
            p_exp = out0["paths"] @ op.T
            if is_ref:
                p_exp = p_exp[:, [0, 1, 2, 4, 3, 5]]
            self.assertLess(float((out1["paths"] - p_exp).abs().max().item()), 1e-6)

        mp_zero = torch.zeros(b)
        z1 = m_aid(hist, bio, pvw, sk, qv, mp_zero, jac_uv_world=jac, edges=edges, is_car=is_car, nbr_mask=nbr_mask)["paths"]
        z2 = m_aid(hist, torch.randn_like(bio) * 9.0, torch.randn_like(pvw) * 9.0, -sk * 5.0, qv, mp_zero, jac_uv_world=jac, edges=edges, is_car=is_car, nbr_mask=nbr_mask)["paths"]
        self.assertEqual(float((z1 - z2).abs().max().item()), 0.0)

    def test_deadzone_and_vehicle_corridor_physics(self) -> None:
        # 10 deg static yaw bias with zero 5-frame rotation -> zero odd steer!
        th = math.radians(10.0)
        pv_static = torch.zeros(2, 5, 2, 2)
        pv_static[0, :, 0] = torch.tensor([math.cos(th), math.sin(th)])
        pv_static[1, 0, 0] = torch.tensor([1.0, 0.0])
        pv_static[1, -1, 0] = torch.tensor([math.cos(0.45), math.sin(0.45)])
        fc_odd, a_pose = compute_aid_pose_precursor(pv_static, torch.zeros(2, 2), torch.zeros(2), torch.ones(2))
        self.assertAlmostEqual(float(fc_odd[0].item()), 0.0, places=7)
        self.assertLess(float(a_pose[0].item()), 0.15)
        self.assertGreater(float(fc_odd[1].item()), 0.25)
        self.assertGreater(float(a_pose[1].item()), 0.85)

        edges = torch.zeros(3, 12, 8)
        nbr_m = torch.zeros(3, 12); nbr_m[:, 0] = 1.0
        is_car = torch.tensor([[1.0] + [0.0] * 11, [1.0] + [0.0] * 11, [0.0] * 12])
        # Case 0: parallel-lane car (x=2.0, y=3.5, vx=-2.5, vy=0 -> d_cpa=3.5m!)
        edges[0, 0, :6] = torch.tensor([2.0, 3.5, -2.5, 0.0, math.hypot(2.0, 3.5), 1.24])
        # Case 1: intersecting car (x=3.5, y=0.2, vx=-2.5, vy=0 -> d_cpa=0.2m!)
        edges[1, 0, :6] = torch.tensor([3.5, 0.2, -2.5, 0.0, math.hypot(3.5, 0.2), 2.49])
        # Case 2: pedestrian crowd at y=2.2m (holonomic social envelope preserved!)
        edges[2, 0, :6] = torch.tensor([2.0, 2.2, -1.2, 0.0, math.hypot(2.0, 2.2), 0.80])
        w_act, _, _ = compute_vehicle_corridor_cpa_gate(edges, is_car, nbr_m, torch.tensor([0.2, 0.2, 0.2]))
        self.assertLess(float(w_act[0].item()), 0.03)
        self.assertGreater(float(w_act[1].item()), 0.35)
        self.assertGreater(float(w_act[2].item()), 0.45)

    def test_jrdb_2frame_and_jaad_passivity_aid_net(self) -> None:
        from scripts.run_wave32_jaad_passivity_aid_and_dut import JAADPassivityAIDScaleRayNet

        # 1. JRDB 2-frame (dt=0.4, 7 future steps) shape & finite check
        net2 = O2AIDPoseVehicleCPAPassivityRay6SlotNet(True, True, False, True).eval()
        h2 = torch.zeros(3, 2, 2, dtype=torch.float64); h2[:, 1, 0] = 0.25
        out2 = net2(
            h2, torch.randn(3, 2, 11), torch.randn(3, 2, 2, 2) * 0.2, torch.randn(3, 2, 1),
            torch.ones(3, 4) * 0.8, torch.ones(3), obs_dt=torch.full((3, 1), 0.4, dtype=torch.float64),
            fut_times_s=torch.arange(1, 8, dtype=torch.float64)[None].expand(3, -1) * 0.4,
        )
        self.assertEqual(tuple(out2["paths"].shape), (3, 6, 7, 2))
        self.assertTrue(torch.isfinite(out2["paths"]).all())

        # 2. JAADPassivityAIDScaleRayNet exact motionless zero-drift passivity check
        rcfg = {"sigma_u_px": 0.0, "sigma_v_px": 0.0, "kappa_dh": 0.0, "sigma_iso_m": 0.0, "q_acc": 1.5, "tau_eb": 0.0, "anchor_p_blend": 0.0, "d_ref": 0.25}
        jnet = JAADPassivityAIDScaleRayNet(20, 4, True, True, rcfg, use_passivity=True, use_aid_pose=True).eval()
        for p in jnet.parameters():
            p.data.normal_(0.0, 0.25)
        h_still = torch.zeros(2, 5, 2, dtype=torch.float64)
        oj = jnet(h_still, torch.randn(2, 5, 20), torch.ones(2, 4), torch.randn(2, 5, 3), torch.eye(2, dtype=torch.float64)[None, None].expand(2, 5, 2, 2) * 0.02, torch.full((2, 5), 100.0, dtype=torch.float64), torch.ones(2, 5, dtype=torch.float64))
        self.assertEqual(tuple(oj["paths"].shape), (2, 4, 20, 2))
        self.assertEqual(float(oj["paths"][:, 0].abs().max().item()), 0.0)

        # 3. Verify 3D (seeds, N, 2) tubes_d contract with _eval_zero_retrain_conformal
        import numpy as np
        from scripts.run_wave19_dut_imptc_conflict_and_conformal_5seed import _eval_zero_retrain_conformal

        rng = np.random.default_rng(32)
        tubes_3d = {"AID_VCCPA_M2b_ZeroShot": rng.uniform(0.1, 0.8, size=(2, 40, 2))}
        cv_t = rng.uniform(0.1, 0.9, size=(40,))
        grp = np.array(["c0"] * 20 + ["c1"] * 20)
        cf = _eval_zero_retrain_conformal(tubes_3d, cv_t, grp)
        self.assertIn("AID_VCCPA_M2b_ZeroShot", cf["cross_group_ordered_pairs_no_retrain"])

        # 4. Verify Wave 33 mechanistic gate diagnostics helper on synthetic cohort
        from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
        from scripts.run_wave33_pinns_aid_vccpa_diagnostics_and_conformal import compute_mechanistic_gate_diagnostics

        n_s = 12
        gd_s = {
            "history": torch.randn(n_s, 5, 2, dtype=torch.float64),
            "bio_even": torch.randn(n_s, 5, 11),
            "pose_vec_world": torch.randn(n_s, 5, 2, 2, dtype=torch.float64) * 0.2,
            "signed_knee": torch.randn(n_s, 5, 1) * 0.1,
            "quality": torch.ones(n_s, 4) * 0.8,
            "m_pose": torch.ones(n_s),
            "edges": torch.randn(n_s, 12, 8).abs(),
            "is_car": (torch.rand(n_s, 12) > 0.5).float(),
            "nbr_mask": torch.ones(n_s, 12),
        }
        sc_s = compute_split_anatomical_covisibility(None, None, gd_s["bio_even"], gd_s["pose_vec_world"], gd_s["signed_knee"], gd_s["quality"])
        g_s = np.array(["america_crossroad"] * 6 + ["japan_crossroad"] * 5 + ["thailand_street"])
        st_s = {
            "explicit_phys_emergence_118": np.ones(n_s, dtype=bool),
            "explicit_phys_emergence_active_maneuvers": np.array([True] * 6 + [False] * 6),
            "core_explicit_short_phys_lt0p5m": np.ones(n_s, dtype=bool),
        }
        dg = compute_mechanistic_gate_diagnostics(gd_s, sc_s, np.zeros((n_s, 30, 2)), rng.normal(size=(n_s, 30, 2)), g_s, st_s)
        self.assertIn("core74_conflict_gates_by_site", dg)

        # 5. Verify Wave 34 Social+Vehicle CPA Corridor (O2AIDSocialCPAPassivityRay6SlotNet)
        from src.models.aid_vccpa_pcr6 import O2AIDSocialCPAPassivityRay6SlotNet, compute_social_corridor_cpa_gate
        import scripts.run_wave34_pinns_aid_scpa_fast  # noqa: F401

        scpa = O2AIDSocialCPAPassivityRay6SlotNet().eval()
        self.assertEqual(sum(p.numel() for p in scpa.parameters()), 24299)
        ed2 = torch.zeros(2, 12, 8)
        nm2 = torch.zeros(2, 12); nm2[:, 0] = 1.0
        ic2 = torch.zeros(2, 12)  # both are pedestrians (is_car == 0)!
        # Ped 0: passing harmlessly on adjacent sidewalk at y=3.23m -> suppressed!
        ed2[0, 0, :6] = torch.tensor([2.0, 3.23, -1.5, 0.0, math.hypot(2.0, 3.23), 0.79])
        # Ped 1: genuine social crowd crossing at y=1.35m -> preserved!
        ed2[1, 0, :6] = torch.tensor([2.0, 1.35, -1.5, 0.0, math.hypot(2.0, 1.35), 1.24])
        w_scpa, _, _ = compute_social_corridor_cpa_gate(ed2, ic2, nm2, torch.tensor([0.25, 0.25]))
        self.assertLess(float(w_scpa[0].item()), 0.03)
        self.assertGreater(float(w_scpa[1].item()), 0.25)


if __name__ == "__main__":
    unittest.main()
