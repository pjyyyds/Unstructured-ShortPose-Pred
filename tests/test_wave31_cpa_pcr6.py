"""Unit tests for Wave 31 Exact O(2)-Invariant CPA-Tube Passivity-Ray Model (CPAR6)."""
from __future__ import annotations

import math
import unittest

import torch

from src.models.cpa_tube_pcr6 import O2CPATubePassivityRay6SlotNet, compute_o2_cpa_tube_gate
from src.models.passivity_ray_pcr6 import O2PassivityRay6SlotNet


class TestWave31CPATubePCR6(unittest.TestCase):
    def test_exact_param_parity_and_parallel_lane_suppression(self) -> None:
        pcr6 = O2PassivityRay6SlotNet(True, True, True)
        cpar6 = O2CPATubePassivityRay6SlotNet(True, True, True)
        self.assertEqual(sum(p.numel() for p in pcr6.parameters()), 24299)
        self.assertEqual(sum(p.numel() for p in cpar6.parameters()), 24299)

        # Case 1: Vehicle passing harmlessly in adjacent lane (dp=(-3, 3.2), dv=(8, 0) -> d_CPA=3.2m, v_rad=+4.37m/s)
        edges = torch.zeros((2, 12, 8), dtype=torch.float32)
        is_car = torch.zeros((2, 12), dtype=torch.float32)
        nbr_m = torch.zeros((2, 12), dtype=torch.float32)
        edges[0, 0, :7] = torch.tensor([-3.0, 3.2, 8.0, 0.0, math.hypot(3.0, 3.2), 24.0 / math.hypot(3.0, 3.2), 1.0])
        is_car[0, 0] = 1.0
        nbr_m[0, 0] = 1.0
        # Case 2: True intersecting vehicle conflict (dp=(-4.0, 0.4), dv=(3.5, 0.0) -> d_CPA=0.4m, t_CPA=1.14s)
        d2 = math.hypot(4.0, 0.4)
        edges[1, 0, :7] = torch.tensor([-4.0, 0.4, 3.5, 0.0, d2, 14.0 / d2, 1.0])
        is_car[1, 0] = 1.0
        nbr_m[1, 0] = 1.0

        w_act, _ = compute_o2_cpa_tube_gate(edges, is_car, nbr_m, torch.tensor([0.15, 0.15]))
        self.assertLess(float(w_act[0].item()), 0.02)
        self.assertGreater(float(w_act[1].item()), 0.50)

    def test_o2_equivariance_and_zero_pose_invariance(self) -> None:
        torch.manual_seed(31)
        net = O2CPATubePassivityRay6SlotNet(True, True, True).eval()
        for p in net.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, std=0.08)
        h = torch.randn(3, 5, 2, dtype=torch.float64)
        h = h - h[:, -1:]
        be = torch.randn(3, 5, 11)
        pvw = torch.randn(3, 5, 2, 2, dtype=torch.float64) * 0.25
        sk = torch.randn(3, 5, 1) * 0.2
        qv = torch.rand(3, 4) * 0.5 + 0.4
        mp = torch.tensor([1.0, 0.0, 1.0])
        jac = torch.randn(3, 5, 2, 2, dtype=torch.float64) * 0.04
        ed = torch.randn(3, 12, 8)
        ed[:, :, 4] = torch.linalg.vector_norm(ed[:, :, 0:2], dim=-1) + 0.5
        ed[:, :, 5] = -(ed[:, :, 0] * ed[:, :, 2] + ed[:, :, 1] * ed[:, :, 3]) / ed[:, :, 4]
        ed[:, :, 6] = 1.0
        ic = (torch.rand(3, 12) > 0.5).float()
        nm = (torch.rand(3, 12) > 0.3).float()

        with torch.inference_mode():
            base = net(h, be, pvw, sk, qv, mp, None, jac, None, None, ed, ic, nm)["paths"]
            sw = net(h, be * 3.0 + 1.0, pvw * -2.0, sk * 4.0, qv, torch.zeros_like(mp), None, jac, None, None, ed, ic, nm)["paths"]
            z0 = net(h, torch.zeros_like(be), torch.zeros_like(pvw), torch.zeros_like(sk), torch.zeros_like(qv), torch.zeros_like(mp), None, jac, None, None, ed, ic, nm)["paths"]
            self.assertEqual(float((sw - z0).abs().max().item()), 0.0)

            for ang in (0.7, -1.9):
                c, s = math.cos(ang), math.sin(ang)
                for mir in (1.0, -1.0):
                    q = torch.tensor([[c, -s], [mir * s, mir * c]], dtype=torch.float64)
                    ed_q = ed.clone()
                    ed_q[:, :, 0:2] = (ed[:, :, 0:2].double() @ q.T).float()
                    ed_q[:, :, 2:4] = (ed[:, :, 2:4].double() @ q.T).float()
                    sk_q = sk * mir
                    pr = net(h @ q.T, be, torch.einsum("btvk,wk->btvw", pvw, q), sk_q, qv, mp, None, torch.einsum("btuk,wk->btuw", jac, q), None, None, ed_q, ic, nm)["paths"]
                    rot_base = torch.einsum("bktj,wj->bktw", base, q)
                    if mir < 0:
                        rot_base = rot_base[:, [0, 1, 2, 4, 3, 5]]
                    self.assertLess(float((pr - rot_base).abs().max().item()), 1e-5)


if __name__ == "__main__":
    unittest.main()
