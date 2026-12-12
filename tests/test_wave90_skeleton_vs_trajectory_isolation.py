"""Unit tests for Wave 90 3-arm hip-aligned skeleton vs. trajectory isolation."""
from __future__ import annotations

import numpy as np
import torch

from src.models.emergence_kalman_residual_6slot import O2EmergenceKalmanRes6SlotNet
from src.models.hip_aligned_skeleton_isolation import (
    build_hip_aligned_jrdb_pose_tensors,
    build_hip_aligned_pinns_pose_tensors,
    make_zero_neighbor_bundle,
    zero_past_ground_translation,
)
from src.models.rimm_ah_scpa import O2RIMMAdaptiveHorizonSCPA6SlotNet, rimm_ah_scpa_loss


def _synthetic_pinns_batch(bsz: int = 6) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(90)
    hist = torch.from_numpy(np.cumsum(rng.normal(0.08, 0.04, size=(bsz, 5, 2)), axis=1))
    h_ref = rng.uniform(75.0, 140.0, size=(bsz, 1))
    looming = np.linspace(0.84, 1.00, 5)[None, :]
    bh = h_ref * looming
    bw = 0.42 * bh
    cx = 420.0 + np.cumsum(rng.normal(6.0, 2.0, size=(bsz, 5)), axis=1)
    cy = 360.0 + np.cumsum(rng.normal(3.0, 1.5, size=(bsz, 5)), axis=1)
    bbox = torch.from_numpy(np.stack((cx, cy, bw, bh), axis=-1))

    # Normalized hip-centered skeleton shape in [-0.45, 0.45] * bh
    rel = rng.normal(0.0, 0.14, size=(bsz, 5, 17, 2))
    rel[:, :, 11, :] = [-0.09, 0.0]
    rel[:, :, 12, :] = [0.09, 0.0]
    rel[:, :, 5, :] = [-0.14, -0.32]
    rel[:, :, 6, :] = [0.14, -0.32]
    rel[:, :, 15, :] = [-0.10, 0.44]
    rel[:, :, 16, :] = [0.10, 0.44]
    hip_uv = np.stack((cx, cy + 0.04 * bh), axis=-1)
    kp_uv = hip_uv[:, :, None, :] + rel * bh[:, :, None, None]
    conf = np.full((bsz, 5, 17, 1), 0.88, dtype=np.float64)
    kpts = torch.from_numpy(np.concatenate((kp_uv, conf), axis=-1))

    h_mat = torch.eye(3, dtype=torch.float64)[None].repeat(bsz, 1, 1)
    h_mat[:, 0, 0] = 0.015
    h_mat[:, 1, 1] = 0.015
    y_sum = torch.full((bsz,), 10.0, dtype=torch.float64)
    return hist, kpts, bbox, h_mat, y_sum


def test_pinns_hip_alignment_zero_past_translation_and_looming_leakage() -> None:
    hist, kpts, bbox, h_mat, y_sum = _synthetic_pinns_batch(6)
    p1 = build_hip_aligned_pinns_pose_tensors(hist, kpts, bbox, h_mat, y_sum)

    # Perturb frames t=0..3 arbitrarily in ground position, image (cx, cy), and perspective looming scale!
    hist2 = hist.clone()
    hist2[:, :4, 0] -= torch.tensor([2.8, 2.1, 1.4, 0.7])[None, :]
    hist2[:, :4, 1] += torch.tensor([1.6, 1.2, 0.8, 0.4])[None, :]

    scale_perturb = torch.tensor([0.68, 0.77, 0.89, 1.19, 1.00], dtype=torch.float64)[None, :]
    shift_uv = torch.tensor([[-190.0, 110.0], [-140.0, 80.0], [-95.0, 45.0], [-40.0, 20.0], [0.0, 0.0]], dtype=torch.float64)[None]
    hip_orig = 0.5 * (kpts[:, :, 11, :2] + kpts[:, :, 12, :2])
    rel_norm = (kpts[..., :2] - hip_orig[:, :, None, :]) / bbox[:, :, 3:4, None]
    bh2 = bbox[:, :, 3] * scale_perturb
    bw2 = bbox[:, :, 2] * scale_perturb
    hip_new = hip_orig + shift_uv
    kp2_uv = hip_new[:, :, None, :] + rel_norm * bh2[:, :, None, None]
    kpts2 = torch.cat((kp2_uv, kpts[..., 2:3]), dim=-1)
    bbox2 = torch.stack((hip_new[..., 0], hip_new[..., 1] - 0.04 * bh2, bw2, bh2), dim=-1)

    p2 = build_hip_aligned_pinns_pose_tensors(hist2, kpts2, bbox2, h_mat, y_sum)
    for k in ("history_zero", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "bbox_h"):
        assert torch.allclose(p1[k], p2[k], atol=1e-11), f"Leakage in {k}: max diff {(p1[k]-p2[k]).abs().max()}"


def test_jrdb_hip_alignment_and_exact_3arm_o2_equivariance_and_gradients() -> None:
    rng = np.random.default_rng(91)
    bsz = 5
    hist = torch.from_numpy(np.cumsum(rng.normal(0.06, 0.03, size=(bsz, 5, 2)), axis=1))
    joints = rng.normal(0.0, 0.25, size=(bsz, 5, 33, 3))
    joints[:, :, 23, :] = [-0.08, 0.12, 0.90]
    joints[:, :, 24, :] = [0.08, -0.12, 0.90]
    joints[:, :, 11, :] = [-0.15, 0.18, 1.42]
    joints[:, :, 12, :] = [0.15, -0.18, 1.42]

    j1 = build_hip_aligned_jrdb_pose_tensors(hist, joints)
    drift_3d = rng.normal(3.0, 1.5, size=(bsz, 5, 1, 3))
    hist_drift = hist.clone()
    hist_drift[:, :4, :] += torch.from_numpy(rng.normal(1.5, 0.8, size=(bsz, 4, 2)))
    j2 = build_hip_aligned_jrdb_pose_tensors(hist_drift, joints + drift_3d)
    for k in ("history_zero", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose"):
        assert torch.allclose(j1[k], j2[k], atol=1e-12)

    # Identical parameter count across all 3 arms on O2RIMMAdaptiveHorizonSCPA6SlotNet & O2EmergenceKalmanRes6SlotNet
    m_skel = O2RIMMAdaptiveHorizonSCPA6SlotNet(use_pose=True, use_interaction=False, use_ray_aniso_gain=False, use_aid_pose=False, use_usable_shutoff=False, skeleton_only_reach=True, ramp_power=1.0)
    m_traj = O2RIMMAdaptiveHorizonSCPA6SlotNet(use_pose=False, use_interaction=False, use_ray_aniso_gain=False)
    m_both = O2RIMMAdaptiveHorizonSCPA6SlotNet(use_pose=True, use_interaction=False, use_ray_aniso_gain=False)
    n_p = sum(p.numel() for p in m_skel.parameters())
    assert n_p == sum(p.numel() for p in m_traj.parameters()) == sum(p.numel() for p in m_both.parameters())

    e_skel = O2EmergenceKalmanRes6SlotNet(use_pose=True, use_interaction=False, skeleton_only_reach=True)
    e_traj = O2EmergenceKalmanRes6SlotNet(use_pose=False, use_interaction=False, skeleton_only_reach=False)
    assert sum(p.numel() for p in e_skel.parameters()) == sum(p.numel() for p in e_traj.parameters())

    # Verify non-zero training gradient & non-zero displacement in Arm 1 when history == 0
    truth = hist[:, -1:, :] + torch.linspace(0.1, 3.0, 30, dtype=torch.float64)[None, :, None] * torch.tensor([0.85, 0.25], dtype=torch.float64)
    opt = torch.optim.AdamW(m_skel.parameters(), lr=5e-3)
    for _ in range(4):
        opt.zero_grad()
        out = m_skel(j1["history_zero"], j1["bio_even"], j1["pose_vec_world"], j1["signed_knee"], j1["quality"], j1["m_pose"], j1["split_covis"])
        loss = rimm_ah_scpa_loss(out, truth, j1["history_zero"], torch.ones(bsz), torch.zeros((bsz, 5), dtype=torch.bool), torch.ones((bsz, 5), dtype=torch.bool), torch.ones(5))
        assert loss is not None
        loss.backward()
        opt.step()

    m_skel.eval()
    with torch.inference_mode():
        pred0 = m_skel(j1["history_zero"], j1["bio_even"], j1["pose_vec_world"], j1["signed_knee"], j1["quality"], j1["m_pose"], j1["split_covis"])["paths"][:, 0]
        rel0 = pred0 - j1["history_zero"][:, -1:, :]
        assert float(rel0.abs().max()) > 0.05, "Skeleton-only Slot-0 must move away from origin after gradient steps"

        # 5-transform O(2) equivariance on Arm 1 (0, 90, 180, -90 deg + reflection with anatomical odd-sign flip)
        mats = [
            (torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float64), 1.0),
            (torch.tensor([[0.0, -1.0], [1.0, 0.0]], dtype=torch.float64), 1.0),
            (torch.tensor([[-1.0, 0.0], [0.0, -1.0]], dtype=torch.float64), 1.0),
            (torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64), 1.0),
            (torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.float64), -1.0),
        ]
        for g_mat, sgn in mats:
            hz_g = j1["history_zero"] @ g_mat.T
            pvw_g = j1["pose_vec_world"] @ g_mat.T
            sk_g = j1["signed_knee"] * float(sgn)
            sc_g = dict(j1["split_covis"])
            sc_g["d_fc"] = sc_g["d_fc"] @ g_mat.T
            sc_g["d_fl"] = sc_g["d_fl"] @ g_mat.T
            sc_g["d_knee"] = sc_g["d_knee"] * float(sgn)
            pred_g = m_skel(hz_g, j1["bio_even"], pvw_g, sk_g, j1["quality"], j1["m_pose"], sc_g)["paths"][:, 0]
            assert torch.allclose(pred_g, pred0 @ g_mat.T, atol=1e-6)


def test_verified_wave90_json_invariants() -> None:
    import json
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    d = json.loads((repo / "results/wave90_skeleton_vs_trajectory_3arm_20seed_verified.json").read_text(encoding="utf-8"))
    assert d["protocol"]["neighbors_enabled"] is False
    assert d["protocol"]["n_seeds"] == 20
    assert d["pinns_diagnostics"]["n_parameters_per_arm"] == 25337

    p20 = d["pinns_loso_20seed"]
    assert p20["explicit_118"]["n_windows"] == 118
    assert p20["core_74"]["n_windows"] == 74
    for gk in ("explicit_118", "core_74", "all_1482"):
        m = p20[gk]["models"]
        # Hip-aligned skeleton alone beats Stationary_Origin (proving genuine directional/gait signal)
        assert m["Arm1_SkeletonOnly_HipAligned"]["group_equal"]["ade_m"] < m["Stationary_Origin"]["group_equal"]["ade_m"] - 0.10
        # Trajectory adds > 50 cm over SkeletonOnly
        assert m["Arm3_SkeletonPlusTrajectory"]["group_equal"]["ade_m"] < m["Arm1_SkeletonOnly_HipAligned"]["group_equal"]["ade_m"] - 0.50
        # Hip-aligned vs raw pose in Arm 3 agree within 1 mm
        assert abs(m["Arm3_SkeletonPlusTrajectory"]["group_equal"]["ade_m"] - m["Arm3b_RawSkeletonPlusTrajectory"]["group_equal"]["ade_m"]) < 0.001

    j20 = d["jrdb_holdout_20seed"]
    assert j20["lowdisp_76"]["n_windows"] == 76
    assert j20["turn_47"]["n_windows"] == 47
    assert j20["turn_47"]["paired_ci95"]["Arm3_minus_Arm2_SkeletonMarginal"]["scene_equal"]["ci95"]["ade_m"][1] < 0.0


import unittest


class TestWave90SkeletonVsTrajectoryIsolation(unittest.TestCase):
    def test_pinns_hip_alignment_zero_leakage(self) -> None:
        test_pinns_hip_alignment_zero_past_translation_and_looming_leakage()

    def test_jrdb_hip_alignment_o2_and_gradients(self) -> None:
        test_jrdb_hip_alignment_and_exact_3arm_o2_equivariance_and_gradients()

    def test_wave90_verified_json(self) -> None:
        test_verified_wave90_json_invariants()


if __name__ == "__main__":
    unittest.main()
