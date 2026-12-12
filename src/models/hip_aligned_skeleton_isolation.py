"""Strict hip-aligned skeleton isolation & 3-arm modality decomposition (`SkeletonOnly`, `TrajectoryOnly`, `SkeletonPlusTrajectory`).

Enforces zero past ground translation, zero image bounding-box translation drift, and zero perspective looming
across the 5 observation frames (`0.4 s` at `10 Hz`), while preserving coronal shoulder/pelvis rotation,
hip-centered trunk lean, and lower-limb swing kinematics in an exact O(2)-equivariant frame.
"""
from __future__ import annotations

import numpy as np
import torch

from scripts.ppt_mainline_o2_models import build_ground_pose_o2_inputs
from src.models.bioeq_neural import KP_CONF_MIN
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility


def zero_past_ground_translation(history: torch.Tensor) -> torch.Tensor:
    """Pin all 5 historical ground positions to the current t_0 origin `history[:, -1:]` (zero past displacement)."""
    if history.ndim != 3 or history.size(-1) != 2:
        raise ValueError(f"Expected (B, T, 2) history, got {tuple(history.shape)}")
    return history[:, -1:, :].expand_as(history).clone()


def align_coco17_hip_centered_zero_translation(
    kpts: torch.Tensor,
    bbox: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Align each frame's 17-joint skeleton at its hip center and freeze t_0 image anchor & scale across all 5 frames.

    Removes 100% of past pixel translation `(cx, cy)` and 5-frame perspective looming `Δbbox_h`, while keeping
    every frame's normalized joint geometry `(kp[t] - hip_mid[t]) / h[t]` (shoulder turn, trunk lean, leg swing) intact.
    """
    kp = kpts.double()
    bb = bbox.double()
    bsz, t_obs, _, _ = kp.shape
    f_ok = torch.isfinite(bb[..., 3]) & (bb[..., 3] > 1.0)
    good = torch.isfinite(kp).all(dim=-1) & (kp[..., 2] >= KP_CONF_MIN) & f_ok[..., None]

    hip_both = good[:, :, 11] & good[:, :, 12]
    sh_both = good[:, :, 5] & good[:, :, 6]
    vis_cnt = good.double().sum(dim=-1, keepdim=True).clamp_min(1.0)
    vis_mean = (torch.where(good[..., None], kp[..., :2], 0.0).sum(dim=2)) / vis_cnt
    hip_mid = torch.where(
        hip_both[..., None],
        0.5 * (kp[:, :, 11, :2] + kp[:, :, 12, :2]),
        torch.where(sh_both[..., None], 0.5 * (kp[:, :, 5, :2] + kp[:, :, 6, :2]), torch.where(good.any(dim=-1)[..., None], vis_mean, bb[:, :, :2])),
    )

    h_frame = torch.where(f_ok, bb[..., 3], 1.0).clamp_min(1.0)
    h_ref = torch.where(f_ok[:, -1:], h_frame[:, -1:], h_frame.amax(dim=1, keepdim=True)).clamp_min(1.0)
    w_frame = torch.where(f_ok, bb[..., 2], 1.0).clamp_min(1.0)
    w_ref = torch.where(f_ok[:, -1:], w_frame[:, -1:], w_frame.amax(dim=1, keepdim=True)).clamp_min(1.0)
    anchor_t0 = hip_mid[:, -1:, :]

    scale_to_ref = (h_ref / h_frame)[:, :, None, None]
    kp_rel = (kp[..., :2] - hip_mid[:, :, None, :]) * scale_to_ref
    kp_xy_aligned = torch.where(good[..., None], anchor_t0[:, :, None, :] + kp_rel, 0.0)
    kp_aligned = torch.cat((kp_xy_aligned, torch.where(good, kp[..., 2], 0.0).unsqueeze(-1)), dim=-1)

    ok_any = f_ok.any(dim=1, keepdim=True)
    bb_aligned = torch.stack(
        (
            anchor_t0[..., 0].expand(bsz, t_obs),
            anchor_t0[..., 1].expand(bsz, t_obs),
            torch.where(ok_any, w_ref.expand(bsz, t_obs), 0.0),
            torch.where(ok_any, h_ref.expand(bsz, t_obs), 0.0),
        ),
        dim=-1,
    )
    return kp_aligned.to(kpts.dtype), bb_aligned.to(bbox.dtype)


def align_blazepose33_hip_centered_zero_translation(joints_np: np.ndarray) -> np.ndarray:
    """Subtract frame-wise 3D hip midpoint `(L_hip[23] + R_hip[24]) / 2` from all 33 BlazePose 3D joints."""
    j = np.asarray(joints_np, dtype=np.float64).copy()
    fin = np.isfinite(j).all(axis=-1)
    hip_ok = fin[:, :, 23] & fin[:, :, 24]
    sh_ok = fin[:, :, 11] & fin[:, :, 12]
    vis_cnt = np.maximum(fin.sum(axis=-1, keepdims=True), 1.0)
    vis_mean = np.where(fin[..., None], j, 0.0).sum(axis=2) / vis_cnt
    hip_mid = np.where(
        hip_ok[..., None],
        0.5 * (j[:, :, 23] + j[:, :, 24]),
        np.where(sh_ok[..., None], 0.5 * (j[:, :, 11] + j[:, :, 12]), vis_mean),
    )
    out = j - hip_mid[:, :, None, :]
    out[~fin] = np.nan
    return out


def build_hip_aligned_pinns_pose_tensors(
    history: torch.Tensor,
    kpts: torch.Tensor,
    bbox: torch.Tensor,
    h_mats: torch.Tensor,
    y_sums: torch.Tensor,
) -> dict[str, object]:
    """Build hip-centered PINNS pose tensors with constant t_0 homography anchor and zero past translation."""
    h_zero = zero_past_ground_translation(history)
    kp_al, bb_al = align_coco17_hip_centered_zero_translation(kpts, bbox)

    # Pin ankle vertical reference in homography projection to constant t_0 foot pixel across all 5 frames
    kp_proj = kp_al.clone()
    f_ok_last = torch.isfinite(bb_al[:, -1:, 3]) & (bb_al[:, -1:, 3] > 1.0)
    ank_last = (kp_al[:, -1:, 15, 2] >= KP_CONF_MIN) & (kp_al[:, -1:, 16, 2] >= KP_CONF_MIN) & f_ok_last
    v_foot_ref = torch.where(
        ank_last,
        0.5 * (kp_al[:, -1:, 15, 1] + kp_al[:, -1:, 16, 1]),
        bb_al[:, -1:, 1] + 0.5 * bb_al[:, -1:, 3],
    )
    bb_proj = bb_al.clone()
    bb_proj[:, :, 1] = (v_foot_ref - 0.5 * bb_al[:, :, 3]).to(bb_proj.dtype)

    # Compute bio_even & signed_knee from exact hip-aligned skeleton; project shoulder/hip/lean at constant uv_foot_ref
    gp = build_ground_pose_o2_inputs(h_zero, kp_al.double(), bb_proj.double(), h_mats.double(), y_sums.double())
    # Recomputepose_vec_world using constant v_foot_ref even when frame ankles vary
    kp_foot_pin = kp_al.double().clone()
    kp_foot_pin[:, :, 15, 1] = v_foot_ref.double().expand_as(kp_foot_pin[:, :, 15, 1])
    kp_foot_pin[:, :, 16, 1] = v_foot_ref.double().expand_as(kp_foot_pin[:, :, 16, 1])
    gp_const_anchor = build_ground_pose_o2_inputs(h_zero, kp_foot_pin, bb_proj.double(), h_mats.double(), y_sums.double())

    c_tj = kp_al[..., 2].float().clamp(0.0, 1.0)
    f_m = (bb_al[..., 3].float() > 1.0).float()
    m_tj = ((c_tj >= float(KP_CONF_MIN)).float()) * f_m[..., None]
    q1 = m_tj.mean(dim=(1, 2))
    q2 = (m_tj * c_tj).sum(dim=(1, 2)) / (m_tj.sum(dim=(1, 2)) + 1e-6)
    q3 = (bb_al[:, -1, 3].float() / 864.0).clamp(0.0, 1.0)
    q4 = f_m.mean(dim=1)
    q_vec = torch.stack((q1, q2, q3, q4), dim=-1).clamp(0.0, 1.0).float()
    sc = compute_split_anatomical_covisibility(
        kp_al.float(), bb_al.float(), gp["bio_even"], gp_const_anchor["pose_vec_world"], gp["signed_knee"], q_vec
    )
    return {
        "history_zero": h_zero,
        "kpts_aligned": kp_al.float(),
        "bbox_aligned": bb_al.float(),
        "bio_even": gp["bio_even"],
        "pose_vec_world": gp_const_anchor["pose_vec_world"],
        "signed_knee": gp["signed_knee"],
        "quality": q_vec,
        "m_pose": gp["m_pose"],
        "split_covis": sc,
        "bbox_h": bb_al[:, :, 3].float(),
        "ank_conf": (0.5 * (kp_al[:, :, 15, 2] + kp_al[:, :, 16, 2])).clamp(0.0, 1.0).float(),
    }


def build_hip_aligned_jrdb_pose_tensors(
    history: torch.Tensor,
    joints_np: np.ndarray,
) -> dict[str, object]:
    """Build hip-centered JRDB 3D BlazePose O(2) pose tensors with zero past ground translation."""
    from scripts.run_jrdb_rc1_pose_quality_and_initiation_5seed import build_jrdb_3d_pose_o2_features

    h_zero = zero_past_ground_translation(history)
    j_al = align_blazepose33_hip_centered_zero_translation(joints_np)
    pf = build_jrdb_3d_pose_o2_features(j_al)
    sc = compute_split_anatomical_covisibility(
        None, None, pf["bio_even"], pf["pose_vec_world"], pf["signed_knee"], pf["quality"]
    )
    return {
        "history_zero": h_zero,
        "joints_aligned": j_al,
        "bio_even": pf["bio_even"],
        "pose_vec_world": pf["pose_vec_world"],
        "signed_knee": pf["signed_knee"],
        "quality": pf["quality"],
        "m_pose": pf["m_pose"],
        "split_covis": sc,
    }


def make_zero_neighbor_bundle(gd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return shallow copy of `gd` with all surrounding pedestrian & vehicle neighbor tensors zeroed out."""
    out = dict(gd)
    out["edges"] = torch.zeros_like(gd["edges"])
    out["is_car"] = torch.zeros_like(gd["is_car"])
    out["nbr_mask"] = torch.zeros_like(gd["nbr_mask"])
    return out
