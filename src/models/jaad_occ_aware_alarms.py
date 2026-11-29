"""Wave 35B: Pure-Camera Occlusion Geometry, Single-Leg Pendular Precursors, & Mondrian Video-OOF NP Conformal for JAAD."""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.emergence_kalman_residual_6slot import compute_coherence_kalman_velocity


def kpts5_to_occ_aware_full17_autopose(
    k5: np.ndarray,
    boxes5: np.ndarray,
    h_ref: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract [5, 24] single-leg & pendular pose features + [6] quality + [8] pure-camera occlusion geometry (zero GT occ!).

    boxes5 has columns [fcx, fby, w, h] in raw image pixels for the 5 observed frames.
    """
    u = k5[:, :, 0].astype(np.float64)
    v = k5[:, :, 1].astype(np.float64)
    c = np.clip(k5[:, :, 2].astype(np.float64), 0.0, 1.0)
    fby = boxes5[:, 1].astype(np.float64)
    bw = np.maximum(boxes5[:, 2].astype(np.float64), 4.0)
    bh = np.maximum(boxes5[:, 3].astype(np.float64), 12.0)
    inv_h = 1.0 / max(float(h_ref), 25.0)

    m_no = c[:, 0] >= 0.25
    m_head = m_no & ((c[:, 1:5] >= 0.20).any(axis=1))
    m_sh = (c[:, 5] >= 0.25) & (c[:, 6] >= 0.25)
    m_tor = m_sh & (c[:, 11] >= 0.25) & (c[:, 12] >= 0.25)
    m_wr = (c[:, 9] >= 0.22) & (c[:, 10] >= 0.22)
    m_el = m_sh & (c[:, 7] >= 0.22) & (c[:, 8] >= 0.22)
    m_leg_l = (c[:, 13] >= 0.22) & (c[:, 15] >= 0.22)
    m_leg_r = (c[:, 14] >= 0.22) & (c[:, 16] >= 0.22)
    m_any_leg = m_leg_l | m_leg_r
    m_low = (c[:, 13] >= 0.25) & (c[:, 14] >= 0.25) & (c[:, 15] >= 0.25) & (c[:, 16] >= 0.25)

    sh_mx, sh_my = 0.5 * (u[:, 5] + u[:, 6]), 0.5 * (v[:, 5] + v[:, 6])
    hp_mx, hp_my = 0.5 * (u[:, 11] + u[:, 12]), 0.5 * (v[:, 11] + v[:, 12])
    c_face = c[:, 0] + 0.5 * (c[:, 1] + c[:, 2])
    c_ears = 0.5 * (c[:, 3] + c[:, 4])
    face_front = (c_face / (0.25 + c_face + c_ears)) * m_no
    eye_span = np.abs(u[:, 1] - u[:, 2]) * inv_h * ((c[:, 1] >= 0.22) & (c[:, 2] >= 0.22))
    ear_mid = (c[:, 3] * u[:, 3] + c[:, 4] * u[:, 4]) / np.maximum(c[:, 3] + c[:, 4], 1e-4)
    head_yaw = np.clip((u[:, 0] - ear_mid) / max(0.18 * float(h_ref), 8.0), -2.0, 2.0) * m_head

    sgn_sh = (u[:, 5] - u[:, 6]) * inv_h * m_sh
    abs_sh = np.abs(u[:, 5] - u[:, 6]) * inv_h * m_sh
    sgn_hp = (u[:, 11] - u[:, 12]) * inv_h * m_tor
    twist = (sgn_sh - sgn_hp) * m_tor
    lean_x = (sh_mx - hp_mx) * inv_h * m_tor
    tor_ext = (hp_my - sh_my) * inv_h * m_tor
    no_dx = (u[:, 0] - sh_mx) * inv_h * (m_sh & m_no)
    no_dy = (sh_my - v[:, 0]) * inv_h * (m_sh & m_no)
    wr_span = np.abs(u[:, 9] - u[:, 10]) * inv_h * m_wr
    wr_min_v = np.minimum(np.where(c[:, 9] >= 0.22, v[:, 9], 1e9), np.where(c[:, 10] >= 0.22, v[:, 10], 1e9))
    wr_raise = np.where(wr_min_v < 1e8, np.maximum(0.0, (sh_my - wr_min_v) * inv_h), 0.0) * m_sh
    el_asym = ((u[:, 7] - u[:, 5]) - (u[:, 8] - u[:, 6])) * inv_h * m_el

    ank_abs = np.abs(u[:, 15] - u[:, 16]) * inv_h * m_low
    ank_sgn = (u[:, 15] - u[:, 16]) * inv_h * m_low
    foot_lift = (v[:, 16] - v[:, 15]) * inv_h * m_low
    kn_stride = ((u[:, 15] - u[:, 13]) - (u[:, 16] - u[:, 14])) * inv_h * m_low

    # Single-leg clearance & pendular step-out (active as soon as EITHER leg clears vehicle bumper!)
    w_l, w_r = c[:, 15] * m_leg_l, c[:, 16] * m_leg_r
    vis_ank_u = (w_l * u[:, 15] + w_r * u[:, 16]) / np.maximum(w_l + w_r, 1e-4)
    vis_kn_v = (w_l * v[:, 13] + w_r * v[:, 14]) / np.maximum(w_l + w_r, 1e-4)
    pend_lead = np.clip((vis_ank_u - hp_mx) * inv_h, -1.5, 1.5) * (m_tor & m_any_leg)
    knee_flex = np.clip((fby - vis_kn_v) / bh - 0.28, -1.0, 1.0) * m_any_leg
    v_ank_max = np.maximum(np.where(c[:, 15] >= 0.20, v[:, 15], -1e9), np.where(c[:, 16] >= 0.20, v[:, 16], -1e9))
    ank_bot_gap = np.where(v_ank_max > -1e8, np.clip((fby - v_ank_max) / bh, -0.15, 0.85), 0.65)
    wh_ratio = np.clip(bw / bh, 0.15, 1.20)

    up14 = np.clip(np.stack([
        face_front, eye_span, head_yaw, sgn_sh, abs_sh, sgn_hp, twist,
        lean_x, tor_ext, no_dx, no_dy, wr_span, wr_raise, el_asym,
    ], axis=-1), -2.5, 2.5)
    lo8 = np.clip(np.stack([ank_abs, ank_sgn, foot_lift, kn_stride, pend_lead, knee_flex, ank_bot_gap, wh_ratio], axis=-1), -2.5, 2.5)

    vis_u = np.flatnonzero(m_sh)
    if len(vis_u) > 0:
        for t in range(5):
            if not m_sh[t]:
                up14[t] = up14[int(vis_u[0])]
    else:
        up14[:] = 0.0
    vis_leg = np.flatnonzero(m_any_leg)
    if len(vis_leg) > 0:
        for t in range(5):
            if not m_any_leg[t]:
                lo8[t, :6] = lo8[int(vis_leg[0]), :6]
    else:
        lo8[:, :6] = 0.0

    up_c = c[:, [0, 5, 6, 11, 12]].mean(axis=1, keepdims=True)
    leg_c = (np.maximum(c[:, [13, 15]].mean(1), c[:, [14, 16]].mean(1)) * m_any_leg)[:, None]
    feat24 = np.concatenate([up14, lo8, up_c, leg_c], axis=-1).astype(np.float32)

    c_head_t0 = float(c[-1, :5].mean())
    c_tor_t0 = float(c[-1, [5, 6, 11, 12]].mean())
    c_low4_t0 = float(c[-1, 13:17].mean())
    c_leg1_t0 = float(max(c[-1, [13, 15]].mean(), c[-1, [14, 16]].mean()))
    rel_dh = float((bh[-1] - bh[-2]) / max(bh[-1], bh[-2], 12.0))
    h_sc = float(np.clip((float(h_ref) - 35.0) / 45.0, 0.0, 1.0))
    q6 = np.array([
        float(m_head[-1]) * c_head_t0, float(m_tor[-1]) * float(m_sh.mean()),
        float(m_low[-1]) * float(np.sum(m_low) >= 2), float(m_any_leg[-1]) * float(len(vis_leg) >= 2),
        float(np.clip(1.0 - ank_bot_gap[-1] / 0.35, 0.0, 1.0)), h_sc,
    ], dtype=np.float32)
    cam_occ8 = np.array([
        c_head_t0, c_tor_t0, c_low4_t0, c_leg1_t0,
        c_tor_t0 - c_low4_t0, float(ank_bot_gap[-1]), float(wh_ratio[-1]), rel_dh,
    ], dtype=np.float32)
    return feat24, q6, cam_occ8


def compute_zero_label_anatomical_vis_mask(cam_occ8: np.ndarray) -> np.ndarray:
    """Zero-label anatomical unoccluded gate (uses ONLY RTMPose-17 + bbox geometry; reads zero GT occ labels anywhere)."""
    c_tor = cam_occ8[:, 1]
    c_low4 = cam_occ8[:, 2]
    c_leg1 = cam_occ8[:, 3]
    drop_ul = cam_occ8[:, 4]
    ank_gap = cam_occ8[:, 5]
    return (c_tor >= 0.30) & (np.maximum(c_low4, 0.90 * c_leg1) >= 0.28) & (drop_ul <= 0.42) & (ank_gap <= 0.24)


def fit_train_camera_unoccluded_classifier(cam_occ_tr: np.ndarray, unocc_tr: np.ndarray) -> dict[str, np.ndarray | float]:
    """Fit 8D L2-regularized logistic camera-only unoccluded detector STRICTLY on train split (zero val/test GT occ!)."""
    x = np.asarray(cam_occ_tr, dtype=np.float64)
    y = np.asarray(unocc_tr, dtype=np.float64)
    mu = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), 0.05)
    xz = (x - mu) / sd
    xt = torch.from_numpy(xz)
    yt = torch.from_numpy(y)
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    pw = torch.tensor([(1.0 - y.mean()) / max(y.mean(), 0.05)], dtype=torch.float64).clamp(0.5, 4.0)
    opt = torch.optim.LBFGS([w, b], lr=0.5, max_iter=60)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        lg = xt @ w + b
        loss = F.binary_cross_entropy_with_logits(lg, yt, pos_weight=pw) + 0.02 * w.square().sum()
        loss.backward()
        return loss

    opt.step(_closure)
    with torch.no_grad():
        p_tr = torch.sigmoid(xt @ w + b).numpy()
    best_t, best_j = 0.50, -1e9
    for th in np.linspace(0.35, 0.75, 41):
        tpr = float((p_tr[y > 0.5] >= th).mean()) if np.any(y > 0.5) else 0.0
        tnr = float((p_tr[y < 0.5] < th).mean()) if np.any(y < 0.5) else 0.0
        if tpr + tnr - 1.0 > best_j:
            best_j, best_t = tpr + tnr - 1.0, float(th)
    return {"mu": mu, "sd": sd, "w": w.detach().numpy(), "b": float(b.item()), "thr": best_t}


def predict_camera_unoccluded_mask(clf: dict, cam_occ8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predict unoccluded probability & mask from pure camera features (RTMPose-17 + bbox ONLY)."""
    xz = (np.asarray(cam_occ8, dtype=np.float64) - clf["mu"]) / clf["sd"]
    lg = xz @ clf["w"] + float(clf["b"])
    prob = 1.0 / (1.0 + np.exp(-np.clip(lg, -30.0, 30.0)))
    return prob, prob >= float(clf["thr"])


def compute_mondrian_ego_nonconformity(
    probs_ref_neg: np.ndarray,
    kin_ref_neg: np.ndarray,
    dh_ref_neg: np.ndarray,
    probs_eval: np.ndarray,
    kin_eval: np.ndarray,
    dh_eval: np.ndarray,
) -> np.ndarray:
    """Observable motion-precondition & ego-scale-residualized nonconformity scores (fitted strictly on ref negatives).

    Eliminates standing-negative z-score amplification on Stop and walking-negative inflation on Start:
    - Start (col 0) is gated by observable pre-window low-speed envelope; Stop (col 1) by observable walking envelope;
    - Ego/optical bbox expansion rate dh_dt linear trend on log-odds is regressed out on ref negatives only.
    """
    eps = 1e-6
    lg_ref = np.log(np.clip(probs_ref_neg, eps, 1.0 - eps) / np.clip(1.0 - probs_ref_neg, eps, 1.0 - eps))
    lg_ev = np.log(np.clip(probs_eval, eps, 1.0 - eps) / np.clip(1.0 - probs_eval, eps, 1.0 - eps))
    spd_ref = np.median(kin_ref_neg[:, 1:, 4], axis=1).astype(np.float64)
    spd_ev = np.median(kin_eval[:, 1:, 4], axis=1).astype(np.float64)

    X_ref = np.column_stack([np.ones_like(spd_ref), np.clip(spd_ref, 0.0, 2.5), np.clip(dh_ref_neg, -0.4, 0.4)])
    X_ev = np.column_stack([np.ones_like(spd_ev), np.clip(spd_ev, 0.0, 2.5), np.clip(dh_eval, -0.4, 0.4)])
    reg_mat = X_ref.T @ X_ref + 2.0 * np.eye(3)
    beta = np.linalg.solve(reg_mat, X_ref.T @ lg_ref)  # (3, 3)
    res_ref = lg_ref - X_ref @ beta
    res_ev = lg_ev - X_ev @ beta
    sd = np.maximum(res_ref.std(axis=0), 0.35)
    z = res_ev / sd[None, :]

    # Observable physical precondition soft suppression: standing tracks (spd < 0.18) cannot Stop!
    walk_gate_stop = 1.0 / (1.0 + np.exp(-(spd_ev - 0.22) / 0.08))
    stand_gate_start = 1.0 / (1.0 + np.exp((spd_ev - 0.85) / 0.15))
    z[:, 0] = z[:, 0] - 2.5 * (1.0 - stand_gate_start)
    z[:, 1] = z[:, 1] - 3.0 * (1.0 - walk_gate_stop)
    return z
