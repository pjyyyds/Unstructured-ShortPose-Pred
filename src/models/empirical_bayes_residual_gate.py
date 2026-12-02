"""Empirical-Bayes / Positive-Part James-Stein Residual Shrinkage & Dual-CV Anchor (Wave 41).

Strictly causal (t <= t0), exact O(2)-equivariant in float64, zero neural weight retraining.
Fits shrinkage hyperparameters exclusively on source out-of-recording (OOF) predictions with an
explicit turn & vehicle-interaction preservation constraint before prospective locked evaluation.
"""
from __future__ import annotations

import numpy as np

from src.models.cv_fallback_selector import compute_five_point_ols_cv, compute_last2_cv


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def compute_von_neumann_roughness_np(hist_xy: np.ndarray, obs_dt: np.ndarray) -> np.ndarray:
    """Exact O(2)-invariant Von Neumann velocity roughness R_rough on [N, T_h, 2] history."""
    h = np.asarray(hist_xy, dtype=np.float64)
    dt = np.maximum(np.asarray(obs_dt, dtype=np.float64), 1e-4)
    vel = np.diff(h, axis=1) / dt[..., None]
    if vel.shape[1] < 2:
        return np.zeros(len(h), dtype=np.float64)
    dv_sq = np.sum(np.diff(vel, axis=1) ** 2, axis=(1, 2))
    v_mean = vel.mean(axis=1, keepdims=True)
    var_sum = np.sum((vel - v_mean) ** 2, axis=(1, 2))
    return dv_sq / np.maximum(2.0 * var_sum, 1e-6)


def compute_roughness_dual_cv_anchor(
    hist_xy: np.ndarray,
    obs_dt: np.ndarray,
    fut_s: np.ndarray,
    eta_max_5pt: float = 0.65,
    r_center: float = 0.65,
) -> tuple[np.ndarray, np.ndarray]:
    """Blend 5-Point OLS CV and Last-2 CV using causal O(2)-invariant velocity roughness."""
    cv_l2, v_l2 = compute_last2_cv(hist_xy, obs_dt, fut_s)
    cv_5p, _ = compute_five_point_ols_cv(hist_xy, obs_dt, fut_s)
    if eta_max_5pt <= 1e-8 or hist_xy.shape[1] < 3:
        return cv_l2, np.zeros(len(hist_xy), dtype=np.float64)
    r_vn = compute_von_neumann_roughness_np(hist_xy, obs_dt)
    d_hist = np.linalg.norm(np.diff(np.asarray(hist_xy, dtype=np.float64), axis=1), axis=-1).sum(axis=1)
    # High roughness (jittery low-disp steps) favors 5-pt OLS smoothing; smooth accel favors Last-2 CV
    low_disp_gate = _sigmoid((0.68 - d_hist) / 0.14)
    jitter_gate = _sigmoid((r_vn - r_center) / 0.25)
    w_5pt = np.clip(float(eta_max_5pt) * low_disp_gate * (0.65 + 0.35 * jitter_gate), 0.0, 1.0)
    blend = (1.0 - w_5pt[:, None, None]) * cv_l2 + w_5pt[:, None, None] * cv_5p
    return blend, w_5pt


def compute_slot_consensus_invariants(
    pred_traj: np.ndarray,
    anchor_traj: np.ndarray,
    fut_s: np.ndarray,
    paths_k: np.ndarray | None = None,
    logits: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute O(2)-invariant residual rate and optional K-slot dispersion/entropy at t0."""
    pred = np.asarray(pred_traj, dtype=np.float64)
    anc = np.asarray(anchor_traj, dtype=np.float64)
    tau = np.maximum(np.asarray(fut_s, dtype=np.float64) + 0.40, 0.45)
    res_norm_rate = np.linalg.norm(pred - anc, axis=-1) / tau
    n, tf = res_norm_rate.shape
    if paths_k is None or logits is None:
        return {
            "res_norm_rate": res_norm_rate,
            "slot_entropy": np.zeros(n, dtype=np.float64),
            "slot_spread_rate": np.zeros((n, tf), dtype=np.float64),
        }
    lg = np.asarray(logits, dtype=np.float64)
    lg = lg - lg.max(axis=1, keepdims=True)
    probs = np.exp(lg)
    probs = probs / np.maximum(probs.sum(axis=1, keepdims=True), 1e-12)
    k_slots = probs.shape[1]
    ent = -np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1) / max(np.log(float(k_slots)), 1e-6)
    pk = np.asarray(paths_k, dtype=np.float64)
    mean_p = np.sum(probs[:, :, None, None] * pk, axis=1)
    sq_dev = np.sum((pk - mean_p[:, None, :, :]) ** 2, axis=-1)
    spread = np.sqrt(np.maximum(np.sum(probs[:, :, None] * sq_dev, axis=1), 0.0)) / tau
    return {"res_norm_rate": res_norm_rate, "slot_entropy": ent, "slot_spread_rate": spread}


def apply_eb_residual_shrinkage(
    pred_traj: np.ndarray,
    anchor_traj: np.ndarray,
    fut_s: np.ndarray,
    signals: dict[str, np.ndarray],
    consensus: dict[str, np.ndarray],
    params: dict[str, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Apply positive-part James-Stein / Empirical-Bayes shrinkage along O(2)-equivariant residual."""
    pred = np.asarray(pred_traj, dtype=np.float64)
    anc = np.asarray(anchor_traj, dtype=np.float64)
    lam0 = float(params.get("lambda_0", 0.0))
    if lam0 <= 1e-10:
        return pred.copy(), np.ones(len(pred), dtype=np.float64)
    d_thr = float(params.get("d_thr", 0.55))
    c0 = max(float(params.get("c_0", 0.12)), 0.02)
    a_min = float(params.get("alpha_min", 0.0))
    b_veh = float(params.get("beta_veh", 0.85))
    b_pose = float(params.get("beta_pose_turn", 0.55))
    g_spread = float(params.get("gamma_spread", 0.50))

    d_hist = np.asarray(signals["d_hist_m"], dtype=np.float64)
    s_vel = np.asarray(signals["s_vel_cons"], dtype=np.float64)
    s_jnt = np.asarray(signals["s_joint"], dtype=np.float64)
    s_veh = np.asarray(signals["s_veh"], dtype=np.float64)

    low_disp = _sigmoid((d_thr - d_hist) / 0.12)[:, None]
    veh_shield = np.clip(1.0 - b_veh * s_veh, 0.02, 1.0)[:, None]
    pose_maneuver_shield = np.clip(1.0 - b_pose * s_jnt * (1.0 - s_vel), 0.10, 1.0)[:, None]
    r_rate = consensus["res_norm_rate"]
    sp_rate = consensus["slot_spread_rate"]
    ent_factor = 1.0 + g_spread * (sp_rate + 0.15 * consensus["slot_entropy"][:, None])

    r_cut = lam0 * low_disp * veh_shield * pose_maneuver_shield * ent_factor
    ratio4 = (np.maximum(r_rate, c0 * 0.15) / np.maximum(r_cut, 1e-6)) ** 4
    alpha_h = np.where(r_cut <= 1e-6, 1.0, np.clip(1.0 - np.exp(-np.clip(ratio4, 0.0, 60.0)), a_min, 1.0))
    out = anc + alpha_h[:, :, None] * (pred - anc)
    return out, alpha_h.mean(axis=1)


def _site_equal_mean(vals: np.ndarray, grp: np.ndarray) -> float:
    uniq = sorted(set(grp.tolist()))
    return float(np.mean([vals[grp == g].mean() for g in uniq if np.any(grp == g)]))


def fit_oof_eb_residual_shrinkage(
    oof_pred_traj: np.ndarray,
    hist_xy: np.ndarray,
    obs_dt: np.ndarray,
    fut_s: np.ndarray,
    truth_xy: np.ndarray,
    signals: dict[str, np.ndarray],
    grp: np.ndarray,
    paths_k: np.ndarray | None = None,
    logits: np.ndarray | None = None,
    max_maneuver_loss_m: float = 0.0020,
) -> dict[str, float]:
    """Fit Empirical-Bayes shrinkage & dual-CV anchor strictly on source OOF predictions."""
    pred = np.asarray(oof_pred_traj, dtype=np.float64)
    truth = np.asarray(truth_xy, dtype=np.float64)
    base_ade_i = np.linalg.norm(pred - truth, axis=-1).mean(axis=1)
    base_score = _site_equal_mean(base_ade_i, grp)

    cv_l2, _ = compute_last2_cv(hist_xy, obs_dt, fut_s)
    maneuver_mask = (np.linalg.norm(truth[:, -1] - cv_l2[:, -1], axis=-1) >= 0.90) | (signals["s_veh"] >= 0.35)
    base_man_ade = float(base_ade_i[maneuver_mask].mean()) if np.any(maneuver_mask) else 0.0
    low_mask = signals["d_hist_m"] < 0.50
    base_low_score = _site_equal_mean(base_ade_i[low_mask], grp[low_mask]) if np.any(low_mask) else base_score

    best_params = {"eta_max_5pt": 0.0, "lambda_0": 0.0, "d_thr": 0.55, "c_0": 0.12, "alpha_min": 0.0, "beta_veh": 0.85, "beta_pose_turn": 0.55, "gamma_spread": 0.50}
    best_obj = 0.65 * base_score + 0.35 * base_low_score

    for eta in (0.0, 0.35, 0.70, 1.0):
        anc, _ = compute_roughness_dual_cv_anchor(hist_xy, obs_dt, fut_s, eta_max_5pt=eta)
        cons = compute_slot_consensus_invariants(pred, anc, fut_s, paths_k=paths_k, logits=logits)
        for d_thr in (0.45, 0.55, 0.70):
            for c0 in (0.10, 0.22, 0.40):
                for lam0 in (0.008, 0.025, 0.060, 0.150, 0.350, 0.750):
                    for a_min in (0.0, 0.20):
                        cand = {"eta_max_5pt": eta, "lambda_0": lam0, "d_thr": d_thr, "c_0": c0, "alpha_min": a_min, "beta_veh": 0.85, "beta_pose_turn": 0.55, "gamma_spread": 0.50}
                        out, _ = apply_eb_residual_shrinkage(pred, anc, fut_s, signals, cons, cand)
                        ade_i = np.linalg.norm(out - truth, axis=-1).mean(axis=1)
                        if np.any(maneuver_mask) and float(ade_i[maneuver_mask].mean()) - base_man_ade > max_maneuver_loss_m:
                            continue
                        sc_all = _site_equal_mean(ade_i, grp)
                        if sc_all > base_score + 0.0005:
                            continue
                        sc_low = _site_equal_mean(ade_i[low_mask], grp[low_mask]) if np.any(low_mask) else sc_all
                        obj = 0.65 * sc_all + 0.35 * sc_low
                        if obj < best_obj - 1e-6:
                            best_obj = obj
                            best_params = cand
    return best_params


def fit_oof_eb_fixed_anchor(
    oof_pred_traj: np.ndarray,
    oof_anchor_traj: np.ndarray,
    fut_s: np.ndarray,
    truth_xy: np.ndarray,
    signals: dict[str, np.ndarray],
    grp: np.ndarray,
    paths_k: np.ndarray | None = None,
    logits: np.ndarray | None = None,
    max_maneuver_loss_m: float = 0.0020,
) -> dict[str, float]:
    """Fit quartic Empirical-Bayes residual shrinkage toward a given O(2)-equivariant anchor (e.g. VN-RIMM)."""
    pred = np.asarray(oof_pred_traj, dtype=np.float64)
    anc = np.asarray(oof_anchor_traj, dtype=np.float64)
    truth = np.asarray(truth_xy, dtype=np.float64)
    base_ade_i = np.linalg.norm(pred - truth, axis=-1).mean(axis=1)
    base_score = _site_equal_mean(base_ade_i, grp)

    maneuver_mask = (np.linalg.norm(truth[:, -1] - anc[:, -1], axis=-1) >= 0.85) | (signals["s_veh"] >= 0.35)
    base_man_ade = float(base_ade_i[maneuver_mask].mean()) if np.any(maneuver_mask) else 0.0
    low_mask = signals["d_hist_m"] < 0.50
    base_low_score = _site_equal_mean(base_ade_i[low_mask], grp[low_mask]) if np.any(low_mask) else base_score

    best_params = {"lambda_0": 0.0, "d_thr": 0.55, "c_0": 0.14, "alpha_min": 0.0, "beta_veh": 0.85, "beta_pose_turn": 0.55, "gamma_spread": 0.50}
    best_obj = 0.65 * base_score + 0.35 * base_low_score
    cons = compute_slot_consensus_invariants(pred, anc, fut_s, paths_k=paths_k, logits=logits)
    for d_thr in (0.45, 0.55, 0.70):
        for c0 in (0.10, 0.22):
            for lam0 in (0.015, 0.045, 0.110, 0.220, 0.420):
                for a_min in (0.0, 0.20):
                    cand = {"lambda_0": lam0, "d_thr": d_thr, "c_0": c0, "alpha_min": a_min, "beta_veh": 0.85, "beta_pose_turn": 0.55, "gamma_spread": 0.50}
                    out, _ = apply_eb_residual_shrinkage(pred, anc, fut_s, signals, cons, cand)
                    ade_i = np.linalg.norm(out - truth, axis=-1).mean(axis=1)
                    if np.any(maneuver_mask) and float(ade_i[maneuver_mask].mean()) - base_man_ade > max_maneuver_loss_m:
                        continue
                    sc_all = _site_equal_mean(ade_i, grp)
                    if sc_all > base_score + 0.0005:
                        continue
                    sc_low = _site_equal_mean(ade_i[low_mask], grp[low_mask]) if np.any(low_mask) else sc_all
                    obj = 0.65 * sc_all + 0.35 * sc_low
                    if obj < best_obj - 1e-6:
                        best_obj = obj
                        best_params = cand
    return best_params
