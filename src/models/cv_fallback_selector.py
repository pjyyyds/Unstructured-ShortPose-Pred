"""Wave 40: Frozen-model 5-frame CV-fallback selector & 5-point OLS baseline.

Strictly O(2)-invariant and causal (t <= t0), using ONLY three observable signals:
  1. Velocity consistency between Last-2 velocity and 5-Point OLS velocity
  2. 5-frame joint detection stability (completeness, confidence, foot progression)
  3. Nearby approaching vehicle / closing-conflict indicator
"""
from __future__ import annotations

import numpy as np
import torch

from src.models.pose_trust_gate import compute_pose_trust_observables


def compute_five_point_ols_cv(
    history: np.ndarray | torch.Tensor,
    obs_dt: np.ndarray | torch.Tensor,
    fut_s: np.ndarray | torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Clock-aware OLS constant-velocity forecast anchored at the decision point p0."""
    h = np.asarray(history, dtype=np.float64)
    dt = np.asarray(obs_dt, dtype=np.float64)
    fs = np.asarray(fut_s, dtype=np.float64)
    n, t_obs, _ = h.shape
    if t_obs < 2:
        raise ValueError(f"Expected at least 2 history steps, got {t_obs}")
    rel_t = np.zeros((n, t_obs), dtype=np.float64)
    rel_t[:, :-1] = -np.cumsum(dt[:, ::-1], axis=1)[:, ::-1]
    t_mean = rel_t.mean(axis=1, keepdims=True)
    dt_c = rel_t - t_mean
    denom = np.maximum((dt_c * dt_c).sum(axis=1, keepdims=True), 1e-12)
    h_mean = h.mean(axis=1, keepdims=True)
    v_ols = ((dt_c[:, :, None] * (h - h_mean)).sum(axis=1)) / denom
    pred = h[:, -1:, :] + v_ols[:, None, :] * fs[:, :, None]
    return pred, v_ols


def compute_last2_cv(
    history: np.ndarray | torch.Tensor,
    obs_dt: np.ndarray | torch.Tensor,
    fut_s: np.ndarray | torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    """Clock-aware Last-2 constant-velocity forecast anchored at p0."""
    h = np.asarray(history, dtype=np.float64)
    dt = np.asarray(obs_dt, dtype=np.float64)
    fs = np.asarray(fut_s, dtype=np.float64)
    dt_last = np.maximum(dt[:, -1:], 1e-6)
    v_last2 = (h[:, -1] - h[:, -2]) / dt_last
    pred = h[:, -1:, :] + v_last2[:, None, :] * fs[:, :, None]
    return pred, v_last2


def compute_three_observable_cv_signals(
    history: np.ndarray | torch.Tensor,
    obs_dt: np.ndarray | torch.Tensor,
    fut_s: np.ndarray | torch.Tensor,
    quality: np.ndarray | torch.Tensor | None = None,
    m_pose: np.ndarray | torch.Tensor | None = None,
    pose_vec_world: np.ndarray | torch.Tensor | None = None,
    bbox_h: np.ndarray | torch.Tensor | None = None,
    edges: np.ndarray | torch.Tensor | None = None,
    is_car: np.ndarray | torch.Tensor | None = None,
    nbr_mask: np.ndarray | torch.Tensor | None = None,
) -> dict[str, np.ndarray]:
    """Compute strictly causal, O(2)-invariant 3-signal summary at decision time t0."""
    h = np.asarray(history, dtype=np.float64)
    n, t_obs, _ = h.shape
    _, v_last2 = compute_last2_cv(h, obs_dt, fut_s)
    _, v_ols = compute_five_point_ols_cv(h, obs_dt, fut_s)

    spd_last2 = np.linalg.norm(v_last2, axis=-1)
    spd_ols = np.linalg.norm(v_ols, axis=-1)
    spd_mean = 0.5 * (spd_last2 + spd_ols)
    vel_diff = np.linalg.norm(v_last2 - v_ols, axis=-1)

    # On 2-step ground histories (e.g., JRDB 2.5 Hz), supplement velocity consistency
    # with 5-frame sub-step bounding-box height / torso-lean temporal consistency.
    if t_obs == 2 and bbox_h is not None:
        bh = np.asarray(bbox_h, dtype=np.float64)
        if bh.ndim == 2 and bh.shape[1] >= 3:
            dh_last = np.abs(bh[:, -1] - bh[:, -2]) / np.maximum(bh[:, -1], 10.0)
            dh_full = np.abs(bh[:, -1] - bh[:, 0]) / (max(bh.shape[1] - 1, 1) * np.maximum(bh[:, -1], 10.0))
            vel_diff = np.abs(dh_last - dh_full) * 2.5
    s_vel_cons = np.exp(-vel_diff / (0.25 + 0.25 * spd_mean))

    mp = np.zeros(n, dtype=np.float64) if m_pose is None else np.asarray(m_pose, dtype=np.float64).clip(0.0, 1.0)
    if quality is not None:
        q = np.asarray(quality, dtype=np.float64)
        q_core = np.clip(0.5 * (q[:, 0] + q[:, 1]), 0.0, 1.0)
    else:
        q_core = mp.copy()
    pv = np.zeros((n, 5, 2, 2), dtype=np.float64) if pose_vec_world is None else np.asarray(pose_vec_world, dtype=np.float64)
    pt_obs = compute_pose_trust_observables(h, pv, mp, bbox_h)
    s_joint = np.clip(mp * q_core * (0.45 + 0.55 * pt_obs["s_foot"]), 0.0, 1.0)

    s_veh = np.zeros(n, dtype=np.float64)
    true_car_ttc_le4s = np.zeros(n, dtype=bool)
    if edges is not None and nbr_mask is not None:
        ed = np.asarray(edges, dtype=np.float64)
        nm = np.asarray(nbr_mask, dtype=np.float64) > 0.5
        ic_bool = np.zeros_like(nm, dtype=bool) if is_car is None else (np.asarray(is_car, dtype=np.float64) > 0.5)
        ic = ic_bool.astype(np.float64)
        rp, rv = ed[:, :, 0:2], ed[:, :, 2:4]
        dist = np.linalg.norm(rp, axis=-1)
        v_rad = -(rp * rv).sum(axis=-1) / np.maximum(dist, 1e-4)
        rv_sq = (rv * rv).sum(axis=-1)
        t_cpa = np.clip(-(rp * rv).sum(axis=-1) / np.maximum(rv_sq, 1e-4), 0.0, 4.0)
        d_cpa = np.linalg.norm(rp + t_cpa[:, :, None] * rv, axis=-1)
        ttc = dist / np.maximum(v_rad, 1e-3)
        w_type = 0.35 + 0.65 * ic
        cand = np.where(nm & (v_rad > 0.25), w_type * np.exp(-ttc / 4.0) * np.exp(-d_cpa / 2.5), 0.0)
        s_veh = cand.max(axis=1).clip(0.0, 1.0)
        true_car_ttc_le4s = (nm & ic_bool & (v_rad > 0.0) & (dist / np.maximum(v_rad, 1e-6) <= 4.0)).any(axis=1)

    return {
        "s_vel_cons": s_vel_cons.astype(np.float64),
        "vel_diff_mps": vel_diff.astype(np.float64),
        "spd_mean_mps": spd_mean.astype(np.float64),
        "d_hist_m": pt_obs["d_hist"].astype(np.float64),
        "s_joint": s_joint.astype(np.float64),
        "c_turn": pt_obs["c_turn"].astype(np.float64),
        "s_veh": s_veh.astype(np.float64),
        "true_car_ttc_le4s": true_car_ttc_le4s,
    }


def _build_signal_matrix(sig: dict[str, np.ndarray], mask_flags: tuple[bool, bool, bool] = (True, True, True)) -> np.ndarray:
    """Build 4-column O(2)-invariant design matrix from the 3 observable signals."""
    use_vel, use_jnt, use_veh = mask_flags
    n = len(sig["s_vel_cons"])
    cols = []
    if use_vel:
        cols.append(sig["s_vel_cons"])
        cols.append(np.tanh(sig["spd_mean_mps"] / 1.0))
    else:
        cols.extend([np.zeros(n, dtype=np.float64), np.zeros(n, dtype=np.float64)])
    cols.append(sig["s_joint"] if use_jnt else np.zeros(n, dtype=np.float64))
    cols.append(sig["s_veh"] if use_veh else np.zeros(n, dtype=np.float64))
    return np.column_stack(cols)


def _fit_group_balanced_ridge(
    x: np.ndarray, y: np.ndarray, grp: np.ndarray, l2_reg: float = 0.50
) -> dict[str, np.ndarray | float]:
    """Fit group-balanced standardized ridge regression predicting g = ADE(CV) - ADE(Full)."""
    ug = sorted(set(grp.tolist()))
    w = np.zeros(len(y), dtype=np.float64)
    for g in ug:
        m = grp == g
        w[m] = len(y) / (max(len(ug), 1) * max(int(m.sum()), 1))
    w_sum = max(float(w.sum()), 1e-12)
    mean = (w[:, None] * x).sum(axis=0) / w_sum
    var = (w[:, None] * ((x - mean) ** 2)).sum(axis=0) / w_sum
    scale = np.maximum(np.sqrt(var), 0.05)
    xz = np.clip((x - mean) / scale, -3.5, 3.5)
    xa = np.column_stack([np.ones(len(y), dtype=np.float64), xz])
    sw = np.sqrt(w)[:, None]
    x_w, y_w = xa * sw, y * sw[:, 0]
    pen = np.diag([0.0] + [l2_reg * float(len(y))] * xz.shape[1])
    beta = np.linalg.solve(x_w.T @ x_w + pen, x_w.T @ y_w)
    return {"mean": mean, "scale": scale, "beta": beta}


def predict_cv_advantage(sig: dict[str, np.ndarray], ridge_cfg: dict, mask_flags: tuple[bool, bool, bool] = (True, True, True)) -> np.ndarray:
    x = _build_signal_matrix(sig, mask_flags=mask_flags)
    mean = np.asarray(ridge_cfg["mean"], dtype=np.float64)
    scale = np.asarray(ridge_cfg["scale"], dtype=np.float64)
    beta = np.asarray(ridge_cfg["beta"], dtype=np.float64)
    xz = np.clip((x - mean) / scale, -3.5, 3.5)
    return beta[0] + xz @ beta[1:]


def apply_three_signal_cv_selector(
    pred_cv: np.ndarray,
    pred_full: np.ndarray,
    sig: dict[str, np.ndarray],
    rule_cfg: dict,
    mask_flags: tuple[bool, bool, bool] = (True, True, True),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Binary 5-frame decision: select Full Model vs. exact CV using ONLY t<=t0 signals."""
    g_hat = predict_cv_advantage(sig, rule_cfg["ridge"], mask_flags=mask_flags)
    tau = float(rule_cfg["tau"])
    v_guard = float(rule_cfg["v_guard"])
    theta_veh = float(rule_cfg.get("theta_veh", 0.08))
    use_veh = mask_flags[2]
    veh_trig = (sig["s_veh"] >= theta_veh) if use_veh else np.zeros(len(g_hat), dtype=bool)
    spd_trig = sig["spd_mean_mps"] >= v_guard
    use_full = (g_hat > tau) | veh_trig | spd_trig
    out = np.where(use_full[:, None, None], pred_full, pred_cv)
    return out, use_full, g_hat


def fit_oof_three_signal_cv_selector(
    oof_cv: np.ndarray,
    oof_full: np.ndarray,
    oof_truth: np.ndarray,
    oof_sig: dict[str, np.ndarray],
    oof_grp: np.ndarray,
    mask_flags: tuple[bool, bool, bool] = (True, True, True),
) -> dict:
    """Fit 3-signal selector strictly on out-of-recording development OOF predictions."""
    ade_cv = np.linalg.norm(oof_cv - oof_truth, axis=-1).mean(axis=1)
    ade_full = np.linalg.norm(oof_full - oof_truth, axis=-1).mean(axis=1)
    gain_oof = ade_cv - ade_full
    ug = sorted(set(oof_grp.tolist()))

    # Inner leave-one-group-out predictions for threshold selection
    inner_ghat = np.zeros(len(gain_oof), dtype=np.float64)
    if len(ug) >= 2:
        for g in ug:
            vm = oof_grp == g
            tr_m = ~vm
            r_in = _fit_group_balanced_ridge(
                _build_signal_matrix({k: v[tr_m] for k, v in oof_sig.items()}, mask_flags),
                gain_oof[tr_m], oof_grp[tr_m],
            )
            inner_ghat[vm] = predict_cv_advantage({k: v[vm] for k, v in oof_sig.items()}, r_in, mask_flags)
    else:
        r_all = _fit_group_balanced_ridge(_build_signal_matrix(oof_sig, mask_flags), gain_oof, oof_grp)
        inner_ghat = predict_cv_advantage(oof_sig, r_all, mask_flags)

    low_m = oof_sig["d_hist_m"] < 0.50
    hi_or_veh = (oof_sig["spd_mean_mps"] >= 1.0) | (oof_sig["s_veh"] >= 0.08)
    base_hi = float(ade_full[hi_or_veh].mean()) if hi_or_veh.any() else float(ade_full.mean())

    best_obj = 0.5 * (float(ade_full[low_m].mean()) if low_m.any() else float(ade_full.mean())) + 0.5 * float(ade_full.mean())
    best_tau, best_vg = -1e9, 0.0
    for vg in (0.85, 1.10, 1.35, 99.0):
        for tau in (-0.005, 0.0, 0.003, 0.006, 0.010, 0.015, 0.025):
            uf = (inner_ghat > tau) | ((oof_sig["s_veh"] >= 0.08) if mask_flags[2] else False) | (oof_sig["spd_mean_mps"] >= vg)
            ade_sel = np.where(uf, ade_full, ade_cv)
            hi_cur = float(ade_sel[hi_or_veh].mean()) if hi_or_veh.any() else float(ade_sel.mean())
            if hi_cur > base_hi + 0.0020:
                continue
            low_cur = float(ade_sel[low_m].mean()) if low_m.any() else float(ade_sel.mean())
            eq_cur = float(np.mean([ade_sel[oof_grp == g].mean() for g in ug])) if len(ug) >= 2 else float(ade_sel.mean())
            obj = 0.55 * low_cur + 0.45 * eq_cur
            if obj + 1e-8 < best_obj:
                best_obj, best_tau, best_vg = obj, tau, vg

    ridge_full = _fit_group_balanced_ridge(_build_signal_matrix(oof_sig, mask_flags), gain_oof, oof_grp)
    sig_diag = {}
    for snm in ("s_vel_cons", "spd_mean_mps", "s_joint", "s_veh"):
        v = oof_sig[snm]
        sd_v, sd_g = float(np.std(v)), float(np.std(gain_oof))
        corr = float(np.corrcoef(v, gain_oof)[0, 1]) if (sd_v > 1e-10 and sd_g > 1e-10) else 0.0
        sig_diag[snm] = {"mean": float(np.mean(v)), "std": sd_v, "pearson_r_with_full_gain_over_cv": corr}

    return {
        "ridge": {
            "mean": ridge_full["mean"].tolist(),
            "scale": ridge_full["scale"].tolist(),
            "beta": ridge_full["beta"].tolist(),
        },
        "tau": float(best_tau),
        "v_guard": float(best_vg),
        "theta_veh": 0.08,
        "signal_diagnostics_oof": sig_diag,
    }


def apply_horizon_adaptive_cv_blend(
    pred_cv: np.ndarray,
    pred_full: np.ndarray,
    sig: dict[str, np.ndarray],
    blend_cfg: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Post-roadmap optimization: smooth horizon-adaptive shrinkage between CV and Full."""
    g_hat = predict_cv_advantage(sig, blend_cfg["ridge"])
    scale_g = max(float(blend_cfg["scale_g"]), 1e-3)
    tau0 = float(blend_cfg["tau0"])
    w_base = 1.0 / (1.0 + np.exp(-np.clip((g_hat - tau0) / scale_g, -20.0, 20.0)))
    low_m = (sig["d_hist_m"] < 0.50) & (sig["s_veh"] < 0.08)
    tf = pred_full.shape[1]
    ramp = np.linspace(float(blend_cfg["early_mult"]), 1.0, tf, dtype=np.float64)[None, :]
    w_t = np.where(low_m[:, None], w_base[:, None] * ramp, np.maximum(w_base[:, None], float(blend_cfg["high_floor"])))
    w_t = np.where((sig["s_veh"] >= 0.08)[:, None], 1.0, np.clip(w_t, 0.0, 1.0))
    return pred_cv + w_t[:, :, None] * (pred_full - pred_cv), w_t.mean(axis=1)


def fit_oof_horizon_adaptive_cv_blend(
    oof_cv: np.ndarray,
    oof_full: np.ndarray,
    oof_truth: np.ndarray,
    oof_sig: dict[str, np.ndarray],
    oof_grp: np.ndarray,
) -> dict:
    """Fit smooth horizon-adaptive blend strictly on development OOF predictions."""
    base_sel = fit_oof_three_signal_cv_selector(oof_cv, oof_full, oof_truth, oof_sig, oof_grp)
    ug = sorted(set(oof_grp.tolist()))
    ade_full = np.linalg.norm(oof_full - oof_truth, axis=-1).mean(axis=1)
    low_m = oof_sig["d_hist_m"] < 0.50
    hi_m = (oof_sig["spd_mean_mps"] >= 1.0) | (oof_sig["s_veh"] >= 0.08)
    base_hi = float(ade_full[hi_m].mean()) if hi_m.any() else float(ade_full.mean())

    best_cfg = {"ridge": base_sel["ridge"], "tau0": 0.0, "scale_g": 0.015, "early_mult": 0.70, "high_floor": 0.90}
    best_obj = 1e9
    for tau0 in (-0.005, 0.0, 0.005, 0.012):
        for sg in (0.008, 0.018):
            for em in (0.50, 0.75, 1.0):
                for hf in (0.85, 0.95, 1.0):
                    cand = {"ridge": base_sel["ridge"], "tau0": tau0, "scale_g": sg, "early_mult": em, "high_floor": hf}
                    pr, _ = apply_horizon_adaptive_cv_blend(oof_cv, oof_full, oof_sig, cand)
                    ade = np.linalg.norm(pr - oof_truth, axis=-1).mean(axis=1)
                    if hi_m.any() and float(ade[hi_m].mean()) > base_hi + 0.0015:
                        continue
                    eq = float(np.mean([ade[oof_grp == g].mean() for g in ug])) if len(ug) >= 2 else float(ade.mean())
                    low_c = float(ade[low_m].mean()) if low_m.any() else eq
                    obj = 0.55 * low_c + 0.45 * eq
                    if obj + 1e-8 < best_obj:
                        best_obj, best_cfg = obj, cand
    return best_cfg
