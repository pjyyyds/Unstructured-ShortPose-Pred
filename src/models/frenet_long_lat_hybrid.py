"""Zero-retraining O(2)-equivariant Frenet longitudinal/lateral error decomposition & directional hybrid.

Decomposes trajectory errors into along-heading (longitudinal) signed bias / MAE and
cross-heading (lateral) MAE at 1.0 s, 2.0 s, 3.0 s, and composes longitudinal 5-point OLS
with lateral avoidance from a frozen trajectory model without retraining.
"""
from __future__ import annotations

import numpy as np


def compute_5pt_ols_velocity_and_basis(
    hist: np.ndarray, obs_dt: np.ndarray, eps_v: float = 1e-8
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (v_ols [N,2], speed_ols [N], u_long [N,2], u_lat [N,2]) with strict O(2) zero fallback."""
    h = np.asarray(hist, dtype=np.float64)
    dt = np.asarray(obs_dt, dtype=np.float64)
    if dt.ndim == 1:
        dt = np.broadcast_to(dt[None, :], (len(h), h.shape[1] - 1))
    # Relative timestamps t_k <= 0 ending at t_{-1} = 0
    rev_cum = np.cumsum(dt[:, ::-1], axis=1)[:, ::-1]
    t_rel = np.concatenate([-rev_cum, np.zeros((len(h), 1), dtype=np.float64)], axis=1)
    t_centered = t_rel - t_rel.mean(axis=1, keepdims=True)
    h_centered = h - h.mean(axis=1, keepdims=True)
    denom = np.maximum((t_centered ** 2).sum(axis=1, keepdims=True), 1e-12)
    v_ols = (t_centered[:, :, None] * h_centered).sum(axis=1) / denom
    spd = np.linalg.norm(v_ols, axis=1)
    valid = spd >= eps_v
    u_long = np.zeros_like(v_ols)
    u_long[valid] = v_ols[valid] / spd[valid, None]
    u_lat = np.stack([-u_long[:, 1], u_long[:, 0]], axis=-1)
    return v_ols, spd, u_long, u_lat


def predict_5pt_ols_rel(hist: np.ndarray, obs_dt: np.ndarray, fut_s: np.ndarray) -> np.ndarray:
    """5-point OLS linear extrapolation relative to hist[:, -1] (exact zero-offset anchor at t0, matching OLS5_CV)."""
    h_rel = np.asarray(hist, dtype=np.float64) - np.asarray(hist, dtype=np.float64)[:, -1:, :]
    v_ols, _, _, _ = compute_5pt_ols_velocity_and_basis(h_rel, obs_dt)
    fs = np.asarray(fut_s, dtype=np.float64)
    if fs.ndim == 1:
        fs = fs[None, :]
    return v_ols[:, None, :] * fs[:, :, None]


def compose_frenet_ols_long_model_lat(
    pred_ols_rel: np.ndarray,
    pred_model_rel: np.ndarray,
    u_long: np.ndarray,
    u_lat: np.ndarray,
    lam_long: np.ndarray | float = 1.0,
) -> np.ndarray:
    """Combine longitudinal component (lam*OLS + (1-lam)*Model) with 100% frozen Model lateral component."""
    p_ols = np.asarray(pred_ols_rel, dtype=np.float64)
    p_mod = np.asarray(pred_model_rel, dtype=np.float64)
    ul = np.asarray(u_long, dtype=np.float64)
    ut = np.asarray(u_lat, dtype=np.float64)
    norm_sq = (ul ** 2).sum(axis=1)
    active = norm_sq > 0.5
    lam = np.broadcast_to(np.asarray(lam_long, dtype=np.float64), (len(p_mod),))[:, None]

    s_ols = (p_ols * ul[:, None, :]).sum(axis=-1)
    s_mod = (p_mod * ul[:, None, :]).sum(axis=-1)
    d_mod = (p_mod * ut[:, None, :]).sum(axis=-1)
    s_hyb = lam * s_ols + (1.0 - lam) * s_mod
    hyb = s_hyb[:, :, None] * ul[:, None, :] + d_mod[:, :, None] * ut[:, None, :]
    return np.where(active[:, None, None], hyb, p_mod)


def decompose_frenet_errors_at_horizons(
    pred_rel: np.ndarray,
    truth_rel: np.ndarray,
    fut_s: np.ndarray,
    u_long: np.ndarray,
    u_lat: np.ndarray,
    horizons_s: tuple[float, ...] = (1.0, 2.0, 3.0),
) -> dict[str, object]:
    """Compute per-window signed longitudinal bias, |long| MAE, |lat| MAE, and Euclidean error at 1/2/3s & full."""
    diff = np.asarray(pred_rel, dtype=np.float64) - np.asarray(truth_rel, dtype=np.float64)
    e_long = (diff * u_long[:, None, :]).sum(axis=-1)
    e_lat = np.abs((diff * u_lat[:, None, :]).sum(axis=-1))
    e_euc = np.linalg.norm(diff, axis=-1)
    fs = np.asarray(fut_s, dtype=np.float64)
    if fs.ndim == 2:
        fs = fs[0]
    by_h: dict[str, dict[str, np.ndarray]] = {}
    for h_sec in horizons_s:
        k = int(np.argmin(np.abs(fs - h_sec)))
        by_h[f"{h_sec:.1f}s"] = {
            "signed_long": e_long[:, k],
            "abs_long": np.abs(e_long[:, k]),
            "abs_lat": e_lat[:, k],
            "euclid": e_euc[:, k],
        }
    by_h["full_mean"] = {
        "signed_long": e_long.mean(axis=1),
        "abs_long": np.abs(e_long).mean(axis=1),
        "abs_lat": e_lat.mean(axis=1),
        "euclid": e_euc.mean(axis=1),
    }
    return by_h


def compute_causal_long_accel_ratio(hist: np.ndarray, obs_dt: np.ndarray) -> np.ndarray:
    """Strictly causal O(2)-invariant 5-frame longitudinal non-stationarity ratio |v_last2 - v_first2| / (v_ols + 0.20)."""
    h = np.asarray(hist, dtype=np.float64)
    dt = np.asarray(obs_dt, dtype=np.float64)
    if dt.ndim == 1:
        dt = np.broadcast_to(dt[None, :], (len(h), h.shape[1] - 1))
    _, spd_ols, ul, _ = compute_5pt_ols_velocity_and_basis(h, dt)
    v_first2 = (h[:, 2] - h[:, 0]) / np.maximum(dt[:, 0] + dt[:, 1], 1e-4)[:, None]
    v_last2 = (h[:, 4] - h[:, 2]) / np.maximum(dt[:, 2] + dt[:, 3], 1e-4)[:, None]
    dv_long = np.abs(((v_last2 - v_first2) * ul).sum(axis=-1))
    return dv_long / (spd_ols + 0.20)


def eval_causal_long_blend_weights(accel_ratio: np.ndarray, tau_acc: float, sharpness: float = 8.0) -> np.ndarray:
    """Smooth O(2)-invariant weight in [0, 1] on 5-pt OLS longitudinal (high when steady/jittery, low when accelerating)."""
    z = np.clip(sharpness * (np.asarray(accel_ratio, dtype=np.float64) - float(tau_acc)), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(z))


def calibrate_causal_long_blend_source_only(
    hist_src: np.ndarray,
    obs_dt_src: np.ndarray,
    fut_s_src: np.ndarray,
    pred_mod_src: np.ndarray,
    truth_src: np.ndarray,
    seed: int = 8801,
) -> float:
    """Calibrate tau_acc strictly on source folds (clean + 2cm centroid jitter, zero external touch)."""
    rng = np.random.default_rng(seed)
    h_c = np.asarray(hist_src, dtype=np.float64) - np.asarray(hist_src, dtype=np.float64)[:, -1:, :]
    jit = rng.normal(0.0, 0.02, size=h_c.shape)
    jit = jit - jit[:, -1:, :]
    h_aug = np.concatenate([h_c, h_c + jit], axis=0)
    dt_aug = np.concatenate([obs_dt_src, obs_dt_src], axis=0)
    fs_aug = np.concatenate([fut_s_src, fut_s_src], axis=0)
    pm_aug = np.concatenate([pred_mod_src, pred_mod_src], axis=0)
    gt_aug = np.concatenate([truth_src, truth_src], axis=0)

    _, _, ul, ut = compute_5pt_ols_velocity_and_basis(h_aug, dt_aug)
    po_aug = predict_5pt_ols_rel(h_aug, dt_aug, fs_aug)
    rho = compute_causal_long_accel_ratio(h_aug, dt_aug)

    best_tau, best_ade = 0.0, 1e18
    for tau in np.linspace(0.05, 0.85, 33):
        lam = eval_causal_long_blend_weights(rho, float(tau))
        ph = compose_frenet_ols_long_model_lat(po_aug, pm_aug, ul, ut, lam)
        ade = float(np.linalg.norm(ph - gt_aug, axis=-1).mean())
        if ade < best_ade:
            best_ade, best_tau = ade, float(tau)
    return round(best_tau, 4)
