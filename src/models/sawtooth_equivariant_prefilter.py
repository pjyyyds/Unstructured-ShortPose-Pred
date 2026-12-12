"""Exact O(2)-equivariant causal 5-frame sawtooth speed-alternation pre-filter (SAW).

Detects Nyquist period-2 speed-magnitude alternation (`up-down-up` or `down-up-down` across
the 4 inter-frame steps) caused by frame-pulldown rounding (e.g. 23.976 fps `[2, 3, 2, 3]`)
or bounding-box centroid jitter, while leaving smooth constant-speed turns and monotonic
accelerations/decelerations untouched (`a_saw == 0` identically whenever `-d0*d1 <= 0` or `-d1*d2 <= 0`).
"""
from __future__ import annotations

import numpy as np


def compute_sawtooth_amplitude(history_xy: np.ndarray, obs_dt_s: np.ndarray | float = 0.1) -> np.ndarray:
    """Return exact O(2)-invariant 4-step sawtooth amplitude `a_saw` in m/s, shape `(N,)`."""
    h = np.asarray(history_xy, dtype=np.float64)
    n, t_obs, _ = h.shape
    if t_obs < 5:
        return np.zeros(n, dtype=np.float64)
    dt4 = np.broadcast_to(np.asarray(obs_dt_s, dtype=np.float64), (n, t_obs - 1))[:, -4:]
    h5 = h[:, -5:, :]
    speeds = np.linalg.norm(np.diff(h5, axis=1), axis=-1) / np.maximum(dt4, 1e-4)
    ds = np.diff(speeds, axis=1)
    p01 = np.maximum(0.0, -ds[:, 0] * ds[:, 1])
    p12 = np.maximum(0.0, -ds[:, 1] * ds[:, 2])
    return (p01 * p12) ** 0.25


def apply_sawtooth_ols_prefilter(
    history_xy: np.ndarray,
    obs_dt_s: np.ndarray | float,
    tau0_mps: float,
    tau1_mps: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Blend `history_xy` toward clock-exact 5-point OLS line strictly by O(2)-invariant `a_saw`."""
    h = np.asarray(history_xy, dtype=np.float64)
    n, t_obs, _ = h.shape
    h_rel = h - h[:, -1:, :]
    if t_obs < 5:
        z = np.zeros(n, dtype=np.float64)
        return h_rel, z, z
    dt = np.broadcast_to(np.asarray(obs_dt_s, dtype=np.float64), (n, t_obs - 1))
    a_saw = compute_sawtooth_amplitude(h_rel, dt)
    w_saw = np.clip((a_saw - float(tau0_mps)) / max(float(tau1_mps), 1e-4), 0.0, 1.0)
    rel_t = np.zeros((n, t_obs), dtype=np.float64)
    rel_t[:, :-1] = -np.cumsum(dt[:, ::-1], axis=1)[:, ::-1]
    tc = rel_t - rel_t.mean(axis=1, keepdims=True)
    denom = np.maximum((tc * tc).sum(axis=1, keepdims=True), 1e-12)
    v_ols = ((tc[:, :, None] * (h_rel - h_rel.mean(axis=1, keepdims=True))).sum(axis=1)) / denom
    h_ols = rel_t[:, :, None] * v_ols[:, None, :]
    h_out = (1.0 - w_saw[:, None, None]) * h_rel + w_saw[:, None, None] * h_ols
    return h_out - h_out[:, -1:, :], w_saw, a_saw


def calibrate_sawtooth_thresholds_source_only(
    hist_src: np.ndarray,
    obs_dt_src: np.ndarray | float,
    fut_s_src: np.ndarray,
    truth_src: np.ndarray,
    seed: int = 2026063,
    clean_quantile: float = 0.995,
    synth_jitter_m: float = 0.02,
) -> tuple[float, float]:
    """Fit `(tau0, tau1)` strictly on source-fold clean + synthetic jittered trajectories."""
    import torch
    from src.models.ip_rimm_scpa import compute_zigzag_inertial_anchor

    a_clean = compute_sawtooth_amplitude(hist_src, obs_dt_src)
    tau0 = float(np.quantile(a_clean, clean_quantile))
    rng = np.random.default_rng(seed)
    h_jit = hist_src + rng.normal(0.0, float(synth_jitter_m), size=hist_src.shape)
    h_jit = h_jit - h_jit[:, -1:, :]
    dt_t = torch.as_tensor(obs_dt_src, dtype=torch.float64)
    fut_t = torch.as_tensor(fut_s_src, dtype=torch.float64)
    best_t1, best_loss = 0.15, float("inf")
    for t1 in (0.05, 0.10, 0.15, 0.25):
        hc, _, _ = apply_sawtooth_ols_prefilter(hist_src, obs_dt_src, tau0, t1)
        hj, _, _ = apply_sawtooth_ols_prefilter(h_jit, obs_dt_src, tau0, t1)
        ec = np.linalg.norm(compute_zigzag_inertial_anchor(torch.from_numpy(hc), dt_t, fut_t)["disp_world"].numpy() - truth_src, axis=-1).mean()
        ej = np.linalg.norm(compute_zigzag_inertial_anchor(torch.from_numpy(hj), dt_t, fut_t)["disp_world"].numpy() - truth_src, axis=-1).mean()
        loss = 0.5 * float(ec + ej)
        if loss < best_loss:
            best_loss, best_t1 = loss, float(t1)
    return tau0, best_t1
