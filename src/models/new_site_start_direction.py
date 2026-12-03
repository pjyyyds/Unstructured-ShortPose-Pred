"""Wave 40: Locked causal start-screening & end-to-end pre-onset start + <=45 deg direction evaluation.

Implements strict two-stage separation on held-out JRDB recordings:
  1. History-only enrollment (t <= t0): proxy reappearance / missing-joint / foreground-ray emergence + causal speed <= 0.20 m/s,
     with per-actor non-overlapping bout deduplication and yield-per-hour accounting.
  2. Source-only fitting & 5% non-starter OOF FPR calibration, evaluated on the 3 held-out JRDB recordings
     (both pooled and stratified by train-location overlap vs. distinct location) with exact Clopper-Pearson
     binomial 95% CIs alongside recording-clustered bootstrap intervals.
"""
from __future__ import annotations

import math
import numpy as np


def compute_initial_start_direction(
    truth_rel: np.ndarray,
    onset_idx: np.ndarray,
    y_start: np.ndarray,
    dt: float,
    target_window_s: float = 0.60,
    min_disp_m: float = 0.30,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute true initial unit ground heading over ~0.6-0.8s after start onset (>= 0.30 m)."""
    n, tf, _ = truth_rel.shape
    n_steps = max(int(round(target_window_s / dt)), 1)
    u_true = np.zeros((n, 2), dtype=np.float64)
    measurable = np.zeros(n, dtype=bool)

    for i in range(n):
        if not bool(y_start[i]) or int(onset_idx[i]) < 0:
            continue
        k0 = int(onset_idx[i])
        k_end = k0 + n_steps - 1
        if k_end >= tf:
            continue
        p_prev = np.zeros(2, dtype=np.float64) if k0 == 0 else truth_rel[i, k0 - 1]
        disp = truth_rel[i, k_end] - p_prev
        mag = float(np.linalg.norm(disp))
        if mag >= min_disp_m:
            u_true[i] = disp / mag
            measurable[i] = True
    return u_true, measurable


def build_causal_start_features(
    history: np.ndarray,
    boxes_2d: np.ndarray | None,
    edges: np.ndarray | None,
    nbr_mask: np.ndarray | None,
    bio_even: np.ndarray | None,
    pose_vec_world: np.ndarray | None,
    quality: np.ndarray | None,
    m_pose: np.ndarray | None,
    dt: float,
    include_pose: bool,
) -> np.ndarray:
    """Strictly causal O(2)-invariant features at t0 for Motion-Only vs. 5-Frame Pose start models."""
    h = np.asarray(history, dtype=np.float64)
    n, t_obs, _ = h.shape
    diffs = np.diff(h, axis=1)
    step_spds = np.linalg.norm(diffs, axis=-1) / max(dt, 1e-4)
    v_last = step_spds[:, -1]
    v_mean = step_spds.mean(axis=1)
    v_acc = (step_spds[:, -1] - step_spds[:, 0]) if step_spds.shape[1] >= 2 else np.zeros(n)
    d_net = np.linalg.norm(h[:, -1] - h[:, 0], axis=-1)

    if boxes_2d is not None:
        bx = np.asarray(boxes_2d, dtype=np.float64)
        bh_last = np.log(np.maximum(bx[:, -1, 3], 10.0) / 100.0)
        bh_rel = (bx[:, -1, 3] - bx[:, 0, 3]) / np.maximum(bx[:, 0, 3], 10.0)
        aspect = bx[:, -1, 2] / np.maximum(bx[:, -1, 3], 10.0)
    else:
        bh_last, bh_rel, aspect = np.zeros(n), np.zeros(n), np.full(n, 0.4)

    if edges is not None and nbr_mask is not None:
        ed = np.asarray(edges, dtype=np.float64)
        nm = np.asarray(nbr_mask, dtype=np.float64) > 0.5
        dist = np.where(nm, np.linalg.norm(ed[:, :, 0:2], axis=-1), 99.0)
        min_d = np.exp(-dist.min(axis=1) / 3.0)
        v_rad = np.where(nm, -(ed[:, :, 0:2] * ed[:, :, 2:4]).sum(axis=-1) / np.maximum(dist, 1e-4), 0.0)
        max_vrad = np.clip(v_rad.max(axis=1), 0.0, 4.0)
    else:
        min_d, max_vrad = np.zeros(n), np.zeros(n)

    base = np.column_stack([v_last, v_mean, v_acc, d_net, bh_last, bh_rel, aspect, min_d, max_vrad])
    if not include_pose:
        return base

    mp = np.zeros(n, dtype=np.float64) if m_pose is None else np.asarray(m_pose, dtype=np.float64).clip(0.0, 1.0)
    be = np.zeros((n, 5, 11), dtype=np.float64) if bio_even is None else np.asarray(bio_even, dtype=np.float64)
    pv = np.zeros((n, 5, 2, 2), dtype=np.float64) if pose_vec_world is None else np.asarray(pose_vec_world, dtype=np.float64)
    qv = np.zeros((n, 4), dtype=np.float64) if quality is None else np.asarray(quality, dtype=np.float64)

    be_mean = be[:, :, :5].mean(axis=1) * mp[:, None]
    be_rate = np.abs(be[:, -2:, 5:9]).mean(axis=1) * mp[:, None]
    cor_norm = np.linalg.norm(pv[:, :, 0, :], axis=-1).mean(axis=1) * mp
    lean_norm = np.linalg.norm(pv[:, :, 1, :], axis=-1).mean(axis=1) * mp
    cor_chg = np.linalg.norm(pv[:, -1, 0, :] - pv[:, 0, 0, :], axis=-1) * mp
    pose_blk = np.column_stack([mp, qv[:, 0], qv[:, 1], be_mean, be_rate, cor_norm, lean_norm, cor_chg])
    return np.column_stack([base, pose_blk])


def fit_balanced_logistic_start(
    x: np.ndarray, y: np.ndarray, grp: np.ndarray, l2_reg: float = 0.25, n_iter: int = 40
) -> dict[str, np.ndarray]:
    """IRLS ridge-penalized logistic regression with location & class balancing."""
    ug = sorted(set(grp.tolist()))
    yb = y.astype(bool)
    w = np.zeros(len(y), dtype=np.float64)
    for g in ug:
        mg = grp == g
        for cls in (False, True):
            mc = mg & (yb == cls)
            if mc.any():
                w[mc] = len(y) / (2.0 * max(len(ug), 1) * float(mc.sum()))
    if w.sum() <= 0:
        w = np.ones(len(y), dtype=np.float64)
    w = w * (len(y) / w.sum())
    mean = (w[:, None] * x).sum(axis=0) / len(y)
    var = (w[:, None] * ((x - mean) ** 2)).sum(axis=0) / len(y)
    scale = np.maximum(np.sqrt(var), 0.05)
    xz = np.clip((x - mean) / scale, -3.5, 3.5)
    xa = np.column_stack([np.ones(len(y), dtype=np.float64), xz])
    beta = np.zeros(xa.shape[1], dtype=np.float64)
    pen = np.diag([0.0] + [l2_reg * float(len(y))] * xz.shape[1])
    yf = yb.astype(np.float64)
    for _ in range(n_iter):
        eta = np.clip(xa @ beta, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-eta))
        s = np.maximum(p * (1.0 - p), 1e-5)
        ws = w * s
        grad = xa.T @ (w * (p - yf)) + pen @ beta
        hess = (xa * ws[:, None]).T @ xa + pen
        step = np.linalg.solve(hess, grad)
        beta = beta - step
        if float(np.max(np.abs(step))) < 1e-7:
            break
    return {"mean": mean, "scale": scale, "beta": beta}


def predict_logistic_prob(x: np.ndarray, model: dict) -> np.ndarray:
    mean = np.asarray(model["mean"], dtype=np.float64)
    scale = np.asarray(model["scale"], dtype=np.float64)
    beta = np.asarray(model["beta"], dtype=np.float64)
    xz = np.clip((x - mean) / scale, -3.5, 3.5)
    eta = np.clip(beta[0] + xz @ beta[1:], -25.0, 25.0)
    return 1.0 / (1.0 + np.exp(-eta))


def calibrate_source_lolo_fpr_thresholds(
    x: np.ndarray,
    y_start: np.ndarray,
    grp: np.ndarray,
    budgets: tuple[float, ...] = (0.03, 0.05, 0.10),
) -> tuple[dict[str, float], np.ndarray]:
    """Inner leave-one-location-out OOF threshold calibration on source non-starters."""
    ug = sorted(set(grp.tolist()))
    oof_p = np.zeros(len(y_start), dtype=np.float64)
    for g in ug:
        vm = grp == g
        tr = ~vm
        if not tr.any() or y_start[tr].sum() == 0:
            continue
        m_in = fit_balanced_logistic_start(x[tr], y_start[tr], grp[tr])
        oof_p[vm] = predict_logistic_prob(x[vm], m_in)
    neg_scores = np.sort(oof_p[~y_start.astype(bool)])
    thrs: dict[str, float] = {}
    for b in budgets:
        if len(neg_scores) == 0:
            thrs[f"fpr_{int(round(b*100)):02d}pct"] = 0.50
            continue
        max_fp = int(np.floor(b * len(neg_scores)))
        if max_fp <= 0:
            thr = float(neg_scores[-1]) + 1e-6
        else:
            thr = float(neg_scores[len(neg_scores) - max_fp - 1]) + 1e-9
        thrs[f"fpr_{int(round(b*100)):02d}pct"] = min(max(thr, 1e-4), 0.9999)
    return thrs, oof_p


def _direction_basis_vectors(
    history: np.ndarray,
    pose_vec_world: np.ndarray | None,
    m_pose: np.ndarray | None,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 4 O(2)-equivariant unit basis vectors (v_ols, v_last, f_cor, f_lean) at t0."""
    h = np.asarray(history, dtype=np.float64)
    n, t_obs, _ = h.shape
    rel_t = (np.arange(t_obs, dtype=np.float64) - (t_obs - 1.0)) * dt
    tc = rel_t - rel_t.mean()
    v_ols = ((tc[None, :, None] * (h - h.mean(axis=1, keepdims=True))).sum(axis=1)) / max(float((tc * tc).sum()), 1e-12)
    v_last = (h[:, -1] - h[:, -2]) / max(dt, 1e-4)

    mp = np.zeros(n, dtype=np.float64) if m_pose is None else np.asarray(m_pose, dtype=np.float64)
    pv = np.zeros((n, 5, 2, 2), dtype=np.float64) if pose_vec_world is None else np.asarray(pose_vec_world, dtype=np.float64)
    f_cor = pv[:, :, 0, :].mean(axis=1) * (mp > 0.5)[:, None]
    f_lean = pv[:, :, 1, :].mean(axis=1) * (mp > 0.5)[:, None]

    raw = [
        (v_ols, 0.05),
        (v_last, 0.05),
        (f_cor, 0.03),
        (f_lean, 0.02),
    ]
    basis = np.zeros((n, 4, 2), dtype=np.float64)
    active = np.zeros((n, 4), dtype=bool)
    for j, (vec, thr) in enumerate(raw):
        mag = np.linalg.norm(vec, axis=-1)
        ok = mag >= thr
        active[:, j] = ok
        basis[ok, j] = vec[ok] / mag[ok, None]
    return basis, active


def fit_o2_equivariant_direction_weights(
    history: np.ndarray,
    pose_vec_world: np.ndarray | None,
    m_pose: np.ndarray | None,
    u_true: np.ndarray,
    measurable: np.ndarray,
    grp: np.ndarray,
    dt: float,
    include_pose: bool,
    ridge: float = 0.10,
) -> np.ndarray:
    """Zero-intercept O(2)-equivariant scalar ridge regression onto true unit start direction."""
    basis, _ = _direction_basis_vectors(history, pose_vec_world, m_pose, dt)
    k = 4 if include_pose else 2
    m = measurable.astype(bool)
    if int(m.sum()) == 0:
        w_def = np.zeros(4, dtype=np.float64)
        w_def[0] = 1.0
        return w_def
    bm, um, gm = basis[m, :k, :], u_true[m], grp[m]
    ug = sorted(set(gm.tolist()))
    sw = np.zeros(len(um), dtype=np.float64)
    for g in ug:
        mg = gm == g
        sw[mg] = len(um) / (max(len(ug), 1) * float(mg.sum()))
    gram = np.zeros((k, k), dtype=np.float64)
    rhs = np.zeros(k, dtype=np.float64)
    for i in range(len(um)):
        bi = bm[i]  # (k, 2)
        gram += sw[i] * (bi @ bi.T)
        rhs += sw[i] * (bi @ um[i])
    coef = np.linalg.solve(gram + ridge * len(um) * np.eye(k), rhs)
    out = np.zeros(4, dtype=np.float64)
    out[:k] = coef
    return out


def predict_start_directions(
    history: np.ndarray,
    pose_vec_world: np.ndarray | None,
    m_pose: np.ndarray | None,
    coef_motion: np.ndarray,
    coef_pose: np.ndarray,
    dt: float,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Predict unit headings + non-abstention masks for slope, motion-ridge, pose-equiv, & fallback."""
    basis, active = _direction_basis_vectors(history, pose_vec_world, m_pose, dt)
    u_slope = basis[:, 0, :].copy()
    ok_slope = active[:, 0].copy()

    def _comb(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = np.einsum("nkj,k->nj", basis, c)
        mag = np.linalg.norm(v, axis=-1)
        ok = mag >= 0.10
        u = np.zeros_like(v)
        u[ok] = v[ok] / mag[ok, None]
        return u, ok

    u_mot, ok_mot = _comb(coef_motion)
    u_pos, ok_pos = _comb(coef_pose)
    # Pose-only fallback strictly when 5-point/chord slope abstains (< 0.05 m/s)
    c_only_pose = np.array([0.0, 0.0, coef_pose[2], coef_pose[3]], dtype=np.float64)
    if np.linalg.norm(c_only_pose) < 1e-8:
        c_only_pose = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    u_po_only, ok_po_only = _comb(c_only_pose)
    u_fb = np.where(ok_slope[:, None], u_slope, u_po_only)
    ok_fb = ok_slope | ok_po_only
    return {
        "slope_baseline": (u_slope, ok_slope),
        "motion_ridge": (u_mot, ok_mot),
        "pose_equivariant": (u_pos, ok_pos),
        "slope_then_pose_fallback": (u_fb, ok_fb),
    }


def _binom_cdf_le(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    lp = math.log(p)
    lq = math.log1p(-p)
    lg_n = math.lgamma(n + 1)
    tot = 0.0
    for j in range(0, k + 1):
        tot += math.exp(lg_n - math.lgamma(j + 1) - math.lgamma(n - j + 1) + j * lp + (n - j) * lq)
    return min(max(tot, 0.0), 1.0)


def _exact_clopper_pearson_ci(num_n: int, den_n: int, alpha: float = 0.05) -> list[float] | None:
    """Exact two-sided Clopper-Pearson binomial (1 - alpha) confidence interval."""
    if den_n <= 0:
        return None
    half = 0.5 * alpha
    if num_n <= 0:
        lo = 0.0
    else:
        a, b = 0.0, 1.0
        for _ in range(56):
            mid = 0.5 * (a + b)
            if 1.0 - _binom_cdf_le(num_n - 1, den_n, mid) < half:
                a = mid
            else:
                b = mid
        lo = 0.5 * (a + b)
    if num_n >= den_n:
        hi = 1.0
    else:
        a, b = 0.0, 1.0
        for _ in range(56):
            mid = 0.5 * (a + b)
            if _binom_cdf_le(num_n, den_n, mid) > half:
                a = mid
            else:
                b = mid
        hi = 0.5 * (a + b)
    return [float(lo), float(hi)]


def _cluster_boot_rate_ci(
    num_mask: np.ndarray, den_mask: np.ndarray, rec_ids: np.ndarray, n_boot: int = 10000, seed: int = 2026
) -> dict[str, float | int | bool | list[float] | None]:
    den_n = int(den_mask.sum())
    num_n = int((num_mask & den_mask).sum())
    if den_n == 0:
        return {
            "num": 0, "den": 0, "rate": None, "ci95": None,
            "exact_binomial_ci95": None, "n_contributing_recordings": 0,
            "cluster_boot_degenerate_small_clusters": True,
        }
    pt = float(num_n) / float(den_n)
    exact_ci = _exact_clopper_pearson_ci(num_n, den_n)
    urecs = sorted(set(rec_ids.tolist()))
    by_r = [(int((num_mask & den_mask & (rec_ids == r)).sum()), int((den_mask & (rec_ids == r)).sum())) for r in urecs]
    n_contrib = int(sum(1 for _, d in by_r if d > 0))
    if len(urecs) < 2 or n_contrib < 2:
        return {
            "num": num_n, "den": den_n, "rate": pt, "ci95": None,
            "exact_binomial_ci95": exact_ci, "n_contributing_recordings": n_contrib,
            "cluster_boot_degenerate_small_clusters": True,
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(urecs), size=(n_boot, len(urecs)))
    arr = np.asarray(by_r, dtype=np.float64)
    nums = arr[idx, 0].sum(axis=1)
    dens = arr[idx, 1].sum(axis=1)
    valid = dens > 0
    if not valid.any():
        return {
            "num": num_n, "den": den_n, "rate": pt, "ci95": None,
            "exact_binomial_ci95": exact_ci, "n_contributing_recordings": n_contrib,
            "cluster_boot_degenerate_small_clusters": True,
        }
    vals = nums[valid] / dens[valid]
    c_lo, c_hi = float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
    return {
        "num": num_n,
        "den": den_n,
        "rate": pt,
        "ci95": [c_lo, c_hi],
        "exact_binomial_ci95": exact_ci,
        "n_contributing_recordings": n_contrib,
        "cluster_boot_degenerate_small_clusters": bool(n_contrib < 4 or (c_lo == c_hi)),
    }


def _cluster_boot_paired_diff_ci(
    hit_a: np.ndarray, hit_b: np.ndarray, den_mask: np.ndarray, rec_ids: np.ndarray, n_boot: int = 10000, seed: int = 2026
) -> dict[str, float | int | None]:
    den_n = int(den_mask.sum())
    if den_n == 0:
        return {"den": 0, "diff_rate": None, "ci95": None}
    diff_arr = (hit_a.astype(np.float64) - hit_b.astype(np.float64)) * den_mask.astype(np.float64)
    pt = float(diff_arr.sum()) / float(den_n)
    urecs = sorted(set(rec_ids.tolist()))
    if len(urecs) < 2:
        return {"den": den_n, "diff_rate": pt, "ci95": None}
    by_r = [(float(diff_arr[rec_ids == r].sum()), float(den_mask[rec_ids == r].sum())) for r in urecs]
    rng = np.random.default_rng(seed + 17)
    idx = rng.integers(0, len(urecs), size=(n_boot, len(urecs)))
    arr = np.asarray(by_r, dtype=np.float64)
    nums = arr[idx, 0].sum(axis=1)
    dens = arr[idx, 1].sum(axis=1)
    valid = dens > 0
    if not valid.any():
        return {"den": den_n, "diff_rate": pt, "ci95": None}
    vals = nums[valid] / dens[valid]
    return {"den": den_n, "diff_rate": pt, "ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]}


def evaluate_end_to_end_start_and_direction(
    alarm_fire: np.ndarray,
    u_pred: np.ndarray,
    dir_answered: np.ndarray,
    y_start: np.ndarray,
    onset_idx: np.ndarray,
    u_true: np.ndarray,
    dir_measurable: np.ndarray,
    rec_ids: np.ndarray,
    dt: float,
    angle_tol_deg: float = 45.0,
) -> dict:
    """Compute all 4 end-to-end metrics with recording-clustered 95% CIs."""
    ys = y_start.astype(bool)
    non_s = ~ys
    # At decision t0=0, any alarm on a true starter with onset_idx >= 0 fires strictly pre-onset
    lead_ms = (onset_idx.astype(np.float64) + 1.0) * dt * 1000.0
    pre_onset_hit = alarm_fire.astype(bool) & ys & (onset_idx >= 0)
    fp_mask = alarm_fire.astype(bool) & non_s

    cos_sim = np.clip((u_pred * u_true).sum(axis=-1), -1.0, 1.0)
    ang_deg = np.rad2deg(np.arccos(cos_sim))
    dir_ok_45 = dir_answered.astype(bool) & dir_measurable.astype(bool) & (ang_deg <= angle_tol_deg)
    dir_gt_90 = dir_answered.astype(bool) & dir_measurable.astype(bool) & (ang_deg > 90.0)
    joint_hit = pre_onset_hit & dir_ok_45

    ans_meas = dir_answered.astype(bool) & dir_measurable.astype(bool)
    hit_leads = lead_ms[pre_onset_hit]
    return {
        "n_episodes": int(len(ys)),
        "n_recordings": len(set(rec_ids.tolist())),
        "n_true_starts": int(ys.sum()),
        "n_measurable_dir_starts": int((ys & dir_measurable).sum()),
        "n_non_starters": int(non_s.sum()),
        "pre_onset_start_recall": _cluster_boot_rate_ci(pre_onset_hit, ys, rec_ids),
        "non_starter_false_alarm_rate": _cluster_boot_rate_ci(fp_mask, non_s, rec_ids),
        "lead_time_on_hits_ms": {
            "n_hits": int(len(hit_leads)),
            "mean_ms": float(hit_leads.mean()) if len(hit_leads) else None,
            "median_ms": float(np.median(hit_leads)) if len(hit_leads) else None,
        },
        "direction_only_on_measurable_starts": {
            "answered_count": int(ans_meas.sum()),
            "within_45deg_over_measurable": _cluster_boot_rate_ci(dir_ok_45, ys & dir_measurable, rec_ids),
            "gt_90deg_count": int(dir_gt_90.sum()),
            "mean_ang_err_deg_when_answered": float(ang_deg[ans_meas].mean()) if ans_meas.any() else None,
            "median_ang_err_deg_when_answered": float(np.median(ang_deg[ans_meas])) if ans_meas.any() else None,
        },
        "joint_pre_onset_and_within_45deg_over_all_starts": _cluster_boot_rate_ci(joint_hit, ys, rec_ids),
        "joint_pre_onset_and_within_45deg_over_measurable_starts": _cluster_boot_rate_ci(joint_hit, ys & dir_measurable, rec_ids),
        "_masks": {"pre_onset_hit": pre_onset_hit, "fp_mask": fp_mask, "joint_hit": joint_hit},
    }
