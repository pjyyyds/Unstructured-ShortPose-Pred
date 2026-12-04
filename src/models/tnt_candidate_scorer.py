"""Wave 42A: TNT-inspired 6-candidate oracle error decomposition & lightweight OOF scorer.

References:
  Zhao et al., "TNT: Target-driveN Trajectory Prediction," CoRL (PMLR v155), 2021.

Strictly separates:
  1. Future-GT oracle min-ADE/FDE diagnostics ({Actual} U {6 Slots} U {CV}) used ONLY
     to quantify selection vs. CV-retention vs. candidate-generation headroom.
  2. A causal t<=t0 lightweight candidate scorer trained strictly on inner OOF folds and
     evaluated by the single trajectory it actually selects on held-out sites/recordings.
"""
from __future__ import annotations

import numpy as np


def _traj_ade_fde(cand: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """cand: (N, K, T, 2) or (N, T, 2); truth: (N, T, 2)."""
    if cand.ndim == 3:
        d = np.linalg.norm(cand - truth, axis=-1)
        return d.mean(axis=-1), d[:, -1]
    d = np.linalg.norm(cand - truth[:, None, :, :], axis=-1)
    return d.mean(axis=-1), d[:, :, -1]


def decompose_candidate_oracle_headroom(
    actual_out: np.ndarray,
    cand_6: np.ndarray,
    cv_last2: np.ndarray,
    cv_5pt: np.ndarray,
    truth: np.ndarray,
) -> dict[str, np.ndarray]:
    """Per-window 3-tier oracle diagnostic decomposition (uses future GT; diagnostic ONLY)."""
    n = len(truth)
    idx_n = np.arange(n)
    ade_act, fde_act = _traj_ade_fde(actual_out, truth)

    pool_7 = np.concatenate([actual_out[:, None], cand_6], axis=1)  # 0=actual, 1..6=slots 0..5
    ade_7, fde_7 = _traj_ade_fde(pool_7, truth)
    best7 = np.argmin(ade_7, axis=1)
    ade_o6, fde_o6 = ade_7[idx_n, best7], fde_7[idx_n, best7]

    pool_8 = np.concatenate([pool_7, cv_last2[:, None]], axis=1)  # 7=Last-2 CV
    ade_8, fde_8 = _traj_ade_fde(pool_8, truth)
    best8 = np.argmin(ade_8, axis=1)
    ade_o6_cv2, fde_o6_cv2 = ade_8[idx_n, best8], fde_8[idx_n, best8]

    pool_9 = np.concatenate([pool_8, cv_5pt[:, None]], axis=1)  # 8=5-pt OLS CV
    ade_9, fde_9 = _traj_ade_fde(pool_9, truth)
    best9 = np.argmin(ade_9, axis=1)
    ade_o6_cv25, fde_o6_cv25 = ade_9[idx_n, best9], fde_9[idx_n, best9]

    return {
        "actual_ade": ade_act,
        "actual_fde": fde_act,
        "oracle_out_plus_6_ade": ade_o6,
        "oracle_out_plus_6_fde": fde_o6,
        "oracle_out_plus_6_best_idx": best7,
        "oracle_out_plus_6_plus_last2cv_ade": ade_o6_cv2,
        "oracle_out_plus_6_plus_last2cv_fde": fde_o6_cv2,
        "oracle_out_plus_6_plus_last2cv_best_idx": best8,
        "oracle_out_plus_6_plus_bothcv_ade": ade_o6_cv25,
        "oracle_out_plus_6_plus_bothcv_fde": fde_o6_cv25,
        "internal_selection_gap_ade": ade_act - ade_o6,
        "extra_last2cv_gap_ade": ade_o6 - ade_o6_cv2,
        "slot_beats_actual_by_2cm": (ade_act - ade_o6) >= 0.02,
        "cv2_beats_pool7_by_2cm": (ade_o6 - ade_o6_cv2) >= 0.02,
    }


def build_tnt_candidate_features(
    cand_pool: np.ndarray,
    prior_logits: np.ndarray,
    hist: np.ndarray,
    obs_dt: np.ndarray,
    fut_s: np.ndarray,
    cv_last2: np.ndarray,
    cv_5pt: np.ndarray,
    edges: np.ndarray | None = None,
    is_car: np.ndarray | None = None,
    nbr_mask: np.ndarray | None = None,
    pose_lat_odd: np.ndarray | None = None,
    is_cv_slot_mask: np.ndarray | None = None,
    pose_lr_cues: np.ndarray | None = None,
    is_actual_slot_mask: np.ndarray | None = None,
    u_ref_fwd: np.ndarray | None = None,
) -> np.ndarray:
    """Build strictly causal O(2)-invariant candidate features at t0 (12-D legacy or 19-D with parity + 5f PoseLR)."""
    n, m, tf, _ = cand_pool.shape
    h = np.asarray(hist, dtype=np.float64)
    dt = np.maximum(np.asarray(obs_dt, dtype=np.float64), 1e-4)
    ts = np.asarray(fut_s, dtype=np.float64)
    p0 = h[:, -1:, :]
    diffs = h[:, 1:] - h[:, :-1]
    vels = diffs / dt[:, :, None]
    v_last = vels[:, -1]
    v_spd = np.linalg.norm(v_last, axis=-1, keepdims=True)
    u_fwd = (
        np.where(v_spd > 1e-4, v_last / np.maximum(v_spd, 1e-4), 0.0)
        if u_ref_fwd is None
        else np.asarray(u_ref_fwd, dtype=np.float64)
    )
    u_left = np.stack([-u_fwd[:, 1], u_fwd[:, 0]], axis=-1)

    path_len = np.linalg.norm(diffs, axis=-1).sum(axis=1)
    low_env = np.exp(-((path_len / 0.55) ** 2))
    if h.shape[1] >= 3:
        dv_h = vels[:, 1:] - vels[:, :-1]
        vm_h = vels.mean(axis=1, keepdims=True)
        r_rough = np.clip(
            (np.sum(dv_h ** 2, axis=(1, 2)) + 1e-8) / (2.0 * np.sum((vels - vm_h) ** 2, axis=(1, 2)) + 1e-8),
            0.0,
            4.0,
        )
        vp = vels[:, -2]
        denom_y = np.maximum(np.linalg.norm(vp, axis=-1) * v_spd[:, 0], 1e-4)
        yaw_signed = np.clip((vp[:, 0] * v_last[:, 1] - vp[:, 1] * v_last[:, 0]) / denom_y, -1.0, 1.0)
    else:
        r_rough = np.ones(n, dtype=np.float64)
        yaw_signed = np.zeros(n, dtype=np.float64)

    lg = prior_logits - prior_logits.max(axis=1, keepdims=True)
    log_pi = lg - np.log(np.maximum(np.exp(lg).sum(axis=1, keepdims=True), 1e-12))

    div_cv2_ade = np.linalg.norm(cand_pool - cv_last2[:, None], axis=-1).mean(axis=-1)
    div_cv2_fde = np.linalg.norm(cand_pool[:, :, -1] - cv_last2[:, None, -1], axis=-1)
    div_cv5_ade = np.linalg.norm(cand_pool - cv_5pt[:, None], axis=-1).mean(axis=-1)

    # Pairwise candidate Weiszfeld/TNT centrality
    pw = np.linalg.norm(cand_pool[:, :, None] - cand_pool[:, None, :], axis=-1).mean(axis=-1)
    centrality = -pw.mean(axis=-1)

    disp_end = cand_pool[:, :, -1] - p0
    lat_end = np.einsum("nmk,nk->nm", disp_end, u_left)
    lon_end = np.einsum("nmk,nk->nm", disp_end, u_fwd)
    # Product of two O(2)-odd quantities -> strictly O(2)-even invariant!
    yaw_align = yaw_signed[:, None] * np.tanh(lat_end / 0.80)
    pose_odd = np.zeros(n, dtype=np.float64) if pose_lat_odd is None else np.asarray(pose_lat_odd, dtype=np.float64)
    pose_align = pose_odd[:, None] * np.tanh(lat_end / 0.80)

    car_pen = np.zeros((n, m), dtype=np.float64)
    car_urg = np.zeros(n, dtype=np.float64)
    if edges is not None and is_car is not None and nbr_mask is not None:
        cm = (np.asarray(is_car) > 0.5) & (np.asarray(nbr_mask) > 0.5)
        if np.any(cm):
            dp = np.asarray(edges[:, :, 0:2], dtype=np.float64)
            dv = np.asarray(edges[:, :, 2:4], dtype=np.float64)
            v_nbr = v_last[:, None, :] + dv
            # Extrapolated car world trajectory: (N, K_nbr, T, 2)
            p_car = p0[:, None, :, :] + dp[:, :, None, :] + ts[:, None, :, None] * v_nbr[:, :, None, :]
            d_cm = np.linalg.norm(cand_pool[:, :, None, :, :] - p_car[:, None, :, :, :], axis=-1).min(axis=-1)
            pen_j = np.where(cm[:, None, :], np.exp(-((d_cm / 1.50) ** 2)), 0.0)
            car_pen = pen_j.max(axis=-1)
            dist0 = np.where(cm, np.maximum(np.linalg.norm(dp, axis=-1), 1e-3), 99.0)
            vrad0 = np.where(cm, -(dp * dv).sum(axis=-1) / dist0, 0.0)
            ttc0 = np.where(vrad0 > 0.05, dist0 / np.maximum(vrad0, 0.05), 99.0)
            car_urg = np.exp(-ttc0.min(axis=1) / 4.0) * (ttc0.min(axis=1) <= 6.0)

    cv_m = np.zeros(m, dtype=np.float64) if is_cv_slot_mask is None else np.asarray(is_cv_slot_mask, dtype=np.float64)
    cv_low = cv_m[None, :] * low_env[:, None]
    cv_rough = cv_m[None, :] * np.tanh(r_rough[:, None] / 1.5)
    stop_car = (-np.tanh(lon_end / 1.50)) * car_urg[:, None]

    base_12 = np.stack(
        [
            log_pi,
            -div_cv2_ade,
            -div_cv2_fde,
            -div_cv5_ade,
            centrality,
            np.abs(lat_end),
            yaw_align,
            pose_align,
            -car_pen,
            stop_car,
            cv_low,
            cv_rough,
        ],
        axis=-1,
    )
    if pose_lr_cues is None and is_actual_slot_mask is None:
        return base_12

    disp_mid = cand_pool[:, :, max(tf // 2 - 1, 0)] - p0
    lat_mid = np.einsum("nmk,nk->nm", disp_mid, u_left)
    lr = np.zeros((n, 5), dtype=np.float64) if pose_lr_cues is None else np.asarray(pose_lr_cues, dtype=np.float64)
    th_end = np.tanh(lat_end / 0.80)
    th_mid = np.tanh(lat_mid / 0.45)
    act_m = np.zeros(m, dtype=np.float64) if is_actual_slot_mask is None else np.asarray(is_actual_slot_mask, dtype=np.float64)
    extra = np.stack(
        [
            lr[:, 0:1] * th_end,
            lr[:, 1:2] * th_mid,
            lr[:, 2:3] * th_mid,
            lr[:, 3:4] * th_end,
            lr[:, 4:5] * th_end,
            act_m[None, :] * low_env[:, None],
            np.broadcast_to(act_m[None, :], (n, m)),
        ],
        axis=-1,
    )
    return np.concatenate([base_12, extra], axis=-1)


def _build_slot_indicator_basis(
    n: int,
    m: int,
    symmetric_turn_pair: tuple[int, int] | None = None,
) -> np.ndarray:
    """Build slot-intercept indicators; optionally tie Turn-L & Turn-R intercepts for exact O(2) parity."""
    if symmetric_turn_pair is None:
        return np.broadcast_to(np.eye(m, dtype=np.float64)[None, :, :-1], (n, m, m - 1))
    il, ir = int(symmetric_turn_pair[0]), int(symmetric_turn_pair[1])
    cols = []
    for k in range(m - 1):
        if k == ir:
            continue
        v = np.zeros(m, dtype=np.float64)
        if k == il:
            v[il] = 1.0
            v[ir] = 1.0
        else:
            v[k] = 1.0
        cols.append(v)
    mat = np.stack(cols, axis=-1) if cols else np.zeros((m, 0), dtype=np.float64)
    return np.broadcast_to(mat[None, :, :], (n, m, mat.shape[-1]))


def _fit_softmin_ridge_weights(
    feat: np.ndarray,
    ade_cand: np.ndarray,
    w_win: np.ndarray,
    tau: float = 0.08,
    l2_reg: float = 1.0,
    n_iter: int = 35,
    symmetric_turn_pair: tuple[int, int] | None = None,
) -> dict[str, np.ndarray | float | tuple[int, int] | None]:
    """Fit linear + slot-bias multinomial softmin scorer via damped Newton steps."""
    n, m, d = feat.shape
    xc = feat - feat.mean(axis=1, keepdims=True)
    scale = np.maximum(xc.std(axis=(0, 1)), 0.05)
    xz = np.clip(xc / scale[None, None, :], -4.0, 4.0)
    eye_m = _build_slot_indicator_basis(n, m, symmetric_turn_pair=symmetric_turn_pair)
    design = np.concatenate([xz, eye_m], axis=-1)
    p_dim = design.shape[-1]

    rel_err = ade_cand - ade_cand.min(axis=1, keepdims=True)
    q = np.exp(-rel_err / max(float(tau), 1e-3))
    q = q / np.maximum(q.sum(axis=1, keepdims=True), 1e-12)

    wn = w_win / np.maximum(w_win.mean(), 1e-8)
    theta = np.zeros(p_dim, dtype=np.float64)
    pen = np.eye(p_dim, dtype=np.float64) * (float(l2_reg) * float(n))

    for _ in range(n_iter):
        s = np.einsum("nmp,p->nm", design, theta)
        s = s - s.max(axis=1, keepdims=True)
        p = np.exp(np.clip(s, -30.0, 0.0))
        p = p / np.maximum(p.sum(axis=1, keepdims=True), 1e-12)
        diff = (p - q) * wn[:, None]
        grad = np.einsum("nmp,nm->p", design, diff) + pen @ theta
        # Fisher block-diagonal expectation E[(x - x_bar)(x - x_bar)^T]
        x_bar = np.einsum("nm,nmp->np", p, design)
        x_til = design - x_bar[:, None, :]
        wx = x_til * np.sqrt(np.maximum(p * wn[:, None], 1e-8))[:, :, None]
        hess = np.einsum("nmp,nmq->pq", wx, wx) + pen
        step = np.linalg.solve(hess, grad)
        theta = theta - step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return {
        "scale": scale,
        "theta": theta,
        "tau": float(tau),
        "l2_reg": float(l2_reg),
        "symmetric_turn_pair": symmetric_turn_pair,
    }


def predict_tnt_scorer_top1(
    feat: np.ndarray,
    cand_pool: np.ndarray,
    model: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select ONE trajectory per window via argmax_m score(x_i, Y_{i,m})."""
    n, m, _ = feat.shape
    xc = feat - feat.mean(axis=1, keepdims=True)
    scale = np.asarray(model["scale"], dtype=np.float64)
    theta = np.asarray(model["theta"], dtype=np.float64)
    xz = np.clip(xc / scale[None, None, :], -4.0, 4.0)
    eye_m = _build_slot_indicator_basis(n, m, symmetric_turn_pair=model.get("symmetric_turn_pair", None))
    design = np.concatenate([xz, eye_m], axis=-1)
    scores = np.einsum("nmp,p->nm", design, theta)
    best_idx = np.argmax(scores, axis=1)
    sel_traj = cand_pool[np.arange(n), best_idx]
    return sel_traj, best_idx, scores


def fit_oof_tnt_lightweight_scorer(
    feat_oof: np.ndarray,
    cand_pool_oof: np.ndarray,
    truth_oof: np.ndarray,
    grp_oof: np.ndarray,
) -> dict:
    """Tune (tau, l2_reg) by inner leave-one-group-out CV on actual argmax-1 ADE, then refit on all source OOF."""
    ade_oof, _ = _traj_ade_fde(cand_pool_oof, truth_oof)
    ug = sorted(set(np.asarray(grp_oof).tolist()))
    w_win = np.ones(len(truth_oof), dtype=np.float64)
    if len(ug) >= 2:
        for g in ug:
            mg = grp_oof == g
            if np.any(mg):
                w_win[mg] = len(truth_oof) / (float(len(ug)) * float(mg.sum()))

    best_cfg = (0.08, 2.0)
    best_cv = float("inf")
    if len(ug) >= 2:
        for tau in (0.04, 0.08, 0.15):
            for l2 in (0.5, 2.0, 8.0):
                val_ade = np.zeros(len(truth_oof), dtype=np.float64)
                for g in ug:
                    va = grp_oof == g
                    tr = ~va
                    md = _fit_softmin_ridge_weights(feat_oof[tr], ade_oof[tr], w_win[tr], tau=tau, l2_reg=l2)
                    _, ix, _ = predict_tnt_scorer_top1(feat_oof[va], cand_pool_oof[va], md)
                    val_ade[va] = ade_oof[va][np.arange(va.sum()), ix]
                gm = float(np.mean([val_ade[grp_oof == g].mean() for g in ug]))
                sc = 0.5 * gm + 0.5 * float(val_ade.mean())
                if sc + 1e-7 < best_cv:
                    best_cv, best_cfg = sc, (tau, l2)

    final_md = _fit_softmin_ridge_weights(feat_oof, ade_oof, w_win, tau=best_cfg[0], l2_reg=best_cfg[1])
    final_md["inner_cv_ade"] = float(best_cv) if np.isfinite(best_cv) else float(ade_oof.min(axis=1).mean())
    return final_md


def predict_tnt_parity_top1(
    feat: np.ndarray,
    cand_pool: np.ndarray,
    model: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select ONE trajectory from Pool-7 ({Actual} U {6 Slots}) or Pool-8 (+CV) with inner-OOF anchor margin."""
    _, _, scores = predict_tnt_scorer_top1(feat, cand_pool, model)
    adj = scores.copy()
    adj[:, 0] += float(model.get("actual_anchor_margin", 0.0))
    cv_idx = model.get("cv_slot_idx", None)
    if cv_idx is not None and 0 <= int(cv_idx) < adj.shape[1]:
        adj[:, int(cv_idx)] -= float(model.get("cv_extra_margin", 0.0))
    best_idx = np.argmax(adj, axis=1)
    sel_traj = cand_pool[np.arange(len(cand_pool)), best_idx]
    return sel_traj, best_idx, adj


def fit_oof_tnt_parity_scorer(
    feat_oof: np.ndarray,
    cand_pool_oof: np.ndarray,
    truth_oof: np.ndarray,
    grp_oof: np.ndarray,
    allow_anchor_margin: bool = True,
    cv_slot_idx: int | None = None,
    symmetric_turn_pair: tuple[int, int] | None = None,
) -> dict:
    """Fit parity-pool scorer ({Actual_0} U {Slots 1..6} [U {CV_7}]) via inner LOLO CV on source OOF only."""
    ade_oof, _ = _traj_ade_fde(cand_pool_oof, truth_oof)
    ug = sorted(set(np.asarray(grp_oof).tolist()))
    w_win = np.ones(len(truth_oof), dtype=np.float64)
    if len(ug) >= 2:
        for g in ug:
            mg = grp_oof == g
            if np.any(mg):
                w_win[mg] = len(truth_oof) / (float(len(ug)) * float(mg.sum()))

    margins = (0.0, 0.08, 0.22, 0.50, 1.10, 2.50) if allow_anchor_margin else (0.0,)
    cv_pens = (0.0, 0.25, 0.80) if (allow_anchor_margin and cv_slot_idx is not None) else (0.0,)
    best_cfg = (0.08, 2.0, 0.0, 0.0)
    best_cv = float("inf")
    if len(ug) >= 2:
        for tau in (0.04, 0.08, 0.15):
            for l2 in (0.5, 2.0, 8.0):
                fold_scores = np.zeros((len(truth_oof), cand_pool_oof.shape[1]), dtype=np.float64)
                for g in ug:
                    va = grp_oof == g
                    md = _fit_softmin_ridge_weights(
                        feat_oof[~va], ade_oof[~va], w_win[~va],
                        tau=tau, l2_reg=l2, symmetric_turn_pair=symmetric_turn_pair,
                    )
                    _, _, sc_v = predict_tnt_scorer_top1(feat_oof[va], cand_pool_oof[va], md)
                    fold_scores[va] = sc_v
                for am in margins:
                    for cp in cv_pens:
                        adj = fold_scores.copy()
                        adj[:, 0] += am
                        if cv_slot_idx is not None:
                            adj[:, int(cv_slot_idx)] -= cp
                        ix = np.argmax(adj, axis=1)
                        val_ade = ade_oof[np.arange(len(truth_oof)), ix]
                        gm = float(np.mean([val_ade[grp_oof == g].mean() for g in ug]))
                        sc = 0.5 * gm + 0.5 * float(val_ade.mean())
                        if sc + 1e-7 < best_cv:
                            best_cv, best_cfg = sc, (tau, l2, am, cp)

    final_md = _fit_softmin_ridge_weights(
        feat_oof, ade_oof, w_win,
        tau=best_cfg[0], l2_reg=best_cfg[1], symmetric_turn_pair=symmetric_turn_pair,
    )
    final_md["actual_anchor_margin"] = float(best_cfg[2])
    final_md["cv_extra_margin"] = float(best_cfg[3])
    final_md["cv_slot_idx"] = cv_slot_idx
    final_md["inner_cv_ade"] = float(best_cv) if np.isfinite(best_cv) else float(ade_oof[:, 0].mean())
    return final_md
