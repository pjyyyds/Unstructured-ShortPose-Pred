"""Wave 37: Fixed-predictor O(2)-invariant pose-trust observables & source-site calibration.

Isolates 'when to trust short-term pose' on a SINGLE frozen predictor without adding a new
network: compares (1) displacement-only weighting vs. (2) displacement + footpoint stability
+ multi-frame turn-direction consistency, with all weights fitted strictly on training sites.
"""
from __future__ import annotations

import numpy as np
import torch

from scripts.ppt_mainline_o2_models import local_frenet_with_pose


def compute_pose_trust_observables(
    history: np.ndarray | torch.Tensor,
    pose_vec_world: np.ndarray | torch.Tensor,
    m_pose: np.ndarray | torch.Tensor | None = None,
    bbox_h: np.ndarray | torch.Tensor | None = None,
) -> dict[str, np.ndarray]:
    """Compute strictly causal, O(2)-invariant (d_hist, s_foot, c_turn) per window."""
    h_t = torch.as_tensor(history, dtype=torch.float64)
    pv_t = torch.as_tensor(pose_vec_world, dtype=torch.float64)
    bsz, t_obs, _ = h_t.shape
    mp = np.ones(bsz, dtype=np.float64) if m_pose is None else np.asarray(m_pose, dtype=np.float64).clip(0.0, 1.0)

    diffs = h_t[:, 1:] - h_t[:, :-1]
    d_hist = torch.linalg.vector_norm(diffs, dim=-1).sum(dim=-1).cpu().numpy()
    chord_vec = h_t[:, -1] - h_t[:, 0]
    chord_len = torch.linalg.vector_norm(chord_vec, dim=-1).cpu().numpy()

    # 1. Footpoint stability s_foot in [0, 1]: coherent linear progression vs standing/de-occ jitter
    if t_obs >= 3:
        tau = torch.linspace(0.0, 1.0, steps=t_obs, dtype=torch.float64, device=h_t.device)[None, :, None]
        p_lin = h_t[:, :1] + tau * (h_t[:, -1:] - h_t[:, :1])
        rms_lin = torch.sqrt(torch.linalg.vector_norm(h_t - p_lin, dim=-1).square().mean(dim=-1)).cpu().numpy()
    else:
        rms_lin = np.zeros(bsz, dtype=np.float64)
    dir_eff = chord_len / (d_hist + 0.035)
    bh_pen = np.zeros(bsz, dtype=np.float64)
    if bbox_h is not None:
        bh = np.asarray(bbox_h, dtype=np.float64)
        if bh.ndim == 2 and bh.shape[1] >= 2:
            rel_dh = np.abs(np.diff(bh, axis=1)) / np.maximum(bh[:, 1:], 10.0)
            bh_pen = np.clip((rel_dh.max(axis=1) - 0.10) / 0.18, 0.0, 1.5)
    s_foot = np.clip(dir_eff * np.exp(-rms_lin / 0.08) * np.exp(-0.5 * bh_pen), 0.0, 1.0)

    # 2. Multi-frame turn-direction consistency c_turn in [0, 1] (strictly O(2)-invariant!)
    _, basis, _ = local_frenet_with_pose(h_t.float(), pv_t.float(), use_pose_backup=True)
    u_perp = basis.double()[:, :, 1]  # [B, 2]
    f_cor = pv_t[:, :, 0]  # [B, T_p, 2]
    lat_seq = torch.einsum("btk,bk->bt", f_cor, u_perp).cpu().numpy()
    r_lat = np.abs(lat_seq.sum(axis=1)) / (np.abs(lat_seq).sum(axis=1) + 1e-4)
    amp_lat = np.tanh(np.abs(lat_seq.mean(axis=1)) / 0.20)

    if f_cor.shape[1] >= 2:
        f0, f1 = f_cor[:, :-1], f_cor[:, 1:]
        cross_seq = (f0[..., 0] * f1[..., 1] - f0[..., 1] * f1[..., 0]).cpu().numpy()
        r_rot = np.abs(cross_seq.sum(axis=1)) / (np.abs(cross_seq).sum(axis=1) + 1e-4)
        amp_rot = np.tanh(np.abs(cross_seq.sum(axis=1)) / 0.15)
        c_turn = np.maximum(r_lat * amp_lat, r_rot * amp_rot) * mp
    else:
        c_turn = (r_lat * amp_lat) * mp
    return {
        "d_hist": d_hist.astype(np.float64),
        "s_foot": np.clip(s_foot, 0.0, 1.0).astype(np.float64),
        "c_turn": np.clip(c_turn, 0.0, 1.0).astype(np.float64),
    }


def apply_disp_only_pose_trust(
    p_nopose: np.ndarray, p_pose: np.ndarray, obs: dict[str, np.ndarray], cfg: dict[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    d = obs["d_hist"]
    w = np.where(d < float(cfg["d_thr"]), float(cfg["w_low"]), float(cfg["w_high"]))
    w = np.clip(w, 0.0, 1.0)
    return p_nopose + w[:, None, None] * (p_pose - p_nopose), w


def apply_foot_turn_pose_trust(
    p_nopose: np.ndarray, p_pose: np.ndarray, obs: dict[str, np.ndarray], cfg: dict[str, float]
) -> tuple[np.ndarray, np.ndarray]:
    d, sf, ct = obs["d_hist"], obs["s_foot"], obs["c_turn"]
    low_m = d < float(cfg["d_thr"])
    base = np.where(
        low_m,
        float(cfg["w_low"]) * (sf ** float(cfg["g_low"])),
        float(cfg["w_high"]) * (sf ** float(cfg["g_hi"])),
    )
    turn_boost = float(cfg["w_turn"]) * (ct ** float(cfg["b_turn"])) * (sf ** float(cfg["g_tr"]))
    w = np.clip(base + turn_boost, 0.0, 1.0)
    return p_nopose + w[:, None, None] * (p_pose - p_nopose), w


def _balanced_ade(pred: np.ndarray, truth: np.ndarray, grp: np.ndarray) -> float:
    ade = np.linalg.norm(pred - truth, axis=-1).mean(axis=-1)
    ug = sorted(set(grp.tolist()))
    eq = float(np.mean([ade[grp == g].mean() for g in ug])) if len(ug) >= 2 else float(ade.mean())
    return 0.5 * eq + 0.5 * float(ade.mean())


def fit_source_pose_trust_rules(
    oof_cv: np.ndarray,
    oof_nopose: np.ndarray,
    oof_pose: np.ndarray,
    oof_truth: np.ndarray,
    oof_obs: dict[str, np.ndarray],
    oof_grp: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Fit DispOnly vs. Disp+FootStab+TurnConsist weights strictly on training-site OOF predictions."""
    best_disp = {"d_thr": 0.50, "w_low": 1.0, "w_high": 1.0}
    best_sc_d = _balanced_ade(oof_pose, oof_truth, oof_grp)
    for dt in (0.30, 0.50, 0.75):
        for wl in (0.0, 0.25, 0.50, 0.75, 1.0):
            for wh in (0.0, 0.50, 0.75, 1.0):
                c = {"d_thr": dt, "w_low": wl, "w_high": wh}
                pr, _ = apply_disp_only_pose_trust(oof_nopose, oof_pose, oof_obs, c)
                sc = _balanced_ade(pr, oof_truth, oof_grp)
                if sc + 1e-8 < best_sc_d:
                    best_sc_d, best_disp = sc, c

    best_ft = {**best_disp, "g_low": 0.0, "g_hi": 0.0, "w_turn": 0.0, "b_turn": 1.0, "g_tr": 0.5}
    best_sc_ft = best_sc_d
    for dt in (0.30, 0.50, 0.75):
        for wl in (0.0, 0.30, 0.60, 1.0):
            for wh in (0.50, 0.80, 1.0):
                for gl, gh in ((0.0, 0.0), (1.0, 0.0), (1.5, 0.5), (2.0, 0.5)):
                    for wt, bt, gt in ((0.0, 1.0, 0.0), (0.60, 1.0, 0.5), (1.0, 1.0, 0.5), (1.0, 1.5, 1.0)):
                        c = {"d_thr": dt, "w_low": wl, "w_high": wh, "g_low": gl, "g_hi": gh, "w_turn": wt, "b_turn": bt, "g_tr": gt}
                        pr, _ = apply_foot_turn_pose_trust(oof_nopose, oof_pose, oof_obs, c)
                        sc = _balanced_ade(pr, oof_truth, oof_grp)
                        if sc + 1e-8 < best_sc_ft:
                            best_sc_ft, best_ft = sc, c

    p_d_oof, _ = apply_disp_only_pose_trust(oof_nopose, oof_pose, oof_obs, best_disp)
    p_f_oof, _ = apply_foot_turn_pose_trust(oof_nopose, oof_pose, oof_obs, best_ft)
    d = oof_obs["d_hist"]
    sf, ct = oof_obs["s_foot"], oof_obs["c_turn"]

    best_cv_d = {"d_thr": 0.50, "a_low": 1.0, "a_high": 1.0}
    sc_cv_d = _balanced_ade(p_d_oof, oof_truth, oof_grp)
    for al in (0.0, 0.20, 0.40, 0.60, 0.80, 1.0):
        for ah in (0.60, 0.80, 1.0):
            wk = np.where(d < 0.50, al, ah)[:, None, None]
            sc = _balanced_ade((1.0 - wk) * oof_cv + wk * p_d_oof, oof_truth, oof_grp)
            if sc + 1e-8 < sc_cv_d:
                sc_cv_d, best_cv_d = sc, {"d_thr": 0.50, "a_low": al, "a_high": ah}

    best_cv_ft = {**best_cv_d, "p_foot": 0.0, "a_turn": 0.0}
    sc_cv_ft = _balanced_ade((1.0 - np.where(d < 0.50, best_cv_d["a_low"], best_cv_d["a_high"])[:, None, None]) * oof_cv + np.where(d < 0.50, best_cv_d["a_low"], best_cv_d["a_high"])[:, None, None] * p_f_oof, oof_truth, oof_grp)
    for al in (0.0, 0.25, 0.50, 0.75, 1.0):
        for ah in (0.60, 0.80, 1.0):
            for pf in (0.0, 0.75, 1.5):
                for at in (0.0, 0.40, 0.80):
                    wk = np.clip(np.where(d < 0.50, al * (sf ** pf) + at * ct * sf, ah), 0.0, 1.0)[:, None, None]
                    sc = _balanced_ade((1.0 - wk) * oof_cv + wk * p_f_oof, oof_truth, oof_grp)
                    if sc + 1e-8 < sc_cv_ft:
                        sc_cv_ft, best_cv_ft = sc, {"d_thr": 0.50, "a_low": al, "a_high": ah, "p_foot": pf, "a_turn": at}
    return {"disp_only_pose": best_disp, "foot_turn_pose": best_ft, "cv_blend_disp": best_cv_d, "cv_blend_foot_turn": best_cv_ft}


def apply_cv_blend_disp(cv_path: np.ndarray, net_path: np.ndarray, obs: dict[str, np.ndarray], cfg: dict[str, float]) -> np.ndarray:
    wk = np.where(obs["d_hist"] < float(cfg["d_thr"]), float(cfg["a_low"]), float(cfg["a_high"]))[:, None, None]
    return (1.0 - wk) * cv_path + wk * net_path


def apply_cv_blend_foot_turn(cv_path: np.ndarray, net_path: np.ndarray, obs: dict[str, np.ndarray], cfg: dict[str, float]) -> np.ndarray:
    d, sf, ct = obs["d_hist"], obs["s_foot"], obs["c_turn"]
    wk = np.clip(np.where(d < float(cfg["d_thr"]), float(cfg["a_low"]) * (sf ** float(cfg["p_foot"])) + float(cfg["a_turn"]) * ct * sf, float(cfg["a_high"])), 0.0, 1.0)[:, None, None]
    return (1.0 - wk) * cv_path + wk * net_path
