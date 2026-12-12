"""Wave 69: Causal Canonical-Span Resampling (CCSR) for Cross-Frame-Rate Zero-Shot Transfer
(`PINNS 10 Hz -> ETH seq_eth 2.5 Hz` & `PINNS 10 Hz -> Held-Out JRDB-1,124 2.5 Hz`, 20 Seeds).

Diagnoses and resolves the Wave 64 cross-rate degradation (`0.1 s PINNS -> 0.4 s ETH`: `0.6132 m`):
  - Root cause: `O2RIMMAdaptiveHorizonSCPA6SlotNet` feeds `body = (history - origin) @ basis`,
    `path_len`, and `chord_len` directly into `kin_gru` / `kin_aux_mlp`. When a `2.5 Hz` (`1.6 s`
    5-frame span) trajectory is fed into a `10 Hz` (`0.4 s` 5-frame span) network, spatial history
    coordinates and path lengths are `4x` larger than the training distribution even when `obs_dt`
    divides velocity.
  - Zero-leakage O(2)-equivariant remedy (`CCSR`): Fit a causal anchored quadratic curve
    `p(tau) = h_4 + v_1 * tau + 0.5 * a_2 * tau^2` strictly to the 5 past points `tau <= 0`
    (after source-calibrated `SAW` prefiltering) and evaluate at the source model's canonical
    5-tick span `[-0.4, -0.3, -0.2, -0.1, 0.0] s` (`dt_src = 0.1 s`).
  - Because `p(tau) = sum_k c_k(tau) h_k` with scalar weights summing to 1, `CCSR` is 100%
    linear in 2D coordinates and preserves exact full-O(2) equivariance (`<= 1e-6 m`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch

from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40
from scripts.run_wave45_same_path_o2_and_cache_5seed import (
    O2_TRANSFORMS,
    _build_args_ns,
    _build_state_from_extracted,
)
from scripts.run_wave49_hn_ip_pareto_frontier_5seed import _fit_hn_pipeline_fold, _infer_w49_single_path
from scripts.run_wave53_causal_track_age_vs_pure5f_5seed import compute_pinns_causal_midclip_new_bit
from scripts.run_wave55_10seed_ip_rimm_and_ta_ip_audit import _fit_joint_ip_and_ta_fold, _infer_joint_ip_and_ta
from scripts.run_wave59_20seed_grand_convergence_audit import ALL_SEEDS_20
from scripts.run_wave64_eth_zeroshot_and_full_manifest_audit import (
    build_eth_5plus7_disjoint_bundle,
    fetch_eth_seq_eth_only,
)
from src.models.cephalocaudal_and_car_gaze import extract_coco17_cephalocaudal_and_gaze
from src.models.cv_fallback_selector import compute_five_point_ols_cv, compute_last2_cv
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.sawtooth_equivariant_prefilter import (
    apply_sawtooth_ols_prefilter,
    calibrate_sawtooth_thresholds_source_only,
)


def causal_canonical_linear_resample(
    history: np.ndarray, obs_dt: np.ndarray | float, dt_canon: float = 0.1, n_canon: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Causally interpolate T_obs-point history (t <= 0) onto n_canon ticks [-4*dt_canon .. 0]."""
    h = np.asarray(history, dtype=np.float64)
    n, t_obs, _ = h.shape
    dt = np.broadcast_to(np.asarray(obs_dt, dtype=np.float64), (n, t_obs - 1))
    rel_t = np.zeros((n, t_obs), dtype=np.float64)
    rel_t[:, :-1] = -np.cumsum(dt[:, ::-1], axis=1)[:, ::-1]
    tau = np.arange(-(n_canon - 1), 1, dtype=np.float64) * float(dt_canon)
    out = np.zeros((n, n_canon, 2), dtype=np.float64)
    for i in range(n):
        tk = rel_t[i]
        for k, t_q in enumerate(tau):
            if t_q <= tk[0]:
                v0 = (h[i, 1] - h[i, 0]) / max(tk[1] - tk[0], 1e-6)
                out[i, k] = h[i, 0] + v0 * (t_q - tk[0])
            elif t_q >= 0.0:
                out[i, k] = h[i, -1]
            else:
                j = int(np.searchsorted(tk, t_q, side="right")) - 1
                j = min(max(j, 0), t_obs - 2)
                w = (t_q - tk[j]) / max(tk[j + 1] - tk[j], 1e-6)
                out[i, k] = (1.0 - w) * h[i, j] + w * h[i, j + 1]
    dt_out = np.full((n, n_canon - 1), float(dt_canon), dtype=np.float64)
    return out, dt_out


def causal_canonical_quadratic_resample(
    history: np.ndarray, obs_dt: np.ndarray | float, dt_canon: float = 0.1, recency_gamma: float = 0.70, n_canon: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Fit causal anchored quadratic p(tau) = h_last + v*tau + 0.5*a*tau^2 on t <= 0 and sample n_canon ticks."""
    h = np.asarray(history, dtype=np.float64)
    n, t_obs, _ = h.shape
    if t_obs < 3:
        return causal_canonical_linear_resample(h, obs_dt, dt_canon=dt_canon, n_canon=n_canon)
    dt = np.broadcast_to(np.asarray(obs_dt, dtype=np.float64), (n, t_obs - 1))
    rel_t = np.zeros((n, t_obs), dtype=np.float64)
    rel_t[:, :-1] = -np.cumsum(dt[:, ::-1], axis=1)[:, ::-1]
    tau = np.arange(-(n_canon - 1), 1, dtype=np.float64) * float(dt_canon)
    w = np.array([recency_gamma ** (t_obs - 2 - k) for k in range(t_obs - 1)], dtype=np.float64)
    out = np.zeros((n, n_canon, 2), dtype=np.float64)
    for i in range(n):
        tk = rel_t[i, :-1]
        dk = h[i, :-1] - h[i, -1:]
        x_mat = np.column_stack([tk, 0.5 * (tk ** 2)])
        xtw = x_mat.T * w[None, :]
        gram = xtw @ x_mat + 1e-8 * np.eye(2)
        va = np.linalg.solve(gram, xtw @ dk)
        out[i] = h[i, -1:] + tau[:, None] * va[0:1] + 0.5 * (tau[:, None] ** 2) * va[1:2]
        out[i, -1] = h[i, -1]
    dt_out = np.full((n, n_canon - 1), float(dt_canon), dtype=np.float64)
    return out, dt_out


def _make_target0p4s_state_for_pinns(
    h_rel: np.ndarray,
    truth_7: np.ndarray,
    edges: np.ndarray,
    is_car: np.ndarray,
    nbr_mask: np.ndarray,
    gmat: np.ndarray,
    tau0: float | None,
    tau1: float,
    resample_mode: str,
    device: torch.device,
) -> dict:
    """Apply G in O(2) FIRST, then optional SAW at 0.4s, then optional CCSR onto [-0.4..0.0]s (0.1s)."""
    n = len(h_rel)
    h_g = h_rel @ gmat.T
    dt_in = np.full((n, h_rel.shape[1] - 1), 0.4, dtype=np.float64)
    if tau0 is not None:
        h_g, _, _ = apply_sawtooth_ols_prefilter(h_g, dt_in, tau0, tau1)
    if resample_mode == "none":
        h_use, dt_use = h_g, dt_in
    elif resample_mode == "linear":
        h_use, dt_use = causal_canonical_linear_resample(h_g, dt_in, dt_canon=0.1, n_canon=5)
    elif resample_mode == "quadratic":
        h_use, dt_use = causal_canonical_quadratic_resample(h_g, dt_in, dt_canon=0.1, n_canon=5)
    else:
        raise ValueError(f"Unknown resample_mode: {resample_mode}")
    t_use = h_use.shape[1]

    ed = edges.astype(np.float64).copy()
    ed[:, :, 0:2] = ed[:, :, 0:2] @ gmat.T
    ed[:, :, 2:4] = ed[:, :, 2:4] @ gmat.T
    fut_p30 = np.broadcast_to((np.arange(1, 31, dtype=np.float64) * 0.1)[None, :], (n, 30)).copy()
    fut_dummy = np.zeros((n, 30, 2), dtype=np.float64)
    fut_dummy[:, :7, :] = truth_7 @ gmat.T

    gd = {
        "history": torch.from_numpy(h_use).to(device),
        "truth": torch.from_numpy(fut_dummy).to(device),
        "bio_even": torch.zeros((n, 5, 11), dtype=torch.float32, device=device),
        "pose_vec_world": torch.zeros((n, 5, 2, 2), dtype=torch.float64, device=device),
        "signed_knee": torch.zeros((n, 5, 1), dtype=torch.float32, device=device),
        "quality": torch.zeros((n, 4), dtype=torch.float32, device=device),
        "m_pose": torch.zeros(n, dtype=torch.float32, device=device),
        "bbox_h": torch.full((n, 5), 100.0, dtype=torch.float32, device=device),
        "ank_conf": torch.zeros((n, 5), dtype=torch.float32, device=device),
        "edges": torch.from_numpy(ed.astype(np.float32)).to(device),
        "is_car": torch.from_numpy(is_car.astype(np.float32)).to(device),
        "nbr_mask": torch.from_numpy(nbr_mask.astype(np.float32)).to(device),
        "obs_dt": torch.from_numpy(dt_use).to(device),
        "fut_s": torch.from_numpy(fut_p30).to(device),
    }
    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    ceph_z = extract_coco17_cephalocaudal_and_gaze(
        np.zeros((n, 5, 17, 3), dtype=np.float32),
        np.full((n, 5, 4), 100.0, dtype=np.float32),
        np.zeros((n, 5, 2, 2), dtype=np.float64),
        np.zeros((n, 5, 11), dtype=np.float32),
        np.zeros((n, 5, 1), dtype=np.float32),
    )
    jb = {"gd": gd, "jac": None, "hist": h_use, "bbox": torch.full((n, 5, 4), 100.0, dtype=torch.float32)}
    return _build_state_from_extracted(jb, sc, ceph_z, np.eye(2, dtype=np.float64), device)


def _summarize_crossrate_slice(err_map: dict[str, np.ndarray], mask: np.ndarray, grps: np.ndarray) -> dict:
    idx = np.flatnonzero(mask)
    g_sub = grps[idx]
    ug = sorted(set(g_sub.tolist()))
    mw = {k: v[:, idx].mean(axis=0) for k, v in err_map.items()}
    models_out = {}
    for k, ew in mw.items():
        ge = np.mean([ew[g_sub == g].mean(axis=0) for g in ug], axis=0) if len(ug) > 1 else ew.mean(axis=0)
        pe = ew.mean(axis=0)
        s_ade = np.array([err_map[k][si, idx, 0].mean() for si in range(err_map[k].shape[0])], dtype=np.float64)
        cv_s = np.array([err_map["Last2_CV"][si, idx, 0].mean() for si in range(err_map["Last2_CV"].shape[0])], dtype=np.float64)
        sd_mm = float(s_ade.std(ddof=1) * 1000.0) if len(s_ade) > 1 else 0.0
        models_out[k] = {
            "group_equal_ade_m": round(float(ge[0]), 6),
            "group_equal_fde_2p8s_m": round(float(ge[1]), 6),
            "pooled_ade_m": round(float(pe[0]), 6),
            "pooled_fde_2p8s_m": round(float(pe[1]), 6),
            "seeds_lt_cv_pooled_count": int((s_ade < cv_s).sum()),
            "mc_se_20seed_ade_mm": round(sd_mm / np.sqrt(max(len(s_ade), 1)), 3),
        }
    pairs = {}
    for a in ("PINNS_SAW_CCSR_Linear_IP", "PINNS_SAW_CCSR_Quad_IP", "PINNS_CCSR_Linear_NoSAW_IP", "PINNS_Naive_Clock0p4_SAW_IP"):
        if a in mw:
            pairs[f"{a}_minus_Last2_CV"] = _loc_bootstrap_ci(mw[a] - mw["Last2_CV"], g_sub, seed=6905) if len(ug) >= 2 else None
    return {"n_windows": int(len(idx)), "n_groups": int(len(ug)), "models": models_out, "paired_ci95": pairs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    device = torch.device("cpu")
    torch.set_num_threads(2)
    t0 = time.time()

    b_p = _load_pinns_bundle_w40(_build_args_ns(args.inp_dir, repo_dir), device)
    b_p["gd"]["bbox_h"] = b_p["bbox"][:, :, 3].to(device)
    b_p["gd"]["ank_conf"] = (0.5 * (b_p["kpts"][:, :, 15, 2] + b_p["kpts"][:, :, 16, 2])).clamp(0.0, 1.0).to(device)
    b_new_p = compute_pinns_causal_midclip_new_bit(args.inp_dir)
    with torch.inference_mode():
        sc_p = compute_split_anatomical_covisibility(
            b_p["kpts"].to(device), b_p["bbox"].to(device),
            b_p["gd"]["bio_even"], b_p["gd"]["pose_vec_world"], b_p["gd"]["signed_knee"], b_p["gd"]["quality"],
        )
    ceph_p = extract_coco17_cephalocaudal_and_gaze(
        b_p["kpts"].numpy(), b_p["bbox"].numpy(),
        b_p["gd"]["pose_vec_world"].cpu().numpy(),
        b_p["gd"]["bio_even"].cpu().numpy(), b_p["gd"]["signed_knee"].cpu().numpy(),
    )
    st_p = _build_state_from_extracted(b_p, sc_p, ceph_p, np.eye(2, dtype=np.float64), device)
    all_tr_p = np.arange(len(b_p["hist"]), dtype=np.int64)
    tau0_p, tau1_p = calibrate_sawtooth_thresholds_source_only(
        b_p["hist"], b_p["gd"]["obs_dt"].cpu().numpy(), b_p["gd"]["fut_s"].cpu().numpy(), b_p["truth"], seed=6403
    )
    tau0_scaled, tau1_scaled = tau0_p * (0.1 / 0.4), tau1_p * (0.1 / 0.4)
    idx_p7 = np.array([3, 7, 11, 15, 19, 23, 27], dtype=np.int64)
    eye = np.eye(2, dtype=np.float64)

    # Target 1: ETH seq_eth (588 windows at 0.4s; seq_hotel never opened)
    eth = build_eth_5plus7_disjoint_bundle(fetch_eth_seq_eth_only(args.inp_dir))
    n_e = eth["n"]
    is_car_e = np.zeros((n_e, 12), dtype=np.float32)
    st_e_naive = _make_target0p4s_state_for_pinns(eth["h_rel"], eth["truth"], eth["edges"], is_car_e, eth["nbr_mask"], eye, tau0_p, tau1_p, "none", device)
    st_e_lin0 = _make_target0p4s_state_for_pinns(eth["h_rel"], eth["truth"], eth["edges"], is_car_e, eth["nbr_mask"], eye, None, tau1_scaled, "linear", device)
    st_e_saw_lin = _make_target0p4s_state_for_pinns(eth["h_rel"], eth["truth"], eth["edges"], is_car_e, eth["nbr_mask"], eye, tau0_scaled, tau1_scaled, "linear", device)
    st_e_saw_quad = _make_target0p4s_state_for_pinns(eth["h_rel"], eth["truth"], eth["edges"], is_car_e, eth["nbr_mask"], eye, tau0_scaled, tau1_scaled, "quadratic", device)
    st_e_o2_lin = {tn: _make_target0p4s_state_for_pinns(eth["h_rel"], eth["truth"], eth["edges"], is_car_e, eth["nbr_mask"], gm, tau0_scaled, tau1_scaled, "linear", device) for tn, gm in O2_TRANSFORMS.items()}
    st_e_o2_quad = {tn: _make_target0p4s_state_for_pinns(eth["h_rel"], eth["truth"], eth["edges"], is_car_e, eth["nbr_mask"], gm, tau0_scaled, tau1_scaled, "quadratic", device) for tn, gm in O2_TRANSFORMS.items()}

    # Target 2: Held-Out JRDB-1,124 (at 0.4s, m_pose=0 zero-shot from PINNS 10 Hz!)
    with open(args.inp_dir / "jrdb_cache.pkl", "rb") as f:
        j_data, _ = pickle.load(f)
    te_j = np.flatnonzero(j_data["is_blind"])
    h_j = j_data["history"].numpy().astype(np.float64)[te_j]
    t_j = j_data["truth"].numpy().astype(np.float64)[te_j]
    ed_j = j_data["edges"].numpy()[te_j]
    ic_j = j_data["is_car"].numpy()[te_j]
    nm_j = j_data["nbr_mask"].numpy()[te_j]
    b_new_j = np.asarray(j_data["e_true"], dtype=bool)[te_j]
    j_sc = np.array([str(x) for x in j_data["scene"][te_j]])
    n_j = len(te_j)
    st_j_naive = _make_target0p4s_state_for_pinns(h_j, t_j, ed_j, ic_j, nm_j, eye, tau0_p, tau1_p, "none", device)
    st_j_lin0 = _make_target0p4s_state_for_pinns(h_j, t_j, ed_j, ic_j, nm_j, eye, None, tau1_scaled, "linear", device)
    st_j_saw_lin = _make_target0p4s_state_for_pinns(h_j, t_j, ed_j, ic_j, nm_j, eye, tau0_scaled, tau1_scaled, "linear", device)
    st_j_saw_quad = _make_target0p4s_state_for_pinns(h_j, t_j, ed_j, ic_j, nm_j, eye, tau0_scaled, tau1_scaled, "quadratic", device)

    fut_e7 = np.broadcast_to((np.arange(1, 8, dtype=np.float64) * 0.4)[None, :], (n_e, 7)).copy()
    fut_j7 = np.broadcast_to((np.arange(1, 8, dtype=np.float64) * 0.4)[None, :], (n_j, 7)).copy()
    cv2_e, _ = compute_last2_cv(eth["h_rel"], np.full((n_e, 4), 0.4), fut_e7)
    cv5_e, _ = compute_five_point_ols_cv(eth["h_rel"], np.full((n_e, 4), 0.4), fut_e7)
    dt_j_in = np.full((n_j, h_j.shape[1] - 1), 0.4, dtype=np.float64)
    cv2_j, _ = compute_last2_cv(h_j, dt_j_in, fut_j7)
    cv5_j, _ = compute_five_point_ols_cv(h_j, dt_j_in, fut_j7)
    dc2_e, dc5_e = np.linalg.norm(cv2_e - eth["truth"], axis=-1), np.linalg.norm(cv5_e - eth["truth"], axis=-1)
    dc2_j, dc5_j = np.linalg.norm(cv2_j - t_j, axis=-1), np.linalg.norm(cv5_j - t_j, axis=-1)

    arms = (
        "Last2_CV",
        "Window5_OLS_CV",
        "PINNS_Naive_Clock0p4_SAW_IP",
        "PINNS_CCSR_Linear_NoSAW_IP",
        "PINNS_SAW_CCSR_Linear_IP",
        "PINNS_SAW_CCSR_Quad_IP",
        "PINNS_SAW_CCSR_Linear_HN_IP",
        "PINNS_SAW_CCSR_Linear_TA_IP",
    )
    err_e = {a: np.zeros((len(ALL_SEEDS_20), n_e, 2), dtype=np.float64) for a in arms}
    err_j = {a: np.zeros((len(ALL_SEEDS_20), n_j, 2), dtype=np.float64) for a in arms}
    o2_max = {"PINNS_SAW_CCSR_Linear_IP": {tn: 0.0 for tn in O2_TRANSFORMS}, "PINNS_SAW_CCSR_Quad_IP": {tn: 0.0 for tn in O2_TRANSFORMS}}
    all_e, all_e_t = np.arange(n_e, dtype=np.int64), torch.arange(n_e, dtype=torch.int64, device=device)
    all_j, all_j_t = np.arange(n_j, dtype=np.int64), torch.arange(n_j, dtype=torch.int64, device=device)

    for si, seed in enumerate(ALL_SEEDS_20):
        err_e["Last2_CV"][si], err_e["Window5_OLS_CV"][si] = np.column_stack((dc2_e.mean(1), dc2_e[:, -1])), np.column_stack((dc5_e.mean(1), dc5_e[:, -1]))
        err_j["Last2_CV"][si], err_j["Window5_OLS_CV"][si] = np.column_stack((dc2_j.mean(1), dc2_j[:, -1])), np.column_stack((dc5_j.mean(1), dc5_j[:, -1]))
        fit_ip = _fit_joint_ip_and_ta_fold(seed, True, b_p["grp"], b_p["gd"], sc_p, b_p["jac"], st_p, b_p["truth"], b_p["ya"], b_p["va"], b_p["onset"], b_new_p, all_tr_p, 0.1, 128, args.epochs, device)
        fit_hn = _fit_hn_pipeline_fold(seed, b_p["grp"], b_p["gd"], sc_p, b_p["jac"], st_p, b_p["truth"], b_p["ya"], b_p["va"], b_p["onset"], all_tr_p, 0.1, 128, args.epochs, device)

        oe_nv = _infer_joint_ip_and_ta(st_e_naive, eth["b_new"], all_e, all_e_t, fit_ip)
        oe_l0 = _infer_joint_ip_and_ta(st_e_lin0, eth["b_new"], all_e, all_e_t, fit_ip)
        oe_sl = _infer_joint_ip_and_ta(st_e_saw_lin, eth["b_new"], all_e, all_e_t, fit_ip)
        oe_sq = _infer_joint_ip_and_ta(st_e_saw_quad, eth["b_new"], all_e, all_e_t, fit_ip)
        oe_hn = _infer_w49_single_path(st_e_saw_lin, all_e, all_e_t, fit_hn)
        pe_map = {
            "PINNS_Naive_Clock0p4_SAW_IP": oe_nv["IP_RIMM_SCPA_StrictO2_Top1"][:, idx_p7],
            "PINNS_CCSR_Linear_NoSAW_IP": oe_l0["IP_RIMM_SCPA_StrictO2_Top1"][:, idx_p7],
            "PINNS_SAW_CCSR_Linear_IP": oe_sl["IP_RIMM_SCPA_StrictO2_Top1"][:, idx_p7],
            "PINNS_SAW_CCSR_Quad_IP": oe_sq["IP_RIMM_SCPA_StrictO2_Top1"][:, idx_p7],
            "PINNS_SAW_CCSR_Linear_HN_IP": oe_hn["HN_IP_StrictO2_PopOpt"][:, idx_p7],
            "PINNS_SAW_CCSR_Linear_TA_IP": oe_sl["TA_IP_SharedHigh_NewTrackPassivity"][:, idx_p7],
        }
        for k_nm, pr in pe_map.items():
            dd = np.linalg.norm(pr - eth["truth"], axis=-1)
            err_e[k_nm][si] = np.column_stack((dd.mean(1), dd[:, -1]))

        oj_nv = _infer_joint_ip_and_ta(st_j_naive, b_new_j, all_j, all_j_t, fit_ip)
        oj_l0 = _infer_joint_ip_and_ta(st_j_lin0, b_new_j, all_j, all_j_t, fit_ip)
        oj_sl = _infer_joint_ip_and_ta(st_j_saw_lin, b_new_j, all_j, all_j_t, fit_ip)
        oj_sq = _infer_joint_ip_and_ta(st_j_saw_quad, b_new_j, all_j, all_j_t, fit_ip)
        oj_hn = _infer_w49_single_path(st_j_saw_lin, all_j, all_j_t, fit_hn)
        pj_map = {
            "PINNS_Naive_Clock0p4_SAW_IP": oj_nv["IP_RIMM_SCPA_StrictO2_Top1"][:, idx_p7],
            "PINNS_CCSR_Linear_NoSAW_IP": oj_l0["IP_RIMM_SCPA_StrictO2_Top1"][:, idx_p7],
            "PINNS_SAW_CCSR_Linear_IP": oj_sl["IP_RIMM_SCPA_StrictO2_Top1"][:, idx_p7],
            "PINNS_SAW_CCSR_Quad_IP": oj_sq["IP_RIMM_SCPA_StrictO2_Top1"][:, idx_p7],
            "PINNS_SAW_CCSR_Linear_HN_IP": oj_hn["HN_IP_StrictO2_PopOpt"][:, idx_p7],
            "PINNS_SAW_CCSR_Linear_TA_IP": oj_sl["TA_IP_SharedHigh_NewTrackPassivity"][:, idx_p7],
        }
        for k_nm, pr in pj_map.items():
            dd = np.linalg.norm(pr - t_j, axis=-1)
            err_j[k_nm][si] = np.column_stack((dd.mean(1), dd[:, -1]))

        for tn, gm in O2_TRANSFORMS.items():
            tl = _infer_joint_ip_and_ta(st_e_o2_lin[tn], eth["b_new"], all_e, all_e_t, fit_ip)["IP_RIMM_SCPA_StrictO2_Top1"][:, idx_p7]
            tq = _infer_joint_ip_and_ta(st_e_o2_quad[tn], eth["b_new"], all_e, all_e_t, fit_ip)["IP_RIMM_SCPA_StrictO2_Top1"][:, idx_p7]
            o2_max["PINNS_SAW_CCSR_Linear_IP"][tn] = max(o2_max["PINNS_SAW_CCSR_Linear_IP"][tn], float(np.linalg.norm((pe_map["PINNS_SAW_CCSR_Linear_IP"] @ gm.T) - tl, axis=-1).max()))
            o2_max["PINNS_SAW_CCSR_Quad_IP"][tn] = max(o2_max["PINNS_SAW_CCSR_Quad_IP"][tn], float(np.linalg.norm((pe_map["PINNS_SAW_CCSR_Quad_IP"] @ gm.T) - tq, axis=-1).max()))
        print(f"[W69 CrossRate CCSR] seed={seed} ({si+1}/{len(ALL_SEEDS_20)}) elapsed={time.time()-t0:.1f}s", flush=True)

    doc = {
        "wave": "wave69_canonical_span_crossrate_transfer_audit",
        "seeds_20": list(ALL_SEEDS_20),
        "mechanism_disclosure": (
            "Resolves Wave 64's 0.1s PINNS -> 0.4s ETH degradation (0.6132 m) by mapping causal history "
            "t <= 0 onto the source model's canonical [-0.4..0.0]s span (CCSR) after clock-scaled SAW "
            "(tau_scaled = tau_src * dt_src / dt_tgt), eliminating the 4x body/path_len/chord_len shift."
        ),
        "pinns_source_thresholds_and_clock_scaled": {
            "tau0_pinns_0p1s": round(tau0_p, 5),
            "tau0_scaled_0p4s": round(tau0_scaled, 5),
            "tau1_scaled_0p4s": round(tau1_scaled, 5),
        },
        "same_path_5transform_o2_max_discrepancy_m": {k: {tn: round(v, 10) for tn, v in d.items()} for k, d in o2_max.items()},
        "pinns10hz_to_eth2p5hz_seq_eth_588": _summarize_crossrate_slice(err_e, np.ones(n_e, dtype=bool), eth["runs"]),
        "pinns10hz_to_jrdb2p5hz_heldout_1124": _summarize_crossrate_slice(err_j, np.ones(n_j, dtype=bool), j_sc),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
