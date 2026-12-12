"""Wave 45 Task I.2 & Cache Builder: Unified Single-Path O(2) Accuracy/Equivariance Audit & 5-Seed Trajectory Cache.

Evaluates prediction accuracy (ADE_1 / FDE_1) and O(2) transformation discrepancy (mean / max ADE diff)
on the EXACT SAME inference path, frozen weights, candidate pool, preferred slot-0 candidate, and
preprocessing for every configuration row across:
  1. Reflect_Axis1_My = diag(1, -1)  (re-verifying single-axis reflection)
  2. Reflect_Axis2_Mx = diag(-1, 1)  (orthogonal axis reflection)
  3. Rotate_Oblique_37deg = R(37 deg)  (non-right-angle proper rotation)
  4. Rotate_Oblique_143deg = R(143 deg)  (obtuse non-right-angle proper rotation)
  5. Improper_Oblique_37deg = R(37 deg) @ diag(1, -1)  (oblique reflection)
under BOTH starting levels:
  - Entry Level A: `raw_coco17_keypoints_and_homography` (raw 2D pixel kpts + COCO L/R swap + camera homography H')
  - Entry Level B: `extracted_world_pose_tensors` (extracted world vectors + odd-parity scalar sign)
Simultaneously saves exact 5-seed OOF & held-out trajectories for Wave 45 Task III (Core-74 CV-deviation gate).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import pickle
import time

import numpy as np
import torch

from scripts.benchmark_heldout_sites import load_site_windows
from scripts.ppt_mainline_o2_models import build_ground_pose_o2_inputs, fit_pinns_ground_homography
from scripts.run_jrdb_rc1_pose_quality_and_initiation_5seed import _scene_location
from scripts.run_wave18_conflict_gated_interaction_5seed import safe_site_clip_ci
from scripts.run_wave23_pinns_video_audit_and_6slot_ranker import _fit_cond_precursor_head
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave29_pinns_pcr6_emergence import SEEDS
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm, _fwd_rimm_nopose, _pad_nbr12, _sub_obs, fit_rimm_scpa_swa_fold
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40, _sub_sig
from src.models.apa_precursor_leadtime import build_delayed_onset_start_stop_candidates
from src.models.cephalocaudal_and_car_gaze import (
    extract_blazepose33_cephalocaudal_and_gaze,
    extract_causal_5f_pose_lr_cues,
    extract_coco17_cephalocaudal_and_gaze,
)
from src.models.cond_precursor_ranker import build_conditioned_precursor_features, select_medoid_expected_ade
from src.models.cv_fallback_selector import (
    apply_three_signal_cv_selector,
    compute_five_point_ols_cv,
    compute_last2_cv,
    compute_three_observable_cv_signals,
    fit_oof_three_signal_cv_selector,
)
from src.models.emergence_kalman_residual_6slot import apply_ekr6_regime_selector, compute_split_anatomical_covisibility
from src.models.emergence_maneuver_6slot import (
    compute_symmetric_turn_prob_diff,
    fit_strict_source_platt_and_slot_selector,
    fit_symmetric_lr_platt_pair,
    horizon_and_post_onset_errors,
)
from src.models.empirical_bayes_residual_gate import (
    apply_eb_residual_shrinkage,
    compute_roughness_dual_cv_anchor,
    compute_slot_consensus_invariants,
    fit_oof_eb_residual_shrinkage,
)
from src.models.passivity_ray_pcr6 import fit_site_balanced_pcr6_oof_selector
from src.models.pose_trust_gate import apply_foot_turn_pose_trust, compute_pose_trust_observables, fit_source_pose_trust_rules
from src.models.ray_kalman_and_cusum import compute_homography_jacobian_world
from src.models.rimm_ah_scpa import calibrate_source_rimm_params, compute_von_neumann_rimm_anchor
from src.models.tnt_candidate_scorer import build_tnt_candidate_features, fit_oof_tnt_parity_scorer, predict_tnt_parity_top1

COCO_LR_PERM = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

SAME_PATH_ARMS = (
    "Last2_CV",
    "Primary_Top1_CondMedoid",
    "Primary_Top1_SymO2",
    "Primary_Top1_StrictO2",
    "Selector_5Frame_Last2CV",
    "EB_DualCV_Top1",
    "P7_Unconstrained_FullPkg_Untied",
    "P7_Anchored_FullPkg_Untied",
    "P7_Unconstrained_SymO2_SamePath",
    "P7_Anchored_SymO2_SamePath",
    "P7_Unconstrained_StrictO2_SamePath",
    "P7_Anchored_StrictO2_SamePath",
)


def _rot2(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


O2_TRANSFORMS: dict[str, np.ndarray] = {
    "Reflect_Axis1_My": np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64),
    "Reflect_Axis2_Mx": np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
    "Rotate_Oblique_37deg": _rot2(37.0),
    "Rotate_Oblique_143deg": _rot2(143.0),
    "Improper_Oblique_37deg": _rot2(37.0) @ np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64),
}


def _build_state_from_extracted(b: dict, sc: dict, ceph: dict, gmat: np.ndarray, device: torch.device) -> dict:
    """Entry Level B: apply g in O(2) directly to extracted world-frame vectors & parity scalars."""
    det_sign = 1.0 if float(np.linalg.det(gmat)) >= 0.0 else -1.0
    gt = torch.tensor(gmat, dtype=torch.float64, device=device)
    gd_g = dict(b["gd"])
    gd_g["history"] = b["gd"]["history"] @ gt.to(b["gd"]["history"].dtype).T
    gd_g["pose_vec_world"] = b["gd"]["pose_vec_world"] @ gt.to(b["gd"]["pose_vec_world"].dtype).T
    gd_g["signed_knee"] = b["gd"]["signed_knee"] * float(det_sign)
    ed_g = b["gd"]["edges"].clone()
    gt_e = gt.to(ed_g.dtype)
    ed_g[:, :, 0:2] = ed_g[:, :, 0:2] @ gt_e.T
    ed_g[:, :, 2:4] = ed_g[:, :, 2:4] @ gt_e.T
    gd_g["edges"] = ed_g

    sc_g = dict(sc)
    sc_g["d_knee"] = sc["d_knee"] * float(det_sign)
    sc_g["d_fc"] = sc["d_fc"] @ gt.to(sc["d_fc"].dtype).T
    sc_g["d_fl"] = sc["d_fl"] @ gt.to(sc["d_fl"].dtype).T

    jac_g = None
    if b["jac"] is not None:
        s_uv = torch.tensor([[det_sign, 0.0], [0.0, 1.0]], dtype=b["jac"].dtype, device=device)
        jac_g = torch.einsum("ab,ntbc,dc->ntad", s_uv, b["jac"], gt.to(b["jac"].dtype))

    hist_np = b["hist"] @ gmat.T
    obs_dt_np, fut_s_np = gd_g["obs_dt"].cpu().numpy(), gd_g["fut_s"].cpu().numpy()
    pv_np, mp_np = gd_g["pose_vec_world"].cpu().numpy(), gd_g["m_pose"].cpu().numpy()
    cv_l2, _ = compute_last2_cv(hist_np, obs_dt_np, fut_s_np)
    cv_5p, _ = compute_five_point_ols_cv(hist_np, obs_dt_np, fut_s_np)
    obs_pt = compute_pose_trust_observables(hist_np, pv_np, mp_np, b["bbox"][:, :, 3].numpy())
    sig_cv = compute_three_observable_cv_signals(
        hist_np, obs_dt_np, fut_s_np, gd_g["quality"].cpu().numpy(), mp_np, pv_np,
        b["bbox"][:, :, 3].numpy(), ed_g.cpu().numpy(), gd_g["is_car"].cpu().numpy(), gd_g["nbr_mask"].cpu().numpy(),
    )
    with torch.inference_mode():
        feat20 = build_conditioned_precursor_features(
            gd_g["history"], gd_g["bio_even"], gd_g["pose_vec_world"], gd_g["signed_knee"], gd_g["quality"],
            gd_g["m_pose"], gd_g["edges"], gd_g["is_car"], gd_g["nbr_mask"], gd_g["obs_dt"],
        )
    ceph_g = {**ceph, "u_gaze_world": ceph["u_gaze_world"] @ gmat.T}
    return {
        "gd": gd_g, "sc": sc_g, "jac": jac_g, "hist": hist_np, "pv": pv_np, "mp": mp_np,
        "cor_xy": pv_np[:, -1, 0], "cv_l2": cv_l2, "cv_5p": cv_5p, "obs_pt": obs_pt,
        "sig_cv": sig_cv, "feat20": feat20, "ceph": ceph_g, "edges_np": ed_g.cpu().numpy(),
        "iscar_np": gd_g["is_car"].cpu().numpy(), "nbrm_np": gd_g["nbr_mask"].cpu().numpy(),
        "obs_dt_np": obs_dt_np, "fut_s_np": fut_s_np,
        "path_len": np.linalg.norm(np.diff(hist_np, axis=1), axis=-1).sum(axis=1),
    }


def _build_state_from_raw_keypoints(b: dict, raw_cam: dict, gmat: np.ndarray, device: torch.device) -> dict:
    """Entry Level A: transform raw 2D COCO-17 keypoints, bbox, & homography H, then re-extract all features."""
    det_neg = float(np.linalg.det(gmat)) < 0.0
    n = len(b["hist"])
    kp64 = raw_cam["kpts_f64"].clone()
    bb64 = raw_cam["bbox_f64"].clone()
    hm = raw_cam["h_mats"].copy()
    ys = raw_cam["y_sums"].copy()
    us = raw_cam["u_sizes"]

    if det_neg:
        kp64 = kp64[:, :, COCO_LR_PERM, :]
        kp64[..., 0] = torch.from_numpy(us[:, None, None]) - kp64[..., 0]
        bb64[..., 0] = torch.from_numpy(us[:, None]) - bb64[..., 0]

    g3 = np.eye(3, dtype=np.float64); g3[:2, :2] = gmat
    flip_y0 = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    hm_p = np.zeros_like(hm)
    for i in range(n):
        f_orig = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, ys[i]], [0.0, 0.0, 1.0]], dtype=np.float64)
        a_til = flip_y0 @ g3 @ f_orig
        if det_neg:
            m_inv = np.array([[-1.0, 0.0, us[i]], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            hm_p[i] = a_til @ hm[i] @ m_inv
        else:
            hm_p[i] = a_til @ hm[i]
    ys_p = np.zeros(n, dtype=np.float64)

    gt = torch.tensor(gmat, dtype=torch.float64, device=device)
    hist_t = torch.from_numpy(b["hist"] @ gmat.T)
    gp = build_ground_pose_o2_inputs(hist_t, kp64, bb64, torch.from_numpy(hm_p), torch.from_numpy(ys_p))
    kp32, bb32 = kp64.to(torch.float32), bb64.to(torch.float32)
    jac_g = compute_homography_jacobian_world(bb32, torch.from_numpy(hm_p), torch.from_numpy(ys_p)).to(device)

    gd_g = dict(b["gd"])
    gd_g["history"] = hist_t.to(device=device, dtype=b["gd"]["history"].dtype)
    gd_g["bio_even"] = gp["bio_even"].to(device)
    gd_g["pose_vec_world"] = gp["pose_vec_world"].to(device)
    gd_g["signed_knee"] = gp["signed_knee"].to(device)
    gd_g["m_pose"] = gp["m_pose"].to(device)
    gd_g["bbox_h"] = bb32[:, :, 3].to(device)
    gd_g["ank_conf"] = (0.5 * (kp32[:, :, 15, 2] + kp32[:, :, 16, 2])).clamp(0.0, 1.0).to(device)
    ed_g = b["gd"]["edges"].clone()
    gt_e = gt.to(ed_g.dtype)
    ed_g[:, :, 0:2] = ed_g[:, :, 0:2] @ gt_e.T
    ed_g[:, :, 2:4] = ed_g[:, :, 2:4] @ gt_e.T
    gd_g["edges"] = ed_g

    with torch.inference_mode():
        sc_g = compute_split_anatomical_covisibility(
            kp32.to(device), bb32.to(device), gd_g["bio_even"], gd_g["pose_vec_world"], gd_g["signed_knee"], gd_g["quality"]
        )
        feat20 = build_conditioned_precursor_features(
            gd_g["history"], gd_g["bio_even"], gd_g["pose_vec_world"], gd_g["signed_knee"], gd_g["quality"],
            gd_g["m_pose"], gd_g["edges"], gd_g["is_car"], gd_g["nbr_mask"], gd_g["obs_dt"],
        )
    hist_np = hist_t.numpy()
    obs_dt_np, fut_s_np = gd_g["obs_dt"].cpu().numpy(), gd_g["fut_s"].cpu().numpy()
    pv_np, mp_np = gd_g["pose_vec_world"].cpu().numpy(), gd_g["m_pose"].cpu().numpy()
    cv_l2, _ = compute_last2_cv(hist_np, obs_dt_np, fut_s_np)
    cv_5p, _ = compute_five_point_ols_cv(hist_np, obs_dt_np, fut_s_np)
    obs_pt = compute_pose_trust_observables(hist_np, pv_np, mp_np, bb32[:, :, 3].numpy())
    sig_cv = compute_three_observable_cv_signals(
        hist_np, obs_dt_np, fut_s_np, gd_g["quality"].cpu().numpy(), mp_np, pv_np,
        bb32[:, :, 3].numpy(), ed_g.cpu().numpy(), gd_g["is_car"].cpu().numpy(), gd_g["nbr_mask"].cpu().numpy(),
    )
    ceph_g = extract_coco17_cephalocaudal_and_gaze(
        kp32.numpy(), bb32.numpy(), pv_np, gd_g["bio_even"].cpu().numpy(), gd_g["signed_knee"].cpu().numpy()
    )
    return {
        "gd": gd_g, "sc": sc_g, "jac": jac_g, "hist": hist_np, "pv": pv_np, "mp": mp_np,
        "cor_xy": pv_np[:, -1, 0], "cv_l2": cv_l2, "cv_5p": cv_5p, "obs_pt": obs_pt,
        "sig_cv": sig_cv, "feat20": feat20, "ceph": ceph_g, "edges_np": ed_g.cpu().numpy(),
        "iscar_np": gd_g["is_car"].cpu().numpy(), "nbrm_np": gd_g["nbr_mask"].cpu().numpy(),
        "obs_dt_np": obs_dt_np, "fut_s_np": fut_s_np,
        "path_len": np.linalg.norm(np.diff(hist_np, axis=1), axis=-1).sum(axis=1),
    }


def _infer_all_arms_single_path(st: dict, idx: np.ndarray, idx_g: torch.Tensor, fit: dict) -> dict[str, np.ndarray]:
    """Unified single-path inference: identical code path for accuracy AND all O(2) equivariance checks."""
    dt = fit["dt"]
    with torch.inference_mode():
        pk = st["hist"][idx, -1:, :] + compute_von_neumann_rimm_anchor(
            st["gd"]["history"][idx_g], st["gd"]["obs_dt"][idx_g], st["gd"]["fut_s"][idx_g], **fit["rcfg"]
        )["disp_world"].cpu().numpy()
        ot = _fwd_rimm(fit["m_po"], st["gd"], st["sc"], st["jac"], idx_g)
        pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
        p_snp = _fwd_rimm_nopose(fit["m_po"], st["gd"], st["sc"], st["jac"], idx_g)["paths"][:, 0].cpu().numpy()
        cal_te = fit["chf"](st["feat20"][idx_g], ot["act_logits"]).cpu().numpy()

    p_ft, _ = apply_foot_turn_pose_trust(p_snp, pwt[:, 0], _sub_obs(st["obs_pt"], idx), fit["pt_rule"])
    stt, spt = build_delayed_onset_start_stop_candidates(
        st["hist"][idx], st["cor_xy"][idx], np.full(len(idx), fit["med_st"]), st["fut_s_np"][idx], dt_obs=dt
    )
    stt_o2, spt_o2 = build_delayed_onset_start_stop_candidates(
        st["hist"][idx], st["cor_xy"][idx], np.full(len(idx), fit["med_st"]), st["fut_s_np"][idx], dt_obs=dt, strict_o2_zero_fallback=True
    )
    pwa = pwt.copy()
    pwa[:, 0], pwa[:, 1], pwa[:, 2] = p_ft, stt, spt
    pwa_o2 = pwt.copy()
    pwa_o2[:, 0], pwa_o2[:, 1], pwa_o2[:, 2] = p_ft, stt_o2, spt_o2

    pct_u = 1.0 / (1.0 + np.exp(-np.clip(cal_te * fit["a_u"][None] + fit["b_u"][None], -30.0, 30.0)))
    pct_s = 1.0 / (1.0 + np.exp(-np.clip(cal_te * fit["a_s"][None] + fit["b_s"][None], -30.0, 30.0)))
    va_dummy = np.ones((len(idx), 5), dtype=bool)
    ix_u = select_medoid_expected_ade(pwa, lgt, pct_u, va_dummy, beta=fit["beta"])
    ix_s = select_medoid_expected_ade(pwa, lgt, pct_s, va_dummy, beta=fit["beta"])
    ix_o2 = select_medoid_expected_ade(pwa_o2, lgt, pct_s, va_dummy, beta=fit["beta"])
    top1_u = apply_ekr6_regime_selector(pk, p_ft, pwa[np.arange(len(idx)), ix_u], st["path_len"][idx], fit["rcfg_s"])
    top1_s = apply_ekr6_regime_selector(pk, p_ft, pwa[np.arange(len(idx)), ix_s], st["path_len"][idx], fit["rcfg_s"])
    top1_o2 = apply_ekr6_regime_selector(pk, p_ft, pwa_o2[np.arange(len(idx)), ix_o2], st["path_len"][idx], fit["rcfg_o2"])

    sig_te = _sub_sig(st["sig_cv"], idx)
    sel_l2, _, _ = apply_three_signal_cv_selector(st["cv_l2"][idx], top1_u, sig_te, fit["sel_l2_cfg"])
    anc_eb, _ = compute_roughness_dual_cv_anchor(st["hist"][idx], st["obs_dt_np"][idx], st["fut_s_np"][idx], eta_max_5pt=fit["eb_dual"]["eta_max_5pt"])
    cons_eb = compute_slot_consensus_invariants(top1_u, anc_eb, st["fut_s_np"][idx], paths_k=pwa, logits=lgt)
    eb_top1, _ = apply_eb_residual_shrinkage(top1_u, anc_eb, st["fut_s_np"][idx], sig_te, cons_eb, fit["eb_dual"])

    act_m7 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    lg7 = np.concatenate([lgt.max(axis=1, keepdims=True), lgt], axis=1)

    # Untied FullPkg path (slot-0 = top1_u, untied L/R Platt, untied slot intercepts)
    p7_u = np.concatenate([top1_u[:, None], pwa], axis=1)
    c_u, uf_u = extract_causal_5f_pose_lr_cues(
        st["hist"][idx], st["obs_dt_np"][idx], st["pv"][idx], st["mp"][idx],
        st["ceph"]["u_gaze_world"][idx], st["ceph"]["gaze_valid"][idx], st["ceph"]["vis_upper"][idx],
        act_turn_diff=pct_u[:, 2] - pct_u[:, 3], return_u_fwd=True,
    )
    f_u = build_tnt_candidate_features(
        p7_u, lg7, st["hist"][idx], st["obs_dt_np"][idx], st["fut_s_np"][idx],
        st["cv_l2"][idx], st["cv_5p"][idx], st["edges_np"][idx], st["iscar_np"][idx], st["nbrm_np"][idx],
        pose_lr_cues=c_u, is_actual_slot_mask=act_m7, u_ref_fwd=uf_u,
    )
    p7_unc_u, _, _ = predict_tnt_parity_top1(f_u, p7_u, fit["md_unc_u"])
    p7_anc_u, _, _ = predict_tnt_parity_top1(f_u, p7_u, fit["md_anc_u"])

    # Symmetric O(2) Same-Path (slot-0 = top1_s, symmetric L/R Platt, tied {TurnL, TurnR} slot intercepts)
    p7_s = np.concatenate([top1_s[:, None], pwa], axis=1)
    td_s = compute_symmetric_turn_prob_diff(cal_te, fit["a_lr"], fit["b_lr"])
    c_s, uf_s = extract_causal_5f_pose_lr_cues(
        st["hist"][idx], st["obs_dt_np"][idx], st["pv"][idx], st["mp"][idx],
        st["ceph"]["u_gaze_world"][idx], st["ceph"]["gaze_valid"][idx], st["ceph"]["vis_upper"][idx],
        act_turn_diff=td_s, return_u_fwd=True,
    )
    f_s = build_tnt_candidate_features(
        p7_s, lg7, st["hist"][idx], st["obs_dt_np"][idx], st["fut_s_np"][idx],
        st["cv_l2"][idx], st["cv_5p"][idx], st["edges_np"][idx], st["iscar_np"][idx], st["nbrm_np"][idx],
        pose_lr_cues=c_s, is_actual_slot_mask=act_m7, u_ref_fwd=uf_s,
    )
    p7_unc_s, _, _ = predict_tnt_parity_top1(f_s, p7_s, fit["md_unc_s"])
    p7_anc_s, _, _ = predict_tnt_parity_top1(f_s, p7_s, fit["md_anc_s"])

    # Strict full-O(2) Same-Path (eliminates [1,0] fallback in Start/Stop candidates + symmetric Platt/slot intercepts)
    p7_o2 = np.concatenate([top1_o2[:, None], pwa_o2], axis=1)
    f_o2 = build_tnt_candidate_features(
        p7_o2, lg7, st["hist"][idx], st["obs_dt_np"][idx], st["fut_s_np"][idx],
        st["cv_l2"][idx], st["cv_5p"][idx], st["edges_np"][idx], st["iscar_np"][idx], st["nbrm_np"][idx],
        pose_lr_cues=c_s, is_actual_slot_mask=act_m7, u_ref_fwd=uf_s,
    )
    p7_unc_o2, _, _ = predict_tnt_parity_top1(f_o2, p7_o2, fit["md_unc_o2"])
    p7_anc_o2, _, _ = predict_tnt_parity_top1(f_o2, p7_o2, fit["md_anc_o2"])

    return {
        "Last2_CV": st["cv_l2"][idx],
        "Primary_Top1_CondMedoid": top1_u,
        "Primary_Top1_SymO2": top1_s,
        "Primary_Top1_StrictO2": top1_o2,
        "Selector_5Frame_Last2CV": sel_l2,
        "EB_DualCV_Top1": eb_top1,
        "P7_Unconstrained_FullPkg_Untied": p7_unc_u,
        "P7_Anchored_FullPkg_Untied": p7_anc_u,
        "P7_Unconstrained_SymO2_SamePath": p7_unc_s,
        "P7_Anchored_SymO2_SamePath": p7_anc_s,
        "P7_Unconstrained_StrictO2_SamePath": p7_unc_o2,
        "P7_Anchored_StrictO2_SamePath": p7_anc_o2,
        "_pwa": pwa,
        "_lgt": lgt,
    }


def _load_pinns_raw_camera_aux(meta_dir: Path, pose_npz: Path) -> dict:
    groups_raw, _, _ = load_site_windows(meta_dir)
    rows = [r for s in sorted(groups_raw) for r in groups_raw[s]]
    keys = [(str(r.clip), int(r.person_id), int(r.t0)) for r in rows]
    n = len(rows)
    with np.load(pose_npz, allow_pickle=False) as pz:
        ord_map = {k: i for i, k in enumerate(zip(pz["clip"].tolist(), pz["person_id"].tolist(), pz["t0"].tolist()))}
        ids = [ord_map[k] for k in keys]
        kpts_f64 = torch.from_numpy(pz["hist_kpts"][ids].copy()).double()
        bbox_f64 = torch.from_numpy(pz["hist_bbox"][ids].copy()).double()
    h_mats, y_sums, u_sizes = np.zeros((n, 3, 3)), np.zeros(n), np.zeros(n)
    for c in sorted({r.clip for r in rows}):
        cal = json.loads((meta_dir / "videos" / c.rsplit("_", 1)[0] / "calib.json").read_text())
        hm, ys = fit_pinns_ground_homography(cal)
        usz = float(cal.get("u_size", 1536.0))
        for i in [idx for idx, r in enumerate(rows) if r.clip == c]:
            h_mats[i], y_sums[i], u_sizes[i] = hm, ys, usz
    return {"kpts_f64": kpts_f64, "bbox_f64": bbox_f64, "h_mats": h_mats, "y_sums": y_sums, "u_sizes": u_sizes}


def run_pinns_w45_shard(b: dict, raw_cam: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
    dt, n, tf = 0.1, len(b["hist"]), b["truth"].shape[1]
    gd, grp_arr, jac_g = b["gd"], b["grp"], b["jac"]
    groups = sorted(set(grp_arr.tolist()))
    with torch.inference_mode():
        sc0 = compute_split_anatomical_covisibility(
            b["kpts"].to(device), b["bbox"].to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"]
        )
    ceph0 = extract_coco17_cephalocaudal_and_gaze(
        b["kpts"].numpy(), b["bbox"].numpy(), gd["pose_vec_world"].cpu().numpy(), gd["bio_even"].cpu().numpy(), gd["signed_knee"].cpu().numpy()
    )
    st_id = _build_state_from_extracted(b, sc0, ceph0, np.eye(2, dtype=np.float64), device)
    st_ext = {tnm: _build_state_from_extracted(b, sc0, ceph0, gm, device) for tnm, gm in O2_TRANSFORMS.items()}
    st_raw = {tnm: _build_state_from_raw_keypoints(b, raw_cam, gm, device) for tnm, gm in O2_TRANSFORMS.items()}

    ns, ng = len(seed_list), len(groups)
    err_s = {nm: np.zeros((ns, n, 6), dtype=np.float64) for nm in SAME_PATH_ARMS}
    dev_ext = {f"{nm}__{tnm}": np.zeros((ns, n), dtype=np.float64) for nm in SAME_PATH_ARMS for tnm in O2_TRANSFORMS}
    dev_raw = {f"{nm}__{tnm}": np.zeros((ns, n), dtype=np.float64) for nm in SAME_PATH_ARMS for tnm in O2_TRANSFORMS}
    pred_te = {nm: np.zeros((ns, n, tf, 2), dtype=np.float64) for nm in ("Primary_Top1_CondMedoid", "Primary_Top1_SymO2", "Selector_5Frame_Last2CV", "EB_DualCV_Top1", "P7_Anchored_FullPkg_Untied", "P7_Anchored_SymO2_SamePath")}
    pwa_te = np.zeros((ns, n, 6, tf, 2), dtype=np.float64)
    lgt_te = np.zeros((ns, n, 6), dtype=np.float64)
    oof_u_fold = np.zeros((ns, ng, n, tf, 2), dtype=np.float64)
    oof_ent_fold = np.zeros((ns, ng, n), dtype=np.float64)
    oof_spr_fold = np.zeros((ns, ng, n), dtype=np.float64)
    t0 = time.perf_counter()

    for si, seed in enumerate(seed_list):
        for gi, held in enumerate(groups):
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_g, tr_g = torch.from_numpy(te).to(device), torch.from_numpy(tr).to(device)
            rcfg = calibrate_source_rimm_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], grp_arr[tr])
            with torch.inference_mode():
                pk_tr = st_id["hist"][tr, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **rcfg)["disp_world"].cpu().numpy()
            m_po = fit_rimm_scpa_swa_fold(seed, True, True, rcfg, grp_arr, gd, sc0, jac_g, tr, 128, epochs, 1.8e-3, device)

            oof_ml, oof_cal = np.zeros((len(tr), 6)), np.zeros((len(tr), 5))
            oof_pk, oof_snp = np.zeros((len(tr), 6, tf, 2)), np.zeros((len(tr), tf, 2))
            for gv in sorted(set(grp_arr[tr].tolist())):
                vml = grp_arr[tr] == gv
                itr, iva = tr[~vml], tr[vml]
                iva_g, itr_g = torch.from_numpy(iva).to(device), torch.from_numpy(itr).to(device)
                mi = fit_rimm_scpa_swa_fold(seed + 19, True, True, rcfg, grp_arr, gd, sc0, jac_g, itr, 128, max(16, epochs // 2), 1.8e-3, device)
                with torch.inference_mode():
                    oo, otr = _fwd_rimm(mi, gd, sc0, jac_g, iva_g), _fwd_rimm(mi, gd, sc0, jac_g, itr_g)
                    oof_ml[vml], oof_pk[vml] = oo["logits"].cpu().numpy(), oo["paths"].cpu().numpy()
                    oof_snp[vml] = _fwd_rimm_nopose(mi, gd, sc0, jac_g, iva_g)["paths"][:, 0].cpu().numpy()
                chi = _fit_cond_precursor_head(seed + 19, st_id["feat20"], otr["act_logits"].detach(), gd["y_act"][itr_g], gd["valid_act"][itr_g], itr, device)
                with torch.inference_mode():
                    oof_cal[vml] = chi(st_id["feat20"][iva_g], oo["act_logits"]).cpu().numpy()

            pt_rules = fit_source_pose_trust_rules(st_id["cv_l2"][tr], oof_snp, oof_pk[:, 0], b["truth"][tr], _sub_obs(st_id["obs_pt"], tr), grp_arr[tr])
            oof_ft, _ = apply_foot_turn_pose_trust(oof_snp, oof_pk[:, 0], _sub_obs(st_id["obs_pt"], tr), pt_rules["foot_turn_pose"])
            med_st = float(np.median(b["onset"][tr][b["ya"][tr, 0], 0]) * dt) if b["ya"][tr, 0].any() else 0.7
            st_o, sp_o = build_delayed_onset_start_stop_candidates(st_id["hist"][tr], st_id["cor_xy"][tr], np.full(len(tr), med_st), st_id["fut_s_np"][tr], dt_obs=dt)
            st_o2, sp_o2 = build_delayed_onset_start_stop_candidates(st_id["hist"][tr], st_id["cor_xy"][tr], np.full(len(tr), med_st), st_id["fut_s_np"][tr], dt_obs=dt, strict_o2_zero_fallback=True)
            oof_a = oof_pk.copy(); oof_a[:, 0], oof_a[:, 1], oof_a[:, 2] = oof_ft, st_o, sp_o
            oof_a_o2 = oof_pk.copy(); oof_a_o2[:, 0], oof_a_o2[:, 1], oof_a_o2[:, 2] = oof_ft, st_o2, sp_o2
            cc = fit_strict_source_platt_and_slot_selector(oof_ml, oof_cal, oof_a, b["truth"][tr], b["ya"][tr], b["va"][tr])
            a_lr, b_lr = fit_symmetric_lr_platt_pair(oof_cal, b["ya"][tr], b["va"][tr])
            a_u, b_u = np.asarray(cc["a_pl"], dtype=np.float64), np.asarray(cc["b_pl"], dtype=np.float64)
            a_s, b_s = a_u.copy(), b_u.copy(); a_s[2] = a_s[3] = a_lr; b_s[2] = b_s[3] = b_lr
            beta = max(float(cc["beta"]), 0.15)

            pco_u = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * a_u[None] + b_u[None], -30.0, 30.0)))
            pco_s = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * a_s[None] + b_s[None], -30.0, 30.0)))
            ixo_u = select_medoid_expected_ade(oof_a, oof_ml, pco_u, b["va"][tr], beta=beta)
            ixo_s = select_medoid_expected_ade(oof_a, oof_ml, pco_s, b["va"][tr], beta=beta)
            ixo_o2 = select_medoid_expected_ade(oof_a_o2, oof_ml, pco_s, b["va"][tr], beta=beta)
            rcfg_s = fit_site_balanced_pcr6_oof_selector(pk_tr, oof_ft, oof_a[np.arange(len(tr)), ixo_u], b["truth"][tr], st_id["path_len"][tr], grp_arr[tr])
            rcfg_o2 = fit_site_balanced_pcr6_oof_selector(pk_tr, oof_ft, oof_a_o2[np.arange(len(tr)), ixo_o2], b["truth"][tr], st_id["path_len"][tr], grp_arr[tr])
            oof_top1_u = apply_ekr6_regime_selector(pk_tr, oof_ft, oof_a[np.arange(len(tr)), ixo_u], st_id["path_len"][tr], rcfg_s)
            oof_top1_s = apply_ekr6_regime_selector(pk_tr, oof_ft, oof_a[np.arange(len(tr)), ixo_s], st_id["path_len"][tr], rcfg_s)
            oof_top1_o2 = apply_ekr6_regime_selector(pk_tr, oof_ft, oof_a_o2[np.arange(len(tr)), ixo_o2], st_id["path_len"][tr], rcfg_o2)

            sig_tr = _sub_sig(st_id["sig_cv"], tr)
            sel_l2_cfg = fit_oof_three_signal_cv_selector(st_id["cv_l2"][tr], oof_top1_u, b["truth"][tr], sig_tr, grp_arr[tr])
            eb_dual = fit_oof_eb_residual_shrinkage(oof_top1_u, st_id["hist"][tr], st_id["obs_dt_np"][tr], st_id["fut_s_np"][tr], b["truth"][tr], sig_tr, grp_arr[tr], paths_k=oof_a, logits=oof_ml)
            cons_oof = compute_slot_consensus_invariants(oof_top1_u, st_id["cv_l2"][tr], st_id["fut_s_np"][tr], paths_k=oof_a, logits=oof_ml)
            oof_u_fold[si, gi, tr] = oof_top1_u
            oof_ent_fold[si, gi, tr] = cons_oof["slot_entropy"]
            oof_spr_fold[si, gi, tr] = cons_oof["slot_spread_rate"].mean(axis=1)

            act_m7 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            lg7_tr = np.concatenate([oof_ml.max(axis=1, keepdims=True), oof_ml], axis=1)
            p7_tr_u = np.concatenate([oof_top1_u[:, None], oof_a], axis=1)
            c_tr_u, uf_tr_u = extract_causal_5f_pose_lr_cues(st_id["hist"][tr], st_id["obs_dt_np"][tr], st_id["pv"][tr], st_id["mp"][tr], st_id["ceph"]["u_gaze_world"][tr], st_id["ceph"]["gaze_valid"][tr], st_id["ceph"]["vis_upper"][tr], act_turn_diff=pco_u[:, 2] - pco_u[:, 3], return_u_fwd=True)
            f_tr_u = build_tnt_candidate_features(p7_tr_u, lg7_tr, st_id["hist"][tr], st_id["obs_dt_np"][tr], st_id["fut_s_np"][tr], st_id["cv_l2"][tr], st_id["cv_5p"][tr], st_id["edges_np"][tr], st_id["iscar_np"][tr], st_id["nbrm_np"][tr], pose_lr_cues=c_tr_u, is_actual_slot_mask=act_m7, u_ref_fwd=uf_tr_u)
            md_unc_u = fit_oof_tnt_parity_scorer(f_tr_u, p7_tr_u, b["truth"][tr], grp_arr[tr], allow_anchor_margin=False)
            md_anc_u = fit_oof_tnt_parity_scorer(f_tr_u, p7_tr_u, b["truth"][tr], grp_arr[tr], allow_anchor_margin=True)

            p7_tr_s = np.concatenate([oof_top1_s[:, None], oof_a], axis=1)
            td_tr_s = compute_symmetric_turn_prob_diff(oof_cal, a_lr, b_lr)
            c_tr_s, uf_tr_s = extract_causal_5f_pose_lr_cues(st_id["hist"][tr], st_id["obs_dt_np"][tr], st_id["pv"][tr], st_id["mp"][tr], st_id["ceph"]["u_gaze_world"][tr], st_id["ceph"]["gaze_valid"][tr], st_id["ceph"]["vis_upper"][tr], act_turn_diff=td_tr_s, return_u_fwd=True)
            f_tr_s = build_tnt_candidate_features(p7_tr_s, lg7_tr, st_id["hist"][tr], st_id["obs_dt_np"][tr], st_id["fut_s_np"][tr], st_id["cv_l2"][tr], st_id["cv_5p"][tr], st_id["edges_np"][tr], st_id["iscar_np"][tr], st_id["nbrm_np"][tr], pose_lr_cues=c_tr_s, is_actual_slot_mask=act_m7, u_ref_fwd=uf_tr_s)
            md_unc_s = fit_oof_tnt_parity_scorer(f_tr_s, p7_tr_s, b["truth"][tr], grp_arr[tr], allow_anchor_margin=False, symmetric_turn_pair=(4, 5))
            md_anc_s = fit_oof_tnt_parity_scorer(f_tr_s, p7_tr_s, b["truth"][tr], grp_arr[tr], allow_anchor_margin=True, symmetric_turn_pair=(4, 5))

            p7_tr_o2 = np.concatenate([oof_top1_o2[:, None], oof_a_o2], axis=1)
            f_tr_o2 = build_tnt_candidate_features(p7_tr_o2, lg7_tr, st_id["hist"][tr], st_id["obs_dt_np"][tr], st_id["fut_s_np"][tr], st_id["cv_l2"][tr], st_id["cv_5p"][tr], st_id["edges_np"][tr], st_id["iscar_np"][tr], st_id["nbrm_np"][tr], pose_lr_cues=c_tr_s, is_actual_slot_mask=act_m7, u_ref_fwd=uf_tr_s)
            md_unc_o2 = fit_oof_tnt_parity_scorer(f_tr_o2, p7_tr_o2, b["truth"][tr], grp_arr[tr], allow_anchor_margin=False, symmetric_turn_pair=(4, 5))
            md_anc_o2 = fit_oof_tnt_parity_scorer(f_tr_o2, p7_tr_o2, b["truth"][tr], grp_arr[tr], allow_anchor_margin=True, symmetric_turn_pair=(4, 5))

            with torch.inference_mode():
                otrf = _fwd_rimm(m_po, gd, sc0, jac_g, tr_g)
            chf = _fit_cond_precursor_head(seed, st_id["feat20"], otrf["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr, device)

            fit_pack = {
                "dt": dt, "rcfg": rcfg, "m_po": m_po, "chf": chf, "pt_rule": pt_rules["foot_turn_pose"],
                "med_st": med_st, "a_u": a_u, "b_u": b_u, "a_s": a_s, "b_s": b_s, "a_lr": a_lr, "b_lr": b_lr,
                "beta": beta, "rcfg_s": rcfg_s, "rcfg_o2": rcfg_o2, "sel_l2_cfg": sel_l2_cfg, "eb_dual": eb_dual,
                "md_unc_u": md_unc_u, "md_anc_u": md_anc_u, "md_unc_s": md_unc_s, "md_anc_s": md_anc_s,
                "md_unc_o2": md_unc_o2, "md_anc_o2": md_anc_o2,
            }
            out_0 = _infer_all_arms_single_path(st_id, te, te_g, fit_pack)
            for nm in SAME_PATH_ARMS:
                err_s[nm][si, te] = horizon_and_post_onset_errors(out_0[nm], b["truth"][te], b["onset"][te], dt=dt)
            for nm in pred_te:
                pred_te[nm][si, te] = out_0[nm]
            pwa_te[si, te], lgt_te[si, te] = out_0["_pwa"], out_0["_lgt"]

            for tnm, gm in O2_TRANSFORMS.items():
                oe = _infer_all_arms_single_path(st_ext[tnm], te, te_g, fit_pack)
                oraw = _infer_all_arms_single_path(st_raw[tnm], te, te_g, fit_pack)
                for nm in SAME_PATH_ARMS:
                    dev_ext[f"{nm}__{tnm}"][si, te] = np.linalg.norm((out_0[nm] @ gm.T) - oe[nm], axis=-1).mean(axis=-1)
                    dev_raw[f"{nm}__{tnm}"][si, te] = np.linalg.norm((out_0[nm] @ gm.T) - oraw[nm], axis=-1).mean(axis=-1)
        print(f"[W45 PINNS] seed={seed} ({si+1}/{ns}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    return {
        **{f"perr__{k}": v for k, v in err_s.items()},
        **{f"pext__{k}": v for k, v in dev_ext.items()},
        **{f"praw__{k}": v for k, v in dev_raw.items()},
        **{f"ppred__{k}": v for k, v in pred_te.items()},
        "ppwa_te": pwa_te, "plgt_te": lgt_te,
        "poof_top1_u": oof_u_fold, "poof_ent": oof_ent_fold, "poof_spr": oof_spr_fold,
    }


def run_jrdb_w45_shard(data: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    tr_ids, te_ids = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    n_tr, n_te, tf = len(tr_ids), len(te_ids), truth_np.shape[1]
    obs_dt_np = np.full((len(hist_np), 1), 0.4, dtype=np.float64)
    fut_s_all = np.broadcast_to(np.arange(1, tf + 1, dtype=np.float64)[None, :] * 0.4, (len(hist_np), tf)).copy()

    gd = {k: data[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd["obs_dt"] = torch.from_numpy(obs_dt_np).to(device)
    gd["fut_s"] = torch.from_numpy(fut_s_all).to(device)
    gd["y_act"], gd["valid_act"] = torch.from_numpy(ya_np).to(device), torch.from_numpy(va_np).to(device)
    tr_g, te_g = torch.from_numpy(tr_ids).to(device), torch.from_numpy(te_ids).to(device)

    jb = {"gd": gd, "jac": None, "hist": hist_np, "bbox": torch.from_numpy(data["boxes_2d"])}
    ceph3 = extract_blazepose33_cephalocaudal_and_gaze(data["joints_3d"], data["pose_vec_world"].numpy(), data["bio_even"].numpy(), data["signed_knee"].numpy())
    with torch.inference_mode():
        sc0 = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
        rcfg = calibrate_source_rimm_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], data["location"][tr_ids])
        pk_tr = hist_np[tr_ids, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **rcfg)["disp_world"].cpu().numpy()

    st_id = _build_state_from_extracted(jb, sc0, ceph3, np.eye(2, dtype=np.float64), device)
    st_ext = {tnm: _build_state_from_extracted(jb, sc0, ceph3, gm, device) for tnm, gm in O2_TRANSFORMS.items()}

    ns = len(seed_list)
    err_s = {nm: np.zeros((ns, n_te, 6), dtype=np.float64) for nm in SAME_PATH_ARMS}
    dev_ext = {f"{nm}__{tnm}": np.zeros((ns, n_te), dtype=np.float64) for nm in SAME_PATH_ARMS for tnm in O2_TRANSFORMS}
    pred_te = {nm: np.zeros((ns, n_te, tf, 2), dtype=np.float64) for nm in ("Primary_Top1_CondMedoid", "Primary_Top1_SymO2", "Selector_5Frame_Last2CV", "EB_DualCV_Top1", "P7_Anchored_FullPkg_Untied", "P7_Anchored_SymO2_SamePath")}
    pwa_te = np.zeros((ns, n_te, 6, tf, 2), dtype=np.float64)
    lgt_te = np.zeros((ns, n_te, 6), dtype=np.float64)
    oof_u = np.zeros((ns, n_tr, tf, 2), dtype=np.float64)
    oof_ent = np.zeros((ns, n_tr), dtype=np.float64)
    oof_spr = np.zeros((ns, n_tr), dtype=np.float64)
    locs_tr = sorted(set(data["location"][tr_ids].tolist()))
    t0 = time.perf_counter()

    for si, sd in enumerate(seed_list):
        m_po = fit_rimm_scpa_swa_fold(sd, True, False, rcfg, data["location"], gd, sc0, None, tr_ids, 96, epochs, 1.8e-3, device)
        oof_ml, oof_cal = np.zeros((n_tr, 6)), np.zeros((n_tr, 5))
        oof_pk, oof_snp = np.zeros((n_tr, 6, tf, 2)), np.zeros((n_tr, tf, 2))
        for lv in locs_tr:
            vml = data["location"][tr_ids] == lv
            itr, iva = tr_ids[~vml], tr_ids[vml]
            if len(itr) == 0:
                continue
            iva_g, itr_g = torch.from_numpy(iva).to(device), torch.from_numpy(itr).to(device)
            mi = fit_rimm_scpa_swa_fold(sd + 29, True, False, rcfg, data["location"], gd, sc0, None, itr, 96, max(14, epochs // 2), 1.8e-3, device)
            with torch.inference_mode():
                oo, otr = _fwd_rimm(mi, gd, sc0, None, iva_g), _fwd_rimm(mi, gd, sc0, None, itr_g)
                oof_ml[vml], oof_pk[vml] = oo["logits"].cpu().numpy(), oo["paths"].cpu().numpy()
                oof_snp[vml] = _fwd_rimm_nopose(mi, gd, sc0, None, iva_g)["paths"][:, 0].cpu().numpy()
            chi = _fit_cond_precursor_head(sd + 29, st_id["feat20"], otr["act_logits"].detach(), gd["y_act"][itr_g], gd["valid_act"][itr_g], itr, device)
            with torch.inference_mode():
                oof_cal[vml] = chi(st_id["feat20"][iva_g], oo["act_logits"]).cpu().numpy()

        pt_r = fit_source_pose_trust_rules(st_id["cv_l2"][tr_ids], oof_snp, oof_pk[:, 0], truth_np[tr_ids], _sub_obs(st_id["obs_pt"], tr_ids), data["location"][tr_ids])
        oof_ft, _ = apply_foot_turn_pose_trust(oof_snp, oof_pk[:, 0], _sub_obs(st_id["obs_pt"], tr_ids), pt_r["foot_turn_pose"])
        med_st = float(np.median(on_np[tr_ids][ya_np[tr_ids, 0], 0]) * 0.4) if ya_np[tr_ids, 0].any() else 0.8
        st_o, sp_o = build_delayed_onset_start_stop_candidates(st_id["hist"][tr_ids], st_id["cor_xy"][tr_ids], np.full(n_tr, med_st), st_id["fut_s_np"][tr_ids], dt_obs=0.4)
        st_o2, sp_o2 = build_delayed_onset_start_stop_candidates(st_id["hist"][tr_ids], st_id["cor_xy"][tr_ids], np.full(n_tr, med_st), st_id["fut_s_np"][tr_ids], dt_obs=0.4, strict_o2_zero_fallback=True)
        oof_a = oof_pk.copy(); oof_a[:, 0], oof_a[:, 1], oof_a[:, 2] = oof_ft, st_o, sp_o
        oof_a_o2 = oof_pk.copy(); oof_a_o2[:, 0], oof_a_o2[:, 1], oof_a_o2[:, 2] = oof_ft, st_o2, sp_o2
        cc = fit_strict_source_platt_and_slot_selector(oof_ml, oof_cal, oof_a, truth_np[tr_ids], ya_np[tr_ids], va_np[tr_ids])
        a_lr, b_lr = fit_symmetric_lr_platt_pair(oof_cal, ya_np[tr_ids], va_np[tr_ids])
        a_u, b_u = np.asarray(cc["a_pl"], dtype=np.float64), np.asarray(cc["b_pl"], dtype=np.float64)
        a_s, b_s = a_u.copy(), b_u.copy(); a_s[2] = a_s[3] = a_lr; b_s[2] = b_s[3] = b_lr
        beta = max(float(cc["beta"]), 0.15)
        pco_u = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * a_u[None] + b_u[None], -30.0, 30.0)))
        pco_s = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * a_s[None] + b_s[None], -30.0, 30.0)))
        ixo_u = select_medoid_expected_ade(oof_a, oof_ml, pco_u, va_np[tr_ids], beta=beta)
        ixo_s = select_medoid_expected_ade(oof_a, oof_ml, pco_s, va_np[tr_ids], beta=beta)
        ixo_o2 = select_medoid_expected_ade(oof_a_o2, oof_ml, pco_s, va_np[tr_ids], beta=beta)
        rcfg_s = fit_site_balanced_pcr6_oof_selector(pk_tr, oof_ft, oof_a[np.arange(n_tr), ixo_u], truth_np[tr_ids], st_id["path_len"][tr_ids], data["location"][tr_ids])
        rcfg_o2 = fit_site_balanced_pcr6_oof_selector(pk_tr, oof_ft, oof_a_o2[np.arange(n_tr), ixo_o2], truth_np[tr_ids], st_id["path_len"][tr_ids], data["location"][tr_ids])
        oof_top1_u = apply_ekr6_regime_selector(pk_tr, oof_ft, oof_a[np.arange(n_tr), ixo_u], st_id["path_len"][tr_ids], rcfg_s)
        oof_top1_s = apply_ekr6_regime_selector(pk_tr, oof_ft, oof_a[np.arange(n_tr), ixo_s], st_id["path_len"][tr_ids], rcfg_s)
        oof_top1_o2 = apply_ekr6_regime_selector(pk_tr, oof_ft, oof_a_o2[np.arange(n_tr), ixo_o2], st_id["path_len"][tr_ids], rcfg_o2)

        sig_tr = _sub_sig(st_id["sig_cv"], tr_ids)
        sel_l2_cfg = fit_oof_three_signal_cv_selector(st_id["cv_l2"][tr_ids], oof_top1_u, truth_np[tr_ids], sig_tr, data["location"][tr_ids])
        eb_dual = fit_oof_eb_residual_shrinkage(oof_top1_u, st_id["hist"][tr_ids], st_id["obs_dt_np"][tr_ids], st_id["fut_s_np"][tr_ids], truth_np[tr_ids], sig_tr, data["location"][tr_ids], paths_k=oof_a, logits=oof_ml)
        cons_oof = compute_slot_consensus_invariants(oof_top1_u, st_id["cv_l2"][tr_ids], st_id["fut_s_np"][tr_ids], paths_k=oof_a, logits=oof_ml)
        oof_u[si], oof_ent[si], oof_spr[si] = oof_top1_u, cons_oof["slot_entropy"], cons_oof["slot_spread_rate"].mean(axis=1)

        act_m7 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        lg7_tr = np.concatenate([oof_ml.max(axis=1, keepdims=True), oof_ml], axis=1)
        p7_tr_u = np.concatenate([oof_top1_u[:, None], oof_a], axis=1)
        c_tr_u, uf_tr_u = extract_causal_5f_pose_lr_cues(st_id["hist"][tr_ids], st_id["obs_dt_np"][tr_ids], st_id["pv"][tr_ids], st_id["mp"][tr_ids], st_id["ceph"]["u_gaze_world"][tr_ids], st_id["ceph"]["gaze_valid"][tr_ids], st_id["ceph"]["vis_upper"][tr_ids], act_turn_diff=pco_u[:, 2] - pco_u[:, 3], return_u_fwd=True)
        f_tr_u = build_tnt_candidate_features(p7_tr_u, lg7_tr, st_id["hist"][tr_ids], st_id["obs_dt_np"][tr_ids], st_id["fut_s_np"][tr_ids], st_id["cv_l2"][tr_ids], st_id["cv_5p"][tr_ids], st_id["edges_np"][tr_ids], st_id["iscar_np"][tr_ids], st_id["nbrm_np"][tr_ids], pose_lr_cues=c_tr_u, is_actual_slot_mask=act_m7, u_ref_fwd=uf_tr_u)
        md_unc_u = fit_oof_tnt_parity_scorer(f_tr_u, p7_tr_u, truth_np[tr_ids], data["location"][tr_ids], allow_anchor_margin=False)
        md_anc_u = fit_oof_tnt_parity_scorer(f_tr_u, p7_tr_u, truth_np[tr_ids], data["location"][tr_ids], allow_anchor_margin=True)

        p7_tr_s = np.concatenate([oof_top1_s[:, None], oof_a], axis=1)
        td_tr_s = compute_symmetric_turn_prob_diff(oof_cal, a_lr, b_lr)
        c_tr_s, uf_tr_s = extract_causal_5f_pose_lr_cues(st_id["hist"][tr_ids], st_id["obs_dt_np"][tr_ids], st_id["pv"][tr_ids], st_id["mp"][tr_ids], st_id["ceph"]["u_gaze_world"][tr_ids], st_id["ceph"]["gaze_valid"][tr_ids], st_id["ceph"]["vis_upper"][tr_ids], act_turn_diff=td_tr_s, return_u_fwd=True)
        f_tr_s = build_tnt_candidate_features(p7_tr_s, lg7_tr, st_id["hist"][tr_ids], st_id["obs_dt_np"][tr_ids], st_id["fut_s_np"][tr_ids], st_id["cv_l2"][tr_ids], st_id["cv_5p"][tr_ids], st_id["edges_np"][tr_ids], st_id["iscar_np"][tr_ids], st_id["nbrm_np"][tr_ids], pose_lr_cues=c_tr_s, is_actual_slot_mask=act_m7, u_ref_fwd=uf_tr_s)
        md_unc_s = fit_oof_tnt_parity_scorer(f_tr_s, p7_tr_s, truth_np[tr_ids], data["location"][tr_ids], allow_anchor_margin=False, symmetric_turn_pair=(4, 5))
        md_anc_s = fit_oof_tnt_parity_scorer(f_tr_s, p7_tr_s, truth_np[tr_ids], data["location"][tr_ids], allow_anchor_margin=True, symmetric_turn_pair=(4, 5))

        p7_tr_o2 = np.concatenate([oof_top1_o2[:, None], oof_a_o2], axis=1)
        f_tr_o2 = build_tnt_candidate_features(p7_tr_o2, lg7_tr, st_id["hist"][tr_ids], st_id["obs_dt_np"][tr_ids], st_id["fut_s_np"][tr_ids], st_id["cv_l2"][tr_ids], st_id["cv_5p"][tr_ids], st_id["edges_np"][tr_ids], st_id["iscar_np"][tr_ids], st_id["nbrm_np"][tr_ids], pose_lr_cues=c_tr_s, is_actual_slot_mask=act_m7, u_ref_fwd=uf_tr_s)
        md_unc_o2 = fit_oof_tnt_parity_scorer(f_tr_o2, p7_tr_o2, truth_np[tr_ids], data["location"][tr_ids], allow_anchor_margin=False, symmetric_turn_pair=(4, 5))
        md_anc_o2 = fit_oof_tnt_parity_scorer(f_tr_o2, p7_tr_o2, truth_np[tr_ids], data["location"][tr_ids], allow_anchor_margin=True, symmetric_turn_pair=(4, 5))

        with torch.inference_mode():
            otrf = _fwd_rimm(m_po, gd, sc0, None, tr_g)
        chf = _fit_cond_precursor_head(sd, st_id["feat20"], otrf["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr_ids, device)
        fit_pack = {
            "dt": 0.4, "rcfg": rcfg, "m_po": m_po, "chf": chf, "pt_rule": pt_r["foot_turn_pose"],
            "med_st": med_st, "a_u": a_u, "b_u": b_u, "a_s": a_s, "b_s": b_s, "a_lr": a_lr, "b_lr": b_lr,
            "beta": beta, "rcfg_s": rcfg_s, "rcfg_o2": rcfg_o2, "sel_l2_cfg": sel_l2_cfg, "eb_dual": eb_dual,
            "md_unc_u": md_unc_u, "md_anc_u": md_anc_u, "md_unc_s": md_unc_s, "md_anc_s": md_anc_s,
            "md_unc_o2": md_unc_o2, "md_anc_o2": md_anc_o2,
        }
        out_0 = _infer_all_arms_single_path(st_id, te_ids, te_g, fit_pack)
        for nm in SAME_PATH_ARMS:
            err_s[nm][si] = horizon_and_post_onset_errors(out_0[nm], truth_np[te_ids], on_np[te_ids], dt=0.4)
        for nm in pred_te:
            pred_te[nm][si] = out_0[nm]
        pwa_te[si], lgt_te[si] = out_0["_pwa"], out_0["_lgt"]
        for tnm, gm in O2_TRANSFORMS.items():
            oe = _infer_all_arms_single_path(st_ext[tnm], te_ids, te_g, fit_pack)
            for nm in SAME_PATH_ARMS:
                dev_ext[f"{nm}__{tnm}"][si] = np.linalg.norm((out_0[nm] @ gm.T) - oe[nm], axis=-1).mean(axis=-1)
        print(f"[W45 JRDB] seed={sd} ({si+1}/{ns}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    return {
        **{f"jerr__{k}": v for k, v in err_s.items()},
        **{f"jext__{k}": v for k, v in dev_ext.items()},
        **{f"jpred__{k}": v for k, v in pred_te.items()},
        "jpwa_te": pwa_te, "jlgt_te": lgt_te,
        "joof_top1_u": oof_u, "joof_ent": oof_ent, "joof_spr": oof_spr,
    }


CONFIG_META: dict[str, dict[str, str]] = {
    "Last2_CV": {"margin_mode": "n/a", "candidate_pool": "single_last2_cv", "slot0_preferred": "Last2_CV", "platt_and_slot_tying": "deterministic_kinematic"},
    "Primary_Top1_CondMedoid": {"margin_mode": "n/a", "candidate_pool": "6_slots_cond_medoid_plus_ekr6_gate", "slot0_preferred": "Primary_FootTurn_Slot0", "platt_and_slot_tying": "untied_5class_platt"},
    "Primary_Top1_SymO2": {"margin_mode": "n/a", "candidate_pool": "6_slots_cond_medoid_plus_ekr6_gate", "slot0_preferred": "Primary_FootTurn_Slot0", "platt_and_slot_tying": "symmetric_tied_lr_platt (legacy [1,0] zero-pose fallback)"},
    "Primary_Top1_StrictO2": {"margin_mode": "n/a", "candidate_pool": "6_slots_strict_o2_zero_fallback", "slot0_preferred": "Primary_FootTurn_Slot0", "platt_and_slot_tying": "symmetric_tied_lr_platt_and_zero_vec_fallback"},
    "Selector_5Frame_Last2CV": {"margin_mode": "hard_binary_tau", "candidate_pool": "{Last2_CV, Primary_Top1_CondMedoid}", "slot0_preferred": "Primary_Top1_CondMedoid", "platt_and_slot_tying": "untied_primary_plus_o2_inv_3signals"},
    "EB_DualCV_Top1": {"margin_mode": "quartic_shrinkage", "candidate_pool": "continuous_blend(DualCV, Primary_Top1_CondMedoid)", "slot0_preferred": "Primary_Top1_CondMedoid", "platt_and_slot_tying": "untied_primary_plus_o2_inv_eb"},
    "P7_Unconstrained_FullPkg_Untied": {"margin_mode": "unconstrained_zero_margin", "candidate_pool": "{Primary_Top1_CondMedoid U 6_slots}", "slot0_preferred": "Primary_Top1_CondMedoid (untied)", "platt_and_slot_tying": "untied_lr_platt_and_untied_slot_bias"},
    "P7_Anchored_FullPkg_Untied": {"margin_mode": "oof_anchor_margin", "candidate_pool": "{Primary_Top1_CondMedoid U 6_slots}", "slot0_preferred": "Primary_Top1_CondMedoid (untied)", "platt_and_slot_tying": "untied_lr_platt_and_untied_slot_bias"},
    "P7_Unconstrained_SymO2_SamePath": {"margin_mode": "unconstrained_zero_margin", "candidate_pool": "{Primary_Top1_SymO2 U 6_slots}", "slot0_preferred": "Primary_Top1_SymO2 (legacy [1,0] fallback)", "platt_and_slot_tying": "symmetric_tied_lr_platt_and_tied_turn_slot_bias"},
    "P7_Anchored_SymO2_SamePath": {"margin_mode": "oof_anchor_margin", "candidate_pool": "{Primary_Top1_SymO2 U 6_slots}", "slot0_preferred": "Primary_Top1_SymO2 (legacy [1,0] fallback)", "platt_and_slot_tying": "symmetric_tied_lr_platt_and_tied_turn_slot_bias"},
    "P7_Unconstrained_StrictO2_SamePath": {"margin_mode": "unconstrained_zero_margin", "candidate_pool": "{Primary_Top1_StrictO2 U 6_slots_strict_o2}", "slot0_preferred": "Primary_Top1_StrictO2", "platt_and_slot_tying": "symmetric_tied_lr_platt_tied_turn_slot_bias_and_zero_vec_fallback"},
    "P7_Anchored_StrictO2_SamePath": {"margin_mode": "oof_anchor_margin", "candidate_pool": "{Primary_Top1_StrictO2 U 6_slots_strict_o2}", "slot0_preferred": "Primary_Top1_StrictO2", "platt_and_slot_tying": "symmetric_tied_lr_platt_tied_turn_slot_bias_and_zero_vec_fallback"},
}


def _site_eq_ade_fde(err_5s: np.ndarray, mask: np.ndarray, grp: np.ndarray) -> dict[str, float]:
    m_err = err_5s[:, mask].mean(axis=0)  # (M, 6)
    g_m = grp[mask]
    ug = sorted(set(g_m.tolist()))
    ade = float(np.mean([m_err[g_m == g, 0].mean() for g in ug]))
    fde = float(np.mean([m_err[g_m == g, 1].mean() for g in ug]))
    return {"ade1_m": round(ade, 6), "fde1_m": round(fde, 6), "pooled_ade1_m": round(float(m_err[:, 0].mean()), 6), "pooled_fde1_m": round(float(m_err[:, 1].mean()), 6)}


def _build_args_ns(inp_dir: Path, repo_dir: Path) -> argparse.Namespace:
    return argparse.Namespace(
        meta_dir=inp_dir / "pinns_meta",
        pose_npz=inp_dir / "pose.npz",
        joint_zip=inp_dir / "outputs/Kaggle_PINNS_四地五帧联合动作与轨迹.zip",
        explicit_audit_json=repo_dir / "data/annotations/pinns_explicit_241_visual_audit.json",
        wave24_labels_json=repo_dir / "data/annotations/pinns_blind_raw_video_emergence_labels.json",
        video_cache_dir=inp_dir / "video_cache",
        causal_map_bin=None,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("shard", "merge"), required=True)
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--shard-dir", type=Path, required=True)
    ap.add_argument("--seed-idx", type=int, default=0)
    ap.add_argument("--epochs-pinns", type=int, default=36)
    ap.add_argument("--epochs-jrdb", type=int, default=30)
    ap.add_argument("--out-json", type=Path, default=Path("results/wave45_same_path_o2_accuracy_and_mirror_5seed_verified.json"))
    ap.add_argument("--cache-npz", type=Path, default=None)
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    device = torch.device("cpu")
    torch.set_num_threads(2)
    b = _load_pinns_bundle_w40(_build_args_ns(args.inp_dir, repo_dir), device)
    b["gd"]["bbox_h"] = b["bbox"][:, :, 3].to(device)
    b["gd"]["ank_conf"] = (0.5 * (b["kpts"][:, :, 15, 2] + b["kpts"][:, :, 16, 2])).clamp(0.0, 1.0).to(device)
    raw_cam = _load_pinns_raw_camera_aux(args.inp_dir / "pinns_meta", args.inp_dir / "pose.npz")
    with open(args.inp_dir / "jrdb_cache.pkl", "rb") as f:
        j_data, _ = pickle.load(f)

    args.shard_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "shard":
        sd = int(SEEDS[args.seed_idx])
        p_out = run_pinns_w45_shard(b, raw_cam, [sd], args.epochs_pinns, device)
        j_out = run_jrdb_w45_shard(j_data, [sd], args.epochs_jrdb, device)
        np.savez_compressed(args.shard_dir / f"shard_{args.seed_idx}.npz", seed=np.array([sd]), **p_out, **j_out)
        print(f"SAVED shard_{args.seed_idx}.npz (seed={sd})", flush=True)
        return

    shards = [np.load(args.shard_dir / f"shard_{i}.npz", allow_pickle=False) for i in range(len(SEEDS))]
    merged = {k: np.concatenate([s[k] for s in shards], axis=0) for k in shards[0].files if k != "seed"}

    # Build PINNS & JRDB strata masks
    sig_p = compute_three_observable_cv_signals(
        b["hist"], b["gd"]["obs_dt"].cpu().numpy(), b["gd"]["fut_s"].cpu().numpy(),
        b["gd"]["quality"].cpu().numpy(), b["gd"]["m_pose"].cpu().numpy(), b["gd"]["pose_vec_world"].cpu().numpy(),
        b["bbox"][:, :, 3].numpy(), b["gd"]["edges"].cpu().numpy(), b["gd"]["is_car"].cpu().numpy(), b["gd"]["nbr_mask"].cpu().numpy(),
    )
    p_masks = {
        "all_1482": b["strata"]["all_1482"],
        "explicit_118": b["strata"]["explicit_phys_emergence_118"],
        "core_74": b["strata"]["core_explicit_short_phys_lt0p5m"],
        "turn_55": b["strata"]["explicit_phys_emergence_turn_only"],
        "car_99": sig_p["true_car_ttc_le4s"],
    }

    is_b = j_data["is_blind"]
    te_ids = np.flatnonzero(is_b)
    j_hist_te = j_data["history"].numpy()[te_ids]
    j_ya_te, j_va_te = j_data["y_act"][te_ids], j_data["valid_act"][te_ids]
    j_d_te = np.linalg.norm(np.diff(j_hist_te, axis=1), axis=-1).sum(axis=1)
    j_deocc = j_data["e_true"][te_ids]
    j_turn = (j_ya_te[:, 2] & j_va_te[:, 2]) | (j_ya_te[:, 3] & j_va_te[:, 3])
    j_grp_te = np.array([str(x) for x in j_data["scene"][te_ids]])
    j_masks = {
        "all_1124": np.ones(len(te_ids), dtype=bool),
        "lowdisp_76": j_deocc & (j_d_te < 0.50),
        "turn_47": j_turn,
    }

    rows_pinns = []
    rows_jrdb = []
    p_top1_err = merged["perr__Primary_Top1_CondMedoid"].mean(axis=0)
    p_cv_err = merged["perr__Last2_CV"].mean(axis=0)
    for nm in SAME_PATH_ARMS:
        pe = merged[f"perr__{nm}"]
        pe_m = pe.mean(axis=0)
        ci_vs_top1_all = safe_site_clip_ci(pe_m[:, :2] - p_top1_err[:, :2], b["grp"], b["unit"])
        ci_vs_top1_t55 = safe_site_clip_ci((pe_m[:, :2] - p_top1_err[:, :2])[p_masks["turn_55"]], b["grp"][p_masks["turn_55"]], b["unit"][p_masks["turn_55"]])
        ci_vs_cv_c74 = safe_site_clip_ci((pe_m[:, :2] - p_cv_err[:, :2])[p_masks["core_74"]], b["grp"][p_masks["core_74"]], b["unit"][p_masks["core_74"]])
        rows_pinns.append({
            "config_name": nm,
            **CONFIG_META[nm],
            "accuracy_site_equal_and_pooled": {sk: _site_eq_ade_fde(pe, sm, b["grp"]) for sk, sm in p_masks.items()},
            "paired_ci95_vs_Primary_Top1_all_1482": ci_vs_top1_all,
            "paired_ci95_vs_Primary_Top1_turn_55": ci_vs_top1_t55,
            "paired_ci95_vs_Last2_CV_core_74": ci_vs_cv_c74,
            "o2_equivariance_from_extracted_world_pose_tensors": {
                tnm: {
                    "mean_ade_diff_m": float(merged[f"pext__{nm}__{tnm}"].mean()),
                    "max_ade_diff_m": float(merged[f"pext__{nm}__{tnm}"].max()),
                    "turn55_mean_ade_diff_m": float(merged[f"pext__{nm}__{tnm}"][:, p_masks["turn_55"]].mean()),
                    "turn55_max_ade_diff_m": float(merged[f"pext__{nm}__{tnm}"][:, p_masks["turn_55"]].max()),
                }
                for tnm in O2_TRANSFORMS
            },
            "o2_equivariance_from_raw_coco17_keypoints_and_homography": {
                tnm: {
                    "mean_ade_diff_m": float(merged[f"praw__{nm}__{tnm}"].mean()),
                    "max_ade_diff_m": float(merged[f"praw__{nm}__{tnm}"].max()),
                    "turn55_mean_ade_diff_m": float(merged[f"praw__{nm}__{tnm}"][:, p_masks["turn_55"]].mean()),
                    "turn55_max_ade_diff_m": float(merged[f"praw__{nm}__{tnm}"][:, p_masks["turn_55"]].max()),
                }
                for tnm in O2_TRANSFORMS
            },
        })
        je = merged[f"jerr__{nm}"]
        rows_jrdb.append({
            "config_name": nm,
            **CONFIG_META[nm],
            "accuracy_scene_equal_and_pooled": {sk: _site_eq_ade_fde(je, sm, j_grp_te) for sk, sm in j_masks.items()},
            "o2_equivariance_from_extracted_world_pose_tensors": {
                tnm: {
                    "mean_ade_diff_m": float(merged[f"jext__{nm}__{tnm}"].mean()),
                    "max_ade_diff_m": float(merged[f"jext__{nm}__{tnm}"].max()),
                }
                for tnm in O2_TRANSFORMS
            },
        })

    doc = {
        "wave": "wave45_task1_2_unified_single_path_o2_accuracy_and_equivariance_5seed",
        "seeds": list(SEEDS),
        "same_inference_path_guarantee": "Every row calls the exact same _infer_all_arms_single_path function with frozen weights, candidate pool, preferred slot-0 candidate, and preprocessing on identical windows/seeds for both accuracy and all 5 O(2) transformations.",
        "entry_point_disclosure": {
            "extracted_world_pose_tensors": "Applies g in O(2) to extracted world history/pose/neighbor vectors and flips odd-parity scalars (signed_knee, d_knee) when det(g) = -1.",
            "raw_coco17_keypoints_and_homography": "Applies horizontal pixel mirror u' = u_size - u + COCO-17 L/R joint index swap (when det(g) = -1) and projective homography update H' = A_tilde(g) H M_img^{-1}, re-running build_ground_pose_o2_inputs, Jacobian, split covisibility, and cephalocaudal gaze from raw pixels. Residual sub-millimeter differences under det(g)=-1 arise solely from the asymmetric +2 px finite-difference step in _map_uv_torch and float32 kpts cast.",
        },
        "pinns_4site_loso_rows": rows_pinns,
        "jrdb_heldout_3recordings_rows": rows_jrdb,
    }
    raw_bytes = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw_bytes)
    if args.cache_npz is not None:
        args.cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.cache_npz, **merged)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw_bytes).hexdigest()})")


if __name__ == "__main__":
    main()
