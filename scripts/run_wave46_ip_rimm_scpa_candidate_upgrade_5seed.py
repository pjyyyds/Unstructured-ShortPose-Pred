"""Wave 46: 5-Seed 4-Site LOSO & JRDB Transfer for Innovation-Passivity RIMM-SCPA (IP-RIMM-SCPA).

Tests whether upgrading candidate trajectory generation itself (rather than post-hoc threshold tuning on
frozen Primary_Top1 candidates) closes or surpasses the 0.3599 m Last-2 CV baseline on PINNS Core-74
while preserving All-1482, Explicit-118, Turn-55, Car-99, JRDB held-out accuracy, and machine-precision
full-O(2) equivariance across My, Mx, R(37°), R(143°), and Imp(37°) from raw 2D COCO-17 keypoints.

Strict scientific protocol:
  - Core-74 and Explicit-118 are NEVER read during training, inner-LOLO calibration, or online inference.
  - Factorized ablations isolate: (A1) Zigzag zero-lag anchor, (A2/A3) Innovation-Passivity Slot-0 bound,
    (Full) Smooth maneuver-excitation coupler + StrictO2, plus Same-Weight PoseOff and Separate NoPose.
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

from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci, safe_site_clip_ci
from scripts.run_wave23_pinns_video_audit_and_6slot_ranker import _fit_cond_precursor_head
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave29_pinns_pcr6_emergence import SEEDS
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm, _fwd_rimm_nopose, _sub_obs
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40, _sub_sig
from scripts.run_wave45_same_path_o2_and_cache_5seed import (
    O2_TRANSFORMS,
    _build_args_ns,
    _build_state_from_extracted,
    _build_state_from_raw_keypoints,
    _load_pinns_raw_camera_aux,
)
from src.models.apa_precursor_leadtime import build_delayed_onset_start_stop_candidates
from src.models.cephalocaudal_and_car_gaze import (
    extract_blazepose33_cephalocaudal_and_gaze,
    extract_coco17_cephalocaudal_and_gaze,
)
from src.models.cond_precursor_ranker import select_medoid_expected_ade
from src.models.cv_fallback_selector import compute_three_observable_cv_signals
from src.models.emergence_kalman_residual_6slot import apply_ekr6_regime_selector, compute_split_anatomical_covisibility
from src.models.emergence_maneuver_6slot import (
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
from src.models.ip_rimm_scpa import (
    apply_ip_regime_coupler,
    calibrate_source_zigzag_anchor,
    compute_zigzag_inertial_anchor,
    fit_ip_oof_regime_coupler,
    fit_ip_rimm_scpa_swa_fold,
)
from src.models.passivity_ray_pcr6 import fit_site_balanced_pcr6_oof_selector
from src.models.pose_trust_gate import apply_foot_turn_pose_trust, fit_source_pose_trust_rules

W46_NEW_ARMS = (
    "Zigzag_Inertial_Anchor",
    "IP_A1_ZigzagOnly_LegacyBound_Top1",
    "IP_A2_ZigzagPlusInnovPassivity_Slot0",
    "IP_A3_ZigzagPlusInnovPassivity_LegacySelector",
    "IP_RIMM_SCPA_StrictO2_Top1",
    "IP_RIMM_SCPA_SameWeight_PoseOff_Top1",
    "IP_RIMM_SCPA_SeparateTrain_NoPose_Top1",
    "IP_RIMM_SCPA_Plus_EB_Shrinkage",
)


def _infer_w46_single_path(st: dict, idx: np.ndarray, idx_g: torch.Tensor, fit: dict, device: torch.device) -> dict[str, np.ndarray]:
    """Single unified inference path for all Wave 46 accuracy & O(2) equivariance evaluations."""
    from src.models.cond_precursor_ranker import build_conditioned_precursor_features

    dt = fit["dt"]
    with torch.inference_mode():
        z_out = compute_zigzag_inertial_anchor(st["gd"]["history"][idx_g], st["gd"]["obs_dt"][idx_g], st["gd"]["fut_s"][idx_g], **fit["ip_cfg"])
        pk = st["hist"][idx, -1:, :] + z_out["disp_world"].cpu().numpy()
        s_kin = z_out["s_kin"].cpu().numpy()

        ot_ip = _fwd_rimm(fit["m_ip"], st["gd"], st["sc"], st["jac"], idx_g)
        ot_ip_np = _fwd_rimm_nopose(fit["m_ip"], st["gd"], st["sc"], st["jac"], idx_g)
        ot_a1 = _fwd_rimm(fit["m_a1"], st["gd"], st["sc"], st["jac"], idx_g)
        ot_a1_np = _fwd_rimm_nopose(fit["m_a1"], st["gd"], st["sc"], st["jac"], idx_g)
        ot_sep_np = _fwd_rimm(fit["m_sep_np"], st["gd"], st["sc"], st["jac"], idx_g)

        f20_np = build_conditioned_precursor_features(
            st["gd"]["history"][idx_g], torch.zeros_like(st["gd"]["bio_even"][idx_g]),
            torch.zeros_like(st["gd"]["pose_vec_world"][idx_g]), torch.zeros_like(st["gd"]["signed_knee"][idx_g]),
            st["gd"]["quality"][idx_g], torch.zeros_like(st["gd"]["m_pose"][idx_g]),
            st["gd"]["edges"][idx_g], st["gd"]["is_car"][idx_g], st["gd"]["nbr_mask"][idx_g], st["gd"]["obs_dt"][idx_g],
        )
        cal_ip = fit["chf_ip"](st["feat20"][idx_g], ot_ip["act_logits"]).cpu().numpy()
        cal_ip_np = fit["chf_ip"](f20_np, ot_ip_np["act_logits"]).cpu().numpy()
        cal_a1 = fit["chf_a1"](st["feat20"][idx_g], ot_a1["act_logits"]).cpu().numpy()
        cal_sep = fit["chf_sep"](f20_np, ot_sep_np["act_logits"]).cpu().numpy()

    pwt_ip, lgt_ip = ot_ip["paths"].cpu().numpy(), ot_ip["logits"].cpu().numpy()
    pwt_ip_np, lgt_ip_np = ot_ip_np["paths"].cpu().numpy(), ot_ip_np["logits"].cpu().numpy()
    pwt_a1, lgt_a1 = ot_a1["paths"].cpu().numpy(), ot_a1["logits"].cpu().numpy()
    pwt_sep, lgt_sep = ot_sep_np["paths"].cpu().numpy(), ot_sep_np["logits"].cpu().numpy()

    p_ft_ip, _ = apply_foot_turn_pose_trust(pwt_ip_np[:, 0], pwt_ip[:, 0], _sub_obs(st["obs_pt"], idx), fit["pt_ip"])
    p_ft_a1, _ = apply_foot_turn_pose_trust(ot_a1_np["paths"][:, 0].cpu().numpy(), pwt_a1[:, 0], _sub_obs(st["obs_pt"], idx), fit["pt_a1"])

    stt_o2, spt_o2 = build_delayed_onset_start_stop_candidates(st["hist"][idx], st["cor_xy"][idx], np.full(len(idx), fit["med_st"]), st["fut_s_np"][idx], dt_obs=dt, strict_o2_zero_fallback=True)
    stt_np, spt_np = build_delayed_onset_start_stop_candidates(st["hist"][idx], np.zeros_like(st["cor_xy"][idx]), np.full(len(idx), fit["med_st"]), st["fut_s_np"][idx], dt_obs=dt, strict_o2_zero_fallback=True)

    va_d = np.ones((len(idx), 5), dtype=bool)
    pwa_ip = pwt_ip.copy(); pwa_ip[:, 0], pwa_ip[:, 1], pwa_ip[:, 2] = p_ft_ip, stt_o2, spt_o2
    pct_ip = 1.0 / (1.0 + np.exp(-np.clip(cal_ip * fit["a_ip"][None] + fit["b_ip"][None], -30.0, 30.0)))
    ix_ip = select_medoid_expected_ade(pwa_ip, lgt_ip, pct_ip, va_d, beta=fit["beta_ip"])
    med_ip = pwa_ip[np.arange(len(idx)), ix_ip]
    p_a3 = apply_ekr6_regime_selector(pk, p_ft_ip, med_ip, st["path_len"][idx], fit["ekr_ip"])
    p_ip_full = apply_ip_regime_coupler(pk, p_ft_ip, med_ip, st["path_len"][idx], s_kin, pct_ip[:, :4].max(axis=1), fit["coup_ip"])

    pwa_sw = pwt_ip_np.copy(); pwa_sw[:, 0], pwa_sw[:, 1], pwa_sw[:, 2] = pwt_ip_np[:, 0], stt_np, spt_np
    pct_sw = 1.0 / (1.0 + np.exp(-np.clip(cal_ip_np * fit["a_ip"][None] + fit["b_ip"][None], -30.0, 30.0)))
    med_sw = pwa_sw[np.arange(len(idx)), select_medoid_expected_ade(pwa_sw, lgt_ip_np, pct_sw, va_d, beta=fit["beta_ip"])]
    p_sw_np = apply_ip_regime_coupler(pk, pwt_ip_np[:, 0], med_sw, st["path_len"][idx], s_kin, pct_sw[:, :4].max(axis=1), fit["coup_ip"])

    pwa_a1 = pwt_a1.copy(); pwa_a1[:, 0], pwa_a1[:, 1], pwa_a1[:, 2] = p_ft_a1, stt_o2, spt_o2
    pct_a1 = 1.0 / (1.0 + np.exp(-np.clip(cal_a1 * fit["a_a1"][None] + fit["b_a1"][None], -30.0, 30.0)))
    p_a1 = apply_ekr6_regime_selector(pk, p_ft_a1, pwa_a1[np.arange(len(idx)), select_medoid_expected_ade(pwa_a1, lgt_a1, pct_a1, va_d, beta=fit["beta_a1"])], st["path_len"][idx], fit["ekr_a1"])

    pwa_sp = pwt_sep.copy(); pwa_sp[:, 0], pwa_sp[:, 1], pwa_sp[:, 2] = pwt_sep[:, 0], stt_np, spt_np
    pct_sp = 1.0 / (1.0 + np.exp(-np.clip(cal_sep * fit["a_sep"][None] + fit["b_sep"][None], -30.0, 30.0)))
    med_sp = pwa_sp[np.arange(len(idx)), select_medoid_expected_ade(pwa_sp, lgt_sep, pct_sp, va_d, beta=fit["beta_sep"])]
    p_sep = apply_ip_regime_coupler(pk, pwt_sep[:, 0], med_sp, st["path_len"][idx], s_kin, pct_sp[:, :4].max(axis=1), fit["coup_sep"])

    sig_te = _sub_sig(st["sig_cv"], idx)
    anc_eb, _ = compute_roughness_dual_cv_anchor(st["hist"][idx], st["obs_dt_np"][idx], st["fut_s_np"][idx], eta_max_5pt=fit["eb_ip"]["eta_max_5pt"])
    cons_eb = compute_slot_consensus_invariants(p_ip_full, anc_eb, st["fut_s_np"][idx], paths_k=pwa_ip, logits=lgt_ip)
    p_ip_eb, _ = apply_eb_residual_shrinkage(p_ip_full, anc_eb, st["fut_s_np"][idx], sig_te, cons_eb, fit["eb_ip"])

    return {
        "Zigzag_Inertial_Anchor": pk,
        "IP_A1_ZigzagOnly_LegacyBound_Top1": p_a1,
        "IP_A2_ZigzagPlusInnovPassivity_Slot0": p_ft_ip,
        "IP_A3_ZigzagPlusInnovPassivity_LegacySelector": p_a3,
        "IP_RIMM_SCPA_StrictO2_Top1": p_ip_full,
        "IP_RIMM_SCPA_SameWeight_PoseOff_Top1": p_sw_np,
        "IP_RIMM_SCPA_SeparateTrain_NoPose_Top1": p_sep,
        "IP_RIMM_SCPA_Plus_EB_Shrinkage": p_ip_eb,
        "_pwa_ip": pwa_ip,
    }


def _fit_sym_platt_5class(oof_ml: np.ndarray, oof_cal: np.ndarray, oof_a: np.ndarray, truth_tr: np.ndarray, ya_tr: np.ndarray, va_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    cc = fit_strict_source_platt_and_slot_selector(oof_ml, oof_cal, oof_a, truth_tr, ya_tr, va_tr)
    a_lr, b_lr = fit_symmetric_lr_platt_pair(oof_cal, ya_tr, va_tr)
    a_s = np.asarray(cc["a_pl"], dtype=np.float64).copy()
    b_s = np.asarray(cc["b_pl"], dtype=np.float64).copy()
    a_s[2] = a_s[3] = a_lr
    b_s[2] = b_s[3] = b_lr
    return a_s, b_s, max(float(cc["beta"]), 0.15)


def _fit_ip_pipeline_fold(
    seed: int,
    use_usable_shutoff: bool,
    grp_arr: np.ndarray,
    gd: dict[str, torch.Tensor],
    sc0: dict[str, torch.Tensor] | None,
    jac_g: torch.Tensor | None,
    st_id: dict,
    truth_np: np.ndarray,
    ya_np: np.ndarray,
    va_np: np.ndarray,
    onset_np: np.ndarray,
    tr: np.ndarray,
    dt: float,
    batch_size: int,
    epochs: int,
    device: torch.device,
) -> dict:
    from src.models.cond_precursor_ranker import build_conditioned_precursor_features

    tr_g = torch.from_numpy(tr).to(device)
    ip_cfg = calibrate_source_zigzag_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], grp_arr[tr])
    with torch.inference_mode():
        z_tr = compute_zigzag_inertial_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **ip_cfg)
        pk_tr = st_id["hist"][tr, -1:, :] + z_tr["disp_world"].cpu().numpy()
        s_kin_tr = z_tr["s_kin"].cpu().numpy()
        f20_zero = build_conditioned_precursor_features(
            gd["history"], torch.zeros_like(gd["bio_even"]), torch.zeros_like(gd["pose_vec_world"]),
            torch.zeros_like(gd["signed_knee"]), gd["quality"], torch.zeros_like(gd["m_pose"]),
            gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"],
        )

    m_ip = fit_ip_rimm_scpa_swa_fold(seed, True, use_usable_shutoff, True, ip_cfg, grp_arr, gd, sc0, jac_g, tr, batch_size, epochs, 1.8e-3, device)
    m_a1 = fit_ip_rimm_scpa_swa_fold(seed, True, use_usable_shutoff, False, ip_cfg, grp_arr, gd, sc0, jac_g, tr, batch_size, epochs, 1.8e-3, device)
    m_sep_np = fit_ip_rimm_scpa_swa_fold(seed, False, use_usable_shutoff, True, ip_cfg, grp_arr, gd, sc0, jac_g, tr, batch_size, epochs, 1.8e-3, device)

    ntr, tf = len(tr), truth_np.shape[1]
    oof = {k: np.zeros((ntr, *sh)) for k, sh in (("ml_ip", (6,)), ("cal_ip", (5,)), ("pk_ip", (6, tf, 2)), ("snp_ip", (tf, 2)), ("ml_a1", (6,)), ("cal_a1", (5,)), ("pk_a1", (6, tf, 2)), ("snp_a1", (tf, 2)), ("ml_sp", (6,)), ("cal_sp", (5,)), ("pk_sp", (6, tf, 2)))}
    ep_in = max(14, epochs // 2)
    for gv in sorted(set(grp_arr[tr].tolist())):
        vml = grp_arr[tr] == gv
        itr, iva = tr[~vml], tr[vml]
        if len(itr) == 0:
            continue
        iva_g, itr_g = torch.from_numpy(iva).to(device), torch.from_numpy(itr).to(device)
        mi_ip = fit_ip_rimm_scpa_swa_fold(seed + 19, True, use_usable_shutoff, True, ip_cfg, grp_arr, gd, sc0, jac_g, itr, batch_size, ep_in, 1.8e-3, device)
        mi_a1 = fit_ip_rimm_scpa_swa_fold(seed + 19, True, use_usable_shutoff, False, ip_cfg, grp_arr, gd, sc0, jac_g, itr, batch_size, ep_in, 1.8e-3, device)
        mi_sp = fit_ip_rimm_scpa_swa_fold(seed + 19, False, use_usable_shutoff, True, ip_cfg, grp_arr, gd, sc0, jac_g, itr, batch_size, ep_in, 1.8e-3, device)
        with torch.inference_mode():
            o_ip, ot_ip = _fwd_rimm(mi_ip, gd, sc0, jac_g, iva_g), _fwd_rimm(mi_ip, gd, sc0, jac_g, itr_g)
            o_a1, ot_a1 = _fwd_rimm(mi_a1, gd, sc0, jac_g, iva_g), _fwd_rimm(mi_a1, gd, sc0, jac_g, itr_g)
            o_sp, ot_sp = _fwd_rimm(mi_sp, gd, sc0, jac_g, iva_g), _fwd_rimm(mi_sp, gd, sc0, jac_g, itr_g)
            oof["ml_ip"][vml], oof["pk_ip"][vml] = o_ip["logits"].cpu().numpy(), o_ip["paths"].cpu().numpy()
            oof["snp_ip"][vml] = _fwd_rimm_nopose(mi_ip, gd, sc0, jac_g, iva_g)["paths"][:, 0].cpu().numpy()
            oof["ml_a1"][vml], oof["pk_a1"][vml] = o_a1["logits"].cpu().numpy(), o_a1["paths"].cpu().numpy()
            oof["snp_a1"][vml] = _fwd_rimm_nopose(mi_a1, gd, sc0, jac_g, iva_g)["paths"][:, 0].cpu().numpy()
            oof["ml_sp"][vml], oof["pk_sp"][vml] = o_sp["logits"].cpu().numpy(), o_sp["paths"].cpu().numpy()
        ch_ip = _fit_cond_precursor_head(seed + 19, st_id["feat20"], ot_ip["act_logits"].detach(), gd["y_act"][itr_g], gd["valid_act"][itr_g], itr, device)
        ch_a1 = _fit_cond_precursor_head(seed + 19, st_id["feat20"], ot_a1["act_logits"].detach(), gd["y_act"][itr_g], gd["valid_act"][itr_g], itr, device)
        ch_sp = _fit_cond_precursor_head(seed + 19, f20_zero, ot_sp["act_logits"].detach(), gd["y_act"][itr_g], gd["valid_act"][itr_g], itr, device)
        with torch.inference_mode():
            oof["cal_ip"][vml] = ch_ip(st_id["feat20"][iva_g], o_ip["act_logits"]).cpu().numpy()
            oof["cal_a1"][vml] = ch_a1(st_id["feat20"][iva_g], o_a1["act_logits"]).cpu().numpy()
            oof["cal_sp"][vml] = ch_sp(f20_zero[iva_g], o_sp["act_logits"]).cpu().numpy()

    pt_ip = fit_source_pose_trust_rules(st_id["cv_l2"][tr], oof["snp_ip"], oof["pk_ip"][:, 0], truth_np[tr], _sub_obs(st_id["obs_pt"], tr), grp_arr[tr])["foot_turn_pose"]
    pt_a1 = fit_source_pose_trust_rules(st_id["cv_l2"][tr], oof["snp_a1"], oof["pk_a1"][:, 0], truth_np[tr], _sub_obs(st_id["obs_pt"], tr), grp_arr[tr])["foot_turn_pose"]
    ft_ip, _ = apply_foot_turn_pose_trust(oof["snp_ip"], oof["pk_ip"][:, 0], _sub_obs(st_id["obs_pt"], tr), pt_ip)
    ft_a1, _ = apply_foot_turn_pose_trust(oof["snp_a1"], oof["pk_a1"][:, 0], _sub_obs(st_id["obs_pt"], tr), pt_a1)

    med_st = float(np.median(onset_np[tr][ya_np[tr, 0], 0]) * dt) if ya_np[tr, 0].any() else (0.7 if dt < 0.2 else 0.8)
    st_o2, sp_o2 = build_delayed_onset_start_stop_candidates(st_id["hist"][tr], st_id["cor_xy"][tr], np.full(ntr, med_st), st_id["fut_s_np"][tr], dt_obs=dt, strict_o2_zero_fallback=True)
    st_np, sp_np = build_delayed_onset_start_stop_candidates(st_id["hist"][tr], np.zeros_like(st_id["cor_xy"][tr]), np.full(ntr, med_st), st_id["fut_s_np"][tr], dt_obs=dt, strict_o2_zero_fallback=True)

    oa_ip = oof["pk_ip"].copy(); oa_ip[:, 0], oa_ip[:, 1], oa_ip[:, 2] = ft_ip, st_o2, sp_o2
    oa_a1 = oof["pk_a1"].copy(); oa_a1[:, 0], oa_a1[:, 1], oa_a1[:, 2] = ft_a1, st_o2, sp_o2
    oa_sp = oof["pk_sp"].copy(); oa_sp[:, 0], oa_sp[:, 1], oa_sp[:, 2] = oof["pk_sp"][:, 0], st_np, sp_np

    a_ip, b_ip, beta_ip = _fit_sym_platt_5class(oof["ml_ip"], oof["cal_ip"], oa_ip, truth_np[tr], ya_np[tr], va_np[tr])
    a_a1, b_a1, beta_a1 = _fit_sym_platt_5class(oof["ml_a1"], oof["cal_a1"], oa_a1, truth_np[tr], ya_np[tr], va_np[tr])
    a_sp, b_sp, beta_sp = _fit_sym_platt_5class(oof["ml_sp"], oof["cal_sp"], oa_sp, truth_np[tr], ya_np[tr], va_np[tr])

    pc_ip = 1.0 / (1.0 + np.exp(-np.clip(oof["cal_ip"] * a_ip[None] + b_ip[None], -30.0, 30.0)))
    pc_a1 = 1.0 / (1.0 + np.exp(-np.clip(oof["cal_a1"] * a_a1[None] + b_a1[None], -30.0, 30.0)))
    pc_sp = 1.0 / (1.0 + np.exp(-np.clip(oof["cal_sp"] * a_sp[None] + b_sp[None], -30.0, 30.0)))

    med_ip = oa_ip[np.arange(ntr), select_medoid_expected_ade(oa_ip, oof["ml_ip"], pc_ip, va_np[tr], beta=beta_ip)]
    med_a1 = oa_a1[np.arange(ntr), select_medoid_expected_ade(oa_a1, oof["ml_a1"], pc_a1, va_np[tr], beta=beta_a1)]
    med_sp = oa_sp[np.arange(ntr), select_medoid_expected_ade(oa_sp, oof["ml_sp"], pc_sp, va_np[tr], beta=beta_sp)]

    ekr_ip = fit_site_balanced_pcr6_oof_selector(pk_tr, ft_ip, med_ip, truth_np[tr], st_id["path_len"][tr], grp_arr[tr])
    ekr_a1 = fit_site_balanced_pcr6_oof_selector(pk_tr, ft_a1, med_a1, truth_np[tr], st_id["path_len"][tr], grp_arr[tr])
    coup_ip = fit_ip_oof_regime_coupler(pk_tr, ft_ip, med_ip, truth_np[tr], st_id["path_len"][tr], s_kin_tr, pc_ip[:, :4].max(axis=1), grp_arr[tr])
    coup_sp = fit_ip_oof_regime_coupler(pk_tr, oa_sp[:, 0], med_sp, truth_np[tr], st_id["path_len"][tr], s_kin_tr, pc_sp[:, :4].max(axis=1), grp_arr[tr])

    oof_ip_top1 = apply_ip_regime_coupler(pk_tr, ft_ip, med_ip, st_id["path_len"][tr], s_kin_tr, pc_ip[:, :4].max(axis=1), coup_ip)
    eb_ip = fit_oof_eb_residual_shrinkage(oof_ip_top1, st_id["hist"][tr], st_id["obs_dt_np"][tr], st_id["fut_s_np"][tr], truth_np[tr], _sub_sig(st_id["sig_cv"], tr), grp_arr[tr], paths_k=oa_ip, logits=oof["ml_ip"])

    with torch.inference_mode():
        otrf_ip = _fwd_rimm(m_ip, gd, sc0, jac_g, tr_g)
        otrf_a1 = _fwd_rimm(m_a1, gd, sc0, jac_g, tr_g)
        otrf_sp = _fwd_rimm(m_sep_np, gd, sc0, jac_g, tr_g)
    chf_ip = _fit_cond_precursor_head(seed, st_id["feat20"], otrf_ip["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr, device)
    chf_a1 = _fit_cond_precursor_head(seed, st_id["feat20"], otrf_a1["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr, device)
    chf_sep = _fit_cond_precursor_head(seed, f20_zero, otrf_sp["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr, device)

    return {
        "dt": dt, "ip_cfg": ip_cfg, "m_ip": m_ip, "m_a1": m_a1, "m_sep_np": m_sep_np,
        "chf_ip": chf_ip, "chf_a1": chf_a1, "chf_sep": chf_sep, "pt_ip": pt_ip, "pt_a1": pt_a1,
        "med_st": med_st, "a_ip": a_ip, "b_ip": b_ip, "beta_ip": beta_ip,
        "a_a1": a_a1, "b_a1": b_a1, "beta_a1": beta_a1, "a_sep": a_sp, "b_sep": b_sp, "beta_sep": beta_sp,
        "ekr_ip": ekr_ip, "ekr_a1": ekr_a1, "coup_ip": coup_ip, "coup_sep": coup_sp, "eb_ip": eb_ip,
    }


def run_pinns_w46_shard(b: dict, raw_cam: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
    dt, n, tf = 0.1, len(b["hist"]), b["truth"].shape[1]
    gd, grp_arr, jac_g = b["gd"], b["grp"], b["jac"]
    groups = sorted(set(grp_arr.tolist()))
    with torch.inference_mode():
        sc0 = compute_split_anatomical_covisibility(b["kpts"].to(device), b["bbox"].to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    ceph0 = extract_coco17_cephalocaudal_and_gaze(b["kpts"].numpy(), b["bbox"].numpy(), gd["pose_vec_world"].cpu().numpy(), gd["bio_even"].cpu().numpy(), gd["signed_knee"].cpu().numpy())
    st_id = _build_state_from_extracted(b, sc0, ceph0, np.eye(2, dtype=np.float64), device)
    st_ext = {tnm: _build_state_from_extracted(b, sc0, ceph0, gm, device) for tnm, gm in O2_TRANSFORMS.items()}
    st_raw = {tnm: _build_state_from_raw_keypoints(b, raw_cam, gm, device) for tnm, gm in O2_TRANSFORMS.items()}

    ns = len(seed_list)
    err_s = {nm: np.zeros((ns, n, 6), dtype=np.float64) for nm in W46_NEW_ARMS}
    dev_ext = {f"{nm}__{tnm}": np.zeros((ns, n), dtype=np.float64) for nm in W46_NEW_ARMS for tnm in O2_TRANSFORMS}
    dev_raw = {f"{nm}__{tnm}": np.zeros((ns, n), dtype=np.float64) for nm in W46_NEW_ARMS for tnm in O2_TRANSFORMS}
    pred_ip = np.zeros((ns, n, tf, 2), dtype=np.float64)
    pwa_ip = np.zeros((ns, n, 6, tf, 2), dtype=np.float64)
    t0 = time.perf_counter()

    for si, seed in enumerate(seed_list):
        for held in groups:
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_g = torch.from_numpy(te).to(device)
            fit = _fit_ip_pipeline_fold(seed, True, grp_arr, gd, sc0, jac_g, st_id, b["truth"], b["ya"], b["va"], b["onset"], tr, dt, 128, epochs, device)
            out_0 = _infer_w46_single_path(st_id, te, te_g, fit, device)
            for nm in W46_NEW_ARMS:
                err_s[nm][si, te] = horizon_and_post_onset_errors(out_0[nm], b["truth"][te], b["onset"][te], dt=dt)
            pred_ip[si, te] = out_0["IP_RIMM_SCPA_StrictO2_Top1"]
            pwa_ip[si, te] = out_0["_pwa_ip"]
            for tnm, gm in O2_TRANSFORMS.items():
                oe = _infer_w46_single_path(st_ext[tnm], te, te_g, fit, device)
                oraw = _infer_w46_single_path(st_raw[tnm], te, te_g, fit, device)
                for nm in W46_NEW_ARMS:
                    dev_ext[f"{nm}__{tnm}"][si, te] = np.linalg.norm((out_0[nm] @ gm.T) - oe[nm], axis=-1).mean(axis=-1)
                    dev_raw[f"{nm}__{tnm}"][si, te] = np.linalg.norm((out_0[nm] @ gm.T) - oraw[nm], axis=-1).mean(axis=-1)
        print(f"[W46 PINNS] seed={seed} ({si+1}/{ns}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    return {
        **{f"perr__{k}": v for k, v in err_s.items()},
        **{f"pext__{k}": v for k, v in dev_ext.items()},
        **{f"praw__{k}": v for k, v in dev_raw.items()},
        "ppred__IP_RIMM_SCPA_StrictO2_Top1": pred_ip,
        "ppwa_ip_te": pwa_ip,
    }


def run_jrdb_w46_shard(data: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    tr_ids, te_ids = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    n_te, tf = len(te_ids), truth_np.shape[1]
    obs_dt_np = np.full((len(hist_np), 1), 0.4, dtype=np.float64)
    fut_s_all = np.broadcast_to(np.arange(1, tf + 1, dtype=np.float64)[None, :] * 0.4, (len(hist_np), tf)).copy()

    gd = {k: data[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd["obs_dt"] = torch.from_numpy(obs_dt_np).to(device)
    gd["fut_s"] = torch.from_numpy(fut_s_all).to(device)
    gd["y_act"], gd["valid_act"] = torch.from_numpy(ya_np).to(device), torch.from_numpy(va_np).to(device)
    te_g = torch.from_numpy(te_ids).to(device)

    jb = {"gd": gd, "jac": None, "hist": hist_np, "bbox": torch.from_numpy(data["boxes_2d"])}
    ceph3 = extract_blazepose33_cephalocaudal_and_gaze(data["joints_3d"], data["pose_vec_world"].numpy(), data["bio_even"].numpy(), data["signed_knee"].numpy())
    with torch.inference_mode():
        sc0 = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    st_id = _build_state_from_extracted(jb, sc0, ceph3, np.eye(2, dtype=np.float64), device)
    st_ext = {tnm: _build_state_from_extracted(jb, sc0, ceph3, gm, device) for tnm, gm in O2_TRANSFORMS.items()}

    ns = len(seed_list)
    err_s = {nm: np.zeros((ns, n_te, 6), dtype=np.float64) for nm in W46_NEW_ARMS}
    dev_ext = {f"{nm}__{tnm}": np.zeros((ns, n_te), dtype=np.float64) for nm in W46_NEW_ARMS for tnm in O2_TRANSFORMS}
    pred_ip = np.zeros((ns, n_te, tf, 2), dtype=np.float64)
    pwa_ip = np.zeros((ns, n_te, 6, tf, 2), dtype=np.float64)
    t0 = time.perf_counter()

    for si, sd in enumerate(seed_list):
        fit = _fit_ip_pipeline_fold(sd, False, data["location"], gd, sc0, None, st_id, truth_np, ya_np, va_np, on_np, tr_ids, 0.4, 96, epochs, device)
        out_0 = _infer_w46_single_path(st_id, te_ids, te_g, fit, device)
        for nm in W46_NEW_ARMS:
            err_s[nm][si] = horizon_and_post_onset_errors(out_0[nm], truth_np[te_ids], on_np[te_ids], dt=0.4)
        pred_ip[si] = out_0["IP_RIMM_SCPA_StrictO2_Top1"]
        pwa_ip[si] = out_0["_pwa_ip"]
        for tnm, gm in O2_TRANSFORMS.items():
            oe = _infer_w46_single_path(st_ext[tnm], te_ids, te_g, fit, device)
            for nm in W46_NEW_ARMS:
                dev_ext[f"{nm}__{tnm}"][si] = np.linalg.norm((out_0[nm] @ gm.T) - oe[nm], axis=-1).mean(axis=-1)
        print(f"[W46 JRDB] seed={sd} ({si+1}/{ns}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    return {
        **{f"jerr__{k}": v for k, v in err_s.items()},
        **{f"jext__{k}": v for k, v in dev_ext.items()},
        "jpred__IP_RIMM_SCPA_StrictO2_Top1": pred_ip,
        "jpwa_ip_te": pwa_ip,
    }


def _summarize_w46_stratum(err_dict: dict[str, np.ndarray], mask: np.ndarray, grp: np.ndarray, unit: np.ndarray, is_jrdb: bool = False) -> dict:
    ug = sorted(set(grp[mask].tolist()))
    mean_by = {k: v[:, mask].mean(axis=0) for k, v in err_dict.items()}
    g_m, u_m = grp[mask], unit[mask]
    mods = {}
    for k, me in mean_by.items():
        ps = {str(g): {"n": int((g_m == g).sum()), "ade1_m": round(float(me[g_m == g, 0].mean()), 6), "fde1_m": round(float(me[g_m == g, 1].mean()), 6)} for g in ug}
        mods[k] = {
            "group_equal": {
                "ade1_m": round(float(np.mean([ps[str(g)]["ade1_m"] for g in ug])), 6),
                "fde1_m": round(float(np.mean([ps[str(g)]["fde1_m"] for g in ug])), 6),
                "ade1_0p5s_m": round(float(np.mean([me[g_m == g, 2].mean() for g in ug])), 6),
                "ade1_1p0s_m": round(float(np.mean([me[g_m == g, 3].mean() for g in ug])), 6),
            },
            "pooled": {"ade1_m": round(float(me[:, 0].mean()), 6), "fde1_m": round(float(me[:, 1].mean()), 6)},
            "per_group": ps,
        }

    def _pci(a: str, b: str) -> dict:
        d = mean_by[a][:, :2] - mean_by[b][:, :2]
        return {
            "group_equal": _loc_bootstrap_ci(d, g_m) if is_jrdb else safe_site_clip_ci(d, g_m, u_m),
            "pooled_window_weighted": _pooled_clip_bootstrap_ci(d, u_m),
        }

    pairs = {}
    for cand in ("Zigzag_Inertial_Anchor", "IP_A1_ZigzagOnly_LegacyBound_Top1", "IP_A2_ZigzagPlusInnovPassivity_Slot0", "IP_A3_ZigzagPlusInnovPassivity_LegacySelector", "IP_RIMM_SCPA_StrictO2_Top1", "IP_RIMM_SCPA_Plus_EB_Shrinkage"):
        pairs[f"{cand}_minus_Last2_CV"] = _pci(cand, "Last2_CV")
        pairs[f"{cand}_minus_Primary_Top1"] = _pci(cand, "Primary_Top1_CondMedoid")
        pairs[f"{cand}_minus_EB_DualCV"] = _pci(cand, "EB_DualCV_Top1")
    pairs["IP_StrictO2_Top1_minus_SameWeight_PoseOff"] = _pci("IP_RIMM_SCPA_StrictO2_Top1", "IP_RIMM_SCPA_SameWeight_PoseOff_Top1")
    pairs["IP_StrictO2_Top1_minus_SeparateTrain_NoPose"] = _pci("IP_RIMM_SCPA_StrictO2_Top1", "IP_RIMM_SCPA_SeparateTrain_NoPose_Top1")
    return {"n_windows": int(mask.sum()), "group_counts": {str(g): int((g_m == g).sum()) for g in ug}, "models": mods, "paired_ci95": pairs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("shard", "merge"), required=True)
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--shard-dir", type=Path, required=True)
    ap.add_argument("--w45-cache-npz", type=Path, required=True)
    ap.add_argument("--seed-idx", type=int, default=0)
    ap.add_argument("--epochs-pinns", type=int, default=36)
    ap.add_argument("--epochs-jrdb", type=int, default=30)
    ap.add_argument("--out-json", type=Path, default=Path("results/wave46_ip_rimm_scpa_candidate_upgrade_5seed_verified.json"))
    ap.add_argument("--out-cache-npz", type=Path, default=None)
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
        p_out = run_pinns_w46_shard(b, raw_cam, [sd], args.epochs_pinns, device)
        j_out = run_jrdb_w46_shard(j_data, [sd], args.epochs_jrdb, device)
        np.savez_compressed(args.shard_dir / f"shard_{args.seed_idx}.npz", seed=np.array([sd]), **p_out, **j_out)
        print(f"SAVED W46 shard_{args.seed_idx}.npz (seed={sd})", flush=True)
        return

    shards = [np.load(args.shard_dir / f"shard_{i}.npz", allow_pickle=False) for i in range(len(SEEDS))]
    merged = {k: np.concatenate([s[k] for s in shards], axis=0) for k in shards[0].files if k != "seed"}
    w45c = np.load(args.w45_cache_npz, allow_pickle=False)

    sig_p = compute_three_observable_cv_signals(
        b["hist"], b["gd"]["obs_dt"].cpu().numpy(), b["gd"]["fut_s"].cpu().numpy(),
        b["gd"]["quality"].cpu().numpy(), b["gd"]["m_pose"].cpu().numpy(), b["gd"]["pose_vec_world"].cpu().numpy(),
        b["bbox"][:, :, 3].numpy(), b["gd"]["edges"].cpu().numpy(), b["gd"]["is_car"].cpu().numpy(), b["gd"]["nbr_mask"].cpu().numpy(),
    )
    p_masks = {
        "core_74": b["strata"]["core_explicit_short_phys_lt0p5m"],
        "all_1482": b["strata"]["all_1482"],
        "explicit_118": b["strata"]["explicit_phys_emergence_118"],
        "turn_55": b["strata"]["explicit_phys_emergence_turn_only"],
        "car_99": sig_p["true_car_ttc_le4s"],
    }
    te_j = np.flatnonzero(j_data["is_blind"])
    j_hist_te = j_data["history"].numpy()[te_j]
    j_ya_te, j_va_te = j_data["y_act"][te_j], j_data["valid_act"][te_j]
    j_d_te = np.linalg.norm(np.diff(j_hist_te, axis=1), axis=-1).sum(axis=1)
    j_grp_te = np.array([str(x) for x in j_data["scene"][te_j]])
    j_unit_te = np.array([f"{j_data['scene'][i]}__{i // 10}" for i in te_j])
    j_masks = {
        "lowdisp_76": j_data["e_true"][te_j] & (j_d_te < 0.50),
        "turn_47": (j_ya_te[:, 2] & j_va_te[:, 2]) | (j_ya_te[:, 3] & j_va_te[:, 3]),
        "all_1124": np.ones(len(te_j), dtype=bool),
    }

    p_err = {nm: w45c[f"perr__{nm}"] for nm in ("Last2_CV", "Primary_Top1_CondMedoid", "EB_DualCV_Top1")}
    j_err = {nm: w45c[f"jerr__{nm}"] for nm in ("Last2_CV", "Primary_Top1_CondMedoid", "EB_DualCV_Top1")}
    for nm in W46_NEW_ARMS:
        p_err[nm] = merged[f"perr__{nm}"]
        j_err[nm] = merged[f"jerr__{nm}"]

    o2_rows = {
        nm: {
            "from_extracted_world_pose_tensors": {t: {"mean_m": float(merged[f"pext__{nm}__{t}"].mean()), "max_m": float(merged[f"pext__{nm}__{t}"].max())} for t in O2_TRANSFORMS},
            "from_raw_coco17_keypoints_and_homography": {t: {"mean_m": float(merged[f"praw__{nm}__{t}"].mean()), "max_m": float(merged[f"praw__{nm}__{t}"].max())} for t in O2_TRANSFORMS},
            "jrdb_from_extracted_world_pose_tensors": {t: {"mean_m": float(merged[f"jext__{nm}__{t}"].mean()), "max_m": float(merged[f"jext__{nm}__{t}"].max())} for t in O2_TRANSFORMS},
        }
        for nm in W46_NEW_ARMS
    }

    doc = {
        "wave": "wave46_ip_rimm_scpa_candidate_generation_upgrade_5seed",
        "seeds": list(SEEDS),
        "strict_no_stratum_leakage_guarantee": "Core-74 and Explicit-118 are offline evaluation strata ONLY; zero emergence labels or held-out windows are read during training, inner-LOLO calibration, or online inference.",
        "pinns_4site_loso_5seed": {sk: _summarize_w46_stratum(p_err, sm, b["grp"], b["unit"], is_jrdb=False) for sk, sm in p_masks.items()},
        "jrdb_heldout_3recordings_5seed": {
            "holdout_recording_reuse_disclosure": "Evaluated on the existing 3 JRDB holdout recordings (2 share locations/dates with training segments) repeatedly used since Wave 36.",
            "strata": {sk: _summarize_w46_stratum(j_err, sm, j_grp_te, j_unit_te, is_jrdb=True) for sk, sm in j_masks.items()},
        },
        "same_path_o2_equivariance_audit": o2_rows,
    }
    raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    if args.out_cache_npz is not None:
        np.savez_compressed(args.out_cache_npz, **merged)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()})")


if __name__ == "__main__":
    main()
