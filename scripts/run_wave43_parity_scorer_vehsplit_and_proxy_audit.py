"""Wave 43: Post-Audit Bug Fixes, Same-Pool + 5-Frame PoseLR TNT Reranker,
Vehicle-vs-Pedestrian Interaction Split, Controlled Lower-Limb Jitter Test,
and Two-Sided Automated Ankle-Proxy Audit (5 Seeds).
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

from scripts.ppt_mainline_o2_models import build_ground_pose_o2_inputs, fit_pinns_ground_homography
from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci, safe_site_clip_ci
from scripts.run_wave23_pinns_video_audit_and_6slot_ranker import _fit_cond_precursor_head
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave29_pinns_pcr6_emergence import SEEDS
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm, _fwd_rimm_nopose, _sub_obs, fit_rimm_scpa_swa_fold
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40
from scripts.run_wave42_start_bodyparts_and_multianchor import evaluate_jrdb_anatomical_start_and_multianchor
from scripts.run_wave42_tnt_bodyparts_and_kooij_5seed import _eval_masked_top1, _fit_kooij_gaze_fold, _fit_matched_rimm_variant, _fwd_kooij
from src.models.apa_precursor_leadtime import build_delayed_onset_start_stop_candidates
from src.models.cephalocaudal_and_car_gaze import (
    classify_visibility_strata,
    extract_blazepose33_cephalocaudal_and_gaze,
    extract_causal_5f_pose_lr_cues,
    extract_coco17_cephalocaudal_and_gaze,
    mask_neighbors_by_type,
)
from src.models.cond_precursor_ranker import build_conditioned_precursor_features, select_medoid_expected_ade
from src.models.cv_fallback_selector import compute_five_point_ols_cv, compute_last2_cv
from src.models.emergence_kalman_residual_6slot import apply_ekr6_regime_selector, compute_split_anatomical_covisibility
from src.models.emergence_maneuver_6slot import fit_strict_source_platt_and_slot_selector, horizon_and_post_onset_errors
from src.models.new_site_start_direction import (
    _cluster_boot_paired_diff_ci,
    build_causal_start_features,
    calibrate_source_lolo_fpr_thresholds,
    compute_initial_start_direction,
    evaluate_end_to_end_start_and_direction,
    fit_balanced_logistic_start,
    fit_o2_equivariant_direction_weights,
    predict_logistic_prob,
    predict_start_directions,
)
from src.models.passivity_ray_pcr6 import fit_site_balanced_pcr6_oof_selector
from src.models.pose_trust_gate import apply_foot_turn_pose_trust, compute_pose_trust_observables, fit_source_pose_trust_rules
from src.models.rimm_ah_scpa import calibrate_source_rimm_params, compute_von_neumann_rimm_anchor
from src.models.tnt_candidate_scorer import (
    build_tnt_candidate_features,
    fit_oof_tnt_lightweight_scorer,
    fit_oof_tnt_parity_scorer,
    predict_tnt_parity_top1,
    predict_tnt_scorer_top1,
)

PINNS_W43_ARMS = (
    "Primary_Top1_CondMedoid",
    "TNT_Legacy6_NoLR_Argmax1",
    "TNT_Parity7_Unconstrained_NoLR_Argmax1",
    "TNT_Parity7_Unconstrained_PoseLR_Argmax1",
    "TNT_Parity7_Anchored_NoLR_Argmax1",
    "TNT_Parity7_Anchored_PoseLR_Argmax1",
    "TNT_Parity8_PlusCV_Anchored_PoseLR_Argmax1",
    "SameWeight_NoNeighbors_Slot0",
    "SameWeight_PedOnly_Slot0",
    "SameWeight_VehicleOnly_Slot0",
    "SameWeight_AllNeighbors_Slot0",
    "SameWeight_NoNeighbors_Top1",
    "SameWeight_PedOnly_Top1",
    "SameWeight_VehicleOnly_Top1",
    "Kooij_1_MotionOnly_NoNbr_Slot0",
    "Kooij_2a_MotionPlusPedOnly_Slot0",
    "Kooij_2b_MotionPlusVehicleOnly_Slot0",
    "Kooij_2c_MotionPlusAllNeighbors_Slot0",
    "Kooij_3a_MotionPlusVehicleOnlyPlusCarGaze_Slot0",
    "Kooij_3b_MotionPlusAllNbrPlusCarGaze_Slot0",
)

JRDB_W43_ARMS = (
    "Primary_Top1_CondMedoid",
    "TNT_Legacy6_NoLR_Argmax1",
    "TNT_Parity7_Unconstrained_NoLR_Argmax1",
    "TNT_Parity7_Unconstrained_PoseLR_Argmax1",
    "TNT_Parity7_Anchored_NoLR_Argmax1",
    "TNT_Parity7_Anchored_PoseLR_Argmax1",
    "TNT_Parity8_PlusCV_Anchored_PoseLR_Argmax1",
)


def _score_parity_suite(
    oof_top1: np.ndarray,
    oof_a: np.ndarray,
    oof_ml: np.ndarray,
    p_top1: np.ndarray,
    pwa: np.ndarray,
    lgt: np.ndarray,
    hist_tr: np.ndarray,
    hist_te: np.ndarray,
    dt_tr: np.ndarray,
    dt_te: np.ndarray,
    fut_tr: np.ndarray,
    fut_te: np.ndarray,
    cv2_tr: np.ndarray,
    cv2_te: np.ndarray,
    cv5_tr: np.ndarray,
    cv5_te: np.ndarray,
    truth_tr: np.ndarray,
    grp_tr: np.ndarray,
    ed_tr: np.ndarray,
    ed_te: np.ndarray,
    ic_tr: np.ndarray,
    ic_te: np.ndarray,
    nm_tr: np.ndarray,
    nm_te: np.ndarray,
    lr_tr: np.ndarray,
    lr_te: np.ndarray,
    uf_tr: np.ndarray,
    uf_te: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Train & evaluate legacy 6-slot vs. parity Pool-7 ({Actual U 6}) & Pool-8 (+CV) scorers."""
    out_p, out_ix = {}, {}
    f6_tr = build_tnt_candidate_features(oof_a, oof_ml, hist_tr, dt_tr, fut_tr, cv2_tr, cv5_tr, ed_tr, ic_tr, nm_tr)
    f6_te = build_tnt_candidate_features(pwa, lgt, hist_te, dt_te, fut_te, cv2_te, cv5_te, ed_te, ic_te, nm_te)
    m6 = fit_oof_tnt_lightweight_scorer(f6_tr, oof_a, truth_tr, grp_tr)
    out_p["TNT_Legacy6_NoLR_Argmax1"], out_ix["legacy6"], _ = predict_tnt_scorer_top1(f6_te, pwa, m6)

    pool7_tr = np.concatenate([oof_top1[:, None], oof_a], axis=1)
    pool7_te = np.concatenate([p_top1[:, None], pwa], axis=1)
    lg7_tr = np.concatenate([oof_ml.max(axis=1, keepdims=True), oof_ml], axis=1)
    lg7_te = np.concatenate([lgt.max(axis=1, keepdims=True), lgt], axis=1)
    act_m7 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    zlr_tr, zlr_te = np.zeros_like(lr_tr), np.zeros_like(lr_te)

    f7_nolr_tr = build_tnt_candidate_features(
        pool7_tr, lg7_tr, hist_tr, dt_tr, fut_tr, cv2_tr, cv5_tr, ed_tr, ic_tr, nm_tr,
        pose_lr_cues=zlr_tr, is_actual_slot_mask=act_m7,
    )
    f7_nolr_te = build_tnt_candidate_features(
        pool7_te, lg7_te, hist_te, dt_te, fut_te, cv2_te, cv5_te, ed_te, ic_te, nm_te,
        pose_lr_cues=zlr_te, is_actual_slot_mask=act_m7,
    )
    f7_lr_tr = build_tnt_candidate_features(
        pool7_tr, lg7_tr, hist_tr, dt_tr, fut_tr, cv2_tr, cv5_tr, ed_tr, ic_tr, nm_tr,
        pose_lr_cues=lr_tr, is_actual_slot_mask=act_m7, u_ref_fwd=uf_tr,
    )
    f7_lr_te = build_tnt_candidate_features(
        pool7_te, lg7_te, hist_te, dt_te, fut_te, cv2_te, cv5_te, ed_te, ic_te, nm_te,
        pose_lr_cues=lr_te, is_actual_slot_mask=act_m7, u_ref_fwd=uf_te,
    )

    m7_u_nolr = fit_oof_tnt_parity_scorer(f7_nolr_tr, pool7_tr, truth_tr, grp_tr, allow_anchor_margin=False)
    m7_u_lr = fit_oof_tnt_parity_scorer(f7_lr_tr, pool7_tr, truth_tr, grp_tr, allow_anchor_margin=False)
    m7_a_nolr = fit_oof_tnt_parity_scorer(f7_nolr_tr, pool7_tr, truth_tr, grp_tr, allow_anchor_margin=True)
    m7_a_lr = fit_oof_tnt_parity_scorer(f7_lr_tr, pool7_tr, truth_tr, grp_tr, allow_anchor_margin=True)

    out_p["TNT_Parity7_Unconstrained_NoLR_Argmax1"], out_ix["p7_u_nolr"], _ = predict_tnt_parity_top1(f7_nolr_te, pool7_te, m7_u_nolr)
    out_p["TNT_Parity7_Unconstrained_PoseLR_Argmax1"], out_ix["p7_u_lr"], _ = predict_tnt_parity_top1(f7_lr_te, pool7_te, m7_u_lr)
    out_p["TNT_Parity7_Anchored_NoLR_Argmax1"], out_ix["p7_a_nolr"], _ = predict_tnt_parity_top1(f7_nolr_te, pool7_te, m7_a_nolr)
    out_p["TNT_Parity7_Anchored_PoseLR_Argmax1"], out_ix["p7_a_lr"], _ = predict_tnt_parity_top1(f7_lr_te, pool7_te, m7_a_lr)

    pool8_tr = np.concatenate([pool7_tr, cv2_tr[:, None]], axis=1)
    pool8_te = np.concatenate([pool7_te, cv2_te[:, None]], axis=1)
    lg8_tr = np.concatenate([lg7_tr, oof_ml[:, :1]], axis=1)
    lg8_te = np.concatenate([lg7_te, lgt[:, :1]], axis=1)
    act_m8 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    cv_m8 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
    f8_lr_tr = build_tnt_candidate_features(
        pool8_tr, lg8_tr, hist_tr, dt_tr, fut_tr, cv2_tr, cv5_tr, ed_tr, ic_tr, nm_tr,
        is_cv_slot_mask=cv_m8, pose_lr_cues=lr_tr, is_actual_slot_mask=act_m8, u_ref_fwd=uf_tr,
    )
    f8_lr_te = build_tnt_candidate_features(
        pool8_te, lg8_te, hist_te, dt_te, fut_te, cv2_te, cv5_te, ed_te, ic_te, nm_te,
        is_cv_slot_mask=cv_m8, pose_lr_cues=lr_te, is_actual_slot_mask=act_m8, u_ref_fwd=uf_te,
    )
    m8_a_lr = fit_oof_tnt_parity_scorer(f8_lr_tr, pool8_tr, truth_tr, grp_tr, allow_anchor_margin=True, cv_slot_idx=7)
    out_p["TNT_Parity8_PlusCV_Anchored_PoseLR_Argmax1"], out_ix["p8_a_lr"], _ = predict_tnt_parity_top1(f8_lr_te, pool8_te, m8_a_lr)
    return out_p, out_ix


def run_pinns_w43_shard(b: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
    dt, n, tf = 0.1, len(b["hist"]), b["truth"].shape[1]
    gd, grp_arr, jac_g = b["gd"], b["grp"], b["jac"]
    groups = sorted(set(grp_arr.tolist()))
    obs_dt_np = gd["obs_dt"].detach().cpu().numpy()
    fut_s_np = gd["fut_s"].detach().cpu().numpy()
    pv_np = gd["pose_vec_world"].detach().cpu().numpy()
    mp_np = gd["m_pose"].detach().cpu().numpy()
    cor_xy = pv_np[:, -1, 0]
    path_len_all = np.linalg.norm(np.diff(b["hist"], axis=1), axis=-1).sum(axis=1)
    cv_l2, _ = compute_last2_cv(b["hist"], obs_dt_np, fut_s_np)
    cv_5p, _ = compute_five_point_ols_cv(b["hist"], obs_dt_np, fut_s_np)
    obs_all = compute_pose_trust_observables(b["hist"], pv_np, mp_np, b["bbox"][:, :, 3].numpy())

    ceph = extract_coco17_cephalocaudal_and_gaze(
        b["kpts"].numpy(), b["bbox"].numpy(), pv_np,
        gd["bio_even"].cpu().numpy(), gd["signed_knee"].cpu().numpy(),
    )
    ug_t = torch.from_numpy(ceph["u_gaze_world"]).to(device)
    gv_t = torch.from_numpy(ceph["gaze_valid"]).to(device)
    vu_t = torch.from_numpy(ceph["vis_upper"]).to(device)
    edges_np, iscar_np, nbrm_np = gd["edges"].cpu().numpy(), gd["is_car"].cpu().numpy(), gd["nbr_mask"].cpu().numpy()

    gd_nonbr = mask_neighbors_by_type(gd, "none")
    gd_ped = mask_neighbors_by_type(gd, "ped_only")
    gd_veh = mask_neighbors_by_type(gd, "vehicle_only")

    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(
            b["kpts"].to(device), b["bbox"].to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"]
        )
        feat20 = build_conditioned_precursor_features(
            gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"],
            gd["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"],
        )
        feat20_nonbr = build_conditioned_precursor_features(
            gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"],
            gd["m_pose"], gd_nonbr["edges"], gd_nonbr["is_car"], gd_nonbr["nbr_mask"], gd["obs_dt"], use_interaction=False,
        )
        feat20_ped = build_conditioned_precursor_features(
            gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"],
            gd["m_pose"], gd_ped["edges"], gd_ped["is_car"], gd_ped["nbr_mask"], gd["obs_dt"],
        )
        feat20_veh = build_conditioned_precursor_features(
            gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"],
            gd["m_pose"], gd_veh["edges"], gd_veh["is_car"], gd_veh["nbr_mask"], gd["obs_dt"],
        )

    ns = len(seed_list)
    err_s = {nm: np.zeros((ns, n, 6), dtype=np.float64) for nm in PINNS_W43_ARMS}
    sel_ix = {k: np.zeros((ns, n), dtype=np.int64) for k in ("legacy6", "p7_u_nolr", "p7_u_lr", "p7_a_nolr", "p7_a_lr", "p8_a_lr")}
    t0 = time.perf_counter()

    for si, seed in enumerate(seed_list):
        for held in groups:
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_g, tr_g = torch.from_numpy(te).to(device), torch.from_numpy(tr).to(device)
            rcfg = calibrate_source_rimm_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], grp_arr[tr])
            with torch.inference_mode():
                pk_te = b["hist"][te, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g], **rcfg)["disp_world"].cpu().numpy()
                pk_tr = b["hist"][tr, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **rcfg)["disp_world"].cpu().numpy()

            m_po = fit_rimm_scpa_swa_fold(seed, True, True, rcfg, grp_arr, gd, sc, jac_g, tr, 128, epochs, 1.8e-3, device)
            with torch.inference_mode():
                ot = _fwd_rimm(m_po, gd, sc, jac_g, te_g)
                ot_nonbr = _fwd_rimm(m_po, gd_nonbr, sc, jac_g, te_g)
                ot_ped = _fwd_rimm(m_po, gd_ped, sc, jac_g, te_g)
                ot_veh = _fwd_rimm(m_po, gd_veh, sc, jac_g, te_g)
                pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
                p_same_np = _fwd_rimm_nopose(m_po, gd, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()
                p_same_np_nonbr = _fwd_rimm_nopose(m_po, gd_nonbr, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()
                p_same_np_ped = _fwd_rimm_nopose(m_po, gd_ped, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()
                p_same_np_veh = _fwd_rimm_nopose(m_po, gd_veh, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()

            err_s["SameWeight_NoNeighbors_Slot0"][si, te] = horizon_and_post_onset_errors(ot_nonbr["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)
            err_s["SameWeight_PedOnly_Slot0"][si, te] = horizon_and_post_onset_errors(ot_ped["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)
            err_s["SameWeight_VehicleOnly_Slot0"][si, te] = horizon_and_post_onset_errors(ot_veh["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)
            err_s["SameWeight_AllNeighbors_Slot0"][si, te] = horizon_and_post_onset_errors(pwt[:, 0], b["truth"][te], b["onset"][te], dt=dt)

            src_gs = sorted(set(grp_arr[tr].tolist()))
            oof_ml = np.zeros((len(tr), 6), dtype=np.float64)
            oof_cal = np.zeros((len(tr), 5), dtype=np.float64)
            oof_pk = np.zeros((len(tr), 6, tf, 2), dtype=np.float64)
            oof_snp = np.zeros((len(tr), tf, 2), dtype=np.float64)
            for gv in src_gs:
                vml = grp_arr[tr] == gv
                itr, iva = tr[~vml], tr[vml]
                iva_g, itr_g = torch.from_numpy(iva).to(device), torch.from_numpy(itr).to(device)
                mi = fit_rimm_scpa_swa_fold(seed + 19, True, True, rcfg, grp_arr, gd, sc, jac_g, itr, 128, max(16, epochs // 2), 1.8e-3, device)
                with torch.inference_mode():
                    oo, otr = _fwd_rimm(mi, gd, sc, jac_g, iva_g), _fwd_rimm(mi, gd, sc, jac_g, itr_g)
                    oof_ml[vml], oof_pk[vml] = oo["logits"].cpu().numpy(), oo["paths"].cpu().numpy()
                    oof_snp[vml] = _fwd_rimm_nopose(mi, gd, sc, jac_g, iva_g)["paths"][:, 0].cpu().numpy()
                chi = _fit_cond_precursor_head(seed + 19, feat20, otr["act_logits"].detach(), gd["y_act"][itr_g], gd["valid_act"][itr_g], itr, device)
                with torch.inference_mode():
                    oof_cal[vml] = chi(feat20[iva_g], oo["act_logits"]).cpu().numpy()

            pt_rules = fit_source_pose_trust_rules(cv_l2[tr], oof_snp, oof_pk[:, 0], b["truth"][tr], _sub_obs(obs_all, tr), grp_arr[tr])
            p_ft, _ = apply_foot_turn_pose_trust(p_same_np, pwt[:, 0], _sub_obs(obs_all, te), pt_rules["foot_turn_pose"])
            oof_ft, _ = apply_foot_turn_pose_trust(oof_snp, oof_pk[:, 0], _sub_obs(obs_all, tr), pt_rules["foot_turn_pose"])
            med_st = float(np.median(b["onset"][tr][b["ya"][tr, 0], 0]) * dt) if b["ya"][tr, 0].any() else 0.7
            st_o, sp_o = build_delayed_onset_start_stop_candidates(b["hist"][tr], cor_xy[tr], np.full(len(tr), med_st), fut_s_np[tr], dt_obs=dt)
            oof_a = oof_pk.copy()
            oof_a[:, 0], oof_a[:, 1], oof_a[:, 2] = oof_ft, st_o, sp_o
            cc = fit_strict_source_platt_and_slot_selector(oof_ml, oof_cal, oof_a, b["truth"][tr], b["ya"][tr], b["va"][tr])
            pco = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
            ixo = select_medoid_expected_ade(oof_a, oof_ml, pco, b["va"][tr], beta=max(float(cc["beta"]), 0.15))
            rcfg_s = fit_site_balanced_pcr6_oof_selector(pk_tr, oof_ft, oof_a[np.arange(len(tr)), ixo], b["truth"][tr], path_len_all[tr], grp_arr[tr])
            oof_top1 = apply_ekr6_regime_selector(pk_tr, oof_ft, oof_a[np.arange(len(tr)), ixo], path_len_all[tr], rcfg_s)

            with torch.inference_mode():
                otrf = _fwd_rimm(m_po, gd, sc, jac_g, tr_g)
            chf = _fit_cond_precursor_head(seed, feat20, otrf["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr, device)
            with torch.inference_mode():
                cal_te = chf(feat20[te_g], ot["act_logits"]).cpu().numpy()

            stt, spt = build_delayed_onset_start_stop_candidates(b["hist"][te], cor_xy[te], np.full(len(te), med_st), fut_s_np[te], dt_obs=dt)
            pwa = pwt.copy()
            pwa[:, 0], pwa[:, 1], pwa[:, 2] = p_ft, stt, spt
            pct = 1.0 / (1.0 + np.exp(-np.clip(cal_te * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
            ixt = select_medoid_expected_ade(pwa, lgt, pct, b["va"][te], beta=max(float(cc["beta"]), 0.15))
            p_top1 = apply_ekr6_regime_selector(pk_te, p_ft, pwa[np.arange(len(te)), ixt], path_len_all[te], rcfg_s)
            err_s["Primary_Top1_CondMedoid"][si, te] = horizon_and_post_onset_errors(p_top1, b["truth"][te], b["onset"][te], dt=dt)

            _, p_top1_nonbr = _eval_masked_top1(ot_nonbr, feat20_nonbr, chf, te_g, p_same_np_nonbr, _sub_obs(obs_all, te), pt_rules["foot_turn_pose"], b["hist"][te], cor_xy[te], med_st, fut_s_np[te], dt, cc, b["va"][te], pk_te, path_len_all[te], rcfg_s)
            _, p_top1_ped = _eval_masked_top1(ot_ped, feat20_ped, chf, te_g, p_same_np_ped, _sub_obs(obs_all, te), pt_rules["foot_turn_pose"], b["hist"][te], cor_xy[te], med_st, fut_s_np[te], dt, cc, b["va"][te], pk_te, path_len_all[te], rcfg_s)
            _, p_top1_veh = _eval_masked_top1(ot_veh, feat20_veh, chf, te_g, p_same_np_veh, _sub_obs(obs_all, te), pt_rules["foot_turn_pose"], b["hist"][te], cor_xy[te], med_st, fut_s_np[te], dt, cc, b["va"][te], pk_te, path_len_all[te], rcfg_s)
            err_s["SameWeight_NoNeighbors_Top1"][si, te] = horizon_and_post_onset_errors(p_top1_nonbr, b["truth"][te], b["onset"][te], dt=dt)
            err_s["SameWeight_PedOnly_Top1"][si, te] = horizon_and_post_onset_errors(p_top1_ped, b["truth"][te], b["onset"][te], dt=dt)
            err_s["SameWeight_VehicleOnly_Top1"][si, te] = horizon_and_post_onset_errors(p_top1_veh, b["truth"][te], b["onset"][te], dt=dt)

            lr_tr, uf_tr = extract_causal_5f_pose_lr_cues(b["hist"][tr], obs_dt_np[tr], pv_np[tr], mp_np[tr], ceph["u_gaze_world"][tr], ceph["gaze_valid"][tr], ceph["vis_upper"][tr], act_turn_diff=pco[:, 2] - pco[:, 3], return_u_fwd=True)
            lr_te, uf_te = extract_causal_5f_pose_lr_cues(b["hist"][te], obs_dt_np[te], pv_np[te], mp_np[te], ceph["u_gaze_world"][te], ceph["gaze_valid"][te], ceph["vis_upper"][te], act_turn_diff=pct[:, 2] - pct[:, 3], return_u_fwd=True)
            par_p, par_ix = _score_parity_suite(
                oof_top1, oof_a, oof_ml, p_top1, pwa, lgt, b["hist"][tr], b["hist"][te], obs_dt_np[tr], obs_dt_np[te],
                fut_s_np[tr], fut_s_np[te], cv_l2[tr], cv_l2[te], cv_5p[tr], cv_5p[te], b["truth"][tr], grp_arr[tr],
                edges_np[tr], edges_np[te], iscar_np[tr], iscar_np[te], nbrm_np[tr], nbrm_np[te], lr_tr, lr_te, uf_tr, uf_te,
            )
            for knm, ptrj in par_p.items():
                err_s[knm][si, te] = horizon_and_post_onset_errors(ptrj, b["truth"][te], b["onset"][te], dt=dt)
            for knm, iarr in par_ix.items():
                sel_ix[knm][si, te] = iarr

            # Matched-seed (seed+582) Vehicle-Only vs Pedestrian-Only vs All-Neighbors Kooij factorial
            m_k1 = _fit_matched_rimm_variant(seed, False, False, True, rcfg, grp_arr, gd_nonbr, sc, jac_g, tr, 128, epochs, 1.8e-3, device)
            m_k2a = _fit_matched_rimm_variant(seed, False, True, True, rcfg, grp_arr, gd_ped, sc, jac_g, tr, 128, epochs, 1.8e-3, device)
            m_k2b = _fit_matched_rimm_variant(seed, False, True, True, rcfg, grp_arr, gd_veh, sc, jac_g, tr, 128, epochs, 1.8e-3, device)
            m_k2c = _fit_matched_rimm_variant(seed, False, True, True, rcfg, grp_arr, gd, sc, jac_g, tr, 128, epochs, 1.8e-3, device)
            m_k3a = _fit_kooij_gaze_fold(seed, rcfg, grp_arr, gd_veh, ug_t, gv_t, vu_t, jac_g, tr, 128, epochs, 1.8e-3, device)
            m_k3b = _fit_kooij_gaze_fold(seed, rcfg, grp_arr, gd, ug_t, gv_t, vu_t, jac_g, tr, 128, epochs, 1.8e-3, device)
            with torch.inference_mode():
                err_s["Kooij_1_MotionOnly_NoNbr_Slot0"][si, te] = horizon_and_post_onset_errors(_fwd_rimm(m_k1, gd_nonbr, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)
                err_s["Kooij_2a_MotionPlusPedOnly_Slot0"][si, te] = horizon_and_post_onset_errors(_fwd_rimm(m_k2a, gd_ped, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)
                err_s["Kooij_2b_MotionPlusVehicleOnly_Slot0"][si, te] = horizon_and_post_onset_errors(_fwd_rimm(m_k2b, gd_veh, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)
                err_s["Kooij_2c_MotionPlusAllNeighbors_Slot0"][si, te] = horizon_and_post_onset_errors(_fwd_rimm(m_k2c, gd, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)
                err_s["Kooij_3a_MotionPlusVehicleOnlyPlusCarGaze_Slot0"][si, te] = horizon_and_post_onset_errors(_fwd_kooij(m_k3a, gd_veh, ug_t, gv_t, vu_t, jac_g, te_g)["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)
                err_s["Kooij_3b_MotionPlusAllNbrPlusCarGaze_Slot0"][si, te] = horizon_and_post_onset_errors(_fwd_kooij(m_k3b, gd, ug_t, gv_t, vu_t, jac_g, te_g)["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)

        print(f"[Wave 43 PINNS Shard] seed={seed} ({si+1}/{ns}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return {**{f"perr__{k}": v for k, v in err_s.items()}, **{f"psel__{k}": v for k, v in sel_ix.items()}}


def run_jrdb_w43_shard(data: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    tr_ids, te_ids = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    n_tr, n_te, tf = len(tr_ids), len(te_ids), truth_np.shape[1]
    obs_dt_np = np.full((len(hist_np), 1), 0.4, dtype=np.float64)
    fut_s_all = np.broadcast_to(np.arange(1, tf + 1, dtype=np.float64)[None, :] * 0.4, (len(hist_np), tf)).copy()
    cv_all, _ = compute_last2_cv(hist_np, obs_dt_np, fut_s_all)
    path_len_all = np.linalg.norm(np.diff(hist_np, axis=1), axis=-1).sum(axis=1)

    gd = {k: data[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd["obs_dt"] = torch.from_numpy(obs_dt_np).to(device)
    gd["fut_s"] = torch.from_numpy(fut_s_all).to(device)
    gd["y_act"], gd["valid_act"] = torch.from_numpy(ya_np).to(device), torch.from_numpy(va_np).to(device)
    tr_g, te_g = torch.from_numpy(tr_ids).to(device), torch.from_numpy(te_ids).to(device)

    pv_np = data["pose_vec_world"].numpy()
    mp_np = data["m_pose"].numpy()
    ceph3 = extract_blazepose33_cephalocaudal_and_gaze(data["joints_3d"], pv_np, data["bio_even"].numpy(), data["signed_knee"].numpy())

    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
        feat20 = build_conditioned_precursor_features(gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"], gd["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"])
        rcfg = calibrate_source_rimm_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], data["location"][tr_ids])
        pk_tr = hist_np[tr_ids, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **rcfg)["disp_world"].cpu().numpy()
        pk_te = hist_np[te_ids, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g], **rcfg)["disp_world"].cpu().numpy()

    obs_all = compute_pose_trust_observables(hist_np, pv_np, mp_np, data["boxes_2d"][:, :, 3])
    ns = len(seed_list)
    err_s = {nm: np.zeros((ns, n_te, 6), dtype=np.float64) for nm in JRDB_W43_ARMS}
    sel_ix = {k: np.zeros((ns, n_te), dtype=np.int64) for k in ("legacy6", "p7_u_nolr", "p7_u_lr", "p7_a_nolr", "p7_a_lr", "p8_a_lr")}
    locs_tr = sorted(set(data["location"][tr_ids].tolist()))
    cor_xy = pv_np[:, -1, 0]
    edges_np, iscar_np, nbrm_np = data["edges"].numpy(), data["is_car"].numpy(), data["nbr_mask"].numpy()
    t0 = time.perf_counter()

    for si, sd in enumerate(seed_list):
        m_po = fit_rimm_scpa_swa_fold(sd, True, False, rcfg, data["location"], gd, sc, None, tr_ids, 96, epochs, 1.8e-3, device)
        with torch.inference_mode():
            ot = _fwd_rimm(m_po, gd, sc, None, te_g)
            pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
            p_snp = _fwd_rimm_nopose(m_po, gd, sc, None, te_g)["paths"][:, 0].cpu().numpy()

        oof_ml, oof_cal = np.zeros((n_tr, 6), dtype=np.float64), np.zeros((n_tr, 5), dtype=np.float64)
        oof_pk, oof_snp = np.zeros((n_tr, 6, tf, 2), dtype=np.float64), np.zeros((n_tr, tf, 2), dtype=np.float64)
        for lv in locs_tr:
            vml = data["location"][tr_ids] == lv
            itr, iva = tr_ids[~vml], tr_ids[vml]
            if len(itr) == 0:
                continue
            iva_g, itr_g = torch.from_numpy(iva).to(device), torch.from_numpy(itr).to(device)
            mi = fit_rimm_scpa_swa_fold(sd + 29, True, False, rcfg, data["location"], gd, sc, None, itr, 96, max(14, epochs // 2), 1.8e-3, device)
            with torch.inference_mode():
                oo, otr = _fwd_rimm(mi, gd, sc, None, iva_g), _fwd_rimm(mi, gd, sc, None, itr_g)
                oof_ml[vml], oof_pk[vml] = oo["logits"].cpu().numpy(), oo["paths"].cpu().numpy()
                oof_snp[vml] = _fwd_rimm_nopose(mi, gd, sc, None, iva_g)["paths"][:, 0].cpu().numpy()
            chi = _fit_cond_precursor_head(sd + 29, feat20, otr["act_logits"].detach(), gd["y_act"][itr_g], gd["valid_act"][itr_g], itr, device)
            with torch.inference_mode():
                oof_cal[vml] = chi(feat20[iva_g], oo["act_logits"]).cpu().numpy()

        pt_r = fit_source_pose_trust_rules(cv_all[tr_ids], oof_snp, oof_pk[:, 0], truth_np[tr_ids], _sub_obs(obs_all, tr_ids), data["location"][tr_ids])
        p_ft, _ = apply_foot_turn_pose_trust(p_snp, pwt[:, 0], _sub_obs(obs_all, te_ids), pt_r["foot_turn_pose"])
        oof_ft, _ = apply_foot_turn_pose_trust(oof_snp, oof_pk[:, 0], _sub_obs(obs_all, tr_ids), pt_r["foot_turn_pose"])
        med_st = float(np.median(on_np[tr_ids][ya_np[tr_ids, 0], 0]) * 0.4) if ya_np[tr_ids, 0].any() else 0.8
        st_o, sp_o = build_delayed_onset_start_stop_candidates(hist_np[tr_ids], cor_xy[tr_ids], np.full(n_tr, med_st), fut_s_all[tr_ids], dt_obs=0.4)
        oof_a = oof_pk.copy()
        oof_a[:, 0], oof_a[:, 1], oof_a[:, 2] = oof_ft, st_o, sp_o
        cc = fit_strict_source_platt_and_slot_selector(oof_ml, oof_cal, oof_a, truth_np[tr_ids], ya_np[tr_ids], va_np[tr_ids])
        pco = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
        ixo = select_medoid_expected_ade(oof_a, oof_ml, pco, va_np[tr_ids], beta=max(float(cc["beta"]), 0.15))
        rcfg_s = fit_site_balanced_pcr6_oof_selector(pk_tr, oof_ft, oof_a[np.arange(n_tr), ixo], truth_np[tr_ids], path_len_all[tr_ids], data["location"][tr_ids])
        oof_top1 = apply_ekr6_regime_selector(pk_tr, oof_ft, oof_a[np.arange(n_tr), ixo], path_len_all[tr_ids], rcfg_s)

        with torch.inference_mode():
            otrf = _fwd_rimm(m_po, gd, sc, None, tr_g)
        chf = _fit_cond_precursor_head(sd, feat20, otrf["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr_ids, device)
        with torch.inference_mode():
            cal_te = chf(feat20[te_g], ot["act_logits"]).cpu().numpy()

        stt, spt = build_delayed_onset_start_stop_candidates(hist_np[te_ids], cor_xy[te_ids], np.full(n_te, med_st), fut_s_all[te_ids], dt_obs=0.4)
        pwa = pwt.copy()
        pwa[:, 0], pwa[:, 1], pwa[:, 2] = p_ft, stt, spt
        pct = 1.0 / (1.0 + np.exp(-np.clip(cal_te * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
        ixt = select_medoid_expected_ade(pwa, lgt, pct, va_np[te_ids], beta=max(float(cc["beta"]), 0.15))
        p_top1 = apply_ekr6_regime_selector(pk_te, p_ft, pwa[np.arange(n_te), ixt], path_len_all[te_ids], rcfg_s)
        err_s["Primary_Top1_CondMedoid"][si] = horizon_and_post_onset_errors(p_top1, truth_np[te_ids], on_np[te_ids], dt=0.4)

        lr_tr, uf_tr = extract_causal_5f_pose_lr_cues(hist_np[tr_ids], obs_dt_np[tr_ids], pv_np[tr_ids], mp_np[tr_ids], ceph3["u_gaze_world"][tr_ids], ceph3["gaze_valid"][tr_ids], ceph3["vis_upper"][tr_ids], act_turn_diff=pco[:, 2] - pco[:, 3], return_u_fwd=True)
        lr_te, uf_te = extract_causal_5f_pose_lr_cues(hist_np[te_ids], obs_dt_np[te_ids], pv_np[te_ids], mp_np[te_ids], ceph3["u_gaze_world"][te_ids], ceph3["gaze_valid"][te_ids], ceph3["vis_upper"][te_ids], act_turn_diff=pct[:, 2] - pct[:, 3], return_u_fwd=True)
        par_p, par_ix = _score_parity_suite(
            oof_top1, oof_a, oof_ml, p_top1, pwa, lgt, hist_np[tr_ids], hist_np[te_ids], obs_dt_np[tr_ids], obs_dt_np[te_ids],
            fut_s_all[tr_ids], fut_s_all[te_ids], cv_all[tr_ids], cv_all[te_ids], cv_all[tr_ids], cv_all[te_ids],
            truth_np[tr_ids], data["location"][tr_ids], edges_np[tr_ids], edges_np[te_ids], iscar_np[tr_ids], iscar_np[te_ids],
            nbrm_np[tr_ids], nbrm_np[te_ids], lr_tr, lr_te, uf_tr, uf_te,
        )
        for knm, ptrj in par_p.items():
            err_s[knm][si] = horizon_and_post_onset_errors(ptrj, truth_np[te_ids], on_np[te_ids], dt=0.4)
        for knm, iarr in par_ix.items():
            sel_ix[knm][si] = iarr
        print(f"[Wave 43 JRDB Shard] seed={sd} ({si+1}/{ns}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return {**{f"jerr__{k}": v for k, v in err_s.items()}, **{f"jsel__{k}": v for k, v in sel_ix.items()}}


def evaluate_pinns_192_lower_jitter_mechanism(cohort_npz: Path, meta_dir: Path) -> dict:
    """Controlled manipulation of lower-limb temporal jitter vs. synthetic noise on PINNS-192 start warning."""
    with np.load(cohort_npz, allow_pickle=False) as z:
        m192 = z["mask_first_stationary"].astype(bool)
        site, clip = z["site"][m192], z["clip"][m192]
        hist, truth = z["history"][m192].astype(np.float64), z["truth"][m192].astype(np.float64)
        bbox, kpts = z["bbox"][m192].astype(np.float64), z["joints"][m192].astype(np.float64)
        y_start = z["is_start"][m192].astype(bool)
        delay_ticks = z["delay_ticks"][m192].astype(np.int64)

    n = len(hist)
    h_mats, y_sums = np.zeros((n, 3, 3), dtype=np.float64), np.zeros(n, dtype=np.float64)
    for c in sorted(set(clip.tolist())):
        hm, ys = fit_pinns_ground_homography(json.loads((meta_dir / "videos" / c.rsplit("_", 1)[0] / "calib.json").read_text(encoding="utf-8")))
        idx_c = np.flatnonzero(clip == c)
        h_mats[idx_c], y_sums[idx_c] = hm, ys

    gp = build_ground_pose_o2_inputs(torch.from_numpy(hist), torch.from_numpy(kpts), torch.from_numpy(bbox), torch.from_numpy(h_mats), torch.from_numpy(y_sums))
    pv_np, be_np, sk_np, mp_np = gp["pose_vec_world"].numpy(), gp["bio_even"].numpy(), gp["signed_knee"].numpy(), gp["m_pose"].numpy()
    ceph = extract_coco17_cephalocaudal_and_gaze(kpts, bbox, pv_np, be_np, sk_np)
    base_mot = build_causal_start_features(hist, bbox, None, None, None, None, None, None, 0.1, include_pose=False)
    up, lo = ceph["upper_feat10"], ceph["lower_feat8"]

    lo_no_rates = lo.copy()
    lo_no_rates[:, [5, 6, 7]] = 0.0
    rng = np.random.default_rng(20261204)
    lo_syn_noise = rng.normal(loc=lo.mean(axis=0, keepdims=True), scale=np.maximum(lo.std(axis=0, keepdims=True), 1e-4), size=lo.shape)

    arms = {
        "Motion_Only": base_mot,
        "Motion_Plus_UpperHeadShoulderTrunk": np.column_stack([base_mot, up]),
        "Motion_Plus_FullPose_Raw": np.column_stack([base_mot, up, lo]),
        "Motion_Plus_FullPose_ZeroLowerTemporalJitter": np.column_stack([base_mot, up, lo_no_rates]),
        "Motion_Plus_Upper_Plus_MatchedVarGaussianNoise": np.column_stack([base_mot, up, lo_syn_noise]),
    }
    onset_idx = np.where(y_start, np.clip(delay_ticks - 1, 0, 29), -1)
    u_true, measurable = compute_initial_start_direction(truth - hist[:, -1:, :], onset_idx, y_start, dt=0.1, target_window_s=0.60, min_disp_m=0.30)

    probs = {a: np.zeros(n) for a in arms}
    thrs5 = {a: np.zeros(n) for a in arms}
    udir, uhas = np.zeros((n, 2)), np.zeros(n, dtype=bool)
    for held in sorted(set(site.tolist())):
        te, tr = np.flatnonzero(site == held), np.flatnonzero(site != held)
        cm_w = fit_o2_equivariant_direction_weights(hist[tr], pv_np[tr], mp_np[tr], u_true[tr], measurable[tr], site[tr], 0.1, include_pose=False)
        cp_w = fit_o2_equivariant_direction_weights(hist[tr], pv_np[tr], mp_np[tr], u_true[tr], measurable[tr], site[tr], 0.1, include_pose=True)
        u_p, has_p = predict_start_directions(hist[te], pv_np[te], mp_np[te], cm_w, cp_w, 0.1)["pose_equivariant"]
        udir[te], uhas[te] = u_p, has_p
        for a, xa in arms.items():
            th_d, _ = calibrate_source_lolo_fpr_thresholds(xa[tr], y_start[tr], site[tr], budgets=(0.05,))
            md = fit_balanced_logistic_start(xa[tr], y_start[tr], site[tr])
            probs[a][te] = predict_logistic_prob(xa[te], md)
            thrs5[a][te] = th_d["fpr_05pct"]

    out_arms = {}
    for a in arms:
        ev = evaluate_end_to_end_start_and_direction(probs[a] >= thrs5[a], udir, uhas, y_start, onset_idx, u_true, measurable, clip, dt=0.1)
        ev.pop("_masks", None)
        out_arms[a] = ev
    al_up = probs["Motion_Plus_UpperHeadShoulderTrunk"] >= thrs5["Motion_Plus_UpperHeadShoulderTrunk"]
    al_zr = probs["Motion_Plus_FullPose_ZeroLowerTemporalJitter"] >= thrs5["Motion_Plus_FullPose_ZeroLowerTemporalJitter"]
    al_fl = probs["Motion_Plus_FullPose_Raw"] >= thrs5["Motion_Plus_FullPose_Raw"]
    return {
        "n_episodes": int(n),
        "n_starts": int(y_start.sum()),
        "n_non_starts": int((~y_start).sum()),
        "arms_at_5pct_source_fpr": out_arms,
        "paired_recall_diff_zero_jitter_minus_raw_full": _cluster_boot_paired_diff_ci(al_zr, al_fl, y_start, clip),
        "paired_recall_diff_upper_minus_raw_full": _cluster_boot_paired_diff_ci(al_up, al_fl, y_start, clip),
    }


def summarize_pinns_w43(b: dict, merged: dict[str, np.ndarray]) -> dict:
    from src.models.cv_fallback_selector import compute_three_observable_cv_signals

    dt = 0.1
    grp_arr, unit_arr = b["grp"], b["unit"]
    groups = sorted(set(grp_arr.tolist()))
    obs_dt_np = b["gd"]["obs_dt"].detach().cpu().numpy()
    fut_s_np = b["gd"]["fut_s"].detach().cpu().numpy()
    cv_l2, _ = compute_last2_cv(b["hist"], obs_dt_np, fut_s_np)
    err_l2 = horizon_and_post_onset_errors(cv_l2, b["truth"], b["onset"], dt=dt)

    sig_all = compute_three_observable_cv_signals(
        b["hist"], obs_dt_np, fut_s_np,
        b["gd"]["quality"].cpu().numpy(), b["gd"]["m_pose"].cpu().numpy(),
        b["gd"]["pose_vec_world"].cpu().numpy(), b["bbox"][:, :, 3].numpy(),
        b["gd"]["edges"].cpu().numpy(), b["gd"]["is_car"].cpu().numpy(), b["gd"]["nbr_mask"].cpu().numpy(),
    )
    ceph = extract_coco17_cephalocaudal_and_gaze(
        b["kpts"].numpy(), b["bbox"].numpy(),
        b["gd"]["pose_vec_world"].cpu().numpy(), b["gd"]["bio_even"].cpu().numpy(), b["gd"]["signed_knee"].cpu().numpy(),
    )
    car99 = sig_all["true_car_ttc_le4s"]
    strata = {
        "all_1482": b["strata"]["all_1482"],
        "explicit_phys_emergence_118": b["strata"]["explicit_phys_emergence_118"],
        "core_explicit_short_phys_lt0p5m": b["strata"]["core_explicit_short_phys_lt0p5m"],
        "explicit_phys_emergence_active_maneuvers": b["strata"]["explicit_phys_emergence_active_maneuvers"],
        "explicit_phys_emergence_turn_only": b["strata"]["explicit_phys_emergence_turn_only"],
        "true_car_ttc_le4s": car99,
        "true_car_ttc_le4s_head_visible": car99 & (ceph["vis_sh_hip"] >= 0.60),
        "true_car_ttc_le4s_head_degraded": car99 & (ceph["vis_sh_hip"] < 0.60),
    }

    em = {nm: merged[f"perr__{nm}"].mean(axis=0) for nm in PINNS_W43_ARMS}
    all_mods = {"Last2_CV": err_l2, **em}
    k2 = ("ade1_full_m", "fde1_full_m")
    _eq2 = lambda a, m: {k: float(np.mean([a[m & (grp_arr == g), j].mean() for g in groups if np.any(m & (grp_arr == g))])) for j, k in enumerate(k2)}
    _pl2 = lambda a, m: {k: float(a[m, j].mean()) for j, k in enumerate(k2)}
    _pr = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"group_equal": safe_site_clip_ci(d2[m], grp_arr[m], unit_arr[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], unit_arr[m])}

    out = {}
    for snm, msk in strata.items():
        if not np.any(msk):
            continue
        p7a = merged["psel__p7_a_lr"][:, msk]
        p7u = merged["psel__p7_u_lr"][:, msk]
        p8a = merged["psel__p8_a_lr"][:, msk]
        pairs = {
            "legacy6_minus_primary": _pr(em["TNT_Legacy6_NoLR_Argmax1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "parity7_unconstrained_nolr_minus_primary": _pr(em["TNT_Parity7_Unconstrained_NoLR_Argmax1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "parity7_unconstrained_poselr_minus_primary": _pr(em["TNT_Parity7_Unconstrained_PoseLR_Argmax1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "parity7_unconstrained_poselr_minus_nolr": _pr(em["TNT_Parity7_Unconstrained_PoseLR_Argmax1"][:, :2] - em["TNT_Parity7_Unconstrained_NoLR_Argmax1"][:, :2], msk),
            "parity7_anchored_poselr_minus_primary": _pr(em["TNT_Parity7_Anchored_PoseLR_Argmax1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "parity7_anchored_poselr_minus_legacy6": _pr(em["TNT_Parity7_Anchored_PoseLR_Argmax1"][:, :2] - em["TNT_Legacy6_NoLR_Argmax1"][:, :2], msk),
            "parity8_anchored_poselr_minus_primary": _pr(em["TNT_Parity8_PlusCV_Anchored_PoseLR_Argmax1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "sameweight_veh_only_minus_no_nbr_slot0": _pr(em["SameWeight_VehicleOnly_Slot0"][:, :2] - em["SameWeight_NoNeighbors_Slot0"][:, :2], msk),
            "sameweight_ped_only_minus_no_nbr_slot0": _pr(em["SameWeight_PedOnly_Slot0"][:, :2] - em["SameWeight_NoNeighbors_Slot0"][:, :2], msk),
            "sameweight_all_nbr_minus_no_nbr_slot0": _pr(em["SameWeight_AllNeighbors_Slot0"][:, :2] - em["SameWeight_NoNeighbors_Slot0"][:, :2], msk),
            "sameweight_veh_only_minus_no_nbr_top1": _pr(em["SameWeight_VehicleOnly_Top1"][:, :2] - em["SameWeight_NoNeighbors_Top1"][:, :2], msk),
            "sameweight_ped_only_minus_no_nbr_top1": _pr(em["SameWeight_PedOnly_Top1"][:, :2] - em["SameWeight_NoNeighbors_Top1"][:, :2], msk),
            "sameweight_all_nbr_minus_no_nbr_top1": _pr(em["Primary_Top1_CondMedoid"][:, :2] - em["SameWeight_NoNeighbors_Top1"][:, :2], msk),
            "kooij_ped_only_minus_motion_only": _pr(em["Kooij_2a_MotionPlusPedOnly_Slot0"][:, :2] - em["Kooij_1_MotionOnly_NoNbr_Slot0"][:, :2], msk),
            "kooij_veh_only_minus_motion_only": _pr(em["Kooij_2b_MotionPlusVehicleOnly_Slot0"][:, :2] - em["Kooij_1_MotionOnly_NoNbr_Slot0"][:, :2], msk),
            "kooij_all_nbr_minus_motion_only": _pr(em["Kooij_2c_MotionPlusAllNeighbors_Slot0"][:, :2] - em["Kooij_1_MotionOnly_NoNbr_Slot0"][:, :2], msk),
            "kooij_all_nbr_minus_veh_only": _pr(em["Kooij_2c_MotionPlusAllNeighbors_Slot0"][:, :2] - em["Kooij_2b_MotionPlusVehicleOnly_Slot0"][:, :2], msk),
            "kooij_veh_gaze_minus_veh_only": _pr(em["Kooij_3a_MotionPlusVehicleOnlyPlusCarGaze_Slot0"][:, :2] - em["Kooij_2b_MotionPlusVehicleOnly_Slot0"][:, :2], msk),
            "kooij_all_gaze_minus_all_nbr": _pr(em["Kooij_3b_MotionPlusAllNbrPlusCarGaze_Slot0"][:, :2] - em["Kooij_2c_MotionPlusAllNeighbors_Slot0"][:, :2], msk),
        }
        out[snm] = {
            "n_windows": int(msk.sum()),
            "site_counts": {str(g): int((msk & (grp_arr == g)).sum()) for g in groups},
            "parity_selection_shares_pooled": {
                "p7_unconstrained_poselr_keep_actual_rate": float(np.mean(p7u == 0)),
                "p7_unconstrained_poselr_turn_slots_rate": float(np.mean((p7u == 4) | (p7u == 5))),
                "p7_anchored_poselr_keep_actual_rate": float(np.mean(p7a == 0)),
                "p7_anchored_poselr_turn_slots_rate": float(np.mean((p7a == 4) | (p7a == 5))),
                "p8_anchored_poselr_keep_actual_rate": float(np.mean(p8a == 0)),
                "p8_anchored_poselr_cv_rate": float(np.mean(p8a == 7)),
            },
            "models": {mn: {"site_equal": _eq2(ma, msk), "pooled": _pl2(ma, msk)} for mn, ma in all_mods.items()},
            "paired_ci95": pairs,
        }
    return out


def summarize_jrdb_w43(data: dict, merged: dict[str, np.ndarray]) -> dict:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    te_ids = np.flatnonzero(is_b)
    tf = truth_np.shape[1]
    obs_dt_np = np.full((len(te_ids), 1), 0.4, dtype=np.float64)
    fut_s_te = np.broadcast_to(np.arange(1, tf + 1, dtype=np.float64)[None, :] * 0.4, (len(te_ids), tf)).copy()
    cv_te, _ = compute_last2_cv(hist_np[te_ids], obs_dt_np, fut_s_te)
    err_cv = horizon_and_post_onset_errors(cv_te, truth_np[te_ids], on_np[te_ids], dt=0.4)

    sc_te, act_te = data["scene"][te_ids], data["actors"][te_ids]
    scenes = sorted(set(sc_te.tolist()))
    pl_te = np.linalg.norm(np.diff(hist_np[te_ids], axis=1), axis=-1).sum(axis=1)
    gt_d = np.linalg.norm(truth_np[te_ids] - hist_np[te_ids, -1:, :], axis=-1).max(axis=-1)

    j_strata = {
        "all_blind_1124": np.ones(len(te_ids), dtype=bool),
        "true_standing_gt_lt0p25m": gt_d < 0.25,
        "true_emergence_lt0p5m": data["e_true"][te_ids] & (pl_te < 0.50),
        "turn_windows": (ya_np[te_ids, 2] & va_np[te_ids, 2]) | (ya_np[te_ids, 3] & va_np[te_ids, 3]),
    }
    em = {nm: merged[f"jerr__{nm}"].mean(axis=0) for nm in JRDB_W43_ARMS}
    all_mods = {"Last2_CV": err_cv, **em}
    k2 = ("ade1_full_m", "fde1_full_m")
    _eq2 = lambda a, m: {k: float(np.mean([a[m & (sc_te == s), j].mean() for s in scenes if np.any(m & (sc_te == s))])) for j, k in enumerate(k2)}
    _pl2 = lambda a, m: {k: float(a[m, j].mean()) for j, k in enumerate(k2)}
    _pr = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"scene_equal": _loc_bootstrap_ci(d2[m], sc_te[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], act_te[m])}

    out = {}
    for snm, msk in j_strata.items():
        if not np.any(msk):
            continue
        p7a = merged["jsel__p7_a_lr"][:, msk]
        p8a = merged["jsel__p8_a_lr"][:, msk]
        pairs = {
            "legacy6_minus_primary": _pr(em["TNT_Legacy6_NoLR_Argmax1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "parity7_unconstrained_nolr_minus_primary": _pr(em["TNT_Parity7_Unconstrained_NoLR_Argmax1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "parity7_unconstrained_poselr_minus_primary": _pr(em["TNT_Parity7_Unconstrained_PoseLR_Argmax1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "parity7_anchored_poselr_minus_primary": _pr(em["TNT_Parity7_Anchored_PoseLR_Argmax1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "parity7_anchored_poselr_minus_legacy6": _pr(em["TNT_Parity7_Anchored_PoseLR_Argmax1"][:, :2] - em["TNT_Legacy6_NoLR_Argmax1"][:, :2], msk),
            "parity8_anchored_poselr_minus_primary": _pr(em["TNT_Parity8_PlusCV_Anchored_PoseLR_Argmax1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
        }
        out[snm] = {
            "n_windows": int(msk.sum()),
            "parity_selection_shares_pooled": {
                "p7_anchored_poselr_keep_actual_rate": float(np.mean(p7a == 0)),
                "p7_anchored_poselr_turn_slots_rate": float(np.mean((p7a == 4) | (p7a == 5))),
                "p8_anchored_poselr_keep_actual_rate": float(np.mean(p8a == 0)),
                "p8_anchored_poselr_cv_rate": float(np.mean(p8a == 7)),
            },
            "models": {mn: {"scene_equal": _eq2(ma, msk), "pooled": _pl2(ma, msk)} for mn, ma in all_mods.items()},
            "paired_ci95": pairs,
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta-dir", type=Path, required=True)
    ap.add_argument("--pose-npz", type=Path, required=True)
    ap.add_argument("--joint-zip", type=Path, required=True)
    ap.add_argument("--cohort-npz", type=Path, default=None)
    ap.add_argument("--causal-map-bin", type=Path, default=None)
    ap.add_argument("--video-cache-dir", type=Path, default=Path("/tmp/w43_vids"))
    ap.add_argument("--explicit-audit-json", type=Path, default=Path("data/annotations/pinns_explicit_241_visual_audit.json"))
    ap.add_argument("--wave24-labels-json", type=Path, default=Path("data/annotations/pinns_blind_raw_video_emergence_labels.json"))
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--jrdb-cache-pkl", type=Path, default=None)
    ap.add_argument("--seeds", type=str, default="42,1024,2025,3407,4096")
    ap.add_argument("--pinns-shard-out", type=Path, default=None)
    ap.add_argument("--jrdb-shard-out", type=Path, default=None)
    ap.add_argument("--merge-pinns-shards", type=Path, nargs="*", default=None)
    ap.add_argument("--merge-jrdb-shards", type=Path, nargs="*", default=None)
    ap.add_argument("--out-json", type=Path, default=Path("results/wave43_parity_scorer_vehsplit_and_proxy_audit_verified.json"))
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--jrdb-epochs", type=int, default=30)
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    s_list = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.pinns_shard_out is not None or args.merge_pinns_shards:
        b = _load_pinns_bundle_w40(args, dev)
        b["gd"]["bbox_h"] = b["bbox"][:, :, 3].to(dev)
        b["gd"]["ank_conf"] = (0.5 * (b["kpts"][:, :, 15, 2] + b["kpts"][:, :, 16, 2])).clamp(0.0, 1.0).to(dev)
    if args.pinns_shard_out is not None:
        args.pinns_shard_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.pinns_shard_out, **run_pinns_w43_shard(b, s_list, args.epochs, dev))
    if args.jrdb_shard_out is not None:
        args.jrdb_shard_out.parent.mkdir(parents=True, exist_ok=True)
        with args.jrdb_cache_pkl.open("rb") as f:
            obj = pickle.load(f)
        j_data = obj[0] if isinstance(obj, tuple) else obj
        np.savez_compressed(args.jrdb_shard_out, **run_jrdb_w43_shard(j_data, s_list, args.jrdb_epochs, dev))
    if args.merge_pinns_shards and args.merge_jrdb_shards:
        ps = [np.load(p, allow_pickle=False) for p in args.merge_pinns_shards]
        p_merged = {k: np.concatenate([s[k] for s in ps], axis=0) for k in ps[0].files}
        js = [np.load(p, allow_pickle=False) for p in args.merge_jrdb_shards]
        j_merged = {k: np.concatenate([s[k] for s in js], axis=0) for k in js[0].files}
        with args.jrdb_cache_pkl.open("rb") as f:
            obj = pickle.load(f)
        j_data = obj[0] if isinstance(obj, tuple) else obj
        out_doc = {
            "wave": "wave43_parity_scorer_poselr_vehicle_ped_split_and_untruncated_ankle_proxy_audit_5seed",
            "audit_disclosures": {
                "tnt_candidate_parity_and_poselr": "Fixes Wave 42 candidate-pool mismatch ({Actual_Top1 U 6 Slots} & {+Last-2 CV}) and wires non-zero 5-frame O(2)-equivariant left/right body orientation & turn cues, comparing unconstrained vs. inner-OOF margin-anchored selection.",
                "neighbor_type_attribution": "Partitions neighbor graph into NoNeighbors, PedestrianOnly, VehicleOnly, and AllNeighbors under both same-weight masking and matched-seed (seed+582) training.",
                "ankle_proxy_candor": "Automated planar 3D BlazePose ankle-to-hip / inter-ankle >=8cm threshold is a planar displacement proxy (measures_foot_liftoff=False), reported separately for source train10 vs. held-out 3 recordings under both one-sided pre-speed and two-sided untruncated search.",
                "track_b_human_scorer_fix": "Missing both first_visible_prep_rel_frame and first_visible_step_rel_frame is classified as indeterminate_missing_anchors (never counted as pre-preparatory).",
                "independent_human_annotations_collected": False,
            },
            "pinns_4site_loso_parity_and_neighbor_split": summarize_pinns_w43(b, p_merged),
            "jrdb_heldout_3recordings_parity_scorer": summarize_jrdb_w43(j_data, j_merged),
            "pinns_192_controlled_lower_jitter_test": evaluate_pinns_192_lower_jitter_mechanism(args.cohort_npz, args.meta_dir),
            "jrdb_two_sided_ankle_proxy_audit": evaluate_jrdb_anatomical_start_and_multianchor(args.repo_root),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        raw_b = (json.dumps(out_doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_bytes(raw_b)
        print(f"Saved {args.out_json} ({len(raw_b)} bytes, sha256={hashlib.sha256(raw_b).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
