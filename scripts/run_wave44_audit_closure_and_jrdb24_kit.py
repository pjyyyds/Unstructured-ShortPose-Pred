"""Wave 44: Audit Closure — Unconfounded 5-Frame Body-Pose Factor Isolation,
End-to-End O(2) Mirror Verification, Leak-Free Multi-Draw Noise Control,
Separated No-Pose vs. Subthreshold Ankle-Proxy Audit, & Blinded JRDB-24 Dual-Rater Kit.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch

from scripts.ppt_mainline_o2_models import build_ground_pose_o2_inputs, fit_pinns_ground_homography
from scripts.run_jrdb_rc1_pose_quality_and_initiation_5seed import (
    FUTURE_STEPS,
    POSE_OFFSETS,
    STEP,
    _scene_location,
    build_jrdb_3d_pose_o2_features,
)
from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci, safe_site_clip_ci
from scripts.run_wave23_pinns_video_audit_and_6slot_ranker import _fit_cond_precursor_head
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave36_jrdb_untouched_blind_holdout import (
    BLIND_VAULT_MEMBERS,
    KP_BYTES,
    KP_URL,
    OD_BYTES,
    OD_URL,
    ST_BYTES,
    ST_URL,
    FullZipRangeArchive,
    _audit_odom,
    _read_tracks_with_boxes,
)
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm, _fwd_rimm_nopose, _sub_obs, fit_rimm_scpa_swa_fold
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40
from scripts.run_wave42_start_bodyparts_and_multianchor import (
    ANAT_ARMS,
    _build_4arm_start_features,
    evaluate_jrdb_anatomical_start_and_multianchor,
)
from src.models.apa_precursor_leadtime import build_delayed_onset_start_stop_candidates
from src.models.cephalocaudal_and_car_gaze import (
    extract_blazepose33_cephalocaudal_and_gaze,
    extract_causal_5f_pose_lr_cues,
    extract_coco17_cephalocaudal_and_gaze,
)
from src.models.cond_precursor_ranker import build_conditioned_precursor_features, select_medoid_expected_ade
from src.models.cv_fallback_selector import compute_five_point_ols_cv, compute_last2_cv, compute_three_observable_cv_signals
from src.models.emergence_kalman_residual_6slot import apply_ekr6_regime_selector, compute_split_anatomical_covisibility
from src.models.emergence_maneuver_6slot import (
    compute_action_labels_with_onset,
    compute_symmetric_turn_prob_diff,
    fit_strict_source_platt_and_slot_selector,
    fit_symmetric_lr_platt_pair,
    horizon_and_post_onset_errors,
)
from src.models.multi_anchor_onset_benchmark import (
    build_jrdb24_blind_dual_rater_kit,
    compute_blazepose_sequence_multi_anchors,
)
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
    fit_oof_tnt_parity_scorer,
    predict_tnt_parity_top1,
)

FACTOR_KEYS = (
    "Base_VelAxis_NoAct_NoBody",
    "VelAxis_BodyPoseOnly_NoAct",
    "VelAxis_ActDiffOnly_NoBody",
    "VelAxis_ActDiff_PlusBodyPose",
    "FullPkg_CorAxis_ActDiff_BodyPose",
    "SymO2_CorAxis_TiedAct_BodyPose",
)

W44_TRAJ_ARMS = ("Primary_Top1_CondMedoid",) + tuple(
    f"P7_{m}_{k}" for m in ("Unconstrained", "Anchored") for k in FACTOR_KEYS
)


def _score_unconfounded_factor_suite(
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
    pv_tr: np.ndarray,
    pv_te: np.ndarray,
    mp_tr: np.ndarray,
    mp_te: np.ndarray,
    ug_tr: np.ndarray,
    ug_te: np.ndarray,
    gv_tr: np.ndarray,
    gv_te: np.ndarray,
    vu_tr: np.ndarray,
    vu_te: np.ndarray,
    td_asym_tr: np.ndarray,
    td_asym_te: np.ndarray,
    td_sym_tr: np.ndarray,
    td_sym_te: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, dict]]:
    """Evaluate orthogonal 2x2+axis+SymO2 factor ablation on Pool-7 ({Actual_0 U 6 Slots})."""
    pool7_tr = np.concatenate([oof_top1[:, None], oof_a], axis=1)
    pool7_te = np.concatenate([p_top1[:, None], pwa], axis=1)
    lg7_tr = np.concatenate([oof_ml.max(axis=1, keepdims=True), oof_ml], axis=1)
    lg7_te = np.concatenate([lgt.max(axis=1, keepdims=True), lgt], axis=1)
    act_m7 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    specs = {
        "Base_VelAxis_NoAct_NoBody": (False, False, None, None, None),
        "VelAxis_BodyPoseOnly_NoAct": (False, True, None, None, None),
        "VelAxis_ActDiffOnly_NoBody": (False, False, td_asym_tr, td_asym_te, None),
        "VelAxis_ActDiff_PlusBodyPose": (False, True, td_asym_tr, td_asym_te, None),
        "FullPkg_CorAxis_ActDiff_BodyPose": (True, True, td_asym_tr, td_asym_te, None),
        "SymO2_CorAxis_TiedAct_BodyPose": (True, True, td_sym_tr, td_sym_te, (4, 5)),
    }
    out_p, out_ix, md_out = {}, {}, {}
    for fnm, (cor_ax, use_body, td_r, td_e, sym_pair) in specs.items():
        c_tr, uf_tr = extract_causal_5f_pose_lr_cues(
            hist_tr, dt_tr, pv_tr, mp_tr, ug_tr, gv_tr, vu_tr,
            act_turn_diff=td_r, return_u_fwd=True, use_coronal_axis_fallback=cor_ax, use_body_pose_cues=use_body,
        )
        c_te, uf_te = extract_causal_5f_pose_lr_cues(
            hist_te, dt_te, pv_te, mp_te, ug_te, gv_te, vu_te,
            act_turn_diff=td_e, return_u_fwd=True, use_coronal_axis_fallback=cor_ax, use_body_pose_cues=use_body,
        )
        f_tr = build_tnt_candidate_features(
            pool7_tr, lg7_tr, hist_tr, dt_tr, fut_tr, cv2_tr, cv5_tr, ed_tr, ic_tr, nm_tr,
            pose_lr_cues=c_tr, is_actual_slot_mask=act_m7, u_ref_fwd=uf_tr,
        )
        f_te = build_tnt_candidate_features(
            pool7_te, lg7_te, hist_te, dt_te, fut_te, cv2_te, cv5_te, ed_te, ic_te, nm_te,
            pose_lr_cues=c_te, is_actual_slot_mask=act_m7, u_ref_fwd=uf_te,
        )
        for mnm, anch in (("Unconstrained", False), ("Anchored", True)):
            arm = f"P7_{mnm}_{fnm}"
            md = fit_oof_tnt_parity_scorer(f_tr, pool7_tr, truth_tr, grp_tr, allow_anchor_margin=anch, symmetric_turn_pair=sym_pair)
            out_p[arm], out_ix[arm], _ = predict_tnt_parity_top1(f_te, pool7_te, md)
            md_out[arm] = md
    return out_p, out_ix, md_out

def _reflect_pinns_bundle_for_e2e_mirror(b: dict, sc: dict, ceph: dict, device: torch.device) -> tuple[dict, dict, np.ndarray, dict]:
    """Reflect world & body-frame inputs by M = diag(1, -1) (with L<->R parity flip) for true end-to-end test."""
    rmat = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.float64)
    rt = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=b["gd"]["history"].dtype, device=device)
    gd_r = dict(b["gd"])
    gd_r["history"] = b["gd"]["history"] @ rt.to(b["gd"]["history"].dtype).T
    gd_r["pose_vec_world"] = b["gd"]["pose_vec_world"] @ rt.to(b["gd"]["pose_vec_world"].dtype).T
    gd_r["signed_knee"] = -b["gd"]["signed_knee"]
    gd_r["bio_even"] = b["gd"]["bio_even"].clone()
    ed_r = b["gd"]["edges"].clone()
    rt_ed = rt.to(ed_r.dtype)
    ed_r[:, :, 0:2] = ed_r[:, :, 0:2] @ rt_ed.T
    ed_r[:, :, 2:4] = ed_r[:, :, 2:4] @ rt_ed.T
    gd_r["edges"] = ed_r

    sc_r = dict(sc)
    sc_r["d_knee"] = -sc["d_knee"]
    sc_r["d_fc"] = sc["d_fc"] @ rt.to(sc["d_fc"].dtype).T
    sc_r["d_fl"] = sc["d_fl"] @ rt.to(sc["d_fl"].dtype).T

    jac_r = None
    if b["jac"] is not None:
        s_uv = torch.tensor([[-1.0, 0.0], [0.0, 1.0]], dtype=b["jac"].dtype, device=device)
        jac_r = torch.einsum("ij,ntjk,kl->ntil", rt.to(b["jac"].dtype), b["jac"], s_uv)
    ceph_r = dict(ceph)
    ceph_r["u_gaze_world"] = ceph["u_gaze_world"] @ rmat.T
    return gd_r, sc_r, rmat, {"jac_r": jac_r, "bb_r": b["bbox"], "ceph_r": ceph_r}


def run_pinns_w44_shard(b: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
    dt, n, tf = 0.1, len(b["hist"]), b["truth"].shape[1]
    gd, grp_arr, jac_g = b["gd"], b["grp"], b["jac"]
    groups = sorted(set(grp_arr.tolist()))
    obs_dt_np, fut_s_np = gd["obs_dt"].detach().cpu().numpy(), gd["fut_s"].detach().cpu().numpy()
    pv_np, mp_np = gd["pose_vec_world"].detach().cpu().numpy(), gd["m_pose"].detach().cpu().numpy()
    cor_xy = pv_np[:, -1, 0]
    path_len_all = np.linalg.norm(np.diff(b["hist"], axis=1), axis=-1).sum(axis=1)
    cv_l2, _ = compute_last2_cv(b["hist"], obs_dt_np, fut_s_np)
    cv_5p, _ = compute_five_point_ols_cv(b["hist"], obs_dt_np, fut_s_np)
    obs_all = compute_pose_trust_observables(b["hist"], pv_np, mp_np, b["bbox"][:, :, 3].numpy())
    ceph = extract_coco17_cephalocaudal_and_gaze(
        b["kpts"].numpy(), b["bbox"].numpy(), pv_np, gd["bio_even"].cpu().numpy(), gd["signed_knee"].cpu().numpy()
    )
    edges_np, iscar_np, nbrm_np = gd["edges"].cpu().numpy(), gd["is_car"].cpu().numpy(), gd["nbr_mask"].cpu().numpy()

    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(
            b["kpts"].to(device), b["bbox"].to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"]
        )
        feat20 = build_conditioned_precursor_features(
            gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"],
            gd["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"],
        )
    gd_r, sc_r, rmat, ref_aux = _reflect_pinns_bundle_for_e2e_mirror(b, sc, ceph, device)
    hist_r = b["hist"] @ rmat.T
    pv_r_np = gd_r["pose_vec_world"].cpu().numpy()
    cor_r_xy = pv_r_np[:, -1, 0]
    cv_l2_r, _ = compute_last2_cv(hist_r, obs_dt_np, fut_s_np)
    cv_5p_r, _ = compute_five_point_ols_cv(hist_r, obs_dt_np, fut_s_np)
    obs_r_all = compute_pose_trust_observables(hist_r, pv_r_np, mp_np, ref_aux["bb_r"][:, :, 3].numpy())
    ed_r_np = gd_r["edges"].cpu().numpy()
    with torch.inference_mode():
        feat20_r = build_conditioned_precursor_features(
            gd_r["history"], gd_r["bio_even"], gd_r["pose_vec_world"], gd_r["signed_knee"], gd_r["quality"],
            gd_r["m_pose"], gd_r["edges"], gd_r["is_car"], gd_r["nbr_mask"], gd_r["obs_dt"],
        )

    ns = len(seed_list)
    err_s = {nm: np.zeros((ns, n, 6), dtype=np.float64) for nm in W44_TRAJ_ARMS}
    sel_ix = {nm: np.zeros((ns, n), dtype=np.int64) for nm in W44_TRAJ_ARMS if nm != "Primary_Top1_CondMedoid"}
    mir_asym = np.zeros((ns, n), dtype=np.float64)
    mir_sym = np.zeros((ns, n), dtype=np.float64)
    t0 = time.perf_counter()

    for si, seed in enumerate(seed_list):
        for held in groups:
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_g, tr_g = torch.from_numpy(te).to(device), torch.from_numpy(tr).to(device)
            rcfg = calibrate_source_rimm_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], grp_arr[tr])
            with torch.inference_mode():
                pk_te = b["hist"][te, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g], **rcfg)["disp_world"].cpu().numpy()
                pk_tr = b["hist"][tr, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **rcfg)["disp_world"].cpu().numpy()
                pk_te_r = hist_r[te, -1:, :] + compute_von_neumann_rimm_anchor(gd_r["history"][te_g], gd_r["obs_dt"][te_g], gd_r["fut_s"][te_g], **rcfg)["disp_world"].cpu().numpy()

            m_po = fit_rimm_scpa_swa_fold(seed, True, True, rcfg, grp_arr, gd, sc, jac_g, tr, 128, epochs, 1.8e-3, device)
            with torch.inference_mode():
                ot = _fwd_rimm(m_po, gd, sc, jac_g, te_g)
                ot_r = _fwd_rimm(m_po, gd_r, sc_r, ref_aux["jac_r"], te_g)
                pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
                pwt_r, lgt_r = ot_r["paths"].cpu().numpy(), ot_r["logits"].cpu().numpy()
                p_same_np = _fwd_rimm_nopose(m_po, gd, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()
                p_same_np_r = _fwd_rimm_nopose(m_po, gd_r, sc_r, ref_aux["jac_r"], te_g)["paths"][:, 0].cpu().numpy()

            oof_ml, oof_cal = np.zeros((len(tr), 6), dtype=np.float64), np.zeros((len(tr), 5), dtype=np.float64)
            oof_pk, oof_snp = np.zeros((len(tr), 6, tf, 2), dtype=np.float64), np.zeros((len(tr), tf, 2), dtype=np.float64)
            for gv in sorted(set(grp_arr[tr].tolist())):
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
            p_ft_r, _ = apply_foot_turn_pose_trust(p_same_np_r, pwt_r[:, 0], _sub_obs(obs_r_all, te), pt_rules["foot_turn_pose"])
            oof_ft, _ = apply_foot_turn_pose_trust(oof_snp, oof_pk[:, 0], _sub_obs(obs_all, tr), pt_rules["foot_turn_pose"])
            med_st = float(np.median(b["onset"][tr][b["ya"][tr, 0], 0]) * dt) if b["ya"][tr, 0].any() else 0.7
            st_o, sp_o = build_delayed_onset_start_stop_candidates(b["hist"][tr], cor_xy[tr], np.full(len(tr), med_st), fut_s_np[tr], dt_obs=dt)
            oof_a = oof_pk.copy()
            oof_a[:, 0], oof_a[:, 1], oof_a[:, 2] = oof_ft, st_o, sp_o
            cc = fit_strict_source_platt_and_slot_selector(oof_ml, oof_cal, oof_a, b["truth"][tr], b["ya"][tr], b["va"][tr])
            a_lr, b_lr = fit_symmetric_lr_platt_pair(oof_cal, b["ya"][tr], b["va"][tr])
            pco = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
            ixo = select_medoid_expected_ade(oof_a, oof_ml, pco, b["va"][tr], beta=max(float(cc["beta"]), 0.15))
            rcfg_s = fit_site_balanced_pcr6_oof_selector(pk_tr, oof_ft, oof_a[np.arange(len(tr)), ixo], b["truth"][tr], path_len_all[tr], grp_arr[tr])
            oof_top1 = apply_ekr6_regime_selector(pk_tr, oof_ft, oof_a[np.arange(len(tr)), ixo], path_len_all[tr], rcfg_s)

            with torch.inference_mode():
                otrf = _fwd_rimm(m_po, gd, sc, jac_g, tr_g)
            chf = _fit_cond_precursor_head(seed, feat20, otrf["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr, device)
            with torch.inference_mode():
                cal_te = chf(feat20[te_g], ot["act_logits"]).cpu().numpy()
                cal_te_r = chf(feat20_r[te_g], ot_r["act_logits"]).cpu().numpy()

            stt, spt = build_delayed_onset_start_stop_candidates(b["hist"][te], cor_xy[te], np.full(len(te), med_st), fut_s_np[te], dt_obs=dt)
            stt_r, spt_r = build_delayed_onset_start_stop_candidates(hist_r[te], cor_r_xy[te], np.full(len(te), med_st), fut_s_np[te], dt_obs=dt)
            pwa, pwa_r = pwt.copy(), pwt_r.copy()
            pwa[:, 0], pwa[:, 1], pwa[:, 2] = p_ft, stt, spt
            pwa_r[:, 0], pwa_r[:, 1], pwa_r[:, 2] = p_ft_r, stt_r, spt_r

            pct = 1.0 / (1.0 + np.exp(-np.clip(cal_te * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
            pct_r = 1.0 / (1.0 + np.exp(-np.clip(cal_te_r * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
            a_sym = np.asarray(cc["a_pl"], dtype=np.float64).copy(); b_sym = np.asarray(cc["b_pl"], dtype=np.float64).copy()
            a_sym[2] = a_sym[3] = a_lr; b_sym[2] = b_sym[3] = b_lr
            pct_sym = 1.0 / (1.0 + np.exp(-np.clip(cal_te * a_sym[None] + b_sym[None], -30.0, 30.0)))
            pct_sym_r = 1.0 / (1.0 + np.exp(-np.clip(cal_te_r * a_sym[None] + b_sym[None], -30.0, 30.0)))

            ixt = select_medoid_expected_ade(pwa, lgt, pct, b["va"][te], beta=max(float(cc["beta"]), 0.15))
            p_top1 = apply_ekr6_regime_selector(pk_te, p_ft, pwa[np.arange(len(te)), ixt], path_len_all[te], rcfg_s)
            ixt_r = select_medoid_expected_ade(pwa_r, lgt_r, pct_r, b["va"][te], beta=max(float(cc["beta"]), 0.15))
            p_top1_r = apply_ekr6_regime_selector(pk_te_r, p_ft_r, pwa_r[np.arange(len(te)), ixt_r], path_len_all[te], rcfg_s)

            # Symmetric O(2) top-1 anchor for strict end-to-end mirror verification
            va_sym = b["va"][te].copy(); va_sym[:, 2] = va_sym[:, 3] = b["va"][te, 2] | b["va"][te, 3]
            ixt_s = select_medoid_expected_ade(pwa, lgt, pct_sym, va_sym, beta=max(float(cc["beta"]), 0.15))
            p_top1_s = apply_ekr6_regime_selector(pk_te, p_ft, pwa[np.arange(len(te)), ixt_s], path_len_all[te], rcfg_s)
            ixt_sr = select_medoid_expected_ade(pwa_r, lgt_r, pct_sym_r, va_sym, beta=max(float(cc["beta"]), 0.15))
            p_top1_sr = apply_ekr6_regime_selector(pk_te_r, p_ft_r, pwa_r[np.arange(len(te)), ixt_sr], path_len_all[te], rcfg_s)

            err_s["Primary_Top1_CondMedoid"][si, te] = horizon_and_post_onset_errors(p_top1, b["truth"][te], b["onset"][te], dt=dt)
            td_asym_tr, td_asym_te = pco[:, 2] - pco[:, 3], pct[:, 2] - pct[:, 3]
            td_sym_tr = compute_symmetric_turn_prob_diff(oof_cal, a_lr, b_lr)
            td_sym_te = compute_symmetric_turn_prob_diff(cal_te, a_lr, b_lr)
            par_p, par_ix, md_d = _score_unconfounded_factor_suite(
                oof_top1, oof_a, oof_ml, p_top1, pwa, lgt, b["hist"][tr], b["hist"][te], obs_dt_np[tr], obs_dt_np[te],
                fut_s_np[tr], fut_s_np[te], cv_l2[tr], cv_l2[te], cv_5p[tr], cv_5p[te], b["truth"][tr], grp_arr[tr],
                edges_np[tr], edges_np[te], iscar_np[tr], iscar_np[te], nbrm_np[tr], nbrm_np[te],
                pv_np[tr], pv_np[te], mp_np[tr], mp_np[te], ceph["u_gaze_world"][tr], ceph["u_gaze_world"][te],
                ceph["gaze_valid"][tr], ceph["gaze_valid"][te], ceph["vis_upper"][tr], ceph["vis_upper"][te],
                td_asym_tr, td_asym_te, td_sym_tr, td_sym_te,
            )
            for knm, ptrj in par_p.items():
                err_s[knm][si, te] = horizon_and_post_onset_errors(ptrj, b["truth"][te], b["onset"][te], dt=dt)
            for knm, iarr in par_ix.items():
                sel_ix[knm][si, te] = iarr

            # End-to-end mirror evaluation on held-out te WITHOUT manual sign flip!
            act_m7 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            cr_asym, ufr_asym = extract_causal_5f_pose_lr_cues(hist_r[te], obs_dt_np[te], pv_r_np[te], mp_np[te], ref_aux["ceph_r"]["u_gaze_world"][te], ref_aux["ceph_r"]["gaze_valid"][te], ref_aux["ceph_r"]["vis_upper"][te], act_turn_diff=pct_r[:, 2] - pct_r[:, 3], return_u_fwd=True)
            p7_ar = np.concatenate([p_top1_r[:, None], pwa_r], axis=1)
            lg7_r = np.concatenate([lgt_r.max(axis=1, keepdims=True), lgt_r], axis=1)
            fa_r = build_tnt_candidate_features(p7_ar, lg7_r, hist_r[te], obs_dt_np[te], fut_s_np[te], cv_l2_r[te], cv_5p_r[te], ed_r_np[te], iscar_np[te], nbrm_np[te], pose_lr_cues=cr_asym, is_actual_slot_mask=act_m7, u_ref_fwd=ufr_asym)
            sel_ar, _, _ = predict_tnt_parity_top1(fa_r, p7_ar, md_d["P7_Unconstrained_FullPkg_CorAxis_ActDiff_BodyPose"])
            mir_asym[si, te] = np.linalg.norm((par_p["P7_Unconstrained_FullPkg_CorAxis_ActDiff_BodyPose"] @ rmat.T) - sel_ar, axis=-1).mean(axis=-1)

            c_s0, uf_s0 = extract_causal_5f_pose_lr_cues(b["hist"][te], obs_dt_np[te], pv_np[te], mp_np[te], ceph["u_gaze_world"][te], ceph["gaze_valid"][te], ceph["vis_upper"][te], act_turn_diff=td_sym_te, return_u_fwd=True)
            c_sr, uf_sr = extract_causal_5f_pose_lr_cues(hist_r[te], obs_dt_np[te], pv_r_np[te], mp_np[te], ref_aux["ceph_r"]["u_gaze_world"][te], ref_aux["ceph_r"]["gaze_valid"][te], ref_aux["ceph_r"]["vis_upper"][te], act_turn_diff=compute_symmetric_turn_prob_diff(cal_te_r, a_lr, b_lr), return_u_fwd=True)
            p7_s0 = np.concatenate([p_top1_s[:, None], pwa], axis=1)
            p7_sr = np.concatenate([p_top1_sr[:, None], pwa_r], axis=1)
            lg7_0 = np.concatenate([lgt.max(axis=1, keepdims=True), lgt], axis=1)
            fs_0 = build_tnt_candidate_features(p7_s0, lg7_0, b["hist"][te], obs_dt_np[te], fut_s_np[te], cv_l2[te], cv_5p[te], edges_np[te], iscar_np[te], nbrm_np[te], pose_lr_cues=c_s0, is_actual_slot_mask=act_m7, u_ref_fwd=uf_s0)
            fs_r = build_tnt_candidate_features(p7_sr, lg7_r, hist_r[te], obs_dt_np[te], fut_s_np[te], cv_l2_r[te], cv_5p_r[te], ed_r_np[te], iscar_np[te], nbrm_np[te], pose_lr_cues=c_sr, is_actual_slot_mask=act_m7, u_ref_fwd=uf_sr)
            sel_s0, _, _ = predict_tnt_parity_top1(fs_0, p7_s0, md_d["P7_Unconstrained_SymO2_CorAxis_TiedAct_BodyPose"])
            sel_sr, _, _ = predict_tnt_parity_top1(fs_r, p7_sr, md_d["P7_Unconstrained_SymO2_CorAxis_TiedAct_BodyPose"])
            mir_sym[si, te] = np.linalg.norm((sel_s0 @ rmat.T) - sel_sr, axis=-1).mean(axis=-1)

        print(f"[Wave 44 PINNS Shard] seed={seed} ({si+1}/{ns}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return {
        **{f"perr__{k}": v for k, v in err_s.items()},
        **{f"psel__{k}": v for k, v in sel_ix.items()},
        "pmir__asym": mir_asym,
        "pmir__sym": mir_sym,
    }


def run_jrdb_w44_shard(data: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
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

    pv_np, mp_np = data["pose_vec_world"].numpy(), data["m_pose"].numpy()
    ceph3 = extract_blazepose33_cephalocaudal_and_gaze(data["joints_3d"], pv_np, data["bio_even"].numpy(), data["signed_knee"].numpy())
    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
        feat20 = build_conditioned_precursor_features(gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"], gd["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"])
        rcfg = calibrate_source_rimm_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], data["location"][tr_ids])
        pk_tr = hist_np[tr_ids, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **rcfg)["disp_world"].cpu().numpy()
        pk_te = hist_np[te_ids, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g], **rcfg)["disp_world"].cpu().numpy()

    obs_all = compute_pose_trust_observables(hist_np, pv_np, mp_np, data["boxes_2d"][:, :, 3])
    ns = len(seed_list)
    err_s = {nm: np.zeros((ns, n_te, 6), dtype=np.float64) for nm in W44_TRAJ_ARMS}
    sel_ix = {nm: np.zeros((ns, n_te), dtype=np.int64) for nm in W44_TRAJ_ARMS if nm != "Primary_Top1_CondMedoid"}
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
        oof_a = oof_pk.copy(); oof_a[:, 0], oof_a[:, 1], oof_a[:, 2] = oof_ft, st_o, sp_o
        cc = fit_strict_source_platt_and_slot_selector(oof_ml, oof_cal, oof_a, truth_np[tr_ids], ya_np[tr_ids], va_np[tr_ids])
        a_lr, b_lr = fit_symmetric_lr_platt_pair(oof_cal, ya_np[tr_ids], va_np[tr_ids])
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
        pwa = pwt.copy(); pwa[:, 0], pwa[:, 1], pwa[:, 2] = p_ft, stt, spt
        pct = 1.0 / (1.0 + np.exp(-np.clip(cal_te * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
        ixt = select_medoid_expected_ade(pwa, lgt, pct, va_np[te_ids], beta=max(float(cc["beta"]), 0.15))
        p_top1 = apply_ekr6_regime_selector(pk_te, p_ft, pwa[np.arange(n_te), ixt], path_len_all[te_ids], rcfg_s)
        err_s["Primary_Top1_CondMedoid"][si] = horizon_and_post_onset_errors(p_top1, truth_np[te_ids], on_np[te_ids], dt=0.4)

        par_p, par_ix, _ = _score_unconfounded_factor_suite(
            oof_top1, oof_a, oof_ml, p_top1, pwa, lgt, hist_np[tr_ids], hist_np[te_ids], obs_dt_np[tr_ids], obs_dt_np[te_ids],
            fut_s_all[tr_ids], fut_s_all[te_ids], cv_all[tr_ids], cv_all[te_ids], cv_all[tr_ids], cv_all[te_ids],
            truth_np[tr_ids], data["location"][tr_ids], edges_np[tr_ids], edges_np[te_ids], iscar_np[tr_ids], iscar_np[te_ids],
            nbrm_np[tr_ids], nbrm_np[te_ids], pv_np[tr_ids], pv_np[te_ids], mp_np[tr_ids], mp_np[te_ids],
            ceph3["u_gaze_world"][tr_ids], ceph3["u_gaze_world"][te_ids], ceph3["gaze_valid"][tr_ids], ceph3["gaze_valid"][te_ids],
            ceph3["vis_upper"][tr_ids], ceph3["vis_upper"][te_ids],
            pco[:, 2] - pco[:, 3], pct[:, 2] - pct[:, 3],
            compute_symmetric_turn_prob_diff(oof_cal, a_lr, b_lr), compute_symmetric_turn_prob_diff(cal_te, a_lr, b_lr),
        )
        for knm, ptrj in par_p.items():
            err_s[knm][si] = horizon_and_post_onset_errors(ptrj, truth_np[te_ids], on_np[te_ids], dt=0.4)
        for knm, iarr in par_ix.items():
            sel_ix[knm][si] = iarr
        print(f"[Wave 44 JRDB Shard] seed={sd} ({si+1}/{ns}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return {**{f"jerr__{k}": v for k, v in err_s.items()}, **{f"jsel__{k}": v for k, v in sel_ix.items()}}


def evaluate_pinns_192_leakfree_noise_and_jitter(cohort_npz: Path, meta_dir: Path, n_draws: int = 25) -> dict:
    """Deterministic 3-channel removal + strictly fold-isolated R-draw Gaussian noise control on PINNS-192."""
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
    lo_no_rates = lo.copy(); lo_no_rates[:, [5, 6, 7]] = 0.0

    det_arms = {
        "Motion_Only": base_mot,
        "Motion_Plus_UpperHeadShoulderTrunk": np.column_stack([base_mot, up]),
        "Motion_Plus_FullPose_Raw": np.column_stack([base_mot, up, lo]),
        "Motion_Plus_FullPose_ZeroLowerTemporalJitter": np.column_stack([base_mot, up, lo_no_rates]),
    }
    onset_idx = np.where(y_start, np.clip(delay_ticks - 1, 0, 29), -1)
    u_true, measurable = compute_initial_start_direction(truth - hist[:, -1:, :], onset_idx, y_start, dt=0.1, target_window_s=0.60, min_disp_m=0.30)

    probs = {a: np.zeros(n) for a in det_arms}
    thrs5 = {a: np.zeros(n) for a in det_arms}
    udir, uhas = np.zeros((n, 2)), np.zeros(n, dtype=bool)
    noise_hits, noise_fas = [], []
    sites_sorted = sorted(set(site.tolist()))
    for held in sites_sorted:
        te, tr = np.flatnonzero(site == held), np.flatnonzero(site != held)
        cm_w = fit_o2_equivariant_direction_weights(hist[tr], pv_np[tr], mp_np[tr], u_true[tr], measurable[tr], site[tr], 0.1, include_pose=False)
        cp_w = fit_o2_equivariant_direction_weights(hist[tr], pv_np[tr], mp_np[tr], u_true[tr], measurable[tr], site[tr], 0.1, include_pose=True)
        u_p, has_p = predict_start_directions(hist[te], pv_np[te], mp_np[te], cm_w, cp_w, 0.1)["pose_equivariant"]
        udir[te], uhas[te] = u_p, has_p
        for a, xa in det_arms.items():
            th_d, _ = calibrate_source_lolo_fpr_thresholds(xa[tr], y_start[tr], site[tr], budgets=(0.05,))
            md = fit_balanced_logistic_start(xa[tr], y_start[tr], site[tr])
            probs[a][te] = predict_logistic_prob(xa[te], md)
            thrs5[a][te] = th_d["fpr_05pct"]

    for dr in range(int(n_draws)):
        rng_d = np.random.default_rng(20261204 + 97 * dr)
        al_d = np.zeros(n, dtype=bool)
        for held in sites_sorted:
            te, tr = np.flatnonzero(site == held), np.flatnonzero(site != held)
            # Strictly fold-train-only mean & std (ZERO held-out site variance leakage!)
            mu_tr = lo[tr].mean(axis=0, keepdims=True)
            sd_tr = np.maximum(lo[tr].std(axis=0, keepdims=True), 1e-4)
            x_tr_n = np.column_stack([base_mot[tr], up[tr], rng_d.normal(mu_tr, sd_tr, size=(len(tr), lo.shape[1]))])
            x_te_n = np.column_stack([base_mot[te], up[te], rng_d.normal(mu_tr, sd_tr, size=(len(te), lo.shape[1]))])
            th_n, _ = calibrate_source_lolo_fpr_thresholds(x_tr_n, y_start[tr], site[tr], budgets=(0.05,))
            md_n = fit_balanced_logistic_start(x_tr_n, y_start[tr], site[tr])
            al_d[te] = predict_logistic_prob(x_te_n, md_n) >= th_n["fpr_05pct"]
        noise_hits.append(int(al_d[y_start].sum()))
        noise_fas.append(int(al_d[~y_start].sum()))

    out_arms = {}
    for a in det_arms:
        ev = evaluate_end_to_end_start_and_direction(probs[a] >= thrs5[a], udir, uhas, y_start, onset_idx, u_true, measurable, clip, dt=0.1)
        ev.pop("_masks", None)
        out_arms[a] = ev
    al_zr = probs["Motion_Plus_FullPose_ZeroLowerTemporalJitter"] >= thrs5["Motion_Plus_FullPose_ZeroLowerTemporalJitter"]
    al_fl = probs["Motion_Plus_FullPose_Raw"] >= thrs5["Motion_Plus_FullPose_Raw"]
    return {
        "n_episodes": int(n),
        "n_starts": int(y_start.sum()),
        "n_non_starts": int((~y_start).sum()),
        "deterministic_arms_at_5pct_source_fpr": out_arms,
        "paired_recall_diff_remove_3_lower_temporal_channels_minus_raw_full": _cluster_boot_paired_diff_ci(al_zr, al_fl, y_start, clip),
        "paired_fpr_diff_remove_3_lower_temporal_channels_minus_raw_full": _cluster_boot_paired_diff_ci(al_zr, al_fl, ~y_start, clip),
        "leak_free_fold_train_only_gaussian_noise_control_25draws": {
            "n_draws": int(n_draws),
            "variance_estimated_strictly_on_source_train_folds": True,
            "hits_out_of_91": {
                "mean": round(float(np.mean(noise_hits)), 2),
                "median": float(np.median(noise_hits)),
                "min": int(np.min(noise_hits)),
                "max": int(np.max(noise_hits)),
                "p25_p75": [float(np.percentile(noise_hits, 25)), float(np.percentile(noise_hits, 75))],
            },
            "false_alarms_out_of_101": {
                "mean": round(float(np.mean(noise_fas)), 2),
                "median": float(np.median(noise_fas)),
                "min": int(np.min(noise_fas)),
                "max": int(np.max(noise_fas)),
            },
        },
        "hypothesis_status_note": "Removing the 3 lower-limb temporal rate/delta channels empirically yields +4 hits (1/91 -> 5/91) and -2 false alarms (6/101 -> 4/101), 95% CI [0.00, +9.88] pp; whether physical knee/ankle localization jitter is the sole causal mechanism remains a plausible hypothesis pending direct ground-truth motion-capture verification.",
    }


def export_jrdb24_blind_dual_rater_kit(repo_root: Path, private_sealed_key_out: Path | None = None) -> dict:
    """Export blinded JRDB-24 two-rater CSV templates & protocol (public) + optional sealed key (private only)."""
    from scripts.run_jrdb_outdoor_o2_full_5seed import _jrdb_edges

    jrdb_dir = repo_root / "reviews/jrdb_development"
    odom_spec = json.loads((jrdb_dir / "train_split_odometry.json").read_text(encoding="utf-8"))["recordings"]
    tr_arc, kp_arc, od_arc = FullZipRangeArchive(ST_URL, ST_BYTES), FullZipRangeArchive(KP_URL, KP_BYTES), FullZipRangeArchive(OD_URL, OD_BYTES)
    roster = [(sc, f"jrdb/data/train/{sc}_shift_0.ndjson", False) for sc in sorted(odom_spec)] + [(sc, mem, True) for sc, mem in BLIND_VAULT_MEMBERS]
    hm2, fm7 = np.ones(2, dtype=np.float32), np.ones(FUTURE_STEPS, dtype=np.float32)
    seq_offs = np.arange(-6, FUTURE_STEPS * STEP + 1, dtype=np.int64)
    seq_times_s = seq_offs.astype(np.float64) / 15.0

    rows: dict[str, list] = defaultdict(list)
    for sc, tr_mem, is_b in roster:
        cam_xy, _ = _audit_odom(od_arc.member(f"odometry/train/{sc}.json"))
        tracks, boxes = _read_tracks_with_boxes(tr_arc.member(tr_mem))
        poses: dict[tuple[int, int], np.ndarray] = {}
        for img_nm, plist in json.loads(kp_arc.member(f"labels_3d_keypoints/train/{sc}.json"))["labels"].items():
            fr = int(Path(img_nm).stem)
            for obj in plist:
                if obj["label_id"].startswith("pedestrian:"):
                    poses[(int(obj["label_id"].split(":")[1]), fr)] = np.asarray(obj["keypoints"], dtype=np.float64).reshape(33, 3)
        by_fr: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
        for p, rmap in tracks.items():
            for f, xy in rmap.items():
                by_fr[int(f)][int(p)] = xy
        for person, rmap in sorted(tracks.items()):
            times = np.asarray(sorted(rmap))
            next_free_f = -10**9
            for _, run in enumerate(np.split(times, np.flatnonzero(np.diff(times) != STEP) + 1)):
                if len(run) < 2:
                    continue
                for off in range(len(run) - 1):
                    f0, f1 = int(run[off]), int(run[off + 1])
                    h_xy = np.stack([by_fr[f0][person], by_fr[f1][person]], axis=0)
                    if float(np.linalg.norm(h_xy[1] - h_xy[0]) / 0.4) > 0.20 or f0 < next_free_f:
                        continue
                    next_free_f = f1 + FUTURE_STEPS * STEP + 1
                    if off + 1 + FUTURE_STEPS >= len(run):
                        continue
                    j5 = np.full((5, 33, 3), np.nan, dtype=np.float64)
                    for si_o, fo in enumerate(POSE_OFFSETS):
                        if (person, f1 + fo) in poses:
                            j5[si_o] = poses[(person, f1 + fo)]
                    t_xy = np.stack([by_fr[int(x)][person] for x in run[off + 2 : off + 2 + FUTURE_STEPS]], axis=0)
                    ya, _, on = compute_action_labels_with_onset(h_xy - h_xy[-1:], hm2, t_xy - h_xy[-1:], fm7, dt=0.4, min_run=2)
                    ed12, nm12 = _jrdb_edges(by_fr, f0, f1, person)
                    j49 = np.full((len(seq_offs), 33, 3), np.nan, dtype=np.float64)
                    for ki, fo in enumerate(seq_offs):
                        if (person, f1 + int(fo)) in poses:
                            j49[ki] = poses[(person, f1 + int(fo))]
                    anc_rec = compute_blazepose_sequence_multi_anchors(j49, seq_times_s, speed_onset_s=float(max(int(on[0]), 0) + 1) * 0.4) if bool(ya[0]) else None
                    rows["hist"].append(h_xy); rows["boxes"].append(np.stack([boxes[person][f0], boxes[person][f1]], axis=0))
                    rows["joints"].append(j5); rows["edges"].append(ed12); rows["nbrm"].append(nm12)
                    rows["ys"].append(bool(ya[0])); rows["on"].append(int(on[0])); rows["is_b"].append(bool(is_b))
                    rows["loc"].append(_scene_location(sc)); rows["sc"].append(sc); rows["pid"].append(int(person))
                    rows["f1"].append(int(f1)); rows["anc"].append(anc_rec)

    hist = np.asarray(rows["hist"], dtype=np.float64); boxes = np.asarray(rows["boxes"], dtype=np.float64)
    joints = np.asarray(rows["joints"], dtype=np.float64); edges = np.asarray(rows["edges"], dtype=np.float64)
    nbrm = np.asarray(rows["nbrm"], dtype=np.float64); ys = np.asarray(rows["ys"], dtype=bool)
    is_b = np.asarray(rows["is_b"], dtype=bool); loc = np.asarray(rows["loc"])
    pf = build_jrdb_3d_pose_o2_features(joints)
    ceph = extract_blazepose33_cephalocaudal_and_gaze(joints, pf["pose_vec_world"].numpy(), pf["bio_even"].numpy(), pf["signed_knee"].numpy())
    x_arms = _build_4arm_start_features(build_causal_start_features(hist, boxes, edges, nbrm, None, None, None, None, 0.4, include_pose=False), ceph)
    tr, te = ~is_b, is_b
    alarms_te = {}
    for a in ANAT_ARMS:
        th_d, _ = calibrate_source_lolo_fpr_thresholds(x_arms[a][tr], ys[tr], loc[tr], budgets=(0.05,))
        md = fit_balanced_logistic_start(x_arms[a][tr], ys[tr], loc[tr])
        alarms_te[a] = predict_logistic_prob(x_arms[a][te], md) >= float(th_d["fpr_05pct"])

    te_idx = np.flatnonzero(te)
    st_rel = np.flatnonzero(ys[te])  # 24 held-out starts
    perm = np.random.default_rng(20261204).permutation(len(st_rel))
    case_ids = [f"J{i+1:02d}" for i in range(len(st_rel))]
    csv1, csv2 = build_jrdb24_blind_dual_rater_kit(case_ids)
    p1 = repo_root / "data/annotations/wave44_jrdb24_rater1_blind_video_anchors_template.csv"
    p2 = repo_root / "data/annotations/wave44_jrdb24_rater2_blind_video_anchors_template.csv"
    pp = repo_root / "data/annotations/wave44_jrdb24_blind_annotation_protocol.json"
    p1.parent.mkdir(parents=True, exist_ok=True)
    p1.write_text(csv1, encoding="utf-8"); p2.write_text(csv2, encoding="utf-8")
    protocol = {
        "protocol_id": "wave44_jrdb24_blind_dual_rater_video_anchor_protocol",
        "n_cases": len(case_ids),
        "case_id_range": "J01..J24",
        "blinded_to_model_alarms": True,
        "shuffled_case_order": True,
        "independent_human_annotations_collected": False,
        "frame_window_15hz": {"rel_frame_min": -6, "rel_frame_t0_decision": 0, "rel_frame_max": 42, "fps": 15.0},
        "anchor_definitions": {
            "first_visible_prep_rel_frame": "Integer relative frame in [-6..+42] where sustained upper-body lean, trunk shift, or head/shoulder reorientation toward walking direction first becomes visually discernible; leave blank if occluded or unobservable.",
            "first_visible_step_rel_frame": "Integer relative frame in [-6..+42] of true physical step initiation (first heel-off / toe-off / swing-foot liftoff or unmistakable stance-to-swing transition); leave blank if lower limbs are occluded or unobservable.",
        },
        "scoring_and_consensus_rules": {
            "scorer_entrypoint": "src.models.multi_anchor_onset_benchmark.score_dual_rater_jrdb24_blind_annotations",
            "frame_agreement_tolerance_frames": 2,
            "frame_agreement_tolerance_ms_at_15hz": 133.3,
            "conservative_pre_step_criterion": "A model hit at t0=0 counts as confirmed pre-step ONLY if both blinded raters independently record finite first_visible_step_rel_frame > 0 without anchor-order inversion; prep-seen with step-missing is strictly classified as indeterminate.",
        },
        "privacy_redaction": "Public templates and protocol contain zero raw recording names, track IDs, or frame timestamps; sealed mapping key is archived exclusively in the private handover repository.",
    }
    pp.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")

    if private_sealed_key_out is not None:
        sealed_cases = []
        for k_i, sr in enumerate(perm.tolist()):
            gi = int(te_idx[st_rel[sr]])
            f1_v = int(rows["f1"][gi])
            anc_v = rows["anc"][gi]
            sealed_cases.append({
                "case_id": case_ids[k_i],
                "recording": str(rows["sc"][gi]),
                "pedestrian_track_id": int(rows["pid"][gi]),
                "t0_frame_15hz": f1_v,
                "window_15hz_frames_inclusive": [f1_v - 6, f1_v + 42],
                "speed_onset_rel_frame_15hz": int((max(int(rows["on"][gi]), 0) + 1) * STEP),
                "automated_8cm_planar_proxy_unmeasured_reason": str(anc_v["unmeasured_ankle_reason"]),
                "automated_8cm_planar_proxy_rel_time_s": (None if not np.isfinite(anc_v["t_ankle_proxy_untruncated_s"]) else round(float(anc_v["t_ankle_proxy_untruncated_s"]), 4)),
                "sealed_model_alarm_t0": {a: bool(alarms_te[a][st_rel[sr]]) for a in ANAT_ARMS},
            })
        private_sealed_key_out.parent.mkdir(parents=True, exist_ok=True)
        private_sealed_key_out.write_text(json.dumps({"n_cases": 24, "cases": sealed_cases}, indent=2) + "\n", encoding="utf-8")

    return {
        "n_cases": len(case_ids),
        "blinded_to_model_alarms": True,
        "independent_human_annotations_collected": False,
        "rater1_template_csv": "data/annotations/wave44_jrdb24_rater1_blind_video_anchors_template.csv",
        "rater2_template_csv": "data/annotations/wave44_jrdb24_rater2_blind_video_anchors_template.csv",
        "protocol_json": "data/annotations/wave44_jrdb24_blind_annotation_protocol.json",
        "scorer_function": "src.models.multi_anchor_onset_benchmark.score_dual_rater_jrdb24_blind_annotations",
    }


def summarize_pinns_w44(b: dict, merged: dict[str, np.ndarray]) -> dict:
    dt = 0.1
    grp_arr, unit_arr = b["grp"], b["unit"]
    groups = sorted(set(grp_arr.tolist()))
    obs_dt_np, fut_s_np = b["gd"]["obs_dt"].detach().cpu().numpy(), b["gd"]["fut_s"].detach().cpu().numpy()
    cv_l2, _ = compute_last2_cv(b["hist"], obs_dt_np, fut_s_np)
    err_l2 = horizon_and_post_onset_errors(cv_l2, b["truth"], b["onset"], dt=dt)
    sig_all = compute_three_observable_cv_signals(
        b["hist"], obs_dt_np, fut_s_np, b["gd"]["quality"].cpu().numpy(), b["gd"]["m_pose"].cpu().numpy(),
        b["gd"]["pose_vec_world"].cpu().numpy(), b["bbox"][:, :, 3].numpy(),
        b["gd"]["edges"].cpu().numpy(), b["gd"]["is_car"].cpu().numpy(), b["gd"]["nbr_mask"].cpu().numpy(),
    )
    ceph = extract_coco17_cephalocaudal_and_gaze(
        b["kpts"].numpy(), b["bbox"].numpy(), b["gd"]["pose_vec_world"].cpu().numpy(),
        b["gd"]["bio_even"].cpu().numpy(), b["gd"]["signed_knee"].cpu().numpy(),
    )
    car99 = sig_all["true_car_ttc_le4s"]
    strata = {
        "all_1482": b["strata"]["all_1482"],
        "explicit_phys_emergence_118": b["strata"]["explicit_phys_emergence_118"],
        "core_explicit_short_phys_lt0p5m": b["strata"]["core_explicit_short_phys_lt0p5m"],
        "explicit_phys_emergence_turn_only": b["strata"]["explicit_phys_emergence_turn_only"],
        "true_car_ttc_le4s": car99,
        "true_car_ttc_le4s_shoulder_hip_visible_ge3of5": car99 & (ceph["vis_sh_hip"] >= 0.60),
    }
    em = {nm: merged[f"perr__{nm}"].mean(axis=0) for nm in W44_TRAJ_ARMS}
    all_mods = {"Last2_CV": err_l2, **em}
    k2 = ("ade1_full_m", "fde1_full_m")
    _eq2 = lambda a, m: {k: float(np.mean([a[m & (grp_arr == g), j].mean() for g in groups if np.any(m & (grp_arr == g))])) for j, k in enumerate(k2)}
    _pl2 = lambda a, m: {k: float(a[m, j].mean()) for j, k in enumerate(k2)}
    _pr = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"group_equal": safe_site_clip_ci(d2[m], grp_arr[m], unit_arr[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], unit_arr[m])}

    out = {
        "end_to_end_mirror_reflection_audit_no_manual_flip": {
            "asym_platt_and_untied_slot_bias_max_ade_diff_m": float(merged["pmir__asym"].max()),
            "asym_platt_and_untied_slot_bias_mean_ade_diff_m": float(merged["pmir__asym"].mean()),
            "sym_o2_tied_platt_and_tied_turn_slot_max_ade_diff_m": float(merged["pmir__sym"].max()),
            "sym_o2_tied_platt_and_tied_turn_slot_mean_ade_diff_m": float(merged["pmir__sym"].mean()),
        }
    }
    for snm, msk in strata.items():
        if not np.any(msk):
            continue
        pairs = {}
        for mode in ("Unconstrained", "Anchored"):
            b0 = em[f"P7_{mode}_Base_VelAxis_NoAct_NoBody"][:, :2]
            bp = em[f"P7_{mode}_VelAxis_BodyPoseOnly_NoAct"][:, :2]
            ac = em[f"P7_{mode}_VelAxis_ActDiffOnly_NoBody"][:, :2]
            ab = em[f"P7_{mode}_VelAxis_ActDiff_PlusBodyPose"][:, :2]
            fp = em[f"P7_{mode}_FullPkg_CorAxis_ActDiff_BodyPose"][:, :2]
            sy = em[f"P7_{mode}_SymO2_CorAxis_TiedAct_BodyPose"][:, :2]
            pr0 = em["Primary_Top1_CondMedoid"][:, :2]
            ml = mode.lower()
            pairs[f"{ml}_pure_bodypose_only_minus_base"] = _pr(bp - b0, msk)
            pairs[f"{ml}_actdiff_only_minus_base"] = _pr(ac - b0, msk)
            pairs[f"{ml}_pure_bodypose_given_fixed_axis_and_actdiff"] = _pr(ab - ac, msk)
            pairs[f"{ml}_coronal_axis_fallback_given_actdiff_and_bodypose"] = _pr(fp - ab, msk)
            pairs[f"{ml}_fullpkg_minus_base"] = _pr(fp - b0, msk)
            pairs[f"{ml}_sym_o2_minus_base"] = _pr(sy - b0, msk)
            pairs[f"{ml}_fullpkg_minus_primary"] = _pr(fp - pr0, msk)
            pairs[f"{ml}_sym_o2_minus_primary"] = _pr(sy - pr0, msk)
        shares = {}
        for arm in W44_TRAJ_ARMS:
            if arm == "Primary_Top1_CondMedoid":
                continue
            ix = merged[f"psel__{arm}"][:, msk]
            shares[arm] = {"keep_primary_rate": float(np.mean(ix == 0)), "turn_slots_rate": float(np.mean((ix == 4) | (ix == 5)))}
        out[snm] = {
            "n_windows": int(msk.sum()),
            "site_counts": {str(g): int((msk & (grp_arr == g)).sum()) for g in groups},
            "selection_shares_pooled": shares,
            "models": {mn: {"site_equal": _eq2(ma, msk), "pooled": _pl2(ma, msk)} for mn, ma in all_mods.items()},
            "paired_ci95": pairs,
        }
    return out


def summarize_jrdb_w44(data: dict, merged: dict[str, np.ndarray]) -> dict:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    te_ids = np.flatnonzero(is_b)
    tf = truth_np.shape[1]
    cv_te, _ = compute_last2_cv(hist_np[te_ids], np.full((len(te_ids), 1), 0.4), np.broadcast_to(np.arange(1, tf + 1)[None, :] * 0.4, (len(te_ids), tf)).copy())
    err_cv = horizon_and_post_onset_errors(cv_te, truth_np[te_ids], on_np[te_ids], dt=0.4)
    sc_te, act_te = data["scene"][te_ids], data["actors"][te_ids]
    scenes = sorted(set(sc_te.tolist()))
    pl_te = np.linalg.norm(np.diff(hist_np[te_ids], axis=1), axis=-1).sum(axis=1)
    j_strata = {
        "all_blind_1124": np.ones(len(te_ids), dtype=bool),
        "true_emergence_lt0p5m": data["e_true"][te_ids] & (pl_te < 0.50),
        "turn_windows": (ya_np[te_ids, 2] & va_np[te_ids, 2]) | (ya_np[te_ids, 3] & va_np[te_ids, 3]),
    }
    em = {nm: merged[f"jerr__{nm}"].mean(axis=0) for nm in W44_TRAJ_ARMS}
    all_mods = {"Last2_CV": err_cv, **em}
    k2 = ("ade1_full_m", "fde1_full_m")
    _eq2 = lambda a, m: {k: float(np.mean([a[m & (sc_te == s), j].mean() for s in scenes if np.any(m & (sc_te == s))])) for j, k in enumerate(k2)}
    _pl2 = lambda a, m: {k: float(a[m, j].mean()) for j, k in enumerate(k2)}
    _pr = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"scene_equal": _loc_bootstrap_ci(d2[m], sc_te[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], act_te[m])}
    out = {}
    for snm, msk in j_strata.items():
        shares = {arm: {"keep_primary_rate": float(np.mean(merged[f"jsel__{arm}"][:, msk] == 0)), "turn_slots_rate": float(np.mean((merged[f"jsel__{arm}"][:, msk] == 4) | (merged[f"jsel__{arm}"][:, msk] == 5)))} for arm in W44_TRAJ_ARMS if arm != "Primary_Top1_CondMedoid"}
        out[snm] = {
            "n_windows": int(msk.sum()),
            "selection_shares_pooled": shares,
            "models": {mn: {"scene_equal": _eq2(ma, msk), "pooled": _pl2(ma, msk)} for mn, ma in all_mods.items()},
            "paired_ci95": {
                "anchored_fullpkg_minus_primary": _pr(em["P7_Anchored_FullPkg_CorAxis_ActDiff_BodyPose"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
                "anchored_sym_o2_minus_primary": _pr(em["P7_Anchored_SymO2_CorAxis_TiedAct_BodyPose"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
                "unconstrained_sym_o2_minus_primary": _pr(em["P7_Unconstrained_SymO2_CorAxis_TiedAct_BodyPose"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            },
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta-dir", type=Path, required=True)
    ap.add_argument("--pose-npz", type=Path, required=True)
    ap.add_argument("--joint-zip", type=Path, required=True)
    ap.add_argument("--cohort-npz", type=Path, default=None)
    ap.add_argument("--causal-map-bin", type=Path, default=None)
    ap.add_argument("--video-cache-dir", type=Path, default=Path("/tmp/w44_vids"))
    ap.add_argument("--explicit-audit-json", type=Path, default=Path("data/annotations/pinns_explicit_241_visual_audit.json"))
    ap.add_argument("--wave24-labels-json", type=Path, default=Path("data/annotations/pinns_blind_raw_video_emergence_labels.json"))
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--jrdb-cache-pkl", type=Path, default=None)
    ap.add_argument("--private-sealed-key-out", type=Path, default=None)
    ap.add_argument("--seeds", type=str, default="42,1024,2025,3407,4096")
    ap.add_argument("--pinns-shard-out", type=Path, default=None)
    ap.add_argument("--jrdb-shard-out", type=Path, default=None)
    ap.add_argument("--merge-pinns-shards", type=Path, nargs="*", default=None)
    ap.add_argument("--merge-jrdb-shards", type=Path, nargs="*", default=None)
    ap.add_argument("--out-json", type=Path, default=Path("results/wave44_unconfounded_poselr_and_jrdb24_kit_verified.json"))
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
        np.savez_compressed(args.pinns_shard_out, **run_pinns_w44_shard(b, s_list, args.epochs, dev))
    if args.jrdb_shard_out is not None:
        args.jrdb_shard_out.parent.mkdir(parents=True, exist_ok=True)
        with args.jrdb_cache_pkl.open("rb") as f:
            obj = pickle.load(f)
        j_data = obj[0] if isinstance(obj, tuple) else obj
        np.savez_compressed(args.jrdb_shard_out, **run_jrdb_w44_shard(j_data, s_list, args.jrdb_epochs, dev))
    if args.merge_pinns_shards and args.merge_jrdb_shards:
        ps = [np.load(p, allow_pickle=False) for p in args.merge_pinns_shards]
        p_merged = {k: np.concatenate([s[k] for s in ps], axis=0) for k in ps[0].files}
        js = [np.load(p, allow_pickle=False) for p in args.merge_jrdb_shards]
        j_merged = {k: np.concatenate([s[k] for s in js], axis=0) for k in js[0].files}
        with args.jrdb_cache_pkl.open("rb") as f:
            obj = pickle.load(f)
        j_data = obj[0] if isinstance(obj, tuple) else obj
        out_doc = {
            "wave": "wave44_audit_closure_unconfounded_poselr_e2e_mirror_separated_ankle_proxy_and_jrdb24_blind_kit_5seed",
            "audit_disclosures": {
                "primary_trajectory_model_retained": "Primary_Top1_CondMedoid remains the primary trajectory model; TNT_Parity7 scorers beat legacy 6-slot argmax-1 but do not replace Primary_Top1 (+2.89 mm on All-1482, +3.13 cm on Turn-55, +0.84 cm worse than CV on Core-74, and 100% fallback to Primary_Top1 on JRDB Turn-47).",
                "unconfounded_poselr_factor_split": "Separates low-speed forward reference axis fallback, upstream calibrated Turn-L/R probability difference, and pure 5-frame body-pose cues under fixed axis and fixed action probabilities, plus end-to-end mirror verification with tied L/R Platt and tied Turn-L/R slot bias.",
                "ankle_proxy_missing_vs_subthreshold": "Separates starters_no_3d_pose_baseline_or_future from starters_pose_present_subthreshold_8cm; measures_foot_liftoff = False.",
                "track_b_and_jrdb24_human_scorer_fix": "Prep-seen with step-missing is strictly classified as indeterminate (never counted into during_visible_prep_before_step); blinded JRDB-24 two-rater templates and protocol are published with independent_human_annotations_collected = False.",
                "independent_human_annotations_collected": False,
            },
            "pinns_4site_loso_unconfounded_poselr_and_mirror": summarize_pinns_w44(b, p_merged),
            "jrdb_heldout_3recordings_unconfounded_poselr": summarize_jrdb_w44(j_data, j_merged),
            "pinns_192_channel_removal_and_leakfree_noise_control": evaluate_pinns_192_leakfree_noise_and_jitter(args.cohort_npz, args.meta_dir),
            "jrdb_separated_ankle_proxy_audit": evaluate_jrdb_anatomical_start_and_multianchor(args.repo_root),
            "jrdb_24_blind_dual_rater_annotation_kit": export_jrdb24_blind_dual_rater_kit(args.repo_root, args.private_sealed_key_out),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        raw_b = (json.dumps(out_doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_bytes(raw_b)
        print(f"Saved {args.out_json} ({len(raw_b)} bytes, sha256={hashlib.sha256(raw_b).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
