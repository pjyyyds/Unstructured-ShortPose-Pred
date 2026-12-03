"""Wave 42A/B/D: TNT 6-Candidate Decomposition & Lightweight Scorer, Kalantarov Body-Part
Trajectory Ablation by Visibility, and Kooij Car-Conflict + Head/Shoulder Gaze Ablation (5 Seeds).

Evaluates on the exact frozen Wave 40 primary model version (RIMM_SCPA_Top1_CondMedoid):
  1. TNT-inspired 3-tier candidate error decomposition (Actual vs. {Actual U 6 Slots} vs. {+CV})
     on inner OOF development folds and outer held-out folds, plus an inner-OOF lightweight
     candidate scorer evaluated strictly by the single trajectory it selects on unseen sites/scenes.
  2. Kalantarov et al. (2018) cephalocaudal body-part trajectory ablation (NoPose, Upper-Body
     Head/Shoulders/Trunk, Lower-Limb Knees/Ankles, Full Pose) under both same-weight masking
     and matched-seed training, stratified by joint visibility.
  3. Kooij et al. (IJCV 2019) nested interaction ablation (Motion-Only, Motion+Vehicle,
     Motion+Vehicle+Visible Head/Shoulder-to-Car Orientation, Full Model) on the 99 strict
     true_car_ttc_le4s windows and global PINNS cohorts.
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
from scripts.run_wave36_jrdb_untouched_blind_holdout import load_jrdb_train10_and_blind3
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm, _fwd_rimm_nopose, _sub_obs, fit_rimm_scpa_swa_fold
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40
from src.models.apa_precursor_leadtime import build_delayed_onset_start_stop_candidates
from src.models.cephalocaudal_and_car_gaze import (
    O2KooijCarGazeRIMMNet,
    classify_visibility_strata,
    extract_coco17_cephalocaudal_and_gaze,
    mask_anatomical_pose_tensors,
)
from src.models.cond_precursor_ranker import build_conditioned_precursor_features, select_medoid_expected_ade
from src.models.cv_fallback_selector import (
    compute_five_point_ols_cv,
    compute_last2_cv,
    compute_three_observable_cv_signals,
)
from src.models.emergence_kalman_residual_6slot import apply_ekr6_regime_selector, compute_split_anatomical_covisibility
from src.models.emergence_maneuver_6slot import fit_strict_source_platt_and_slot_selector, horizon_and_post_onset_errors
from src.models.empirical_bayes_residual_gate import (
    apply_eb_residual_shrinkage,
    compute_roughness_dual_cv_anchor,
    compute_slot_consensus_invariants,
    fit_oof_eb_residual_shrinkage,
)
from src.models.passivity_ray_pcr6 import fit_site_balanced_pcr6_oof_selector
from src.models.pose_trust_gate import apply_foot_turn_pose_trust, compute_pose_trust_observables, fit_source_pose_trust_rules
from src.models.rimm_ah_scpa import (
    O2RIMMAdaptiveHorizonSCPA6SlotNet,
    calibrate_source_rimm_params,
    compute_von_neumann_rimm_anchor,
    rimm_ah_scpa_loss,
)
from src.models.tnt_candidate_scorer import (
    build_tnt_candidate_features,
    decompose_candidate_oracle_headroom,
    fit_oof_tnt_lightweight_scorer,
    predict_tnt_scorer_top1,
)


PINNS_W42_ARMS = (
    "Primary_FootTurn_Slot0",
    "Primary_Top1_CondMedoid",
    "EB_DualCV_SameBackbone_Top1",
    "TNT_Scorer_6Slots_Argmax1",
    "TNT_Scorer_6SlotsPlusCV_Argmax1",
    "SameWeight_PoseOff_Top1",
    "SameWeight_UpperHeadShoulder_Top1",
    "SameWeight_LowerKneeAnkle_Top1",
    "SameWeight_PoseOff_Slot0",
    "SameWeight_UpperHeadShoulder_Slot0",
    "SameWeight_LowerKneeAnkle_Slot0",
    "SameWeight_FullPose_Slot0",
    "Train_UpperHeadShoulder_Slot0",
    "Train_LowerKneeAnkle_Slot0",
    "Kooij_1_MotionOnly_Slot0",
    "Kooij_2_MotionPlusVehicle_Slot0",
    "Kooij_3_MotionPlusVehiclePlusHeadCarGaze_Slot0",
)

JRDB_W42_ARMS = (
    "Primary_FootTurn_Slot0",
    "Primary_Top1_CondMedoid",
    "EB_DualCV_SameBackbone_Top1",
    "TNT_Scorer_6Slots_Argmax1",
    "TNT_Scorer_6SlotsPlusCV_Argmax1",
    "SameWeight_PoseOff_Top1",
    "SameWeight_UpperHeadShoulder_Top1",
    "SameWeight_LowerKneeAnkle_Top1",
    "SameWeight_PoseOff_Slot0",
    "SameWeight_UpperHeadShoulder_Slot0",
    "SameWeight_LowerKneeAnkle_Slot0",
    "SameWeight_FullPose_Slot0",
    "Train_NoPose_Slot0",
    "Train_UpperHeadShoulder_Slot0",
    "Train_LowerKneeAnkle_Slot0",
)


def _balanced_weights_and_posw(
    grp_arr: np.ndarray, gd: dict[str, torch.Tensor], tr_ids: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    g_tr = grp_arr[tr_ids]
    u_g = sorted(set(g_tr.tolist()))
    w_np = np.zeros(len(tr_ids), dtype=np.float64)
    for g in u_g:
        m = g_tr == g
        w_np[m] = len(tr_ids) / (len(u_g) * max(int(m.sum()), 1))
    w_all = torch.zeros(gd["history"].size(0), dtype=torch.float64, device=device)
    tr_t = torch.from_numpy(tr_ids).to(device)
    w_all[tr_t] = torch.from_numpy(w_np).to(device)
    ya_tr, va_tr = gd["y_act"][tr_t], gd["valid_act"][tr_t]
    pw = ((va_tr.float().sum(0) - ya_tr.float().sum(0)) / ya_tr.float().sum(0).clamp_min(1.0)).clamp(1.0, 14.0)
    return w_all, pw


def _fit_matched_rimm_variant(
    seed: int,
    use_pose: bool,
    use_interaction: bool,
    use_usable_shutoff: bool,
    rimm_cfg: dict[str, float],
    grp_arr: np.ndarray,
    gd: dict[str, torch.Tensor],
    split_covis: dict[str, torch.Tensor] | None,
    jac_t: torch.Tensor | None,
    tr_ids: np.ndarray,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> O2RIMMAdaptiveHorizonSCPA6SlotNet:
    torch.manual_seed(seed + 582)
    model = O2RIMMAdaptiveHorizonSCPA6SlotNet(
        use_pose=use_pose,
        use_interaction=use_interaction,
        use_ray_aniso_gain=(jac_t is not None),
        use_aid_pose=True,
        use_usable_shutoff=use_usable_shutoff,
        rimm_cfg=rimm_cfg,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.12)
    w_all, pw = _balanced_weights_and_posw(grp_arr, gd, tr_ids, device)
    rng = np.random.default_rng(seed + 127)
    swa_start = max(epochs - max(4, epochs // 4), 0)
    swa_sum: dict[str, torch.Tensor] | None = None
    swa_n = 0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr_ids)
        for s in range(0, len(perm), batch_size):
            b_t = torch.from_numpy(perm[s : s + batch_size]).to(device)
            opt.zero_grad(set_to_none=True)
            out = _fwd_rimm(model, gd, split_covis, jac_t, b_t)
            loss = rimm_ah_scpa_loss(out, gd["truth"][b_t], gd["history"][b_t], w_all[b_t], gd["y_act"][b_t], gd["valid_act"][b_t], pw)
            if loss is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sch.step()
        if ep >= swa_start:
            sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            swa_sum = sd if swa_sum is None else {k: swa_sum[k] + sd[k] for k in sd}
            swa_n += 1
    if swa_sum is not None and swa_n > 0:
        model.load_state_dict({k: swa_sum[k] / float(swa_n) for k in swa_sum})
    model.eval()
    return model


def _fwd_kooij(
    model: O2KooijCarGazeRIMMNet,
    gd: dict[str, torch.Tensor],
    ug_t: torch.Tensor,
    gv_t: torch.Tensor,
    vu_t: torch.Tensor,
    jac_t: torch.Tensor | None,
    idx_t: torch.Tensor,
) -> dict[str, torch.Tensor]:
    return model(
        history=gd["history"][idx_t],
        u_gaze_world=ug_t[idx_t],
        gaze_valid=gv_t[idx_t],
        vis_upper=vu_t[idx_t],
        jac_uv_world=jac_t[idx_t] if jac_t is not None else None,
        edges=gd["edges"][idx_t],
        is_car=gd["is_car"][idx_t],
        nbr_mask=gd["nbr_mask"][idx_t],
        obs_dt=gd["obs_dt"][idx_t],
        fut_times_s=gd["fut_s"][idx_t],
    )


def _fit_kooij_gaze_fold(
    seed: int,
    rimm_cfg: dict[str, float],
    grp_arr: np.ndarray,
    gd: dict[str, torch.Tensor],
    ug_t: torch.Tensor,
    gv_t: torch.Tensor,
    vu_t: torch.Tensor,
    jac_t: torch.Tensor | None,
    tr_ids: np.ndarray,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> O2KooijCarGazeRIMMNet:
    torch.manual_seed(seed + 582)
    model = O2KooijCarGazeRIMMNet(rimm_cfg=rimm_cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.12)
    w_all, pw = _balanced_weights_and_posw(grp_arr, gd, tr_ids, device)
    rng = np.random.default_rng(seed + 127)
    swa_start = max(epochs - max(4, epochs // 4), 0)
    swa_sum: dict[str, torch.Tensor] | None = None
    swa_n = 0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr_ids)
        for s in range(0, len(perm), batch_size):
            b_t = torch.from_numpy(perm[s : s + batch_size]).to(device)
            opt.zero_grad(set_to_none=True)
            out = _fwd_kooij(model, gd, ug_t, gv_t, vu_t, jac_t, b_t)
            loss = rimm_ah_scpa_loss(out, gd["truth"][b_t], gd["history"][b_t], w_all[b_t], gd["y_act"][b_t], gd["valid_act"][b_t], pw)
            if loss is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sch.step()
        if ep >= swa_start:
            sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            swa_sum = sd if swa_sum is None else {k: swa_sum[k] + sd[k] for k in sd}
            swa_n += 1
    if swa_sum is not None and swa_n > 0:
        model.load_state_dict({k: swa_sum[k] / float(swa_n) for k in swa_sum})
    model.eval()
    return model


def _eval_masked_top1(
    ot_m: dict[str, torch.Tensor],
    feat20_m: torch.Tensor,
    chf: torch.nn.Module,
    te_g: torch.Tensor,
    p_same_np: np.ndarray,
    obs_te: dict[str, np.ndarray],
    pt_rule: dict,
    hist_te: np.ndarray,
    cor_te: np.ndarray,
    med_st: float,
    fut_s_te: np.ndarray,
    dt_obs: float,
    cc: dict,
    va_te: np.ndarray,
    pk_te: np.ndarray,
    path_len_te: np.ndarray,
    rcfg_s: dict,
) -> tuple[np.ndarray, np.ndarray]:
    with torch.inference_mode():
        pwt_m = ot_m["paths"].cpu().numpy()
        lgt_m = ot_m["logits"].cpu().numpy()
        cal_m = chf(feat20_m[te_g], ot_m["act_logits"]).cpu().numpy()
    p_ft_m, _ = apply_foot_turn_pose_trust(p_same_np, pwt_m[:, 0], obs_te, pt_rule)
    st_m, sp_m = build_delayed_onset_start_stop_candidates(hist_te, cor_te, np.full(len(hist_te), med_st), fut_s_te, dt_obs=dt_obs)
    pwa_m = pwt_m.copy()
    pwa_m[:, 0], pwa_m[:, 1], pwa_m[:, 2] = p_ft_m, st_m, sp_m
    pct_m = 1.0 / (1.0 + np.exp(-np.clip(cal_m * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
    ix_m = select_medoid_expected_ade(pwa_m, lgt_m, pct_m, va_te, beta=max(float(cc["beta"]), 0.15))
    top1_m = apply_ekr6_regime_selector(pk_te, p_ft_m, pwa_m[np.arange(len(hist_te)), ix_m], path_len_te, rcfg_s)
    return p_ft_m, top1_m


def run_pinns_w42_shard(b: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
    dt, n, tf = 0.1, len(b["hist"]), b["truth"].shape[1]
    gd, grp_arr, jac_g = b["gd"], b["grp"], b["jac"]
    groups = sorted(set(grp_arr.tolist()))
    obs_dt_np = gd["obs_dt"].detach().cpu().numpy()
    fut_s_np = gd["fut_s"].detach().cpu().numpy()
    cor_xy = gd["pose_vec_world"][:, -1, 0].detach().cpu().numpy()
    path_len_all = np.linalg.norm(np.diff(b["hist"], axis=1), axis=-1).sum(axis=1)
    cv_l2, _ = compute_last2_cv(b["hist"], obs_dt_np, fut_s_np)
    cv_5p, _ = compute_five_point_ols_cv(b["hist"], obs_dt_np, fut_s_np)
    obs_all = compute_pose_trust_observables(
        b["hist"], gd["pose_vec_world"].cpu().numpy(), gd["m_pose"].cpu().numpy(), b["bbox"][:, :, 3].numpy()
    )
    sig_all = compute_three_observable_cv_signals(
        b["hist"], obs_dt_np, fut_s_np,
        gd["quality"].cpu().numpy(), gd["m_pose"].cpu().numpy(),
        gd["pose_vec_world"].cpu().numpy(), b["bbox"][:, :, 3].numpy(),
        gd["edges"].cpu().numpy(), gd["is_car"].cpu().numpy(), gd["nbr_mask"].cpu().numpy(),
    )
    ceph = extract_coco17_cephalocaudal_and_gaze(
        b["kpts"].numpy(), b["bbox"].numpy(),
        gd["pose_vec_world"].cpu().numpy(), gd["bio_even"].cpu().numpy(), gd["signed_knee"].cpu().numpy(),
    )
    ug_t = torch.from_numpy(ceph["u_gaze_world"]).to(device)
    gv_t = torch.from_numpy(ceph["gaze_valid"]).to(device)
    vu_t = torch.from_numpy(ceph["vis_upper"]).to(device)
    edges_np = gd["edges"].cpu().numpy()
    iscar_np = gd["is_car"].cpu().numpy()
    nbrm_np = gd["nbr_mask"].cpu().numpy()

    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(
            b["kpts"].to(device), b["bbox"].to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"]
        )
        gd_np, sc_np = mask_anatomical_pose_tensors(gd, sc, "none")
        gd_up, sc_up = mask_anatomical_pose_tensors(gd, sc, "upper")
        gd_lo, sc_lo = mask_anatomical_pose_tensors(gd, sc, "lower")
        feat20 = build_conditioned_precursor_features(
            gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"],
            gd["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"],
        )
        feat20_np = build_conditioned_precursor_features(
            gd["history"], gd_np["bio_even"], gd_np["pose_vec_world"], gd_np["signed_knee"], gd["quality"],
            gd_np["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"],
        )
        feat20_up = build_conditioned_precursor_features(
            gd["history"], gd_up["bio_even"], gd_up["pose_vec_world"], gd_up["signed_knee"], gd["quality"],
            gd_up["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"],
        )
        feat20_lo = build_conditioned_precursor_features(
            gd["history"], gd_lo["bio_even"], gd_lo["pose_vec_world"], gd_lo["signed_knee"], gd["quality"],
            gd_lo["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"],
        )

    ns = len(seed_list)
    err_s = {nm: np.zeros((ns, n, 6), dtype=np.float64) for nm in PINNS_W42_ARMS}
    # Oracle diagnostic arrays: (ns, n, 2) for [ADE, FDE] + best candidate index
    orc_keys = (
        "orc_raw6", "orc_raw6_cv2", "orc_adp6", "orc_adp6_cv2", "orc_adp6_cv25",
        "dev_oof_act", "dev_oof_adp6", "dev_oof_adp6_cv2",
    )
    orc_s = {k: np.zeros((ns, n, 2), dtype=np.float64) for k in orc_keys}
    orc_best_adp6_cv2 = np.zeros((ns, n), dtype=np.int64)
    tnt_sel7_idx = np.zeros((ns, n), dtype=np.int64)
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
                ot_np = _fwd_rimm(m_po, gd_np, sc_np, jac_g, te_g)
                ot_up = _fwd_rimm(m_po, gd_up, sc_up, jac_g, te_g)
                ot_lo = _fwd_rimm(m_po, gd_lo, sc_lo, jac_g, te_g)
                pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
                pwt_np, lgt_np = ot_np["paths"].cpu().numpy(), ot_np["logits"].cpu().numpy()
                p_same_np = pwt_np[:, 0]
            err_s["SameWeight_PoseOff_Slot0"][si, te] = horizon_and_post_onset_errors(p_same_np, b["truth"][te], b["onset"][te], dt=dt)
            err_s["SameWeight_UpperHeadShoulder_Slot0"][si, te] = horizon_and_post_onset_errors(ot_up["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)
            err_s["SameWeight_LowerKneeAnkle_Slot0"][si, te] = horizon_and_post_onset_errors(ot_lo["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)
            err_s["SameWeight_FullPose_Slot0"][si, te] = horizon_and_post_onset_errors(pwt[:, 0], b["truth"][te], b["onset"][te], dt=dt)

            # Exact Wave 40 inner OOF (seed + 19) -> bit-identical Primary_Top1_CondMedoid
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
            err_s["Primary_FootTurn_Slot0"][si, te] = horizon_and_post_onset_errors(p_ft, b["truth"][te], b["onset"][te], dt=dt)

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
                cal_te_np = chf(feat20_np[te_g], ot_np["act_logits"]).cpu().numpy()

            stt, spt = build_delayed_onset_start_stop_candidates(b["hist"][te], cor_xy[te], np.full(len(te), med_st), fut_s_np[te], dt_obs=dt)
            pwa = pwt.copy()
            pwa[:, 0], pwa[:, 1], pwa[:, 2] = p_ft, stt, spt
            pct = 1.0 / (1.0 + np.exp(-np.clip(cal_te * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
            ixt = select_medoid_expected_ade(pwa, lgt, pct, b["va"][te], beta=max(float(cc["beta"]), 0.15))
            p_top1 = apply_ekr6_regime_selector(pk_te, p_ft, pwa[np.arange(len(te)), ixt], path_len_all[te], rcfg_s)
            err_s["Primary_Top1_CondMedoid"][si, te] = horizon_and_post_onset_errors(p_top1, b["truth"][te], b["onset"][te], dt=dt)

            # Same-weight anatomical Top-1 masking (PoseOff, Upper, Lower)
            _, p_top1_np = _eval_masked_top1(
                ot_np, feat20_np, chf, te_g, p_same_np, _sub_obs(obs_all, te), pt_rules["foot_turn_pose"],
                b["hist"][te], np.zeros_like(cor_xy[te]), med_st, fut_s_np[te], dt, cc, b["va"][te], pk_te, path_len_all[te], rcfg_s,
            )
            _, p_top1_up = _eval_masked_top1(
                ot_up, feat20_up, chf, te_g, p_same_np, _sub_obs(obs_all, te), pt_rules["foot_turn_pose"],
                b["hist"][te], cor_xy[te], med_st, fut_s_np[te], dt, cc, b["va"][te], pk_te, path_len_all[te], rcfg_s,
            )
            _, p_top1_lo = _eval_masked_top1(
                ot_lo, feat20_lo, chf, te_g, p_same_np, _sub_obs(obs_all, te), pt_rules["foot_turn_pose"],
                b["hist"][te], np.zeros_like(cor_xy[te]), med_st, fut_s_np[te], dt, cc, b["va"][te], pk_te, path_len_all[te], rcfg_s,
            )
            err_s["SameWeight_PoseOff_Top1"][si, te] = horizon_and_post_onset_errors(p_top1_np, b["truth"][te], b["onset"][te], dt=dt)
            err_s["SameWeight_UpperHeadShoulder_Top1"][si, te] = horizon_and_post_onset_errors(p_top1_up, b["truth"][te], b["onset"][te], dt=dt)
            err_s["SameWeight_LowerKneeAnkle_Top1"][si, te] = horizon_and_post_onset_errors(p_top1_lo, b["truth"][te], b["onset"][te], dt=dt)

            # Same-backbone EB_DualCV_Top1
            sig_tr = {k: v[tr] for k, v in sig_all.items()}
            sig_te = {k: v[te] for k, v in sig_all.items()}
            eb_dual = fit_oof_eb_residual_shrinkage(oof_top1, b["hist"][tr], obs_dt_np[tr], fut_s_np[tr], b["truth"][tr], sig_tr, grp_arr[tr], paths_k=oof_a, logits=oof_ml)
            anc_d_te, _ = compute_roughness_dual_cv_anchor(b["hist"][te], obs_dt_np[te], fut_s_np[te], eta_max_5pt=eb_dual["eta_max_5pt"])
            cons_d_te = compute_slot_consensus_invariants(p_top1, anc_d_te, fut_s_np[te], paths_k=pwa, logits=lgt)
            p_eb_dual, _ = apply_eb_residual_shrinkage(p_top1, anc_d_te, fut_s_np[te], sig_te, cons_d_te, eb_dual)
            err_s["EB_DualCV_SameBackbone_Top1"][si, te] = horizon_and_post_onset_errors(p_eb_dual, b["truth"][te], b["onset"][te], dt=dt)

            # TNT 3-tier Oracle Decomposition (inner OOF dev diagnostic + outer held-out diagnostic)
            dec_dev = decompose_candidate_oracle_headroom(oof_top1, oof_a, cv_l2[tr], cv_5p[tr], b["truth"][tr])
            orc_s["dev_oof_act"][si, tr] += np.column_stack([dec_dev["actual_ade"], dec_dev["actual_fde"]]) / 3.0
            orc_s["dev_oof_adp6"][si, tr] += np.column_stack([dec_dev["oracle_out_plus_6_ade"], dec_dev["oracle_out_plus_6_fde"]]) / 3.0
            orc_s["dev_oof_adp6_cv2"][si, tr] += np.column_stack([dec_dev["oracle_out_plus_6_plus_last2cv_ade"], dec_dev["oracle_out_plus_6_plus_last2cv_fde"]]) / 3.0

            dec_raw = decompose_candidate_oracle_headroom(p_top1, pwt, cv_l2[te], cv_5p[te], b["truth"][te])
            dec_adp = decompose_candidate_oracle_headroom(p_top1, pwa, cv_l2[te], cv_5p[te], b["truth"][te])
            orc_s["orc_raw6"][si, te] = np.column_stack([dec_raw["oracle_out_plus_6_ade"], dec_raw["oracle_out_plus_6_fde"]])
            orc_s["orc_raw6_cv2"][si, te] = np.column_stack([dec_raw["oracle_out_plus_6_plus_last2cv_ade"], dec_raw["oracle_out_plus_6_plus_last2cv_fde"]])
            orc_s["orc_adp6"][si, te] = np.column_stack([dec_adp["oracle_out_plus_6_ade"], dec_adp["oracle_out_plus_6_fde"]])
            orc_s["orc_adp6_cv2"][si, te] = np.column_stack([dec_adp["oracle_out_plus_6_plus_last2cv_ade"], dec_adp["oracle_out_plus_6_plus_last2cv_fde"]])
            orc_s["orc_adp6_cv25"][si, te] = np.column_stack([dec_adp["oracle_out_plus_6_plus_bothcv_ade"], dec_adp["oracle_out_plus_6_plus_bothcv_fde"]])
            orc_best_adp6_cv2[si, te] = dec_adp["oracle_out_plus_6_plus_last2cv_best_idx"]

            # TNT Lightweight Frozen-Candidate Scorers (strictly trained on inner OOF tr, evaluated argmax-1 on te!)
            f6_tr = build_tnt_candidate_features(oof_a, oof_ml, b["hist"][tr], obs_dt_np[tr], fut_s_np[tr], cv_l2[tr], cv_5p[tr], edges_np[tr], iscar_np[tr], nbrm_np[tr])
            f6_te = build_tnt_candidate_features(pwa, lgt, b["hist"][te], obs_dt_np[te], fut_s_np[te], cv_l2[te], cv_5p[te], edges_np[te], iscar_np[te], nbrm_np[te])
            md_tnt6 = fit_oof_tnt_lightweight_scorer(f6_tr, oof_a, b["truth"][tr], grp_arr[tr])
            p_tnt6, _, _ = predict_tnt_scorer_top1(f6_te, pwa, md_tnt6)
            err_s["TNT_Scorer_6Slots_Argmax1"][si, te] = horizon_and_post_onset_errors(p_tnt6, b["truth"][te], b["onset"][te], dt=dt)

            pool7_tr = np.concatenate([oof_a, cv_l2[tr, None]], axis=1)
            pool7_te = np.concatenate([pwa, cv_l2[te, None]], axis=1)
            lg7_tr = np.concatenate([oof_ml, oof_ml[:, :1]], axis=1)
            lg7_te = np.concatenate([lgt, lgt[:, :1]], axis=1)
            cvm7 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
            f7_tr = build_tnt_candidate_features(pool7_tr, lg7_tr, b["hist"][tr], obs_dt_np[tr], fut_s_np[tr], cv_l2[tr], cv_5p[tr], edges_np[tr], iscar_np[tr], nbrm_np[tr], is_cv_slot_mask=cvm7)
            f7_te = build_tnt_candidate_features(pool7_te, lg7_te, b["hist"][te], obs_dt_np[te], fut_s_np[te], cv_l2[te], cv_5p[te], edges_np[te], iscar_np[te], nbrm_np[te], is_cv_slot_mask=cvm7)
            md_tnt7 = fit_oof_tnt_lightweight_scorer(f7_tr, pool7_tr, b["truth"][tr], grp_arr[tr])
            p_tnt7, ix7, _ = predict_tnt_scorer_top1(f7_te, pool7_te, md_tnt7)
            tnt_sel7_idx[si, te] = ix7
            err_s["TNT_Scorer_6SlotsPlusCV_Argmax1"][si, te] = horizon_and_post_onset_errors(p_tnt7, b["truth"][te], b["onset"][te], dt=dt)

            # Matched-seed (seed+582) Body-Part & Kooij Interaction-Gaze Training Arms
            m_up_tr = _fit_matched_rimm_variant(seed, True, True, True, rcfg, grp_arr, gd_up, sc_up, jac_g, tr, 128, epochs, 1.8e-3, device)
            m_lo_tr = _fit_matched_rimm_variant(seed, True, True, True, rcfg, grp_arr, gd_lo, sc_lo, jac_g, tr, 128, epochs, 1.8e-3, device)
            m_k1 = _fit_matched_rimm_variant(seed, False, False, True, rcfg, grp_arr, gd, sc, jac_g, tr, 128, epochs, 1.8e-3, device)
            m_k2 = _fit_matched_rimm_variant(seed, False, True, True, rcfg, grp_arr, gd, sc, jac_g, tr, 128, epochs, 1.8e-3, device)
            m_k3 = _fit_kooij_gaze_fold(seed, rcfg, grp_arr, gd, ug_t, gv_t, vu_t, jac_g, tr, 128, epochs, 1.8e-3, device)
            with torch.inference_mode():
                err_s["Train_UpperHeadShoulder_Slot0"][si, te] = horizon_and_post_onset_errors(_fwd_rimm(m_up_tr, gd_up, sc_up, jac_g, te_g)["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)
                err_s["Train_LowerKneeAnkle_Slot0"][si, te] = horizon_and_post_onset_errors(_fwd_rimm(m_lo_tr, gd_lo, sc_lo, jac_g, te_g)["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)
                err_s["Kooij_1_MotionOnly_Slot0"][si, te] = horizon_and_post_onset_errors(_fwd_rimm(m_k1, gd, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)
                err_s["Kooij_2_MotionPlusVehicle_Slot0"][si, te] = horizon_and_post_onset_errors(_fwd_rimm(m_k2, gd, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)
                err_s["Kooij_3_MotionPlusVehiclePlusHeadCarGaze_Slot0"][si, te] = horizon_and_post_onset_errors(_fwd_kooij(m_k3, gd, ug_t, gv_t, vu_t, jac_g, te_g)["paths"][:, 0].cpu().numpy(), b["truth"][te], b["onset"][te], dt=dt)

        print(f"[Wave 42 PINNS Shard] seed={seed} ({si+1}/{ns}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return {
        **{f"perr__{k}": v for k, v in err_s.items()},
        **{f"porc__{k}": v for k, v in orc_s.items()},
        "porc_best_adp6_cv2": orc_best_adp6_cv2,
        "ptnt_sel7_idx": tnt_sel7_idx,
    }


def run_jrdb_w42_shard(data: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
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

    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
        gd_np, sc_np = mask_anatomical_pose_tensors(gd, sc, "none")
        gd_up, sc_up = mask_anatomical_pose_tensors(gd, sc, "upper")
        gd_lo, sc_lo = mask_anatomical_pose_tensors(gd, sc, "lower")
        sc_up["q_upper"] = (gd["quality"][:, 1] * gd["m_pose"]).clamp(0.0, 1.0).float()
        sc_lo["q_lower"] = (gd["bio_even"][:, :, 10].mean(dim=1) * gd["m_pose"]).clamp(0.0, 1.0).float()
        feat20 = build_conditioned_precursor_features(gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"], gd["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"])
        feat20_np = build_conditioned_precursor_features(gd["history"], gd_np["bio_even"], gd_np["pose_vec_world"], gd_np["signed_knee"], gd["quality"], gd_np["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"])
        feat20_up = build_conditioned_precursor_features(gd["history"], gd_up["bio_even"], gd_up["pose_vec_world"], gd_up["signed_knee"], gd["quality"], gd_up["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"])
        feat20_lo = build_conditioned_precursor_features(gd["history"], gd_lo["bio_even"], gd_lo["pose_vec_world"], gd_lo["signed_knee"], gd["quality"], gd_lo["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"])

    rcfg = calibrate_source_rimm_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], data["location"][tr_ids])
    obs_all = compute_pose_trust_observables(hist_np, data["pose_vec_world"].numpy(), data["m_pose"].numpy(), data["boxes_2d"][:, :, 3])
    sig_all = compute_three_observable_cv_signals(
        hist_np, obs_dt_np, fut_s_all, data["quality"].numpy(), data["m_pose"].numpy(),
        data["pose_vec_world"].numpy(), data["boxes_2d"][:, :, 3], data["edges"].numpy(), data["is_car"].numpy(), data["nbr_mask"].numpy(),
    )
    with torch.inference_mode():
        pk_tr = hist_np[tr_ids, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **rcfg)["disp_world"].cpu().numpy()
        pk_te = hist_np[te_ids, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g], **rcfg)["disp_world"].cpu().numpy()

    ns = len(seed_list)
    err_s = {nm: np.zeros((ns, n_te, 6), dtype=np.float64) for nm in JRDB_W42_ARMS}
    jorc_s = {k: np.zeros((ns, n_te, 2), dtype=np.float64) for k in ("orc_raw6", "orc_raw6_cv2", "orc_adp6", "orc_adp6_cv2")}
    jdev_s = {k: np.zeros((ns, n_tr, 2), dtype=np.float64) for k in ("dev_oof_act", "dev_oof_adp6", "dev_oof_adp6_cv2")}
    jtnt_sel7_idx = np.zeros((ns, n_te), dtype=np.int64)
    locs_tr = sorted(set(data["location"][tr_ids].tolist()))
    cor_xy = data["pose_vec_world"][:, -1, 0].numpy()
    edges_np, iscar_np, nbrm_np = data["edges"].numpy(), data["is_car"].numpy(), data["nbr_mask"].numpy()
    t0 = time.perf_counter()

    for si, sd in enumerate(seed_list):
        m_po = fit_rimm_scpa_swa_fold(sd, True, False, rcfg, data["location"], gd, sc, None, tr_ids, 96, epochs, 1.8e-3, device)
        with torch.inference_mode():
            ot = _fwd_rimm(m_po, gd, sc, None, te_g)
            ot_np = _fwd_rimm(m_po, gd_np, sc_np, None, te_g)
            ot_up = _fwd_rimm(m_po, gd_up, sc_up, None, te_g)
            ot_lo = _fwd_rimm(m_po, gd_lo, sc_lo, None, te_g)
            pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
            p_snp = ot_np["paths"][:, 0].cpu().numpy()
        err_s["SameWeight_PoseOff_Slot0"][si] = horizon_and_post_onset_errors(p_snp, truth_np[te_ids], on_np[te_ids], dt=0.4)
        err_s["SameWeight_UpperHeadShoulder_Slot0"][si] = horizon_and_post_onset_errors(ot_up["paths"][:, 0].cpu().numpy(), truth_np[te_ids], on_np[te_ids], dt=0.4)
        err_s["SameWeight_LowerKneeAnkle_Slot0"][si] = horizon_and_post_onset_errors(ot_lo["paths"][:, 0].cpu().numpy(), truth_np[te_ids], on_np[te_ids], dt=0.4)
        err_s["SameWeight_FullPose_Slot0"][si] = horizon_and_post_onset_errors(pwt[:, 0], truth_np[te_ids], on_np[te_ids], dt=0.4)

        oof_ml = np.zeros((n_tr, 6), dtype=np.float64)
        oof_cal = np.zeros((n_tr, 5), dtype=np.float64)
        oof_pk = np.zeros((n_tr, 6, tf, 2), dtype=np.float64)
        oof_snp = np.zeros((n_tr, tf, 2), dtype=np.float64)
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
        err_s["Primary_FootTurn_Slot0"][si] = horizon_and_post_onset_errors(p_ft, truth_np[te_ids], on_np[te_ids], dt=0.4)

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

        _, p_top1_np = _eval_masked_top1(ot_np, feat20_np, chf, te_g, p_snp, _sub_obs(obs_all, te_ids), pt_r["foot_turn_pose"], hist_np[te_ids], np.zeros_like(cor_xy[te_ids]), med_st, fut_s_all[te_ids], 0.4, cc, va_np[te_ids], pk_te, path_len_all[te_ids], rcfg_s)
        _, p_top1_up = _eval_masked_top1(ot_up, feat20_up, chf, te_g, p_snp, _sub_obs(obs_all, te_ids), pt_r["foot_turn_pose"], hist_np[te_ids], cor_xy[te_ids], med_st, fut_s_all[te_ids], 0.4, cc, va_np[te_ids], pk_te, path_len_all[te_ids], rcfg_s)
        _, p_top1_lo = _eval_masked_top1(ot_lo, feat20_lo, chf, te_g, p_snp, _sub_obs(obs_all, te_ids), pt_r["foot_turn_pose"], hist_np[te_ids], np.zeros_like(cor_xy[te_ids]), med_st, fut_s_all[te_ids], 0.4, cc, va_np[te_ids], pk_te, path_len_all[te_ids], rcfg_s)
        err_s["SameWeight_PoseOff_Top1"][si] = horizon_and_post_onset_errors(p_top1_np, truth_np[te_ids], on_np[te_ids], dt=0.4)
        err_s["SameWeight_UpperHeadShoulder_Top1"][si] = horizon_and_post_onset_errors(p_top1_up, truth_np[te_ids], on_np[te_ids], dt=0.4)
        err_s["SameWeight_LowerKneeAnkle_Top1"][si] = horizon_and_post_onset_errors(p_top1_lo, truth_np[te_ids], on_np[te_ids], dt=0.4)

        sig_tr_j = {k: v[tr_ids] for k, v in sig_all.items()}
        sig_te_j = {k: v[te_ids] for k, v in sig_all.items()}
        eb_dual = fit_oof_eb_residual_shrinkage(oof_top1, hist_np[tr_ids], obs_dt_np[tr_ids], fut_s_all[tr_ids], truth_np[tr_ids], sig_tr_j, data["location"][tr_ids], paths_k=oof_a, logits=oof_ml)
        anc_d_te, _ = compute_roughness_dual_cv_anchor(hist_np[te_ids], obs_dt_np[te_ids], fut_s_all[te_ids], eta_max_5pt=eb_dual["eta_max_5pt"])
        cons_d_te = compute_slot_consensus_invariants(p_top1, anc_d_te, fut_s_all[te_ids], paths_k=pwa, logits=lgt)
        p_eb_dual, _ = apply_eb_residual_shrinkage(p_top1, anc_d_te, fut_s_all[te_ids], sig_te_j, cons_d_te, eb_dual)
        err_s["EB_DualCV_SameBackbone_Top1"][si] = horizon_and_post_onset_errors(p_eb_dual, truth_np[te_ids], on_np[te_ids], dt=0.4)

        dec_dev = decompose_candidate_oracle_headroom(oof_top1, oof_a, cv_all[tr_ids], cv_all[tr_ids], truth_np[tr_ids])
        jdev_s["dev_oof_act"][si] = np.column_stack([dec_dev["actual_ade"], dec_dev["actual_fde"]])
        jdev_s["dev_oof_adp6"][si] = np.column_stack([dec_dev["oracle_out_plus_6_ade"], dec_dev["oracle_out_plus_6_fde"]])
        jdev_s["dev_oof_adp6_cv2"][si] = np.column_stack([dec_dev["oracle_out_plus_6_plus_last2cv_ade"], dec_dev["oracle_out_plus_6_plus_last2cv_fde"]])

        dec_raw = decompose_candidate_oracle_headroom(p_top1, pwt, cv_all[te_ids], cv_all[te_ids], truth_np[te_ids])
        dec_adp = decompose_candidate_oracle_headroom(p_top1, pwa, cv_all[te_ids], cv_all[te_ids], truth_np[te_ids])
        jorc_s["orc_raw6"][si] = np.column_stack([dec_raw["oracle_out_plus_6_ade"], dec_raw["oracle_out_plus_6_fde"]])
        jorc_s["orc_raw6_cv2"][si] = np.column_stack([dec_raw["oracle_out_plus_6_plus_last2cv_ade"], dec_raw["oracle_out_plus_6_plus_last2cv_fde"]])
        jorc_s["orc_adp6"][si] = np.column_stack([dec_adp["oracle_out_plus_6_ade"], dec_adp["oracle_out_plus_6_fde"]])
        jorc_s["orc_adp6_cv2"][si] = np.column_stack([dec_adp["oracle_out_plus_6_plus_last2cv_ade"], dec_adp["oracle_out_plus_6_plus_last2cv_fde"]])

        f6_tr = build_tnt_candidate_features(oof_a, oof_ml, hist_np[tr_ids], obs_dt_np[tr_ids], fut_s_all[tr_ids], cv_all[tr_ids], cv_all[tr_ids], edges_np[tr_ids], iscar_np[tr_ids], nbrm_np[tr_ids])
        f6_te = build_tnt_candidate_features(pwa, lgt, hist_np[te_ids], obs_dt_np[te_ids], fut_s_all[te_ids], cv_all[te_ids], cv_all[te_ids], edges_np[te_ids], iscar_np[te_ids], nbrm_np[te_ids])
        md_tnt6 = fit_oof_tnt_lightweight_scorer(f6_tr, oof_a, truth_np[tr_ids], data["location"][tr_ids])
        p_tnt6, _, _ = predict_tnt_scorer_top1(f6_te, pwa, md_tnt6)
        err_s["TNT_Scorer_6Slots_Argmax1"][si] = horizon_and_post_onset_errors(p_tnt6, truth_np[te_ids], on_np[te_ids], dt=0.4)

        pool7_tr = np.concatenate([oof_a, cv_all[tr_ids, None]], axis=1)
        pool7_te = np.concatenate([pwa, cv_all[te_ids, None]], axis=1)
        lg7_tr, lg7_te = np.concatenate([oof_ml, oof_ml[:, :1]], axis=1), np.concatenate([lgt, lgt[:, :1]], axis=1)
        cvm7 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        f7_tr = build_tnt_candidate_features(pool7_tr, lg7_tr, hist_np[tr_ids], obs_dt_np[tr_ids], fut_s_all[tr_ids], cv_all[tr_ids], cv_all[tr_ids], edges_np[tr_ids], iscar_np[tr_ids], nbrm_np[tr_ids], is_cv_slot_mask=cvm7)
        f7_te = build_tnt_candidate_features(pool7_te, lg7_te, hist_np[te_ids], obs_dt_np[te_ids], fut_s_all[te_ids], cv_all[te_ids], cv_all[te_ids], edges_np[te_ids], iscar_np[te_ids], nbrm_np[te_ids], is_cv_slot_mask=cvm7)
        md_tnt7 = fit_oof_tnt_lightweight_scorer(f7_tr, pool7_tr, truth_np[tr_ids], data["location"][tr_ids])
        p_tnt7, ix7, _ = predict_tnt_scorer_top1(f7_te, pool7_te, md_tnt7)
        jtnt_sel7_idx[si] = ix7
        err_s["TNT_Scorer_6SlotsPlusCV_Argmax1"][si] = horizon_and_post_onset_errors(p_tnt7, truth_np[te_ids], on_np[te_ids], dt=0.4)

        m_np_tr = _fit_matched_rimm_variant(sd, False, True, False, rcfg, data["location"], gd, sc, None, tr_ids, 96, epochs, 1.8e-3, device)
        m_up_tr = _fit_matched_rimm_variant(sd, True, True, False, rcfg, data["location"], gd_up, sc_up, None, tr_ids, 96, epochs, 1.8e-3, device)
        m_lo_tr = _fit_matched_rimm_variant(sd, True, True, False, rcfg, data["location"], gd_lo, sc_lo, None, tr_ids, 96, epochs, 1.8e-3, device)
        with torch.inference_mode():
            err_s["Train_NoPose_Slot0"][si] = horizon_and_post_onset_errors(_fwd_rimm(m_np_tr, gd, sc, None, te_g)["paths"][:, 0].cpu().numpy(), truth_np[te_ids], on_np[te_ids], dt=0.4)
            err_s["Train_UpperHeadShoulder_Slot0"][si] = horizon_and_post_onset_errors(_fwd_rimm(m_up_tr, gd_up, sc_up, None, te_g)["paths"][:, 0].cpu().numpy(), truth_np[te_ids], on_np[te_ids], dt=0.4)
            err_s["Train_LowerKneeAnkle_Slot0"][si] = horizon_and_post_onset_errors(_fwd_rimm(m_lo_tr, gd_lo, sc_lo, None, te_g)["paths"][:, 0].cpu().numpy(), truth_np[te_ids], on_np[te_ids], dt=0.4)
        print(f"[Wave 42 JRDB Shard] seed={sd} ({si+1}/{ns}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    return {
        **{f"jerr__{k}": v for k, v in err_s.items()},
        **{f"jorc__{k}": v for k, v in jorc_s.items()},
        **{f"jdev__{k}": v for k, v in jdev_s.items()},
        "jtnt_sel7_idx": jtnt_sel7_idx,
    }


def summarize_pinns_w42(b: dict, merged: dict[str, np.ndarray]) -> dict:
    dt = 0.1
    grp_arr, unit_arr = b["grp"], b["unit"]
    groups = sorted(set(grp_arr.tolist()))
    obs_dt_np = b["gd"]["obs_dt"].detach().cpu().numpy()
    fut_s_np = b["gd"]["fut_s"].detach().cpu().numpy()
    cv_l2, _ = compute_last2_cv(b["hist"], obs_dt_np, fut_s_np)
    cv_5p, _ = compute_five_point_ols_cv(b["hist"], obs_dt_np, fut_s_np)
    err_l2 = horizon_and_post_onset_errors(cv_l2, b["truth"], b["onset"], dt=dt)
    err_5p = horizon_and_post_onset_errors(cv_5p, b["truth"], b["onset"], dt=dt)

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
    vis_st = classify_visibility_strata(ceph["vis_upper"], ceph["vis_lower"])
    car99 = sig_all["true_car_ttc_le4s"]
    exp118 = b["strata"]["explicit_phys_emergence_118"]

    strata = {
        **b["strata"],
        "composite_neighbor_closing_ge0p08": sig_all["s_veh"] >= 0.08,
        "true_car_ttc_le4s": car99,
        "true_car_ttc_le4s_head_visible": car99 & (ceph["vis_sh_hip"] >= 0.60),
        "true_car_ttc_le4s_head_degraded": car99 & (ceph["vis_sh_hip"] < 0.60),
        "vis_upper_and_lower_clear": vis_st["upper_and_lower_clear"],
        "vis_upper_clear_lower_occluded": vis_st["upper_clear_lower_occluded"],
        "vis_upper_degraded": vis_st["upper_degraded"],
        "explicit_118_upper_and_lower_clear": exp118 & vis_st["upper_and_lower_clear"],
        "explicit_118_upper_clear_lower_occluded": exp118 & vis_st["upper_clear_lower_occluded"],
        "explicit_118_upper_degraded": exp118 & vis_st["upper_degraded"],
    }

    em = {nm: merged[f"perr__{nm}"].mean(axis=0) for nm in PINNS_W42_ARMS}
    orc = {k: merged[f"porc__{k}"].mean(axis=0) for k in ("orc_raw6", "orc_raw6_cv2", "orc_adp6", "orc_adp6_cv2", "orc_adp6_cv25", "dev_oof_act", "dev_oof_adp6", "dev_oof_adp6_cv2")}
    best_idx = merged["porc_best_adp6_cv2"]  # (5, N)
    tnt7_idx = merged["ptnt_sel7_idx"]  # (5, N), index 6 == Last2_CV
    all_mods = {"Last2_CV": err_l2, "FivePt_OLS_CV": err_5p, **em}
    k2 = ("ade1_full_m", "fde1_full_m")
    _eq2 = lambda a, m: {k: float(np.mean([a[m & (grp_arr == g), j].mean() for g in groups if np.any(m & (grp_arr == g))])) for j, k in enumerate(k2)}
    _pl2 = lambda a, m: {k: float(a[m, j].mean()) for j, k in enumerate(k2)}
    _pr = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"group_equal": safe_site_clip_ci(d2[m], grp_arr[m], unit_arr[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], unit_arr[m])}

    out = {}
    for snm, msk in strata.items():
        if not np.any(msk):
            continue
        b_sub = best_idx[:, msk]
        win_shares = {
            "actual_output": float(np.mean(b_sub == 0)),
            "slot0_ft": float(np.mean(b_sub == 1)),
            "start_stop_slots12": float(np.mean((b_sub == 2) | (b_sub == 3))),
            "turn_slots34": float(np.mean((b_sub == 4) | (b_sub == 5))),
            "slot5_slow": float(np.mean(b_sub == 6)),
            "last2_cv": float(np.mean(b_sub == 7)),
        }
        act_eq, o6_eq, o6cv_eq = _eq2(em["Primary_Top1_CondMedoid"], msk), _eq2(orc["orc_adp6"], msk), _eq2(orc["orc_adp6_cv2"], msk)
        dev_act_eq, dev_o6_eq, dev_o6cv_eq = _eq2(orc["dev_oof_act"], msk), _eq2(orc["dev_oof_adp6"], msk), _eq2(orc["dev_oof_adp6_cv2"], msk)
        pairs = {
            "tnt6_minus_primary_top1": _pr(em["TNT_Scorer_6Slots_Argmax1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "tnt6cv_minus_primary_top1": _pr(em["TNT_Scorer_6SlotsPlusCV_Argmax1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "tnt6cv_minus_last2_cv": _pr(em["TNT_Scorer_6SlotsPlusCV_Argmax1"][:, :2] - err_l2[:, :2], msk),
            "eb_samebackbone_minus_primary_top1": _pr(em["EB_DualCV_SameBackbone_Top1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "eb_samebackbone_minus_last2_cv": _pr(em["EB_DualCV_SameBackbone_Top1"][:, :2] - err_l2[:, :2], msk),
            "sameweight_upper_minus_poseoff_top1": _pr(em["SameWeight_UpperHeadShoulder_Top1"][:, :2] - em["SameWeight_PoseOff_Top1"][:, :2], msk),
            "sameweight_lower_minus_poseoff_top1": _pr(em["SameWeight_LowerKneeAnkle_Top1"][:, :2] - em["SameWeight_PoseOff_Top1"][:, :2], msk),
            "sameweight_full_minus_poseoff_top1": _pr(em["Primary_Top1_CondMedoid"][:, :2] - em["SameWeight_PoseOff_Top1"][:, :2], msk),
            "sameweight_upper_minus_lower_top1": _pr(em["SameWeight_UpperHeadShoulder_Top1"][:, :2] - em["SameWeight_LowerKneeAnkle_Top1"][:, :2], msk),
            "train_upper_minus_nopose_slot0": _pr(em["Train_UpperHeadShoulder_Slot0"][:, :2] - em["Kooij_2_MotionPlusVehicle_Slot0"][:, :2], msk),
            "train_lower_minus_nopose_slot0": _pr(em["Train_LowerKneeAnkle_Slot0"][:, :2] - em["Kooij_2_MotionPlusVehicle_Slot0"][:, :2], msk),
            "train_full_minus_nopose_slot0": _pr(em["SameWeight_FullPose_Slot0"][:, :2] - em["Kooij_2_MotionPlusVehicle_Slot0"][:, :2], msk),
            "kooij_veh_minus_motion_only": _pr(em["Kooij_2_MotionPlusVehicle_Slot0"][:, :2] - em["Kooij_1_MotionOnly_Slot0"][:, :2], msk),
            "kooij_headgaze_minus_veh_only": _pr(em["Kooij_3_MotionPlusVehiclePlusHeadCarGaze_Slot0"][:, :2] - em["Kooij_2_MotionPlusVehicle_Slot0"][:, :2], msk),
            "kooij_headgaze_minus_motion_only": _pr(em["Kooij_3_MotionPlusVehiclePlusHeadCarGaze_Slot0"][:, :2] - em["Kooij_1_MotionOnly_Slot0"][:, :2], msk),
            "kooij_headgaze_minus_last2_cv": _pr(em["Kooij_3_MotionPlusVehiclePlusHeadCarGaze_Slot0"][:, :2] - err_l2[:, :2], msk),
        }
        out[snm] = {
            "n_windows": int(msk.sum()),
            "site_counts": {str(g): int((msk & (grp_arr == g)).sum()) for g in groups},
            "tnt_scorer_cv_selection_rate_pooled": float(np.mean(tnt7_idx[:, msk] == 6)),
            "tnt_oracle_diagnostic_uses_future_gt_only": {
                "oracle_uses_future_gt": True,
                "inner_oof_dev_site_equal": {
                    "actual_top1": dev_act_eq,
                    "oracle_out_plus_adapted6": dev_o6_eq,
                    "oracle_out_plus_adapted6_plus_last2cv": dev_o6cv_eq,
                    "internal_selection_gap_ade_cm": round((dev_act_eq["ade1_full_m"] - dev_o6_eq["ade1_full_m"]) * 100.0, 3),
                    "extra_last2cv_gap_ade_cm": round((dev_o6_eq["ade1_full_m"] - dev_o6cv_eq["ade1_full_m"]) * 100.0, 3),
                },
                "heldout_site_equal": {
                    "actual_top1": act_eq,
                    "oracle_out_plus_raw6": _eq2(orc["orc_raw6"], msk),
                    "oracle_out_plus_raw6_plus_last2cv": _eq2(orc["orc_raw6_cv2"], msk),
                    "oracle_out_plus_adapted6": o6_eq,
                    "oracle_out_plus_adapted6_plus_last2cv": o6cv_eq,
                    "oracle_out_plus_adapted6_plus_bothcv": _eq2(orc["orc_adp6_cv25"], msk),
                    "internal_selection_gap_ade_cm": round((act_eq["ade1_full_m"] - o6_eq["ade1_full_m"]) * 100.0, 3),
                    "extra_last2cv_gap_ade_cm": round((o6_eq["ade1_full_m"] - o6cv_eq["ade1_full_m"]) * 100.0, 3),
                    "best_candidate_shares_pooled": win_shares,
                },
                "heldout_pooled": {
                    "actual_top1": _pl2(em["Primary_Top1_CondMedoid"], msk),
                    "oracle_out_plus_adapted6": _pl2(orc["orc_adp6"], msk),
                    "oracle_out_plus_adapted6_plus_last2cv": _pl2(orc["orc_adp6_cv2"], msk),
                },
            },
            "models": {mn: {"site_equal": _eq2(ma, msk), "pooled": _pl2(ma, msk)} for mn, ma in all_mods.items()},
            "paired_ci95": pairs,
        }
    return out


def summarize_jrdb_w42(data: dict, merged: dict[str, np.ndarray]) -> dict:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    tr_ids, te_ids = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    tf = truth_np.shape[1]
    obs_dt_np = np.full((len(te_ids), 1), 0.4, dtype=np.float64)
    fut_s_te = np.broadcast_to(np.arange(1, tf + 1, dtype=np.float64)[None, :] * 0.4, (len(te_ids), tf)).copy()
    cv_te, _ = compute_last2_cv(hist_np[te_ids], obs_dt_np, fut_s_te)
    err_cv = horizon_and_post_onset_errors(cv_te, truth_np[te_ids], on_np[te_ids], dt=0.4)

    sc_te, act_te = data["scene"][te_ids], data["actors"][te_ids]
    scenes = sorted(set(sc_te.tolist()))
    pl_te = np.linalg.norm(np.diff(hist_np[te_ids], axis=1), axis=-1).sum(axis=1)
    gt_d = np.linalg.norm(truth_np[te_ids] - hist_np[te_ids, -1:, :], axis=-1).max(axis=-1)

    vu_te = (data["quality"][te_ids, 1] * data["m_pose"][te_ids]).numpy()
    vl_te = (data["bio_even"][te_ids, :, 10].mean(dim=1) * data["m_pose"][te_ids]).numpy()
    vis_st = classify_visibility_strata(vu_te, vl_te)

    j_strata = {
        "all_blind_1124": np.ones(len(te_ids), dtype=bool),
        "true_standing_gt_lt0p25m": gt_d < 0.25,
        "true_emergence_lt0p5m": data["e_true"][te_ids] & (pl_te < 0.50),
        "turn_windows": (ya_np[te_ids, 2] & va_np[te_ids, 2]) | (ya_np[te_ids, 3] & va_np[te_ids, 3]),
        "vis_upper_and_lower_clear": vis_st["upper_and_lower_clear"],
        "vis_upper_clear_lower_occluded": vis_st["upper_clear_lower_occluded"],
        "vis_upper_degraded": vis_st["upper_degraded"],
    }
    em = {nm: merged[f"jerr__{nm}"].mean(axis=0) for nm in JRDB_W42_ARMS}
    jorc = {k: merged[f"jorc__{k}"].mean(axis=0) for k in ("orc_raw6", "orc_raw6_cv2", "orc_adp6", "orc_adp6_cv2")}
    jdev = {k: merged[f"jdev__{k}"].mean(axis=0) for k in ("dev_oof_act", "dev_oof_adp6", "dev_oof_adp6_cv2")}
    jtnt7 = merged["jtnt_sel7_idx"]
    all_mods = {"Last2_CV": err_cv, **em}
    k2 = ("ade1_full_m", "fde1_full_m")
    _eq2 = lambda a, m: {k: float(np.mean([a[m & (sc_te == s), j].mean() for s in scenes if np.any(m & (sc_te == s))])) for j, k in enumerate(k2)}
    _pl2 = lambda a, m: {k: float(a[m, j].mean()) for j, k in enumerate(k2)}
    _pr = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"scene_equal": _loc_bootstrap_ci(d2[m], sc_te[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], act_te[m])}

    dev_summary = {
        "n_train10_windows": int(len(tr_ids)),
        "pooled_actual_top1": {k: float(jdev["dev_oof_act"][:, j].mean()) for j, k in enumerate(k2)},
        "pooled_oracle_out_plus_adapted6": {k: float(jdev["dev_oof_adp6"][:, j].mean()) for j, k in enumerate(k2)},
        "pooled_oracle_out_plus_adapted6_plus_last2cv": {k: float(jdev["dev_oof_adp6_cv2"][:, j].mean()) for j, k in enumerate(k2)},
    }

    out = {"train10_inner_oof_tnt_diagnostic": dev_summary, "heldout_strata": {}}
    for snm, msk in j_strata.items():
        if not np.any(msk):
            continue
        act_eq, o6_eq, o6cv_eq = _eq2(em["Primary_Top1_CondMedoid"], msk), _eq2(jorc["orc_adp6"], msk), _eq2(jorc["orc_adp6_cv2"], msk)
        pairs = {
            "tnt6_minus_primary_top1": _pr(em["TNT_Scorer_6Slots_Argmax1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "tnt6cv_minus_primary_top1": _pr(em["TNT_Scorer_6SlotsPlusCV_Argmax1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "tnt6cv_minus_last2_cv": _pr(em["TNT_Scorer_6SlotsPlusCV_Argmax1"][:, :2] - err_cv[:, :2], msk),
            "eb_samebackbone_minus_primary_top1": _pr(em["EB_DualCV_SameBackbone_Top1"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            "sameweight_upper_minus_poseoff_top1": _pr(em["SameWeight_UpperHeadShoulder_Top1"][:, :2] - em["SameWeight_PoseOff_Top1"][:, :2], msk),
            "sameweight_lower_minus_poseoff_top1": _pr(em["SameWeight_LowerKneeAnkle_Top1"][:, :2] - em["SameWeight_PoseOff_Top1"][:, :2], msk),
            "sameweight_full_minus_poseoff_top1": _pr(em["Primary_Top1_CondMedoid"][:, :2] - em["SameWeight_PoseOff_Top1"][:, :2], msk),
            "train_upper_minus_nopose_slot0": _pr(em["Train_UpperHeadShoulder_Slot0"][:, :2] - em["Train_NoPose_Slot0"][:, :2], msk),
            "train_lower_minus_nopose_slot0": _pr(em["Train_LowerKneeAnkle_Slot0"][:, :2] - em["Train_NoPose_Slot0"][:, :2], msk),
            "train_full_minus_nopose_slot0": _pr(em["SameWeight_FullPose_Slot0"][:, :2] - em["Train_NoPose_Slot0"][:, :2], msk),
        }
        out["heldout_strata"][snm] = {
            "n_windows": int(msk.sum()),
            "tnt_scorer_cv_selection_rate_pooled": float(np.mean(jtnt7[:, msk] == 6)),
            "tnt_oracle_diagnostic_uses_future_gt_only": {
                "oracle_uses_future_gt": True,
                "scene_equal": {
                    "actual_top1": act_eq,
                    "oracle_out_plus_raw6": _eq2(jorc["orc_raw6"], msk),
                    "oracle_out_plus_raw6_plus_last2cv": _eq2(jorc["orc_raw6_cv2"], msk),
                    "oracle_out_plus_adapted6": o6_eq,
                    "oracle_out_plus_adapted6_plus_last2cv": o6cv_eq,
                    "internal_selection_gap_ade_cm": round((act_eq["ade1_full_m"] - o6_eq["ade1_full_m"]) * 100.0, 3),
                    "extra_last2cv_gap_ade_cm": round((o6_eq["ade1_full_m"] - o6cv_eq["ade1_full_m"]) * 100.0, 3),
                },
                "pooled": {
                    "actual_top1": _pl2(em["Primary_Top1_CondMedoid"], msk),
                    "oracle_out_plus_adapted6": _pl2(jorc["orc_adp6"], msk),
                    "oracle_out_plus_adapted6_plus_last2cv": _pl2(jorc["orc_adp6_cv2"], msk),
                },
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
    ap.add_argument("--causal-map-bin", type=Path, default=None)
    ap.add_argument("--video-cache-dir", type=Path, default=Path("/tmp/w42_vids"))
    ap.add_argument("--explicit-audit-json", type=Path, default=Path("data/annotations/pinns_explicit_241_visual_audit.json"))
    ap.add_argument("--wave24-labels-json", type=Path, default=Path("data/annotations/pinns_blind_raw_video_emergence_labels.json"))
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--jrdb-cache-pkl", type=Path, default=None)
    ap.add_argument("--seeds", type=str, default="42,1024,2025,3407,4096")
    ap.add_argument("--pinns-shard-out", type=Path, default=None)
    ap.add_argument("--jrdb-shard-out", type=Path, default=None)
    ap.add_argument("--merge-pinns-shards", type=Path, nargs="*", default=None)
    ap.add_argument("--merge-jrdb-shards", type=Path, nargs="*", default=None)
    ap.add_argument("--out-json", type=Path, default=Path("results/wave42_tnt_bodyparts_and_kooij_5seed_verified.json"))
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
        np.savez_compressed(args.pinns_shard_out, **run_pinns_w42_shard(b, s_list, args.epochs, dev))
    if args.jrdb_shard_out is not None:
        args.jrdb_shard_out.parent.mkdir(parents=True, exist_ok=True)
        if args.jrdb_cache_pkl is not None and args.jrdb_cache_pkl.is_file():
            with args.jrdb_cache_pkl.open("rb") as f:
                obj = pickle.load(f)
            j_data = obj[0] if isinstance(obj, tuple) else obj
        else:
            j_data, _ = load_jrdb_train10_and_blind3(args.repo_root)
        np.savez_compressed(args.jrdb_shard_out, **run_jrdb_w42_shard(j_data, s_list, args.jrdb_epochs, dev))
    if args.merge_pinns_shards and args.merge_jrdb_shards:
        ps = [np.load(p, allow_pickle=False) for p in args.merge_pinns_shards]
        p_merged = {k: np.concatenate([s[k] for s in ps], axis=0) for k in ps[0].files}
        js = [np.load(p, allow_pickle=False) for p in args.merge_jrdb_shards]
        j_merged = {k: np.concatenate([s[k] for s in js], axis=0) for k in js[0].files}
        if args.jrdb_cache_pkl is not None and args.jrdb_cache_pkl.is_file():
            with args.jrdb_cache_pkl.open("rb") as f:
                obj = pickle.load(f)
            j_data = obj[0] if isinstance(obj, tuple) else obj
        else:
            j_data, _ = load_jrdb_train10_and_blind3(args.repo_root)
        out_doc = {
            "wave": "wave42_tnt_candidate_decomposition_cephalocaudal_bodyparts_and_kooij_car_gaze_5seed",
            "backbone_and_pairing_disclosure": {
                "frozen_primary_backbone": "Exact Wave 40 RIMM_SCPA_Top1_CondMedoid (inner OOF seed+19 on PINNS, seed+29 on JRDB; bit-identical to Wave 40 Master Table)",
                "oracle_diagnostic_rule": "Oracle min-ADE/FDE over {Actual U 6 Slots} and {+CV} uses future GT strictly to diagnose selection vs. CV-retention vs. candidate-generation headroom; deployed TNT_Scorer arms are trained strictly on inner OOF folds and evaluated by the single trajectory they select on unseen folds.",
                "matched_seed_training_rule": "All newly trained body-part and Kooij vehicle/head-gaze arms share identical initialization seed+582 and mini-batch order across all 5 seeds (42, 1024, 2025, 3407, 4096).",
            },
            "pinns_4site_loso": summarize_pinns_w42(b, p_merged),
            "jrdb_heldout_3recordings": summarize_jrdb_w42(j_data, j_merged),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        raw_b = (json.dumps(out_doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_bytes(raw_b)
        print(f"Saved {args.out_json} ({len(raw_b)} bytes, sha256={hashlib.sha256(raw_b).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
