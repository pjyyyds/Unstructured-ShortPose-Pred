"""Wave 39A: Ground Audit Closure — Fixed-Weight Pose CIs, Paired CIs vs W29/W35, Obs-vs-Fut Core-74 Audit, & JRDB VN-RIMM CI."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci, safe_site_clip_ci
from scripts.run_wave23_pinns_video_audit_and_6slot_ranker import _fit_cond_precursor_head
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave29_pinns_pcr6_emergence import SEEDS, _fwd_pcr6, fit_pcr6_arm_fold
from scripts.run_wave34_pinns_aid_scpa_fast import _load_pinns_bundle
from scripts.run_wave35_pinns_deocc_usable_scpa import _fwd_ud, fit_ud_scpa_fold
from scripts.run_wave36_jrdb_untouched_blind_holdout import load_jrdb_train10_and_blind3
from scripts.run_wave38_rimm_scpa_ground_benchmarks import (
    _fwd_rimm,
    _fwd_rimm_nopose,
    _sub_obs,
    fit_rimm_scpa_swa_fold,
)
from src.models.apa_precursor_leadtime import build_delayed_onset_start_stop_candidates
from src.models.cond_precursor_ranker import build_conditioned_precursor_features, select_medoid_expected_ade
from src.models.deocc_usable_scpa import calibrate_source_deocc_jump_params, compute_deocc_jump_filtered_velocity
from src.models.emergence_kalman_residual_6slot import (
    apply_ekr6_regime_selector,
    compute_split_anatomical_covisibility,
)
from src.models.emergence_maneuver_6slot import (
    fit_strict_source_platt_and_slot_selector,
    horizon_and_post_onset_errors,
)
from src.models.passivity_ray_pcr6 import fit_site_balanced_pcr6_oof_selector
from src.models.pose_trust_gate import apply_foot_turn_pose_trust, compute_pose_trust_observables, fit_source_pose_trust_rules
from src.models.rimm_ah_scpa import calibrate_source_rimm_params, compute_von_neumann_rimm_anchor

W39_MODELS = (
    "VN_RIMM_Kinematic",
    "W29_PCR6_Full_Slot0",
    "W35_UD_SCPA_Full_OOFRegime",
    "RIMM_SCPA_SeparateTrain_NoPose_Slot0",
    "RIMM_SCPA_SamePred_NoPose_Slot0",
    "RIMM_SCPA_Full_Slot0",
    "RIMM_SCPA_FootTurn_Slot0",
    "RIMM_SCPA_Top1_CondMedoid",
)


def _eval_w35_ud_oof_fold(
    seed: int,
    b: dict,
    gd: dict,
    sc: dict,
    feat20: torch.Tensor,
    jac_g: torch.Tensor,
    grp_arr: np.ndarray,
    grp_id_t: torch.Tensor,
    jcfg_h: dict[str, float],
    cv_world: np.ndarray,
    cor_xy: np.ndarray,
    fut_s_np: np.ndarray,
    path_len_all: np.ndarray,
    tr: np.ndarray,
    te: np.ndarray,
    epochs_w35: int,
    device: torch.device,
) -> np.ndarray:
    dt, tf = 0.1, b["truth"].shape[1]
    tr_g, te_g = torch.from_numpy(tr).to(device), torch.from_numpy(te).to(device)
    mf = fit_ud_scpa_fold(seed, True, True, jcfg_h, grp_arr, gd, sc, jac_g, tr, 128, epochs_w35, 1.8e-3, device)
    with torch.inference_mode():
        ot = _fwd_ud(mf, gd, sc, jac_g, te_g)
        pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
    src_gs = sorted(set(grp_arr[tr].tolist()))
    oof_ml, oof_cal, oof_pk = np.zeros((len(tr), 6)), np.zeros((len(tr), 5)), np.zeros((len(tr), 6, tf, 2))
    for gv in src_gs:
        vml = grp_arr[tr] == gv
        itr, iva = tr[~vml], tr[vml]
        itr_g, iva_g = torch.from_numpy(itr).to(device), torch.from_numpy(iva).to(device)
        j_in = calibrate_source_deocc_jump_params(
            gd["history"][itr_g], gd["obs_dt"][itr_g], gd["fut_s"][itr_g], gd["truth"][itr_g],
            jac_g[itr_g], gd["bbox_h"][itr_g], gd["ank_conf"][itr_g], grp_id_t[itr_g],
        )
        mi = fit_ud_scpa_fold(seed + 19, True, True, j_in, grp_arr, gd, sc, jac_g, itr, 128, max(16, epochs_w35 // 2), 1.8e-3, device)
        with torch.inference_mode():
            oo, otr = _fwd_ud(mi, gd, sc, jac_g, iva_g), _fwd_ud(mi, gd, sc, jac_g, itr_g)
            oof_ml[vml], oof_pk[vml] = oo["logits"].cpu().numpy(), oo["paths"].cpu().numpy()
        chi = _fit_cond_precursor_head(seed + 19, feat20, otr["act_logits"].detach(), gd["y_act"][itr_g], gd["valid_act"][itr_g], itr, device)
        with torch.inference_mode():
            oof_cal[vml] = chi(feat20[iva_g], oo["act_logits"]).cpu().numpy()
    med_st = float(np.median(b["onset"][tr][b["ya"][tr, 0], 0]) * dt) if b["ya"][tr, 0].any() else 0.7
    st_o, sp_o = build_delayed_onset_start_stop_candidates(b["hist"][tr], cor_xy[tr], np.full(len(tr), med_st), fut_s_np[tr], dt_obs=dt)
    oof_a = oof_pk.copy(); oof_a[:, 1], oof_a[:, 2] = st_o, sp_o
    cc = fit_strict_source_platt_and_slot_selector(oof_ml, oof_cal, oof_a, b["truth"][tr], b["ya"][tr], b["va"][tr])
    pco = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
    ixo = select_medoid_expected_ade(oof_a, oof_ml, pco, b["va"][tr], beta=max(float(cc["beta"]), 0.15))
    rcfg_s = fit_site_balanced_pcr6_oof_selector(cv_world[tr], oof_pk[:, 0], oof_a[np.arange(len(tr)), ixo], b["truth"][tr], path_len_all[tr], grp_arr[tr])
    with torch.inference_mode():
        otrf = _fwd_ud(mf, gd, sc, jac_g, tr_g)
    chf = _fit_cond_precursor_head(seed, feat20, otrf["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr, device)
    with torch.inference_mode():
        cal_te = chf(feat20[te_g], ot["act_logits"]).cpu().numpy()
    stt, spt = build_delayed_onset_start_stop_candidates(b["hist"][te], cor_xy[te], np.full(len(te), med_st), fut_s_np[te], dt_obs=dt)
    pwa = pwt.copy(); pwa[:, 1], pwa[:, 2] = stt, spt
    pct = 1.0 / (1.0 + np.exp(-np.clip(cal_te * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
    ixt = select_medoid_expected_ade(pwa, lgt, pct, b["va"][te], beta=max(float(cc["beta"]), 0.15))
    preg = apply_ekr6_regime_selector(cv_world[te], pwt[:, 0], pwa[np.arange(len(te)), ixt], path_len_all[te], rcfg_s)
    return horizon_and_post_onset_errors(preg, b["truth"][te], b["onset"][te], dt=dt)


def run_pinns_w39_shard(
    b: dict,
    seed_list: list[int],
    epochs_w38: int,
    epochs_hist: int,
    device: torch.device,
) -> dict[str, np.ndarray]:
    dt, n, tf = 0.1, len(b["hist"]), b["truth"].shape[1]
    gd, grp_arr, jac_g = b["gd"], b["grp"], b["jac"]
    groups = sorted(set(grp_arr.tolist()))
    g_to_id = {g: i for i, g in enumerate(groups)}
    grp_id_t = torch.tensor([g_to_id[g] for g in grp_arr.tolist()], dtype=torch.long, device=device)
    fut_s_np = gd["fut_s"].detach().cpu().numpy()
    cor_xy = gd["pose_vec_world"][:, -1, 0].detach().cpu().numpy()
    path_len_all = np.linalg.norm(np.diff(b["hist"], axis=1), axis=-1).sum(axis=1)
    cv_world = b["hist"][:, -1:, :] + ((b["hist"][:, -1] - b["hist"][:, -2]) / dt)[:, None, :] * fut_s_np[:, :, None]
    obs_all = compute_pose_trust_observables(b["hist"], gd["pose_vec_world"].cpu().numpy(), gd["m_pose"].cpu().numpy(), b["bbox"][:, :, 3].numpy())
    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(b["kpts"].to(device), b["bbox"].to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
        feat20 = build_conditioned_precursor_features(gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"], gd["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"])

    jcfg_by_held = {}
    for held in groups:
        tr_g = torch.from_numpy(np.flatnonzero(grp_arr != held)).to(device)
        jcfg_by_held[str(held)] = calibrate_source_deocc_jump_params(
            gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g],
            jac_g[tr_g], gd["bbox_h"][tr_g], gd["ank_conf"][tr_g], grp_id_t[tr_g],
        )

    err_s = {nm: np.zeros((len(seed_list), n, 6), dtype=np.float64) for nm in W39_MODELS}
    t0 = time.perf_counter()
    for si, seed in enumerate(seed_list):
        for held in groups:
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_g, tr_g = torch.from_numpy(te).to(device), torch.from_numpy(tr).to(device)
            m_w29 = fit_pcr6_arm_fold(seed, True, True, True, grp_arr, gd, sc, jac_g, tr, 128, epochs_hist, 1.8e-3, device)
            with torch.inference_mode():
                p_w29 = _fwd_pcr6(m_w29, gd, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()
            err_s["W29_PCR6_Full_Slot0"][si, te] = horizon_and_post_onset_errors(p_w29, b["truth"][te], b["onset"][te], dt=dt)
            err_s["W35_UD_SCPA_Full_OOFRegime"][si, te] = _eval_w35_ud_oof_fold(
                seed, b, gd, sc, feat20, jac_g, grp_arr, grp_id_t, jcfg_by_held[str(held)],
                cv_world, cor_xy, fut_s_np, path_len_all, tr, te, epochs_hist, device,
            )

            rcfg = calibrate_source_rimm_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], grp_arr[tr])
            with torch.inference_mode():
                pk_te = b["hist"][te, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g], **rcfg)["disp_world"].cpu().numpy()
                pk_tr = b["hist"][tr, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **rcfg)["disp_world"].cpu().numpy()
            err_s["VN_RIMM_Kinematic"][si, te] = horizon_and_post_onset_errors(pk_te, b["truth"][te], b["onset"][te], dt=dt)

            m_np = fit_rimm_scpa_swa_fold(seed, False, True, rcfg, grp_arr, gd, sc, jac_g, tr, 128, epochs_w38, 1.8e-3, device)
            m_po = fit_rimm_scpa_swa_fold(seed, True, True, rcfg, grp_arr, gd, sc, jac_g, tr, 128, epochs_w38, 1.8e-3, device)
            with torch.inference_mode():
                p_np_ind = _fwd_rimm(m_np, gd, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()
                ot = _fwd_rimm(m_po, gd, sc, jac_g, te_g)
                pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
                p_same_np = _fwd_rimm_nopose(m_po, gd, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()
            err_s["RIMM_SCPA_SeparateTrain_NoPose_Slot0"][si, te] = horizon_and_post_onset_errors(p_np_ind, b["truth"][te], b["onset"][te], dt=dt)
            err_s["RIMM_SCPA_SamePred_NoPose_Slot0"][si, te] = horizon_and_post_onset_errors(p_same_np, b["truth"][te], b["onset"][te], dt=dt)
            err_s["RIMM_SCPA_Full_Slot0"][si, te] = horizon_and_post_onset_errors(pwt[:, 0], b["truth"][te], b["onset"][te], dt=dt)

            src_gs = sorted(set(grp_arr[tr].tolist()))
            oof_ml, oof_cal, oof_pk, oof_snp = np.zeros((len(tr), 6)), np.zeros((len(tr), 5)), np.zeros((len(tr), 6, tf, 2)), np.zeros((len(tr), tf, 2))
            for gv in src_gs:
                vml = grp_arr[tr] == gv; itr, iva = tr[~vml], tr[vml]
                iva_g, itr_g = torch.from_numpy(iva).to(device), torch.from_numpy(itr).to(device)
                mi = fit_rimm_scpa_swa_fold(seed + 19, True, True, rcfg, grp_arr, gd, sc, jac_g, itr, 128, max(16, epochs_w38 // 2), 1.8e-3, device)
                with torch.inference_mode():
                    oo, otr = _fwd_rimm(mi, gd, sc, jac_g, iva_g), _fwd_rimm(mi, gd, sc, jac_g, itr_g)
                    oof_ml[vml], oof_pk[vml] = oo["logits"].cpu().numpy(), oo["paths"].cpu().numpy()
                    oof_snp[vml] = _fwd_rimm_nopose(mi, gd, sc, jac_g, iva_g)["paths"][:, 0].cpu().numpy()
                chi = _fit_cond_precursor_head(seed + 19, feat20, otr["act_logits"].detach(), gd["y_act"][itr_g], gd["valid_act"][itr_g], itr, device)
                with torch.inference_mode():
                    oof_cal[vml] = chi(feat20[iva_g], oo["act_logits"]).cpu().numpy()

            pt_rules = fit_source_pose_trust_rules(cv_world[tr], oof_snp, oof_pk[:, 0], b["truth"][tr], _sub_obs(obs_all, tr), grp_arr[tr])
            p_ft, _ = apply_foot_turn_pose_trust(p_same_np, pwt[:, 0], _sub_obs(obs_all, te), pt_rules["foot_turn_pose"])
            err_s["RIMM_SCPA_FootTurn_Slot0"][si, te] = horizon_and_post_onset_errors(p_ft, b["truth"][te], b["onset"][te], dt=dt)

            med_st = float(np.median(b["onset"][tr][b["ya"][tr, 0], 0]) * dt) if b["ya"][tr, 0].any() else 0.7
            st_o, sp_o = build_delayed_onset_start_stop_candidates(b["hist"][tr], cor_xy[tr], np.full(len(tr), med_st), fut_s_np[tr], dt_obs=dt)
            oof_a = oof_pk.copy(); oof_a[:, 1], oof_a[:, 2] = st_o, sp_o
            cc = fit_strict_source_platt_and_slot_selector(oof_ml, oof_cal, oof_a, b["truth"][tr], b["ya"][tr], b["va"][tr])
            pco = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
            ixo = select_medoid_expected_ade(oof_a, oof_ml, pco, b["va"][tr], beta=max(float(cc["beta"]), 0.15))
            rcfg_s = fit_site_balanced_pcr6_oof_selector(pk_tr, oof_pk[:, 0], oof_a[np.arange(len(tr)), ixo], b["truth"][tr], path_len_all[tr], grp_arr[tr])
            with torch.inference_mode():
                otrf = _fwd_rimm(m_po, gd, sc, jac_g, tr_g)
            chf = _fit_cond_precursor_head(seed, feat20, otrf["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr, device)
            with torch.inference_mode():
                cal_te = chf(feat20[te_g], ot["act_logits"]).cpu().numpy()
            stt, spt = build_delayed_onset_start_stop_candidates(b["hist"][te], cor_xy[te], np.full(len(te), med_st), fut_s_np[te], dt_obs=dt)
            pwa = pwt.copy(); pwa[:, 1], pwa[:, 2] = stt, spt; pwa[:, 0] = p_ft
            pct = 1.0 / (1.0 + np.exp(-np.clip(cal_te * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
            ixt = select_medoid_expected_ade(pwa, lgt, pct, b["va"][te], beta=max(float(cc["beta"]), 0.15))
            p_top1 = apply_ekr6_regime_selector(pk_te, p_ft, pwa[np.arange(len(te)), ixt], path_len_all[te], rcfg_s)
            err_s["RIMM_SCPA_Top1_CondMedoid"][si, te] = horizon_and_post_onset_errors(p_top1, b["truth"][te], b["onset"][te], dt=dt)
        print(f"[Wave 39A PINNS Shard] seed={seed} ({si+1}/{len(seed_list)}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return {f"perr__{k}": v for k, v in err_s.items()}


def audit_core74_obs_vs_future(b: dict, err_cv: np.ndarray, em: dict[str, np.ndarray]) -> dict:
    """Disentangle 5-frame observation-window displacement [-0.4s, 0] from future 3-second displacement (0, 3s] on core_74."""
    m74 = b["strata"]["core_explicit_short_phys_lt0p5m"]
    hist74, truth74 = b["hist"][m74], b["truth"][m74]
    obs_path = np.linalg.norm(np.diff(hist74, axis=1), axis=-1).sum(axis=1)
    obs_net = np.linalg.norm(hist74[:, -1] - hist74[:, 0], axis=-1)
    obs_last_spd = np.linalg.norm(hist74[:, -1] - hist74[:, -2], axis=-1) / 0.1
    fut_max_disp = np.linalg.norm(truth74 - hist74[:, -1:, :], axis=-1).max(axis=-1)
    ya_start = b["ya"][m74, 0] & b["va"][m74, 0]

    bins = {
        "obs_near_stationary_path_lt_0p10m": obs_path < 0.10,
        "obs_very_slow_path_0p10_to_0p25m": (obs_path >= 0.10) & (obs_path < 0.25),
        "obs_moderate_slow_path_0p25_to_0p50m": obs_path >= 0.25,
        "obs_net_disp_lt_0p10m": obs_net < 0.10,
        "obs_net_disp_lt_0p25m": obs_net < 0.25,
        "fut3s_max_disp_lt_0p25m": fut_max_disp < 0.25,
        "fut3s_max_disp_ge_0p25m": fut_max_disp >= 0.25,
    }
    sub_err = {}
    for bnm, bm in bins.items():
        idx_global = np.flatnonzero(m74)[bm]
        sub_err[bnm] = {
            "n_windows": int(bm.sum()),
            "n_fut3s_ge_0p25m": int((fut_max_disp[bm] >= 0.25).sum()),
            "n_labeled_start": int(ya_start[bm].sum()),
            "obs_path_mean_m": float(obs_path[bm].mean()) if bm.any() else 0.0,
            "fut3s_max_disp_mean_m": float(fut_max_disp[bm].mean()) if bm.any() else 0.0,
            "pooled_ade1_m": {
                "Last2_CV": float(err_cv[idx_global, 0].mean()) if len(idx_global) else 0.0,
                "RIMM_SCPA_SamePred_NoPose_Slot0": float(em["RIMM_SCPA_SamePred_NoPose_Slot0"][idx_global, 0].mean()) if len(idx_global) else 0.0,
                "RIMM_SCPA_FootTurn_Slot0": float(em["RIMM_SCPA_FootTurn_Slot0"][idx_global, 0].mean()) if len(idx_global) else 0.0,
                "RIMM_SCPA_Top1_CondMedoid": float(em["RIMM_SCPA_Top1_CondMedoid"][idx_global, 0].mean()) if len(idx_global) else 0.0,
            },
        }
    return {
        "n_core74": int(m74.sum()),
        "obs_5frame_path_quantiles_m": {q: float(np.quantile(obs_path, fq)) for q, fq in (("min", 0.0), ("p25", 0.25), ("median", 0.50), ("p75", 0.75), ("max", 1.0))},
        "obs_last_step_speed_median_mps": float(np.median(obs_last_spd)),
        "fut3s_max_disp_quantiles_m": {q: float(np.quantile(fut_max_disp, fq)) for q, fq in (("min", 0.0), ("p25", 0.25), ("median", 0.50), ("p75", 0.75), ("max", 1.0))},
        "n_labeled_start_in_core74": int(ya_start.sum()),
        "subgroups": sub_err,
    }


def summarize_pinns_w39(b: dict, merged: dict[str, np.ndarray]) -> dict:
    dt, grp_arr, unit_arr = 0.1, b["grp"], b["unit"]
    groups = sorted(set(grp_arr.tolist()))
    fut_s_np = b["gd"]["fut_s"].detach().cpu().numpy()
    cv_world = b["hist"][:, -1:, :] + ((b["hist"][:, -1] - b["hist"][:, -2]) / dt)[:, None, :] * fut_s_np[:, :, None]
    err_cv = horizon_and_post_onset_errors(cv_world, b["truth"], b["onset"], dt=dt)
    gt_disp3s = np.linalg.norm(b["truth"] - b["hist"][:, -1:, :], axis=-1).max(axis=-1)
    strata = {**b["strata"], "true_standing_gt_lt0p25m": gt_disp3s < 0.25}
    em = {nm: merged[f"perr__{nm}"].mean(axis=0) for nm in W39_MODELS}
    k6 = ("ade1_full_m", "fde1_full_m", "ade1_trig_0p5s_m", "ade1_trig_1p0s_m", "ade1_post_onset_0p5s_m", "ade1_post_onset_1p0s_m")
    _eq = lambda a6, m: {k: float(np.mean([a6[m & (grp_arr == g)].mean(axis=0) for g in groups if np.any(m & (grp_arr == g))], axis=0)[j]) for j, k in enumerate(k6)}
    _pl = lambda a6, m: {k: float(a6[m].mean(axis=0)[j]) for j, k in enumerate(k6)}
    _pr = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"group_equal": safe_site_clip_ci(d2[m], grp_arr[m], unit_arr[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], unit_arr[m])}

    out = {}
    for snm, msk in strata.items():
        if not msk.any():
            continue
        out[snm] = {
            "n_windows": int(msk.sum()),
            "models_group_equal": {"Last2_CV": _eq(err_cv, msk), **{nm: _eq(em[nm], msk) for nm in W39_MODELS}},
            "models_pooled_window_weighted": {"Last2_CV": _pl(err_cv, msk), **{nm: _pl(em[nm], msk) for nm in W39_MODELS}},
            "paired_ci": {
                "rimm_top1_condmedoid_minus_CV": _pr(em["RIMM_SCPA_Top1_CondMedoid"][:, :2] - err_cv[:, :2], msk),
                "rimm_top1_condmedoid_minus_w35_ud_oof": _pr(em["RIMM_SCPA_Top1_CondMedoid"][:, :2] - em["W35_UD_SCPA_Full_OOFRegime"][:, :2], msk),
                "rimm_footturn_minus_w29_pcr6_slot0": _pr(em["RIMM_SCPA_FootTurn_Slot0"][:, :2] - em["W29_PCR6_Full_Slot0"][:, :2], msk),
                "rimm_top1_condmedoid_minus_w29_pcr6_slot0": _pr(em["RIMM_SCPA_Top1_CondMedoid"][:, :2] - em["W29_PCR6_Full_Slot0"][:, :2], msk),
                "rimm_full_minus_same_pred_nopose": _pr(em["RIMM_SCPA_Full_Slot0"][:, :2] - em["RIMM_SCPA_SamePred_NoPose_Slot0"][:, :2], msk),
                "rimm_footturn_minus_same_pred_nopose": _pr(em["RIMM_SCPA_FootTurn_Slot0"][:, :2] - em["RIMM_SCPA_SamePred_NoPose_Slot0"][:, :2], msk),
                "rimm_full_minus_separate_train_nopose": _pr(em["RIMM_SCPA_Full_Slot0"][:, :2] - em["RIMM_SCPA_SeparateTrain_NoPose_Slot0"][:, :2], msk),
                "rimm_footturn_minus_separate_train_nopose": _pr(em["RIMM_SCPA_FootTurn_Slot0"][:, :2] - em["RIMM_SCPA_SeparateTrain_NoPose_Slot0"][:, :2], msk),
            },
        }
    return {"n_windows": len(b["hist"]), "strata": out, "core74_obs_vs_future_audit": audit_core74_obs_vs_future(b, err_cv, em)}


JRDB_W39_MODELS = (
    "VN_RIMM_Kinematic",
    "RIMM_SCPA_SeparateTrain_NoPose_Slot0",
    "RIMM_SCPA_SamePred_NoPose_Slot0",
    "RIMM_SCPA_Full_Slot0",
    "RIMM_SCPA_FootTurn_Slot0",
)


def run_jrdb_w39_shard(data: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    tr_ids, te_ids = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    n_te, tf = len(te_ids), truth_np.shape[1]
    t_steps = np.arange(1, tf + 1, dtype=np.float64)[None, :, None] * 0.4
    cv_all = hist_np[:, -1:, :] + ((hist_np[:, -1:] - hist_np[:, -2:-1]) / 0.4) * t_steps
    gd = {k: data[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd["obs_dt"] = torch.full((len(hist_np), 1), 0.4, dtype=torch.float64, device=device)
    gd["fut_s"] = torch.arange(1, tf + 1, dtype=torch.float64, device=device)[None].expand(len(hist_np), -1) * 0.4
    gd["y_act"], gd["valid_act"] = torch.from_numpy(ya_np).to(device), torch.from_numpy(va_np).to(device)
    tr_g, te_g = torch.from_numpy(tr_ids).to(device), torch.from_numpy(te_ids).to(device)
    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    rcfg = calibrate_source_rimm_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], data["location"][tr_ids])
    obs_all = compute_pose_trust_observables(hist_np, data["pose_vec_world"].numpy(), data["m_pose"].numpy(), data["boxes_2d"][:, :, 3])
    with torch.inference_mode():
        pk_te = hist_np[te_ids, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g], **rcfg)["disp_world"].cpu().numpy()
    err_s = {nm: np.zeros((len(seed_list), n_te, 6), dtype=np.float64) for nm in JRDB_W39_MODELS}
    locs_tr = sorted(set(data["location"][tr_ids].tolist()))

    for si, sd in enumerate(seed_list):
        err_s["VN_RIMM_Kinematic"][si] = horizon_and_post_onset_errors(pk_te, truth_np[te_ids], on_np[te_ids], dt=0.4)
        m_np = fit_rimm_scpa_swa_fold(sd, False, False, rcfg, data["location"], gd, sc, None, tr_ids, 96, epochs, 1.8e-3, device)
        m_po = fit_rimm_scpa_swa_fold(sd, True, False, rcfg, data["location"], gd, sc, None, tr_ids, 96, epochs, 1.8e-3, device)
        with torch.inference_mode():
            p_np_ind = _fwd_rimm(m_np, gd, sc, None, te_g)["paths"][:, 0].cpu().numpy()
            ot = _fwd_rimm(m_po, gd, sc, None, te_g)
            pwt = ot["paths"].cpu().numpy()
            p_snp = _fwd_rimm_nopose(m_po, gd, sc, None, te_g)["paths"][:, 0].cpu().numpy()
        err_s["RIMM_SCPA_SeparateTrain_NoPose_Slot0"][si] = horizon_and_post_onset_errors(p_np_ind, truth_np[te_ids], on_np[te_ids], dt=0.4)
        err_s["RIMM_SCPA_SamePred_NoPose_Slot0"][si] = horizon_and_post_onset_errors(p_snp, truth_np[te_ids], on_np[te_ids], dt=0.4)
        err_s["RIMM_SCPA_Full_Slot0"][si] = horizon_and_post_onset_errors(pwt[:, 0], truth_np[te_ids], on_np[te_ids], dt=0.4)

        oof_pk, oof_snp = np.zeros((len(tr_ids), tf, 2)), np.zeros((len(tr_ids), tf, 2))
        for lv in locs_tr:
            vml = data["location"][tr_ids] == lv; itr, iva = tr_ids[~vml], tr_ids[vml]
            if len(itr) == 0:
                continue
            iva_g = torch.from_numpy(iva).to(device)
            mi = fit_rimm_scpa_swa_fold(sd + 29, True, False, rcfg, data["location"], gd, sc, None, itr, 96, max(14, epochs // 2), 1.8e-3, device)
            with torch.inference_mode():
                oof_pk[vml] = _fwd_rimm(mi, gd, sc, None, iva_g)["paths"][:, 0].cpu().numpy()
                oof_snp[vml] = _fwd_rimm_nopose(mi, gd, sc, None, iva_g)["paths"][:, 0].cpu().numpy()
        pt_r = fit_source_pose_trust_rules(cv_all[tr_ids], oof_snp, oof_pk, truth_np[tr_ids], _sub_obs(obs_all, tr_ids), data["location"][tr_ids])
        p_ft, _ = apply_foot_turn_pose_trust(p_snp, pwt[:, 0], _sub_obs(obs_all, te_ids), pt_r["foot_turn_pose"])
        err_s["RIMM_SCPA_FootTurn_Slot0"][si] = horizon_and_post_onset_errors(p_ft, truth_np[te_ids], on_np[te_ids], dt=0.4)
    return {f"jerr__{k}": v for k, v in err_s.items()}


def summarize_jrdb_w39(data: dict, merged: dict[str, np.ndarray]) -> dict:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    te_ids = np.flatnonzero(is_b)
    n_te, tf = len(te_ids), truth_np.shape[1]
    t_steps = np.arange(1, tf + 1, dtype=np.float64)[None, :, None] * 0.4
    cv_te = hist_np[te_ids, -1:, :] + ((hist_np[te_ids, -1:] - hist_np[te_ids, -2:-1]) / 0.4) * t_steps
    err_cv = horizon_and_post_onset_errors(cv_te, truth_np[te_ids], on_np[te_ids], dt=0.4)
    em = {nm: merged[f"jerr__{nm}"].mean(axis=0) for nm in JRDB_W39_MODELS}
    sc_te, act_te = data["scene"][te_ids], data["actors"][te_ids]
    disp_te = np.linalg.norm(hist_np[te_ids, 1] - hist_np[te_ids, 0], axis=-1)
    gt_d = np.linalg.norm(truth_np[te_ids] - hist_np[te_ids, -1:, :], axis=-1).max(axis=-1)
    turn_te = (ya_np[te_ids, 2] & va_np[te_ids, 2]) | (ya_np[te_ids, 3] & va_np[te_ids, 3])
    strata = {
        "all_blind_windows": np.ones(n_te, bool),
        "blind_turn_active_maneuvers": turn_te,
        "blind_deocc_lowdisp_lt0p5m": data["e_true"][te_ids] & (disp_te < 0.50),
        "blind_true_standing_gt_lt0p25m": gt_d < 0.25,
    }
    scenes = sorted(set(sc_te.tolist()))
    k6 = ("ade1_full_m", "fde1_full_m", "ade_early1s_m", "fde_1s_m", "post_onset_0p5s_err_m", "post_onset_1p0s_err_m")
    _eq = lambda a, m: {k: float(np.mean([a[m & (sc_te == s)].mean(0) for s in scenes if np.any(m & (sc_te == s))], 0)[j]) for j, k in enumerate(k6)}
    _pl = lambda a, m: {k: float(a[m].mean(0)[j]) for j, k in enumerate(k6)}
    _pr = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"scene_equal": _loc_bootstrap_ci(d2[m], sc_te[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], act_te[m])}
    out_s = {}
    for snm, msk in strata.items():
        if msk.any():
            out_s[snm] = {
                "n_windows": int(msk.sum()),
                "models_scene_equal": {"Last2_CV": _eq(err_cv, msk), **{nm: _eq(em[nm], msk) for nm in JRDB_W39_MODELS}},
                "models_pooled_window_weighted": {"Last2_CV": _pl(err_cv, msk), **{nm: _pl(em[nm], msk) for nm in JRDB_W39_MODELS}},
                "paired_ci": {
                    "vn_rimm_kinematic_minus_CV": _pr(em["VN_RIMM_Kinematic"][:, :2] - err_cv[:, :2], msk),
                    "rimm_full_minus_same_pred_nopose": _pr(em["RIMM_SCPA_Full_Slot0"][:, :2] - em["RIMM_SCPA_SamePred_NoPose_Slot0"][:, :2], msk),
                    "rimm_footturn_minus_same_pred_nopose": _pr(em["RIMM_SCPA_FootTurn_Slot0"][:, :2] - em["RIMM_SCPA_SamePred_NoPose_Slot0"][:, :2], msk),
                    "rimm_full_minus_separate_train_nopose": _pr(em["RIMM_SCPA_Full_Slot0"][:, :2] - em["RIMM_SCPA_SeparateTrain_NoPose_Slot0"][:, :2], msk),
                    "rimm_footturn_minus_separate_train_nopose": _pr(em["RIMM_SCPA_FootTurn_Slot0"][:, :2] - em["RIMM_SCPA_SeparateTrain_NoPose_Slot0"][:, :2], msk),
                },
            }
    return {"n_blind_windows": n_te, "strata": out_s}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta-dir", type=Path, required=True)
    ap.add_argument("--pose-npz", type=Path, required=True)
    ap.add_argument("--joint-zip", type=Path, required=True)
    ap.add_argument("--causal-map-bin", type=Path, required=True)
    ap.add_argument("--video-cache-dir", type=Path, default=Path("/tmp/w39_vids"))
    ap.add_argument("--explicit-audit-json", type=Path, default=Path("data/annotations/pinns_explicit_241_visual_audit.json"))
    ap.add_argument("--wave24-labels-json", type=Path, default=Path("data/annotations/pinns_blind_raw_video_emergence_labels.json"))
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--jrdb-zip-path", type=Path, default=None)
    ap.add_argument("--prereg-json", type=Path, default=Path("data/annotations/wave36_blind_holdout_preregistration.json"))
    ap.add_argument("--epochs-w38", type=int, default=36)
    ap.add_argument("--epochs-hist", type=int, default=34)
    ap.add_argument("--jrdb-epochs", type=int, default=30)
    ap.add_argument("--seeds", type=str, default="42,1024,2025,3407,4096")
    ap.add_argument("--shard-out", type=Path, default=None)
    ap.add_argument("--merge-shards", type=Path, nargs="*", default=None)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/wave39_ground_audit_closure"))
    ap.add_argument("--zip-out", type=Path, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    b_pinns = _load_pinns_bundle(args, device)
    b_pinns["gd"]["bbox_h"] = b_pinns["bbox"][:, :, 3].to(device)
    b_pinns["gd"]["ank_conf"] = (0.5 * (b_pinns["kpts"][:, :, 15, 2] + b_pinns["kpts"][:, :, 16, 2])).clamp(0.0, 1.0).to(device)
    j_data, _ = load_jrdb_train10_and_blind3(args.repo_root)
    seed_list = [int(s) for s in args.seeds.split(",") if s.strip()]

    if args.shard_out is not None:
        args.shard_out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.shard_out,
            **run_pinns_w39_shard(b_pinns, seed_list, args.epochs_w38, args.epochs_hist, device),
            **run_jrdb_w39_shard(j_data, seed_list, args.jrdb_epochs, device),
        )
        return

    merged = (
        {k: np.concatenate([np.load(p)[k] for p in args.merge_shards], axis=0) for k in np.load(args.merge_shards[0]).files}
        if args.merge_shards
        else {
            **run_pinns_w39_shard(b_pinns, seed_list, args.epochs_w38, args.epochs_hist, device),
            **run_jrdb_w39_shard(j_data, seed_list, args.jrdb_epochs, device),
        }
    )
    summary = {
        "experiment": "wave39_ground_audit_closure",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "seeds": list(SEEDS) if args.merge_shards else seed_list,
        "pinns_audit_closure": summarize_pinns_w39(b_pinns, merged),
        "jrdb_untouched_blind_audit_closure": summarize_jrdb_w39(j_data, merged),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sp = args.out_dir / "summary.json"
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    hp = args.out_dir / "sha256.json"
    hp.write_text(json.dumps({"summary.json": hashlib.sha256(sp.read_bytes()).hexdigest()}, indent=2), encoding="utf-8")
    if args.zip_out is not None:
        args.zip_out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(sp, arcname="summary.json")
            zf.write(hp, arcname="sha256.json")


if __name__ == "__main__":
    main()
