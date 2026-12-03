"""Wave 40A: Single-Version Master Table, Frozen-Model 5-Frame CV Selector, & Post-Roadmap Horizon Blend (5 Seeds)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from scripts.run_imptc_and_dair_o2_full_external import ensure_imptc_sample, load_imptc_with_neighbors
from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci, safe_site_clip_ci
from scripts.run_wave19_dut_imptc_conflict_and_conformal_5seed import ROT5, adapt_imptc_cohort, load_dut_graph_cohort
from scripts.run_wave23_pinns_video_audit_and_6slot_ranker import _fit_cond_precursor_head
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave29_pinns_pcr6_emergence import SEEDS, _fwd_pcr6, fit_pcr6_arm_fold
from scripts.run_wave34_pinns_aid_scpa_fast import _load_pinns_bundle
from scripts.run_wave36_jrdb_untouched_blind_holdout import load_jrdb_train10_and_blind3
from scripts.run_wave38_rimm_scpa_ground_benchmarks import (
    _fwd_rimm,
    _fwd_rimm_nopose,
    _pad_nbr12,
    _sub_obs,
    fit_rimm_scpa_swa_fold,
)
from src.models.apa_precursor_leadtime import build_delayed_onset_start_stop_candidates
from src.models.cond_precursor_ranker import build_conditioned_precursor_features, select_medoid_expected_ade
from src.models.cv_fallback_selector import (
    apply_horizon_adaptive_cv_blend,
    apply_three_signal_cv_selector,
    compute_five_point_ols_cv,
    compute_last2_cv,
    compute_three_observable_cv_signals,
    fit_oof_horizon_adaptive_cv_blend,
    fit_oof_three_signal_cv_selector,
)
from src.models.emergence_kalman_residual_6slot import (
    apply_ekr6_regime_selector,
    compute_split_anatomical_covisibility,
)
from src.models.emergence_maneuver_6slot import (
    fit_strict_source_platt_and_slot_selector,
    horizon_and_post_onset_errors,
)
from src.models.passivity_ray_pcr6 import fit_site_balanced_pcr6_oof_selector
from src.models.pose_trust_gate import (
    apply_foot_turn_pose_trust,
    compute_pose_trust_observables,
    fit_source_pose_trust_rules,
)
from src.models.rimm_ah_scpa import calibrate_source_rimm_params, compute_von_neumann_rimm_anchor

W40_ARMS = (
    "VN_RIMM_Kinematic",
    "W29_PCR6_Full_Slot0",
    "SeparateTrain_NoPose_Slot0",
    "SameWeight_PoseOff_Slot0",
    "Primary_FootTurn_Slot0",
    "SameWeight_PoseOff_Top1",
    "Primary_Top1_CondMedoid",
    "Selector_5Frame_Last2CV",
    "Selector_5Frame_5PtCV",
    "Selector_VelOnly_Last2CV",
    "Selector_JointOnly_Last2CV",
    "Selector_VehOnly_Last2CV",
    "HorizonBlend_5Frame_Last2CV",
    "HorizonBlend_5Frame_5PtCV",
)


def _sub_sig(sig: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[idx] for k, v in sig.items()}


def _load_pinns_bundle_w40(args: argparse.Namespace, device: torch.device) -> dict:
    if args.causal_map_bin is not None and args.causal_map_bin.is_file():
        return _load_pinns_bundle(args, device)
    import tempfile
    from scripts.benchmark_heldout_sites import load_site_windows
    from scripts.ppt_mainline_o2_models import build_ground_pose_o2_inputs, fit_pinns_ground_homography
    from scripts.run_emergence_and_action_sensitivity import build_emergence_masks
    from scripts.run_unified_o2_full_gpu_benchmark import load_unified_cohort
    from scripts.run_wave23_pinns_video_audit_and_6slot_ranker import blind_pinns_homography_and_raw_video_audit
    from src.models.emergence_maneuver_6slot import compute_action_labels_with_onset
    from src.models.ray_kalman_and_cusum import compute_homography_jacobian_world

    base = load_unified_cohort(args.meta_dir, args.pose_npz, args.joint_zip)
    groups_raw, _, _ = load_site_windows(args.meta_dir)
    rows = [r for s in sorted(groups_raw) for r in groups_raw[s]]
    keys = [(str(r.clip), int(r.person_id), int(r.t0)) for r in rows]
    n = len(rows)
    with np.load(args.pose_npz, allow_pickle=False) as pz:
        ord_map = {k: i for i, k in enumerate(zip(pz["clip"].tolist(), pz["person_id"].tolist(), pz["t0"].tolist()))}
        ids = [ord_map[k] for k in keys]
        kpts_f64 = torch.from_numpy(pz["hist_kpts"][ids].copy())
        bbox_f64 = torch.from_numpy(pz["hist_bbox"][ids].copy())
        kpts_t, bbox_t = kpts_f64.to(torch.float32), bbox_f64.to(torch.float32)
    h_mats, y_sums = np.zeros((n, 3, 3), dtype=np.float64), np.zeros(n, dtype=np.float64)
    for c in sorted({r.clip for r in rows}):
        hm, ys = fit_pinns_ground_homography(json.loads((args.meta_dir / "videos" / c.rsplit("_", 1)[0] / "calib.json").read_text()))
        for i in [idx for idx, r in enumerate(rows) if r.clip == c]:
            h_mats[i], y_sums[i] = hm, ys
    hm_t, ys_t = torch.from_numpy(h_mats), torch.from_numpy(y_sums)
    gp = build_ground_pose_o2_inputs(base["history"], kpts_f64, bbox_f64, hm_t, ys_t)
    emg_masks = build_emergence_masks(args.meta_dir, base)
    dp = {**base, **gp, "strata": dict(emg_masks)}
    jac_t = compute_homography_jacobian_world(bbox_t, hm_t, ys_t).to(device)
    hist_np, truth_np = dp["history"].numpy(), dp["truth"].numpy()
    hm5, fm30 = np.ones(5, dtype=np.float32), np.ones(30, dtype=np.float32)
    ya_p, va_p, on_p = np.zeros((n, 5), dtype=bool), np.zeros((n, 5), dtype=bool), np.full((n, 5), -1, dtype=np.int64)
    for i in range(n):
        ya_p[i], va_p[i], on_p[i] = compute_action_labels_with_onset(hist_np[i] - hist_np[i, -1:], hm5, truth_np[i] - hist_np[i, -1:], fm30, dt=0.1)
    exp_labels = json.loads(args.explicit_audit_json.read_text(encoding="utf-8"))["labels"]
    with tempfile.TemporaryDirectory() as td:
        exp_flat = Path(td) / "exp_flat.json"; exp_flat.write_text(json.dumps(exp_labels), encoding="utf-8")
        cen_w24 = blind_pinns_homography_and_raw_video_audit(args.meta_dir, args.pose_npz, dp, args.video_cache_dir, None, args.wave24_labels_json)
        cen_exp = blind_pinns_homography_and_raw_video_audit(args.meta_dir, args.pose_npz, dp, args.video_cache_dir, None, exp_flat)
    act_m = (ya_p[:, :4] & va_p[:, :4]).any(axis=1)
    turn_m = (ya_p[:, 2] & va_p[:, 2]) | (ya_p[:, 3] & va_p[:, 3])
    e_exp, e_w24, fs323 = cen_exp["e_phys_all"], cen_w24["e_phys_all"], dp["strata"]["first_short_323"]
    strata = {"all_1482": np.ones(n, dtype=bool), "explicit_phys_emergence_118": e_exp, "explicit_matched_visible_ctrl_118": cen_exp["matched_visible_ctrl"], "core_explicit_short_phys_lt0p5m": fs323 & e_exp, "core_wave24_short_phys_86": fs323 & e_w24, "explicit_phys_emergence_active_maneuvers": e_exp & act_m, "explicit_phys_emergence_turn_only": e_exp & turn_m, "first_short_323": fs323}
    gd = {k: dp[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd["obs_dt"] = torch.full((n, 4), 0.1, dtype=torch.float64, device=device)
    gd["fut_s"] = torch.arange(1, 31, dtype=torch.float64, device=device)[None].expand(n, -1) * 0.1
    gd["y_act"], gd["valid_act"] = torch.from_numpy(ya_p).to(device), torch.from_numpy(va_p).to(device)
    return {"grp": dp["site"], "unit": dp["clip"], "gd": gd, "kpts": kpts_t, "bbox": bbox_t, "jac": jac_t, "hist": hist_np, "truth": truth_np, "ya": ya_p, "va": va_p, "onset": on_p, "strata": strata}


def run_pinns_w40_shard(
    b: dict, seed_list: list[int], epochs: int, epochs_w29: int, device: torch.device
) -> dict[str, np.ndarray]:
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
    gd_zero_pose = {**gd, "m_pose": torch.zeros_like(gd["m_pose"])}
    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(
            b["kpts"].to(device), b["bbox"].to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"]
        )
        feat20 = build_conditioned_precursor_features(
            gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"],
            gd["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"],
        )
        feat20_np = build_conditioned_precursor_features(
            gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"],
            gd_zero_pose["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"],
        )

    err_s = {nm: np.zeros((len(seed_list), n, 6), dtype=np.float64) for nm in W40_ARMS}
    uf_l2_s = np.zeros((len(seed_list), n), dtype=np.float64)
    uf_5p_s = np.zeros((len(seed_list), n), dtype=np.float64)
    t0 = time.perf_counter()

    for si, seed in enumerate(seed_list):
        for held in groups:
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_g, tr_g = torch.from_numpy(te).to(device), torch.from_numpy(tr).to(device)

            m_w29 = fit_pcr6_arm_fold(seed, True, True, True, grp_arr, gd, sc, jac_g, tr, 128, epochs_w29, 1.8e-3, device)
            with torch.inference_mode():
                p_w29 = _fwd_pcr6(m_w29, gd, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()
            err_s["W29_PCR6_Full_Slot0"][si, te] = horizon_and_post_onset_errors(p_w29, b["truth"][te], b["onset"][te], dt=dt)

            rcfg = calibrate_source_rimm_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], grp_arr[tr])
            with torch.inference_mode():
                pk_te = b["hist"][te, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g], **rcfg)["disp_world"].cpu().numpy()
                pk_tr = b["hist"][tr, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **rcfg)["disp_world"].cpu().numpy()
            err_s["VN_RIMM_Kinematic"][si, te] = horizon_and_post_onset_errors(pk_te, b["truth"][te], b["onset"][te], dt=dt)

            m_np = fit_rimm_scpa_swa_fold(seed, False, True, rcfg, grp_arr, gd, sc, jac_g, tr, 128, epochs, 1.8e-3, device)
            m_po = fit_rimm_scpa_swa_fold(seed, True, True, rcfg, grp_arr, gd, sc, jac_g, tr, 128, epochs, 1.8e-3, device)
            with torch.inference_mode():
                p_np_ind = _fwd_rimm(m_np, gd, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()
                ot = _fwd_rimm(m_po, gd, sc, jac_g, te_g)
                ot_np = _fwd_rimm(m_po, gd_zero_pose, sc, jac_g, te_g)
                pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
                pwt_np, lgt_np = ot_np["paths"].cpu().numpy(), ot_np["logits"].cpu().numpy()
                p_same_np = pwt_np[:, 0]
            err_s["SeparateTrain_NoPose_Slot0"][si, te] = horizon_and_post_onset_errors(p_np_ind, b["truth"][te], b["onset"][te], dt=dt)
            err_s["SameWeight_PoseOff_Slot0"][si, te] = horizon_and_post_onset_errors(p_same_np, b["truth"][te], b["onset"][te], dt=dt)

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

            stt_np, spt_np = build_delayed_onset_start_stop_candidates(b["hist"][te], np.zeros_like(cor_xy[te]), np.full(len(te), med_st), fut_s_np[te], dt_obs=dt)
            pwa_np = pwt_np.copy()
            pwa_np[:, 0], pwa_np[:, 1], pwa_np[:, 2] = p_same_np, stt_np, spt_np
            pct_np = 1.0 / (1.0 + np.exp(-np.clip(cal_te_np * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
            ixt_np = select_medoid_expected_ade(pwa_np, lgt_np, pct_np, b["va"][te], beta=max(float(cc["beta"]), 0.15))
            p_top1_np = apply_ekr6_regime_selector(pk_te, p_same_np, pwa_np[np.arange(len(te)), ixt_np], path_len_all[te], rcfg_s)
            err_s["SameWeight_PoseOff_Top1"][si, te] = horizon_and_post_onset_errors(p_top1_np, b["truth"][te], b["onset"][te], dt=dt)

            sig_tr, sig_te = _sub_sig(sig_all, tr), _sub_sig(sig_all, te)
            sel_l2 = fit_oof_three_signal_cv_selector(cv_l2[tr], oof_top1, b["truth"][tr], sig_tr, grp_arr[tr])
            sel_5p = fit_oof_three_signal_cv_selector(cv_5p[tr], oof_top1, b["truth"][tr], sig_tr, grp_arr[tr])
            p_sel_l2, uf_l2, _ = apply_three_signal_cv_selector(cv_l2[te], p_top1, sig_te, sel_l2)
            p_sel_5p, uf_5p, _ = apply_three_signal_cv_selector(cv_5p[te], p_top1, sig_te, sel_5p)
            uf_l2_s[si, te], uf_5p_s[si, te] = uf_l2.astype(np.float64), uf_5p.astype(np.float64)
            err_s["Selector_5Frame_Last2CV"][si, te] = horizon_and_post_onset_errors(p_sel_l2, b["truth"][te], b["onset"][te], dt=dt)
            err_s["Selector_5Frame_5PtCV"][si, te] = horizon_and_post_onset_errors(p_sel_5p, b["truth"][te], b["onset"][te], dt=dt)

            for arm_nm, flg in (
                ("Selector_VelOnly_Last2CV", (True, False, False)),
                ("Selector_JointOnly_Last2CV", (False, True, False)),
                ("Selector_VehOnly_Last2CV", (False, False, True)),
            ):
                scfg = fit_oof_three_signal_cv_selector(cv_l2[tr], oof_top1, b["truth"][tr], sig_tr, grp_arr[tr], mask_flags=flg)
                ps, _, _ = apply_three_signal_cv_selector(cv_l2[te], p_top1, sig_te, scfg, mask_flags=flg)
                err_s[arm_nm][si, te] = horizon_and_post_onset_errors(ps, b["truth"][te], b["onset"][te], dt=dt)

            bl_l2 = fit_oof_horizon_adaptive_cv_blend(cv_l2[tr], oof_top1, b["truth"][tr], sig_tr, grp_arr[tr])
            bl_5p = fit_oof_horizon_adaptive_cv_blend(cv_5p[tr], oof_top1, b["truth"][tr], sig_tr, grp_arr[tr])
            pb_l2, _ = apply_horizon_adaptive_cv_blend(cv_l2[te], p_top1, sig_te, bl_l2)
            pb_5p, _ = apply_horizon_adaptive_cv_blend(cv_5p[te], p_top1, sig_te, bl_5p)
            err_s["HorizonBlend_5Frame_Last2CV"][si, te] = horizon_and_post_onset_errors(pb_l2, b["truth"][te], b["onset"][te], dt=dt)
            err_s["HorizonBlend_5Frame_5PtCV"][si, te] = horizon_and_post_onset_errors(pb_5p, b["truth"][te], b["onset"][te], dt=dt)
        print(f"[Wave 40 PINNS Shard] seed={seed} ({si+1}/{len(seed_list)}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return {**{f"perr__{k}": v for k, v in err_s.items()}, "uf_l2": uf_l2_s, "uf_5p": uf_5p_s}


def summarize_pinns_w40(b: dict, merged: dict[str, np.ndarray]) -> dict:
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
    gt_disp3s = np.linalg.norm(b["truth"] - b["hist"][:, -1:, :], axis=-1).max(axis=-1)
    strata = {
        **b["strata"],
        "composite_neighbor_closing_ge0p08": sig_all["s_veh"] >= 0.08,
        "true_car_ttc_le4s": sig_all["true_car_ttc_le4s"],
        "true_standing_gt_lt0p25m": gt_disp3s < 0.25,
    }
    em = {nm: merged[f"perr__{nm}"].mean(axis=0) for nm in W40_ARMS}
    uf_l2_m = merged["uf_l2"].mean(axis=0)
    uf_5p_m = merged["uf_5p"].mean(axis=0)
    all_mods = {"Last2_CV": err_l2, "FivePt_OLS_CV": err_5p, **em}
    k6 = ("ade1_full_m", "fde1_full_m", "ade1_trig_0p5s_m", "ade1_trig_1p0s_m", "ade1_post_onset_0p5s_m", "ade1_post_onset_1p0s_m")
    _eq = lambda a6, m: {k: float(np.mean([a6[m & (grp_arr == g)].mean(axis=0) for g in groups if np.any(m & (grp_arr == g))], axis=0)[j]) for j, k in enumerate(k6)}
    _pl = lambda a6, m: {k: float(a6[m].mean(axis=0)[j]) for j, k in enumerate(k6)}
    _pr = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"group_equal": safe_site_clip_ci(d2[m], grp_arr[m], unit_arr[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], unit_arr[m])}

    out = {}
    for snm, msk in strata.items():
        if not msk.any():
            continue
        per_site = {}
        for g in groups:
            mg = msk & (grp_arr == g)
            if not mg.any():
                continue
            ng = int(mg.sum())
            ps_mods = {mn: _pl(ma, mg) for mn, ma in all_mods.items()}
            ps_ci = {}
            for cname, da in (
                ("primary_top1_minus_last2_cv", em["Primary_Top1_CondMedoid"][:, :2] - err_l2[:, :2]),
                ("primary_top1_minus_5pt_cv", em["Primary_Top1_CondMedoid"][:, :2] - err_5p[:, :2]),
                ("primary_top1_minus_sameweight_poseoff", em["Primary_Top1_CondMedoid"][:, :2] - em["SameWeight_PoseOff_Top1"][:, :2]),
                ("selector_5frame_minus_last2_cv", em["Selector_5Frame_Last2CV"][:, :2] - err_l2[:, :2]),
                ("selector_5frame_minus_primary_top1", em["Selector_5Frame_Last2CV"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2]),
            ):
                if ng >= 4 and len(set(unit_arr[mg].tolist())) >= 2:
                    ps_ci[cname] = _pooled_clip_bootstrap_ci(da[mg], unit_arr[mg])
                else:
                    ps_ci[cname] = {"n": ng, "ade_diff_m": float(da[mg, 0].mean()), "fde_diff_m": float(da[mg, 1].mean()), "ci95": None}
            per_site[str(g)] = {
                "n_windows": ng,
                "n_clips": len(set(unit_arr[mg].tolist())),
                "selector_use_full_rate_l2": float(uf_l2_m[mg].mean()),
                "models": ps_mods,
                "paired_contrasts": ps_ci,
            }

        maj_m = msk & np.isin(grp_arr, [g for g in groups if int((msk & (grp_arr == g)).sum()) >= 4])
        maj_eq = {mn: {k: float(np.mean([ma[maj_m & (grp_arr == g)].mean(axis=0) for g in groups if int((msk & (grp_arr == g)).sum()) >= 4], axis=0)[j]) for j, k in enumerate(k6)} for mn, ma in all_mods.items()} if maj_m.any() else None

        out[snm] = {
            "n_windows": int(msk.sum()),
            "n_clips": len(set(unit_arr[msk].tolist())),
            "selector_use_full_rate_l2": float(uf_l2_m[msk].mean()),
            "selector_use_full_rate_5p": float(uf_5p_m[msk].mean()),
            "models_group_equal": {mn: _eq(ma, msk) for mn, ma in all_mods.items()},
            "models_sites_ge4_equal": maj_eq,
            "models_pooled_window_weighted": {mn: _pl(ma, msk) for mn, ma in all_mods.items()},
            "per_site_breakdown": per_site,
            "paired_ci": {
                "primary_top1_minus_last2_cv": _pr(em["Primary_Top1_CondMedoid"][:, :2] - err_l2[:, :2], msk),
                "primary_top1_minus_5pt_cv": _pr(em["Primary_Top1_CondMedoid"][:, :2] - err_5p[:, :2], msk),
                "primary_top1_minus_sameweight_poseoff": _pr(em["Primary_Top1_CondMedoid"][:, :2] - em["SameWeight_PoseOff_Top1"][:, :2], msk),
                "footturn_slot0_minus_last2_cv": _pr(em["Primary_FootTurn_Slot0"][:, :2] - err_l2[:, :2], msk),
                "footturn_slot0_minus_5pt_cv": _pr(em["Primary_FootTurn_Slot0"][:, :2] - err_5p[:, :2], msk),
                "footturn_slot0_minus_sameweight_poseoff_slot0": _pr(em["Primary_FootTurn_Slot0"][:, :2] - em["SameWeight_PoseOff_Slot0"][:, :2], msk),
                "footturn_slot0_minus_septrain_nopose_slot0": _pr(em["Primary_FootTurn_Slot0"][:, :2] - em["SeparateTrain_NoPose_Slot0"][:, :2], msk),
                "primary_top1_minus_w29_pcr6": _pr(em["Primary_Top1_CondMedoid"][:, :2] - em["W29_PCR6_Full_Slot0"][:, :2], msk),
                "selector_5frame_l2_minus_last2_cv": _pr(em["Selector_5Frame_Last2CV"][:, :2] - err_l2[:, :2], msk),
                "selector_5frame_l2_minus_primary_top1": _pr(em["Selector_5Frame_Last2CV"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
                "selector_5frame_5p_minus_5pt_cv": _pr(em["Selector_5Frame_5PtCV"][:, :2] - err_5p[:, :2], msk),
                "selector_5frame_5p_minus_primary_top1": _pr(em["Selector_5Frame_5PtCV"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
                "horizon_blend_l2_minus_last2_cv": _pr(em["HorizonBlend_5Frame_Last2CV"][:, :2] - err_l2[:, :2], msk),
                "horizon_blend_l2_minus_primary_top1": _pr(em["HorizonBlend_5Frame_Last2CV"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            },
        }
    return {"n_windows": len(b["hist"]), "strata": out}


JRDB_W40_ARMS = (
    "VN_RIMM_Kinematic",
    "SeparateTrain_NoPose_Slot0",
    "SameWeight_PoseOff_Slot0",
    "Primary_FootTurn_Slot0",
    "SameWeight_PoseOff_Top1",
    "Primary_Top1_CondMedoid",
    "Selector_5Frame_Last2CV",
    "Selector_VelOnly_Last2CV",
    "Selector_JointOnly_Last2CV",
    "Selector_VehOnly_Last2CV",
    "HorizonBlend_5Frame_Last2CV",
)


def run_jrdb_w40_shard(data: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    tr_ids, te_ids = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    n_te, tf = len(te_ids), truth_np.shape[1]
    obs_dt_np = np.full((len(hist_np), 1), 0.4, dtype=np.float64)
    fut_s_np = np.arange(1, tf + 1, dtype=np.float64)[None, :] * 0.4
    fut_s_all = np.broadcast_to(fut_s_np, (len(hist_np), tf)).copy()
    cv_all, _ = compute_last2_cv(hist_np, obs_dt_np, fut_s_all)
    path_len_all = np.linalg.norm(np.diff(hist_np, axis=1), axis=-1).sum(axis=1)

    gd = {k: data[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd["obs_dt"] = torch.from_numpy(obs_dt_np).to(device)
    gd["fut_s"] = torch.from_numpy(fut_s_all).to(device)
    gd["y_act"], gd["valid_act"] = torch.from_numpy(ya_np).to(device), torch.from_numpy(va_np).to(device)
    gd_zero_pose = {**gd, "m_pose": torch.zeros_like(gd["m_pose"])}
    tr_g, te_g = torch.from_numpy(tr_ids).to(device), torch.from_numpy(te_ids).to(device)

    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
        feat20 = build_conditioned_precursor_features(
            gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"],
            gd["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"],
        )
        feat20_np = build_conditioned_precursor_features(
            gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"],
            gd_zero_pose["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"],
        )

    rcfg = calibrate_source_rimm_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], data["location"][tr_ids])
    obs_all = compute_pose_trust_observables(hist_np, data["pose_vec_world"].numpy(), data["m_pose"].numpy(), data["boxes_2d"][:, :, 3])
    sig_all = compute_three_observable_cv_signals(
        hist_np, obs_dt_np, fut_s_all,
        data["quality"].numpy(), data["m_pose"].numpy(), data["pose_vec_world"].numpy(),
        data["boxes_2d"][:, :, 3], data["edges"].numpy(), data["is_car"].numpy(), data["nbr_mask"].numpy(),
    )
    with torch.inference_mode():
        pk_tr = hist_np[tr_ids, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **rcfg)["disp_world"].cpu().numpy()
        pk_te = hist_np[te_ids, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g], **rcfg)["disp_world"].cpu().numpy()

    err_s = {nm: np.zeros((len(seed_list), n_te, 6), dtype=np.float64) for nm in JRDB_W40_ARMS}
    j_uf_s = np.zeros((len(seed_list), n_te), dtype=np.float64)
    locs_tr = sorted(set(data["location"][tr_ids].tolist()))
    cor_xy = data["pose_vec_world"][:, -1, 0].numpy()

    for si, sd in enumerate(seed_list):
        err_s["VN_RIMM_Kinematic"][si] = horizon_and_post_onset_errors(pk_te, truth_np[te_ids], on_np[te_ids], dt=0.4)
        m_np = fit_rimm_scpa_swa_fold(sd, False, False, rcfg, data["location"], gd, sc, None, tr_ids, 96, epochs, 1.8e-3, device)
        m_po = fit_rimm_scpa_swa_fold(sd, True, False, rcfg, data["location"], gd, sc, None, tr_ids, 96, epochs, 1.8e-3, device)
        with torch.inference_mode():
            p_np_ind = _fwd_rimm(m_np, gd, sc, None, te_g)["paths"][:, 0].cpu().numpy()
            ot = _fwd_rimm(m_po, gd, sc, None, te_g)
            ot_np = _fwd_rimm(m_po, gd_zero_pose, sc, None, te_g)
            pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
            pwt_np, lgt_np = ot_np["paths"].cpu().numpy(), ot_np["logits"].cpu().numpy()
            p_snp = pwt_np[:, 0]
        err_s["SeparateTrain_NoPose_Slot0"][si] = horizon_and_post_onset_errors(p_np_ind, truth_np[te_ids], on_np[te_ids], dt=0.4)
        err_s["SameWeight_PoseOff_Slot0"][si] = horizon_and_post_onset_errors(p_snp, truth_np[te_ids], on_np[te_ids], dt=0.4)

        oof_ml = np.zeros((len(tr_ids), 6), dtype=np.float64)
        oof_cal = np.zeros((len(tr_ids), 5), dtype=np.float64)
        oof_pk = np.zeros((len(tr_ids), 6, tf, 2), dtype=np.float64)
        oof_snp = np.zeros((len(tr_ids), tf, 2), dtype=np.float64)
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
        st_o, sp_o = build_delayed_onset_start_stop_candidates(hist_np[tr_ids], cor_xy[tr_ids], np.full(len(tr_ids), med_st), fut_s_all[tr_ids], dt_obs=0.4)
        oof_a = oof_pk.copy()
        oof_a[:, 0], oof_a[:, 1], oof_a[:, 2] = oof_ft, st_o, sp_o
        cc = fit_strict_source_platt_and_slot_selector(oof_ml, oof_cal, oof_a, truth_np[tr_ids], ya_np[tr_ids], va_np[tr_ids])
        pco = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
        ixo = select_medoid_expected_ade(oof_a, oof_ml, pco, va_np[tr_ids], beta=max(float(cc["beta"]), 0.15))
        rcfg_s = fit_site_balanced_pcr6_oof_selector(pk_tr, oof_ft, oof_a[np.arange(len(tr_ids)), ixo], truth_np[tr_ids], path_len_all[tr_ids], data["location"][tr_ids])
        oof_top1 = apply_ekr6_regime_selector(pk_tr, oof_ft, oof_a[np.arange(len(tr_ids)), ixo], path_len_all[tr_ids], rcfg_s)

        with torch.inference_mode():
            otrf = _fwd_rimm(m_po, gd, sc, None, tr_g)
        chf = _fit_cond_precursor_head(sd, feat20, otrf["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr_ids, device)
        with torch.inference_mode():
            cal_te = chf(feat20[te_g], ot["act_logits"]).cpu().numpy()
            cal_te_np = chf(feat20_np[te_g], ot_np["act_logits"]).cpu().numpy()

        stt, spt = build_delayed_onset_start_stop_candidates(hist_np[te_ids], cor_xy[te_ids], np.full(n_te, med_st), fut_s_all[te_ids], dt_obs=0.4)
        pwa = pwt.copy()
        pwa[:, 0], pwa[:, 1], pwa[:, 2] = p_ft, stt, spt
        pct = 1.0 / (1.0 + np.exp(-np.clip(cal_te * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
        ixt = select_medoid_expected_ade(pwa, lgt, pct, va_np[te_ids], beta=max(float(cc["beta"]), 0.15))
        p_top1 = apply_ekr6_regime_selector(pk_te, p_ft, pwa[np.arange(n_te), ixt], path_len_all[te_ids], rcfg_s)
        err_s["Primary_Top1_CondMedoid"][si] = horizon_and_post_onset_errors(p_top1, truth_np[te_ids], on_np[te_ids], dt=0.4)

        stt_np, spt_np = build_delayed_onset_start_stop_candidates(hist_np[te_ids], np.zeros_like(cor_xy[te_ids]), np.full(n_te, med_st), fut_s_all[te_ids], dt_obs=0.4)
        pwa_np = pwt_np.copy()
        pwa_np[:, 0], pwa_np[:, 1], pwa_np[:, 2] = p_snp, stt_np, spt_np
        pct_np = 1.0 / (1.0 + np.exp(-np.clip(cal_te_np * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
        ixt_np = select_medoid_expected_ade(pwa_np, lgt_np, pct_np, va_np[te_ids], beta=max(float(cc["beta"]), 0.15))
        p_top1_np = apply_ekr6_regime_selector(pk_te, p_snp, pwa_np[np.arange(n_te), ixt_np], path_len_all[te_ids], rcfg_s)
        err_s["SameWeight_PoseOff_Top1"][si] = horizon_and_post_onset_errors(p_top1_np, truth_np[te_ids], on_np[te_ids], dt=0.4)

        sig_tr, sig_te = _sub_sig(sig_all, tr_ids), _sub_sig(sig_all, te_ids)
        sel_l2 = fit_oof_three_signal_cv_selector(cv_all[tr_ids], oof_top1, truth_np[tr_ids], sig_tr, data["location"][tr_ids])
        p_sel, uf_j, _ = apply_three_signal_cv_selector(cv_all[te_ids], p_top1, sig_te, sel_l2)
        j_uf_s[si] = uf_j.astype(np.float64)
        err_s["Selector_5Frame_Last2CV"][si] = horizon_and_post_onset_errors(p_sel, truth_np[te_ids], on_np[te_ids], dt=0.4)

        for arm_nm, flg in (
            ("Selector_VelOnly_Last2CV", (True, False, False)),
            ("Selector_JointOnly_Last2CV", (False, True, False)),
            ("Selector_VehOnly_Last2CV", (False, False, True)),
        ):
            scfg = fit_oof_three_signal_cv_selector(cv_all[tr_ids], oof_top1, truth_np[tr_ids], sig_tr, data["location"][tr_ids], mask_flags=flg)
            ps, _, _ = apply_three_signal_cv_selector(cv_all[te_ids], p_top1, sig_te, scfg, mask_flags=flg)
            err_s[arm_nm][si] = horizon_and_post_onset_errors(ps, truth_np[te_ids], on_np[te_ids], dt=0.4)

        bl_j = fit_oof_horizon_adaptive_cv_blend(cv_all[tr_ids], oof_top1, truth_np[tr_ids], sig_tr, data["location"][tr_ids])
        pb_j, _ = apply_horizon_adaptive_cv_blend(cv_all[te_ids], p_top1, sig_te, bl_j)
        err_s["HorizonBlend_5Frame_Last2CV"][si] = horizon_and_post_onset_errors(pb_j, truth_np[te_ids], on_np[te_ids], dt=0.4)
        print(f"[Wave 40 JRDB Shard] seed={sd} ({si+1}/{len(seed_list)}) done", flush=True)
    return {**{f"jerr__{k}": v for k, v in err_s.items()}, "j_uf": j_uf_s}


def summarize_jrdb_w40(data: dict, merged: dict[str, np.ndarray]) -> dict:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    te_ids = np.flatnonzero(is_b)
    n_te, tf = len(te_ids), truth_np.shape[1]
    obs_dt_te = np.full((n_te, 1), 0.4, dtype=np.float64)
    fut_s_te = np.broadcast_to(np.arange(1, tf + 1, dtype=np.float64)[None, :] * 0.4, (n_te, tf)).copy()
    cv_l2, _ = compute_last2_cv(hist_np[te_ids], obs_dt_te, fut_s_te)
    cv_ols, _ = compute_five_point_ols_cv(hist_np[te_ids], obs_dt_te, fut_s_te)
    err_l2 = horizon_and_post_onset_errors(cv_l2, truth_np[te_ids], on_np[te_ids], dt=0.4)
    err_ols = horizon_and_post_onset_errors(cv_ols, truth_np[te_ids], on_np[te_ids], dt=0.4)

    em = {nm: merged[f"jerr__{nm}"].mean(axis=0) for nm in JRDB_W40_ARMS}
    j_uf_m = merged["j_uf"].mean(axis=0)
    all_mods = {"Last2_CV": err_l2, "TwoStep_OLS_CV": err_ols, **em}
    sc_te, act_te = data["scene"][te_ids], data["actors"][te_ids]
    disp_te = np.linalg.norm(hist_np[te_ids, 1] - hist_np[te_ids, 0], axis=-1)
    gt_d = np.linalg.norm(truth_np[te_ids] - hist_np[te_ids, -1:, :], axis=-1).max(axis=-1)
    turn_te = (ya_np[te_ids, 2] & va_np[te_ids, 2]) | (ya_np[te_ids, 3] & va_np[te_ids, 3])
    strata = {
        "all_blind_windows": np.ones(n_te, bool),
        "blind_deocc_lowdisp_lt0p5m": data["e_true"][te_ids] & (disp_te < 0.50),
        "blind_turn_active_maneuvers": turn_te,
        "blind_true_standing_gt_lt0p25m": gt_d < 0.25,
    }
    scenes = sorted(set(sc_te.tolist()))
    k6 = ("ade1_full_m", "fde1_full_m", "ade_early1s_m", "fde_1s_m", "post_onset_0p5s_err_m", "post_onset_1p0s_err_m")
    _eq = lambda a, m: {k: float(np.mean([a[m & (sc_te == s)].mean(0) for s in scenes if np.any(m & (sc_te == s))], 0)[j]) for j, k in enumerate(k6)}
    _pl = lambda a, m: {k: float(a[m].mean(0)[j]) for j, k in enumerate(k6)}
    _pr = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"scene_equal": _loc_bootstrap_ci(d2[m], sc_te[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], act_te[m])}

    out_s = {}
    for snm, msk in strata.items():
        if not msk.any():
            continue
        per_sc = {}
        for s in scenes:
            ms = msk & (sc_te == s)
            if ms.any():
                per_sc[str(s)] = {
                    "n_windows": int(ms.sum()),
                    "selector_use_full_rate": float(j_uf_m[ms].mean()),
                    "models": {mn: _pl(ma, ms) for mn, ma in all_mods.items()},
                }
        out_s[snm] = {
            "n_windows": int(msk.sum()),
            "selector_use_full_rate": float(j_uf_m[msk].mean()),
            "note_on_ols_cv": "JRDB ground tracks are sampled at 2.5 Hz (T=2 ground steps = 0.40 s span, with 5-frame 15 Hz 3D BlazePose sub-steps), so 2-step ground OLS algebraically equals Last2_CV.",
            "models_scene_equal": {mn: _eq(ma, msk) for mn, ma in all_mods.items()},
            "models_pooled_window_weighted": {mn: _pl(ma, msk) for mn, ma in all_mods.items()},
            "per_scene_breakdown": per_sc,
            "paired_ci": {
                "primary_top1_minus_last2_cv": _pr(em["Primary_Top1_CondMedoid"][:, :2] - err_l2[:, :2], msk),
                "primary_top1_minus_sameweight_poseoff": _pr(em["Primary_Top1_CondMedoid"][:, :2] - em["SameWeight_PoseOff_Top1"][:, :2], msk),
                "footturn_slot0_minus_last2_cv": _pr(em["Primary_FootTurn_Slot0"][:, :2] - err_l2[:, :2], msk),
                "footturn_slot0_minus_sameweight_poseoff_slot0": _pr(em["Primary_FootTurn_Slot0"][:, :2] - em["SameWeight_PoseOff_Slot0"][:, :2], msk),
                "footturn_slot0_minus_septrain_nopose_slot0": _pr(em["Primary_FootTurn_Slot0"][:, :2] - em["SeparateTrain_NoPose_Slot0"][:, :2], msk),
                "selector_5frame_minus_last2_cv": _pr(em["Selector_5Frame_Last2CV"][:, :2] - err_l2[:, :2], msk),
                "selector_5frame_minus_primary_top1": _pr(em["Selector_5Frame_Last2CV"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
                "horizon_blend_minus_last2_cv": _pr(em["HorizonBlend_5Frame_Last2CV"][:, :2] - err_l2[:, :2], msk),
                "horizon_blend_minus_primary_top1": _pr(em["HorizonBlend_5Frame_Last2CV"][:, :2] - em["Primary_Top1_CondMedoid"][:, :2], msk),
            },
        }
    return {"n_blind_windows": n_te, "strata": out_s}


def evaluate_zeroshot_imptc_and_dut_selector(
    b_pinns: dict,
    imptc_tar: Path,
    dut_zip: Path | None,
    epochs: int,
    device: torch.device,
    seeds: tuple[int, ...] = SEEDS,
) -> dict:
    """Test frozen PINNS 3-signal CV-selector zero-shot on independent IMPTC (564) & DUT (3,066)."""
    gd_p, grp_p = b_pinns["gd"], b_pinns["grp"]
    n_p, tf = len(b_pinns["hist"]), b_pinns["truth"].shape[1]
    obs_dt_p = gd_p["obs_dt"].detach().cpu().numpy()
    fut_s_p = gd_p["fut_s"].detach().cpu().numpy()
    cv_l2_p, _ = compute_last2_cv(b_pinns["hist"], obs_dt_p, fut_s_p)
    cv_5p_p, _ = compute_five_point_ols_cv(b_pinns["hist"], obs_dt_p, fut_s_p)
    sig_p_zpose = compute_three_observable_cv_signals(
        b_pinns["hist"], obs_dt_p, fut_s_p, None, np.zeros(n_p), None, None,
        gd_p["edges"].cpu().numpy(), gd_p["is_car"].cpu().numpy(), gd_p["nbr_mask"].cpu().numpy(),
    )
    rcfg = calibrate_source_rimm_params(gd_p["history"], gd_p["obs_dt"], gd_p["fut_s"], gd_p["truth"], grp_p)

    # Fit 4-site OOF zero-pose predictions on PINNS to calibrate the zero-shot 3-signal selector
    oof_p = np.zeros((n_p, tf, 2), dtype=np.float64)
    for g in sorted(set(grp_p.tolist())):
        te, tr = np.flatnonzero(grp_p == g), np.flatnonzero(grp_p != g)
        m_g = fit_rimm_scpa_swa_fold(seeds[0], False, False, rcfg, grp_p, gd_p, None, b_pinns["jac"], tr, 128, max(18, epochs // 2), 1.8e-3, device)
        with torch.inference_mode():
            oof_p[te] = _fwd_rimm(m_g, gd_p, None, b_pinns["jac"], torch.from_numpy(te).to(device))["paths"][:, 0].cpu().numpy()
    sel_l2_cfg = fit_oof_three_signal_cv_selector(cv_l2_p, oof_p, b_pinns["truth"], sig_p_zpose, grp_p)
    sel_5p_cfg = fit_oof_three_signal_cv_selector(cv_5p_p, oof_p, b_pinns["truth"], sig_p_zpose, grp_p)
    bl_5p_cfg = fit_oof_horizon_adaptive_cv_blend(cv_5p_p, oof_p, b_pinns["truth"], sig_p_zpose, grp_p)

    all_idx = np.arange(n_p)
    models_z = [
        fit_rimm_scpa_swa_fold(sd, False, False, rcfg, grp_p, gd_p, None, b_pinns["jac"], all_idx, 128, max(20, epochs - 6), 1.8e-3, device)
        for sd in seeds
    ]

    def _eval_ext(ext: dict) -> dict:
        ed12, ic12, nm12 = _pad_nbr12(ext["edges"], ext["is_car"], ext["nbr_mask"])
        ne = len(ext["history"])
        h_t = torch.from_numpy(ext["history"]).to(device)
        dt_t = torch.from_numpy(ext["obs_dt"]).to(device)
        ft_t = torch.from_numpy(ext["fut_s"]).to(device)
        ed_t, ic_t, nm_t = torch.from_numpy(ed12).to(device), torch.from_numpy(ic12).to(device), torch.from_numpy(nm12).to(device)
        pred_full = np.zeros((ne, 30, 2), dtype=np.float64)
        for m0 in models_z:
            with torch.inference_mode():
                pred_full += m0(h_t, edges=ed_t, is_car=ic_t, nbr_mask=nm_t, obs_dt=dt_t, fut_times_s=ft_t)["paths"][:, 0].cpu().numpy() / float(len(models_z))
        cv_l2, _ = compute_last2_cv(ext["history"], ext["obs_dt"], ext["fut_s"])
        cv_5p, _ = compute_five_point_ols_cv(ext["history"], ext["obs_dt"], ext["fut_s"])
        sig_e = compute_three_observable_cv_signals(ext["history"], ext["obs_dt"], ext["fut_s"], None, np.zeros(ne), None, None, ed12, ic12, nm12)
        p_sl2, uf2, _ = apply_three_signal_cv_selector(cv_l2, pred_full, sig_e, sel_l2_cfg)
        p_s5p, uf5, _ = apply_three_signal_cv_selector(cv_5p, pred_full, sig_e, sel_5p_cfg)
        p_b5p, _ = apply_horizon_adaptive_cv_blend(cv_5p, pred_full, sig_e, bl_5p_cfg)

        preds = {
            "Last2_CV": cv_l2,
            "FivePt_OLS_CV": cv_5p,
            "Always_Full_ZeroShot": pred_full,
            "Selector_5Frame_Last2CV": p_sl2,
            "Selector_5Frame_5PtCV": p_s5p,
            "HorizonBlend_5Frame_5PtCV": p_b5p,
        }
        errs = {k: np.column_stack((np.linalg.norm(p - ext["truth"], axis=-1).mean(1), np.linalg.norm(p[:, -1] - ext["truth"][:, -1], axis=-1))) for k, p in preds.items()}
        d_hist = sig_e["d_hist_m"]
        comp_app = sig_e["s_veh"] >= 0.08
        car_ttc4 = sig_e["true_car_ttc_le4s"]
        ext_strata = {
            "all_windows": np.ones(ne, bool),
            "lowdisp_lt0p5m": d_hist < 0.50,
            "composite_neighbor_closing_ge0p08": comp_app,
            "true_car_ttc_le4s": car_ttc4,
        }
        grp = ext["group"]
        res_s = {}
        for snm, sm in ext_strata.items():
            if not sm.any():
                continue
            res_s[snm] = {
                "n_windows": int(sm.sum()),
                "selector_use_full_rate_l2": float(uf2[sm].mean()),
                "selector_use_full_rate_5p": float(uf5[sm].mean()),
                "models_pooled": {k: {"ade_m": float(v[sm, 0].mean()), "fde_m": float(v[sm, 1].mean())} for k, v in errs.items()},
                "paired_seq_ci_selector_l2_minus_last2_cv": _loc_bootstrap_ci(errs["Selector_5Frame_Last2CV"][sm] - errs["Last2_CV"][sm], grp[sm]) if int(sm.sum()) >= 4 and len(set(grp[sm].tolist())) >= 2 else None,
                "paired_seq_ci_selector_5p_minus_5pt_cv": _loc_bootstrap_ci(errs["Selector_5Frame_5PtCV"][sm] - errs["FivePt_OLS_CV"][sm], grp[sm]) if int(sm.sum()) >= 4 and len(set(grp[sm].tolist())) >= 2 else None,
            }
        return {"n_windows": ne, "strata": res_s}

    imp_p = None
    for _att in range(5):
        try:
            imp_p = ensure_imptc_sample(imptc_tar)
            break
        except Exception:
            if _att == 4:
                raise
            time.sleep(2 ** _att)
    out = {"imptc_564_zeroshot": _eval_ext(adapt_imptc_cohort(load_imptc_with_neighbors(imp_p)))}
    if dut_zip is not None and dut_zip.is_file():
        out["dut_3066_zeroshot"] = _eval_ext(load_dut_graph_cohort(dut_zip))
    return out


def build_retention_verdict(pinns_res: dict, jrdb_res: dict, ext_res: dict) -> dict:
    """Evaluate strict pre-specified retention condition on held-out & independent recordings."""
    p_s = pinns_res["strata"]
    j_s = jrdb_res["strata"]
    p74_cv = p_s["core_explicit_short_phys_lt0p5m"]["models_group_equal"]["Last2_CV"]["ade1_full_m"]
    p74_full = p_s["core_explicit_short_phys_lt0p5m"]["models_group_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"]
    p74_sel = p_s["core_explicit_short_phys_lt0p5m"]["models_group_equal"]["Selector_5Frame_Last2CV"]["ade1_full_m"]

    p55_cv = p_s["explicit_phys_emergence_turn_only"]["models_group_equal"]["Last2_CV"]["ade1_full_m"]
    p55_full = p_s["explicit_phys_emergence_turn_only"]["models_group_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"]
    p55_sel = p_s["explicit_phys_emergence_turn_only"]["models_group_equal"]["Selector_5Frame_Last2CV"]["ade1_full_m"]

    j76_cv = j_s["blind_deocc_lowdisp_lt0p5m"]["models_scene_equal"]["Last2_CV"]["ade1_full_m"]
    j76_full = j_s["blind_deocc_lowdisp_lt0p5m"]["models_scene_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"]
    j76_sel = j_s["blind_deocc_lowdisp_lt0p5m"]["models_scene_equal"]["Selector_5Frame_Last2CV"]["ade1_full_m"]

    j47_cv = j_s["blind_turn_active_maneuvers"]["models_scene_equal"]["Last2_CV"]["ade1_full_m"]
    j47_full = j_s["blind_turn_active_maneuvers"]["models_scene_equal"]["Primary_Top1_CondMedoid"]["ade1_full_m"]
    j47_sel = j_s["blind_turn_active_maneuvers"]["models_scene_equal"]["Selector_5Frame_Last2CV"]["ade1_full_m"]

    blind_jrdb_lowdisp_narrows = (j76_sel - j76_cv) < (j76_full - j76_cv) - 1e-5
    blind_jrdb_turn_preserved = (j47_cv - j47_sel) >= 0.90 * (j47_cv - j47_full)
    return {
        "criterion": "Retain 5-frame CV-fallback selector only if low-displacement loss narrows on held-out/untouched recordings while preserving >=90% of turn and approaching-vehicle gains.",
        "diagnostic_pinns_74_loss_vs_cv_cm": {"always_full": round((p74_full - p74_cv) * 100, 3), "selector_5frame": round((p74_sel - p74_cv) * 100, 3)},
        "diagnostic_pinns_55_turn_gain_vs_cv_cm": {"always_full": round((p55_cv - p55_full) * 100, 3), "selector_5frame": round((p55_cv - p55_sel) * 100, 3)},
        "prospective_blind_jrdb_76_loss_vs_cv_cm": {"always_full": round((j76_full - j76_cv) * 100, 3), "selector_5frame": round((j76_sel - j76_cv) * 100, 3)},
        "prospective_blind_jrdb_47_turn_gain_vs_cv_cm": {"always_full": round((j47_cv - j47_full) * 100, 3), "selector_5frame": round((j47_cv - j47_sel) * 100, 3)},
        "blind_jrdb_lowdisp_loss_narrowed": bool(blind_jrdb_lowdisp_narrows),
        "blind_jrdb_turn_gain_preserved": bool(blind_jrdb_turn_preserved),
        "retain_selector_on_prospective_blind_rule": bool(blind_jrdb_lowdisp_narrows and blind_jrdb_turn_preserved),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta-dir", type=Path, required=True)
    ap.add_argument("--pose-npz", type=Path, required=True)
    ap.add_argument("--joint-zip", type=Path, required=True)
    ap.add_argument("--causal-map-bin", type=Path, default=None)
    ap.add_argument("--video-cache-dir", type=Path, default=Path("/tmp/w40_vids"))
    ap.add_argument("--explicit-audit-json", type=Path, default=Path("data/annotations/pinns_explicit_241_visual_audit.json"))
    ap.add_argument("--wave24-labels-json", type=Path, default=Path("data/annotations/pinns_blind_raw_video_emergence_labels.json"))
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--imptc-tar", type=Path, default=Path("/tmp/w40_imptc.tar.gz"))
    ap.add_argument("--dut-zip", type=Path, default=None)
    ap.add_argument("--jrdb-cache-pkl", type=Path, default=None)
    ap.add_argument("--seeds", type=str, default="42,1024,2025,3407,4096")
    ap.add_argument("--pinns-shard-out", type=Path, default=None)
    ap.add_argument("--jrdb-shard-out", type=Path, default=None)
    ap.add_argument("--merge-pinns-shards", type=Path, nargs="*", default=None)
    ap.add_argument("--merge-jrdb-shards", type=Path, nargs="*", default=None)
    ap.add_argument("--zip-path", type=Path, default=Path("wave40_single_version_and_cv_selector.zip"))
    ap.add_argument("--include-new-site-screening", action="store_true")
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--epochs-w29", type=int, default=28)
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
        np.savez_compressed(args.pinns_shard_out, **run_pinns_w40_shard(b, s_list, args.epochs, args.epochs_w29, dev))
    if args.jrdb_shard_out is not None:
        if args.jrdb_cache_pkl is not None and args.jrdb_cache_pkl.is_file():
            import pickle
            with args.jrdb_cache_pkl.open("rb") as f:
                j_data = pickle.load(f)
        else:
            j_data, _ = load_jrdb_train10_and_blind3(args.repo_root)
        np.savez_compressed(args.jrdb_shard_out, **run_jrdb_w40_shard(j_data, s_list, args.jrdb_epochs, dev))
    if args.merge_pinns_shards and args.merge_jrdb_shards:
        ps = [np.load(p, allow_pickle=False) for p in args.merge_pinns_shards]
        p_merged = {k: np.concatenate([s[k] for s in ps], axis=0) for k in ps[0].files}
        js = [np.load(p, allow_pickle=False) for p in args.merge_jrdb_shards]
        j_merged = {k: np.concatenate([s[k] for s in js], axis=0) for k in js[0].files}
        if args.jrdb_cache_pkl is not None and args.jrdb_cache_pkl.is_file():
            import pickle
            with args.jrdb_cache_pkl.open("rb") as f:
                j_data = pickle.load(f)
        else:
            j_data, _ = load_jrdb_train10_and_blind3(args.repo_root)
        pinns_res = summarize_pinns_w40(b, p_merged)
        jrdb_res = summarize_jrdb_w40(j_data, j_merged)
        ext_res = evaluate_zeroshot_imptc_and_dut_selector(b, args.imptc_tar, args.dut_zip, args.epochs, dev, SEEDS)
        summary = {
            "wave": "wave40_single_version_master_table_and_5frame_cv_selector_5seed",
            "primary_model_selection": {
                "frozen_primary_model": "RIMM_SCPA_Top1_CondMedoid",
                "deterministic_single_head_companion": "RIMM_SCPA_FootTurn_Slot0",
                "selection_rationale": "Selected before Wave 40 evaluation as the single frozen architecture and decoding rule from Wave 38 (#85): O(2)-equivariant Von Neumann roughness-anchored 4-knot SCPA network with source-calibrated FootTurn pose trust and Conditioned Medoid Top-1 selection, achieving 0.4455 m on PINNS all_1482, 0.5210 m (-4.79 cm vs Last2_CV) on 118 physical emergences, 0.2408 m on untouched blind JRDB (1,124 windows), while honestly exhibiting a +1.07 cm 4-site loss vs Last2_CV on PINNS core_74.",
            },
            "pinns_4site_loso_single_version_and_selector": pinns_res,
            "jrdb_untouched_blind_single_version_and_selector": jrdb_res,
            "external_zeroshot_imptc_and_dut_selector": ext_res,
            "five_frame_cv_selector_retention_verdict": build_retention_verdict(pinns_res, jrdb_res, ext_res),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        if args.include_new_site_screening:
            from scripts.run_wave40_new_site_start_screening import (
                LOCKED_PREREG_SHA256,
                evaluate_locked_jrdb_new_sites,
                screen_imptc_intersection_yield,
                screen_jrdb_continuous_recordings,
            )
            ns_b, ns_st = screen_jrdb_continuous_recordings(args.repo_root)
            summary["new_site_preonset_screening"] = {
                "preregistration_sha256": LOCKED_PREREG_SHA256,
                "jrdb_eye_level_3d_pose_new_sites": evaluate_locked_jrdb_new_sites(ns_b, ns_st),
                "imptc_outdoor_intersection_yield_and_motion": screen_imptc_intersection_yield(args.imptc_tar),
            }
        raw_b = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
        sha_b = (json.dumps({"summary.json": hashlib.sha256(raw_b).hexdigest()}, indent=2) + "\n").encode("utf-8")
        args.zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("summary.json", raw_b)
            zf.writestr("sha256.json", sha_b)
        print(f"Saved {args.zip_path} ({args.zip_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
