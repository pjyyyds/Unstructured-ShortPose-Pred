"""Wave 55: 10-Seed (40-LOSO-Fold & 10-Seed JRDB) Stability Audit for Pure 5-Frame IP-RIMM-SCPA & 1-Bit Causal TA-IP.

Extends both:
  (A) Pure 5-Frame `IP_RIMM_SCPA_StrictO2_Top1` (`pure_5frame_only = True`), and
  (B) 1-Bit Causal Online Tracker-Age `TA_IP_SharedHigh_*` (`pure_5frame_only = False`, `t <= t0` tracker age)
from the original 5 seeds `(42, 1024, 2025, 3407, 4096)` to 10 seeds by adding 5 untouched random seeds
`(7, 99, 314, 777, 8192)` across PINNS 4-site LOSO (40 neural fold trainings) and JRDB held-out (10 seeds).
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

from scripts.run_wave18_conflict_gated_interaction_5seed import safe_site_clip_ci
from scripts.run_wave23_pinns_video_audit_and_6slot_ranker import _fit_cond_precursor_head
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave29_pinns_pcr6_emergence import SEEDS
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm, _fwd_rimm_nopose, _sub_obs
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40
from scripts.run_wave45_same_path_o2_and_cache_5seed import _build_args_ns, _build_state_from_extracted
from scripts.run_wave46_ip_rimm_scpa_candidate_upgrade_5seed import _fit_sym_platt_5class
from scripts.run_wave50_10seed_stability_and_calibration_audit import ALL_SEEDS_10, EXTRA_SEEDS_5, _seed_dist_stats
from scripts.run_wave53_causal_track_age_vs_pure5f_5seed import compute_pinns_causal_midclip_new_bit
from scripts.run_wave54_shared_highspeed_track_age_ip_5seed import _fit_shared_high_track_age_couplers
from src.models.apa_precursor_leadtime import build_delayed_onset_start_stop_candidates
from src.models.cephalocaudal_and_car_gaze import (
    extract_blazepose33_cephalocaudal_and_gaze,
    extract_coco17_cephalocaudal_and_gaze,
)
from src.models.cond_precursor_ranker import select_medoid_expected_ade
from src.models.cv_fallback_selector import compute_three_observable_cv_signals
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.emergence_maneuver_6slot import horizon_and_post_onset_errors
from src.models.hn_ip_rimm_scpa import apply_hn_hermite_coupler, compute_homography_denoised_innovation
from src.models.ip_rimm_scpa import (
    apply_ip_regime_coupler,
    calibrate_source_zigzag_anchor,
    compute_zigzag_inertial_anchor,
    fit_ip_oof_regime_coupler,
    fit_ip_rimm_scpa_swa_fold,
)
from src.models.pose_trust_gate import apply_foot_turn_pose_trust, fit_source_pose_trust_rules

W55_ARMS = (
    "IP_RIMM_SCPA_StrictO2_Top1",
    "TA_IP_SharedHigh_DataDriven",
    "TA_IP_SharedHigh_NewTrackPassivity",
)


def _fit_joint_ip_and_ta_fold(
    seed: int, use_usable_shutoff: bool, grp_arr: np.ndarray, gd: dict, sc0: dict | None, jac_g: torch.Tensor | None,
    st_id: dict, truth_np: np.ndarray, ya_np: np.ndarray, va_np: np.ndarray, onset_np: np.ndarray,
    b_new: np.ndarray, tr: np.ndarray, dt: float, batch_size: int, epochs: int, device: torch.device,
) -> dict:
    tr_g = torch.from_numpy(tr).to(device)
    ip_cfg = calibrate_source_zigzag_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], grp_arr[tr])
    with torch.inference_mode():
        z_tr = compute_zigzag_inertial_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **ip_cfg)
        pk_tr = st_id["hist"][tr, -1:, :] + z_tr["disp_world"].cpu().numpy()
        s_kin_tr = z_tr["s_kin"].cpu().numpy()
        s_hn_tr = compute_homography_denoised_innovation(gd["history"][tr_g], gd["obs_dt"][tr_g], jac_g[tr_g] if jac_g is not None else None, sigma_px=1.5).cpu().numpy()
    m_ip = fit_ip_rimm_scpa_swa_fold(seed, True, use_usable_shutoff, True, ip_cfg, grp_arr, gd, sc0, jac_g, tr, batch_size, epochs, 1.8e-3, device)
    ntr, tf = len(tr), truth_np.shape[1]
    oof_ml, oof_cal = np.zeros((ntr, 6)), np.zeros((ntr, 5))
    oof_pk, oof_snp = np.zeros((ntr, 6, tf, 2)), np.zeros((ntr, tf, 2))
    ep_in = max(14, epochs // 2)
    for gv in sorted(set(grp_arr[tr].tolist())):
        vml = grp_arr[tr] == gv
        itr, iva = tr[~vml], tr[vml]
        if len(itr) == 0:
            continue
        iva_g, itr_g = torch.from_numpy(iva).to(device), torch.from_numpy(itr).to(device)
        mi = fit_ip_rimm_scpa_swa_fold(seed + 19, True, use_usable_shutoff, True, ip_cfg, grp_arr, gd, sc0, jac_g, itr, batch_size, ep_in, 1.8e-3, device)
        with torch.inference_mode():
            o_v, o_t = _fwd_rimm(mi, gd, sc0, jac_g, iva_g), _fwd_rimm(mi, gd, sc0, jac_g, itr_g)
            oof_ml[vml], oof_pk[vml] = o_v["logits"].cpu().numpy(), o_v["paths"].cpu().numpy()
            oof_snp[vml] = _fwd_rimm_nopose(mi, gd, sc0, jac_g, iva_g)["paths"][:, 0].cpu().numpy()
        ch_i = _fit_cond_precursor_head(seed + 19, st_id["feat20"], o_t["act_logits"].detach(), gd["y_act"][itr_g], gd["valid_act"][itr_g], itr, device)
        with torch.inference_mode():
            oof_cal[vml] = ch_i(st_id["feat20"][iva_g], o_v["act_logits"]).cpu().numpy()
    pt = fit_source_pose_trust_rules(st_id["cv_l2"][tr], oof_snp, oof_pk[:, 0], truth_np[tr], _sub_obs(st_id["obs_pt"], tr), grp_arr[tr])["foot_turn_pose"]
    ft, _ = apply_foot_turn_pose_trust(oof_snp, oof_pk[:, 0], _sub_obs(st_id["obs_pt"], tr), pt)
    med_st = float(np.median(onset_np[tr][ya_np[tr, 0], 0]) * dt) if ya_np[tr, 0].any() else (0.7 if dt < 0.2 else 0.8)
    st_o2, sp_o2 = build_delayed_onset_start_stop_candidates(st_id["hist"][tr], st_id["cor_xy"][tr], np.full(ntr, med_st), st_id["fut_s_np"][tr], dt_obs=dt, strict_o2_zero_fallback=True)
    oa = oof_pk.copy(); oa[:, 0], oa[:, 1], oa[:, 2] = ft, st_o2, sp_o2
    a_p, b_p, beta_p = _fit_sym_platt_5class(oof_ml, oof_cal, oa, truth_np[tr], ya_np[tr], va_np[tr])
    pc = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * a_p[None] + b_p[None], -30.0, 30.0)))
    med = oa[np.arange(ntr), select_medoid_expected_ade(oa, oof_ml, pc, va_np[tr], beta=beta_p)]
    coup_ip = fit_ip_oof_regime_coupler(pk_tr, ft, med, truth_np[tr], st_id["path_len"][tr], s_kin_tr, pc[:, :4].max(axis=1), grp_arr[tr])
    c_est, c_new = _fit_shared_high_track_age_couplers(pk_tr, ft, med, truth_np[tr], st_id["path_len"][tr], s_hn_tr, pc[:, :4].max(axis=1), grp_arr[tr], b_new[tr])
    with torch.inference_mode():
        otrf = _fwd_rimm(m_ip, gd, sc0, jac_g, tr_g)
    chf = _fit_cond_precursor_head(seed, st_id["feat20"], otrf["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr, device)
    return {"dt": dt, "ip_cfg": ip_cfg, "m_ip": m_ip, "chf": chf, "pt": pt, "med_st": med_st, "a": a_p, "b": b_p, "beta": beta_p, "coup_ip": coup_ip, "coup_est": c_est, "coup_new": c_new}


def _infer_joint_ip_and_ta(st: dict, b_new: np.ndarray, idx: np.ndarray, idx_g: torch.Tensor, fit: dict) -> dict[str, np.ndarray]:
    dt = fit["dt"]
    with torch.inference_mode():
        z_out = compute_zigzag_inertial_anchor(st["gd"]["history"][idx_g], st["gd"]["obs_dt"][idx_g], st["gd"]["fut_s"][idx_g], **fit["ip_cfg"])
        pk = st["hist"][idx, -1:, :] + z_out["disp_world"].cpu().numpy()
        s_kin = z_out["s_kin"].cpu().numpy()
        jac_sub = st["jac"][idx_g] if st["jac"] is not None else None
        s_hn = compute_homography_denoised_innovation(st["gd"]["history"][idx_g], st["gd"]["obs_dt"][idx_g], jac_sub, sigma_px=1.5).cpu().numpy()
        ot = _fwd_rimm(fit["m_ip"], st["gd"], st["sc"], st["jac"], idx_g)
        ot_np = _fwd_rimm_nopose(fit["m_ip"], st["gd"], st["sc"], st["jac"], idx_g)
        cal = fit["chf"](st["feat20"][idx_g], ot["act_logits"]).cpu().numpy()
    pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
    p_ft, _ = apply_foot_turn_pose_trust(ot_np["paths"].cpu().numpy()[:, 0], pwt[:, 0], _sub_obs(st["obs_pt"], idx), fit["pt"])
    stt_o2, spt_o2 = build_delayed_onset_start_stop_candidates(st["hist"][idx], st["cor_xy"][idx], np.full(len(idx), fit["med_st"]), st["fut_s_np"][idx], dt_obs=dt, strict_o2_zero_fallback=True)
    va_d = np.ones((len(idx), 5), dtype=bool)
    pwa = pwt.copy(); pwa[:, 0], pwa[:, 1], pwa[:, 2] = p_ft, stt_o2, spt_o2
    pct = 1.0 / (1.0 + np.exp(-np.clip(cal * fit["a"][None] + fit["b"][None], -30.0, 30.0)))
    med = pwa[np.arange(len(idx)), select_medoid_expected_ade(pwa, lgt, pct, va_d, beta=fit["beta"])]
    pm, plen = pct[:, :4].max(axis=1), st["path_len"][idx]
    pr_ip = apply_ip_regime_coupler(pk, p_ft, med, plen, s_kin, pm, fit["coup_ip"])
    pr_est = apply_hn_hermite_coupler(pk, p_ft, med, plen, s_hn, pm, fit["coup_est"])
    pr_new = apply_hn_hermite_coupler(pk, p_ft, med, plen, s_hn, pm, fit["coup_new"])
    pr_new_zi = apply_hn_hermite_coupler(pk, p_ft, med, plen, s_hn, pm, {**fit["coup_new"], "alpha_low0": 0.0, "alpha_low_inn": 0.0, "wm_low_inn": 0.0})
    bn = b_new[idx][:, None, None]
    return {
        "IP_RIMM_SCPA_StrictO2_Top1": pr_ip,
        "TA_IP_SharedHigh_DataDriven": np.where(bn, pr_new, pr_est),
        "TA_IP_SharedHigh_NewTrackPassivity": np.where(bn, pr_new_zi, pr_est),
    }


def _summarize_10s_stratum(err10: dict[str, np.ndarray], msk: np.ndarray, grp: np.ndarray, unit: np.ndarray) -> dict:
    ug = sorted(set(grp[msk].tolist()))
    g_m, u_m = grp[msk], unit[msk]
    models = {k: _seed_dist_stats(v, msk, grp) for k, v in err10.items()}
    ci = {}
    cv_m = err10["Last2_CV"][:, msk, :2].mean(axis=0)
    pr_m = err10["Primary_Top1_CondMedoid"][:, msk, :2].mean(axis=0)
    for k in W55_ARMS:
        em = err10[k][:, msk, :2].mean(axis=0)
        if len(ug) == 4:
            ci[f"{k}_minus_Last2_CV_4site"] = safe_site_clip_ci(em - cv_m, g_m, u_m)
            ci[f"{k}_minus_Primary_Top1_4site"] = safe_site_clip_ci(em - pr_m, g_m, u_m)
        ci[f"{k}_minus_Last2_CV_pooled"] = _pooled_clip_bootstrap_ci(em - cv_m, u_m)
    return {"n_windows": int(msk.sum()), "models": models, "paired_10seed_ci95": ci}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--cache-npz", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    device = torch.device("cpu")
    torch.set_num_threads(2)
    t0 = time.time()
    b = _load_pinns_bundle_w40(_build_args_ns(args.inp_dir, repo_dir), device)
    b["gd"]["bbox_h"] = b["bbox"][:, :, 3].to(device)
    b["gd"]["ank_conf"] = (0.5 * (b["kpts"][:, :, 15, 2] + b["kpts"][:, :, 16, 2])).clamp(0.0, 1.0).to(device)
    b_new_p = compute_pinns_causal_midclip_new_bit(args.inp_dir)
    gd, grp_arr, jac_g = b["gd"], b["grp"], b["jac"]
    with torch.inference_mode():
        sc0 = compute_split_anatomical_covisibility(b["kpts"].to(device), b["bbox"].to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    ceph0 = extract_coco17_cephalocaudal_and_gaze(b["kpts"].numpy(), b["bbox"].numpy(), gd["pose_vec_world"].cpu().numpy(), gd["bio_even"].cpu().numpy(), gd["signed_knee"].cpu().numpy())
    st_id = _build_state_from_extracted(b, sc0, ceph0, np.eye(2, dtype=np.float64), device)

    ep_new = {nm: np.zeros((len(EXTRA_SEEDS_5), len(b["hist"]), 6), dtype=np.float64) for nm in W55_ARMS}
    for si, seed in enumerate(EXTRA_SEEDS_5):
        for held in sorted(set(grp_arr.tolist())):
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            fit = _fit_joint_ip_and_ta_fold(seed, True, grp_arr, gd, sc0, jac_g, st_id, b["truth"], b["ya"], b["va"], b["onset"], b_new_p, tr, 0.1, 128, args.epochs, device)
            o0 = _infer_joint_ip_and_ta(st_id, b_new_p, te, torch.from_numpy(te).to(device), fit)
            for nm in W55_ARMS:
                ep_new[nm][si, te] = horizon_and_post_onset_errors(o0[nm], b["truth"][te], b["onset"][te], dt=0.1)
        print(f"[W55 PINNS new-seed] seed={seed} ({si+1}/{len(EXTRA_SEEDS_5)}) elapsed={time.time()-t0:.1f}s", flush=True)

    with open(args.inp_dir / "jrdb_cache.pkl", "rb") as f:
        j_data, _ = pickle.load(f)
    h_j, t_j = j_data["history"].numpy(), j_data["truth"].numpy()
    ya_j, va_j, on_j, is_b = j_data["y_act"], j_data["valid_act"], j_data["onset"], j_data["is_blind"]
    b_new_j = np.asarray(j_data["e_true"], dtype=bool)
    tr_j, te_j = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    gd_j = {k: j_data[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd_j["obs_dt"] = torch.full((len(h_j), 1), 0.4, dtype=torch.float64, device=device)
    gd_j["fut_s"] = torch.from_numpy(np.broadcast_to(np.arange(1, t_j.shape[1] + 1, dtype=np.float64)[None, :] * 0.4, (len(h_j), t_j.shape[1])).copy()).to(device)
    gd_j["y_act"], gd_j["valid_act"] = torch.from_numpy(ya_j).to(device), torch.from_numpy(va_j).to(device)
    jb = {"gd": gd_j, "jac": None, "hist": h_j, "bbox": torch.from_numpy(j_data["boxes_2d"])}
    ceph3 = extract_blazepose33_cephalocaudal_and_gaze(j_data["joints_3d"], j_data["pose_vec_world"].numpy(), j_data["bio_even"].numpy(), j_data["signed_knee"].numpy())
    with torch.inference_mode():
        scj = compute_split_anatomical_covisibility(None, None, gd_j["bio_even"], gd_j["pose_vec_world"], gd_j["signed_knee"], gd_j["quality"])
    stj_id = _build_state_from_extracted(jb, scj, ceph3, np.eye(2, dtype=np.float64), device)
    ej_new = {nm: np.zeros((len(EXTRA_SEEDS_5), len(te_j), 6), dtype=np.float64) for nm in W55_ARMS}
    for si, seed in enumerate(EXTRA_SEEDS_5):
        fitj = _fit_joint_ip_and_ta_fold(seed, False, j_data["location"], gd_j, scj, None, stj_id, t_j, ya_j, va_j, on_j, b_new_j, tr_j, 0.4, 96, args.epochs, device)
        oj0 = _infer_joint_ip_and_ta(stj_id, b_new_j, te_j, torch.from_numpy(te_j).to(device), fitj)
        for nm in W55_ARMS:
            ej_new[nm][si] = horizon_and_post_onset_errors(oj0[nm], t_j[te_j], on_j[te_j], dt=0.4)
        print(f"[W55 JRDB new-seed] seed={seed} ({si+1}/{len(EXTRA_SEEDS_5)}) elapsed={time.time()-t0:.1f}s", flush=True)

    w45c = np.load(args.inp_dir / "w45_5seed_trajectories_cache.npz", allow_pickle=False)
    w46c = np.load(args.inp_dir / "w46_5seed_ip_cache.npz", allow_pickle=False)
    w54c = np.load(args.inp_dir / "w54_5seed_ta_ip_cache.npz", allow_pickle=False)
    p10 = {
        "Last2_CV": np.concatenate([w45c["perr__Last2_CV"], w45c["perr__Last2_CV"]], axis=0),
        "Primary_Top1_CondMedoid": np.concatenate([w45c["perr__Primary_Top1_CondMedoid"], w45c["perr__Primary_Top1_CondMedoid"]], axis=0),
        "IP_RIMM_SCPA_StrictO2_Top1": np.concatenate([w46c["perr__IP_RIMM_SCPA_StrictO2_Top1"], ep_new["IP_RIMM_SCPA_StrictO2_Top1"]], axis=0),
        "TA_IP_SharedHigh_DataDriven": np.concatenate([w54c["perr__TA_IP_SharedHigh_DataDriven"], ep_new["TA_IP_SharedHigh_DataDriven"]], axis=0),
        "TA_IP_SharedHigh_NewTrackPassivity": np.concatenate([w54c["perr__TA_IP_SharedHigh_NewTrackPassivity"], ep_new["TA_IP_SharedHigh_NewTrackPassivity"]], axis=0),
    }
    j10 = {
        "Last2_CV": np.concatenate([w45c["jerr__Last2_CV"], w45c["jerr__Last2_CV"]], axis=0),
        "Primary_Top1_CondMedoid": np.concatenate([w45c["jerr__Primary_Top1_CondMedoid"], w45c["jerr__Primary_Top1_CondMedoid"]], axis=0),
        "IP_RIMM_SCPA_StrictO2_Top1": np.concatenate([w46c["jerr__IP_RIMM_SCPA_StrictO2_Top1"], ej_new["IP_RIMM_SCPA_StrictO2_Top1"]], axis=0),
        "TA_IP_SharedHigh_DataDriven": np.concatenate([w54c["jerr__TA_IP_SharedHigh_DataDriven"], ej_new["TA_IP_SharedHigh_DataDriven"]], axis=0),
        "TA_IP_SharedHigh_NewTrackPassivity": np.concatenate([w54c["jerr__TA_IP_SharedHigh_NewTrackPassivity"], ej_new["TA_IP_SharedHigh_NewTrackPassivity"]], axis=0),
    }
    if args.cache_npz is not None:
        np.savez_compressed(args.cache_npz, **{f"p10__{k}": v for k, v in p10.items()}, **{f"j10__{k}": v for k, v in j10.items()})

    d5 = np.linalg.norm(np.diff(b["hist"], axis=1), axis=-1).sum(axis=1)
    sig_p = compute_three_observable_cv_signals(b["hist"], gd["obs_dt"].cpu().numpy(), gd["fut_s"].cpu().numpy(), gd["quality"].cpu().numpy(), gd["m_pose"].cpu().numpy(), gd["pose_vec_world"].cpu().numpy(), b["bbox"][:, :, 3].numpy(), gd["edges"].cpu().numpy(), gd["is_car"].cpu().numpy(), gd["nbr_mask"].cpu().numpy())
    st = b["strata"]
    j_d = np.linalg.norm(np.diff(h_j[te_j], axis=1), axis=-1).sum(axis=1)
    j_grp = np.array([str(x) for x in j_data["scene"][te_j]])
    j_unit = np.array([f"{j_data['scene'][i]}__{i // 10}" for i in te_j])
    doc = {
        "wave": "wave55_10seed_ip_rimm_and_ta_ip_stability_audit",
        "seeds_10": list(ALL_SEEDS_10),
        "scope_separation": {
            "IP_RIMM_SCPA_StrictO2_Top1": {"pure_5frame_only": True, "uses_past_tracker_age_bit_t_le_t0": False},
            "TA_IP_SharedHigh_DataDriven": {"pure_5frame_only": False, "uses_past_tracker_age_bit_t_le_t0": True},
            "TA_IP_SharedHigh_NewTrackPassivity": {"pure_5frame_only": False, "uses_past_tracker_age_bit_t_le_t0": True},
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "pinns_4site_loso_10seed": {
            "core_74": _summarize_10s_stratum(p10, st["core_explicit_short_phys_lt0p5m"], b["grp"], b["unit"]),
            "visible_ctrl_lowdisp_86": _summarize_10s_stratum(p10, np.asarray(st["explicit_matched_visible_ctrl_118"], bool) & (d5 < 0.50), b["grp"], b["unit"]),
            "all_observable_lowdisp_1121": _summarize_10s_stratum(p10, d5 < 0.50, b["grp"], b["unit"]),
            "all_1482": _summarize_10s_stratum(p10, st["all_1482"], b["grp"], b["unit"]),
            "explicit_118": _summarize_10s_stratum(p10, st["explicit_phys_emergence_118"], b["grp"], b["unit"]),
            "turn_55": _summarize_10s_stratum(p10, st["explicit_phys_emergence_turn_only"], b["grp"], b["unit"]),
            "car_99": _summarize_10s_stratum(p10, sig_p["true_car_ttc_le4s"], b["grp"], b["unit"]),
        },
        "jrdb_heldout_3recordings_10seed": {
            "lowdisp_76": _summarize_10s_stratum(j10, b_new_j[te_j] & (j_d < 0.50), j_grp, j_unit),
            "turn_47": _summarize_10s_stratum(j10, (ya_j[te_j, 2] & va_j[te_j, 2]) | (ya_j[te_j, 3] & va_j[te_j, 3]), j_grp, j_unit),
            "all_1124": _summarize_10s_stratum(j10, np.ones(len(te_j), dtype=bool), j_grp, j_unit),
        },
    }
    raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
