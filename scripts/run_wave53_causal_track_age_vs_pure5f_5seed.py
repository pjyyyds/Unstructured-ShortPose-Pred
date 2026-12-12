"""Wave 53: Pure 5-Frame vs. Causal Online Tracker-Age (1-Bit t<=t0) Intervention Audit (5 Seeds).

Explicitly separates two causal observability regimes (zero human occlusion labels, zero future GT):
  1. Pure 5-Frame Regime (`pure_5frame_only = True`): model sees ONLY the 5 frames [t-4..t0].
     Cannot distinguish newly acquired mid-clip tracks from already-tracked open-view walkers,
     producing the exact LowDisp-1,121 vs. Core-74 Pareto boundary (Waves 46-50).
  2. Causal Online Tracker-Age Regime (`pure_5frame_only = False`, `uses_t_le_t0_tracker_age_bit = True`):
     exposes a single O(2)-invariant 1-bit online tracker state `b_new(t0) = 1[age(t0) <= 5 and t_start > 4]`
     computed strictly from past tracker timestamps t <= t0 (zero human ori_*.mp4 audit labels),
     fitting separate Hermite passivity couplers on `b_new=0` and `b_new=1` strictly on source-site OOF.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.audit_pinns_observations import source_frames
from scripts.run_wave18_conflict_gated_interaction_5seed import safe_site_clip_ci
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave29_pinns_pcr6_emergence import SEEDS
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40
from scripts.run_wave45_same_path_o2_and_cache_5seed import (
    O2_TRANSFORMS,
    _build_args_ns,
    _build_state_from_extracted,
    _build_state_from_raw_keypoints,
    _load_pinns_raw_camera_aux,
)
from scripts.run_wave49_hn_ip_pareto_frontier_5seed import _fwd_rimm, _fwd_rimm_nopose, _sub_obs
from src.models.apa_precursor_leadtime import build_delayed_onset_start_stop_candidates
from src.models.cephalocaudal_and_car_gaze import extract_coco17_cephalocaudal_and_gaze
from src.models.cond_precursor_ranker import select_medoid_expected_ade
from src.models.cv_fallback_selector import compute_three_observable_cv_signals
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.emergence_maneuver_6slot import horizon_and_post_onset_errors
from src.models.hn_ip_rimm_scpa import apply_hn_hermite_coupler, compute_homography_denoised_innovation
from src.models.ip_rimm_scpa import compute_zigzag_inertial_anchor
from src.models.pose_trust_gate import apply_foot_turn_pose_trust


def compute_pinns_causal_midclip_new_bit(inp_dir: Path) -> np.ndarray:
    """100% causal online tracker bit: 1 iff track has <=5 past frames at t0 and t_start > 4."""
    p = np.load(inp_dir / "pose.npz", allow_pickle=False)
    lbl_cache: dict[str, dict] = {}
    out = np.zeros(len(p["clip"]), dtype=bool)
    for i, (c, pid, t0) in enumerate(zip(p["clip"], p["person_id"], p["t0"])):
        cs = str(c)
        if cs not in lbl_cache:
            lbl_cache[cs], *_ = source_frames(inp_dir / "pinns_meta" / "labels" / (cs + ".txt"))
        past = [t for t in lbl_cache[cs][int(pid)] if t <= int(t0)]
        out[i] = (0 < len(past) <= 5) and (min(past) > 4)
    return out


def fit_wide_hermite_coupler_subset(
    oof_kin: np.ndarray, oof_s0: np.ndarray, oof_med: np.ndarray, oof_gt: np.ndarray,
    oof_plen: np.ndarray, oof_skin: np.ndarray, oof_pman: np.ndarray, oof_grp: np.ndarray,
) -> dict[str, float]:
    """Fit Hermite coupler on a causal subset of source OOF (zero human/stratum labels)."""
    u_g = sorted(set(oof_grp.tolist()))
    low_m = oof_plen < 0.50
    hi_m = ~low_m

    def _eq(pr: np.ndarray, gt: np.ndarray, gr: np.ndarray) -> float:
        ade = np.linalg.norm(pr - gt, axis=-1).mean(axis=-1)
        return float(np.mean([ade[gr == g].mean() for g in u_g if np.any(gr == g)]))

    best_ah, best_wh, best_eh = 1.0, 1.0, np.inf
    if hi_m.any():
        for ah in (0.50, 0.85, 1.0):
            for wh in (0.0, 0.50, 1.0):
                pr_h = (1.0 - wh) * ((1.0 - ah) * oof_kin[hi_m] + ah * oof_s0[hi_m]) + wh * oof_med[hi_m]
                eh = _eq(pr_h, oof_gt[hi_m], oof_grp[hi_m])
                if eh + 1e-7 < best_eh:
                    best_eh, best_ah, best_wh = eh, float(ah), float(wh)

    best_cfg = {"alpha_low0": 0.0, "alpha_low_inn": 0.0, "wm_low_inn": 0.0, "tau_man": 0.65, "alpha_high": best_ah, "wm_high": best_wh, "edge0": 0.48, "edge1": 0.72}
    p0 = apply_hn_hermite_coupler(oof_kin, oof_s0, oof_med, oof_plen, oof_skin, oof_pman, best_cfg)
    best_obj = _eq(p0[low_m], oof_gt[low_m], oof_grp[low_m]) if low_m.any() else _eq(p0, oof_gt, oof_grp)
    for al0 in (0.0, 0.25, 0.65, 1.0):
        for ali in (0.0, 0.35, 0.75):
            for wmi in (0.0, 0.30, 0.65):
                for tm in (0.50, 0.65):
                    cand = {"alpha_low0": float(al0), "alpha_low_inn": float(ali), "wm_low_inn": float(wmi), "tau_man": float(tm), "alpha_high": best_ah, "wm_high": best_wh, "edge0": 0.48, "edge1": 0.72}
                    pr = apply_hn_hermite_coupler(oof_kin, oof_s0, oof_med, oof_plen, oof_skin, oof_pman, cand)
                    sc_v = _eq(pr[low_m], oof_gt[low_m], oof_grp[low_m]) if low_m.any() else _eq(pr, oof_gt, oof_grp)
                    if sc_v + 1e-7 < best_obj:
                        best_obj, best_cfg = sc_v, cand
    return best_cfg


def _fit_ta_fold(
    seed: int, grp_arr: np.ndarray, gd: dict, sc0: dict | None, jac_g: torch.Tensor | None,
    st_id: dict, truth_np: np.ndarray, ya_np: np.ndarray, va_np: np.ndarray, onset_np: np.ndarray,
    b_new: np.ndarray, tr: np.ndarray, dt: float, batch_size: int, epochs: int, device: torch.device,
) -> dict:
    from scripts.run_wave23_pinns_video_audit_and_6slot_ranker import _fit_cond_precursor_head
    from scripts.run_wave46_ip_rimm_scpa_candidate_upgrade_5seed import _fit_sym_platt_5class
    from src.models.hn_ip_rimm_scpa import fit_hn_ip_rimm_scpa_swa_fold
    from src.models.ip_rimm_scpa import calibrate_source_zigzag_anchor
    from src.models.pose_trust_gate import fit_source_pose_trust_rules

    tr_g = torch.from_numpy(tr).to(device)
    ip_cfg = calibrate_source_zigzag_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], grp_arr[tr])
    with torch.inference_mode():
        pk_tr = st_id["hist"][tr, -1:, :] + compute_zigzag_inertial_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **ip_cfg)["disp_world"].cpu().numpy()
        s_hn_tr = compute_homography_denoised_innovation(gd["history"][tr_g], gd["obs_dt"][tr_g], jac_g[tr_g] if jac_g is not None else None, sigma_px=1.5).cpu().numpy()
    m_hn = fit_hn_ip_rimm_scpa_swa_fold(seed, True, 1.5, ip_cfg, grp_arr, gd, sc0, jac_g, tr, batch_size, epochs, 1.8e-3, device)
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
        mi = fit_hn_ip_rimm_scpa_swa_fold(seed + 19, True, 1.5, ip_cfg, grp_arr, gd, sc0, jac_g, itr, batch_size, ep_in, 1.8e-3, device)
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
    pman = pc[:, :4].max(axis=1)
    bn_tr = b_new[tr]
    c_est = fit_wide_hermite_coupler_subset(pk_tr[~bn_tr], ft[~bn_tr], med[~bn_tr], truth_np[tr][~bn_tr], st_id["path_len"][tr][~bn_tr], s_hn_tr[~bn_tr], pman[~bn_tr], grp_arr[tr][~bn_tr])
    c_new = fit_wide_hermite_coupler_subset(pk_tr[bn_tr], ft[bn_tr], med[bn_tr], truth_np[tr][bn_tr], st_id["path_len"][tr][bn_tr], s_hn_tr[bn_tr], pman[bn_tr], grp_arr[tr][bn_tr])
    with torch.inference_mode():
        otrf = _fwd_rimm(m_hn, gd, sc0, jac_g, tr_g)
    chf = _fit_cond_precursor_head(seed, st_id["feat20"], otrf["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr, device)
    return {"dt": dt, "ip_cfg": ip_cfg, "m_hn": m_hn, "chf": chf, "pt": pt, "med_st": med_st, "a": a_p, "b": b_p, "beta": beta_p, "coup_est": c_est, "coup_new": c_new}


def _infer_ta_single_path(st: dict, b_new: np.ndarray, idx: np.ndarray, idx_g: torch.Tensor, fit: dict) -> dict[str, np.ndarray]:
    dt = fit["dt"]
    with torch.inference_mode():
        pk = st["hist"][idx, -1:, :] + compute_zigzag_inertial_anchor(st["gd"]["history"][idx_g], st["gd"]["obs_dt"][idx_g], st["gd"]["fut_s"][idx_g], **fit["ip_cfg"])["disp_world"].cpu().numpy()
        jac_sub = st["jac"][idx_g] if st["jac"] is not None else None
        s_hn = compute_homography_denoised_innovation(st["gd"]["history"][idx_g], st["gd"]["obs_dt"][idx_g], jac_sub, sigma_px=1.5).cpu().numpy()
        ot = _fwd_rimm(fit["m_hn"], st["gd"], st["sc"], st["jac"], idx_g)
        ot_np = _fwd_rimm_nopose(fit["m_hn"], st["gd"], st["sc"], st["jac"], idx_g)
        cal = fit["chf"](st["feat20"][idx_g], ot["act_logits"]).cpu().numpy()
    pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
    pwt_np = ot_np["paths"].cpu().numpy()
    p_ft, _ = apply_foot_turn_pose_trust(pwt_np[:, 0], pwt[:, 0], _sub_obs(st["obs_pt"], idx), fit["pt"])
    stt_o2, spt_o2 = build_delayed_onset_start_stop_candidates(st["hist"][idx], st["cor_xy"][idx], np.full(len(idx), fit["med_st"]), st["fut_s_np"][idx], dt_obs=dt, strict_o2_zero_fallback=True)
    va_d = np.ones((len(idx), 5), dtype=bool)
    pwa = pwt.copy(); pwa[:, 0], pwa[:, 1], pwa[:, 2] = p_ft, stt_o2, spt_o2
    pct = 1.0 / (1.0 + np.exp(-np.clip(cal * fit["a"][None] + fit["b"][None], -30.0, 30.0)))
    med = pwa[np.arange(len(idx)), select_medoid_expected_ade(pwa, lgt, pct, va_d, beta=fit["beta"])]
    pm = pct[:, :4].max(axis=1)
    plen = st["path_len"][idx]
    pr_est = apply_hn_hermite_coupler(pk, p_ft, med, plen, s_hn, pm, fit["coup_est"])
    pr_new = apply_hn_hermite_coupler(pk, p_ft, med, plen, s_hn, pm, fit["coup_new"])
    z_cfg = {**fit["coup_new"], "alpha_low0": 0.0, "alpha_low_inn": 0.0, "wm_low_inn": 0.0}
    pr_new_zi = apply_hn_hermite_coupler(pk, p_ft, med, plen, s_hn, pm, z_cfg)
    bn = b_new[idx][:, None, None]
    return {
        "TA_HN_IP_StrictO2_DataDriven": np.where(bn, pr_new, pr_est),
        "TA_HN_IP_StrictO2_NewTrackPassivity": np.where(bn, pr_new_zi, pr_est),
    }


def _summarize_w53(err_d: dict[str, np.ndarray], msk: np.ndarray, grp: np.ndarray, unit: np.ndarray) -> dict:
    ug = sorted(set(grp[msk].tolist()))
    g_m, u_m = grp[msk], unit[msk]
    models = {}
    for k, v in err_d.items():
        em = v[:, msk, :2].mean(axis=0)
        models[k] = {
            "group_equal": {
                "ade1_m": round(float(np.mean([em[g_m == g, 0].mean() for g in ug])), 6),
                "fde1_m": round(float(np.mean([em[g_m == g, 1].mean() for g in ug])), 6),
            },
            "pooled": {"ade1_m": round(float(em[:, 0].mean()), 6), "fde1_m": round(float(em[:, 1].mean()), 6)},
        }
    ci = {}
    cv_m = err_d["Last2_CV"][:, msk, :2].mean(axis=0)
    for k in ("TA_HN_IP_StrictO2_DataDriven", "TA_HN_IP_StrictO2_NewTrackPassivity"):
        em = err_d[k][:, msk, :2].mean(axis=0)
        if len(ug) == 4:
            ci[f"{k}_minus_Last2_CV_4site"] = safe_site_clip_ci(em - cv_m, g_m, u_m)
        ci[f"{k}_minus_Last2_CV_pooled"] = _pooled_clip_bootstrap_ci(em - cv_m, u_m)
    return {"n_windows": int(msk.sum()), "models": models, "paired_ci95": ci}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    device = torch.device("cpu")
    torch.set_num_threads(2)
    t0 = time.time()
    b = _load_pinns_bundle_w40(_build_args_ns(args.inp_dir, repo_dir), device)
    b["gd"]["bbox_h"] = b["bbox"][:, :, 3].to(device)
    b["gd"]["ank_conf"] = (0.5 * (b["kpts"][:, :, 15, 2] + b["kpts"][:, :, 16, 2])).clamp(0.0, 1.0).to(device)
    raw_cam = _load_pinns_raw_camera_aux(args.inp_dir / "pinns_meta", args.inp_dir / "pose.npz")
    b_new_p = compute_pinns_causal_midclip_new_bit(args.inp_dir)

    gd, grp_arr, jac_g = b["gd"], b["grp"], b["jac"]
    with torch.inference_mode():
        sc0 = compute_split_anatomical_covisibility(b["kpts"].to(device), b["bbox"].to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    ceph0 = extract_coco17_cephalocaudal_and_gaze(b["kpts"].numpy(), b["bbox"].numpy(), gd["pose_vec_world"].cpu().numpy(), gd["bio_even"].cpu().numpy(), gd["signed_knee"].cpu().numpy())
    st_id = _build_state_from_extracted(b, sc0, ceph0, np.eye(2, dtype=np.float64), device)
    st_ext = {tnm: _build_state_from_extracted(b, sc0, ceph0, gm, device) for tnm, gm in O2_TRANSFORMS.items()}
    st_raw = {tnm: _build_state_from_raw_keypoints(b, raw_cam, gm, device) for tnm, gm in O2_TRANSFORMS.items()}

    arms = ("TA_HN_IP_StrictO2_DataDriven", "TA_HN_IP_StrictO2_NewTrackPassivity")
    n = len(b["hist"])
    err_p = {nm: np.zeros((len(SEEDS), n, 6), dtype=np.float64) for nm in arms}
    o2_ext = {f"{nm}__{tn}": 0.0 for nm in arms for tn in O2_TRANSFORMS}
    o2_raw = {f"{nm}__{tn}": 0.0 for nm in arms for tn in O2_TRANSFORMS}
    fold_cfgs = []
    for si, seed in enumerate(SEEDS):
        for held in sorted(set(grp_arr.tolist())):
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_g = torch.from_numpy(te).to(device)
            fit = _fit_ta_fold(seed, grp_arr, gd, sc0, jac_g, st_id, b["truth"], b["ya"], b["va"], b["onset"], b_new_p, tr, 0.1, 128, args.epochs, device)
            if si == 0:
                fold_cfgs.append({"held_site": held, "coup_est": fit["coup_est"], "coup_new": fit["coup_new"]})
            o0 = _infer_ta_single_path(st_id, b_new_p, te, te_g, fit)
            for nm in arms:
                err_p[nm][si, te] = horizon_and_post_onset_errors(o0[nm], b["truth"][te], b["onset"][te], dt=0.1)
            if si == 0:
                for tnm, gm in O2_TRANSFORMS.items():
                    oe = _infer_ta_single_path(st_ext[tnm], b_new_p, te, te_g, fit)
                    orw = _infer_ta_single_path(st_raw[tnm], b_new_p, te, te_g, fit)
                    for nm in arms:
                        o2_ext[f"{nm}__{tnm}"] = max(o2_ext[f"{nm}__{tnm}"], float(np.linalg.norm((o0[nm] @ gm.T) - oe[nm], axis=-1).max()))
                        o2_raw[f"{nm}__{tnm}"] = max(o2_raw[f"{nm}__{tnm}"], float(np.linalg.norm((o0[nm] @ gm.T) - orw[nm], axis=-1).max()))
        print(f"[W53 PINNS] seed={seed} ({si+1}/{len(SEEDS)}) elapsed={time.time()-t0:.1f}s", flush=True)

    w45c = np.load(args.inp_dir / "w45_5seed_trajectories_cache.npz", allow_pickle=False)
    w46c = np.load(args.inp_dir / "w46_5seed_ip_cache.npz", allow_pickle=False)
    w49c = np.load(args.inp_dir / "w49_5seed_cache.npz", allow_pickle=False)
    all_err = {
        "Last2_CV": w45c["perr__Last2_CV"],
        "Primary_Top1_CondMedoid": w45c["perr__Primary_Top1_CondMedoid"],
        "IP_RIMM_SCPA_StrictO2_Top1": w46c["perr__IP_RIMM_SCPA_StrictO2_Top1"],
        "HN_IP_StrictO2_PopOpt": w49c["perr__HN_IP_StrictO2_PopOpt"],
        "HN_IP_StrictO2_ZeroInnovFixedPt": w49c["perr__HN_IP_StrictO2_ZeroInnovFixedPt"],
        **err_p,
    }
    d5 = np.linalg.norm(np.diff(b["hist"], axis=1), axis=-1).sum(axis=1)
    sig_p = compute_three_observable_cv_signals(b["hist"], gd["obs_dt"].cpu().numpy(), gd["fut_s"].cpu().numpy(), gd["quality"].cpu().numpy(), gd["m_pose"].cpu().numpy(), gd["pose_vec_world"].cpu().numpy(), b["bbox"][:, :, 3].numpy(), gd["edges"].cpu().numpy(), gd["is_car"].cpu().numpy(), gd["nbr_mask"].cpu().numpy())
    st = b["strata"]
    doc = {
        "wave": "wave53_causal_online_track_age_vs_pure5f_intervention_5seed",
        "scope_disclosure": {
            "pure_5frame_only": False,
            "uses_past_tracker_age_bit_t_le_t0": True,
            "uses_human_occlusion_or_emergence_labels": False,
            "uses_future_gt_at_inference": False,
            "note": "Explicitly separated from pure 5-frame models: tests whether 1-bit causal online tracker state 1[age(t0)<=5 and t_start>4] resolves the LowDisp-1,121 vs. Core-74 Pareto boundary.",
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "seed0_fold_coupler_configs": fold_cfgs,
        "pinns_4site_loso_5seed": {
            "core_74": _summarize_w53(all_err, st["core_explicit_short_phys_lt0p5m"], b["grp"], b["unit"]),
            "visible_ctrl_lowdisp_86": _summarize_w53(all_err, np.asarray(st["explicit_matched_visible_ctrl_118"], bool) & (d5 < 0.50), b["grp"], b["unit"]),
            "all_observable_lowdisp_1121": _summarize_w53(all_err, d5 < 0.50, b["grp"], b["unit"]),
            "all_1482": _summarize_w53(all_err, st["all_1482"], b["grp"], b["unit"]),
            "explicit_118": _summarize_w53(all_err, st["explicit_phys_emergence_118"], b["grp"], b["unit"]),
            "turn_55": _summarize_w53(all_err, st["explicit_phys_emergence_turn_only"], b["grp"], b["unit"]),
            "car_99": _summarize_w53(all_err, sig_p["true_car_ttc_le4s"], b["grp"], b["unit"]),
        },
        "same_path_o2_max_discrepancy_seed42": {"extracted_world_tensors": o2_ext, "raw_coco17_keypoints_and_homography": o2_raw},
    }
    raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
