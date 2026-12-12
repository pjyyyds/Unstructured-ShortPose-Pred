"""Wave 49: 5-Seed 4-Site LOSO & JRDB Pareto Frontier Audit for HN-IP-RIMM-SCPA.

Evaluates Homography-Noise-Denoised Inertial-Passivity RIMM-SCPA (`HN-IP-RIMM-SCPA`)
under two strictly zero-leakage source-calibrated operating modes on the exact same weights:
  - `HN_IP_StrictO2_PopOpt`: unconstrained source-OOF site-equal ADE minimization.
  - `HN_IP_StrictO2_ZeroInnovFixedPt`: control-theoretic zero-innovation passivity fixed point
    (`alpha_low0 = 0`: zero homography-denoised velocity innovation preserves exact inertial
    continuation below 0.48 m; maneuver coupling fitted strictly on source OOF).
Quantifies the exact Pareto trade-off between all observable low-displacement windows
(`all_lowdisp_1121`, d_hist < 0.50 m) and newly-unoccluded continuation (`Core-74`),
with full 5-transform O(2) equivariance from both extracted world tensors and raw 2D keypoints.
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
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40
from scripts.run_wave45_same_path_o2_and_cache_5seed import (
    O2_TRANSFORMS,
    _build_args_ns,
    _build_state_from_extracted,
    _build_state_from_raw_keypoints,
    _load_pinns_raw_camera_aux,
)
from scripts.run_wave46_ip_rimm_scpa_candidate_upgrade_5seed import _fit_sym_platt_5class
from src.models.apa_precursor_leadtime import build_delayed_onset_start_stop_candidates
from src.models.cephalocaudal_and_car_gaze import (
    extract_blazepose33_cephalocaudal_and_gaze,
    extract_coco17_cephalocaudal_and_gaze,
)
from src.models.cond_precursor_ranker import build_conditioned_precursor_features, select_medoid_expected_ade
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.emergence_maneuver_6slot import horizon_and_post_onset_errors
from src.models.hn_ip_rimm_scpa import (
    apply_hn_hermite_coupler,
    compute_homography_denoised_innovation,
    fit_hn_ip_rimm_scpa_swa_fold,
    fit_hn_source_coupler,
)
from src.models.ip_rimm_scpa import calibrate_source_zigzag_anchor, compute_zigzag_inertial_anchor
from src.models.pose_trust_gate import apply_foot_turn_pose_trust, fit_source_pose_trust_rules

W49_ARMS = (
    "HN_Slot0_PoseTrust",
    "HN_IP_StrictO2_PopOpt",
    "HN_IP_StrictO2_ZeroInnovFixedPt",
    "HN_IP_SameWeight_PoseOff_PopOpt",
)


def _infer_w49_single_path(st: dict, idx: np.ndarray, idx_g: torch.Tensor, fit: dict) -> dict[str, np.ndarray]:
    dt = fit["dt"]
    with torch.inference_mode():
        z_out = compute_zigzag_inertial_anchor(st["gd"]["history"][idx_g], st["gd"]["obs_dt"][idx_g], st["gd"]["fut_s"][idx_g], **fit["ip_cfg"])
        pk = st["hist"][idx, -1:, :] + z_out["disp_world"].cpu().numpy()
        jac_sub = st["jac"][idx_g] if st["jac"] is not None else None
        s_hn = compute_homography_denoised_innovation(st["gd"]["history"][idx_g], st["gd"]["obs_dt"][idx_g], jac_sub, sigma_px=1.5).cpu().numpy()
        ot = _fwd_rimm(fit["m_hn"], st["gd"], st["sc"], st["jac"], idx_g)
        ot_np = _fwd_rimm_nopose(fit["m_hn"], st["gd"], st["sc"], st["jac"], idx_g)
        f20_np = build_conditioned_precursor_features(
            st["gd"]["history"][idx_g], torch.zeros_like(st["gd"]["bio_even"][idx_g]),
            torch.zeros_like(st["gd"]["pose_vec_world"][idx_g]), torch.zeros_like(st["gd"]["signed_knee"][idx_g]),
            st["gd"]["quality"][idx_g], torch.zeros_like(st["gd"]["m_pose"][idx_g]),
            st["gd"]["edges"][idx_g], st["gd"]["is_car"][idx_g], st["gd"]["nbr_mask"][idx_g], st["gd"]["obs_dt"][idx_g],
        )
        cal = fit["chf"](st["feat20"][idx_g], ot["act_logits"]).cpu().numpy()
        cal_np = fit["chf"](f20_np, ot_np["act_logits"]).cpu().numpy()

    pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
    pwt_np, lgt_np = ot_np["paths"].cpu().numpy(), ot_np["logits"].cpu().numpy()
    p_ft, _ = apply_foot_turn_pose_trust(pwt_np[:, 0], pwt[:, 0], _sub_obs(st["obs_pt"], idx), fit["pt"])
    stt_o2, spt_o2 = build_delayed_onset_start_stop_candidates(st["hist"][idx], st["cor_xy"][idx], np.full(len(idx), fit["med_st"]), st["fut_s_np"][idx], dt_obs=dt, strict_o2_zero_fallback=True)
    stt_np, spt_np = build_delayed_onset_start_stop_candidates(st["hist"][idx], np.zeros_like(st["cor_xy"][idx]), np.full(len(idx), fit["med_st"]), st["fut_s_np"][idx], dt_obs=dt, strict_o2_zero_fallback=True)

    va_d = np.ones((len(idx), 5), dtype=bool)
    pwa = pwt.copy(); pwa[:, 0], pwa[:, 1], pwa[:, 2] = p_ft, stt_o2, spt_o2
    pct = 1.0 / (1.0 + np.exp(-np.clip(cal * fit["a"][None] + fit["b"][None], -30.0, 30.0)))
    med = pwa[np.arange(len(idx)), select_medoid_expected_ade(pwa, lgt, pct, va_d, beta=fit["beta"])]
    p_pop = apply_hn_hermite_coupler(pk, p_ft, med, st["path_len"][idx], s_hn, pct[:, :4].max(axis=1), fit["coup_pop"])
    p_zfp = apply_hn_hermite_coupler(pk, p_ft, med, st["path_len"][idx], s_hn, pct[:, :4].max(axis=1), fit["coup_zfp"])

    pwa_sw = pwt_np.copy(); pwa_sw[:, 0], pwa_sw[:, 1], pwa_sw[:, 2] = pwt_np[:, 0], stt_np, spt_np
    pct_sw = 1.0 / (1.0 + np.exp(-np.clip(cal_np * fit["a"][None] + fit["b"][None], -30.0, 30.0)))
    med_sw = pwa_sw[np.arange(len(idx)), select_medoid_expected_ade(pwa_sw, lgt_np, pct_sw, va_d, beta=fit["beta"])]
    p_sw = apply_hn_hermite_coupler(pk, pwt_np[:, 0], med_sw, st["path_len"][idx], s_hn, pct_sw[:, :4].max(axis=1), fit["coup_pop"])
    return {
        "HN_Slot0_PoseTrust": p_ft,
        "HN_IP_StrictO2_PopOpt": p_pop,
        "HN_IP_StrictO2_ZeroInnovFixedPt": p_zfp,
        "HN_IP_SameWeight_PoseOff_PopOpt": p_sw,
    }


def _fit_hn_pipeline_fold(seed: int, grp_arr: np.ndarray, gd: dict, sc0: dict | None, jac_g: torch.Tensor | None, st_id: dict, truth_np: np.ndarray, ya_np: np.ndarray, va_np: np.ndarray, onset_np: np.ndarray, tr: np.ndarray, dt: float, batch_size: int, epochs: int, device: torch.device) -> dict:
    tr_g = torch.from_numpy(tr).to(device)
    ip_cfg = calibrate_source_zigzag_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], grp_arr[tr])
    with torch.inference_mode():
        z_tr = compute_zigzag_inertial_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **ip_cfg)
        pk_tr = st_id["hist"][tr, -1:, :] + z_tr["disp_world"].cpu().numpy()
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
    coup_pop = fit_hn_source_coupler(pk_tr, ft, med, truth_np[tr], st_id["path_len"][tr], s_hn_tr, pc[:, :4].max(axis=1), grp_arr[tr], strict_zero_innov_fixed_point=False)
    coup_zfp = fit_hn_source_coupler(pk_tr, ft, med, truth_np[tr], st_id["path_len"][tr], s_hn_tr, pc[:, :4].max(axis=1), grp_arr[tr], strict_zero_innov_fixed_point=True)
    with torch.inference_mode():
        otrf = _fwd_rimm(m_hn, gd, sc0, jac_g, tr_g)
    chf = _fit_cond_precursor_head(seed, st_id["feat20"], otrf["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr, device)
    return {"dt": dt, "ip_cfg": ip_cfg, "m_hn": m_hn, "chf": chf, "pt": pt, "med_st": med_st, "a": a_p, "b": b_p, "beta": beta_p, "coup_pop": coup_pop, "coup_zfp": coup_zfp}


def run_pinns_w49(b: dict, raw_cam: dict, seed_list: list[int], epochs: int, device: torch.device) -> tuple[dict, list[dict]]:
    dt, n = 0.1, len(b["hist"])
    gd, grp_arr, jac_g = b["gd"], b["grp"], b["jac"]
    groups = sorted(set(grp_arr.tolist()))
    with torch.inference_mode():
        sc0 = compute_split_anatomical_covisibility(b["kpts"].to(device), b["bbox"].to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    ceph0 = extract_coco17_cephalocaudal_and_gaze(b["kpts"].numpy(), b["bbox"].numpy(), gd["pose_vec_world"].cpu().numpy(), gd["bio_even"].cpu().numpy(), gd["signed_knee"].cpu().numpy())
    st_id = _build_state_from_extracted(b, sc0, ceph0, np.eye(2, dtype=np.float64), device)
    st_ext = {tnm: _build_state_from_extracted(b, sc0, ceph0, gm, device) for tnm, gm in O2_TRANSFORMS.items()}
    st_raw = {tnm: _build_state_from_raw_keypoints(b, raw_cam, gm, device) for tnm, gm in O2_TRANSFORMS.items()}

    ns = len(seed_list)
    err_s = {nm: np.zeros((ns, n, 6), dtype=np.float64) for nm in W49_ARMS}
    dev_ext = {f"{nm}__{tnm}": np.zeros((ns, n), dtype=np.float64) for nm in W49_ARMS for tnm in O2_TRANSFORMS}
    dev_raw = {f"{nm}__{tnm}": np.zeros((ns, n), dtype=np.float64) for nm in W49_ARMS for tnm in O2_TRANSFORMS}
    cfgs_log: list[dict] = []
    t0 = time.perf_counter()
    for si, seed in enumerate(seed_list):
        for held in groups:
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_g = torch.from_numpy(te).to(device)
            fit = _fit_hn_pipeline_fold(seed, grp_arr, gd, sc0, jac_g, st_id, b["truth"], b["ya"], b["va"], b["onset"], tr, dt, 128, epochs, device)
            if si == 0:
                cfgs_log.append({"held_site": held, "coup_pop": fit["coup_pop"], "coup_zfp": fit["coup_zfp"]})
            out_0 = _infer_w49_single_path(st_id, te, te_g, fit)
            for nm in W49_ARMS:
                err_s[nm][si, te] = horizon_and_post_onset_errors(out_0[nm], b["truth"][te], b["onset"][te], dt=dt)
            for tnm, gm in O2_TRANSFORMS.items():
                oe = _infer_w49_single_path(st_ext[tnm], te, te_g, fit)
                oraw = _infer_w49_single_path(st_raw[tnm], te, te_g, fit)
                for nm in W49_ARMS:
                    dev_ext[f"{nm}__{tnm}"][si, te] = np.linalg.norm((out_0[nm] @ gm.T) - oe[nm], axis=-1).mean(axis=-1)
                    dev_raw[f"{nm}__{tnm}"][si, te] = np.linalg.norm((out_0[nm] @ gm.T) - oraw[nm], axis=-1).mean(axis=-1)
        print(f"[W49 PINNS] seed={seed} ({si+1}/{ns}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return {**{f"perr__{k}": v for k, v in err_s.items()}, **{f"pext__{k}": v for k, v in dev_ext.items()}, **{f"praw__{k}": v for k, v in dev_raw.items()}}, cfgs_log


def run_jrdb_w49(data: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    tr_ids, te_ids = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    n_te, tf = len(te_ids), truth_np.shape[1]
    obs_dt_np = np.full((len(hist_np), 1), 0.4, dtype=np.float64)
    fut_s_all = np.broadcast_to(np.arange(1, tf + 1, dtype=np.float64)[None, :] * 0.4, (len(hist_np), tf)).copy()
    gd = {k: data[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd["obs_dt"], gd["fut_s"] = torch.from_numpy(obs_dt_np).to(device), torch.from_numpy(fut_s_all).to(device)
    gd["y_act"], gd["valid_act"] = torch.from_numpy(ya_np).to(device), torch.from_numpy(va_np).to(device)
    te_g = torch.from_numpy(te_ids).to(device)
    jb = {"gd": gd, "jac": None, "hist": hist_np, "bbox": torch.from_numpy(data["boxes_2d"])}
    ceph3 = extract_blazepose33_cephalocaudal_and_gaze(data["joints_3d"], data["pose_vec_world"].numpy(), data["bio_even"].numpy(), data["signed_knee"].numpy())
    with torch.inference_mode():
        sc0 = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    st_id = _build_state_from_extracted(jb, sc0, ceph3, np.eye(2, dtype=np.float64), device)
    st_ext = {tnm: _build_state_from_extracted(jb, sc0, ceph3, gm, device) for tnm, gm in O2_TRANSFORMS.items()}
    ns = len(seed_list)
    err_s = {nm: np.zeros((ns, n_te, 6), dtype=np.float64) for nm in W49_ARMS}
    dev_ext = {f"{nm}__{tnm}": np.zeros((ns, n_te), dtype=np.float64) for nm in W49_ARMS for tnm in O2_TRANSFORMS}
    t0 = time.perf_counter()
    for si, sd in enumerate(seed_list):
        fit = _fit_hn_pipeline_fold(sd, data["location"], gd, sc0, None, st_id, truth_np, ya_np, va_np, on_np, tr_ids, 0.4, 96, epochs, device)
        out_0 = _infer_w49_single_path(st_id, te_ids, te_g, fit)
        for nm in W49_ARMS:
            err_s[nm][si] = horizon_and_post_onset_errors(out_0[nm], truth_np[te_ids], on_np[te_ids], dt=0.4)
        for tnm, gm in O2_TRANSFORMS.items():
            oe = _infer_w49_single_path(st_ext[tnm], te_ids, te_g, fit)
            for nm in W49_ARMS:
                dev_ext[f"{nm}__{tnm}"][si] = np.linalg.norm((out_0[nm] @ gm.T) - oe[nm], axis=-1).mean(axis=-1)
        print(f"[W49 JRDB] seed={sd} ({si+1}/{ns}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return {**{f"jerr__{k}": v for k, v in err_s.items()}, **{f"jext__{k}": v for k, v in dev_ext.items()}}


def _summarize_w49(err_dict: dict[str, np.ndarray], mask: np.ndarray, grp: np.ndarray, unit: np.ndarray, is_jrdb: bool = False) -> dict:
    ug = sorted(set(grp[mask].tolist()))
    mean_by = {k: v[:, mask].mean(axis=0) for k, v in err_dict.items()}
    g_m, u_m = grp[mask], unit[mask]
    models_out = {}
    for arm, arr in mean_by.items():
        eq_m = np.mean([arr[g_m == g].mean(axis=0) for g in ug], axis=0)
        models_out[arm] = {
            "group_equal": {"ade1_m": round(float(eq_m[0]), 6), "fde1_m": round(float(eq_m[1]), 6), "ade1_0p5s_m": round(float(eq_m[2]), 6), "ade1_1p0s_m": round(float(eq_m[3]), 6)},
            "pooled": {"ade1_m": round(float(arr[:, 0].mean()), 6), "fde1_m": round(float(arr[:, 1].mean()), 6)},
            "per_group": {str(g): {"n": int((g_m == g).sum()), "ade1_m": round(float(arr[g_m == g, 0].mean()), 6), "fde1_m": round(float(arr[g_m == g, 1].mean()), 6)} for g in ug},
        }
    def _pci(a: str, b: str) -> dict:
        d = mean_by[a][:, :2] - mean_by[b][:, :2]
        return {
            "group_equal": _loc_bootstrap_ci(d, g_m) if is_jrdb else safe_site_clip_ci(d, g_m, u_m),
            "pooled_window_weighted": _pooled_clip_bootstrap_ci(d, u_m),
        }

    paired = {}
    for arm in ("HN_IP_StrictO2_PopOpt", "HN_IP_StrictO2_ZeroInnovFixedPt"):
        for base in ("Last2_CV", "Primary_Top1_CondMedoid", "EB_DualCV_Top1", "IP_RIMM_SCPA_StrictO2_Top1"):
            paired[f"{arm}_minus_{base}"] = _pci(arm, base)
    paired["HN_PopOpt_minus_SameWeight_PoseOff"] = _pci("HN_IP_StrictO2_PopOpt", "HN_IP_SameWeight_PoseOff_PopOpt")
    return {"n_windows": int(mask.sum()), "group_counts": {str(g): int((g_m == g).sum()) for g in ug}, "models": models_out, "paired_ci95": paired}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--w45-cache-npz", type=Path, required=True)
    ap.add_argument("--w46-cache-npz", type=Path, required=True)
    ap.add_argument("--out-cache-npz", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out-json", type=Path, default=Path("results/wave49_hn_ip_pareto_frontier_5seed_verified.json"))
    args = ap.parse_args()

    from src.models.cv_fallback_selector import compute_three_observable_cv_signals

    repo_dir = Path(__file__).resolve().parents[1]
    device = torch.device("cpu")
    torch.set_num_threads(2)
    b = _load_pinns_bundle_w40(_build_args_ns(args.inp_dir, repo_dir), device)
    b["gd"]["bbox_h"] = b["bbox"][:, :, 3].to(device)
    b["gd"]["ank_conf"] = (0.5 * (b["kpts"][:, :, 15, 2] + b["kpts"][:, :, 16, 2])).clamp(0.0, 1.0).to(device)
    raw_cam = _load_pinns_raw_camera_aux(args.inp_dir / "pinns_meta", args.inp_dir / "pose.npz")
    with open(args.inp_dir / "jrdb_cache.pkl", "rb") as f:
        j_data, _ = pickle.load(f)
    w45c = np.load(args.w45_cache_npz, allow_pickle=False)
    w46c = np.load(args.w46_cache_npz, allow_pickle=False)

    p_sh, cfgs_log = run_pinns_w49(b, raw_cam, list(SEEDS), args.epochs, device)
    j_sh = run_jrdb_w49(j_data, list(SEEDS), args.epochs, device)
    if args.out_cache_npz is not None:
        args.out_cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out_cache_npz, **p_sh, **j_sh)

    sig_p = compute_three_observable_cv_signals(
        b["hist"], b["gd"]["obs_dt"].cpu().numpy(), b["gd"]["fut_s"].cpu().numpy(),
        b["gd"]["quality"].cpu().numpy(), b["gd"]["m_pose"].cpu().numpy(), b["gd"]["pose_vec_world"].cpu().numpy(),
        b["bbox"][:, :, 3].numpy(), b["gd"]["edges"].cpu().numpy(), b["gd"]["is_car"].cpu().numpy(), b["gd"]["nbr_mask"].cpu().numpy(),
    )
    p_err = {
        "Last2_CV": w45c["perr__Last2_CV"], "Primary_Top1_CondMedoid": w45c["perr__Primary_Top1_CondMedoid"],
        "EB_DualCV_Top1": w45c["perr__EB_DualCV_Top1"], "Zigzag_Inertial_Anchor": w46c["perr__Zigzag_Inertial_Anchor"],
        "IP_RIMM_SCPA_StrictO2_Top1": w46c["perr__IP_RIMM_SCPA_StrictO2_Top1"],
        **{nm: p_sh[f"perr__{nm}"] for nm in W49_ARMS},
    }
    d_hist_p = np.linalg.norm(np.diff(b["hist"], axis=1), axis=-1).sum(axis=1)
    st = b["strata"]
    pinns_out = {
        "core_74": _summarize_w49(p_err, st["core_explicit_short_phys_lt0p5m"], b["grp"], b["unit"]),
        "all_observable_lowdisp_1121": _summarize_w49(p_err, d_hist_p < 0.50, b["grp"], b["unit"]),
        "all_1482": _summarize_w49(p_err, st["all_1482"], b["grp"], b["unit"]),
        "explicit_118": _summarize_w49(p_err, st["explicit_phys_emergence_118"], b["grp"], b["unit"]),
        "turn_55": _summarize_w49(p_err, st["explicit_phys_emergence_turn_only"], b["grp"], b["unit"]),
        "car_99": _summarize_w49(p_err, sig_p["true_car_ttc_le4s"], b["grp"], b["unit"]),
    }

    j_err = {
        "Last2_CV": w45c["jerr__Last2_CV"], "Primary_Top1_CondMedoid": w45c["jerr__Primary_Top1_CondMedoid"],
        "EB_DualCV_Top1": w45c["jerr__EB_DualCV_Top1"], "Zigzag_Inertial_Anchor": w46c["jerr__Zigzag_Inertial_Anchor"],
        "IP_RIMM_SCPA_StrictO2_Top1": w46c["jerr__IP_RIMM_SCPA_StrictO2_Top1"],
        **{nm: j_sh[f"jerr__{nm}"] for nm in W49_ARMS},
    }
    te_j = np.flatnonzero(j_data["is_blind"])
    j_d = np.linalg.norm(np.diff(j_data["history"].numpy()[te_j], axis=1), axis=-1).sum(axis=1)
    j_ya, j_va = j_data["y_act"][te_j], j_data["valid_act"][te_j]
    j_grp = np.array([str(x) for x in j_data["scene"][te_j]])
    j_unit = np.array([f"{j_data['scene'][i]}__{i // 10}" for i in te_j])
    jrdb_out = {
        "lowdisp_76": _summarize_w49(j_err, j_data["e_true"][te_j] & (j_d < 0.50), j_grp, j_unit, is_jrdb=True),
        "turn_47": _summarize_w49(j_err, (j_ya[:, 2] & j_va[:, 2]) | (j_ya[:, 3] & j_va[:, 3]), j_grp, j_unit, is_jrdb=True),
        "all_1124": _summarize_w49(j_err, np.ones(len(te_j), dtype=bool), j_grp, j_unit, is_jrdb=True),
    }

    o2_out = {}
    for nm in W49_ARMS:
        o2_out[nm] = {
            "from_extracted_world_pose_tensors": {tnm: {"mean_m": float(p_sh[f"pext__{nm}__{tnm}"].mean()), "max_m": float(p_sh[f"pext__{nm}__{tnm}"].max())} for tnm in O2_TRANSFORMS},
            "from_raw_coco17_keypoints_and_homography": {tnm: {"mean_m": float(p_sh[f"praw__{nm}__{tnm}"].mean()), "max_m": float(p_sh[f"praw__{nm}__{tnm}"].max())} for tnm in O2_TRANSFORMS},
            "jrdb_from_extracted_world_pose_tensors": {tnm: {"mean_m": float(j_sh[f"jext__{nm}__{tnm}"].mean()), "max_m": float(j_sh[f"jext__{nm}__{tnm}"].max())} for tnm in O2_TRANSFORMS},
        }
    doc = {"wave": "wave49_hn_ip_pareto_frontier_5seed", "seeds": list(SEEDS), "seed0_fold_coupler_configs": cfgs_log, "pinns_4site_loso_5seed": pinns_out, "jrdb_heldout_3recordings_5seed": jrdb_out, "same_path_o2_equivariance_audit": o2_out}
    raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()})")


if __name__ == "__main__":
    main()
