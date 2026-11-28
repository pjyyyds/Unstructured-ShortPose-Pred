"""Wave 33: PINNS Head-to-Head (PCR6 vs CPAR6 vs AID-VCCPA), Precursor Gate Diagnostics, & 12-Pair Conformal Audit (5 Seeds)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np
from scipy.stats import spearmanr
import torch

from scripts.benchmark_heldout_sites import load_site_windows
from scripts.run_pinns_conformal_and_events import conformal_quantile
from scripts.run_ppt_mainline_o2_m0_m3_and_fixed_conformal import load_ppt_cohort_with_causal_maps
from scripts.ppt_mainline_o2_models import fit_pinns_ground_homography
from scripts.run_wave18_conflict_gated_interaction_5seed import safe_site_clip_ci
from scripts.run_wave23_pinns_video_audit_and_6slot_ranker import (
    _fit_cond_precursor_head,
    blind_pinns_homography_and_raw_video_audit,
)
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave29_pinns_pcr6_emergence import SEEDS, _fwd_pcr6
from scripts.run_wave32_pinns_jrdb_aid_vccpa import fit_aid_vccpa_fold
from src.models.aid_vccpa_pcr6 import (
    O2AIDPoseVehicleCPAPassivityRay6SlotNet,
    compute_aid_pose_precursor,
    compute_vehicle_corridor_cpa_gate,
)
from src.models.apa_precursor_leadtime import build_delayed_onset_start_stop_candidates
from src.models.cond_precursor_ranker import build_conditioned_precursor_features, select_medoid_expected_ade
from src.models.cpa_tube_pcr6 import O2CPATubePassivityRay6SlotNet, compute_o2_cpa_tube_gate
from src.models.emergence_kalman_residual_6slot import (
    apply_ekr6_regime_selector,
    compute_split_anatomical_covisibility,
)
from src.models.emergence_maneuver_6slot import (
    compute_action_labels_with_onset,
    fit_strict_source_platt_and_slot_selector,
    horizon_and_post_onset_errors,
)
from src.models.passivity_ray_pcr6 import O2PassivityRay6SlotNet, fit_site_balanced_pcr6_oof_selector
from src.models.ray_kalman_and_cusum import compute_homography_jacobian_world


def compute_mechanistic_gate_diagnostics(
    gd: dict[str, torch.Tensor],
    split_covis: dict[str, torch.Tensor],
    cv_world: np.ndarray,
    truth_np: np.ndarray,
    grp_arr: np.ndarray,
    strata: dict[str, np.ndarray],
) -> dict:
    from scripts.ppt_mainline_o2_models import local_frenet_with_pose

    with torch.inference_mode():
        h = gd["history"]
        pvw = gd["pose_vec_world"] * gd["m_pose"][:, None, None, None].to(gd["pose_vec_world"].dtype)
        _, basis, _ = local_frenet_with_pose(h, pvw, use_pose_backup=True)
        pv_l = torch.einsum("btvk,bks->btvs", gd["pose_vec_world"].double(), basis.double()).float()
        dfl_l = torch.einsum("bk,bks->bs", split_covis["d_fl"], basis.double()).float()
        _, a_pose = compute_aid_pose_precursor(pv_l, dfl_l, split_covis["d_knee"], split_covis["q_upper"], use_aid=True)
        ap_np = a_pose.squeeze(-1).cpu().numpy()

        v_last_spd = torch.linalg.vector_norm((h[:, -1] - h[:, -2]).double() / 0.1, dim=-1)
        ed, ic, nm = gd["edges"], gd["is_car"], gd["nbr_mask"]
        dist_n, vrad = ed[:, :, 4].float(), ed[:, :, 5].float()
        w_rad = torch.maximum(
            (nm.float() * torch.sigmoid((vrad - 0.18) / 0.25) * torch.exp(-dist_n / 5.0)).amax(dim=1),
            0.55 * (nm.float() * ic.float() * torch.sigmoid((-vrad - 0.20) / 0.30) * torch.exp(-dist_n / 4.5)).amax(dim=1),
        ).cpu().numpy()
        w_cpa, _ = compute_o2_cpa_tube_gate(ed, ic, nm, v_last_spd, horizon_s=3.0)
        w_vccpa, _, _ = compute_vehicle_corridor_cpa_gate(ed, ic, nm, v_last_spd, horizon_s=3.0)
        wc_np, wv_np = w_cpa.cpu().numpy(), w_vccpa.cpu().numpy()
        nonlin = np.linalg.norm(truth_np - cv_world, axis=-1).mean(axis=1)

    e118 = strata["explicit_phys_emergence_118"]
    m61 = strata["explicit_phys_emergence_active_maneuvers"]
    maint57 = e118 & (~m61)
    c74 = strata["core_explicit_short_phys_lt0p5m"]
    th74 = c74 & (grp_arr == "thailand_street")
    ja74 = c74 & (grp_arr == "japan_crossroad")
    am74 = c74 & (grp_arr == "america_crossroad")
    rho_all, p_all = spearmanr(ap_np, nonlin)
    rho_118, p_118 = spearmanr(ap_np[e118], nonlin[e118])
    _sf = lambda v: 0.0 if (v is None or np.isnan(v)) else float(v)
    return {
        "a_pose_mean_explicit_active_61": _sf(ap_np[m61].mean()),
        "a_pose_mean_explicit_maintain_57": _sf(ap_np[maint57].mean()),
        "spearman_a_pose_vs_nonlinearity_all1482": {"rho": _sf(rho_all), "p": _sf(p_all)},
        "spearman_a_pose_vs_nonlinearity_explicit118": {"rho": _sf(rho_118), "p": _sf(p_118)},
        "core74_conflict_gates_by_site": {
            "thailand_street_N1": {"w_radial": float(w_rad[th74].mean()), "w_cpa_narrow": float(wc_np[th74].mean()), "w_vccpa": float(wv_np[th74].mean())},
            "japan_crossroad_N23": {"w_radial": float(w_rad[ja74].mean()), "w_cpa_narrow": float(wc_np[ja74].mean()), "w_vccpa": float(wv_np[ja74].mean())},
            "america_crossroad_N49": {"w_radial": float(w_rad[am74].mean()), "w_cpa_narrow": float(wc_np[am74].mean()), "w_vccpa": float(wv_np[am74].mean())},
        },
    }


def eval_wave33_pinns_head_to_head_and_conformal(
    grp_arr: np.ndarray,
    unit_arr: np.ndarray,
    gd: dict[str, torch.Tensor],
    kpts_t: torch.Tensor,
    bbox_t: torch.Tensor,
    jac_t: torch.Tensor,
    hist_np: np.ndarray,
    truth_np: np.ndarray,
    ya_np: np.ndarray,
    va_np: np.ndarray,
    onset_np: np.ndarray,
    strata: dict[str, np.ndarray],
    device: torch.device,
    seeds: tuple[int, ...] = SEEDS,
    epochs: int = 34,
) -> dict:
    dt = 0.1
    n, tf = len(hist_np), truth_np.shape[1]
    fut_s_np = gd["fut_s"].detach().cpu().numpy()
    cor_xy = gd["pose_vec_world"][:, -1, 0].detach().cpu().numpy()
    path_len_all = np.linalg.norm(np.diff(hist_np, axis=1), axis=-1).sum(axis=1)
    v_last = (hist_np[:, -1] - hist_np[:, -2]) / dt
    cv_world = hist_np[:, -1:, :] + v_last[:, None, :] * fut_s_np[:, :, None]
    err_cv = horizon_and_post_onset_errors(cv_world, truth_np, onset_np, dt=dt)
    cv_tube = np.linalg.norm(cv_world - truth_np, axis=-1).max(axis=1)

    gd["y_act"] = torch.from_numpy(ya_np).to(device)
    gd["valid_act"] = torch.from_numpy(va_np).to(device)
    jac_g = jac_t.to(device)
    with torch.inference_mode():
        split_covis = compute_split_anatomical_covisibility(kpts_t.to(device), bbox_t.to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
        feat20 = build_conditioned_precursor_features(gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"], gd["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"])

    diag = compute_mechanistic_gate_diagnostics(gd, split_covis, cv_world, truth_np, grp_arr, strata)
    arms = (
        ("PCR6_Full_Radial", O2PassivityRay6SlotNet, True, True, True, False),
        ("CPAR6_Full_Tube", O2CPATubePassivityRay6SlotNet, True, True, True, False),
        ("VCCPA_M0_nopose_nonbr", O2AIDPoseVehicleCPAPassivityRay6SlotNet, False, False, True, True),
        ("VCCPA_M1_aidpose_nonbr", O2AIDPoseVehicleCPAPassivityRay6SlotNet, True, False, True, True),
        ("VCCPA_M2b_nopose_vccpa", O2AIDPoseVehicleCPAPassivityRay6SlotNet, False, True, True, True),
        ("VCCPA_RawPose_Slot0", O2AIDPoseVehicleCPAPassivityRay6SlotNet, True, True, True, False),
        ("AID_VCCPA_Full_Slot0", O2AIDPoseVehicleCPAPassivityRay6SlotNet, True, True, True, True),
    )
    all_names = [a[0] for a in arms] + ["AID_VCCPA_Full_OOFRegime"]
    err_s = {nm: np.zeros((len(seeds), n, 6), dtype=np.float64) for nm in all_names}
    tubes_s = {nm: np.zeros((len(seeds), n, 2), dtype=np.float64) for nm in ("PCR6_Full_Radial", "CPAR6_Full_Tube", "AID_VCCPA_Full_Slot0")}
    groups = sorted(set(grp_arr.tolist()))
    t0 = time.perf_counter()

    for si, seed in enumerate(seeds):
        for held in groups:
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_g, tr_g = torch.from_numpy(te).to(device), torch.from_numpy(tr).to(device)
            for nm, cls_n, up, un, ur, ua in arms:
                mf = fit_aid_vccpa_fold(cls_n, seed, up, un, ur, ua, grp_arr, gd, split_covis, jac_g, tr, 128, epochs, 1.8e-3, device)
                with torch.inference_mode():
                    ot = _fwd_pcr6(mf, gd, split_covis, jac_g, te_g)
                    pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
                err_s[nm][si, te] = horizon_and_post_onset_errors(pwt[:, 0], truth_np[te], onset_np[te], dt=dt)
                if nm in tubes_s:
                    t1 = np.linalg.norm(pwt[:, 0] - truth_np[te], axis=-1).max(axis=1)
                    u6 = np.linalg.norm(pwt - truth_np[te, None], axis=-1).min(axis=1).max(axis=1)
                    tubes_s[nm][si, te] = np.column_stack((t1, u6))
                if nm == "AID_VCCPA_Full_Slot0":
                    src_gs = sorted(set(grp_arr[tr].tolist()))
                    oof_ml, oof_cal, oof_pk = np.zeros((len(tr), 6)), np.zeros((len(tr), 5)), np.zeros((len(tr), 6, tf, 2))
                    for gv in src_gs:
                        vml = grp_arr[tr] == gv; itr, iva = tr[~vml], tr[vml]
                        mi = fit_aid_vccpa_fold(O2AIDPoseVehicleCPAPassivityRay6SlotNet, seed + 19, True, True, True, True, grp_arr, gd, split_covis, jac_g, itr, 128, max(16, epochs // 2), 1.8e-3, device)
                        with torch.inference_mode():
                            oo = _fwd_pcr6(mi, gd, split_covis, jac_g, torch.from_numpy(iva).to(device))
                            otr = _fwd_pcr6(mi, gd, split_covis, jac_g, torch.from_numpy(itr).to(device))
                            oof_ml[vml], oof_pk[vml] = oo["logits"].cpu().numpy(), oo["paths"].cpu().numpy()
                        chi = _fit_cond_precursor_head(seed + 19, feat20, otr["act_logits"].detach(), gd["y_act"][itr], gd["valid_act"][itr], itr, device)
                        with torch.inference_mode():
                            oof_cal[vml] = chi(feat20[torch.from_numpy(iva).to(device)], oo["act_logits"]).cpu().numpy()
                    med_st = float(np.median(onset_np[tr][ya_np[tr, 0], 0]) * dt) if ya_np[tr, 0].any() else 0.7
                    st_o, sp_o = build_delayed_onset_start_stop_candidates(hist_np[tr], cor_xy[tr], np.full(len(tr), med_st), fut_s_np[tr], dt_obs=dt)
                    oof_a = oof_pk.copy(); oof_a[:, 1], oof_a[:, 2] = st_o, sp_o
                    cc = fit_strict_source_platt_and_slot_selector(oof_ml, oof_cal, oof_a, truth_np[tr], ya_np[tr], va_np[tr])
                    pco = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
                    ixo = select_medoid_expected_ade(oof_a, oof_ml, pco, va_np[tr], beta=max(float(cc["beta"]), 0.15))
                    rcfg_s = fit_site_balanced_pcr6_oof_selector(cv_world[tr], oof_pk[:, 0], oof_a[np.arange(len(tr)), ixo], truth_np[tr], path_len_all[tr], grp_arr[tr])
                    with torch.inference_mode():
                        otrf = _fwd_pcr6(mf, gd, split_covis, jac_g, tr_g)
                    chf = _fit_cond_precursor_head(seed, feat20, otrf["act_logits"].detach(), gd["y_act"][tr], gd["valid_act"][tr], tr, device)
                    with torch.inference_mode():
                        cal_te = chf(feat20[te_g], ot["act_logits"]).cpu().numpy()
                    stt, spt = build_delayed_onset_start_stop_candidates(hist_np[te], cor_xy[te], np.full(len(te), med_st), fut_s_np[te], dt_obs=dt)
                    pwa = pwt.copy(); pwa[:, 1], pwa[:, 2] = stt, spt
                    pct = 1.0 / (1.0 + np.exp(-np.clip(cal_te * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
                    ixt = select_medoid_expected_ade(pwa, lgt, pct, va_np[te], beta=max(float(cc["beta"]), 0.15))
                    preg = apply_ekr6_regime_selector(cv_world[te], pwt[:, 0], pwa[np.arange(len(te)), ixt], path_len_all[te], rcfg_s)
                    err_s["AID_VCCPA_Full_OOFRegime"][si, te] = horizon_and_post_onset_errors(preg, truth_np[te], onset_np[te], dt=dt)
        print(f"[Wave 33 PINNS] Finished seed={seed} ({si+1}/{len(seeds)}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    from scripts.run_wave19_dut_imptc_conflict_and_conformal_5seed import _eval_zero_retrain_conformal

    conf12 = _eval_zero_retrain_conformal(tubes_s, cv_tube, grp_arr)
    em = {nm: err_s[nm].mean(axis=0) for nm in all_names}
    keys6 = ("ade1_full_m", "fde1_full_m", "ade1_trig_0p5s_m", "ade1_trig_1p0s_m", "ade1_post_onset_0p5s_m", "ade1_post_onset_1p0s_m")
    _agg_eq = lambda a6, m: {k: float(np.mean([a6[m & (grp_arr == g)].mean(axis=0) for g in groups if np.any(m & (grp_arr == g))], axis=0)[j]) for j, k in enumerate(keys6)}
    _agg_pool = lambda a6, m: {k: float(a6[m].mean(axis=0)[j]) for j, k in enumerate(keys6)}
    _pair_b = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"group_equal": safe_site_clip_ci(d2[m], grp_arr[m], unit_arr[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], unit_arr[m])}

    strata_out = {}
    for s_nm, msk in strata.items():
        if not msk.any():
            continue
        per_grp = {str(g): {"n_windows": int((msk & (grp_arr == g)).sum()), "n_units": len(set(unit_arr[msk & (grp_arr == g)].tolist())), "models": {"Last2_CV": _agg_pool(err_cv, msk & (grp_arr == g)), **{nm: _agg_pool(em[nm], msk & (grp_arr == g)) for nm in all_names}}} for g in groups if np.any(msk & (grp_arr == g))}
        strata_out[s_nm] = {
            "n_windows": int(msk.sum()),
            "n_units": len(set(unit_arr[msk].tolist())),
            "n_groups": len(set(grp_arr[msk].tolist())),
            "models_group_equal": {"Last2_CV": _agg_eq(err_cv, msk), **{nm: _agg_eq(em[nm], msk) for nm in all_names}},
            "models_pooled_window_weighted": {"Last2_CV": _agg_pool(err_cv, msk), **{nm: _agg_pool(em[nm], msk) for nm in all_names}},
            "per_group_breakdown": per_grp,
            "paired_ci": {
                "aid_vccpa_full_minus_CV": _pair_b(em["AID_VCCPA_Full_Slot0"][:, :2] - err_cv[:, :2], msk),
                "aid_vccpa_oof_minus_CV": _pair_b(em["AID_VCCPA_Full_OOFRegime"][:, :2] - err_cv[:, :2], msk),
                "aid_vccpa_minus_cpar6": _pair_b(em["AID_VCCPA_Full_Slot0"][:, :2] - em["CPAR6_Full_Tube"][:, :2], msk),
                "aid_vccpa_minus_pcr6": _pair_b(em["AID_VCCPA_Full_Slot0"][:, :2] - em["PCR6_Full_Radial"][:, :2], msk),
                "aid_vs_raw_pose_under_vccpa": _pair_b(em["AID_VCCPA_Full_Slot0"][:, :2] - em["VCCPA_RawPose_Slot0"][:, :2], msk),
                "standalone_aidpose_m1_minus_m0": _pair_b(em["VCCPA_M1_aidpose_nonbr"][:, :2] - em["VCCPA_M0_nopose_nonbr"][:, :2], msk),
                "aidpose_with_vccpa_minus_m2b": _pair_b(em["AID_VCCPA_Full_Slot0"][:, :2] - em["VCCPA_M2b_nopose_vccpa"][:, :2], msk),
            },
        }
    return {"n_windows": n, "mechanistic_diagnostics": diag, "conformal_12pairs": conf12, "strata": strata_out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta-dir", type=Path, required=True)
    ap.add_argument("--pose-npz", type=Path, required=True)
    ap.add_argument("--joint-zip", type=Path, required=True)
    ap.add_argument("--causal-map-bin", type=Path, required=True)
    ap.add_argument("--video-cache-dir", type=Path, default=Path("/tmp/w33_vids"))
    ap.add_argument("--explicit-audit-json", type=Path, default=Path("data/annotations/pinns_explicit_241_visual_audit.json"))
    ap.add_argument("--wave24-labels-json", type=Path, default=Path("data/annotations/pinns_blind_raw_video_emergence_labels.json"))
    ap.add_argument("--zip-path", type=Path, default=Path("wave33_pinns_aid_vccpa_diag_conformal.zip"))
    ap.add_argument("--epochs", type=int, default=34)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        torch.set_num_threads(4)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dp = load_ppt_cohort_with_causal_maps(args.meta_dir, args.pose_npz, args.joint_zip, args.causal_map_bin)
    groups_raw, _, _ = load_site_windows(args.meta_dir)
    rows = [r for s in sorted(groups_raw) for r in groups_raw[s]]
    keys = [(str(r.clip), int(r.person_id), int(r.t0)) for r in rows]
    n = len(rows)
    with np.load(args.pose_npz, allow_pickle=False) as pz:
        ord_map = {k: i for i, k in enumerate(zip(pz["clip"].tolist(), pz["person_id"].tolist(), pz["t0"].tolist()))}
        ids = [ord_map[k] for k in keys]
        kpts_t, bbox_t = torch.from_numpy(pz["hist_kpts"][ids].astype(np.float32)), torch.from_numpy(pz["hist_bbox"][ids].astype(np.float32))
    h_mats, y_sums = np.zeros((n, 3, 3), dtype=np.float64), np.zeros(n, dtype=np.float64)
    for c in sorted({r.clip for r in rows}):
        hm, ys = fit_pinns_ground_homography(json.loads((args.meta_dir / "videos" / c.rsplit("_", 1)[0] / "calib.json").read_text()))
        for i in [idx for idx, r in enumerate(rows) if r.clip == c]:
            h_mats[i], y_sums[i] = hm, ys
    jac_t = compute_homography_jacobian_world(bbox_t, torch.from_numpy(h_mats), torch.from_numpy(y_sums))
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
    gd_p = {k: dp[k].to(dev) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd_p["obs_dt"] = torch.full((n, 4), 0.1, dtype=torch.float64, device=dev)
    gd_p["fut_s"] = torch.arange(1, 31, dtype=torch.float64, device=dev)[None].expand(n, -1) * 0.1
    res_p = eval_wave33_pinns_head_to_head_and_conformal(dp["site"], dp["clip"], gd_p, kpts_t, bbox_t, jac_t, hist_np, truth_np, ya_p, va_p, on_p, strata, dev, SEEDS, args.epochs)
    summary = {"wave": "wave33_pinns_aid_vccpa_diagnostics_and_conformal_5seed", "pinns_4site_loso": res_p}
    raw_b = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    sha_b = (json.dumps({"summary.json": hashlib.sha256(raw_b).hexdigest()}, indent=2) + "\n").encode("utf-8")
    args.zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary.json", raw_b); zf.writestr("sha256.json", sha_b)
    print(f"Saved {args.zip_path} ({args.zip_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
