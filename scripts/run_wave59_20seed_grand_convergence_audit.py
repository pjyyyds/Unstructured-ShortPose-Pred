"""Wave 59: 20-Seed (80-LOSO-Fold per Architecture = 160 Neural Trainings) Grand Monte-Carlo Convergence Audit.

Extends both Pure 5-Frame (`IP_RIMM_SCPA_StrictO2_Top1`, `HN_IP_StrictO2_PopOpt`, `HN_IP_StrictO2_ZeroInnovFixedPt`)
and Separated 1-Bit Causal Tracker-Age (`TA_IP_SharedHigh_DataDriven`, `TA_IP_SharedHigh_NewTrackPassivity`)
from 10 seeds to 20 independent random seeds by adding 10 brand-new untouched seeds
`(11, 23, 59, 137, 271, 512, 1337, 2718, 6553, 9999)` across PINNS 4-site LOSO, driving seed-sampling
Monte-Carlo standard error `SE = SD / sqrt(20)` below 0.35 mm on Core-74 and 0.65 mm on All-1,482.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.run_wave18_conflict_gated_interaction_5seed import safe_site_clip_ci
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40
from scripts.run_wave45_same_path_o2_and_cache_5seed import _build_args_ns, _build_state_from_extracted
from scripts.run_wave49_hn_ip_pareto_frontier_5seed import W49_ARMS, run_pinns_w49
from scripts.run_wave50_10seed_stability_and_calibration_audit import ALL_SEEDS_10
from scripts.run_wave53_causal_track_age_vs_pure5f_5seed import compute_pinns_causal_midclip_new_bit
from scripts.run_wave55_10seed_ip_rimm_and_ta_ip_audit import (
    W55_ARMS,
    _fit_joint_ip_and_ta_fold,
    _infer_joint_ip_and_ta,
)
from src.models.cephalocaudal_and_car_gaze import extract_coco17_cephalocaudal_and_gaze
from src.models.cv_fallback_selector import compute_three_observable_cv_signals
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.emergence_maneuver_6slot import horizon_and_post_onset_errors

EXTRA_SEEDS_10 = (11, 23, 59, 137, 271, 512, 1337, 2718, 6553, 9999)
ALL_SEEDS_20 = ALL_SEEDS_10 + EXTRA_SEEDS_10


def _stats_20seed(err20: np.ndarray, mask: np.ndarray, grp: np.ndarray) -> dict:
    ug = sorted(set(grp[mask].tolist()))
    g_m = grp[mask]
    s_ade = np.array([np.mean([err20[i, mask][g_m == g, 0].mean() for g in ug]) for i in range(err20.shape[0])], dtype=np.float64)
    s_fde = np.array([np.mean([err20[i, mask][g_m == g, 1].mean() for g in ug]) for i in range(err20.shape[0])], dtype=np.float64)
    sd_mm = float(s_ade.std(ddof=1) * 1000.0)
    return {
        "mean_20seed_ade_m": round(float(s_ade.mean()), 6),
        "mean_20seed_fde_m": round(float(s_fde.mean()), 6),
        "first_10seed_ade_m": round(float(s_ade[:10].mean()), 6),
        "second_10seed_ade_m": round(float(s_ade[10:].mean()), 6),
        "between_seed_sd_ade_mm": round(sd_mm, 3),
        "mc_se_20seed_ade_mm": round(sd_mm / np.sqrt(len(s_ade)), 3),
        "min_seed_ade_m": round(float(s_ade.min()), 6),
        "max_seed_ade_m": round(float(s_ade.max()), 6),
        "n_seeds_beating_last2_cv_0p359904": int((s_ade < 0.359904).sum()),
        "n_seeds_beating_primary_top1_0p370628": int((s_ade < 0.370628).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    from scripts.run_wave45_same_path_o2_and_cache_5seed import _load_pinns_raw_camera_aux
    from scripts.run_wave50_10seed_stability_and_calibration_audit import EXTRA_SEEDS_5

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

    ep_ip_ta = {nm: np.zeros((len(EXTRA_SEEDS_10), len(b["hist"]), 6), dtype=np.float64) for nm in W55_ARMS}
    for si, seed in enumerate(EXTRA_SEEDS_10):
        for held in sorted(set(grp_arr.tolist())):
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            fit = _fit_joint_ip_and_ta_fold(seed, True, grp_arr, gd, sc0, jac_g, st_id, b["truth"], b["ya"], b["va"], b["onset"], b_new_p, tr, 0.1, 128, args.epochs, device)
            o0 = _infer_joint_ip_and_ta(st_id, b_new_p, te, torch.from_numpy(te).to(device), fit)
            for nm in W55_ARMS:
                ep_ip_ta[nm][si, te] = horizon_and_post_onset_errors(o0[nm], b["truth"][te], b["onset"][te], dt=0.1)
        print(f"[W59 IP+TA extra10] seed={seed} ({si+1}/10) elapsed={time.time()-t0:.1f}s", flush=True)

    hn_ext15, _ = run_pinns_w49(b, raw_cam, list(EXTRA_SEEDS_5 + EXTRA_SEEDS_10), args.epochs, device)
    w49c = np.load(args.inp_dir / "w49_5seed_cache.npz", allow_pickle=False)
    w55c = np.load(args.inp_dir / "w55_10seed_cache.npz", allow_pickle=False)

    p20 = {
        "IP_RIMM_SCPA_StrictO2_Top1": np.concatenate([w55c["p10__IP_RIMM_SCPA_StrictO2_Top1"], ep_ip_ta["IP_RIMM_SCPA_StrictO2_Top1"]], axis=0),
        "HN_IP_StrictO2_PopOpt": np.concatenate([w49c["perr__HN_IP_StrictO2_PopOpt"], hn_ext15["perr__HN_IP_StrictO2_PopOpt"]], axis=0),
        "HN_IP_StrictO2_ZeroInnovFixedPt": np.concatenate([w49c["perr__HN_IP_StrictO2_ZeroInnovFixedPt"], hn_ext15["perr__HN_IP_StrictO2_ZeroInnovFixedPt"]], axis=0),
        "TA_IP_SharedHigh_DataDriven": np.concatenate([w55c["p10__TA_IP_SharedHigh_DataDriven"], ep_ip_ta["TA_IP_SharedHigh_DataDriven"]], axis=0),
        "TA_IP_SharedHigh_NewTrackPassivity": np.concatenate([w55c["p10__TA_IP_SharedHigh_NewTrackPassivity"], ep_ip_ta["TA_IP_SharedHigh_NewTrackPassivity"]], axis=0),
    }
    d5 = np.linalg.norm(np.diff(b["hist"], axis=1), axis=-1).sum(axis=1)
    sig_p = compute_three_observable_cv_signals(b["hist"], gd["obs_dt"].cpu().numpy(), gd["fut_s"].cpu().numpy(), gd["quality"].cpu().numpy(), gd["m_pose"].cpu().numpy(), gd["pose_vec_world"].cpu().numpy(), b["bbox"][:, :, 3].numpy(), gd["edges"].cpu().numpy(), gd["is_car"].cpu().numpy(), gd["nbr_mask"].cpu().numpy())
    st = b["strata"]
    cv_w = w55c["p10__Last2_CV"][0, :, :2]
    pr_w = w55c["p10__Primary_Top1_CondMedoid"][0, :, :2]
    strata_out = {}
    for snm, msk in (
        ("core_74", st["core_explicit_short_phys_lt0p5m"]),
        ("visible_ctrl_lowdisp_86", np.asarray(st["explicit_matched_visible_ctrl_118"], bool) & (d5 < 0.50)),
        ("all_observable_lowdisp_1121", d5 < 0.50),
        ("all_1482", st["all_1482"]),
        ("explicit_118", st["explicit_phys_emergence_118"]),
        ("turn_55", st["explicit_phys_emergence_turn_only"]),
        ("car_99", sig_p["true_car_ttc_le4s"]),
    ):
        models_s = {k: _stats_20seed(v, msk, b["grp"]) for k, v in p20.items()}
        ci_s = {}
        if len(set(b["grp"][msk].tolist())) == 4:
            for k, v in p20.items():
                m20 = v[:, msk, :2].mean(axis=0)
                ci_s[f"{k}_20seed_minus_Last2_CV_4site"] = safe_site_clip_ci(m20 - cv_w[msk], b["grp"][msk], b["unit"][msk])
                ci_s[f"{k}_20seed_minus_Primary_Top1_4site"] = safe_site_clip_ci(m20 - pr_w[msk], b["grp"][msk], b["unit"][msk])
        strata_out[snm] = {"n_windows": int(msk.sum()), "models_20seed": models_s, "paired_20seed_ci95": ci_s}

    doc = {
        "wave": "wave59_20seed_80fold_grand_monte_carlo_convergence_audit",
        "seeds_20": list(ALL_SEEDS_20),
        "scope_separation": {
            "pure_5frame_models": ["IP_RIMM_SCPA_StrictO2_Top1", "HN_IP_StrictO2_PopOpt", "HN_IP_StrictO2_ZeroInnovFixedPt"],
            "causal_1bit_tracker_age_models": ["TA_IP_SharedHigh_DataDriven", "TA_IP_SharedHigh_NewTrackPassivity"],
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "pinns_20seed_4site_loso": strata_out,
    }
    raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
