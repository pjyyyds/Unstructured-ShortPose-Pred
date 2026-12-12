"""Wave 50: 10-Seed Stability Expansion (40 LOSO Trainings) & Ray-Noise Sensitivity Audit.

Verifies that all Wave 49 conclusions hold beyond the fixed 5-seed set `[42, 1024, 2025, 3407, 4096]`
by evaluating 5 brand-new untouched random seeds `[7, 99, 314, 777, 8192]` (forming a 10-seed
40-fold LOSO ensemble/distribution) alongside a source-calibrated `sigma_px in {0.75, 1.50, 2.25}`
sensitivity sweep on PINNS without reading any Core-74 or Explicit-118 labels.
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
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave29_pinns_pcr6_emergence import SEEDS
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm, _fwd_rimm_nopose, _sub_obs
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40
from scripts.run_wave45_same_path_o2_and_cache_5seed import (
    _build_args_ns,
    _build_state_from_extracted,
    _load_pinns_raw_camera_aux,
)
from scripts.run_wave49_hn_ip_pareto_frontier_5seed import (
    W49_ARMS,
    _fit_hn_pipeline_fold,
    _infer_w49_single_path,
    run_pinns_w49,
)
from src.models.cephalocaudal_and_car_gaze import extract_coco17_cephalocaudal_and_gaze
from src.models.cv_fallback_selector import compute_three_observable_cv_signals
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.emergence_maneuver_6slot import horizon_and_post_onset_errors
from src.models.hn_ip_rimm_scpa import compute_homography_denoised_innovation, fit_hn_ip_rimm_scpa_swa_fold
from src.models.ip_rimm_scpa import calibrate_source_zigzag_anchor

EXTRA_SEEDS_5 = (7, 99, 314, 777, 8192)
ALL_SEEDS_10 = tuple(SEEDS) + EXTRA_SEEDS_5


def _seed_dist_stats(err_10s: np.ndarray, mask: np.ndarray, grp: np.ndarray) -> dict:
    """Summarize 5-seed original, 5-seed new, and 10-seed site-equal ADE distribution."""
    ug = sorted(set(grp[mask].tolist()))
    g_m = grp[mask]
    per_seed_eq = np.array([
        np.mean([err_10s[si, mask][g_m == g, 0].mean() for g in ug])
        for si in range(err_10s.shape[0])
    ], dtype=np.float64)
    per_seed_fde = np.array([
        np.mean([err_10s[si, mask][g_m == g, 1].mean() for g in ug])
        for si in range(err_10s.shape[0])
    ], dtype=np.float64)
    return {
        "orig_5seed_mean_ade_m": round(float(per_seed_eq[:5].mean()), 6),
        "new_5seed_mean_ade_m": round(float(per_seed_eq[5:].mean()), 6),
        "all_10seed_mean_ade_m": round(float(per_seed_eq.mean()), 6),
        "all_10seed_mean_fde_m": round(float(per_seed_fde.mean()), 6),
        "between_seed_sd_ade_mm": round(float(per_seed_eq.std(ddof=1) * 1000.0), 3),
        "min_seed_ade_m": round(float(per_seed_eq.min()), 6),
        "max_seed_ade_m": round(float(per_seed_eq.max()), 6),
        "per_seed_ade_m": [round(float(x), 6) for x in per_seed_eq],
    }


def _run_sigma_px_sensitivity(b: dict, epochs: int, device: torch.device) -> dict:
    """Evaluate sigma_px in {0.75, 1.50, 2.25} px on seed=42 across 4-site LOSO."""
    gd, grp_arr, jac_g = b["gd"], b["grp"], b["jac"]
    groups = sorted(set(grp_arr.tolist()))
    with torch.inference_mode():
        sc0 = compute_split_anatomical_covisibility(b["kpts"].to(device), b["bbox"].to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    ceph0 = extract_coco17_cephalocaudal_and_gaze(b["kpts"].numpy(), b["bbox"].numpy(), gd["pose_vec_world"].cpu().numpy(), gd["bio_even"].cpu().numpy(), gd["signed_knee"].cpu().numpy())
    st_id = _build_state_from_extracted(b, sc0, ceph0, np.eye(2, dtype=np.float64), device)
    c74 = b["strata"]["core_explicit_short_phys_lt0p5m"]
    d_lo = np.linalg.norm(np.diff(b["hist"], axis=1), axis=-1).sum(axis=1) < 0.50

    out_s = {}
    for spx in (0.75, 1.50, 2.25):
        err_s0 = np.zeros((len(b["hist"]), 6), dtype=np.float64)
        for held in groups:
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_g, tr_g = torch.from_numpy(te).to(device), torch.from_numpy(tr).to(device)
            ip_cfg = calibrate_source_zigzag_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], grp_arr[tr])
            m = fit_hn_ip_rimm_scpa_swa_fold(42, True, spx, ip_cfg, grp_arr, gd, sc0, jac_g, tr, 128, epochs, 1.8e-3, device)
            with torch.inference_mode():
                pr0 = _fwd_rimm(m, gd, sc0, jac_g, te_g)["paths"][:, 0].cpu().numpy()
            err_s0[te] = horizon_and_post_onset_errors(pr0, b["truth"][te], b["onset"][te], dt=0.1)
        out_s[f"sigma_px_{spx:.2f}"] = {
            "all_1482_ade_m": round(float(np.mean([err_s0[grp_arr == g, 0].mean() for g in groups])), 6),
            "all_lowdisp_1121_ade_m": round(float(np.mean([err_s0[d_lo & (grp_arr == g), 0].mean() for g in groups])), 6),
            "core_74_ade_m": round(float(np.mean([err_s0[c74 & (grp_arr == g), 0].mean() for g in groups])), 6),
        }
    return out_s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--w45-cache-npz", type=Path, required=True)
    ap.add_argument("--w49-cache-npz", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--out-json", type=Path, default=Path("results/wave50_10seed_stability_and_sensitivity_verified.json"))
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    device = torch.device("cpu")
    torch.set_num_threads(2)
    b = _load_pinns_bundle_w40(_build_args_ns(args.inp_dir, repo_dir), device)
    b["gd"]["bbox_h"] = b["bbox"][:, :, 3].to(device)
    b["gd"]["ank_conf"] = (0.5 * (b["kpts"][:, :, 15, 2] + b["kpts"][:, :, 16, 2])).clamp(0.0, 1.0).to(device)
    raw_cam = _load_pinns_raw_camera_aux(args.inp_dir / "pinns_meta", args.inp_dir / "pose.npz")
    w45c = np.load(args.w45_cache_npz, allow_pickle=False)

    t0 = time.perf_counter()
    if args.w49_cache_npz is not None and args.w49_cache_npz.is_file():
        w49c = np.load(args.w49_cache_npz, allow_pickle=False)
        p_ext5, _ = run_pinns_w49(b, raw_cam, list(EXTRA_SEEDS_5), args.epochs, device)
        p_10 = {f"perr__{nm}": np.concatenate([w49c[f"perr__{nm}"], p_ext5[f"perr__{nm}"]], axis=0) for nm in W49_ARMS}
    else:
        p_10, _ = run_pinns_w49(b, raw_cam, list(ALL_SEEDS_10), args.epochs, device)
    sig_sens = _run_sigma_px_sensitivity(b, args.epochs, device)

    sig_p = compute_three_observable_cv_signals(
        b["hist"], b["gd"]["obs_dt"].cpu().numpy(), b["gd"]["fut_s"].cpu().numpy(),
        b["gd"]["quality"].cpu().numpy(), b["gd"]["m_pose"].cpu().numpy(), b["gd"]["pose_vec_world"].cpu().numpy(),
        b["bbox"][:, :, 3].numpy(), b["gd"]["edges"].cpu().numpy(), b["gd"]["is_car"].cpu().numpy(), b["gd"]["nbr_mask"].cpu().numpy(),
    )
    d_hist = np.linalg.norm(np.diff(b["hist"], axis=1), axis=-1).sum(axis=1)
    st = b["strata"]
    masks = {
        "core_74": st["core_explicit_short_phys_lt0p5m"],
        "all_observable_lowdisp_1121": d_hist < 0.50,
        "all_1482": st["all_1482"],
        "explicit_118": st["explicit_phys_emergence_118"],
        "turn_55": st["explicit_phys_emergence_turn_only"],
        "car_99": sig_p["true_car_ttc_le4s"],
    }
    cv_w = w45c["perr__Last2_CV"].mean(axis=0)
    pr_w = w45c["perr__Primary_Top1_CondMedoid"].mean(axis=0)
    out_strata = {}
    for sk, msk in masks.items():
        g_m, u_m = b["grp"][msk], b["unit"][msk]
        arms_d = {nm: _seed_dist_stats(p_10[f"perr__{nm}"], msk, b["grp"]) for nm in W49_ARMS}
        paired_10s = {}
        for nm in ("HN_IP_StrictO2_PopOpt", "HN_IP_StrictO2_ZeroInnovFixedPt"):
            m10 = p_10[f"perr__{nm}"][:, msk].mean(axis=0)
            paired_10s[f"{nm}_10seed_minus_Last2_CV"] = safe_site_clip_ci(m10[:, :2] - cv_w[msk, :2], g_m, u_m)
            paired_10s[f"{nm}_10seed_minus_Primary_Top1_5seed"] = safe_site_clip_ci(m10[:, :2] - pr_w[msk, :2], g_m, u_m)
            paired_10s[f"{nm}_10seed_pooled_minus_Last2_CV"] = _pooled_clip_bootstrap_ci(m10[:, :2] - cv_w[msk, :2], u_m)
        out_strata[sk] = {"n_windows": int(msk.sum()), "ten_seed_distributions": arms_d, "paired_ci95": paired_10s}

    doc = {
        "wave": "wave50_10seed_40fold_loso_stability_and_ray_noise_sensitivity",
        "seeds_original_5": list(SEEDS),
        "seeds_untouched_extra_5": list(EXTRA_SEEDS_5),
        "seeds_all_10": list(ALL_SEEDS_10),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "pinns_10seed_4site_loso": out_strata,
        "sigma_px_source_sensitivity_seed42": sig_sens,
    }
    raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()})")


if __name__ == "__main__":
    main()
