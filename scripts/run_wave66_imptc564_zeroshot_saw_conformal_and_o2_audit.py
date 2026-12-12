"""Wave 66: 20-Seed Zero-Shot Transfer to IMPTC-564 (Multi-Sensor LiDAR-Camera Intersections),
Sawtooth Modality Audit, 12-Pair Cross-Sequence Conformal, and End-to-End Full-O(2) Verification.

Trains 20-seed models strictly on PINNS (1,482 windows, 4 sites; zero IMPTC training or tuning,
m_pose=0) and evaluates zero-shot transfer on all 564 MD5-locked IMPTC windows across 4 sequences:
  - Audits LiDAR-camera sawtooth amplitude distribution vs. André's 5/12 = 41.67% constant.
  - Evaluates raw & SAW-prefiltered IP-RIMM-SCPA (with & without 12-neighbor Car+VRU graph),
    HN-IP-PopOpt (pure 5-frame), and separated 1-bit causal TA-IP-NewTrackPassivity*.
  - Reports 4-sequence equal-weight & window-pooled ADE/FDE, 20-seed MC SE, paired 95% CIs,
    12-pair cross-sequence zero-retrain split-conformal, and 5-transform full-O(2) equivariance.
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

from reviews.imptc_external.external_motion import prepare, read_sample
from scripts.run_imptc_and_dair_o2_full_external import ensure_imptc_sample, load_imptc_with_neighbors
from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci
from scripts.run_wave19_dut_imptc_conflict_and_conformal_5seed import (
    _eval_zero_retrain_conformal,
    adapt_imptc_cohort,
)
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40
from scripts.run_wave45_same_path_o2_and_cache_5seed import (
    O2_TRANSFORMS,
    _build_args_ns,
    _build_state_from_extracted,
)
from scripts.run_wave49_hn_ip_pareto_frontier_5seed import _fit_hn_pipeline_fold, _infer_w49_single_path
from scripts.run_wave53_causal_track_age_vs_pure5f_5seed import compute_pinns_causal_midclip_new_bit
from scripts.run_wave55_10seed_ip_rimm_and_ta_ip_audit import _fit_joint_ip_and_ta_fold, _infer_joint_ip_and_ta
from scripts.run_wave59_20seed_grand_convergence_audit import ALL_SEEDS_20
from scripts.run_wave63_sawtooth_passivity_crossdomain_and_jitter_audit import (
    EULER_ZIGZAG_4STEP_CONSTANT,
    _sawtooth_stats,
)
from src.models.cephalocaudal_and_car_gaze import extract_coco17_cephalocaudal_and_gaze
from src.models.cv_fallback_selector import compute_five_point_ols_cv, compute_last2_cv
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.ip_rimm_scpa import compute_zigzag_inertial_anchor
from src.models.sawtooth_equivariant_prefilter import (
    apply_sawtooth_ols_prefilter,
    calibrate_sawtooth_thresholds_source_only,
)


def _load_imptc_bundle_w66(tar_path: Path, device: torch.device) -> dict:
    ensure_imptc_sample(tar_path)
    raw = load_imptc_with_neighbors(tar_path)
    im = adapt_imptc_cohort(raw)
    clocks, tracks = read_sample(tar_path)
    windows, cohort_meta = prepare(tar_path)
    if len(windows) != len(im["history"]):
        raise RuntimeError("IMPTC window count mismatch")

    b_new = np.zeros(len(windows), dtype=bool)
    for idx, w in enumerate(windows):
        master = clocks[w.seq]
        m_pos = {t: i for i, t in enumerate(master)}
        rows = tracks[(w.seq, w.track)]
        t0 = int(w.ticks[4])
        acc_le_t0 = sorted(t for t, (st, _) in rows.items() if st == 2 and t <= t0)
        seg_start = acc_le_t0[-1]
        for k in range(len(acc_le_t0) - 2, -1, -1):
            if m_pos[acc_le_t0[k + 1]] - m_pos[acc_le_t0[k]] <= 2:
                seg_start = acc_le_t0[k]
            else:
                break
        b_new[idx] = (m_pos[w.native_first] - m_pos[seg_start] <= 2) and (m_pos[seg_start] >= 25)

    n = len(windows)
    jac = torch.from_numpy(np.broadcast_to(np.eye(2, dtype=np.float64), (n, 5, 2, 2)).copy()).to(device)
    return {
        "n": n,
        "seq": im["group"],
        "b_new": b_new,
        "h_rel": im["history"],
        "truth": im["truth"],
        "obs_dt": im["obs_dt"],
        "fut_s": im["fut_s"],
        "edges": im["edges"],
        "is_car": im["is_car"],
        "nbr_mask": im["nbr_mask"],
        "jac": jac,
        "cohort_meta": cohort_meta,
    }


def _make_imptc_saw_state_one(
    im: dict, use_graph: bool, gmat: np.ndarray, tau0: float | None, tau1: float, device: torch.device
) -> dict:
    """Apply `gmat` to raw IMPTC coordinates & Car+VRU edges FIRST, then run SAW prefilter."""
    n = im["n"]
    h_g = im["h_rel"] @ gmat.T
    if tau0 is not None:
        h_g, _, _ = apply_sawtooth_ols_prefilter(h_g, im["obs_dt"], tau0, tau1)
    ed = im["edges"].astype(np.float64).copy()
    ed[:, :, 0:2] = ed[:, :, 0:2] @ gmat.T
    ed[:, :, 2:4] = ed[:, :, 2:4] @ gmat.T
    nbr_m = im["nbr_mask"].astype(np.float32) if use_graph else np.zeros((n, 12), dtype=np.float32)
    gd = {
        "history": torch.from_numpy(h_g).to(device),
        "truth": torch.from_numpy(im["truth"] @ gmat.T).to(device),
        "bio_even": torch.zeros((n, 5, 11), dtype=torch.float32, device=device),
        "pose_vec_world": torch.zeros((n, 5, 2, 2), dtype=torch.float64, device=device),
        "signed_knee": torch.zeros((n, 5, 1), dtype=torch.float32, device=device),
        "quality": torch.zeros((n, 4), dtype=torch.float32, device=device),
        "m_pose": torch.zeros(n, dtype=torch.float32, device=device),
        "bbox_h": torch.full((n, 5), 100.0, dtype=torch.float32, device=device),
        "ank_conf": torch.zeros((n, 5), dtype=torch.float32, device=device),
        "edges": torch.from_numpy(ed.astype(np.float32)).to(device),
        "is_car": torch.from_numpy(im["is_car"].astype(np.float32)).to(device),
        "nbr_mask": torch.from_numpy(nbr_m).to(device),
        "obs_dt": torch.from_numpy(im["obs_dt"]).to(device),
        "fut_s": torch.from_numpy(im["fut_s"]).to(device),
    }
    det_s = 1.0 if float(np.linalg.det(gmat)) >= 0.0 else -1.0
    s_uv = torch.tensor([[det_s, 0.0], [0.0, 1.0]], dtype=im["jac"].dtype, device=device)
    gt_j = torch.tensor(gmat, dtype=im["jac"].dtype, device=device)
    jac_g = torch.einsum("ab,ntbc,dc->ntad", s_uv, im["jac"], gt_j)
    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    ceph_z = extract_coco17_cephalocaudal_and_gaze(
        np.zeros((n, 5, 17, 3), dtype=np.float32),
        np.full((n, 5, 4), 100.0, dtype=np.float32),
        np.zeros((n, 5, 2, 2), dtype=np.float64),
        np.zeros((n, 5, 11), dtype=np.float32),
        np.zeros((n, 5, 1), dtype=np.float32),
    )
    jb = {"gd": gd, "jac": jac_g, "hist": h_g, "bbox": torch.full((n, 5, 4), 100.0, dtype=torch.float32)}
    return _build_state_from_extracted(jb, sc, ceph_z, np.eye(2, dtype=np.float64), device)


def _summarize_imptc_slice(err_map: dict[str, np.ndarray], mask: np.ndarray, seqs: np.ndarray) -> dict:
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return {"n_windows": 0, "n_sequences": 0, "models": {}, "paired_seq_ci95": {}}
    s_sub = seqs[idx]
    us = sorted(set(s_sub.tolist()))
    models_out = {}
    mw = {k: v[:, idx].mean(axis=0) for k, v in err_map.items()}
    for k, ew in mw.items():
        se = np.mean([ew[s_sub == s].mean(axis=0) for s in us], axis=0)
        pe = ew.mean(axis=0)
        s_ade = np.array(
            [np.mean([err_map[k][si, idx][s_sub == s, 0].mean() for s in us]) for si in range(err_map[k].shape[0])],
            dtype=np.float64,
        )
        sd_mm = float(s_ade.std(ddof=1) * 1000.0) if len(s_ade) > 1 else 0.0
        n_lt_cv = int(
            sum(
                np.mean([err_map[k][si, idx][s_sub == s, 0].mean() for s in us])
                < np.mean([err_map["Last2_CV"][si, idx][s_sub == s, 0].mean() for s in us])
                for si in range(err_map[k].shape[0])
            )
        )
        models_out[k] = {
            "seq_equal": {"ade_m": round(float(se[0]), 6), "fde_m": round(float(se[1]), 6)},
            "window_pooled": {"ade_m": round(float(pe[0]), 6), "fde_m": round(float(pe[1]), 6)},
            "seeds_lt_cv_ade_count": n_lt_cv,
            "mc_se_20seed_ade_mm": round(sd_mm / np.sqrt(max(len(s_ade), 1)), 3),
        }
    pairs = {}
    for a, b in (
        ("IP_RIMM_SCPA_StrictO2", "Last2_CV"),
        ("IP_RIMM_SCPA_StrictO2", "IP_RIMM_SCPA_StrictO2_NoGraph"),
        ("SAW_IP_RIMM_SCPA_StrictO2", "Last2_CV"),
        ("SAW_IP_RIMM_SCPA_StrictO2", "IP_RIMM_SCPA_StrictO2"),
        ("HN_IP_StrictO2_PopOpt", "Last2_CV"),
        ("SAW_HN_IP_StrictO2_PopOpt", "Last2_CV"),
        ("TA_IP_SharedHigh_NewTrackPassivity", "Last2_CV"),
        ("SAW_TA_IP_SharedHigh_NewTrackPassivity", "Last2_CV"),
    ):
        pairs[f"{a}_minus_{b}"] = _loc_bootstrap_ci(mw[a] - mw[b], s_sub, seed=6605) if len(us) >= 2 else None
    return {"n_windows": int(len(idx)), "n_sequences": int(len(us)), "models": models_out, "paired_seq_ci95": pairs}


def _compute_imptc_turn_mask(h_rel: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Future 3.0s displacement >= 0.80 m and heading change >= 35 deg vs. observed chord."""
    v_obs = h_rel[:, -1] - h_rel[:, 0]
    v_fut = truth[:, -1] - h_rel[:, -1]
    n_obs = np.linalg.norm(v_obs, axis=-1)
    n_fut = np.linalg.norm(v_fut, axis=-1)
    valid = (n_obs >= 0.25) & (n_fut >= 0.80)
    cos_ang = np.sum(v_obs * v_fut, axis=-1) / np.maximum(n_obs * n_fut, 1e-6)
    ang_deg = np.degrees(np.arccos(np.clip(cos_ang, -1.0, 1.0)))
    return valid & (ang_deg >= 35.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    device = torch.device("cpu")
    torch.set_num_threads(2)
    t0 = time.time()

    b_p = _load_pinns_bundle_w40(_build_args_ns(args.inp_dir, repo_dir), device)
    b_p["gd"]["bbox_h"] = b_p["bbox"][:, :, 3].to(device)
    b_p["gd"]["ank_conf"] = (0.5 * (b_p["kpts"][:, :, 15, 2] + b_p["kpts"][:, :, 16, 2])).clamp(0.0, 1.0).to(device)
    b_new_p = compute_pinns_causal_midclip_new_bit(args.inp_dir)
    with torch.inference_mode():
        sc_p = compute_split_anatomical_covisibility(
            b_p["kpts"].to(device), b_p["bbox"].to(device),
            b_p["gd"]["bio_even"], b_p["gd"]["pose_vec_world"], b_p["gd"]["signed_knee"], b_p["gd"]["quality"],
        )
    ceph_p = extract_coco17_cephalocaudal_and_gaze(
        b_p["kpts"].numpy(), b_p["bbox"].numpy(),
        b_p["gd"]["pose_vec_world"].cpu().numpy(),
        b_p["gd"]["bio_even"].cpu().numpy(), b_p["gd"]["signed_knee"].cpu().numpy(),
    )
    st_p = _build_state_from_extracted(b_p, sc_p, ceph_p, np.eye(2, dtype=np.float64), device)
    all_tr_p = np.arange(len(b_p["hist"]), dtype=np.int64)
    obs_dt_p = b_p["gd"]["obs_dt"].cpu().numpy()
    fut_s_p = b_p["gd"]["fut_s"].cpu().numpy()
    tau0_p, tau1_p = calibrate_sawtooth_thresholds_source_only(b_p["hist"], obs_dt_p, fut_s_p, b_p["truth"], seed=6399)

    tar_path = args.inp_dir / "imptc_samples.tar.gz"
    im = _load_imptc_bundle_w66(tar_path, device)
    eye = np.eye(2, dtype=np.float64)
    st_raw_g = _make_imptc_saw_state_one(im, True, eye, None, tau1_p, device)
    st_raw_ng = _make_imptc_saw_state_one(im, False, eye, None, tau1_p, device)
    st_saw_g = _make_imptc_saw_state_one(im, True, eye, tau0_p, tau1_p, device)
    st_saw_ng = _make_imptc_saw_state_one(im, False, eye, tau0_p, tau1_p, device)
    st_saw_o2_g = {tn: _make_imptc_saw_state_one(im, True, gm, tau0_p, tau1_p, device) for tn, gm in O2_TRANSFORMS.items()}
    st_raw_o2_g = {tn: _make_imptc_saw_state_one(im, True, gm, None, tau1_p, device) for tn, gm in O2_TRANSFORMS.items()}

    n_i = im["n"]
    all_i = np.arange(n_i, dtype=np.int64)
    all_i_t = torch.from_numpy(all_i).to(device)
    cv2, _ = compute_last2_cv(im["h_rel"], im["obs_dt"], im["fut_s"])
    cv5, _ = compute_five_point_ols_cv(im["h_rel"], im["obs_dt"], im["fut_s"])
    d_cv2 = np.linalg.norm(cv2 - im["truth"], axis=-1)
    d_cv5 = np.linalg.norm(cv5 - im["truth"], axis=-1)

    arms = (
        "Last2_CV",
        "Window5_OLS_CV",
        "Zigzag_Inertial_Anchor",
        "IP_RIMM_SCPA_StrictO2_NoGraph",
        "IP_RIMM_SCPA_StrictO2",
        "HN_IP_StrictO2_PopOpt",
        "TA_IP_SharedHigh_NewTrackPassivity",
        "SAW_Zigzag_Inertial_Anchor",
        "SAW_IP_RIMM_SCPA_StrictO2_NoGraph",
        "SAW_IP_RIMM_SCPA_StrictO2",
        "SAW_HN_IP_StrictO2_PopOpt",
        "SAW_TA_IP_SharedHigh_NewTrackPassivity",
    )
    err = {a: np.zeros((len(ALL_SEEDS_20), n_i, 2), dtype=np.float64) for a in arms}
    o2_arms = (
        "IP_RIMM_SCPA_StrictO2",
        "HN_IP_StrictO2_PopOpt",
        "TA_IP_SharedHigh_NewTrackPassivity",
        "SAW_IP_RIMM_SCPA_StrictO2",
        "SAW_HN_IP_StrictO2_PopOpt",
        "SAW_TA_IP_SharedHigh_NewTrackPassivity",
    )
    tubes = {a: np.zeros((len(ALL_SEEDS_20), n_i, 2), dtype=np.float64) for a in o2_arms}
    o2_max = {a: {tn: 0.0 for tn in O2_TRANSFORMS} for a in o2_arms}

    for si, seed in enumerate(ALL_SEEDS_20):
        err["Last2_CV"][si] = np.column_stack((d_cv2.mean(1), d_cv2[:, -1]))
        err["Window5_OLS_CV"][si] = np.column_stack((d_cv5.mean(1), d_cv5[:, -1]))
        fit_ip = _fit_joint_ip_and_ta_fold(
            seed, True, b_p["grp"], b_p["gd"], sc_p, b_p["jac"], st_p,
            b_p["truth"], b_p["ya"], b_p["va"], b_p["onset"], b_new_p, all_tr_p, 0.1, 128, args.epochs, device,
        )
        fit_hn = _fit_hn_pipeline_fold(
            seed, b_p["grp"], b_p["gd"], sc_p, b_p["jac"], st_p,
            b_p["truth"], b_p["ya"], b_p["va"], b_p["onset"], all_tr_p, 0.1, 128, args.epochs, device,
        )
        with torch.inference_mode():
            p_zig_r = compute_zigzag_inertial_anchor(st_raw_g["gd"]["history"], st_raw_g["gd"]["obs_dt"], st_raw_g["gd"]["fut_s"], **fit_ip["ip_cfg"])["disp_world"].cpu().numpy()
            p_zig_s = compute_zigzag_inertial_anchor(st_saw_g["gd"]["history"], st_saw_g["gd"]["obs_dt"], st_saw_g["gd"]["fut_s"], **fit_ip["ip_cfg"])["disp_world"].cpu().numpy()
            p6_ip_r = _fwd_rimm(fit_ip["m_ip"], st_raw_g["gd"], st_raw_g["sc"], st_raw_g["jac"], all_i_t)["paths"].cpu().numpy()
            p6_hn_r = _fwd_rimm(fit_hn["m_hn"], st_raw_g["gd"], st_raw_g["sc"], st_raw_g["jac"], all_i_t)["paths"].cpu().numpy()
            p6_ip_s = _fwd_rimm(fit_ip["m_ip"], st_saw_g["gd"], st_saw_g["sc"], st_saw_g["jac"], all_i_t)["paths"].cpu().numpy()
            p6_hn_s = _fwd_rimm(fit_hn["m_hn"], st_saw_g["gd"], st_saw_g["sc"], st_saw_g["jac"], all_i_t)["paths"].cpu().numpy()
        o_rg = _infer_joint_ip_and_ta(st_raw_g, im["b_new"], all_i, all_i_t, fit_ip)
        o_rng = _infer_joint_ip_and_ta(st_raw_ng, im["b_new"], all_i, all_i_t, fit_ip)
        o_rhn = _infer_w49_single_path(st_raw_g, all_i, all_i_t, fit_hn)
        o_sg = _infer_joint_ip_and_ta(st_saw_g, im["b_new"], all_i, all_i_t, fit_ip)
        o_sng = _infer_joint_ip_and_ta(st_saw_ng, im["b_new"], all_i, all_i_t, fit_ip)
        o_shn = _infer_w49_single_path(st_saw_g, all_i, all_i_t, fit_hn)

        pmap = {
            "Zigzag_Inertial_Anchor": p_zig_r,
            "IP_RIMM_SCPA_StrictO2_NoGraph": o_rng["IP_RIMM_SCPA_StrictO2_Top1"],
            "IP_RIMM_SCPA_StrictO2": o_rg["IP_RIMM_SCPA_StrictO2_Top1"],
            "HN_IP_StrictO2_PopOpt": o_rhn["HN_IP_StrictO2_PopOpt"],
            "TA_IP_SharedHigh_NewTrackPassivity": o_rg["TA_IP_SharedHigh_NewTrackPassivity"],
            "SAW_Zigzag_Inertial_Anchor": p_zig_s,
            "SAW_IP_RIMM_SCPA_StrictO2_NoGraph": o_sng["IP_RIMM_SCPA_StrictO2_Top1"],
            "SAW_IP_RIMM_SCPA_StrictO2": o_sg["IP_RIMM_SCPA_StrictO2_Top1"],
            "SAW_HN_IP_StrictO2_PopOpt": o_shn["HN_IP_StrictO2_PopOpt"],
            "SAW_TA_IP_SharedHigh_NewTrackPassivity": o_sg["TA_IP_SharedHigh_NewTrackPassivity"],
        }
        for k_nm, pr in pmap.items():
            dd = np.linalg.norm(pr - im["truth"], axis=-1)
            err[k_nm][si] = np.column_stack((dd.mean(1), dd[:, -1]))
        u6_ip_r = np.linalg.norm(p6_ip_r - im["truth"][:, None], axis=-1).max(axis=-1).min(axis=-1)
        u6_hn_r = np.linalg.norm(p6_hn_r - im["truth"][:, None], axis=-1).max(axis=-1).min(axis=-1)
        u6_ip_s = np.linalg.norm(p6_ip_s - im["truth"][:, None], axis=-1).max(axis=-1).min(axis=-1)
        u6_hn_s = np.linalg.norm(p6_hn_s - im["truth"][:, None], axis=-1).max(axis=-1).min(axis=-1)
        for k_nm, p6_u in (
            ("IP_RIMM_SCPA_StrictO2", u6_ip_r),
            ("HN_IP_StrictO2_PopOpt", u6_hn_r),
            ("TA_IP_SharedHigh_NewTrackPassivity", u6_ip_r),
            ("SAW_IP_RIMM_SCPA_StrictO2", u6_ip_s),
            ("SAW_HN_IP_StrictO2_PopOpt", u6_hn_s),
            ("SAW_TA_IP_SharedHigh_NewTrackPassivity", u6_ip_s),
        ):
            tubes[k_nm][si] = np.column_stack((np.linalg.norm(pmap[k_nm] - im["truth"], axis=-1).max(axis=1), p6_u))

        for tn, gm in O2_TRANSFORMS.items():
            or_t = _infer_joint_ip_and_ta(st_raw_o2_g[tn], im["b_new"], all_i, all_i_t, fit_ip)
            ohr_t = _infer_w49_single_path(st_raw_o2_g[tn], all_i, all_i_t, fit_hn)
            os_t = _infer_joint_ip_and_ta(st_saw_o2_g[tn], im["b_new"], all_i, all_i_t, fit_ip)
            ohs_t = _infer_w49_single_path(st_saw_o2_g[tn], all_i, all_i_t, fit_hn)
            tmap = {
                "IP_RIMM_SCPA_StrictO2": or_t["IP_RIMM_SCPA_StrictO2_Top1"],
                "HN_IP_StrictO2_PopOpt": ohr_t["HN_IP_StrictO2_PopOpt"],
                "TA_IP_SharedHigh_NewTrackPassivity": or_t["TA_IP_SharedHigh_NewTrackPassivity"],
                "SAW_IP_RIMM_SCPA_StrictO2": os_t["IP_RIMM_SCPA_StrictO2_Top1"],
                "SAW_HN_IP_StrictO2_PopOpt": ohs_t["HN_IP_StrictO2_PopOpt"],
                "SAW_TA_IP_SharedHigh_NewTrackPassivity": os_t["TA_IP_SharedHigh_NewTrackPassivity"],
            }
            for k_nm, pr_t in tmap.items():
                mx = float(np.linalg.norm((pmap[k_nm] @ gm.T) - pr_t, axis=-1).max())
                o2_max[k_nm][tn] = max(o2_max[k_nm][tn], mx)
        print(f"[W66 IMPTC-564] seed={seed} ({si+1}/{len(ALL_SEEDS_20)}) elapsed={time.time()-t0:.1f}s", flush=True)

    np.savez_compressed(args.inp_dir / "w66_imptc20_cache.npz", seq=im["seq"], b_new=im["b_new"], **{f"err_{k}": v for k, v in err.items()})

    d5 = np.linalg.norm(np.diff(im["h_rel"], axis=1), axis=-1).sum(axis=1)
    has_car = ((im["nbr_mask"] > 0.5) & (im["is_car"] > 0.5)).any(axis=1)
    car_close = ((im["nbr_mask"] > 0.5) & (im["is_car"] > 0.5) & (im["edges"][:, :, 5] > 0.20) & (im["edges"][:, :, 4] <= 10.0)).any(axis=1)
    m_lo = d5 < 0.50
    m_turn = _compute_imptc_turn_mask(im["h_rel"], im["truth"])

    doc = {
        "wave": "wave66_imptc564_zeroshot_saw_conformal_and_o2_audit",
        "seeds_20": list(ALL_SEEDS_20),
        "zero_shot_protocol": "Trained strictly on PINNS (1,482 windows, 4 sites); zero IMPTC training, zero IMPTC threshold/coupler tuning, zero pose (m_pose=0).",
        "imptc_cohort_meta": {
            "n_windows": n_i,
            "n_sequences": 4,
            "ordered_window_keys_sha256": im["cohort_meta"]["ordered_window_keys_sha256"],
            "causal_midclip_new_count": int(im["b_new"].sum()),
        },
        "euler_zigzag_4step_constant_5_over_12": round(EULER_ZIGZAG_4STEP_CONSTANT, 6),
        "pinns_source_calibrated_thresholds": {"tau0_mps": round(tau0_p, 5), "tau1_mps": round(tau1_p, 5)},
        "sawtooth_distribution_imptc_564": _sawtooth_stats(im["h_rel"], im["obs_dt"], tau0_p),
        "historical_imptc564_seq_equal_benchmarks": {
            "Wave38_VN_RIMM_Kinematic_5seed": {"ade_m": 0.212002, "fde_m": 0.522086},
            "Wave38_RIMM_SCPA_NoPose_ZeroShot_5seed": {"ade_m": 0.222544, "fde_m": 0.551751},
            "Wave40_Selector_5Frame_Last2CV_5seed_pooled": {"ade_m": 0.230356, "fde_m": 0.566353},
        },
        "same_path_5transform_o2_max_discrepancy_m": {k: {tn: round(v, 10) for tn, v in d.items()} for k, d in o2_max.items()},
        "strata_20seed": {
            "all_564": _summarize_imptc_slice(err, np.ones(n_i, dtype=bool), im["seq"]),
            "car_closing": _summarize_imptc_slice(err, car_close, im["seq"]),
            "car_present": _summarize_imptc_slice(err, has_car, im["seq"]),
            "all_lowdisp_lt0p5m": _summarize_imptc_slice(err, m_lo, im["seq"]),
            "turn_maneuver_ge35deg": _summarize_imptc_slice(err, m_turn, im["seq"]),
            "new_midclip_lowdisp": _summarize_imptc_slice(err, im["b_new"] & m_lo, im["seq"]),
        },
        "zero_retrain_split_conformal_12pair": _eval_zero_retrain_conformal(tubes, d_cv2.max(axis=1), im["seq"]),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
