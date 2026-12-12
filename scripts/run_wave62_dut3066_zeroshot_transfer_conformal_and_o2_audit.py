"""Wave 62: Zero-Shot External Transfer to DUT-3,066 (11 Shared-Space Recordings),
Conflict-Graph Isolation, 72-Pair Zero-Retrain Split-Conformal, and 5-Transform Full-O(2) Audit.

Trains 5-seed models strictly on PINNS (1,482 windows across 4 source sites, zero DUT training or tuning)
and evaluates zero-shot transfer on all 3,066 SHA-256-verified DUT campus pedestrian-vehicle windows:
  - Compares `Last2_CV`, `Window5_OLS_CV`, `Zigzag_Inertial_Anchor`, `IP_RIMM_SCPA_StrictO2_NoGraph`,
    `IP_RIMM_SCPA_StrictO2` (pure 5-frame), `HN_IP_StrictO2_PopOpt` (pure 5-frame),
    `TA_IP_SharedHigh_DataDriven` (1-bit causal tracker age*), and `TA_IP_SharedHigh_NewTrackPassivity`*.
  - Reports 11-clip equal & window-pooled ADE/FDE with paired clip-cluster 95% CIs across `all_3066`,
    `car_closing_214`, `car_present_392`, `all_lowdisp_400`, `new_midclip_lowdisp_52`, and `established_lowdisp_348`.
  - Audits 5-transform full-O(2) equivariance (`My, Mx, R37, R143, Imp37`) and 72-pair zero-retrain conformal.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci
from scripts.run_wave19_dut_imptc_conflict_and_conformal_5seed import _eval_zero_retrain_conformal
from scripts.run_wave59_20seed_grand_convergence_audit import ALL_SEEDS_20
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40
from scripts.run_wave45_same_path_o2_and_cache_5seed import (
    O2_TRANSFORMS,
    _build_args_ns,
    _build_state_from_extracted,
)
from scripts.run_wave49_hn_ip_pareto_frontier_5seed import _fit_hn_pipeline_fold, _infer_w49_single_path
from scripts.run_wave53_causal_track_age_vs_pure5f_5seed import compute_pinns_causal_midclip_new_bit
from scripts.run_wave55_10seed_ip_rimm_and_ta_ip_audit import _fit_joint_ip_and_ta_fold, _infer_joint_ip_and_ta
from src.models.cephalocaudal_and_car_gaze import extract_coco17_cephalocaudal_and_gaze
from src.models.cv_fallback_selector import compute_five_point_ols_cv, compute_last2_cv
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.ip_rimm_scpa import compute_zigzag_inertial_anchor


def _load_dut_3066_bundle(repo_dir: Path, cache_dir: Path, device: torch.device) -> dict:
    dut_dir = repo_dir / "reviews" / "dut_graph_external"
    if str(dut_dir) not in sys.path:
        sys.path.insert(0, str(dut_dir))
    import motion_cloud  # type: ignore
    import observed_graph  # type: ignore

    cov = json.loads((dut_dir / "coverage.json").read_text(encoding="utf-8"))
    keys, frames, _, xy = motion_cloud.build(cache_dir)
    keys2, _, _, g, rep = observed_graph.collect(cache_dir, cov, motion_cloud.fetch)
    if keys != keys2 or len(keys) != 3066:
        raise RuntimeError("DUT 3,066 manifest mismatch")

    seg_starts: dict[tuple[str, int, int], int] = {}
    for meta in cov["clips"]:
        s = meta["clip"]
        rows: dict[int, list[int]] = defaultdict(list)
        with (cache_dir / f"data/trajectories/{s}_traj_ped.csv").open() as f:
            for r in csv.DictReader(f):
                rows[int(r["id"])].append(int(r["frame"]))
        for pid, fs in rows.items():
            for _, grp_it in itertools.groupby(enumerate(sorted(fs)), lambda z: z[1] - z[0]):
                seg = [fr for _, fr in grp_it]
                for fr in seg:
                    seg_starts[(s, pid, fr)] = seg[0]

    n = len(keys)
    clips = np.array([str(k[0]) for k in keys], dtype=str)
    b_new = np.array([int(frames[i, 0]) == seg_starts[(keys[i][0], int(keys[i][1]), int(frames[i, 0]))] and int(frames[i, 0]) > 10 for i in range(n)], dtype=bool)
    h_rel = (xy[:, :5] - xy[:, 4:5]).astype(np.float64)
    truth = (xy[:, 5:] - xy[:, 4:5]).astype(np.float64)
    offsets = np.array([(j * 23976 + 4999) // 10000 for j in range(35)], dtype=np.int64)
    obs_dt = np.diff(frames[:, :5], axis=1) * (1000.0 / 23976.0)
    fut_s = np.broadcast_to((offsets[5:] - offsets[4]) * (1000.0 / 23976.0), (n, 30)).copy()
    ppm_map = {m["clip"]: float(m["pixels_per_metre"]) for m in cov["clips"]}
    scales = np.array([1.0 / ppm_map[k[0]] for k in keys], dtype=np.float64)
    jac = torch.from_numpy(np.broadcast_to((scales[:, None, None, None] * np.eye(2)[None, None]), (n, 5, 2, 2)).copy()).to(device)
    return {"n": n, "clips": clips, "b_new": b_new, "h_rel": h_rel, "truth": truth, "obs_dt": obs_dt, "fut_s": fut_s, "g": g, "jac": jac, "manifest_sha": rep["window_keys_sha256"]}


def _make_dut_states(d: dict, use_graph: bool, device: torch.device) -> tuple[dict, dict[str, dict]]:
    n = d["n"]
    g = d["g"]
    nbr_m = (g["source"] >= 0).astype(np.float32) if use_graph else np.zeros((n, 12), dtype=np.float32)
    gd = {
        "history": torch.from_numpy(d["h_rel"]).to(device),
        "truth": torch.from_numpy(d["truth"]).to(device),
        "bio_even": torch.zeros((n, 5, 11), dtype=torch.float32, device=device),
        "pose_vec_world": torch.zeros((n, 5, 2, 2), dtype=torch.float64, device=device),
        "signed_knee": torch.zeros((n, 5, 1), dtype=torch.float32, device=device),
        "quality": torch.zeros((n, 4), dtype=torch.float32, device=device),
        "m_pose": torch.zeros(n, dtype=torch.float32, device=device),
        "bbox_h": torch.full((n, 5), 100.0, dtype=torch.float32, device=device),
        "ank_conf": torch.zeros((n, 5), dtype=torch.float32, device=device),
        "edges": torch.from_numpy(g["edges"].astype(np.float32)).to(device),
        "is_car": torch.from_numpy((g["source"] == 1).astype(np.float32)).to(device),
        "nbr_mask": torch.from_numpy(nbr_m).to(device),
        "obs_dt": torch.from_numpy(d["obs_dt"]).to(device),
        "fut_s": torch.from_numpy(d["fut_s"]).to(device),
    }
    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    ceph_z = extract_coco17_cephalocaudal_and_gaze(
        np.zeros((n, 5, 17, 3), dtype=np.float32),
        np.full((n, 5, 4), 100.0, dtype=np.float32),
        np.zeros((n, 5, 2, 2), dtype=np.float64),
        np.zeros((n, 5, 11), dtype=np.float32),
        np.zeros((n, 5, 1), dtype=np.float32),
    )
    jb = {"gd": gd, "jac": d["jac"], "hist": d["h_rel"], "bbox": torch.full((n, 5, 4), 100.0, dtype=torch.float32)}
    st_id = _build_state_from_extracted(jb, sc, ceph_z, np.eye(2, dtype=np.float64), device)
    st_o2 = {tnm: _build_state_from_extracted(jb, sc, ceph_z, gm, device) for tnm, gm in O2_TRANSFORMS.items()}
    return st_id, st_o2


def _summarize_dut_slice(err_map: dict[str, np.ndarray], mask: np.ndarray, clips: np.ndarray) -> dict:
    idx = np.flatnonzero(mask)
    c_sub = clips[idx]
    uc = sorted(set(c_sub.tolist()))
    models_out = {}
    mean_w = {k: v[:, idx].mean(axis=0) for k, v in err_map.items()}
    for k, ew in mean_w.items():
        ce = np.mean([ew[c_sub == c].mean(axis=0) for c in uc], axis=0)
        pe = ew.mean(axis=0)
        s_ade = np.array([np.mean([err_map[k][si, idx][c_sub == c, 0].mean() for c in uc]) for si in range(err_map[k].shape[0])], dtype=np.float64)
        sd_mm = float(s_ade.std(ddof=1) * 1000.0)
        models_out[k] = {
            "clip_equal": {"ade_m": round(float(ce[0]), 6), "fde_m": round(float(ce[1]), 6)},
            "window_pooled": {"ade_m": round(float(pe[0]), 6), "fde_m": round(float(pe[1]), 6)},
            "mc_se_20seed_ade_mm": round(sd_mm / np.sqrt(len(s_ade)), 3),
        }
    paired = {}
    for a, b in (
        ("IP_RIMM_SCPA_StrictO2", "Last2_CV"),
        ("IP_RIMM_SCPA_StrictO2", "IP_RIMM_SCPA_StrictO2_NoGraph"),
        ("HN_IP_StrictO2_PopOpt", "Last2_CV"),
        ("TA_IP_SharedHigh_DataDriven", "Last2_CV"),
        ("TA_IP_SharedHigh_NewTrackPassivity", "Last2_CV"),
    ):
        paired[f"{a}_minus_{b}"] = _loc_bootstrap_ci(mean_w[a] - mean_w[b], c_sub, seed=6201) if len(uc) >= 2 else None
    return {"n_windows": int(len(idx)), "n_clips": int(len(uc)), "models": models_out, "paired_clip_ci95": paired}


def main() -> None:
    from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm

    ap = argparse.ArgumentParser()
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
        sc_p = compute_split_anatomical_covisibility(b_p["kpts"].to(device), b_p["bbox"].to(device), b_p["gd"]["bio_even"], b_p["gd"]["pose_vec_world"], b_p["gd"]["signed_knee"], b_p["gd"]["quality"])
    ceph_p = extract_coco17_cephalocaudal_and_gaze(b_p["kpts"].numpy(), b_p["bbox"].numpy(), b_p["gd"]["pose_vec_world"].cpu().numpy(), b_p["gd"]["bio_even"].cpu().numpy(), b_p["gd"]["signed_knee"].cpu().numpy())
    st_p = _build_state_from_extracted(b_p, sc_p, ceph_p, np.eye(2, dtype=np.float64), device)
    all_tr_p = np.arange(len(b_p["hist"]), dtype=np.int64)

    dut = _load_dut_3066_bundle(repo_dir, args.inp_dir / "dut_csv_cache", device)
    st_dut_g, st_dut_o2 = _make_dut_states(dut, True, device)
    st_dut_ng, _ = _make_dut_states(dut, False, device)
    n_d = dut["n"]
    all_d = np.arange(n_d, dtype=np.int64)
    all_d_t = torch.from_numpy(all_d).to(device)

    cv2, _ = compute_last2_cv(dut["h_rel"], dut["obs_dt"], dut["fut_s"])
    cv5, _ = compute_five_point_ols_cv(dut["h_rel"], dut["obs_dt"], dut["fut_s"])
    d_cv2 = np.linalg.norm(cv2 - dut["truth"], axis=-1)
    d_cv5 = np.linalg.norm(cv5 - dut["truth"], axis=-1)

    arms = (
        "Last2_CV",
        "Window5_OLS_CV",
        "Zigzag_Inertial_Anchor",
        "IP_RIMM_SCPA_StrictO2_NoGraph",
        "IP_RIMM_SCPA_StrictO2",
        "HN_IP_StrictO2_PopOpt",
        "TA_IP_SharedHigh_DataDriven",
        "TA_IP_SharedHigh_NewTrackPassivity",
    )
    err = {a: np.zeros((len(ALL_SEEDS_20), n_d, 2), dtype=np.float64) for a in arms}
    tubes = {a: np.zeros((len(ALL_SEEDS_20), n_d, 2), dtype=np.float64) for a in ("IP_RIMM_SCPA_StrictO2", "HN_IP_StrictO2_PopOpt", "TA_IP_SharedHigh_DataDriven", "TA_IP_SharedHigh_NewTrackPassivity")}
    o2_max = {a: {tn: 0.0 for tn in O2_TRANSFORMS} for a in ("IP_RIMM_SCPA_StrictO2", "HN_IP_StrictO2_PopOpt", "TA_IP_SharedHigh_DataDriven", "TA_IP_SharedHigh_NewTrackPassivity")}

    for si, seed in enumerate(ALL_SEEDS_20):
        err["Last2_CV"][si] = np.column_stack((d_cv2.mean(1), d_cv2[:, -1]))
        err["Window5_OLS_CV"][si] = np.column_stack((d_cv5.mean(1), d_cv5[:, -1]))

        fit_ip = _fit_joint_ip_and_ta_fold(seed, True, b_p["grp"], b_p["gd"], sc_p, b_p["jac"], st_p, b_p["truth"], b_p["ya"], b_p["va"], b_p["onset"], b_new_p, all_tr_p, 0.1, 128, args.epochs, device)
        fit_hn = _fit_hn_pipeline_fold(seed, b_p["grp"], b_p["gd"], sc_p, b_p["jac"], st_p, b_p["truth"], b_p["ya"], b_p["va"], b_p["onset"], all_tr_p, 0.1, 128, args.epochs, device)

        with torch.inference_mode():
            p_zig = compute_zigzag_inertial_anchor(st_dut_g["gd"]["history"], st_dut_g["gd"]["obs_dt"], st_dut_g["gd"]["fut_s"], **fit_ip["ip_cfg"])["disp_world"].cpu().numpy()
            paths6_ip = _fwd_rimm(fit_ip["m_ip"], st_dut_g["gd"], st_dut_g["sc"], st_dut_g["jac"], all_d_t)["paths"].cpu().numpy()
            paths6_hn = _fwd_rimm(fit_hn["m_hn"], st_dut_g["gd"], st_dut_g["sc"], st_dut_g["jac"], all_d_t)["paths"].cpu().numpy()
        o_ip_g = _infer_joint_ip_and_ta(st_dut_g, dut["b_new"], all_d, all_d_t, fit_ip)
        o_ip_ng = _infer_joint_ip_and_ta(st_dut_ng, dut["b_new"], all_d, all_d_t, fit_ip)
        o_hn_g = _infer_w49_single_path(st_dut_g, all_d, all_d_t, fit_hn)

        pred_map = {
            "Zigzag_Inertial_Anchor": p_zig,
            "IP_RIMM_SCPA_StrictO2_NoGraph": o_ip_ng["IP_RIMM_SCPA_StrictO2_Top1"],
            "IP_RIMM_SCPA_StrictO2": o_ip_g["IP_RIMM_SCPA_StrictO2_Top1"],
            "HN_IP_StrictO2_PopOpt": o_hn_g["HN_IP_StrictO2_PopOpt"],
            "TA_IP_SharedHigh_DataDriven": o_ip_g["TA_IP_SharedHigh_DataDriven"],
            "TA_IP_SharedHigh_NewTrackPassivity": o_ip_g["TA_IP_SharedHigh_NewTrackPassivity"],
        }
        for k_nm, pr in pred_map.items():
            dd = np.linalg.norm(pr - dut["truth"], axis=-1)
            err[k_nm][si] = np.column_stack((dd.mean(1), dd[:, -1]))
        u6_ip = np.linalg.norm(paths6_ip - dut["truth"][:, None], axis=-1).max(axis=-1).min(axis=-1)
        u6_hn = np.linalg.norm(paths6_hn - dut["truth"][:, None], axis=-1).max(axis=-1).min(axis=-1)
        for k_nm, p6_u in (("IP_RIMM_SCPA_StrictO2", u6_ip), ("HN_IP_StrictO2_PopOpt", u6_hn), ("TA_IP_SharedHigh_DataDriven", u6_ip), ("TA_IP_SharedHigh_NewTrackPassivity", u6_ip)):
            t1_u = np.linalg.norm(pred_map[k_nm] - dut["truth"], axis=-1).max(axis=1)
            tubes[k_nm][si] = np.column_stack((t1_u, p6_u))

        for tn, gm in O2_TRANSFORMS.items():
            oi_t = _infer_joint_ip_and_ta(st_dut_o2[tn], dut["b_new"], all_d, all_d_t, fit_ip)
            oh_t = _infer_w49_single_path(st_dut_o2[tn], all_d, all_d_t, fit_hn)
            t_map = {
                "IP_RIMM_SCPA_StrictO2": oi_t["IP_RIMM_SCPA_StrictO2_Top1"],
                "HN_IP_StrictO2_PopOpt": oh_t["HN_IP_StrictO2_PopOpt"],
                "TA_IP_SharedHigh_DataDriven": oi_t["TA_IP_SharedHigh_DataDriven"],
                "TA_IP_SharedHigh_NewTrackPassivity": oi_t["TA_IP_SharedHigh_NewTrackPassivity"],
            }
            for k_nm, pr_t in t_map.items():
                mx = float(np.linalg.norm((pred_map[k_nm] @ gm.T) - pr_t, axis=-1).max())
                o2_max[k_nm][tn] = max(o2_max[k_nm][tn], mx)
        print(f"[W62 DUT-3066] seed={seed} ({si+1}/{len(ALL_SEEDS_20)}) elapsed={time.time()-t0:.1f}s", flush=True)

    d5 = np.linalg.norm(np.diff(dut["h_rel"], axis=1), axis=-1).sum(axis=1)
    g = dut["g"]
    has_car = (g["source"] == 1).any(axis=1)
    car_close = ((g["source"] == 1) & (g["edges"][:, :, 5] > 0.20) & (g["edges"][:, :, 4] <= 10.0)).any(axis=1)
    m_lo = d5 < 0.50

    doc = {
        "wave": "wave62_dut3066_zeroshot_transfer_conformal_and_o2_audit",
        "seeds_20": list(ALL_SEEDS_20),
        "dut_manifest_sha256": dut["manifest_sha"],
        "zero_shot_protocol": "Trained strictly on PINNS (1,482 windows, 4 sites); zero DUT training, zero DUT threshold/coupler tuning, zero pose (m_pose=0).",
        "elapsed_sec": round(time.time() - t0, 2),
        "same_path_5transform_o2_max_discrepancy_m": {k: {tn: round(v, 10) for tn, v in d.items()} for k, d in o2_max.items()},
        "strata": {
            "all_3066": _summarize_dut_slice(err, np.ones(n_d, dtype=bool), dut["clips"]),
            "car_closing_214": _summarize_dut_slice(err, car_close, dut["clips"]),
            "car_present_392": _summarize_dut_slice(err, has_car, dut["clips"]),
            "all_lowdisp_400": _summarize_dut_slice(err, m_lo, dut["clips"]),
            "new_midclip_lowdisp_52": _summarize_dut_slice(err, dut["b_new"] & m_lo, dut["clips"]),
            "established_lowdisp_348": _summarize_dut_slice(err, (~dut["b_new"]) & m_lo, dut["clips"]),
        },
        "zero_retrain_split_conformal_72pair": _eval_zero_retrain_conformal(tubes, d_cv2.max(axis=1), dut["clips"]),
    }
    raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
