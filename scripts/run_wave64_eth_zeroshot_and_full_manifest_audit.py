"""Wave 64: External Zero-Shot Transfer to ETH University (`seq_eth`, 588 Disjoint `5+7` Windows
at `0.4 s`) + Full Waves 40–63 Cryptographic SHA-256, Privacy & Blind-Review Package Audit.

Strict protocol guarantees:
  1. Opens ONLY `ewap_dataset/README.txt`, `ewap_dataset/seq_eth/info.txt`, and
     `ewap_dataset/seq_eth/obsmat.txt` in memory after verifying official archive SHA-256
     (`3e057d7c8631c9b5ae638b0d74d454d7be567532a51cd5e06f0323bfe863ce98`); held-out `seq_hotel`
     is NEVER opened or extracted.
  2. Constructs all 588 disjoint 12-observation (`5` history + `7` future at `dt = 0.4 s`,
     `1.6 s` history -> `2.8 s` future) windows on `seq_eth` with causal co-present pedestrian
     neighbor edges (`<= 10 m` at `t_0`, `m_pose = 0`, zero ETH training or threshold tuning).
  3. Evaluates 20-seed zero-shot transfer from BOTH `JRDB train10` (native `0.4 s`, `4.8 s`
     grid sliced at `:7`) and `PINNS-1,482` (`0.1 s` clock-aware, `3.0 s` grid sliced at
     `[3,7,11,15,19,23,27]`), with 5-transform full-O(2) equivariance and split-conformal tubes.
  4. Cryptographically audits every `results/wave40..wave63*.json`, zero `pedestrian:\\d+` leaks,
     and `JRDB24_Blind_Review_Package` turnkey completeness.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import re
import tarfile
import time
import urllib.request

import numpy as np
import torch

from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40
from scripts.run_wave45_same_path_o2_and_cache_5seed import (
    O2_TRANSFORMS,
    _build_args_ns,
    _build_state_from_extracted,
)
from scripts.run_wave47_robustness_horizon_conformal_latency_audit import _conformal_quantile
from scripts.run_wave49_hn_ip_pareto_frontier_5seed import _fit_hn_pipeline_fold, _infer_w49_single_path
from scripts.run_wave53_causal_track_age_vs_pure5f_5seed import compute_pinns_causal_midclip_new_bit
from scripts.run_wave55_10seed_ip_rimm_and_ta_ip_audit import _fit_joint_ip_and_ta_fold, _infer_joint_ip_and_ta
from scripts.run_wave59_20seed_grand_convergence_audit import ALL_SEEDS_20
from src.models.cephalocaudal_and_car_gaze import (
    extract_blazepose33_cephalocaudal_and_gaze,
    extract_coco17_cephalocaudal_and_gaze,
)
from src.models.cv_fallback_selector import compute_five_point_ols_cv, compute_last2_cv
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.ip_rimm_scpa import compute_zigzag_inertial_anchor
from src.models.sawtooth_equivariant_prefilter import (
    apply_sawtooth_ols_prefilter,
    calibrate_sawtooth_thresholds_source_only,
)

ETH_URL = "https://ethz.ch/content/dam/ethz/special-interest/itet/cvl/vision-dam/documents/ewap_dataset_light.tgz"
ETH_ARCHIVE_SHA = "3e057d7c8631c9b5ae638b0d74d454d7be567532a51cd5e06f0323bfe863ce98"
ETH_MEMBERS = ("ewap_dataset/README.txt", "ewap_dataset/seq_eth/info.txt", "ewap_dataset/seq_eth/obsmat.txt")


def fetch_eth_seq_eth_only(cache_dir: Path) -> dict[str, bytes]:
    cache_tgz = cache_dir / "ewap_dataset_light.tgz"
    if cache_tgz.is_file():
        data = cache_tgz.read_bytes()
    else:
        req = urllib.request.Request(ETH_URL, headers={"User-Agent": "Mozilla/5.0 (ETH seq_eth reproducibility check)"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read(500_001)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_tgz.write_bytes(data)
    if hashlib.sha256(data).hexdigest() != ETH_ARCHIVE_SHA:
        raise ValueError("ETH official archive SHA-256 mismatch")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as arc:
        return {m: arc.extractfile(m).read() for m in ETH_MEMBERS}


def build_eth_5plus7_disjoint_bundle(content: dict[str, bytes]) -> dict:
    """Build all 588 disjoint 12-obs (`5` hist + `7` fut at `0.4 s`) windows on `seq_eth`."""
    readme, info, table = (content[m] for m in ETH_MEMBERS)
    if b"pos_x pos_z pos_y" not in readme or b"2.5 fps" not in info or b"0.4 seconds" not in info:
        raise ValueError("ETH official header check failed")
    persons: dict[int, dict[int, tuple[float, float]]] = defaultdict(dict)
    snaps: dict[int, dict[int, tuple[float, float]]] = defaultdict(dict)
    for ln in table.splitlines():
        if not ln.strip():
            continue
        f = ln.split()
        fr, pid = int(float(f[0])), int(float(f[1]))
        xy = (float(f[2]), float(f[4]))
        if math.isfinite(xy[0]) and math.isfinite(xy[1]):
            persons[pid][fr] = xy
            snaps[fr][pid] = xy

    h_list, tr_list, ed_list, nbrm_list, bnew_list, run_ids = [], [], [], [], [], []
    run_counter = 0
    for pid in sorted(persons):
        trk = persons[pid]
        obs = sorted(trk)
        bounds = [0] + [i for i in range(1, len(obs)) if obs[i] - obs[i - 1] != 6] + [len(obs)]
        for lf, rt in zip(bounds, bounds[1:]):
            if rt - lf >= 12:
                run_counter += 1
            for first in range(lf, rt - 12 + 1, 12):
                frs = obs[first : first + 12]
                pts = np.array([trk[fr] for fr in frs], dtype=np.float64)
                x0, y0 = pts[4]
                h_rel = pts[:5] - pts[4:5]
                truth = pts[5:] - pts[4:5]
                f_hist = frs[:5]
                vx = (pts[4, 0] - pts[3, 0]) / 0.4
                vy = (pts[4, 1] - pts[3, 1]) / 0.4
                pool = []
                for npid, (nx, ny) in snaps[f_hist[-1]].items():
                    if npid == pid:
                        continue
                    dx, dy = nx - x0, ny - y0
                    dist = math.hypot(dx, dy)
                    if 1e-5 < dist <= 10.0:
                        pool.append((dist, npid, dx, dy))
                pool.sort(key=lambda z: (z[0], z[1]))
                edge = np.zeros((12, 7), dtype=np.float32)
                nbrm = np.zeros(12, dtype=np.float32)
                for m_i, (dist, npid, dx, dy) in enumerate(pool[:12]):
                    pres = [j for j in range(5) if npid in snaps[f_hist[j]]]
                    good = 1.0 if len(pres) >= 2 else 0.0
                    if len(pres) >= 2:
                        prv = pres[-2]
                        dt_n = (f_hist[-1] - f_hist[prv]) / 15.0
                        px, py = snaps[f_hist[prv]][npid]
                        nvx, nvy = (dx + x0 - px) / dt_n, (dy + y0 - py) / dt_n
                        dvx, dvy = nvx - vx, nvy - vy
                        close_v = -(dx * dvx + dy * dvy) / (dist + 1e-6)
                    else:
                        dvx = dvy = close_v = 0.0
                    edge[m_i] = [dx, dy, dvx, dvy, dist, close_v, good]
                    nbrm[m_i] = 1.0
                h_list.append(h_rel)
                tr_list.append(truth)
                ed_list.append(edge)
                nbrm_list.append(nbrm)
                bnew_list.append(first == lf and frs[0] > 60)
                run_ids.append(f"run_{run_counter:04d}")
    return {
        "n": len(h_list),
        "h_rel": np.stack(h_list, axis=0),
        "truth": np.stack(tr_list, axis=0),
        "edges": np.stack(ed_list, axis=0),
        "nbr_mask": np.stack(nbrm_list, axis=0),
        "b_new": np.array(bnew_list, dtype=bool),
        "runs": np.array(run_ids, dtype=str),
        "opened_members_sha256": {m: hashlib.sha256(content[m]).hexdigest() for m in ETH_MEMBERS},
    }


def _make_eth_state_one(
    e: dict, use_graph: bool, fut_grid_s: np.ndarray, gmat: np.ndarray, tau0: float | None, tau1: float, device: torch.device
) -> dict:
    n = e["n"]
    obs_dt = np.full((n, 4), 0.4, dtype=np.float64)
    h_g = e["h_rel"] @ gmat.T
    if tau0 is not None:
        h_g, _, _ = apply_sawtooth_ols_prefilter(h_g, obs_dt, tau0, tau1)
    ed = e["edges"].astype(np.float64).copy()
    ed[:, :, 0:2] = ed[:, :, 0:2] @ gmat.T
    ed[:, :, 2:4] = ed[:, :, 2:4] @ gmat.T
    nbr_m = e["nbr_mask"].copy() if use_graph else np.zeros_like(e["nbr_mask"])
    fut_mat = np.broadcast_to(fut_grid_s[None, :], (n, len(fut_grid_s))).copy()
    gd = {
        "history": torch.from_numpy(h_g).to(device),
        "truth": torch.zeros((n, len(fut_grid_s), 2), dtype=torch.float64, device=device),
        "bio_even": torch.zeros((n, 5, 11), dtype=torch.float32, device=device),
        "pose_vec_world": torch.zeros((n, 5, 2, 2), dtype=torch.float64, device=device),
        "signed_knee": torch.zeros((n, 5, 1), dtype=torch.float32, device=device),
        "quality": torch.zeros((n, 4), dtype=torch.float32, device=device),
        "m_pose": torch.zeros(n, dtype=torch.float32, device=device),
        "bbox_h": torch.full((n, 5), 100.0, dtype=torch.float32, device=device),
        "ank_conf": torch.zeros((n, 5), dtype=torch.float32, device=device),
        "edges": torch.from_numpy(ed.astype(np.float32)).to(device),
        "is_car": torch.zeros((n, 12), dtype=torch.float32, device=device),
        "nbr_mask": torch.from_numpy(nbr_m).to(device),
        "obs_dt": torch.from_numpy(obs_dt).to(device),
        "fut_s": torch.from_numpy(fut_mat).to(device),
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
    jb = {"gd": gd, "jac": None, "hist": h_g, "bbox": torch.full((n, 5, 4), 100.0, dtype=torch.float32)}
    return _build_state_from_extracted(jb, sc, ceph_z, np.eye(2, dtype=np.float64), device)


def _eth_slice_summary(err_map: dict[str, np.ndarray], msk: np.ndarray, runs: np.ndarray) -> dict:
    idx = np.flatnonzero(msk)
    r_sub = runs[idx]
    mw = {k: v[:, idx].mean(axis=0) for k, v in err_map.items()}
    models_out = {}
    for k, ew in mw.items():
        pe = ew.mean(axis=0)
        s_ade = err_map[k][:, idx, 0].mean(axis=1)
        sd_mm = float(s_ade.std(ddof=1) * 1000.0)
        models_out[k] = {
            "ade_m": round(float(pe[0]), 6),
            "fde_2p8s_m": round(float(pe[1]), 6),
            "mc_se_20seed_ade_mm": round(sd_mm / np.sqrt(len(s_ade)), 3),
            "n_seeds_beating_last2_cv": int((s_ade < mw["Last2_CV"][:, 0].mean() - 1e-9).sum()),
        }
    pairs = {}
    for k in models_out:
        if k != "Last2_CV":
            pairs[f"{k}_minus_Last2_CV"] = _loc_bootstrap_ci(mw[k] - mw["Last2_CV"], r_sub, n_boot=3000, seed=6401)
    return {"n_windows": int(len(idx)), "n_runs": int(len(set(r_sub.tolist()))), "models": models_out, "paired_run_cluster_ci95": pairs}


def _eth_run_split_conformal(pred_20s: dict[str, np.ndarray], truth: np.ndarray, runs: np.ndarray) -> dict:
    ur = sorted(set(runs.tolist()))
    cal_r = set(ur[::2])
    cal_i = np.array([i for i, r in enumerate(runs) if r in cal_r], dtype=np.int64)
    ev_i = np.array([i for i, r in enumerate(runs) if r not in cal_r], dtype=np.int64)
    scale_t = np.sqrt(np.arange(1, 8, dtype=np.float64) / 7.0)[None, :]
    out = {}
    for k, pr in pred_20s.items():
        out[k] = {}
        for alpha, tag in ((0.10, "target_90pct"), (0.05, "target_95pct")):
            ce, ct, re_l, rt_l = [], [], [], []
            for si in range(pr.shape[0]):
                dc = np.linalg.norm(pr[si, cal_i] - truth[cal_i], axis=-1)
                de = np.linalg.norm(pr[si, ev_i] - truth[ev_i], axis=-1)
                qe = _conformal_quantile(dc[:, -1], alpha)
                qt = _conformal_quantile((dc / scale_t).max(axis=1), alpha)
                ce.append(float((de[:, -1] <= qe).mean()))
                ct.append(float(((de / scale_t).max(axis=1) <= qt).mean()))
                re_l.append(qe)
                rt_l.append(qt)
            out[k][tag] = {
                "empirical_endpoint_coverage_20seed": round(float(np.mean(ce)), 4),
                "empirical_tube_coverage_20seed": round(float(np.mean(ct)), 4),
                "mean_endpoint_radius_m": round(float(np.mean(re_l)), 4),
                "mean_scaled_tube_radius_m": round(float(np.mean(rt_l)), 4),
            }
    return out


def _audit_waves40_to_63_manifest_and_privacy(repo_dir: Path, ws_dir: Path) -> dict:
    res_dir = repo_dir / "results"
    wave_files = sorted(
        p for p in res_dir.glob("wave*.json")
        if re.match(r"^wave(4[0-9]|5[0-9]|6[0-35])_.*\.json$", p.name)
    )
    manifest = {}
    nan_inf_files = []
    for p in wave_files:
        raw = p.read_bytes()
        txt = raw.decode("utf-8")
        try:
            json.loads(txt, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
        except ValueError:
            nan_inf_files.append(p.name)
        manifest[p.name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}

    ped_pat = re.compile(r"pedestrian:\d+")
    leaks = []
    for root in (repo_dir / "results", repo_dir / "paper", repo_dir / "docs", ws_dir / "JRDB24_Blind_Review_Package"):
        if not root.exists():
            continue
        for fp in sorted(root.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in {".json", ".md", ".tex", ".csv", ".txt"}:
                continue
            txt = fp.read_text(encoding="utf-8", errors="ignore")
            if ped_pat.search(txt):
                leaks.append(str(fp.relative_to(ws_dir) if ws_dir in fp.parents else fp.name))

    pkg = ws_dir / "JRDB24_Blind_Review_Package"
    vids = sorted((pkg / "clips").glob("J*.mp4")) if (pkg / "clips").is_dir() else []
    raters = sorted(pkg.glob("rater*_J01_J24_blind_template.csv")) if pkg.is_dir() else []
    cman = json.loads((pkg / "clip_manifest_blind.json").read_text(encoding="utf-8")) if (pkg / "clip_manifest_blind.json").is_file() else {}
    locatable_cnt = sum(1 for c in cman.get("cases", []) if c.get("annotation_box_locatable_all_9_ticks"))
    forbidden_in_pkg = [
        fp.name for fp in (pkg.rglob("*") if pkg.is_dir() else [])
        if fp.is_file() and any(tok in fp.name.lower() for tok in ("vault", "mapping", "alarm", "ankle", "truth"))
    ]
    return {
        "verified_wave40_to_63_json_count": len(manifest),
        "nan_or_infinity_files": nan_inf_files,
        "pedestrian_raw_id_leak_files": leaks,
        "jrdb24_blind_package_audit": {
            "judgable_rgb_mp4_ready_count": len(vids),
            "missing_authorized_rgb_count": int(cman.get("missing_rgb_clips_count", 24)),
            "locatable_9tick_box_case_count": int(locatable_cnt),
            "empty_rater_csv_count": len(raters),
            "rater_guide_present": (pkg / "README_评审说明.md").is_file(),
            "forbidden_groundtruth_or_alarm_files": forbidden_in_pkg,
        },
        "wave40_to_63_sha256_manifest": manifest,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--refresh-manifest-only", action="store_true")
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    ws_dir = repo_dir.parent
    if args.refresh_manifest_only and args.out_json.is_file():
        doc = json.loads(args.out_json.read_text(encoding="utf-8"))
        doc["cryptographic_and_privacy_manifest"] = _audit_waves40_to_63_manifest_and_privacy(repo_dir, ws_dir)
        raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
        args.out_json.write_bytes(raw)
        print(f"REFRESHED MANIFEST {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()})", flush=True)
        return
    device = torch.device("cpu")
    torch.set_num_threads(2)
    t0 = time.time()

    eth_content = fetch_eth_seq_eth_only(args.inp_dir)
    eth = build_eth_5plus7_disjoint_bundle(eth_content)
    n_e = eth["n"]
    all_e = np.arange(n_e, dtype=np.int64)
    all_e_t = torch.from_numpy(all_e).to(device)

    with open(args.inp_dir / "jrdb_cache.pkl", "rb") as f:
        j_data, _ = pickle.load(f)
    h_j, t_j = j_data["history"].numpy().astype(np.float64), j_data["truth"].numpy().astype(np.float64)
    ya_j, va_j, on_j, is_b = j_data["y_act"], j_data["valid_act"], j_data["onset"], j_data["is_blind"]
    b_new_j = np.asarray(j_data["e_true"], dtype=bool)
    tr_j = np.flatnonzero(~is_b)
    fut_j7 = np.arange(1, t_j.shape[1] + 1, dtype=np.float64) * 0.4
    fut_j_mat = np.broadcast_to(fut_j7[None, :], (len(h_j), t_j.shape[1])).copy()
    tau0_j, tau1_j = calibrate_sawtooth_thresholds_source_only(h_j[tr_j], 0.4, fut_j_mat[tr_j], t_j[tr_j], seed=6402)
    gd_j = {k: j_data[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd_j["obs_dt"] = torch.full((len(h_j), 1), 0.4, dtype=torch.float64, device=device)
    gd_j["fut_s"] = torch.from_numpy(fut_j_mat).to(device)
    gd_j["y_act"], gd_j["valid_act"] = torch.from_numpy(ya_j).to(device), torch.from_numpy(va_j).to(device)
    jb = {"gd": gd_j, "jac": None, "hist": h_j, "bbox": torch.from_numpy(j_data["boxes_2d"])}
    ceph3 = extract_blazepose33_cephalocaudal_and_gaze(j_data["joints_3d"], j_data["pose_vec_world"].numpy(), j_data["bio_even"].numpy(), j_data["signed_knee"].numpy())
    with torch.inference_mode():
        scj = compute_split_anatomical_covisibility(None, None, gd_j["bio_even"], gd_j["pose_vec_world"], gd_j["signed_knee"], gd_j["quality"])
    stj_id = _build_state_from_extracted(jb, scj, ceph3, np.eye(2, dtype=np.float64), device)

    b_p = _load_pinns_bundle_w40(_build_args_ns(args.inp_dir, repo_dir), device)
    b_p["gd"]["bbox_h"] = b_p["bbox"][:, :, 3].to(device)
    b_p["gd"]["ank_conf"] = (0.5 * (b_p["kpts"][:, :, 15, 2] + b_p["kpts"][:, :, 16, 2])).clamp(0.0, 1.0).to(device)
    b_new_p = compute_pinns_causal_midclip_new_bit(args.inp_dir)
    with torch.inference_mode():
        sc_p = compute_split_anatomical_covisibility(b_p["kpts"].to(device), b_p["bbox"].to(device), b_p["gd"]["bio_even"], b_p["gd"]["pose_vec_world"], b_p["gd"]["signed_knee"], b_p["gd"]["quality"])
    ceph_p = extract_coco17_cephalocaudal_and_gaze(b_p["kpts"].numpy(), b_p["bbox"].numpy(), b_p["gd"]["pose_vec_world"].cpu().numpy(), b_p["gd"]["bio_even"].cpu().numpy(), b_p["gd"]["signed_knee"].cpu().numpy())
    st_p = _build_state_from_extracted(b_p, sc_p, ceph_p, np.eye(2, dtype=np.float64), device)
    tau0_p, tau1_p = calibrate_sawtooth_thresholds_source_only(b_p["hist"], b_p["gd"]["obs_dt"].cpu().numpy(), b_p["gd"]["fut_s"].cpu().numpy(), b_p["truth"], seed=6403)
    fut_p30 = np.arange(1, 31, dtype=np.float64) * 0.1
    idx_p7 = np.array([3, 7, 11, 15, 19, 23, 27], dtype=np.int64)

    eye = np.eye(2, dtype=np.float64)
    st_ej_g = _make_eth_state_one(eth, True, fut_j7, eye, None, tau1_j, device)
    st_ej_ng = _make_eth_state_one(eth, False, fut_j7, eye, None, tau1_j, device)
    st_ej_saw = _make_eth_state_one(eth, True, fut_j7, eye, tau0_j, tau1_j, device)
    st_ej_o2 = {tn: _make_eth_state_one(eth, True, fut_j7, gm, tau0_j, tau1_j, device) for tn, gm in O2_TRANSFORMS.items()}
    st_ep_g = _make_eth_state_one(eth, True, fut_p30, eye, None, tau1_p, device)
    st_ep_saw = _make_eth_state_one(eth, True, fut_p30, eye, tau0_p, tau1_p, device)

    obs_dt_e = np.full((n_e, 4), 0.4, dtype=np.float64)
    fut_e7 = np.broadcast_to((np.arange(1, 8, dtype=np.float64) * 0.4)[None, :], (n_e, 7)).copy()
    cv2, _ = compute_last2_cv(eth["h_rel"], obs_dt_e, fut_e7)
    cv5, _ = compute_five_point_ols_cv(eth["h_rel"], obs_dt_e, fut_e7)
    d_cv2 = np.linalg.norm(cv2 - eth["truth"], axis=-1)
    d_cv5 = np.linalg.norm(cv5 - eth["truth"], axis=-1)

    arms = (
        "Last2_CV",
        "Window5_OLS_CV",
        "JRDB0p4s_IP_RIMM_SCPA_NoGraph",
        "JRDB0p4s_IP_RIMM_SCPA_StrictO2",
        "JRDB0p4s_SAW_IP_RIMM_SCPA_StrictO2",
        "JRDB0p4s_HN_IP_StrictO2_PopOpt",
        "JRDB0p4s_TA_IP_NewTrackPassivity",
        "PINNS0p1s_ClockAware_IP_RIMM_SCPA",
        "PINNS0p1s_ClockAware_SAW_IP_RIMM_SCPA",
    )
    err = {a: np.zeros((len(ALL_SEEDS_20), n_e, 2), dtype=np.float64) for a in arms}
    preds_conf = {a: np.zeros((len(ALL_SEEDS_20), n_e, 7, 2), dtype=np.float64) for a in ("Last2_CV", "JRDB0p4s_IP_RIMM_SCPA_StrictO2", "JRDB0p4s_SAW_IP_RIMM_SCPA_StrictO2", "PINNS0p1s_ClockAware_SAW_IP_RIMM_SCPA")}
    o2_max = {tn: 0.0 for tn in O2_TRANSFORMS}
    all_tr_p = np.arange(len(b_p["hist"]), dtype=np.int64)

    for si, seed in enumerate(ALL_SEEDS_20):
        err["Last2_CV"][si] = np.column_stack((d_cv2.mean(1), d_cv2[:, -1]))
        err["Window5_OLS_CV"][si] = np.column_stack((d_cv5.mean(1), d_cv5[:, -1]))
        preds_conf["Last2_CV"][si] = cv2
        fitj = _fit_joint_ip_and_ta_fold(seed, False, j_data["location"], gd_j, scj, None, stj_id, t_j, ya_j, va_j, on_j, b_new_j, tr_j, 0.4, 96, args.epochs, device)
        fithn_j = _fit_hn_pipeline_fold(seed, j_data["location"], gd_j, scj, None, stj_id, t_j, ya_j, va_j, on_j, tr_j, 0.4, 96, args.epochs, device)
        fitp = _fit_joint_ip_and_ta_fold(seed, True, b_p["grp"], b_p["gd"], sc_p, b_p["jac"], st_p, b_p["truth"], b_p["ya"], b_p["va"], b_p["onset"], b_new_p, all_tr_p, 0.1, 128, args.epochs, device)

        oj_g = _infer_joint_ip_and_ta(st_ej_g, eth["b_new"], all_e, all_e_t, fitj)
        oj_ng = _infer_joint_ip_and_ta(st_ej_ng, eth["b_new"], all_e, all_e_t, fitj)
        oj_saw = _infer_joint_ip_and_ta(st_ej_saw, eth["b_new"], all_e, all_e_t, fitj)
        ohn_j = _infer_w49_single_path(st_ej_g, all_e, all_e_t, fithn_j)
        op_g = _infer_joint_ip_and_ta(st_ep_g, eth["b_new"], all_e, all_e_t, fitp)
        op_saw = _infer_joint_ip_and_ta(st_ep_saw, eth["b_new"], all_e, all_e_t, fitp)

        pmap = {
            "JRDB0p4s_IP_RIMM_SCPA_NoGraph": oj_ng["IP_RIMM_SCPA_StrictO2_Top1"][:, :7],
            "JRDB0p4s_IP_RIMM_SCPA_StrictO2": oj_g["IP_RIMM_SCPA_StrictO2_Top1"][:, :7],
            "JRDB0p4s_SAW_IP_RIMM_SCPA_StrictO2": oj_saw["IP_RIMM_SCPA_StrictO2_Top1"][:, :7],
            "JRDB0p4s_HN_IP_StrictO2_PopOpt": ohn_j["HN_IP_StrictO2_PopOpt"][:, :7],
            "JRDB0p4s_TA_IP_NewTrackPassivity": oj_g["TA_IP_SharedHigh_NewTrackPassivity"][:, :7],
            "PINNS0p1s_ClockAware_IP_RIMM_SCPA": op_g["IP_RIMM_SCPA_StrictO2_Top1"][:, idx_p7],
            "PINNS0p1s_ClockAware_SAW_IP_RIMM_SCPA": op_saw["IP_RIMM_SCPA_StrictO2_Top1"][:, idx_p7],
        }
        for k_nm, pr in pmap.items():
            dd = np.linalg.norm(pr - eth["truth"], axis=-1)
            err[k_nm][si] = np.column_stack((dd.mean(1), dd[:, -1]))
            if k_nm in preds_conf:
                preds_conf[k_nm][si] = pr
        for tn, gm in O2_TRANSFORMS.items():
            oj_t = _infer_joint_ip_and_ta(st_ej_o2[tn], eth["b_new"], all_e, all_e_t, fitj)
            mx = float(np.linalg.norm((pmap["JRDB0p4s_SAW_IP_RIMM_SCPA_StrictO2"] @ gm.T) - oj_t["IP_RIMM_SCPA_StrictO2_Top1"][:, :7], axis=-1).max())
            o2_max[tn] = max(o2_max[tn], mx)
        print(f"[W64 ETH seq_eth] seed={seed} ({si+1}/{len(ALL_SEEDS_20)})", flush=True)

    d5 = np.linalg.norm(np.diff(eth["h_rel"], axis=1), axis=-1).sum(axis=1)
    soc_close = ((eth["nbr_mask"] > 0.5) & (eth["edges"][:, :, 4] <= 4.0)).any(axis=1)
    v_in = (eth["h_rel"][:, 4] - eth["h_rel"][:, 3]) / 0.4
    v_out = (eth["truth"][:, -1] - eth["h_rel"][:, 4]) / 2.8
    ang = np.degrees(np.arccos(np.clip((v_in * v_out).sum(1) / np.maximum(np.linalg.norm(v_in, axis=1) * np.linalg.norm(v_out, axis=1), 1e-6), -1.0, 1.0)))
    m_turn = (np.linalg.norm(v_in, axis=1) > 0.30) & (np.linalg.norm(v_out, axis=1) > 0.30) & (ang > 25.0)

    doc = {
        "wave": "wave64_eth_zeroshot_and_full_manifest_audit",
        "eth_source": {"url": ETH_URL, "archive_sha256": ETH_ARCHIVE_SHA, "opened_members_sha256": eth["opened_members_sha256"], "seq_hotel_opened": False},
        "same_path_5transform_o2_max_discrepancy_m": {tn: round(v, 10) for tn, v in o2_max.items()},
        "eth_seq_eth_20seed_strata": {
            "all_588": _eth_slice_summary(err, np.ones(n_e, dtype=bool), eth["runs"]),
            "lowdisp_lt0p8m_1p6s": _eth_slice_summary(err, d5 < 0.80, eth["runs"]),
            "social_close_le4m": _eth_slice_summary(err, soc_close, eth["runs"]),
            "turning_gt25deg": _eth_slice_summary(err, m_turn, eth["runs"]),
        },
        "eth_run_split_conformal_20seed": _eth_run_split_conformal(preds_conf, eth["truth"], eth["runs"]),
        "cryptographic_and_privacy_manifest": _audit_waves40_to_63_manifest_and_privacy(repo_dir, ws_dir),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
