"""Audited replay of Wave 92 with an observation-only ego-vehicle graph rule.
The historical archive used full-sequence speed, so this replay is a changed protocol.
Original scope: Pre-Registered Single-Shot Blind Post-Occlusion Emergence & Vehicle-Closing Benchmark
on Untouched External Intersections (Karlsruhe `KITTI Tracking` 10 Hz Camera+OXTS+RTMPose+Vehicles
& Four Untouched Chinese Signalized Intersections `SinD` 10 Hz: Tianjin, Chongqing, Changchun, Xi'an).

Frozen PINNS models use a 20-seed slot-0 trajectory ensemble before scoring.
IP does not use medoid fusion in this script. Compare only within this replay,
against last-two constant velocity and five-point linear fitting at three seconds.
The original preregistration digest identifies the historical plan only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from scripts.ppt_mainline_o2_models import _map_uv_torch, build_ground_pose_o2_inputs
from scripts.run_o2_hetero_graph_pinns_and_dut import _pinns_window_edges
from scripts.run_wave23_jaad_autopose_and_isofpr_leadtime import _load_rtmpose_extractor
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm
from scripts.run_wave42_tnt_bodyparts_and_kooij_5seed import _fit_matched_rimm_variant
from scripts.run_wave45_same_path_o2_and_cache_5seed import O2_TRANSFORMS
from scripts.run_wave59_20seed_grand_convergence_audit import ALL_SEEDS_20
from scripts.run_wave78_equal_input_official_st_and_subgroups import load_pinns_bundle_from_staged
from scripts.run_wave79_crossroad_interaction_and_turn_ranking import _car_ttc_masks
from src.data.features import build_pose_and_quality_features
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.ip_rimm_scpa import calibrate_source_zigzag_anchor, fit_ip_rimm_scpa_swa_fold
from src.models.preregistered_blind_emergence_eval import (
    evaluate_preregistered_blind_emergence,
    preregistration_digest_sha256,
)
from src.models.ray_kalman_and_cusum import compute_homography_jacobian_world
from src.models.rimm_ah_scpa import calibrate_source_rimm_params
from src.models.sawtooth_equivariant_prefilter import (
    apply_sawtooth_ols_prefilter,
    calibrate_sawtooth_thresholds_source_only,
)


def _oxts_to_world_poses(oxts_file: Path) -> np.ndarray:
    """Convert KITTI OXTS GPS/IMU stream into metric SE(3) world poses [T, 4, 4] anchored at frame 0."""
    lines = [ln.strip().split() for ln in oxts_file.read_text().splitlines() if ln.strip()]
    poses, scale, origin_inv, er = [], None, None, 6378137.0
    for vals in lines:
        lat, lon, alt, rx, ry, rz = map(float, vals[:6])
        if scale is None:
            scale = math.cos(lat * math.pi / 180.0)
        tx = scale * lon * math.pi * er / 180.0
        ty = scale * er * math.log(math.tan((90.0 + lat) * math.pi / 360.0))
        cx, sx = math.cos(rx), math.sin(rx)
        cy, sy = math.cos(ry), math.sin(ry)
        cz, sz = math.cos(rz), math.sin(rz)
        r_mat = (
            np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
            @ np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
            @ np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
        )
        t_mat = np.eye(4, dtype=np.float64)
        t_mat[:3, :3] = r_mat
        t_mat[:3, 3] = [tx, ty, alt]
        if origin_inv is None:
            origin_inv = np.linalg.inv(t_mat)
        poses.append(origin_inv @ t_mat)
    return np.stack(poses, axis=0)


def _load_kitti_calib(cfile: Path) -> tuple[np.ndarray, np.ndarray]:
    d: dict[str, np.ndarray] = {}
    for ln in cfile.read_text().splitlines():
        if not ln.strip():
            continue
        k, v = ln.split(":", 1) if ":" in ln else ln.split(None, 1)
        d[k.strip()] = np.fromstring(v, sep=" ")
    r_rect = np.eye(4, dtype=np.float64)
    r_rect[:3, :3] = d["R_rect"].reshape(3, 3)
    tr_vc = np.eye(4, dtype=np.float64)
    tr_vc[:3, :4] = d["Tr_velo_cam"].reshape(3, 4)
    tr_iv = np.eye(4, dtype=np.float64)
    tr_iv[:3, :4] = d["Tr_imu_velo"].reshape(3, 4)
    t_imu_cam = np.linalg.inv(tr_iv) @ np.linalg.inv(tr_vc) @ np.linalg.inv(r_rect)
    return d["P2"].reshape(3, 4).astype(np.float64), t_imu_cam


def _pinns_conv_world_homography(p2: np.ndarray, t_world_cam: np.ndarray, z_world_ground: float) -> np.ndarray:
    """Exact 3x3 image->world ground homography in PINNS convention (`y = y_sum - raw_y` with `y_sum = 0`)."""
    m_proj = p2 @ np.linalg.inv(t_world_cam)  # (3, 4): [X_w, Y_w, Z_w, 1]^T -> lambda * [u, v, 1]^T
    h_img_from_world = np.column_stack((m_proj[:, 0], m_proj[:, 1], z_world_ground * m_proj[:, 2] + m_proj[:, 3]))
    if abs(float(np.linalg.det(h_img_from_world))) <= 1e-12:
        raise ValueError("Singular camera-to-world ground homography")
    h_world_from_img = np.linalg.inv(h_img_from_world)
    h_pinns = h_world_from_img.copy()
    h_pinns[1, :] = -h_pinns[1, :]
    return h_pinns


def _per_frame_pose_and_jac(
    hist_t: torch.Tensor,
    kpts_t: torch.Tensor,
    bbox_t: torch.Tensor,
    hm_5: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Project each causal frame k in {0..4} via its own stationary-world homography H(t_{k}) (zero ego drift)."""
    n = len(hist_t)
    ys0 = torch.zeros(n, dtype=torch.float64)
    per_k = [build_ground_pose_o2_inputs(hist_t.double(), kpts_t, bbox_t, hm_5[:, k], ys0) for k in range(5)]
    jac_k = [compute_homography_jacobian_world(bbox_t[:, k : k + 1], hm_5[:, k], ys0) for k in range(5)]
    base = per_k[-1]
    out = {
        "bio_even": base["bio_even"].float(),
        "q_bio": base["q_bio"].float(),
        "signed_knee": base["signed_knee"].float(),
        "pose_vec_world": torch.cat([per_k[k]["pose_vec_world"][:, k : k + 1] for k in range(5)], dim=1).double(),
        "m_pose": base["m_pose"].float(),
    }
    return out, torch.cat(jac_k, dim=1).float()


def clear_after_occlusion(earlier,current):
    """An occlusion transition requires explicit current visibility."""
    return current == 0 and any(o in (1,2) for o in earlier[-8:])


def fixed_sind_clock(times):
    """Verify the observed and scoring grids. Network queries are fixed beforehand."""
    ts=np.asarray(times,dtype=np.float64)
    if ts.shape!=(35,) or not np.isfinite(ts).all() or not np.allclose(
            ts-ts[0],np.arange(35)*.1,rtol=0,atol=1e-5):
        raise ValueError("SinD sample does not match the fixed 10 Hz scoring grid")
    return np.full(4,.1),np.arange(1,31,dtype=np.float64)*.1


def observed_kitti_graph(snaps, poses, frames, tid):
    """Only use the five contiguous observed poses when deciding whether ego is moving."""
    if len(frames)!=5 or frames[0]<0 or not np.all(np.diff(frames)==1):
        raise ValueError("Need five ordered KITTI observations")
    ego = np.asarray(poses)[list(frames), :2, 3]
    moving = np.linalg.norm(np.diff(ego,axis=0),axis=1).mean() / .10 >= .50
    obs = [dict(snaps[f]) for f in frames]
    if moving:
        for snapshot, xy in zip(obs,ego):
            snapshot[("Car",-999)] = xy.copy()
    return _pinns_window_edges(obs, tid)


def build_kitti_karlsruhe_blind_bundle(inp_dir: Path, dev: torch.device) -> dict[str, object]:
    """Build untouched Karlsruhe (KITTI 10 Hz) bundle with real RTMPose-m 2D skeletons, world homographies, & vehicles."""
    kdir = inp_dir / "kitti_raw"
    tdir, img_dir = kdir / "training", kdir / "images_subset"
    ext = _load_rtmpose_extractor(inp_dir)

    raw_wins: list[dict[str, object]] = []
    frame_boxes_needed: dict[tuple[str, int], list[tuple[int, int, tuple[float, float, float, float]]]] = {}

    for lf in sorted((tdir / "label_02").glob("*.txt")):
        seq = lf.stem
        poses = _oxts_to_world_poses(tdir / "oxts" / f"{seq}.txt")
        p2, t_imu_cam = _load_kitti_calib(tdir / "calib" / f"{seq}.txt")
        t_world_cam_all = poses @ t_imu_cam[None, :, :]
        peds: dict[int, dict[int, tuple[np.ndarray, float, int, list[float], np.ndarray]]] = {}
        snaps: dict[int, dict[tuple[str, int], np.ndarray]] = {
            fr: {} for fr in range(len(poses))
        }
        for ln in lf.read_text().splitlines():
            sp = ln.split()
            fr, tid, typ = int(sp[0]), int(sp[1]), sp[2]
            if typ == "DontCare" or fr >= len(poses):
                continue
            loc_c = np.array([float(sp[13]), float(sp[14]), float(sp[15]), 1.0], dtype=np.float64)
            pw3 = (t_world_cam_all[fr] @ loc_c)[:3]
            if typ == "Pedestrian":
                peds.setdefault(tid, {})[fr] = (pw3, float(sp[3]), int(sp[4]), [float(x) for x in sp[6:10]], loc_c)
                snaps[fr][("Person", tid)] = pw3[:2].copy()
            elif typ == "Cyclist":
                snaps[fr][("Person", 100000 + tid)] = pw3[:2].copy()
            elif typ in ("Car", "Van", "Truck", "Tram"):
                snaps[fr][("Car", tid)] = pw3[:2].copy()

        for tid, fmap in sorted(peds.items()):
            frs = sorted(fmap)
            runs: list[list[int]] = []
            for f in frs:
                if not runs or f != runs[-1][-1] + 1:
                    runs.append([f])
                else:
                    runs[-1].append(f)
            for run in runs:
                if len(run) < 35:
                    continue
                disj_t0s = {run[s + 4] for s in range(0, len(run) - 34, 35)}
                emg_map: dict[int, tuple[bool, bool]] = {}
                used_t0 = -999
                for idx in range(4, len(run) - 30):
                    fw = run[idx - 4 : idx + 1]
                    t0 = fw[-1]
                    if t0 - used_t0 < 35:
                        continue
                    bt0 = fmap[t0][3]
                    if (bt0[3] - bt0[1]) < 50.0 or fmap[t0][1] >= 0.35:
                        continue
                    b0 = fmap[fw[0]][3]
                    is_int = idx == 4 and run[0] > 0 and fmap[fw[0]][1] < 0.20 and b0[0] > 35.0 and b0[2] < 1207.0
                    p_occ = [fmap[run[k]][2] for k in range(max(0, idx - 8), idx)]
                    was_clear = clear_after_occlusion(p_occ,fmap[t0][2])
                    historical_union = was_clear or (
                        idx == 4 and run[0] > 0 and fmap[fw[0]][2] in (1, 2)
                    )
                    if is_int or historical_union:
                        used_t0 = t0
                        emg_map[t0] = (bool(historical_union), bool(was_clear))

                pos_in_run = {f: i for i, f in enumerate(run)}
                for t0 in sorted(disj_t0s | set(emg_map)):
                    i0 = pos_in_run[t0]
                    fw = run[i0 - 4 : i0 + 1]
                    ff = run[i0 + 1 : i0 + 31]
                    h_xy = np.stack([fmap[f][0][:2] for f in fw], axis=0)
                    y_xy = np.stack([fmap[f][0][:2] for f in ff], axis=0)
                    hm5, uv_chk, bb5 = [], [], []
                    for k, f in enumerate(fw):
                        pw3, _, _, bx, lc = fmap[f]
                        hp = _pinns_conv_world_homography(p2, t_world_cam_all[f], float(pw3[2]))
                        pr = p2 @ lc
                        uv3 = pr[:2] / pr[2]
                        hm5.append(hp)
                        uv_chk.append((uv3, pw3[:2]))
                        cx, cy, bw, bh = 0.5 * (bx[0] + bx[2]), 0.5 * (bx[1] + bx[3]), bx[2] - bx[0], bx[3] - bx[1]
                        bb5.append([cx, cy, bw, bh])
                        frame_boxes_needed.setdefault((seq, f), []).append((len(raw_wins), k, (cx, cy, bw, bh)))
                    ed, ic, nm = observed_kitti_graph(snaps, poses, fw, tid)
                    raw_wins.append({
                        "seq": seq, "cluster": f"{seq}_p{tid}", "t0": t0, "hist_world": h_xy, "fut_world": y_xy,
                        "hm5": np.stack(hm5, axis=0), "uv_chk": uv_chk, "bb5": np.array(bb5, dtype=np.float32),
                        "ed": ed, "ic": ic, "nm": nm, "is_disjoint": t0 in disj_t0s,
                        "is_emergence": t0 in emg_map,
                        "legacy_occluded": emg_map.get(t0,(False,False))[0],
                        "is_human_deocc": emg_map.get(t0, (False, False))[1],
                        "clear_in_five": t0 in emg_map and clear_after_occlusion(
                            [fmap[f][2] for f in fw[:-1]],fmap[t0][2]),
                    })
    return _finalize_kitti_rtmpose_tensors(raw_wins, frame_boxes_needed, img_dir, ext, dev)


def _finalize_kitti_rtmpose_tensors(
    raw_wins: list[dict[str, object]],
    frame_boxes_needed: dict[tuple[str, int], list[tuple[int, int, tuple[float, float, float, float]]]],
    img_dir: Path,
    ext: object,
    dev: torch.device,
) -> dict[str, object]:
    n = len(raw_wins)
    kpts = np.zeros((n, 5, 17, 3), dtype=np.float32)
    img_hs = np.full(n, 375.0, dtype=np.float32)
    crops_b, cnts_b, scls_b, meta_b = [], [], [], []

    def _flush() -> None:
        if not crops_b:
            return
        uvc = ext.infer_warped_crops(np.concatenate(crops_b, 0), np.concatenate(cnts_b, 0), np.concatenate(scls_b, 0))
        for (wi, ki), kp in zip(meta_b, uvc):
            kpts[wi, ki] = kp.astype(np.float32)
        crops_b.clear(); cnts_b.clear(); scls_b.clear(); meta_b.clear()

    for (seq, fr), reqs in sorted(frame_boxes_needed.items()):
        bgr = cv2.imread(str(img_dir / f"{seq}_{fr:06d}.png"), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing cached Karlsruhe RGB frame {seq}_{fr:06d}.png")
        ih = float(bgr.shape[0])
        for wi, _, _ in reqs:
            img_hs[wi] = ih
        b_arr = np.array([bx for _, _, bx in reqs], dtype=np.float32)
        cr, ct, sc = ext.warp_crops(bgr, b_arr)
        crops_b.append(cr); cnts_b.append(ct); scls_b.append(sc)
        meta_b.extend((wi, ki) for wi, ki, _ in reqs)
        if sum(len(x) for x in crops_b) >= 256:
            _flush()
    _flush()

    hist_w = np.stack([w["hist_world"] for w in raw_wins], axis=0).astype(np.float64)
    fut_w = np.stack([w["fut_world"] for w in raw_wins], axis=0).astype(np.float64)
    hm5_np = np.stack([w["hm5"] for w in raw_wins], axis=0).astype(np.float64)
    bb_np = np.stack([w["bb5"] for w in raw_wins], axis=0).astype(np.float32)
    ed_np = np.stack([w["ed"] for w in raw_wins], axis=0).astype(np.float32)
    ic_np = np.stack([w["ic"] for w in raw_wins], axis=0).astype(np.float32)
    nm_np = np.stack([w["nm"] for w in raw_wins], axis=0).astype(np.float32)

    # Runtime projective-homography verification across all 5 causal frames (< 1e-5 m residual)
    max_reproj_m = 0.0
    for i, w in enumerate(raw_wins):
        for k, (uv3, pw2) in enumerate(w["uv_chk"]):
            mp_xy, ok = _map_uv_torch(torch.tensor(uv3[None]), torch.tensor(hm5_np[i, k][None]), torch.zeros(1, dtype=torch.float64))
            assert bool(ok.item()), "Invalid homography footpoint denominator"
            max_reproj_m = max(max_reproj_m, float(np.linalg.norm(mp_xy[0].numpy() - pw2)))
    if max_reproj_m > 1e-4:
        raise RuntimeError(f"Karlsruhe homography footpoint check exceeded 0.1 mm: {max_reproj_m}")

    h_rel = hist_w - hist_w[:, -1:, :]
    y_rel = fut_w - hist_w[:, -1:, :]
    obs_m = np.ones(5, dtype=np.float32)
    q_np = np.stack([build_pose_and_quality_features(kpts[i], bb_np[i], obs_m, float(img_hs[i]))[1] for i in range(n)]).astype(np.float32)
    hist_t, kpts_t, bb_t, hm5_t = torch.from_numpy(h_rel), torch.from_numpy(kpts), torch.from_numpy(bb_np), torch.from_numpy(hm5_np)
    gpd, jac_t = _per_frame_pose_and_jac(hist_t, kpts_t, bb_t, hm5_t)
    qv_t = torch.from_numpy(q_np)
    sc_d = compute_split_anatomical_covisibility(kpts_t, bb_t, gpd["bio_even"], gpd["pose_vec_world"], gpd["signed_knee"], qv_t)
    gd = {
        "history": hist_t.to(dev), "truth": torch.from_numpy(y_rel).to(dev),
        **{k: v.to(dev) for k, v in gpd.items() if k != "q_bio"},
        "quality": qv_t.to(dev), "bbox_h": bb_t[..., 3].to(dev),
        "ank_conf": (0.5 * (kpts_t[:, :, 15, 2] + kpts_t[:, :, 16, 2])).clamp(0.0, 1.0).to(dev),
        "edges": torch.from_numpy(ed_np).to(dev), "is_car": torch.from_numpy(ic_np).to(dev), "nbr_mask": torch.from_numpy(nm_np).to(dev),
        "obs_dt": torch.full((n, 4), 0.10, dtype=torch.float64, device=dev),
        "fut_s": torch.arange(1, 31, dtype=torch.float64, device=dev)[None].expand(n, -1) * 0.10,
    }
    path_len = np.linalg.norm(np.diff(hist_w, axis=1), axis=-1).sum(axis=1)
    emg_m = np.array([bool(w["is_emergence"]) for w in raw_wins], dtype=bool)
    car_m = _car_ttc_masks(ed_np, ic_np, nm_np)["car_closing_ttc_le4s"]
    return {
        "n": n, "hist_world": hist_w, "fut_world": fut_w, "h_rel": h_rel, "y_rel": y_rel,
        "seqs": np.array([str(w["seq"]) for w in raw_wins]), "clusters": np.array([str(w["cluster"]) for w in raw_wins]),
        "gd": gd, "sc": {k: v.to(dev) for k, v in sc_d.items()}, "jac": jac_t.to(dev),
        "kpts_np": kpts, "bb_np": bb_np, "q_np": q_np, "max_homography_reproj_err_m": max_reproj_m,
        "masks": {
            "entry_or_occlusion_screen": emg_m,
            "now_clear_after_prior_8": np.array([w["is_human_deocc"] for w in raw_wins],dtype=bool),
            "now_clear_within_five_observations": np.array([w["clear_in_five"] for w in raw_wins],dtype=bool),
            "legacy_occlusion_without_confirmed_clearance": np.array([
                w["legacy_occluded"] and not w["is_human_deocc"] for w in raw_wins],dtype=bool),
            "entry_or_occlusion_lowdisp_lt0p5m": emg_m & (path_len < 0.50),
            "disjoint_all_windows": np.array([bool(w["is_disjoint"]) for w in raw_wins], dtype=bool),
            "car_closing_ttc_le4s_all": car_m,
            "car_closing_ttc_le4s_emergence": emg_m & car_m,
        },
    }


def build_sind_4city_blind_bundle(inp_dir: Path, tau0: float, tau1: float, dev: torch.device) -> dict[str, object]:
    """Build untouched 4-city Chinese signalized intersections (SinD: Tianjin, Chongqing, Changchun, Xi'an, 10 Hz)."""
    from scripts.run_wave69_canonical_span_crossrate_transfer_audit import causal_canonical_linear_resample

    sdir = inp_dir / "sind_raw"
    cities = ("Tianjin", "Chongqing", "Changchun", "Xian")
    h_list, y_list, dt_list, fs_list, ed_list, ic_list, nm_list = [], [], [], [], [], [], []
    city_list, clus_list, new_entry_list, veh_occ_adj_list = [], [], [], []

    for ci_idx, city in enumerate(cities):
        snaps: dict[int, dict[tuple[str, int], np.ndarray]] = {}
        large_vehs: dict[int, list[np.ndarray]] = {}
        peds: dict[int, dict[int, tuple[float, np.ndarray]]] = {}

        with (sdir / f"{city}_ped.csv").open() as f:
            for r in csv.DictReader(f):
                ts_id = str(r["track_id"]).strip()
                pid = int(ts_id) if ts_id.isdigit() else (int(hashlib.md5(ts_id.encode()).hexdigest()[:7], 16) % 9000000 + 1)
                fr = int(r["frame_id"])
                ts_s = float(r["timestamp_ms"]) * 1e-3
                xy = np.array([float(r["x"]), float(r["y"])], dtype=np.float64)
                peds.setdefault(pid, {})[fr] = (ts_s, xy)
                snaps.setdefault(fr, {})[("Person", pid)] = xy

        with (sdir / f"{city}_veh.csv").open() as f:
            for r in csv.DictReader(f):
                vid_s = str(r["track_id"]).strip()
                vid = 20000000 + (int(vid_s) if vid_s.isdigit() else (int(hashlib.md5(vid_s.encode()).hexdigest()[:7], 16) % 9000000))
                fr = int(r["frame_id"])
                if fr not in snaps:
                    continue
                at = str(r.get("agent_type", "car")).strip().lower()
                kind = "Person" if at == "bicycle" else "Car"
                xy = np.array([float(r["x"]), float(r["y"])], dtype=np.float64)
                snaps[fr][(kind, vid)] = xy
                if at in ("car", "bus", "truck"):
                    large_vehs.setdefault(fr, []).append(xy)

        for pid, fmap in sorted(peds.items()):
            frs = sorted(fmap)
            runs: list[list[int]] = []
            for fr in frs:
                if not runs or fr != runs[-1][-1] + 1:
                    runs.append([fr])
                else:
                    runs[-1].append(fr)
            for run in runs:
                for s in range(0, len(run) - 34, 35):
                    blk = run[s : s + 35]
                    ts = np.array([fmap[fr][0] for fr in blk], dtype=np.float64)
                    dt4,fs30=fixed_sind_clock(ts)
                    hw = np.stack([fmap[fr][1] for fr in blk[:5]], axis=0)
                    yw = np.stack([fmap[fr][1] for fr in blk[5:]], axis=0)
                    ed, ic, nm = _pinns_window_edges([snaps[fr] for fr in blk[:5]], pid)
                    lv0 = large_vehs.get(blk[0], [])
                    near_occ_veh = any(float(np.linalg.norm(vxy - hw[0])) <= 5.0 for vxy in lv0)
                    h_list.append(hw); y_list.append(yw); dt_list.append(dt4); fs_list.append(fs30)
                    ed_list.append(ed); ic_list.append(ic); nm_list.append(nm)
                    city_list.append(city); clus_list.append(f"{city}_p{pid}")
                    new_entry_list.append(s == 0 and run[0] > 5)
                    veh_occ_adj_list.append(s == 0 and run[0] > 5 and near_occ_veh)

    hw_all = np.stack(h_list, axis=0)
    yw_all = np.stack(y_list, axis=0)
    dt_all = np.stack(dt_list, axis=0)
    fs_all = np.stack(fs_list, axis=0)
    ed_all, ic_all, nm_all = np.stack(ed_list, 0), np.stack(ic_list, 0), np.stack(nm_list, 0)
    h_rel = hw_all - hw_all[:, -1:, :]
    y_rel = yw_all - hw_all[:, -1:, :]
    h_saw, _, _ = apply_sawtooth_ols_prefilter(h_rel, dt_all, tau0, tau1)
    h_ccsr, dt_ccsr = causal_canonical_linear_resample(h_saw, dt_all, dt_canon=0.10)
    n = len(hw_all)
    gd = {
        "history": torch.from_numpy(h_ccsr).to(dev), "truth": torch.from_numpy(y_rel).to(dev),
        "bio_even": torch.zeros((n, 5, 11), dtype=torch.float32, device=dev),
        "pose_vec_world": torch.zeros((n, 5, 2, 2), dtype=torch.float64, device=dev),
        "signed_knee": torch.zeros((n, 5, 1), dtype=torch.float32, device=dev),
        "quality": torch.zeros((n, 4), dtype=torch.float32, device=dev),
        "m_pose": torch.zeros(n, dtype=torch.float32, device=dev),
        "bbox_h": torch.full((n, 5), 100.0, dtype=torch.float32, device=dev),
        "ank_conf": torch.zeros((n, 5), dtype=torch.float32, device=dev),
        "edges": torch.from_numpy(ed_all).to(dev), "is_car": torch.from_numpy(ic_all).to(dev),
        "nbr_mask": torch.from_numpy(nm_all).to(dev),
        "obs_dt": torch.from_numpy(dt_ccsr).to(dev), "fut_s": torch.from_numpy(fs_all).to(dev),
    }
    car_m = _car_ttc_masks(ed_all, ic_all, nm_all)["car_closing_ttc_le4s"]
    return {
        "n": n, "hist_world": hw_all, "fut_world": yw_all, "obs_dt": dt_all, "fut_s": fs_all,
        "cities": np.array(city_list), "clusters": np.array(clus_list), "gd": gd,
        "masks": {
            "all_disjoint": np.ones(n, dtype=bool),
            "midrecord_first_appearance": np.array(new_entry_list, dtype=bool),
            "midrecord_near_vehicle_emergence": np.array(veh_occ_adj_list, dtype=bool),
            "car_closing_ttc_le4s": car_m,
            "car_present_10m": _car_ttc_masks(ed_all, ic_all, nm_all)["car_present_10m"],
        },
    }


def _agg_blind_cohort(
    hist_w: np.ndarray,
    fut_w: np.ndarray,
    obs_dt: np.ndarray,
    fut_s: np.ndarray,
    pred_map_rel: dict[str, np.ndarray],
    primary_key: str,
    motion_key: str,
    masks: dict[str, np.ndarray],
    groups: np.ndarray,
    clusters: np.ndarray,
) -> dict[str, object]:
    """Score locked 3-way (Frozen Primary vs Last2_CV vs OLS5_CV) + internal controls across pre-registered slices."""
    p0 = hist_w[:, -1:, :]
    pred_world = {k: p0 + v for k, v in pred_map_rel.items()}
    prereg = {}
    for m_name, m_bool in masks.items():
        idx = np.flatnonzero(m_bool)
        if len(idx) == 0:
            prereg[m_name] = {"n_windows": 0}
            continue
        rep = evaluate_preregistered_blind_emergence(
            hist_xy=hist_w[idx],
            fut_gt_xy=fut_w[idx],
            pred_frozen_full_xy=pred_world[primary_key][idx],
            cluster_ids=clusters[idx],
            obs_dt=obs_dt[idx],
            fut_s=fut_s[idx],
            pred_frozen_motion_only_xy=pred_world[motion_key][idx],
        )["verified_emergence_all"]
        # Add any extra frozen variants (e.g. SAW / NoPose) and group-equal macro mean
        gs = groups[idx]
        ug = sorted(set(gs.tolist()))
        all_preds = {
            **{k: pred_world[k][idx] for k in pred_world},
            "Last2_CV": hist_w[idx, -1:, :] + ((hist_w[idx, -1] - hist_w[idx, -2]) / np.maximum(obs_dt[idx, -1:], 1e-6))[:, None, :] * fut_s[idx, :, None],
        }
        # Exact OLS5 from evaluate_preregistered_blind_emergence
        from src.models.preregistered_blind_emergence_eval import predict_ols5_cv_world

        all_preds["OLS5_CV"] = predict_ols5_cv_world(hist_w[idx], obs_dt[idx], fut_s[idx])
        v_med4 = np.median(np.diff(hist_w[idx], axis=1) / np.maximum(obs_dt[idx, :, None], 1e-6), axis=1)
        all_preds["Median4_CV"] = hist_w[idx, -1:, :] + v_med4[:, None, :] * fut_s[idx, :, None]
        by_grp_eq = {}
        by_group_detail = {g: {} for g in ug}
        for mk, pw in all_preds.items():
            err = np.linalg.norm(pw - fut_w[idx], axis=-1)
            af = np.column_stack((err.mean(axis=1), err[:, -1]))
            ge = np.mean([af[gs == g].mean(axis=0) for g in ug], axis=0)
            pe = af.mean(axis=0)
            by_grp_eq[mk] = {
                "window_pooled": {"ade_3s_m": round(float(pe[0]), 6), "fde_3s_m": round(float(pe[1]), 6)},
                "group_equal": {"ade_3s_m": round(float(ge[0]), 6), "fde_3s_m": round(float(ge[1]), 6)},
            }
            for g in ug:
                gm = af[gs == g].mean(axis=0)
                by_group_detail[g][mk] = {"n": int((gs == g).sum()), "ade_3s_m": round(float(gm[0]), 6), "fde_3s_m": round(float(gm[1]), 6)}
        rep["n_groups"] = len(ug)
        rep["group_counts"] = {g: int((gs == g).sum()) for g in ug}
        rep["all_variants_pooled_and_group_equal"] = by_grp_eq
        rep["per_group_breakdown"] = by_group_detail
        prereg[m_name] = rep
    return prereg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument(
        "--out-json",
        type=Path,
        default=Path("results/wave92_replay_past_only_ego.json"),
    )
    args = ap.parse_args()
    repo_dir = Path(__file__).resolve().parents[1]
    dev = torch.device("cpu")
    torch.set_num_threads(4)
    t_start = time.perf_counter()

    b_p = load_pinns_bundle_from_staged(args.inp_dir, repo_dir, dev)
    n_p = len(b_p["hist"])
    all_tr = np.arange(n_p, dtype=int)
    gd_p = b_p["gd"]
    sc_p = compute_split_anatomical_covisibility(
        b_p["kpts"], b_p["bbox"], gd_p["bio_even"], gd_p["pose_vec_world"], gd_p["signed_knee"], gd_p["quality"]
    )
    rcfg = calibrate_source_rimm_params(gd_p["history"], gd_p["obs_dt"], gd_p["fut_s"], gd_p["truth"], b_p["grp"])
    ip_cfg = calibrate_source_zigzag_anchor(gd_p["history"], gd_p["obs_dt"], gd_p["fut_s"], gd_p["truth"], b_p["grp"])
    tau0, tau1 = calibrate_sawtooth_thresholds_source_only(
        b_p["hist"] - b_p["hist"][:, -1:, :], np.full((n_p, 4), 0.10), gd_p["fut_s"].numpy(), b_p["truth"] - b_p["hist"][:, -1:, :]
    )

    kitti = build_kitti_karlsruhe_blind_bundle(args.inp_dir, dev)
    sind = build_sind_4city_blind_bundle(args.inp_dir, tau0, tau1, dev)
    print(f"[Wave92 replay] Karlsruhe n={kitti['n']} (screened={int(kitti['masks']['entry_or_occlusion_screen'].sum())}), SinD n={sind['n']}", flush=True)

    hk_saw, _, _ = apply_sawtooth_ols_prefilter(kitti["h_rel"], np.full((kitti["n"], 4), 0.10), tau0, tau1)
    gd_k_saw = {**kitti["gd"], "history": torch.from_numpy(hk_saw).to(dev)}
    gd_k_mot = {**kitti["gd"], "nbr_mask": torch.zeros_like(kitti["gd"]["nbr_mask"]), "m_pose": torch.zeros_like(kitti["gd"]["m_pose"])}
    gd_k_saw_mot = {**gd_k_mot, "history": torch.from_numpy(hk_saw).to(dev)}
    gd_s_mot = {**sind["gd"], "nbr_mask": torch.zeros_like(sind["gd"]["nbr_mask"])}
    gd_p_mot = {**gd_p, "nbr_mask": torch.zeros_like(gd_p["nbr_mask"]), "m_pose": torch.zeros_like(gd_p["m_pose"])}

    ns = len(ALL_SEEDS_20)
    k_arms = (
        "Frozen_Complete_Primary", "Frozen_Complete_SAW_Primary",
        "Frozen_IP_Complete", "Frozen_IP_SAW_Complete",
        "Frozen_AllNeighbors_NoPose", "Frozen_SAW_AllNeighbors_NoPose",
        "Frozen_MotionOnly", "Frozen_SAW_MotionOnly", "Frozen_IP_MotionOnly", "Frozen_IP_SAW_MotionOnly",
    )
    s_arms = ("Frozen_SAW_AllNeighbors", "Frozen_SAW_MotionOnly", "Frozen_IP_SAW_AllNeighbors", "Frozen_IP_SAW_MotionOnly")
    pk_acc = {k: np.zeros((ns, kitti["n"], 30, 2), dtype=np.float64) for k in k_arms}
    ps_acc = {k: np.zeros((ns, sind["n"], 30, 2), dtype=np.float64) for k in s_arms}
    ix_k = torch.arange(kitti["n"], device=dev)
    ix_s = torch.arange(sind["n"], device=dev)
    max_o2_dev_m = 0.0

    for si, sd in enumerate(ALL_SEEDS_20):
        m_full = _fit_matched_rimm_variant(sd, True, True, True, rcfg, b_p["grp"], gd_p, sc_p, b_p["jac"], all_tr, 128, 30, 1.8e-3, dev)
        m_ip_full = fit_ip_rimm_scpa_swa_fold(sd, True, True, True, ip_cfg, b_p["grp"], gd_p, sc_p, b_p["jac"], all_tr, 128, 30, 1.8e-3, dev)
        m_nbr = _fit_matched_rimm_variant(sd, False, True, False, rcfg, b_p["grp"], gd_p, None, None, all_tr, 128, 30, 1.8e-3, dev)
        m_ip_nbr = fit_ip_rimm_scpa_swa_fold(sd, False, False, True, ip_cfg, b_p["grp"], gd_p, None, None, all_tr, 128, 30, 1.8e-3, dev)
        m_mot = _fit_matched_rimm_variant(sd, False, False, False, rcfg, b_p["grp"], gd_p_mot, None, None, all_tr, 128, 30, 1.8e-3, dev)
        m_ip_mot = fit_ip_rimm_scpa_swa_fold(sd, False, False, True, ip_cfg, b_p["grp"], gd_p_mot, None, None, all_tr, 128, 30, 1.8e-3, dev)

        with torch.inference_mode():
            pk_acc["Frozen_Complete_Primary"][si] = _fwd_rimm(m_full, kitti["gd"], kitti["sc"], kitti["jac"], ix_k)["paths"][:, 0].numpy()
            pk_acc["Frozen_Complete_SAW_Primary"][si] = _fwd_rimm(m_full, gd_k_saw, kitti["sc"], kitti["jac"], ix_k)["paths"][:, 0].numpy()
            pk_acc["Frozen_IP_Complete"][si] = _fwd_rimm(m_ip_full, kitti["gd"], kitti["sc"], kitti["jac"], ix_k)["paths"][:, 0].numpy()
            pk_acc["Frozen_IP_SAW_Complete"][si] = _fwd_rimm(m_ip_full, gd_k_saw, kitti["sc"], kitti["jac"], ix_k)["paths"][:, 0].numpy()
            pk_acc["Frozen_AllNeighbors_NoPose"][si] = _fwd_rimm(m_nbr, kitti["gd"], None, None, ix_k)["paths"][:, 0].numpy()
            pk_acc["Frozen_SAW_AllNeighbors_NoPose"][si] = _fwd_rimm(m_nbr, gd_k_saw, None, None, ix_k)["paths"][:, 0].numpy()
            pk_acc["Frozen_MotionOnly"][si] = _fwd_rimm(m_mot, gd_k_mot, None, None, ix_k)["paths"][:, 0].numpy()
            pk_acc["Frozen_SAW_MotionOnly"][si] = _fwd_rimm(m_mot, gd_k_saw_mot, None, None, ix_k)["paths"][:, 0].numpy()
            pk_acc["Frozen_IP_MotionOnly"][si] = _fwd_rimm(m_ip_mot, gd_k_mot, None, None, ix_k)["paths"][:, 0].numpy()
            pk_acc["Frozen_IP_SAW_MotionOnly"][si] = _fwd_rimm(m_ip_mot, gd_k_saw_mot, None, None, ix_k)["paths"][:, 0].numpy()

            ps_acc["Frozen_SAW_AllNeighbors"][si] = _fwd_rimm(m_nbr, sind["gd"], None, None, ix_s)["paths"][:, 0].numpy()
            ps_acc["Frozen_SAW_MotionOnly"][si] = _fwd_rimm(m_mot, gd_s_mot, None, None, ix_s)["paths"][:, 0].numpy()
            ps_acc["Frozen_IP_SAW_AllNeighbors"][si] = _fwd_rimm(m_ip_nbr, sind["gd"], None, None, ix_s)["paths"][:, 0].numpy()
            ps_acc["Frozen_IP_SAW_MotionOnly"][si] = _fwd_rimm(m_ip_mot, gd_s_mot, None, None, ix_s)["paths"][:, 0].numpy()

            if si == 0:
                ref_p = pk_acc["Frozen_Complete_Primary"][0]
                for gmat in O2_TRANSFORMS.values():
                    sgn = 1.0 if float(np.linalg.det(gmat)) >= 0.0 else -1.0
                    gt_t = torch.tensor(gmat, dtype=torch.float64, device=dev)
                    gd_g = dict(kitti["gd"])
                    gd_g["history"] = kitti["gd"]["history"] @ gt_t.T
                    gd_g["pose_vec_world"] = kitti["gd"]["pose_vec_world"] @ gt_t.T
                    gd_g["signed_knee"] = kitti["gd"]["signed_knee"] * float(sgn)
                    ed_g = kitti["gd"]["edges"].clone()
                    ed_g[:, :, 0:2] = ed_g[:, :, 0:2] @ gt_t.float().T
                    ed_g[:, :, 2:4] = ed_g[:, :, 2:4] @ gt_t.float().T
                    gd_g["edges"] = ed_g
                    sc_g = {**kitti["sc"], "d_knee": kitti["sc"]["d_knee"] * float(sgn), "d_fc": kitti["sc"]["d_fc"] @ gt_t.T, "d_fl": kitti["sc"]["d_fl"] @ gt_t.T}
                    jac_g = kitti["jac"] @ gt_t.float().T
                    pr_g = _fwd_rimm(m_full, gd_g, sc_g, jac_g, ix_k)["paths"][:, 0].numpy()
                    max_o2_dev_m = max(max_o2_dev_m, float(np.max(np.abs(pr_g - (ref_p @ gmat.T)))))
        if (si + 1) % 5 == 0:
            print(f"[Wave92 20-Seed Frozen] {si+1}/{ns} seeds done ({time.perf_counter()-t_start:.1f}s)", flush=True)

    k_mean = {k: v.mean(axis=0) for k, v in pk_acc.items()}
    s_mean = {k: v.mean(axis=0) for k, v in ps_acc.items()}
    dt_k = np.full((kitti["n"], 4), 0.10, dtype=np.float64)
    fs_k = np.repeat((np.arange(1, 31, dtype=np.float64) * 0.10)[None, :], kitti["n"], axis=0)

    doc = {
        "wave": "wave92_replay_past_only_ego",
        "amendment": "Post-audit replay. Ego inclusion uses five observed poses. Not a new blind test.",
        "aggregation": "Twenty-seed trajectory ensemble before scoring. Direct slot 0, including for IP. No IP medoid fusion.",
        "forecast_queries": "Fixed 10Hz for three seconds. Irregular SinD timestamps reject the replay.",
        "preregistration_sha256": preregistration_digest_sha256(),
        "zero_target_retraining": True,
        "zero_target_hyperparameter_tuning": True,
        "source_training_dataset": "PINNS_1482_4sites_only",
        "n_seeds": ns,
        "seeds": list(ALL_SEEDS_20),
        "source_calibrated_saw_thresholds_mps": [round(float(tau0), 6), round(float(tau1), 6)],
        "karlsruhe_kitti_10hz_real_camera_pose_and_world_blind_test": {
            "total_enrolled_windows": int(kitti["n"]),
            "max_homography_footpoint_reprojection_err_m": round(float(kitti["max_homography_reproj_err_m"]), 9),
            "max_5transform_full_o2_equivariance_err_m": float(max_o2_dev_m),
            "rtmpose_pose_available_rate": round(float((kitti["gd"]["m_pose"].numpy() > 0.5).mean()), 4),
            "mean_valid_joint_ratio_q1": round(float(kitti["q_np"][:, 0].mean()), 4),
            "mean_bbox_height_t0_px": round(float(kitti["bb_np"][:, -1, 3].mean()), 2),
            "slices_primary_raw_5frame": _agg_blind_cohort(
                kitti["hist_world"], kitti["fut_world"], dt_k, fs_k, k_mean,
                "Frozen_Complete_Primary", "Frozen_MotionOnly", kitti["masks"], kitti["seqs"], kitti["clusters"]
            ),
            "slices_primary_saw_prefiltered": _agg_blind_cohort(
                kitti["hist_world"], kitti["fut_world"], dt_k, fs_k, k_mean,
                "Frozen_Complete_SAW_Primary", "Frozen_SAW_MotionOnly", kitti["masks"], kitti["seqs"], kitti["clusters"]
            ),
            "slices_ip_rimm_raw_5frame": _agg_blind_cohort(
                kitti["hist_world"], kitti["fut_world"], dt_k, fs_k, k_mean,
                "Frozen_IP_Complete", "Frozen_IP_MotionOnly", kitti["masks"], kitti["seqs"], kitti["clusters"]
            ),
            "slices_ip_rimm_saw_prefiltered": _agg_blind_cohort(
                kitti["hist_world"], kitti["fut_world"], dt_k, fs_k, k_mean,
                "Frozen_IP_SAW_Complete", "Frozen_IP_SAW_MotionOnly", kitti["masks"], kitti["seqs"], kitti["clusters"]
            ),
        },
        "sind_4city_chinese_signalized_intersections_10hz_blind_test": {
            "cities": ["Tianjin", "Chongqing", "Changchun", "Xian"],
            "total_disjoint_windows": int(sind["n"]),
            "slices_saw_ccsr_frozen": _agg_blind_cohort(
                sind["hist_world"], sind["fut_world"], sind["obs_dt"], sind["fut_s"], s_mean,
                "Frozen_SAW_AllNeighbors", "Frozen_SAW_MotionOnly", sind["masks"], sind["cities"], sind["clusters"]
            ),
            "slices_ip_rimm_saw_ccsr_frozen": _agg_blind_cohort(
                sind["hist_world"], sind["fut_world"], sind["obs_dt"], sind["fut_s"], s_mean,
                "Frozen_IP_SAW_AllNeighbors", "Frozen_IP_SAW_MotionOnly", sind["masks"], sind["cities"], sind["clusters"]
            ),
        },
        "elapsed_sec": round(time.perf_counter() - t_start, 2),
    }
    raw_txt = json.dumps(doc, indent=2, allow_nan=False) + "\n"
    assert "pedestrian:" not in raw_txt
    raw = raw_txt.encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()[:16]}...) in {doc['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
