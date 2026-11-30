"""Wave 36B: Pre-registered one-shot blind holdout on YorkU PIE official test split (set03, 19 HD videos).

100% of models, camera visibility gate, and Neyman-Pearson alarm thresholds are trained and
calibrated strictly on JAAD 2.0 (train/val) over the 5 locked seeds (42, 1024, 2025, 3407, 4096),
then evaluated ONCE zero-shot blind on PIE set03 against M0_KinOnly, SameArch_NoPose, and PedGT (IV 2025).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

try:
    import cv2
except ImportError:
    cv2 = None

from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci
from scripts.run_wave23_jaad_autopose_and_isofpr_leadtime import (
    JAAD_ZIP_URL,
    SEEDS,
    TAUS_10HZ,
    VEH_ACT_MAP,
    _fetch_url_bytes,
    _jaad_post_onset_err,
    _kpts5_to_autopose,
    _load_rtmpose_extractor,
    extract_jaad_rtmpose_keypoints,
)
from scripts.run_wave25_jaad_reappearance_per_event_audit import exact_mcnemar_two_sided_p
from scripts.run_wave27_jaad_cusum_and_ray_traj import (
    JAADIntra5FSPRTPrecursorNet,
    apply_symmetric_visibility_gate,
    fit_and_predict_wave27_sprt_arms,
)
from scripts.run_wave28_jaad_scale_ray_neural_5seed import JAADScaleRaySplitTrajectoryNet
from src.models.apa_precursor_leadtime import calibrate_matched_fpr_thresholds
from src.models.jaad_full17_reappear_models import kpts5_to_full17_split_autopose
from src.models.jaad_occ_aware_alarms import (
    fit_train_camera_unoccluded_classifier,
    kpts5_to_occ_aware_full17_autopose,
    predict_camera_unoccluded_mask,
)
from src.models.pedgt_baseline import (
    PedGTGraphTransformerNet,
    PedGTTrajectoryNet,
    build_pedgt_joint_and_box_Sequence,
)
from src.models.ray_kalman_and_cusum import anisotropic_ray_kalman_filter, calibrate_ray_kalman_params

PIE_REPO_URL = "https://codeload.github.com/aras62/PIE/zip/refs/heads/master"
PIE_SET03_BASE_URL = "https://data.nvision2.eecs.yorku.ca/PIE_dataset/PIE_clips/set03"
PIE_SET03_VIDS: tuple[str, ...] = tuple(f"video_{i:04d}" for i in range(1, 20))


def _pie_obd_to_veh_map(obd_xml_bytes: bytes) -> dict[int, float]:
    """Strictly causal ego-vehicle action proxy using only historical [fid - 15, fid] speed (zero >fid access)."""
    root = ET.fromstring(obd_xml_bytes)
    spd: dict[int, float] = {}
    for vf in root.findall("./frame"):
        fid = int(vf.attrib["id"])
        s = float(vf.attrib.get("OBD_speed", vf.attrib.get("GPS_speed", "0.0")))
        spd[fid] = s
    out: dict[int, float] = {}
    for fid, s in spd.items():
        dv_hist = s - spd.get(max(0, fid - 15), s)
        if s < 1.0:
            out[fid] = 0.0
        elif dv_hist < -0.9:
            out[fid] = 0.25
        elif dv_hist > 0.9:
            out[fid] = 1.0
        elif s < 25.0:
            out[fid] = 0.50
        else:
            out[fid] = 0.85
    return out


def _download_stream_with_retry(url: str, dst: Path) -> None:
    for att in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ShortPose-Wave36-Blind/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, dst.open("wb") as fout:
                shutil.copyfileobj(resp, fout, length=4 * 1024 * 1024)
            if dst.stat().st_size < 1_000_000:
                raise OSError(f"Truncated download for {url}: {dst.stat().st_size}")
            return
        except Exception:
            dst.unlink(missing_ok=True)
            if att == 4:
                raise
            time.sleep(2.0 * (att + 1))


def extract_pie_set03_rtmpose_keypoints(
    vid_frame_boxes: dict[str, dict[int, list[tuple[str, tuple[float, float, float, float]]]]],
    scratch_dir: Path,
) -> dict[tuple[str, str, int], np.ndarray]:
    cache_npz = scratch_dir / "pie_set03_rtmpose_cache.npz"
    if cache_npz.is_file():
        with np.load(cache_npz, allow_pickle=False) as cz:
            keys = json.loads(str(cz["keys_json"]))
            arr = cz["kpts"]
            return {(v, p, int(f)): arr[i] for i, (v, p, f) in enumerate(keys)}

    assert cv2 is not None, "OpenCV required for PIE video decoding"
    ext = _load_rtmpose_extractor(scratch_dir)
    kpt_map: dict[tuple[str, str, int], np.ndarray] = {}
    crops_b, cnts_b, scls_b, meta_b = [], [], [], []

    def _flush() -> None:
        if not crops_b:
            return
        uvc = ext.infer_warped_crops(np.concatenate(crops_b, 0), np.concatenate(cnts_b, 0), np.concatenate(scls_b, 0))
        for mk, kp in zip(meta_b, uvc):
            kpt_map[mk] = kp.astype(np.float32)
        crops_b.clear(); cnts_b.clear(); scls_b.clear(); meta_b.clear()

    vids = sorted(vid_frame_boxes)
    for vi, vid in enumerate(vids, 1):
        f_dict = vid_frame_boxes[vid]
        want_f = sorted(f_dict)
        if not want_f:
            continue
        mp4_tmp = scratch_dir / f"tmp_pie_{vid}.mp4"
        t_v = time.perf_counter()
        _download_stream_with_retry(f"{PIE_SET03_BASE_URL}/{vid}.mp4", mp4_tmp)
        cap = cv2.VideoCapture(str(mp4_tmp))
        ptr, f_idx = 0, 0
        while ptr < len(want_f):
            ok = cap.grab()
            if not ok:
                break
            if f_idx == want_f[ptr]:
                ok_r, bgr = cap.retrieve()
                if not ok_r or bgr is None:
                    break
                items = f_dict[f_idx]
                b_arr = np.array([bx for _, bx in items], dtype=np.float32)
                cr, ct, sc = ext.warp_crops(bgr, b_arr)
                crops_b.append(cr); cnts_b.append(ct); scls_b.append(sc)
                meta_b.extend((vid, pid, f_idx) for pid, _ in items)
                ptr += 1
                if sum(len(x) for x in crops_b) >= 512:
                    _flush()
            f_idx += 1
        cap.release()
        mp4_tmp.unlink(missing_ok=True)
        _flush()
        print(f"[PIE set03 RTMPose] {vi}/{len(vids)} {vid} ({len(want_f)} frames, total={len(kpt_map)}) in {time.perf_counter()-t_v:.1f}s", flush=True)

    keys_list = sorted(kpt_map)
    if keys_list:
        np.savez_compressed(cache_npz, keys_json=json.dumps(keys_list), kpts=np.stack([kpt_map[k] for k in keys_list], 0))
    return kpt_map


def _collect_specs_from_tracks(parsed_tracks: list[tuple], traj_stride: int, max_neg_per_track: int) -> tuple[list, list, dict]:
    traj_specs, slide_specs = [], []
    vid_frame_boxes: dict[str, dict[int, dict[str, tuple[float, float, float, float]]]] = {}
    ev_counter = 0

    def _reg(vid: str, trk_k: str, boxes: dict[int, dict], h_r: list[int]) -> None:
        vd = vid_frame_boxes.setdefault(vid, {})
        for rf in h_r:
            b = boxes[rf]
            vd.setdefault(rf, {})[trk_k] = (b["fcx"], b["cy"], b["w"], b["h"])

    for vid, sp, trk_k, pid_t, boxes, veh_map in parsed_tracks:
        frs = sorted(boxes)
        f_min = frs[0]
        if len(boxes) >= 75:
            starts = list(range(f_min, frs[-1] - 72, traj_stride))
            for k_i in range(4, len(frs) - 70):
                fn_c = frs[k_i]
                if boxes[fn_c]["occ"] == "none" and any(boxes.get(fn_c - d, {}).get("occ") in ("full", "part") for d in (3, 6, 9, 12)):
                    if all(abs(fn_c - 12 - ss) >= 75 for ss in starts) and fn_c - 12 >= f_min:
                        starts.append(fn_c - 12)
            for s_raw in sorted(starts):
                req = [s_raw + 3 * k for k in range(25)]
                if all(r_f in boxes for r_f in req):
                    _reg(vid, trk_k, boxes, req[:5])
                    traj_specs.append((vid, sp, trk_k, pid_t, boxes, veh_map, f_min, s_raw, req))

        evs: list[tuple[int, int]] = []
        for k in range(15, len(frs) - 15):
            fc = frs[k]
            pr, po = [fc - 3 * d for d in range(1, 6)], [fc + 3 * d for d in range(0, 4)]
            if not all(rf in boxes for rf in pr + po):
                continue
            if all(boxes[rf]["walk"] == 0 for rf in pr) and all(boxes[rf]["walk"] == 1 for rf in po) and not any(c == 0 and abs(fc - fo) < 45 for fo, c in evs):
                evs.append((fc, 0))
            if all(boxes[rf]["walk"] == 1 for rf in pr) and all(boxes[rf]["walk"] == 0 for rf in po) and not any(c == 1 and abs(fc - fo) < 45 for fo, c in evs):
                evs.append((fc, 1))
            if all(boxes[rf]["cross"] == 0 for rf in pr) and all(boxes[rf]["cross"] == 1 for rf in po) and not any(c == 2 and abs(fc - fo) < 45 for fo, c in evs):
                evs.append((fc, 2))
        for f_on, c_id in evs:
            eid = ev_counter; ev_counter += 1
            for st in TAUS_10HZ:
                t0_r = f_on + 3 * st
                hr = [t0_r - 3 * (4 - j) for j in range(5)]
                if all(rf in boxes for rf in hr):
                    _reg(vid, trk_k, boxes, hr)
                    slide_specs.append((vid, sp, trk_k, pid_t, boxes, veh_map, t0_r, hr, c_id, 0.1 * st, eid, False, f_on))
        if not evs:
            neg_added = 0
            for f_neg in frs[18:-24:max(45, traj_stride)]:
                wv = {boxes[rf]["walk"] for rf in frs if abs(rf - f_neg) <= 54}
                cv_s = {boxes[rf]["cross"] for rf in frs if abs(rf - f_neg) <= 54}
                hr = [f_neg - 3 * (4 - j) for j in range(5)]
                if len(wv) == 1 and len(cv_s) == 1 and all(rf in boxes for rf in hr):
                    _reg(vid, trk_k, boxes, hr)
                    eid = ev_counter; ev_counter += 1
                    slide_specs.append((vid, sp, trk_k, pid_t, boxes, veh_map, f_neg, hr, -1, 0.0, eid, True, f_neg))
                    neg_added += 1
                    if neg_added >= max_neg_per_track:
                        break
    vfb_list = {v: {f: list(d.items()) for f, d in fd.items()} for v, fd in vid_frame_boxes.items()}
    return traj_specs, slide_specs, vfb_list


def _materialize_dashcam_tensors(traj_specs: list, slide_specs: list, kpt_map: dict) -> tuple[dict, dict]:
    z17 = np.zeros((17, 3), dtype=np.float32)
    hist_l, fut_l, ap20_l, aq4_l, pj_t_l, pb_t_l, veh_t_l = ([] for _ in range(7))
    ya_l, va_l, on_l, vid_t_l, sp_t_l, m_st_l, m_ld_l, m_lat_l = ([] for _ in range(8))

    for vid, sp, trk_k, pid_t, boxes, veh_map, f_min, s_raw, req in traj_specs:
        h_r, f_r = req[:5], req[5:]
        h_ref = max(float(np.median([boxes[rf]["h"] for rf in h_r])), 25.0)
        pts = np.array([[(boxes[rf]["fcx"] - boxes[h_r[-1]]["fcx"]) / h_ref, (boxes[rf]["fby"] - boxes[h_r[-1]]["fby"]) / h_ref] for rf in req], dtype=np.float64)
        w_h = [boxes[rf]["walk"] for rf in h_r]
        w_f = np.array([boxes[rf]["walk"] for rf in f_r], dtype=int)
        c_f = np.array([boxes[rf]["cross"] > 0.5 for rf in f_r], dtype=bool)
        is_st, is_wk = sum(w_h[-3:]) <= 1, sum(w_h[-3:]) >= 2
        t_st = next((i for i in range(len(w_f) - 2) if is_st and w_f[i : i + 3].all()), -1)
        t_sp = next((i for i in range(len(w_f) - 2) if is_wk and (1 - w_f[i : i + 3]).all()), -1)
        t_cr = next((i for i in range(len(c_f) - 2) if (boxes[h_r[-1]]["cross"] < 0.5) and c_f[i : i + 3].all()), -1)
        k5 = np.stack([kpt_map.get((vid, trk_k, rf), z17) for rf in h_r], axis=0)
        bx5 = np.array([[boxes[rf]["fcx"], boxes[rf]["fby"], boxes[rf]["w"], boxes[rf]["h"]] for rf in h_r], dtype=np.float32)
        p20, q4 = kpts5_to_full17_split_autopose(k5, h_ref)
        pj, pb = build_pedgt_joint_and_box_Sequence(k5, bx5)
        v5 = np.array([
            [veh_map.get(rf, 0.5), (boxes[rf]["h"] - boxes[h_r[max(0, ti - 1)]]["h"]) / h_ref * 10.0, float(boxes[rf]["h"] >= 60.0)]
            for ti, rf in enumerate(h_r)
        ], dtype=np.float32)
        occ_5 = [boxes[rf]["occ"] for rf in h_r]
        st5 = any(oc in ("full", "part") for oc in occ_5[:4]) and (occ_5[4] == "none")
        disp_bh = float(np.linalg.norm(np.diff(pts[:5], axis=0), axis=-1).sum())
        v_obs = (pts[4] - pts[3]) / 0.1
        lat_dev = float(np.max(np.abs((pts[5:] - v_obs[None, :] * (np.arange(1, 21)[:, None] * 0.1))[:, 0])))
        is_turn_man = (disp_bh >= 0.12) and (lat_dev >= 0.35)
        hist_l.append(pts[:5]); fut_l.append(pts[5:]); ap20_l.append(p20); aq4_l.append(q4)
        pj_t_l.append(pj); pb_t_l.append(pb); veh_t_l.append(v5); vid_t_l.append(vid); sp_t_l.append(sp)
        ya_l.append([t_st >= 0, t_sp >= 0, t_cr >= 0, (t_st < 0 and t_sp < 0)])
        va_l.append([is_st, is_wk, boxes[h_r[-1]]["cross"] < 0.5, True])
        on_l.append([t_st, t_sp, t_cr, -1])
        m_st_l.append(st5); m_ld_l.append(st5 and (disp_bh < 0.25)); m_lat_l.append(is_turn_man)

    sk_l, sp20_l, sq4_l, sp24_l, sq6_l, sc8_l, pj_s_l, pb_s_l, sv_l = ([] for _ in range(9))
    sy_l, stau_l, seid_l, secls_l, sneg_l, sdeocc_l, svid_l, spid_l, st0_l, sfon_l, sfreap_l, socc_l, ssp_l = ([] for _ in range(13))
    for vid, sp, trk_k, pid_t, boxes, veh_map, t0_r, hr, c_id, tau_v, eid, is_neg, f_on in slide_specs:
        href = max(float(np.median([boxes[rf]["h"] for rf in hr])), 25.0)
        xy = np.array([[(boxes[rf]["fcx"] - boxes[t0_r]["fcx"]) / href, (boxes[rf]["fby"] - boxes[t0_r]["fby"]) / href] for rf in hr], dtype=np.float32)
        vel = np.vstack((np.zeros((1, 2), dtype=np.float32), (xy[1:] - xy[:-1]) / 0.1))
        kin5 = np.concatenate((xy, vel, np.linalg.norm(vel, axis=-1, keepdims=True)), axis=-1)
        k5 = np.stack([kpt_map.get((vid, trk_k, rf), z17) for rf in hr], axis=0)
        bx5 = np.array([[boxes[rf]["fcx"], boxes[rf]["fby"], boxes[rf]["w"], boxes[rf]["h"]] for rf in hr], dtype=np.float32)
        p20, q4 = kpts5_to_full17_split_autopose(k5, href)
        p24, q6, c8 = kpts5_to_occ_aware_full17_autopose(k5, bx5, href)
        pj, pb = build_pedgt_joint_and_box_Sequence(k5, bx5)
        vs = np.array([veh_map.get(rf, 0.5) for rf in hr], dtype=np.float32)
        vh3 = np.array([vs[-1], vs[-1] - vs[0], float(vs.mean())], dtype=np.float32)
        yv = np.zeros(3, dtype=np.float32)
        if not is_neg:
            yv[c_id] = 1.0
        occ_hist = [fd for fd in range(f_on - 45, f_on) if boxes.get(fd, {}).get("occ") in ("full", "part")]
        was_s = any(boxes.get(f_on - 3 * d, {}).get("occ") in ("full", "part") for d in range(2, 16)) and (boxes.get(f_on, {}).get("occ") == "none")
        f_last_occ = max(occ_hist) if occ_hist else -1
        f_reap = next((fd for fd in sorted(boxes) if fd > f_last_occ and boxes[fd]["occ"] == "none"), f_on) if f_last_occ >= 0 else -1
        sk_l.append(kin5); sp20_l.append(p20); sq4_l.append(q4); sp24_l.append(p24); sq6_l.append(q6); sc8_l.append(c8)
        pj_s_l.append(pj); pb_s_l.append(pb); sv_l.append(vh3); sy_l.append(yv); stau_l.append(tau_v)
        seid_l.append(eid); secls_l.append(c_id); sneg_l.append(is_neg); sdeocc_l.append(was_s)
        svid_l.append(vid); spid_l.append(pid_t); st0_l.append(t0_r); sfon_l.append(f_on); sfreap_l.append(f_reap)
        socc_l.append(boxes[t0_r]["occ"]); ssp_l.append(sp)

    traj_d = {
        "hist": np.asarray(hist_l, dtype=np.float64), "truth": np.asarray(fut_l, dtype=np.float64),
        "auto_pose20": np.asarray(ap20_l, dtype=np.float32), "auto_q4": np.asarray(aq4_l, dtype=np.float32),
        "pedgt_j": np.asarray(pj_t_l, dtype=np.float32), "pedgt_b": np.asarray(pb_t_l, dtype=np.float32),
        "veh5": np.asarray(veh_t_l, dtype=np.float32), "y_act": np.asarray(ya_l, dtype=bool),
        "v_act": np.asarray(va_l, dtype=bool), "onset": np.asarray(on_l, dtype=np.int64),
        "vid": np.asarray(vid_t_l), "split": np.asarray(sp_t_l),
        "strict_5f_deocc": np.asarray(m_st_l, dtype=bool),
        "strict_deocc_lowdisp_lt0p25_bh": np.asarray(m_ld_l, dtype=bool),
        "turn_lateral_maneuvers": np.asarray(m_lat_l, dtype=bool),
    }
    slide_d = {
        "kin": np.asarray(sk_l, dtype=np.float32), "auto_pose20": np.asarray(sp20_l, dtype=np.float32),
        "auto_q4": np.asarray(sq4_l, dtype=np.float32), "auto_pose24": np.asarray(sp24_l, dtype=np.float32),
        "auto_q6": np.asarray(sq6_l, dtype=np.float32), "cam_occ8": np.asarray(sc8_l, dtype=np.float32),
        "pedgt_j": np.asarray(pj_s_l, dtype=np.float32), "pedgt_b": np.asarray(pb_s_l, dtype=np.float32),
        "veh": np.asarray(sv_l, dtype=np.float32), "y": np.asarray(sy_l, dtype=np.float32),
        "tau_s": np.asarray(stau_l, dtype=np.float64), "event_id": np.asarray(seid_l, dtype=np.int64),
        "event_cls": np.asarray(secls_l, dtype=np.int64), "is_neg": np.asarray(sneg_l, dtype=bool),
        "is_deocc_strict_recovered": np.asarray(sdeocc_l, dtype=bool), "vid": np.asarray(svid_l),
        "pid": np.asarray(spid_l), "t0_30hz": np.asarray(st0_l, dtype=np.int64),
        "f_onset_30hz": np.asarray(sfon_l, dtype=np.int64), "f_reappear_30hz": np.asarray(sfreap_l, dtype=np.int64),
        "occ_at_t0": np.asarray(socc_l), "split": np.asarray(ssp_l),
    }
    return traj_d, slide_d


def load_jaad_source_and_pie_blind(scratch_dir: Path) -> tuple[dict, dict]:
    jaad_blob = _fetch_url_bytes(JAAD_ZIP_URL, scratch_dir / "jaad2.zip")
    j_splits: dict[str, str] = {}
    j_tracks = []
    with zipfile.ZipFile(io.BytesIO(jaad_blob)) as zf:
        pfx = "JAAD-JAAD_2.0/"
        for sp in ("train", "val", "test"):
            for vid in zf.read(f"{pfx}split_ids/default/{sp}.txt").decode("utf-8").splitlines():
                if vid.strip():
                    j_splits[vid.strip()] = sp
        for af in sorted(n for n in zf.namelist() if n.startswith(f"{pfx}annotations/video_") and n.endswith(".xml")):
            vid = Path(af).stem
            sp = j_splits.get(vid, "train")
            if sp == "test":
                continue  # JAAD test not needed; PIE set03 is the blind test split!
            root = ET.fromstring(zf.read(af))
            veh_name = f"{pfx}annotations_vehicle/{vid}_vehicle.xml"
            veh_map = {}
            if veh_name in zf.namelist():
                for vf in ET.fromstring(zf.read(veh_name)).findall(".//frame"):
                    veh_map[int(vf.attrib["id"])] = VEH_ACT_MAP.get(vf.attrib.get("action", "moving_slow"), 0.5)
            for tr_i, tr in enumerate(root.findall(".//track")):
                if tr.attrib.get("label") != "pedestrian":
                    continue
                boxes: dict[int, dict] = {}
                pid_t = ""
                for bx in tr.findall("box"):
                    if bx.attrib.get("outside", "0") == "1":
                        continue
                    fr = int(bx.attrib["frame"])
                    at = {a.attrib.get("name", ""): (a.text or "").strip() for a in bx.findall("attribute")}
                    pid_t = at.get("id", pid_t)
                    xtl, ytl, xbr, ybr = float(bx.attrib["xtl"]), float(bx.attrib["ytl"]), float(bx.attrib["xbr"]), float(bx.attrib["ybr"])
                    w, h = max(xbr - xtl, 4.0), max(ybr - ytl, 12.0)
                    boxes[fr] = {
                        "fcx": 0.5 * (xtl + xbr), "cy": 0.5 * (ytl + ybr), "fby": ybr, "w": w, "h": h,
                        "occ": at.get("occlusion", "none"), "walk": 1 if at.get("action", "standing") == "walking" else 0,
                        "cross": 1.0 if at.get("cross", "") == "crossing" else 0.0,
                    }
                if len(boxes) >= 48:
                    j_tracks.append((vid, sp, f"{tr_i}:{pid_t}", pid_t, boxes, veh_map))

    pie_blob = _fetch_url_bytes(PIE_REPO_URL, scratch_dir / "pie_repo.zip")
    p_tracks = []
    with zipfile.ZipFile(io.BytesIO(pie_blob)) as pzf:
        ann_zf = zipfile.ZipFile(io.BytesIO(pzf.read("PIE-master/annotations/annotations.zip")))
        veh_zf = zipfile.ZipFile(io.BytesIO(pzf.read("PIE-master/annotations/annotations_vehicle.zip")))
        for vid in PIE_SET03_VIDS:
            ann_mem = f"annotations/set03/{vid}_annt.xml"
            obd_mem = f"annotations_vehicle/set03/{vid}_obd.xml"
            if ann_mem not in ann_zf.namelist():
                continue
            veh_map = _pie_obd_to_veh_map(veh_zf.read(obd_mem)) if obd_mem in veh_zf.namelist() else {}
            root = ET.fromstring(ann_zf.read(ann_mem))
            for tr_i, tr in enumerate(root.findall(".//track")):
                if tr.attrib.get("label") != "pedestrian":
                    continue
                boxes = {}
                pid_t = ""
                for bx in tr.findall("box"):
                    if bx.attrib.get("outside", "0") == "1":
                        continue
                    fr = int(bx.attrib["frame"])
                    at = {a.attrib.get("name", ""): (a.text or "").strip() for a in bx.findall("attribute")}
                    pid_t = at.get("id", pid_t)
                    xtl, ytl, xbr, ybr = float(bx.attrib["xtl"]), float(bx.attrib["ytl"]), float(bx.attrib["xbr"]), float(bx.attrib["ybr"])
                    w, h = max(xbr - xtl, 4.0), max(ybr - ytl, 12.0)
                    boxes[fr] = {
                        "fcx": 0.5 * (xtl + xbr), "cy": 0.5 * (ytl + ybr), "fby": ybr, "w": w, "h": h,
                        "occ": at.get("occlusion", "none"), "walk": 1 if at.get("action", "standing") == "walking" else 0,
                        "cross": 1.0 if at.get("cross", "") in ("crossing", "1") else 0.0,
                    }
                if len(boxes) >= 48:
                    p_tracks.append((vid, "test", f"{tr_i}:{pid_t}", pid_t, boxes, veh_map))

    j_traj_sp, j_slide_sp, j_vfb = _collect_specs_from_tracks(j_tracks, traj_stride=45, max_neg_per_track=999)
    p_traj_sp, p_slide_sp, p_vfb = _collect_specs_from_tracks(p_tracks, traj_stride=90, max_neg_per_track=6)
    j_kpts = extract_jaad_rtmpose_keypoints(j_vfb, scratch_dir)
    p_kpts = extract_pie_set03_rtmpose_keypoints(p_vfb, scratch_dir)

    j_traj, j_slide = _materialize_dashcam_tensors(j_traj_sp, j_slide_sp, j_kpts)
    p_traj, p_slide = _materialize_dashcam_tensors(p_traj_sp, p_slide_sp, p_kpts)
    p_slide["event_id"] = p_slide["event_id"] + 100_000
    traj_all = {k: np.concatenate([j_traj[k], p_traj[k]], axis=0) for k in j_traj}
    slide_all = {k: np.concatenate([j_slide[k], p_slide[k]], axis=0) for k in j_slide}
    return traj_all, slide_all


def fit_and_predict_pedgt_action_5seed(
    slide_ds: dict[str, np.ndarray], seeds: list[int], device: torch.device, epochs: int = 24
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sp = slide_ds["split"]
    tr, va, te = np.flatnonzero(sp == "train"), np.flatnonzero(sp == "val"), np.flatnonzero(sp == "test")
    jt = torch.from_numpy(slide_ds["pedgt_j"]).to(device)
    bt = torch.from_numpy(slide_ds["pedgt_b"]).to(device)
    yt = torch.from_numpy(slide_ds["y"]).to(device)
    tr_t, va_t, te_t = (torch.from_numpy(x).to(device) for x in (tr, va, te))
    pw = ((len(tr) - yt[tr_t].sum(0)) / yt[tr_t].sum(0).clamp_min(1.0)).clamp(1.0, 12.0)

    p_tr = np.zeros((len(seeds), len(tr), 3), dtype=np.float64)
    p_va = np.zeros((len(seeds), len(va), 3), dtype=np.float64)
    p_te = np.zeros((len(seeds), len(te), 3), dtype=np.float64)
    for si, sd in enumerate(seeds):
        torch.manual_seed(sd + 503)
        net = PedGTGraphTransformerNet(d_model=64, nhead=4, num_actions=3).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.8e-3, weight_decay=2.5e-4)
        gen = torch.Generator().manual_seed(sd + 709)
        best_sd, best_vl = None, 1e9
        for _ in range(epochs):
            net.train()
            for b in torch.randperm(len(tr_t), generator=gen).split(128):
                ib = tr_t[b.to(device)]
                opt.zero_grad(set_to_none=True)
                lg = net(jt[ib], bt[ib])
                loss = F.binary_cross_entropy_with_logits(lg, yt[ib], pos_weight=pw)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            net.eval()
            with torch.inference_mode():
                vl = float(F.binary_cross_entropy_with_logits(net(jt[va_t], bt[va_t]), yt[va_t], pos_weight=pw).item())
                if vl < best_vl:
                    best_vl = vl
                    best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if best_sd is not None:
            net.load_state_dict(best_sd)
        net.eval()
        with torch.inference_mode():
            p_tr[si] = torch.sigmoid(net(jt[tr_t], bt[tr_t])).cpu().numpy()
            p_va[si] = torch.sigmoid(net(jt[va_t], bt[va_t])).cpu().numpy()
            p_te[si] = torch.sigmoid(net(jt[te_t], bt[te_t])).cpu().numpy()
    return p_tr.mean(0), p_va.mean(0), p_te.mean(0)


def _score_events_at_thresholds(
    scores_te: np.ndarray, thr3: np.ndarray, slide_ds: dict[str, np.ndarray]
) -> dict[str, object]:
    te = np.flatnonzero(slide_ds["split"] == "test")
    neg_te = slide_ds["is_neg"][te]
    eid_te = slide_ds["event_id"][te]
    cls_te = slide_ds["event_cls"][te]
    tau_te = slide_ds["tau_s"][te]
    t0_te = slide_ds["t0_30hz"][te]
    fon_te = slide_ds["f_onset_30hz"][te]
    freap_te = slide_ds["f_reappear_30hz"][te]
    occ_te = slide_ds["occ_at_t0"][te]
    vid_te = slide_ds["vid"][te]
    pid_te = slide_ds["pid"][te]
    strict_te = slide_ds["is_deocc_strict_recovered"][te] & (~neg_te)

    by_cls = {}
    for ci, cn in enumerate(("Start", "Stop", "Cross")):
        th = float(thr3[ci])
        fp_cnt = int((scores_te[neg_te, ci] >= th).sum())
        eids = sorted(set(eid_te[strict_te & (cls_te == ci)].tolist()))
        ev_rows = []
        for eid in eids:
            m_e = eid_te == eid
            ord_i = np.argsort(t0_te[m_e])
            idx_e = np.flatnonzero(m_e)[ord_i]
            f_on = int(fon_te[idx_e[0]])
            f_reap = int(freap_te[idx_e[0]])
            fired_j = [int(j) for j in idx_e if tau_te[j] <= 1e-9 and scores_te[j, ci] >= th]
            j_first = fired_j[0] if fired_j else None
            f_first = int(t0_te[j_first]) if j_first is not None else None
            occ_first = str(occ_te[j_first]) if j_first is not None else None
            strict_first_in_vis_pre = (
                (f_first is not None)
                and (f_reap <= f_first < f_on)
                and (occ_first == "none")
            )
            premature_occ_alarm = (f_first is not None) and ((f_first < f_reap) or (occ_first != "none"))
            fired_vis_legacy = [
                int(t0_te[j]) for j in idx_e
                if (t0_te[j] >= f_reap) and (t0_te[j] < f_on) and (occ_te[j] == "none") and (scores_te[j, ci] >= th)
            ]
            lead_vis_ms = float((f_on - f_first) * (1000.0 / 30.0)) if strict_first_in_vis_pre else 0.0
            ev_rows.append({
                "event_id": int(eid), "video_id": str(vid_te[idx_e[0]]), "ped_id": str(pid_te[idx_e[0]]),
                "f_reappear_30hz": f_reap, "f_onset_30hz": f_on,
                "hit_up_to_onset_detection": bool(f_first is not None),
                "f_first_leq_onset_alarm_30hz": f_first,
                "occ_at_first_alarm": occ_first,
                "premature_occluded_first_alarm": bool(premature_occ_alarm),
                "hit_strict_post_reappear_pre_onset": bool(strict_first_in_vis_pre),
                "f_first_strict_visible_pre_alarm_30hz": f_first if strict_first_in_vis_pre else None,
                "strict_visible_pre_lead_ms": round(lead_vis_ms, 2),
                "legacy_filtered_visible_pre_hit": bool(len(fired_vis_legacy) > 0),
            })
        vis_leads = [r["strict_visible_pre_lead_ms"] for r in ev_rows if r["hit_strict_post_reappear_pre_onset"]]
        by_cls[cn] = {
            "threshold": th,
            "n_test_neg": int(neg_te.sum()),
            "test_fp_count": fp_cnt,
            "realized_test_fpr": float(fp_cnt / max(int(neg_te.sum()), 1)),
            "n_strict_deocc_events": len(eids),
            "strict_post_reappear_pre_onset_hits": sum(int(r["hit_strict_post_reappear_pre_onset"]) for r in ev_rows),
            "strict_post_reappear_pre_onset_recall": float(sum(int(r["hit_strict_post_reappear_pre_onset"]) for r in ev_rows) / max(len(eids), 1)),
            "strict_post_reappear_own_mean_lead_ms": float(np.mean(vis_leads)) if vis_leads else 0.0,
            "premature_occluded_first_alarm_count": sum(int(r["premature_occluded_first_alarm"]) for r in ev_rows),
            "legacy_filtered_visible_pre_hits": sum(int(r["legacy_filtered_visible_pre_hit"]) for r in ev_rows),
            "up_to_onset_detection_hits": sum(int(r["hit_up_to_onset_detection"]) for r in ev_rows),
            "up_to_onset_detection_recall": float(sum(int(r["hit_up_to_onset_detection"]) for r in ev_rows) / max(len(eids), 1)),
            "events": ev_rows,
        }
    return by_cls


def evaluate_pie_blind_alarms(slide_ds: dict[str, np.ndarray], seeds: list[int], device: torch.device) -> dict:
    from src.models.jaad_full17_reappear_models import calibrate_conformal_np_thresholds

    arms = [
        ("M0_KinOnly_Box", slide_ds["auto_pose20"], slide_ds["auto_q4"], False, False),
        ("SPRT_Occ24", slide_ds["auto_pose24"], slide_ds["auto_q6"], True, False),
    ]
    s_tr, s_va, s_te = fit_and_predict_wave27_sprt_arms(
        slide_ds["kin"], arms, slide_ds["veh"], slide_ds["y"], slide_ds["tau_s"], slide_ds["is_neg"], slide_ds["split"], seeds, device
    )
    pg_tr, pg_va, pg_te = fit_and_predict_pedgt_action_5seed(slide_ds, seeds, device)

    sp = slide_ds["split"]
    tr_m, va_m, te_m = sp == "train", sp == "val", sp == "test"
    cam_clf = fit_train_camera_unoccluded_classifier(slide_ds["cam_occ8"][tr_m], (slide_ds["occ_at_t0"][tr_m] == "none").astype(np.float64))
    _, g_tr = predict_camera_unoccluded_mask(cam_clf, slide_ds["cam_occ8"][tr_m])
    _, g_va = predict_camera_unoccluded_mask(cam_clf, slide_ds["cam_occ8"][va_m])
    _, g_te = predict_camera_unoccluded_mask(cam_clf, slide_ds["cam_occ8"][te_m])

    models_probs = {
        "M0_KinOnly_Box": (s_tr["M0_KinOnly_Box"], s_va["M0_KinOnly_Box"], s_te["M0_KinOnly_Box"]),
        "SameArch_NoPose_SPRT_TrainCamGate": (
            s_tr["M0_KinOnly_Box"] * g_tr[:, None], s_va["M0_KinOnly_Box"] * g_va[:, None], s_te["M0_KinOnly_Box"] * g_te[:, None]
        ),
        "SPRT_Occ24_TrainCamGate": (
            s_tr["SPRT_Occ24"] * g_tr[:, None], s_va["SPRT_Occ24"] * g_va[:, None], s_te["SPRT_Occ24"] * g_te[:, None]
        ),
        "SPRT_Occ24_Ungated": (s_tr["SPRT_Occ24"], s_va["SPRT_Occ24"], s_te["SPRT_Occ24"]),
        "PedGT_GraphTransformer_IV2025": (pg_tr, pg_va, pg_te),
    }

    neg_tr, neg_va, neg_te = slide_ds["is_neg"][tr_m], slide_ds["is_neg"][va_m], slide_ds["is_neg"][te_m]
    spd = np.median(slide_ds["kin"][:, 1:, 4], axis=1)
    sl_tr, sl_va, sl_te = spd[tr_m] < 0.45, spd[va_m] < 0.45, spd[te_m] < 0.45

    locked_jaad_np_out, retro_iso_pie_out = {}, {}
    for nm, (ptr, pva, pte) in models_probs.items():
        lg_tr = np.log(np.clip(ptr, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - ptr, 1e-6, 1.0 - 1e-6))
        lg_va = np.log(np.clip(pva, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - pva, 1e-6, 1.0 - 1e-6))
        lg_te = np.log(np.clip(pte, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - pte, 1e-6, 1.0 - 1e-6))
        z_va, z_te = np.zeros_like(lg_va), np.zeros_like(lg_te)
        for m1, m2, m3 in ((sl_tr, sl_va, sl_te), (~sl_tr, ~sl_va, ~sl_te)):
            sub = lg_tr[neg_tr & m1]
            mu = sub.mean(0) if len(sub) >= 5 else lg_tr[neg_tr].mean(0)
            sd = np.maximum(sub.std(0), 0.25) if len(sub) >= 5 else np.maximum(lg_tr[neg_tr].std(0), 0.25)
            z_va[m2] = (lg_va[m2] - mu) / sd
            z_te[m3] = (lg_te[m3] - mu) / sd
        thr_locked = calibrate_conformal_np_thresholds(z_va[neg_va], target_fpr=0.05)
        locked_jaad_np_out[nm] = _score_events_at_thresholds(z_te, thr_locked, slide_ds)
        thr_retro = calibrate_matched_fpr_thresholds(pte[neg_te], target_fpr=0.05)
        retro_iso_pie_out[nm] = _score_events_at_thresholds(pte, thr_retro, slide_ds)

    def _mcnemar_pair(res_map: dict, m_base: str, m_alt: str) -> dict:
        out_p = {}
        for cn in ("Start", "Stop", "Cross"):
            eb, ea = res_map[m_base][cn]["events"], res_map[m_alt][cn]["events"]
            hb_v = np.array([r["hit_strict_post_reappear_pre_onset"] for r in eb], dtype=bool)
            ha_v = np.array([r["hit_strict_post_reappear_pre_onset"] for r in ea], dtype=bool)
            hb_d = np.array([r["hit_up_to_onset_detection"] for r in eb], dtype=bool)
            ha_d = np.array([r["hit_up_to_onset_detection"] for r in ea], dtype=bool)
            out_p[cn] = {
                "strict_post_reappear_pre_onset": exact_mcnemar_two_sided_p(hb_v, ha_v),
                "up_to_onset_detection": exact_mcnemar_two_sided_p(hb_d, ha_d),
            }
        return out_p

    return {
        "pie_cam_occ_gate_acc_vs_gt_unoccluded": float((g_te == (slide_ds["occ_at_t0"][te_m] == "none")).mean()),
        "primary_locked_jaad_val_np_thresholds": {
            "models": locked_jaad_np_out,
            "paired_mcnemar": {
                "occ24_camgate_vs_samearch_nopose": _mcnemar_pair(locked_jaad_np_out, "SameArch_NoPose_SPRT_TrainCamGate", "SPRT_Occ24_TrainCamGate"),
                "occ24_camgate_vs_m0_kin": _mcnemar_pair(locked_jaad_np_out, "M0_KinOnly_Box", "SPRT_Occ24_TrainCamGate"),
                "occ24_camgate_vs_pedgt": _mcnemar_pair(locked_jaad_np_out, "PedGT_GraphTransformer_IV2025", "SPRT_Occ24_TrainCamGate"),
            },
        },
        "secondary_diagnostic_retrospective_iso_pie_fpr_0p050": {
            "models": retro_iso_pie_out,
            "paired_mcnemar": {
                "occ24_camgate_vs_samearch_nopose": _mcnemar_pair(retro_iso_pie_out, "SameArch_NoPose_SPRT_TrainCamGate", "SPRT_Occ24_TrainCamGate"),
                "occ24_ungated_vs_m0_kin": _mcnemar_pair(retro_iso_pie_out, "M0_KinOnly_Box", "SPRT_Occ24_Ungated"),
                "occ24_camgate_vs_pedgt": _mcnemar_pair(retro_iso_pie_out, "PedGT_GraphTransformer_IV2025", "SPRT_Occ24_TrainCamGate"),
            },
        },
    }


def evaluate_pie_blind_trajectories(jd: dict[str, np.ndarray], seeds: list[int], device: torch.device) -> dict:
    sp = jd["split"]
    tr, va, te = np.flatnonzero(sp == "train"), np.flatnonzero(sp == "val"), np.flatnonzero(sp == "test")
    trva = np.concatenate([tr, va])
    n = len(sp)
    ht, tt = torch.from_numpy(jd["hist"]).to(device), torch.from_numpy(jd["truth"]).to(device)
    dt_all = torch.full((n, 4), 0.1, dtype=torch.float64, device=device)
    ft_all = torch.arange(1, 21, dtype=torch.float64, device=device)[None].expand(n, -1) * 0.1
    jac = torch.zeros((n, 5, 2, 2), dtype=torch.float64, device=device)
    jac[:, :, 0, 0] = 0.010; jac[:, :, 1, 1] = 0.028
    bh_rel = 100.0 + torch.cumsum(torch.from_numpy(jd["veh5"][:, :, 1]).double().to(device) * 10.0, dim=1)
    ank_c = torch.from_numpy(jd["auto_q4"][:, 1:2]).double().expand(n, 5).to(device)
    trva_g, tr_t, va_t, te_t = (torch.from_numpy(x).to(device) for x in (trva, tr, va, te))
    rcfg = calibrate_ray_kalman_params(
        ht[trva_g], dt_all[trva_g], ft_all[trva_g], tt[trva_g],
        jac_src=jac[trva_g], bbox_h_src=bh_rel[trva_g], ank_conf_src=ank_c[trva_g], d_ref=0.25,
    )
    t_s = np.arange(1, 21, dtype=np.float64)[None, :, None] * 0.1
    err_cv = _jaad_post_onset_err(((jd["hist"][te, -1:] - jd["hist"][te, -2:-1]) / 0.1) * t_s, jd["truth"][te], jd["onset"][te])

    vt = torch.from_numpy(jd["veh5"]).to(device)
    pt, qt = torch.from_numpy(jd["auto_pose20"]).to(device), torch.from_numpy(jd["auto_q4"]).to(device)
    jt, bt = torch.from_numpy(jd["pedgt_j"]).to(device), torch.from_numpy(jd["pedgt_b"]).to(device)
    yat, vat = torch.from_numpy(jd["y_act"]).to(device), torch.from_numpy(jd["v_act"]).to(device)
    pw_c = ((vat[tr_t].float().sum(0) - yat[tr_t].float().sum(0)) / yat[tr_t].float().sum(0).clamp_min(1.0)).clamp(1.0, 12.0)

    m_names = ("J28_SameArch_NoPose_Veh", "J28_AutoPose17_ScaleRay_Veh", "PedGT_GraphTransformer_TrajHead")
    err_s = {nm: np.zeros((len(seeds), len(te), 4), dtype=np.float64) for nm in m_names}
    for si, sd in enumerate(seeds):
        for nm, up in (("J28_SameArch_NoPose_Veh", False), ("J28_AutoPose17_ScaleRay_Veh", True)):
            torch.manual_seed(sd + 37)
            net = JAADScaleRaySplitTrajectoryNet(20, 4, up, True, rcfg).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=2.2e-3, weight_decay=2.5e-4)
            gen = torch.Generator().manual_seed(sd + 149)
            best_sd, best_vl = None, 1e9
            for _ in range(28):
                net.train()
                for b in torch.randperm(len(tr_t), generator=gen).split(64):
                    ib = tr_t[b.to(device)]
                    opt.zero_grad(set_to_none=True)
                    o = net(ht[ib], pt[ib], qt[ib], vt[ib], jac[ib], bh_rel[ib], ank_c[ib])
                    dk = torch.linalg.vector_norm(o["paths"] - tt[ib][:, None], dim=-1)
                    l0 = (torch.sqrt(dk[:, 0].square() + 0.0025) - 0.05).mean()
                    lm = dk[:, 1:].mean(-1).amin(1).mean()
                    bce = F.binary_cross_entropy_with_logits(o["act_logits"], yat[ib].float(), pos_weight=pw_c, reduction="none")
                    lac = ((bce * vat[ib].float()).sum(1) / vat[ib].float().sum(1).clamp_min(1.0)).mean().double()
                    (l0 + 0.35 * lm + 0.25 * lac).backward()
                    opt.step()
                net.eval()
                with torch.inference_mode():
                    vl = float(torch.linalg.vector_norm(net(ht[va_t], pt[va_t], qt[va_t], vt[va_t], jac[va_t], bh_rel[va_t], ank_c[va_t])["paths"][:, 0] - tt[va_t], dim=-1).mean().item())
                    if vl < best_vl:
                        best_vl = vl; best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if best_sd is not None:
                net.load_state_dict(best_sd)
            net.eval()
            with torch.inference_mode():
                p0 = net(ht[te_t], pt[te_t], qt[te_t], vt[te_t], jac[te_t], bh_rel[te_t], ank_c[te_t])["paths"][:, 0].cpu().numpy()
            err_s[nm][si] = _jaad_post_onset_err(p0, jd["truth"][te], jd["onset"][te])

        torch.manual_seed(sd + 613)
        pnet = PedGTTrajectoryNet(d_model=64, nhead=4, fut_steps=20).to(device)
        popt = torch.optim.AdamW(pnet.parameters(), lr=1.8e-3, weight_decay=2.5e-4)
        pgen = torch.Generator().manual_seed(sd + 811)
        bsd, bvl = None, 1e9
        for _ in range(26):
            pnet.train()
            for b in torch.randperm(len(tr_t), generator=pgen).split(64):
                ib = tr_t[b.to(device)]
                popt.zero_grad(set_to_none=True)
                dk = torch.linalg.vector_norm(pnet(ht[ib], jt[ib], bt[ib], vt[ib])["paths"] - tt[ib][:, None], dim=-1)
                loss = (torch.sqrt(dk[:, 0].square() + 0.0025) - 0.05).mean() + 0.35 * dk[:, 1:].mean(-1).amin(1).mean()
                loss.backward(); popt.step()
            pnet.eval()
            with torch.inference_mode():
                vl = float(torch.linalg.vector_norm(pnet(ht[va_t], jt[va_t], bt[va_t], vt[va_t])["paths"][:, 0] - tt[va_t], dim=-1).mean().item())
                if vl < bvl:
                    bvl = vl; bsd = {k: v.detach().cpu().clone() for k, v in pnet.state_dict().items()}
        if bsd is not None:
            pnet.load_state_dict(bsd)
        pnet.eval()
        with torch.inference_mode():
            pp0 = pnet(ht[te_t], jt[te_t], bt[te_t], vt[te_t])["paths"][:, 0].cpu().numpy()
        err_s["PedGT_GraphTransformer_TrajHead"][si] = _jaad_post_onset_err(pp0, jd["truth"][te], jd["onset"][te])

    em = {nm: err_s[nm].mean(0) for nm in m_names}
    v_te = jd["vid"][te]
    s5 = jd["strict_5f_deocc"][te]
    trn = jd["turn_lateral_maneuvers"][te]
    strata = {
        "all_pie_set03_windows": np.ones(len(te), dtype=bool),
        "strict_5frame_deoccluded": s5,
        "turn_lateral_maneuvers_all": trn,
        "deoccluded_turn_lateral_maneuvers": s5 & trn,
        "strict_deocc_lowdisp_lt0p25_bh": jd["strict_deocc_lowdisp_lt0p25_bh"][te],
    }

    def _r4(a4: np.ndarray, m: np.ndarray) -> dict[str, float]:
        v = a4[m].mean(0)
        return {"ade_2s": float(v[0]), "fde_2s": float(v[1]), "post_0p5s": float(v[2]), "post_1p0s": float(v[3])}

    out_s = {}
    for sk, sm in strata.items():
        if int(sm.sum()) < 3:
            continue
        out_s[sk] = {
            "n_windows": int(sm.sum()), "n_videos": len(set(v_te[sm].tolist())),
            "models": {"Last2_CV": _r4(err_cv, sm), **{nm: _r4(em[nm], sm) for nm in m_names}},
            "paired_video_ci": {
                "pose_gain_j28_pose_minus_samearch_nopose": _loc_bootstrap_ci(em["J28_AutoPose17_ScaleRay_Veh"][sm, :2] - em["J28_SameArch_NoPose_Veh"][sm, :2], v_te[sm]),
                "j28_pose_minus_CV": _loc_bootstrap_ci(em["J28_AutoPose17_ScaleRay_Veh"][sm, :2] - err_cv[sm, :2], v_te[sm]),
                "j28_pose_minus_pedgt": _loc_bootstrap_ci(em["J28_AutoPose17_ScaleRay_Veh"][sm, :2] - em["PedGT_GraphTransformer_TrajHead"][sm, :2], v_te[sm]),
            },
        }
    return {"n_jaad_train": int(len(tr)), "n_jaad_val": int(len(va)), "n_pie_blind_test": int(len(te)), "strata": out_s}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--prereg-json", type=Path, default=Path("data/annotations/wave36_blind_holdout_preregistration.json"))
    ap.add_argument("--zip-path", type=Path, default=Path("wave36_pie_set03_blind_holdout.zip"))
    ap.add_argument("--extract-pie-vids", type=str, default="")
    ap.add_argument("--extract-jaad-only", action="store_true")
    ap.add_argument("--shard-kpts-out", type=Path, default=None)
    ap.add_argument("--merge-pie-shards", type=Path, nargs="*", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    if args.extract_jaad_only:
        jaad_blob = _fetch_url_bytes(JAAD_ZIP_URL, args.scratch_dir / "jaad2.zip")
        j_splits, j_tracks = {}, []
        with zipfile.ZipFile(io.BytesIO(jaad_blob)) as zf:
            pfx = "JAAD-JAAD_2.0/"
            for sp in ("train", "val", "test"):
                for v in zf.read(f"{pfx}split_ids/default/{sp}.txt").decode("utf-8").splitlines():
                    if v.strip():
                        j_splits[v.strip()] = sp
            for af in sorted(n for n in zf.namelist() if n.startswith(f"{pfx}annotations/video_") and n.endswith(".xml")):
                v = Path(af).stem
                if j_splits.get(v, "train") == "test":
                    continue
                for tr_i, tr in enumerate(ET.fromstring(zf.read(af)).findall(".//track")):
                    if tr.attrib.get("label") != "pedestrian":
                        continue
                    bxs = {int(bx.attrib["frame"]): {"fcx": 0.5 * (float(bx.attrib["xtl"]) + float(bx.attrib["xbr"])), "cy": 0.5 * (float(bx.attrib["ytl"]) + float(bx.attrib["ybr"])), "fby": float(bx.attrib["ybr"]), "w": max(float(bx.attrib["xbr"]) - float(bx.attrib["xtl"]), 4.0), "h": max(float(bx.attrib["ybr"]) - float(bx.attrib["ytl"]), 12.0), "occ": {a.attrib.get("name", ""): (a.text or "").strip() for a in bx.findall("attribute")}.get("occlusion", "none"), "walk": 1 if {a.attrib.get("name", ""): (a.text or "").strip() for a in bx.findall("attribute")}.get("action", "standing") == "walking" else 0, "cross": 1.0 if {a.attrib.get("name", ""): (a.text or "").strip() for a in bx.findall("attribute")}.get("cross", "") == "crossing" else 0.0} for bx in tr.findall("box") if bx.attrib.get("outside", "0") != "1"}
                    if len(bxs) >= 48:
                        j_tracks.append((v, j_splits.get(v, "train"), f"{tr_i}:", "", bxs, {}))
        _, _, j_vfb = _collect_specs_from_tracks(j_tracks, traj_stride=45, max_neg_per_track=999)
        extract_jaad_rtmpose_keypoints(j_vfb, args.scratch_dir)
        return
    if args.extract_pie_vids:
        want_v = {x.strip() for x in args.extract_pie_vids.split(",") if x.strip()}
        pie_blob = _fetch_url_bytes(PIE_REPO_URL, args.scratch_dir / "pie_repo.zip")
        p_tracks = []
        with zipfile.ZipFile(io.BytesIO(pie_blob)) as pzf:
            ann_zf = zipfile.ZipFile(io.BytesIO(pzf.read("PIE-master/annotations/annotations.zip")))
            for vid in sorted(want_v):
                ann_mem = f"annotations/set03/{vid}_annt.xml"
                if ann_mem not in ann_zf.namelist():
                    continue
                for tr_i, tr in enumerate(ET.fromstring(ann_zf.read(ann_mem)).findall(".//track")):
                    if tr.attrib.get("label") != "pedestrian":
                        continue
                    bxs, pid_t = {}, ""
                    for bx in tr.findall("box"):
                        if bx.attrib.get("outside", "0") == "1":
                            continue
                        fr = int(bx.attrib["frame"])
                        at = {a.attrib.get("name", ""): (a.text or "").strip() for a in bx.findall("attribute")}
                        pid_t = at.get("id", pid_t)
                        xtl, ytl, xbr, ybr = float(bx.attrib["xtl"]), float(bx.attrib["ytl"]), float(bx.attrib["xbr"]), float(bx.attrib["ybr"])
                        bxs[fr] = {"fcx": 0.5 * (xtl + xbr), "cy": 0.5 * (ytl + ybr), "fby": ybr, "w": max(xbr - xtl, 4.0), "h": max(ybr - ytl, 12.0), "occ": at.get("occlusion", "none"), "walk": 1 if at.get("action", "standing") == "walking" else 0, "cross": 1.0 if at.get("cross", "") in ("crossing", "1") else 0.0}
                    if len(bxs) >= 48:
                        p_tracks.append((vid, "test", f"{tr_i}:{pid_t}", pid_t, bxs, {}))
        _, _, p_vfb = _collect_specs_from_tracks(p_tracks, traj_stride=90, max_neg_per_track=6)
        km = extract_pie_set03_rtmpose_keypoints(p_vfb, args.scratch_dir)
        assert args.shard_kpts_out is not None
        kl = sorted(km)
        np.savez_compressed(args.shard_kpts_out, keys_json=json.dumps(kl), kpts=np.stack([km[k] for k in kl], 0))
        return
    if args.merge_pie_shards:
        merged_k, merged_a = [], []
        for sp_f in args.merge_pie_shards:
            with np.load(sp_f, allow_pickle=False) as cz:
                merged_k.extend(json.loads(str(cz["keys_json"])))
                merged_a.append(cz["kpts"])
        np.savez_compressed(args.scratch_dir / "pie_set03_rtmpose_cache.npz", keys_json=json.dumps(merged_k), kpts=np.concatenate(merged_a, 0))

    prereg_sha = hashlib.sha256(args.prereg_json.read_bytes()).hexdigest()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    traj_all, slide_all = load_jaad_source_and_pie_blind(args.scratch_dir)
    print(f"[Wave 36B] Built JAAD->PIE cohorts (traj={len(traj_all['split'])}, slide={len(slide_all['split'])}) in {time.perf_counter()-t0:.1f}s", flush=True)

    alarms_res = evaluate_pie_blind_alarms(slide_all, list(SEEDS), device)
    traj_res = evaluate_pie_blind_trajectories(traj_all, list(SEEDS), device)
    summary = {
        "wave": "wave36_pie_set03_blind_holdout_5seed",
        "preregistration_sha256": prereg_sha,
        "pie_set03_videos_evaluated": list(PIE_SET03_VIDS),
        "blind_action_early_warning": alarms_res,
        "blind_dashcam_scale_ray_trajectory": traj_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    raw_b = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    sha_b = (json.dumps({"summary.json": hashlib.sha256(raw_b).hexdigest()}, indent=2) + "\n").encode("utf-8")
    args.zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary.json", raw_b)
        zf.writestr("sha256.json", sha_b)
    print(f"Saved {args.zip_path} ({args.zip_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
