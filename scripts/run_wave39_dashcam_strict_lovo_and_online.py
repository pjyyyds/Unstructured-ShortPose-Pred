"""Wave 39B: Strict Leave-One-Video-Out (oth-only) & Single-Video Causal Online (t<=t0, 5-Frame-Only) Dashcam Alarm Audit."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import torch


def _preload_nvidia_cuda_libs_for_ort() -> list[str]:
    loaded = []
    site_root = Path(torch.__file__).resolve().parents[1]
    lib_dirs = sorted(site_root.glob("nvidia/*/lib")) + [Path(torch.__file__).resolve().parent / "lib"]
    order = ("libcudart.so", "libcublas.so", "libcublasLt.so", "libcufft.so", "libcurand.so", "libcusolver.so", "libcusparse.so", "libcudnn.so")
    for pfx in order:
        for d in lib_dirs:
            for so in sorted(d.glob(f"{pfx}*")):
                if so.is_file():
                    try:
                        ctypes.CDLL(str(so), mode=ctypes.RTLD_GLOBAL)
                        loaded.append(so.name)
                        break
                    except OSError:
                        pass
    return loaded


_PRELOADED_CUDA_LIBS = _preload_nvidia_cuda_libs_for_ort()

from scripts.run_wave23_jaad_autopose_and_isofpr_leadtime import (  # noqa: E402
    JAAD_ZIP_URL,
    SEEDS,
    VEH_ACT_MAP,
    _fetch_url_bytes,
    extract_jaad_rtmpose_keypoints,
)
from scripts.run_wave25_jaad_reappearance_per_event_audit import exact_mcnemar_two_sided_p  # noqa: E402
from scripts.run_wave27_jaad_cusum_and_ray_traj import fit_and_predict_wave27_sprt_arms  # noqa: E402
from scripts.run_wave36_pie_set03_blind_holdout import (  # noqa: E402
    PIE_REPO_URL,
    PIE_SET03_VIDS,
    _collect_specs_from_tracks,
    _materialize_dashcam_tensors,
    _pie_obd_to_veh_map,
    extract_pie_set03_rtmpose_keypoints,
    fit_and_predict_pedgt_action_5seed,
)
from src.models.apa_precursor_leadtime import calibrate_matched_fpr_thresholds  # noqa: E402
from src.models.dashcam_unlabeled_stream_and_fisheye import (  # noqa: E402
    calibrate_causal_online_past5f_thresholds,
    calibrate_unlabeled_camera_stream_thresholds,
    exact_video_signflip_two_sided_p,
)
from src.models.jaad_full17_reappear_models import calibrate_conformal_np_thresholds, kpts5_to_full17_split_autopose  # noqa: E402
from src.models.jaad_occ_aware_alarms import (  # noqa: E402
    fit_train_camera_unoccluded_classifier,
    kpts5_to_occ_aware_full17_autopose,
    predict_camera_unoccluded_mask,
)
from src.models.pedgt_baseline import build_pedgt_joint_and_box_Sequence  # noqa: E402


def collect_causal_5f_stream_specs(
    parsed_tracks: list[tuple],
    stride: int,
    vid_frame_boxes: dict,
    split_filter: str | None = None,
) -> list[tuple]:
    """Purely causal 5-frame-only uniform clock stream: requires ONLY [t0-12, ..., t0], ZERO future frames > t0!"""
    specs = []
    for vid, sp, trk_k, pid_t, boxes, veh_map in parsed_tracks:
        if split_filter is not None and sp != split_filter:
            continue
        frs = sorted(boxes)
        if len(frs) < 5:
            continue
        f_min = frs[0]
        for t0 in frs:
            if t0 < f_min + 12 or (t0 - f_min) % stride != 0:
                continue
            hr = [t0 - 12, t0 - 9, t0 - 6, t0 - 3, t0]
            if all(rf in boxes for rf in hr):
                vd = vid_frame_boxes.setdefault(vid, {})
                for rf in hr:
                    b = boxes[rf]
                    vd.setdefault(rf, {})[trk_k] = (b["fcx"], b["cy"], b["w"], b["h"])
                specs.append((vid, sp, trk_k, pid_t, boxes, veh_map, t0, hr))
    return specs


def materialize_causal_5f_stream(stream_specs: list[tuple], kpt_map: dict, tag: str) -> dict[str, np.ndarray]:
    z17 = np.zeros((17, 3), dtype=np.float32)
    sk_l, sp20_l, sq4_l, sp24_l, sq6_l, sc8_l, pj_l, pb_l, sv_l, svid_l, st0_l = ([] for _ in range(11))
    for vid, sp, trk_k, pid_t, boxes, veh_map, t0, hr in stream_specs:
        bx5 = np.array([[boxes[rf]["fcx"], boxes[rf]["fby"], boxes[rf]["w"], boxes[rf]["h"]] for rf in hr], dtype=np.float32)
        href = max(float(np.median([boxes[rf]["h"] for rf in hr])), 25.0)
        xy = np.array([[(boxes[rf]["fcx"] - boxes[hr[-1]]["fcx"]) / href, (boxes[rf]["fby"] - boxes[hr[-1]]["fby"]) / href] for rf in hr], dtype=np.float32)
        vel = np.vstack((np.zeros((1, 2), dtype=np.float32), (xy[1:] - xy[:-1]) / 0.1))
        kin5 = np.concatenate((xy, vel, np.linalg.norm(vel, axis=-1, keepdims=True)), axis=-1)
        k5 = np.stack([kpt_map.get((vid, trk_k, rf), z17) for rf in hr], axis=0)
        p20, q4 = kpts5_to_full17_split_autopose(k5, href)
        p24, q6, c8 = kpts5_to_occ_aware_full17_autopose(k5, bx5, href)
        pj, pb = build_pedgt_joint_and_box_Sequence(k5, bx5)
        vs = np.array([veh_map.get(rf, 0.5) for rf in hr], dtype=np.float32)
        vh3 = np.array([vs[-1], vs[-1] - vs[0], float(vs.mean())], dtype=np.float32)
        sk_l.append(kin5); sp20_l.append(p20); sq4_l.append(q4); sp24_l.append(p24); sq6_l.append(q6); sc8_l.append(c8)
        pj_l.append(pj); pb_l.append(pb); sv_l.append(vh3); svid_l.append(vid); st0_l.append(int(t0))
    n_u = len(sk_l)
    return {
        "kin": np.asarray(sk_l, dtype=np.float32), "auto_pose20": np.asarray(sp20_l, dtype=np.float32),
        "auto_q4": np.asarray(sq4_l, dtype=np.float32), "auto_pose24": np.asarray(sp24_l, dtype=np.float32),
        "auto_q6": np.asarray(sq6_l, dtype=np.float32), "cam_occ8": np.asarray(sc8_l, dtype=np.float32),
        "pedgt_j": np.asarray(pj_l, dtype=np.float32), "pedgt_b": np.asarray(pb_l, dtype=np.float32),
        "veh": np.asarray(sv_l, dtype=np.float32), "y": np.zeros((n_u, 3), dtype=np.float32),
        "tau_s": np.zeros(n_u, dtype=np.float64), "event_id": np.full(n_u, -1, dtype=np.int64),
        "event_cls": np.full(n_u, -1, dtype=np.int64), "is_neg": np.zeros(n_u, dtype=bool),
        "is_deocc_strict_recovered": np.zeros(n_u, dtype=bool), "vid": np.asarray(svid_l),
        "pid": np.full(n_u, ""), "t0_30hz": np.asarray(st0_l, dtype=np.int64),
        "f_onset_30hz": np.zeros(n_u, dtype=np.int64), "f_reappear_30hz": np.zeros(n_u, dtype=np.int64),
        "occ_at_t0": np.full(n_u, "unlabeled"), "split": np.full(n_u, "test"), "domain_tag": np.full(n_u, tag),
    }


def _merge_vfb(vfb_list: dict, vfb_dict: dict) -> dict:
    merged: dict[str, dict[int, dict[str, tuple]]] = {}
    for v, fd in vfb_list.items():
        for f, items in fd.items():
            d = merged.setdefault(v, {}).setdefault(int(f), {})
            for tk, bx in items:
                d[tk] = bx
    for v, fd in vfb_dict.items():
        for f, d_in in fd.items():
            d = merged.setdefault(v, {}).setdefault(int(f), {})
            d.update(d_in)
    return {v: {f: list(d.items()) for f, d in fd.items()} for v, fd in merged.items()}


def _parse_all_ped_tracks_jaad(jaad_blob: bytes, min_boxes: int = 5) -> list[tuple]:
    j_splits, j_tracks = {}, []
    with zipfile.ZipFile(io.BytesIO(jaad_blob)) as zf:
        pfx = "JAAD-JAAD_2.0/"
        for sp in ("train", "val", "test"):
            for vid in zf.read(f"{pfx}split_ids/default/{sp}.txt").decode("utf-8").splitlines():
                if vid.strip():
                    j_splits[vid.strip()] = sp
        for af in sorted(n for n in zf.namelist() if n.startswith(f"{pfx}annotations/video_") and n.endswith(".xml")):
            vid = Path(af).stem
            sp = j_splits.get(vid, "train")
            root = ET.fromstring(zf.read(af))
            veh_name = f"{pfx}annotations_vehicle/{vid}_vehicle.xml"
            veh_map = {}
            if veh_name in zf.namelist():
                for vf in ET.fromstring(zf.read(veh_name)).findall(".//frame"):
                    veh_map[int(vf.attrib["id"])] = VEH_ACT_MAP.get(vf.attrib.get("action", "moving_slow"), 0.5)
            for tr_i, tr in enumerate(root.findall(".//track")):
                if tr.attrib.get("label") != "pedestrian":
                    continue
                boxes, pid_t = {}, ""
                for bx in tr.findall("box"):
                    if bx.attrib.get("outside", "0") == "1":
                        continue
                    fr = int(bx.attrib["frame"])
                    at = {a.attrib.get("name", ""): (a.text or "").strip() for a in bx.findall("attribute")}
                    pid_t = at.get("id", pid_t)
                    xtl, ytl, xbr, ybr = float(bx.attrib["xtl"]), float(bx.attrib["ytl"]), float(bx.attrib["xbr"]), float(bx.attrib["ybr"])
                    boxes[fr] = {"fcx": 0.5 * (xtl + xbr), "cy": 0.5 * (ytl + ybr), "fby": ybr, "w": max(xbr - xtl, 4.0), "h": max(ybr - ytl, 12.0), "occ": at.get("occlusion", "none"), "walk": 1 if at.get("action", "standing") == "walking" else 0, "cross": 1.0 if at.get("cross", "") == "crossing" else 0.0}
                if len(boxes) >= min_boxes:
                    j_tracks.append((vid, sp, f"{tr_i}:{pid_t}", pid_t, boxes, veh_map))
    return j_tracks


def load_dashcam_alarms_causal_5f(scratch_dir: Path) -> dict[str, np.ndarray]:
    j_all = _parse_all_ped_tracks_jaad(_fetch_url_bytes(JAAD_ZIP_URL, scratch_dir / "jaad2.zip"), min_boxes=5)
    pie_blob = _fetch_url_bytes(PIE_REPO_URL, scratch_dir / "pie_repo.zip")
    p_all = []
    with zipfile.ZipFile(io.BytesIO(pie_blob)) as pzf:
        ann_zf = zipfile.ZipFile(io.BytesIO(pzf.read("PIE-master/annotations/annotations.zip")))
        veh_zf = zipfile.ZipFile(io.BytesIO(pzf.read("PIE-master/annotations/annotations_vehicle.zip")))
        for vid in PIE_SET03_VIDS:
            ann_mem, obd_mem = f"annotations/set03/{vid}_annt.xml", f"annotations_vehicle/set03/{vid}_obd.xml"
            if ann_mem not in ann_zf.namelist():
                continue
            veh_map = _pie_obd_to_veh_map(veh_zf.read(obd_mem)) if obd_mem in veh_zf.namelist() else {}
            for tr_i, tr in enumerate(ET.fromstring(ann_zf.read(ann_mem)).findall(".//track")):
                if tr.attrib.get("label") != "pedestrian":
                    continue
                boxes, pid_t = {}, ""
                for bx in tr.findall("box"):
                    if bx.attrib.get("outside", "0") == "1":
                        continue
                    fr = int(bx.attrib["frame"])
                    at = {a.attrib.get("name", ""): (a.text or "").strip() for a in bx.findall("attribute")}
                    pid_t = at.get("id", pid_t)
                    xtl, ytl, xbr, ybr = float(bx.attrib["xtl"]), float(bx.attrib["ytl"]), float(bx.attrib["xbr"]), float(bx.attrib["ybr"])
                    boxes[fr] = {"fcx": 0.5 * (xtl + xbr), "cy": 0.5 * (ytl + ybr), "fby": ybr, "w": max(xbr - xtl, 4.0), "h": max(ybr - ytl, 12.0), "occ": at.get("occlusion", "none"), "walk": 1 if at.get("action", "standing") == "walking" else 0, "cross": 1.0 if at.get("cross", "") in ("crossing", "1") else 0.0}
                if len(boxes) >= 5:
                    p_all.append((vid, "test", f"{tr_i}:{pid_t}", pid_t, boxes, veh_map))

    j_tr_sp, j_sl_sp, j_vfb = _collect_specs_from_tracks([t for t in j_all if len(t[4]) >= 48], traj_stride=45, max_neg_per_track=999)
    p_tr_sp, p_sl_sp, p_vfb = _collect_specs_from_tracks([t for t in p_all if len(t[4]) >= 48], traj_stride=90, max_neg_per_track=6)
    j_u_vfb, p_u_vfb = {}, {}
    u_jval_sp = collect_causal_5f_stream_specs(j_all, stride=45, vid_frame_boxes=j_u_vfb, split_filter="val")
    u_jte_sp = collect_causal_5f_stream_specs(j_all, stride=45, vid_frame_boxes=j_u_vfb, split_filter="test")
    u_pie_sp = collect_causal_5f_stream_specs(p_all, stride=90, vid_frame_boxes=p_u_vfb, split_filter="test")

    j_kpts = extract_jaad_rtmpose_keypoints(_merge_vfb(j_vfb, j_u_vfb), scratch_dir)
    p_kpts = extract_pie_set03_rtmpose_keypoints(_merge_vfb(p_vfb, p_u_vfb), scratch_dir)
    _, j_slide = _materialize_dashcam_tensors(j_tr_sp, j_sl_sp, j_kpts)
    _, p_slide = _materialize_dashcam_tensors(p_tr_sp, p_sl_sp, p_kpts)
    u_jval = materialize_causal_5f_stream(u_jval_sp, j_kpts, "u_jaad_val_5f")
    u_jte = materialize_causal_5f_stream(u_jte_sp, j_kpts, "u_jaad_test_5f")
    u_pie = materialize_causal_5f_stream(u_pie_sp, p_kpts, "u_pie_test_5f")

    j_slide["domain_tag"] = np.where(j_slide["split"] == "test", "jaad_test", j_slide["split"])
    p_slide["event_id"] = p_slide["event_id"] + 100_000
    p_slide["domain_tag"] = np.full(len(p_slide["split"]), "pie_test")
    return {k: np.concatenate([j_slide[k], p_slide[k], u_jval[k], u_jte[k], u_pie[k]], axis=0) for k in j_slide}


def _score_events_with_private_rows(scores_sub: np.ndarray, thr_arr: np.ndarray, slide_ds: dict[str, np.ndarray], mask: np.ndarray) -> dict:
    neg_m = slide_ds["is_neg"][mask]
    eid_m, cls_m, tau_m = slide_ds["event_id"][mask], slide_ds["event_cls"][mask], slide_ds["tau_s"][mask]
    t0_m, fon_m, freap_m = slide_ds["t0_30hz"][mask], slide_ds["f_onset_30hz"][mask], slide_ds["f_reappear_30hz"][mask]
    occ_m, vid_m, pid_m = slide_ds["occ_at_t0"][mask], slide_ds["vid"][mask], slide_ds["pid"][mask]
    strict_m = slide_ds["is_deocc_strict_recovered"][mask] & (~neg_m)
    th2 = np.broadcast_to(np.asarray(thr_arr, dtype=np.float64), scores_sub.shape)
    by_cls = {}
    for ci, cn in enumerate(("Start", "Stop", "Cross")):
        fp_cnt = int((scores_sub[neg_m, ci] >= th2[neg_m, ci]).sum())
        eids = sorted(set(eid_m[strict_m & (cls_m == ci)].tolist()))
        ev_rows = []
        for eid in eids:
            me = eid_m == eid
            idx_e = np.flatnonzero(me)[np.argsort(t0_m[me])]
            f_on, f_reap = int(fon_m[idx_e[0]]), int(freap_m[idx_e[0]])
            fired_j = [int(j) for j in idx_e if tau_m[j] <= 1e-9 and scores_sub[j, ci] >= th2[j, ci]]
            jf = fired_j[0] if fired_j else None
            ff = int(t0_m[jf]) if jf is not None else None
            ocf = str(occ_m[jf]) if jf is not None else None
            strict_ok = (ff is not None) and (f_reap <= ff < f_on) and (ocf == "none")
            lead_ms = float((f_on - ff) * (1000.0 / 30.0)) if strict_ok else 0.0
            ev_rows.append({
                "event_id": int(eid), "video_id": str(vid_m[idx_e[0]]), "ped_id": str(pid_m[idx_e[0]]),
                "hit_up_to_onset_detection": bool(ff is not None),
                "hit_strict_post_reappear_pre_onset": bool(strict_ok),
                "strict_visible_pre_lead_ms": round(lead_ms, 2),
            })
        v_leads = [r["strict_visible_pre_lead_ms"] for r in ev_rows if r["hit_strict_post_reappear_pre_onset"]]
        by_cls[cn] = {
            "mean_threshold": float(th2[:, ci].mean()), "n_test_neg": int(neg_m.sum()), "test_fp_count": fp_cnt,
            "realized_test_fpr": float(fp_cnt / max(int(neg_m.sum()), 1)), "n_strict_deocc_events": len(eids),
            "n_event_videos": len({r["video_id"] for r in ev_rows}),
            "strict_post_reappear_pre_onset_hits": sum(int(r["hit_strict_post_reappear_pre_onset"]) for r in ev_rows),
            "strict_post_reappear_pre_onset_recall": float(sum(int(r["hit_strict_post_reappear_pre_onset"]) for r in ev_rows) / max(len(eids), 1)),
            "strict_post_reappear_own_mean_lead_ms": float(np.mean(v_leads)) if v_leads else 0.0,
            "up_to_onset_detection_hits": sum(int(r["hit_up_to_onset_detection"]) for r in ev_rows),
            "events": ev_rows,
        }
    return by_cls


def _dual_unit_tests(res_map: dict, mb: str, ma: str) -> dict:
    out = {}
    for cn in ("Start", "Stop", "Cross"):
        eb, ea = res_map[mb][cn]["events"], res_map[ma][cn]["events"]
        vids = np.array([r["video_id"] for r in eb])
        hb_s = np.array([r["hit_strict_post_reappear_pre_onset"] for r in eb], bool)
        ha_s = np.array([r["hit_strict_post_reappear_pre_onset"] for r in ea], bool)
        hb_u = np.array([r["hit_up_to_onset_detection"] for r in eb], bool)
        ha_u = np.array([r["hit_up_to_onset_detection"] for r in ea], bool)
        out[cn] = {
            "strict_post_reappear_pre_onset": {
                **exact_mcnemar_two_sided_p(hb_s, ha_s),
                **exact_video_signflip_two_sided_p(vids, hb_s, ha_s),
            },
            "up_to_onset_detection": {
                **exact_mcnemar_two_sided_p(hb_u, ha_u),
                **exact_video_signflip_two_sided_p(vids, hb_u, ha_u),
            },
        }
    return out


def strip_public_events(obj):
    if isinstance(obj, dict):
        return {k: strip_public_events(v) for k, v in obj.items() if k != "events"}
    if isinstance(obj, list):
        return [strip_public_events(x) for x in obj]
    return obj


def evaluate_dashcam_alarms_wave39(slide_ds: dict[str, np.ndarray], seeds: list[int], device: torch.device) -> tuple[dict, dict]:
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
        "SameArch_NoPose_SPRT_TrainCamGate": (s_tr["M0_KinOnly_Box"] * g_tr[:, None], s_va["M0_KinOnly_Box"] * g_va[:, None], s_te["M0_KinOnly_Box"] * g_te[:, None]),
        "SPRT_Occ24_TrainCamGate": (s_tr["SPRT_Occ24"] * g_tr[:, None], s_va["SPRT_Occ24"] * g_va[:, None], s_te["SPRT_Occ24"] * g_te[:, None]),
        "SPRT_Occ24_Ungated": (s_tr["SPRT_Occ24"], s_va["SPRT_Occ24"], s_te["SPRT_Occ24"]),
        "PedGT_GraphTransformer_IV2025": (pg_tr, pg_va, pg_te),
    }
    neg_tr, neg_va = slide_ds["is_neg"][tr_m], slide_ds["is_neg"][va_m]
    spd = np.median(slide_ds["kin"][:, 1:, 4], axis=1)
    sl_tr, sl_va, sl_te = spd[tr_m] < 0.45, spd[va_m] < 0.45, spd[te_m] < 0.45
    dom_te, kin_te, vid_te, t0_te = slide_ds["domain_tag"][te_m], slide_ds["kin"][te_m], slide_ds["vid"][te_m], slide_ds["t0_30hz"][te_m]
    u_val_sub = dom_te == "u_jaad_val_5f"

    out_domains, invariance_checks = {}, {}
    for d_key, u_key in (("jaad_test", "u_jaad_test_5f"), ("pie_test", "u_pie_test_5f")):
        d_sub, u_sub = dom_te == d_key, dom_te == u_key
        full_m = slide_ds["domain_tag"] == d_key
        locked_m, lovo_m, online_m, retro_m = {}, {}, {}, {}
        max_lovo_shift, max_online_fut_shift = 0.0, 0.0
        for nm, (ptr, pva, pte) in models_probs.items():
            lg_tr = np.log(np.clip(ptr, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - ptr, 1e-6, 1.0 - 1e-6))
            lg_va = np.log(np.clip(pva, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - pva, 1e-6, 1.0 - 1e-6))
            lg_te = np.log(np.clip(pte, 1e-6, 1.0 - 1e-6) / np.clip(1.0 - pte, 1e-6, 1.0 - 1e-6))
            z_va, z_te = np.zeros_like(lg_va), np.zeros_like(lg_te)
            for m1, m2, m3 in ((sl_tr, sl_va, sl_te), (~sl_tr, ~sl_va, ~sl_te)):
                sub = lg_tr[neg_tr & m1]
                mu = sub.mean(0) if len(sub) >= 5 else lg_tr[neg_tr].mean(0)
                sd = np.maximum(sub.std(0), 0.25) if len(sub) >= 5 else np.maximum(lg_tr[neg_tr].std(0), 0.25)
                z_va[m2], z_te[m3] = (lg_va[m2] - mu) / sd, (lg_te[m3] - mu) / sd
            thr_locked = calibrate_conformal_np_thresholds(z_va[neg_va], target_fpr=0.05)
            locked_m[nm] = _score_events_with_private_rows(z_te[d_sub], thr_locked[None, :], slide_ds, full_m)

            u_thr = calibrate_unlabeled_camera_stream_thresholds(
                z_te[u_val_sub], thr_locked, kin_te[u_val_sub], g_te[u_val_sub] >= 0.5,
                z_te[u_sub], kin_te[u_sub], g_te[u_sub] >= 0.5, vid_te[u_sub], blend_strength=0.85,
            )
            v2t = {str(v): u_thr[np.flatnonzero(vid_te[u_sub] == v)[0]] for v in set(vid_te[u_sub].tolist())}
            thr_lovo = np.stack([v2t.get(str(v), thr_locked) for v in vid_te[d_sub]], axis=0)
            lovo_m[nm] = _score_events_with_private_rows(z_te[d_sub], thr_lovo, slide_ds, full_m)

            thr_on = calibrate_causal_online_past5f_thresholds(
                z_te[u_val_sub], thr_locked, kin_te[u_val_sub], g_te[u_val_sub] >= 0.5,
                z_te[u_sub], kin_te[u_sub], g_te[u_sub] >= 0.5, vid_te[u_sub], t0_te[u_sub], vid_te[d_sub], t0_te[d_sub], max_blend=0.85,
            )
            online_m[nm] = _score_events_with_private_rows(z_te[d_sub], thr_on, slide_ds, full_m)

            if nm == "SPRT_Occ24_TrainCamGate" and np.any(u_sub):
                v0 = sorted(set(vid_te[u_sub].tolist()))[0]
                m_v0 = vid_te[u_sub] == v0
                z_adv, k_adv = z_te[u_sub].copy(), kin_te[u_sub].copy()
                z_adv[m_v0] += 9999.0; k_adv[m_v0, :, 4] *= 9999.0
                u_adv = calibrate_unlabeled_camera_stream_thresholds(z_te[u_val_sub], thr_locked, kin_te[u_val_sub], g_te[u_val_sub] >= 0.5, z_adv, k_adv, g_te[u_sub] >= 0.5, vid_te[u_sub], 0.85)
                max_lovo_shift = float(np.max(np.abs(u_adv[m_v0] - u_thr[m_v0])))
                t_mid = int(np.median(t0_te[d_sub]))
                z_f, k_f = z_te[u_sub].copy(), kin_te[u_sub].copy()
                z_f[t0_te[u_sub] > t_mid] += 9999.0; k_f[t0_te[u_sub] > t_mid, :, 4] *= 9999.0
                on_f = calibrate_causal_online_past5f_thresholds(z_te[u_val_sub], thr_locked, kin_te[u_val_sub], g_te[u_val_sub] >= 0.5, z_f, k_f, g_te[u_sub] >= 0.5, vid_te[u_sub], t0_te[u_sub], vid_te[d_sub], t0_te[d_sub], 0.85)
                q_le = t0_te[d_sub] <= t_mid
                max_online_fut_shift = float(np.max(np.abs(on_f[q_le] - thr_on[q_le]))) if np.any(q_le) else 0.0

            neg_dom = slide_ds["is_neg"][full_m]
            thr_retro = calibrate_matched_fpr_thresholds(pte[d_sub][neg_dom], target_fpr=0.05)
            retro_m[nm] = _score_events_with_private_rows(pte[d_sub], thr_retro[None, :], slide_ds, full_m)

        invariance_checks[d_key] = {
            "n_causal_5f_stream_windows": int(u_sub.sum()),
            "stream_requires_future_frames": False,
            "max_heldout_video_adversarial_lovo_threshold_shift": max_lovo_shift,
            "max_future_stream_adversarial_online_threshold_shift": max_online_fut_shift,
        }
        out_domains[d_key] = {
            name_reg: {
                "models": reg_m,
                "dual_unit_tests_occ24_vs_nopose": _dual_unit_tests(reg_m, "SameArch_NoPose_SPRT_TrainCamGate", "SPRT_Occ24_TrainCamGate"),
                "dual_unit_tests_occ24_vs_pedgt": _dual_unit_tests(reg_m, "PedGT_GraphTransformer_IV2025", "SPRT_Occ24_TrainCamGate"),
                "dual_unit_tests_ungated_occ24_vs_m0": _dual_unit_tests(reg_m, "M0_KinOnly_Box", "SPRT_Occ24_Ungated"),
            }
            for name_reg, reg_m in (
                ("locked_jaad_val_np", locked_m),
                ("strict_lovo_5f_offline_domain_adapt", lovo_m),
                ("causal_online_past5f_single_video", online_m),
                ("retrospective_iso_fpr_0p050", retro_m),
            )
        }
    return out_domains, invariance_checks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", type=Path, default=Path("/tmp/w39_dashcam"))
    ap.add_argument("--seeds", type=str, default="42,1024,2025,3407,4096")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/wave39_dashcam_strict_lovo_and_online"))
    ap.add_argument("--zip-out", type=Path, default=None)
    ap.add_argument("--extract-jaad-all-only", action="store_true")
    ap.add_argument("--extract-pie-vids", type=str, default="")
    ap.add_argument("--shard-kpts-out", type=Path, default=None)
    ap.add_argument("--merge-pie-shards", type=Path, nargs="*", default=None)
    args = ap.parse_args()

    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if args.extract_jaad_all_only:
        j_all = _parse_all_ped_tracks_jaad(_fetch_url_bytes(JAAD_ZIP_URL, args.scratch_dir / "jaad2.zip"), min_boxes=5)
        _, _, j_vfb = _collect_specs_from_tracks([t for t in j_all if len(t[4]) >= 48], traj_stride=45, max_neg_per_track=999)
        j_u_vfb: dict = {}
        collect_causal_5f_stream_specs(j_all, stride=45, vid_frame_boxes=j_u_vfb, split_filter="val")
        collect_causal_5f_stream_specs(j_all, stride=45, vid_frame_boxes=j_u_vfb, split_filter="test")
        extract_jaad_rtmpose_keypoints(_merge_vfb(j_vfb, j_u_vfb), args.scratch_dir)
        return
    if args.extract_pie_vids:
        want_v = {x.strip() for x in args.extract_pie_vids.split(",") if x.strip()}
        pie_blob = _fetch_url_bytes(PIE_REPO_URL, args.scratch_dir / "pie_repo.zip")
        p_sub = []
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
                    if len(bxs) >= 5:
                        p_sub.append((vid, "test", f"{tr_i}:{pid_t}", pid_t, bxs, {}))
        _, _, p_vfb = _collect_specs_from_tracks([t for t in p_sub if len(t[4]) >= 48], traj_stride=90, max_neg_per_track=6)
        p_u_vfb: dict = {}
        collect_causal_5f_stream_specs(p_sub, stride=90, vid_frame_boxes=p_u_vfb, split_filter="test")
        km = extract_pie_set03_rtmpose_keypoints(_merge_vfb(p_vfb, p_u_vfb), args.scratch_dir)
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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    slide_ds = load_dashcam_alarms_causal_5f(args.scratch_dir)
    full_domains, inv_checks = evaluate_dashcam_alarms_wave39(slide_ds, seeds, device)

    try:
        import onnxruntime as ort
        provs = ort.get_available_providers()
    except ImportError:
        provs = []

    public_summary = {
        "experiment": "wave39_dashcam_strict_lovo_and_online",
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "ort_available_providers": provs,
        "preloaded_cuda_libs_count": len(_PRELOADED_CUDA_LIBS),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "seeds": seeds,
        "public_privacy_policy": "Aggregate metrics only; per-event dataset IDs (video_id, ped_id, event_id) stored exclusively in private_event_details.json in private archive.",
        "causal_and_lovo_invariance_checks": inv_checks,
        "dashcam_alarms": strip_public_events(full_domains),
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    sp = args.out_dir / "summary.json"
    pp = args.out_dir / "private_event_details.json"
    hp = args.out_dir / "sha256.json"
    sp.write_text(json.dumps(public_summary, indent=2), encoding="utf-8")
    pp.write_text(json.dumps({"experiment": "wave39_dashcam_private_event_details", "dashcam_alarms_with_events": full_domains}, indent=2), encoding="utf-8")
    hp.write_text(
        json.dumps(
            {
                "summary.json": hashlib.sha256(sp.read_bytes()).hexdigest(),
                "private_event_details.json": hashlib.sha256(pp.read_bytes()).hexdigest(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if args.zip_out is not None:
        args.zip_out.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(sp, arcname="summary.json")
            zf.write(pp, arcname="private_event_details.json")
            zf.write(hp, arcname="sha256.json")


if __name__ == "__main__":
    main()
