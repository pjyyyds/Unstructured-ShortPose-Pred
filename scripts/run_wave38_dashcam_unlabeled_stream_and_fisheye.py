"""Wave 38B: Zero-Label Unlabeled Camera-Stream Alarm Alignment & Fisheye-Safe Scale-Ray Trajectory (JAAD 2.0 + Blind PIE set03)."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
import torch
import torch.nn.functional as F

from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci
from scripts.run_wave23_jaad_autopose_and_isofpr_leadtime import (
    JAAD_ZIP_URL,
    SEEDS,
    VEH_ACT_MAP,
    _fetch_url_bytes,
    _jaad_post_onset_err,
    extract_jaad_rtmpose_keypoints,
)
from scripts.run_wave25_jaad_reappearance_per_event_audit import exact_mcnemar_two_sided_p
from scripts.run_wave27_jaad_cusum_and_ray_traj import fit_and_predict_wave27_sprt_arms
from scripts.run_wave28_jaad_scale_ray_neural_5seed import JAADScaleRaySplitTrajectoryNet
from scripts.run_wave36_pie_set03_blind_holdout import (
    PIE_REPO_URL,
    PIE_SET03_VIDS,
    _collect_specs_from_tracks,
    _materialize_dashcam_tensors,
    _pie_obd_to_veh_map,
    extract_pie_set03_rtmpose_keypoints,
    fit_and_predict_pedgt_action_5seed,
)
from src.models.apa_precursor_leadtime import calibrate_matched_fpr_thresholds
from src.models.dashcam_unlabeled_stream_and_fisheye import (
    JAADFisheyeSafeScaleRayNet,
    calibrate_unlabeled_camera_stream_thresholds,
    compute_fisheye_eccentricity_pose_gate,
)
from src.models.jaad_full17_reappear_models import calibrate_conformal_np_thresholds, kpts5_to_full17_split_autopose
from src.models.jaad_occ_aware_alarms import (
    fit_train_camera_unoccluded_classifier,
    kpts5_to_occ_aware_full17_autopose,
    predict_camera_unoccluded_mask,
)
from src.models.pedgt_baseline import PedGTTrajectoryNet, build_pedgt_joint_and_box_Sequence
from src.models.ray_kalman_and_cusum import calibrate_ray_kalman_params
from src.models.rimm_ah_scpa import compute_weiszfeld_geometric_median


def _materialize_uniform_stream_and_boxes(traj_specs: list, stride: int, kpt_map: dict, tag: str) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Extract raw pixel boxes5 for trajectory windows + 100% clock-uniform unlabeled stream (zero GT labels!)."""
    z17 = np.zeros((17, 3), dtype=np.float32)
    bx_traj_l = []
    sk_l, sp20_l, sq4_l, sp24_l, sq6_l, sc8_l, pj_l, pb_l, sv_l, svid_l = ([] for _ in range(10))
    for vid, sp, trk_k, pid_t, boxes, veh_map, f_min, s_raw, req in traj_specs:
        hr = req[:5]
        bx5 = np.array([[boxes[rf]["fcx"], boxes[rf]["fby"], boxes[rf]["w"], boxes[rf]["h"]] for rf in hr], dtype=np.float32)
        bx_traj_l.append(bx5)
        if (s_raw - f_min) % stride != 0:
            continue  # Strictly uniform frame-clock stream only (excludes de-occ-conditioned starts!)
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
        pj_l.append(pj); pb_l.append(pb); sv_l.append(vh3); svid_l.append(vid)
    n_u = len(sk_l)
    u_d = {
        "kin": np.asarray(sk_l, dtype=np.float32), "auto_pose20": np.asarray(sp20_l, dtype=np.float32),
        "auto_q4": np.asarray(sq4_l, dtype=np.float32), "auto_pose24": np.asarray(sp24_l, dtype=np.float32),
        "auto_q6": np.asarray(sq6_l, dtype=np.float32), "cam_occ8": np.asarray(sc8_l, dtype=np.float32),
        "pedgt_j": np.asarray(pj_l, dtype=np.float32), "pedgt_b": np.asarray(pb_l, dtype=np.float32),
        "veh": np.asarray(sv_l, dtype=np.float32), "y": np.zeros((n_u, 3), dtype=np.float32),
        "tau_s": np.zeros(n_u, dtype=np.float64), "event_id": np.full(n_u, -1, dtype=np.int64),
        "event_cls": np.full(n_u, -1, dtype=np.int64), "is_neg": np.zeros(n_u, dtype=bool),
        "is_deocc_strict_recovered": np.zeros(n_u, dtype=bool), "vid": np.asarray(svid_l),
        "pid": np.full(n_u, ""), "t0_30hz": np.zeros(n_u, dtype=np.int64),
        "f_onset_30hz": np.zeros(n_u, dtype=np.int64), "f_reappear_30hz": np.zeros(n_u, dtype=np.int64),
        "occ_at_t0": np.full(n_u, "unlabeled"), "split": np.full(n_u, "test"), "domain_tag": np.full(n_u, tag),
    }
    return np.asarray(bx_traj_l, dtype=np.float32), u_d


def _parse_jaad_tracks(jaad_blob: bytes) -> list[tuple]:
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
                if len(boxes) >= 48:
                    j_tracks.append((vid, sp, f"{tr_i}:{pid_t}", pid_t, boxes, veh_map))
    return j_tracks


def load_jaad_all_and_pie_blind(scratch_dir: Path) -> tuple[dict, dict]:
    j_tracks = _parse_jaad_tracks(_fetch_url_bytes(JAAD_ZIP_URL, scratch_dir / "jaad2.zip"))

    pie_blob = _fetch_url_bytes(PIE_REPO_URL, scratch_dir / "pie_repo.zip")
    p_tracks = []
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
                if len(boxes) >= 48:
                    p_tracks.append((vid, "test", f"{tr_i}:{pid_t}", pid_t, boxes, veh_map))

    j_tr_sp, j_sl_sp, j_vfb = _collect_specs_from_tracks(j_tracks, traj_stride=45, max_neg_per_track=999)
    p_tr_sp, p_sl_sp, p_vfb = _collect_specs_from_tracks(p_tracks, traj_stride=90, max_neg_per_track=6)
    j_kpts = extract_jaad_rtmpose_keypoints(j_vfb, scratch_dir)
    p_kpts = extract_pie_set03_rtmpose_keypoints(p_vfb, scratch_dir)

    j_traj, j_slide = _materialize_dashcam_tensors(j_tr_sp, j_sl_sp, j_kpts)
    p_traj, p_slide = _materialize_dashcam_tensors(p_tr_sp, p_sl_sp, p_kpts)
    j_bx5, _ = _materialize_uniform_stream_and_boxes(j_tr_sp, 45, j_kpts, "u_jaad_all")
    p_bx5, u_pie = _materialize_uniform_stream_and_boxes(p_tr_sp, 90, p_kpts, "u_pie_test")
    _, u_jval = _materialize_uniform_stream_and_boxes([s for s in j_tr_sp if s[1] == "val"], 45, j_kpts, "u_jaad_val")
    _, u_jte = _materialize_uniform_stream_and_boxes([s for s in j_tr_sp if s[1] == "test"], 45, j_kpts, "u_jaad_test")

    j_traj["boxes5"], p_traj["boxes5"] = j_bx5, p_bx5
    j_traj["domain_tag"] = np.where(j_traj["split"] == "test", "jaad_test", j_traj["split"])
    p_traj["domain_tag"] = np.full(len(p_traj["split"]), "pie_test")
    j_slide["domain_tag"] = np.where(j_slide["split"] == "test", "jaad_test", j_slide["split"])
    p_slide["event_id"] = p_slide["event_id"] + 100_000
    p_slide["domain_tag"] = np.full(len(p_slide["split"]), "pie_test")

    traj_all = {k: np.concatenate([j_traj[k], p_traj[k]], axis=0) for k in j_traj}
    slide_all = {k: np.concatenate([j_slide[k], p_slide[k], u_jval[k], u_jte[k], u_pie[k]], axis=0) for k in j_slide}
    return traj_all, slide_all


def _score_events_sample_thr(scores_sub: np.ndarray, thr_arr: np.ndarray, slide_ds: dict[str, np.ndarray], mask: np.ndarray) -> dict:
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
            "strict_post_reappear_pre_onset_hits": sum(int(r["hit_strict_post_reappear_pre_onset"]) for r in ev_rows),
            "strict_post_reappear_pre_onset_recall": float(sum(int(r["hit_strict_post_reappear_pre_onset"]) for r in ev_rows) / max(len(eids), 1)),
            "strict_post_reappear_own_mean_lead_ms": float(np.mean(v_leads)) if v_leads else 0.0,
            "up_to_onset_detection_hits": sum(int(r["hit_up_to_onset_detection"]) for r in ev_rows),
            "events": ev_rows,
        }
    return by_cls


def evaluate_dashcam_alarms_wave38(slide_ds: dict[str, np.ndarray], seeds: list[int], device: torch.device) -> dict:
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
    dom_te, kin_te, vid_te = slide_ds["domain_tag"][te_m], slide_ds["kin"][te_m], slide_ds["vid"][te_m]
    u_val_sub = dom_te == "u_jaad_val"

    def _mcnemar_pair(res_map: dict, mb: str, ma: str) -> dict:
        return {
            cn: {
                "strict_post_reappear_pre_onset": exact_mcnemar_two_sided_p(
                    np.array([r["hit_strict_post_reappear_pre_onset"] for r in res_map[mb][cn]["events"]], bool),
                    np.array([r["hit_strict_post_reappear_pre_onset"] for r in res_map[ma][cn]["events"]], bool),
                ),
                "up_to_onset_detection": exact_mcnemar_two_sided_p(
                    np.array([r["hit_up_to_onset_detection"] for r in res_map[mb][cn]["events"]], bool),
                    np.array([r["hit_up_to_onset_detection"] for r in res_map[ma][cn]["events"]], bool),
                ),
            }
            for cn in ("Start", "Stop", "Cross")
        }

    out_domains = {}
    for d_key, u_key in (("jaad_test", "u_jaad_test"), ("pie_test", "u_pie_test")):
        d_sub, u_sub = dom_te == d_key, dom_te == u_key
        full_m = slide_ds["domain_tag"] == d_key
        locked_m, aligned_m, retro_m = {}, {}, {}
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
            locked_m[nm] = _score_events_sample_thr(z_te[d_sub], thr_locked[None, :], slide_ds, full_m)

            u_thr = calibrate_unlabeled_camera_stream_thresholds(
                z_te[u_val_sub], thr_locked, kin_te[u_val_sub], g_te[u_val_sub] >= 0.5,
                z_te[u_sub], kin_te[u_sub], g_te[u_sub] >= 0.5, vid_te[u_sub], blend_strength=0.85,
            )
            v2t = {str(v): u_thr[np.flatnonzero(vid_te[u_sub] == v)[0]] for v in set(vid_te[u_sub].tolist())}
            thr_dom = np.stack([v2t.get(str(v), thr_locked) for v in vid_te[d_sub]], axis=0)
            aligned_m[nm] = _score_events_sample_thr(z_te[d_sub], thr_dom, slide_ds, full_m)

            neg_dom = slide_ds["is_neg"][full_m]
            thr_retro = calibrate_matched_fpr_thresholds(pte[d_sub][neg_dom], target_fpr=0.05)
            retro_m[nm] = _score_events_sample_thr(pte[d_sub], thr_retro[None, :], slide_ds, full_m)
        out_domains[d_key] = {
            "locked_jaad_val_np": {"models": locked_m, "paired_mcnemar_occ24_vs_nopose": _mcnemar_pair(locked_m, "SameArch_NoPose_SPRT_TrainCamGate", "SPRT_Occ24_TrainCamGate"), "paired_mcnemar_occ24_vs_pedgt": _mcnemar_pair(locked_m, "PedGT_GraphTransformer_IV2025", "SPRT_Occ24_TrainCamGate")},
            "zero_label_unlabeled_stream_aligned": {"models": aligned_m, "paired_mcnemar_occ24_vs_nopose": _mcnemar_pair(aligned_m, "SameArch_NoPose_SPRT_TrainCamGate", "SPRT_Occ24_TrainCamGate"), "paired_mcnemar_occ24_vs_pedgt": _mcnemar_pair(aligned_m, "PedGT_GraphTransformer_IV2025", "SPRT_Occ24_TrainCamGate")},
            "retrospective_iso_fpr_0p050": {"models": retro_m},
        }
    return out_domains


def _per_video_fisheye_gate(boxes5: np.ndarray, vids: np.ndarray) -> np.ndarray:
    out = np.ones(len(boxes5), dtype=np.float32)
    for v in set(vids.tolist()):
        m = vids == v
        mx = float(np.max(boxes5[m, :, 0] + 0.5 * boxes5[m, :, 2]))
        w_img = 1920.0 if mx > 1300.0 else 1280.0
        out[m] = compute_fisheye_eccentricity_pose_gate(boxes5[m], img_width=w_img).astype(np.float32)
    return out


def evaluate_dashcam_trajectories_wave38(jd: dict[str, np.ndarray], seeds: list[int], device: torch.device) -> dict:
    dtag = jd["domain_tag"]
    tr, va = np.flatnonzero(dtag == "train"), np.flatnonzero(dtag == "val")
    te = np.flatnonzero(np.isin(dtag, ("jaad_test", "pie_test")))
    trva = np.concatenate([tr, va])
    n = len(dtag)
    ht, tt = torch.from_numpy(jd["hist"]).to(device), torch.from_numpy(jd["truth"]).to(device)
    dt_all = torch.full((n, 4), 0.1, dtype=torch.float64, device=device)
    ft_all = torch.arange(1, 21, dtype=torch.float64, device=device)[None].expand(n, -1) * 0.1
    jac = torch.zeros((n, 5, 2, 2), dtype=torch.float64, device=device)
    jac[:, :, 0, 0] = 0.010; jac[:, :, 1, 1] = 0.028
    bh_rel = 100.0 + torch.cumsum(torch.from_numpy(jd["veh5"][:, :, 1]).double().to(device) * 10.0, dim=1)
    ank_c = torch.from_numpy(jd["auto_q4"][:, 1:2]).double().expand(n, 5).to(device)
    fg_all = torch.from_numpy(_per_video_fisheye_gate(jd["boxes5"], jd["vid"])).to(device)
    trva_g, tr_t, va_t, te_t = (torch.from_numpy(x).to(device) for x in (trva, tr, va, te))
    rcfg = calibrate_ray_kalman_params(ht[trva_g], dt_all[trva_g], ft_all[trva_g], tt[trva_g], jac_src=jac[trva_g], bbox_h_src=bh_rel[trva_g], ank_conf_src=ank_c[trva_g], d_ref=0.25)

    vt = torch.from_numpy(jd["veh5"]).to(device)
    pt, qt = torch.from_numpy(jd["auto_pose20"]).to(device), torch.from_numpy(jd["auto_q4"]).to(device)
    jt, bt = torch.from_numpy(jd["pedgt_j"]).to(device), torch.from_numpy(jd["pedgt_b"]).to(device)
    yat, vat = torch.from_numpy(jd["y_act"]).to(device), torch.from_numpy(jd["v_act"]).to(device)
    pw_c = ((vat[tr_t].float().sum(0) - yat[tr_t].float().sum(0)) / yat[tr_t].float().sum(0).clamp_min(1.0)).clamp(1.0, 12.0)

    m_names = (
        "J28_SameArch_NoPose_Veh", "J28_AutoPose17_ScaleRay_Veh", "PedGT_GraphTransformer_TrajHead",
        "J38_FisheyeSafe_NoPose_SWA", "J38_FisheyeSafe_AlwaysPose_SWA",
        "J38_FisheyeSafe_AutoPose17_SWA", "J38_FisheyeSafe_BayesL1_GeoMed",
    )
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
                    ib = tr_t[b.to(device)]; opt.zero_grad(set_to_none=True)
                    o = net(ht[ib], pt[ib], qt[ib], vt[ib], jac[ib], bh_rel[ib], ank_c[ib])
                    dk = torch.linalg.vector_norm(o["paths"] - tt[ib][:, None], dim=-1)
                    l0 = (torch.sqrt(dk[:, 0].square() + 0.0025) - 0.05).mean()
                    lm = dk[:, 1:].mean(-1).amin(1).mean()
                    bce = F.binary_cross_entropy_with_logits(o["act_logits"], yat[ib].float(), pos_weight=pw_c, reduction="none")
                    lac = ((bce * vat[ib].float()).sum(1) / vat[ib].float().sum(1).clamp_min(1.0)).mean().double()
                    (l0 + 0.35 * lm + 0.25 * lac).backward(); opt.step()
                net.eval()
                with torch.inference_mode():
                    vl = float(torch.linalg.vector_norm(net(ht[va_t], pt[va_t], qt[va_t], vt[va_t], jac[va_t], bh_rel[va_t], ank_c[va_t])["paths"][:, 0] - tt[va_t], dim=-1).mean().item())
                    if vl < best_vl:
                        best_vl, best_sd = vl, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if best_sd is not None:
                net.load_state_dict(best_sd)
            net.eval()
            with torch.inference_mode():
                err_s[nm][si] = _jaad_post_onset_err(net(ht[te_t], pt[te_t], qt[te_t], vt[te_t], jac[te_t], bh_rel[te_t], ank_c[te_t])["paths"][:, 0].cpu().numpy(), jd["truth"][te], jd["onset"][te])

        torch.manual_seed(sd + 311)
        fnet = JAADFisheyeSafeScaleRayNet(20, 4, True, True, rcfg).to(device)
        fopt = torch.optim.AdamW(fnet.parameters(), lr=2.0e-3, weight_decay=2.5e-4)
        fsch = torch.optim.lr_scheduler.CosineAnnealingLR(fopt, T_max=30, eta_min=2.5e-4)
        fgen = torch.Generator().manual_seed(sd + 433)
        top_ckpts: list[tuple[float, dict]] = []
        for _ in range(30):
            fnet.train()
            for b in torch.randperm(len(tr_t), generator=fgen).split(64):
                ib = tr_t[b.to(device)]; fopt.zero_grad(set_to_none=True)
                o = fnet(ht[ib], pt[ib], qt[ib], vt[ib], jac[ib], bh_rel[ib], ank_c[ib], fisheye_gate=fg_all[ib])
                dk = torch.linalg.vector_norm(o["paths"] - tt[ib][:, None], dim=-1)
                c0 = torch.sqrt(dk[:, 0].square() + 0.0025) - 0.05
                l0 = 0.85 * c0.mean() + 0.15 * c0[:, -1].mean()
                lm = dk[:, 1:].mean(-1).amin(1).mean()
                cls_l = -((-dk.detach().mean(-1) / 0.12).softmax(1).float() * o["logits"].log_softmax(1)).sum(1).mean().double()
                bce = F.binary_cross_entropy_with_logits(o["act_logits"], yat[ib].float(), pos_weight=pw_c, reduction="none")
                lac = ((bce * vat[ib].float()).sum(1) / vat[ib].float().sum(1).clamp_min(1.0)).mean().double()
                (l0 + 0.35 * lm + 0.12 * cls_l + 0.25 * lac).backward()
                torch.nn.utils.clip_grad_norm_(fnet.parameters(), 2.0); fopt.step()
            fsch.step(); fnet.eval()
            with torch.inference_mode():
                vl = float(torch.linalg.vector_norm(fnet(ht[va_t], pt[va_t], qt[va_t], vt[va_t], jac[va_t], bh_rel[va_t], ank_c[va_t], fisheye_gate=fg_all[va_t])["paths"][:, 0] - tt[va_t], dim=-1).mean().item())
                top_ckpts.append((vl, {k: v.detach().cpu().clone() for k, v in fnet.state_dict().items()}))
                top_ckpts = sorted(top_ckpts, key=lambda x: x[0])[:5]
        swa_sd = {k: sum(ck[k] for _, ck in top_ckpts) / float(len(top_ckpts)) for k in top_ckpts[0][1]}
        fnet.load_state_dict(swa_sd); fnet.eval()
        with torch.inference_mode():
            p_np38 = fnet(ht[te_t], pt[te_t], qt[te_t], vt[te_t], jac[te_t], bh_rel[te_t], ank_c[te_t], pose_scale=0.0)["paths"][:, 0].cpu().numpy()
            p_al38 = fnet(ht[te_t], pt[te_t], qt[te_t], vt[te_t], jac[te_t], bh_rel[te_t], ank_c[te_t], fisheye_gate=None, pose_scale=1.0)["paths"][:, 0].cpu().numpy()
            of38 = fnet(ht[te_t], pt[te_t], qt[te_t], vt[te_t], jac[te_t], bh_rel[te_t], ank_c[te_t], fisheye_gate=fg_all[te_t], pose_scale=1.0)
            p_fs38 = of38["paths"][:, 0].cpu().numpy()
            p_gm38 = compute_weiszfeld_geometric_median(of38["paths"].cpu().numpy(), of38["logits"].cpu().numpy())
        err_s["J38_FisheyeSafe_NoPose_SWA"][si] = _jaad_post_onset_err(p_np38, jd["truth"][te], jd["onset"][te])
        err_s["J38_FisheyeSafe_AlwaysPose_SWA"][si] = _jaad_post_onset_err(p_al38, jd["truth"][te], jd["onset"][te])
        err_s["J38_FisheyeSafe_AutoPose17_SWA"][si] = _jaad_post_onset_err(p_fs38, jd["truth"][te], jd["onset"][te])
        err_s["J38_FisheyeSafe_BayesL1_GeoMed"][si] = _jaad_post_onset_err(p_gm38, jd["truth"][te], jd["onset"][te])

        torch.manual_seed(sd + 613)
        pnet = PedGTTrajectoryNet(d_model=64, nhead=4, fut_steps=20).to(device)
        popt = torch.optim.AdamW(pnet.parameters(), lr=1.8e-3, weight_decay=2.5e-4)
        pgen = torch.Generator().manual_seed(sd + 811)
        bsd, bvl = None, 1e9
        for _ in range(26):
            pnet.train()
            for b in torch.randperm(len(tr_t), generator=pgen).split(64):
                ib = tr_t[b.to(device)]; popt.zero_grad(set_to_none=True)
                dk = torch.linalg.vector_norm(pnet(ht[ib], jt[ib], bt[ib], vt[ib])["paths"] - tt[ib][:, None], dim=-1)
                ((torch.sqrt(dk[:, 0].square() + 0.0025) - 0.05).mean() + 0.35 * dk[:, 1:].mean(-1).amin(1).mean()).backward()
                popt.step()
            pnet.eval()
            with torch.inference_mode():
                vl = float(torch.linalg.vector_norm(pnet(ht[va_t], jt[va_t], bt[va_t], vt[va_t])["paths"][:, 0] - tt[va_t], dim=-1).mean().item())
                if vl < bvl:
                    bvl, bsd = vl, {k: v.detach().cpu().clone() for k, v in pnet.state_dict().items()}
        if bsd is not None:
            pnet.load_state_dict(bsd)
        pnet.eval()
        with torch.inference_mode():
            err_s["PedGT_GraphTransformer_TrajHead"][si] = _jaad_post_onset_err(pnet(ht[te_t], jt[te_t], bt[te_t], vt[te_t])["paths"][:, 0].cpu().numpy(), jd["truth"][te], jd["onset"][te])

    em = {nm: err_s[nm].mean(0) for nm in m_names}
    t_s = np.arange(1, 21, dtype=np.float64)[None, :, None] * 0.1
    err_cv_te = _jaad_post_onset_err(((jd["hist"][te, -1:] - jd["hist"][te, -2:-1]) / 0.1) * t_s, jd["truth"][te], jd["onset"][te])
    dom_te, vid_te = jd["domain_tag"][te], jd["vid"][te]
    s5_te, trn_te, ld_te = jd["strict_5f_deocc"][te], jd["turn_lateral_maneuvers"][te], jd["strict_deocc_lowdisp_lt0p25_bh"][te]
    _r4 = lambda a4, m: {"ade_2s": float(a4[m, 0].mean()), "fde_2s": float(a4[m, 1].mean()), "post_0p5s": float(a4[m, 2].mean()), "post_1p0s": float(a4[m, 3].mean())}

    out_dom = {}
    for dk_name in ("jaad_test", "pie_test"):
        dm = dom_te == dk_name
        strata = {
            "all_windows": dm,
            "strict_5frame_deoccluded": dm & s5_te,
            "turn_lateral_maneuvers_all": dm & trn_te,
            "deoccluded_turn_lateral_maneuvers": dm & s5_te & trn_te,
            "strict_deocc_lowdisp_lt0p25_bh": dm & ld_te,
        }
        st_out = {}
        for sk, sm in strata.items():
            if int(sm.sum()) < 3:
                continue
            st_out[sk] = {
                "n_windows": int(sm.sum()), "n_videos": len(set(vid_te[sm].tolist())),
                "models": {"Last2_CV": _r4(err_cv_te, sm), **{nm: _r4(em[nm], sm) for nm in m_names}},
                "paired_video_ci": {
                    "j38_fisheye_pose_minus_j38_nopose": _loc_bootstrap_ci(em["J38_FisheyeSafe_AutoPose17_SWA"][sm, :2] - em["J38_FisheyeSafe_NoPose_SWA"][sm, :2], vid_te[sm]),
                    "j38_fisheye_pose_minus_j28_pose": _loc_bootstrap_ci(em["J38_FisheyeSafe_AutoPose17_SWA"][sm, :2] - em["J28_AutoPose17_ScaleRay_Veh"][sm, :2], vid_te[sm]),
                    "j38_fisheye_pose_minus_CV": _loc_bootstrap_ci(em["J38_FisheyeSafe_AutoPose17_SWA"][sm, :2] - err_cv_te[sm, :2], vid_te[sm]),
                    "j38_fisheye_pose_minus_pedgt": _loc_bootstrap_ci(em["J38_FisheyeSafe_AutoPose17_SWA"][sm, :2] - em["PedGT_GraphTransformer_TrajHead"][sm, :2], vid_te[sm]),
                    "j38_bayes_l1_geomed_minus_CV": _loc_bootstrap_ci(em["J38_FisheyeSafe_BayesL1_GeoMed"][sm, :2] - err_cv_te[sm, :2], vid_te[sm]),
                },
            }
        out_dom[dk_name] = {"n_windows": int(dm.sum()), "strata": st_out}
    return {"n_jaad_train": int(len(tr)), "n_jaad_val": int(len(va)), "domains": out_dom}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--prereg-json", type=Path, default=Path("data/annotations/wave36_blind_holdout_preregistration.json"))
    ap.add_argument("--zip-path", type=Path, default=Path("wave38_dashcam_unlabeled_stream_and_fisheye.zip"))
    ap.add_argument("--extract-jaad-all-only", action="store_true")
    ap.add_argument("--extract-pie-vids", type=str, default="")
    ap.add_argument("--shard-kpts-out", type=Path, default=None)
    ap.add_argument("--merge-pie-shards", type=Path, nargs="*", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    if args.extract_jaad_all_only:
        j_tracks = _parse_jaad_tracks(_fetch_url_bytes(JAAD_ZIP_URL, args.scratch_dir / "jaad2.zip"))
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
    traj_all, slide_all = load_jaad_all_and_pie_blind(args.scratch_dir)
    alarms_res = evaluate_dashcam_alarms_wave38(slide_all, list(SEEDS), device)
    traj_res = evaluate_dashcam_trajectories_wave38(traj_all, list(SEEDS), device)
    summary = {
        "wave": "wave38_dashcam_unlabeled_stream_and_fisheye_5seed",
        "preregistration_sha256": prereg_sha,
        "dashcam_action_early_warning": alarms_res,
        "dashcam_scale_ray_trajectory": traj_res,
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
