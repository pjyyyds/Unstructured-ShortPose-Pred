"""Wave 35B: JAAD 2.0 Pure-Camera Occlusion Gates, Single-Leg Pendular Precursors, & Mondrian Video-OOF NP Conformal."""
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

from scripts.run_wave23_jaad_autopose_and_isofpr_leadtime import (
    JAAD_ZIP_URL,
    SEEDS,
    TAUS_10HZ,
    VEH_ACT_MAP,
    _fetch_url_bytes,
    _kpts5_to_autopose,
    extract_jaad_rtmpose_keypoints,
)
from scripts.run_wave25_jaad_reappearance_per_event_audit import (
    audit_per_event_timestamps_and_visible_alarms,
    exact_mcnemar_two_sided_p,
    extract_jaad_slide_reappearance_metadata,
)
from scripts.run_wave26_jaad_full17_reappear_and_conformal_fpr import (
    audit_np_conformal_fpr_stability,
    fit_and_predict_wave26_lead_arms,
)
from scripts.run_wave27_jaad_cusum_and_ray_traj import (
    JAADIntra5FSPRTPrecursorNet,
    apply_symmetric_visibility_gate,
    fit_and_predict_wave27_sprt_arms,
)
from src.models.jaad_full17_reappear_models import (
    JAADPostReappearPrecursorNet,
    calibrate_conformal_np_thresholds,
    kpts5_to_full17_split_autopose,
)
from src.models.jaad_occ_aware_alarms import (
    compute_mondrian_ego_nonconformity,
    compute_zero_label_anatomical_vis_mask,
    fit_train_camera_unoccluded_classifier,
    kpts5_to_occ_aware_full17_autopose,
    predict_camera_unoccluded_mask,
)


def build_jaad2_wave35_slide_cohort(scratch_dir: Path) -> dict:
    """Build JAAD 2.0 sliding-window cohort with BOTH Wave-26 (20D) and Wave-35 (24D + 8D pure-camera occ) features."""
    jaad_zip = scratch_dir / "jaad2.zip"
    blob = _fetch_url_bytes(JAAD_ZIP_URL, jaad_zip)
    splits: dict[str, str] = {}
    parsed_tracks = []
    vid_frame_boxes: dict[str, dict[int, dict[str, tuple[float, float, float, float]]]] = {}

    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        pfx = "JAAD-JAAD_2.0/"
        for sp in ("train", "val", "test"):
            for vid in zf.read(f"{pfx}split_ids/default/{sp}.txt").decode("utf-8").splitlines():
                if vid.strip():
                    splits[vid.strip()] = sp
        for af in sorted(n for n in zf.namelist() if n.startswith(f"{pfx}annotations/video_") and n.endswith(".xml")):
            vid = Path(af).stem
            sp = splits.get(vid, "train")
            root = ET.fromstring(zf.read(af))
            app_name = f"{pfx}annotations_appearance/{vid}_appearance.xml"
            pose_map: dict[tuple[str, int], np.ndarray] = {}
            if app_name in zf.namelist():
                for tr in ET.fromstring(zf.read(app_name)).findall(".//track"):
                    pa = tr.attrib.get("id", "")
                    for bx in tr.findall("box"):
                        pose_map[(pa, int(bx.attrib["frame"]))] = np.array([
                            float(bx.attrib.get("pose_front", "0")), float(bx.attrib.get("pose_back", "0")),
                            float(bx.attrib.get("pose_left", "0")), float(bx.attrib.get("pose_right", "0")),
                        ], dtype=np.float32)
            veh_name = f"{pfx}annotations_vehicle/{vid}_vehicle.xml"
            veh_map: dict[int, float] = {}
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
                        "look": 1.0 if at.get("look", "") == "looking" else 0.0,
                        "gest": 0.0 if at.get("hand_gesture", "__undefined__") == "__undefined__" else 1.0,
                        "nod": 1.0 if at.get("nod", "__undefined__") == "nodding" else 0.0,
                        "cross": 1.0 if at.get("cross", "") == "crossing" else 0.0,
                    }
                if len(boxes) >= 48:
                    parsed_tracks.append((vid, sp, f"{tr_i}:{pid_t}", pid_t, boxes, pose_map, veh_map))

    slide_specs = []
    ev_counter = 0

    def _reg(vid: str, trk_k: str, boxes: dict[int, dict], h_r: list[int]) -> None:
        vd = vid_frame_boxes.setdefault(vid, {})
        for rf in h_r:
            b = boxes[rf]
            vd.setdefault(rf, {})[trk_k] = (b["fcx"], b["cy"], b["w"], b["h"])

    for vid, sp, trk_k, pid_t, boxes, pose_map, veh_map in parsed_tracks:
        frs = sorted(boxes)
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
                    slide_specs.append((vid, sp, trk_k, pid_t, boxes, pose_map, veh_map, t0_r, hr, c_id, 0.1 * st, eid, False, f_on))
        if not evs:
            for f_neg in frs[18:-24:45]:
                wv = {boxes[rf]["walk"] for rf in frs if abs(rf - f_neg) <= 54}
                cv_s = {boxes[rf]["cross"] for rf in frs if abs(rf - f_neg) <= 54}
                hr = [f_neg - 3 * (4 - j) for j in range(5)]
                if len(wv) == 1 and len(cv_s) == 1 and all(rf in boxes for rf in hr):
                    _reg(vid, trk_k, boxes, hr)
                    eid = ev_counter; ev_counter += 1
                    slide_specs.append((vid, sp, trk_k, pid_t, boxes, pose_map, veh_map, f_neg, hr, -1, 0.0, eid, True, f_neg))

    vfb_list = {v: {f: list(d.items()) for f, d in fd.items()} for v, fd in vid_frame_boxes.items()}
    kpt_map = extract_jaad_rtmpose_keypoints(vfb_list, scratch_dir)
    z17 = np.zeros((17, 3), dtype=np.float32)

    sk_l, sp12_l, sq2_l, sp20_l, sq4_l, sp24_l, sq6_l, sc8_l, sh_l, sqh_l, sv_l, sdh_l = ([] for _ in range(12))
    sy_l, stau_l, seid_l, secls_l, sneg_l, sdeocc_b_l, sdeocc_s_l, svid_l, ssp_l = ([] for _ in range(9))
    for vid, sp, trk_k, pid_t, boxes, pose_map, veh_map, t0_r, hr, c_id, tau_v, eid, is_neg, f_on in slide_specs:
        href = max(float(np.median([boxes[rf]["h"] for rf in hr])), 25.0)
        xy = np.array([[(boxes[rf]["fcx"] - boxes[t0_r]["fcx"]) / href, (boxes[rf]["fby"] - boxes[t0_r]["fby"]) / href] for rf in hr], dtype=np.float32)
        vel = np.vstack((np.zeros((1, 2), dtype=np.float32), (xy[1:] - xy[:-1]) / 0.1))
        kin5 = np.concatenate((xy, vel, np.linalg.norm(vel, axis=-1, keepdims=True)), axis=-1)
        k5 = np.stack([kpt_map.get((vid, trk_k, rf), z17) for rf in hr], axis=0)
        bx5 = np.array([[boxes[rf]["fcx"], boxes[rf]["fby"], boxes[rf]["w"], boxes[rf]["h"]] for rf in hr], dtype=np.float32)
        p12, q2 = _kpts5_to_autopose(k5, href)
        p20, q4 = kpts5_to_full17_split_autopose(k5, href)
        p24, q6, c8 = kpts5_to_occ_aware_full17_autopose(k5, bx5, href)
        hm5 = np.zeros((5, 8), dtype=np.float32)
        for j, rf in enumerate(hr):
            b = boxes[rf]
            p4 = pose_map.get((pid_t, rf), np.zeros(4, dtype=np.float32))
            hm5[j] = [p4[0], p4[1], p4[2], p4[3], b["look"], b["gest"], b["nod"], b["w"] / max(b["h"], 12.0)]
        oc_w = float(np.mean([0.25 if boxes[rf]["occ"] == "full" else (0.65 if boxes[rf]["occ"] == "part" else 1.0) for rf in hr]))
        qh2 = np.array([min(href / 80.0, 1.5), oc_w], dtype=np.float32)
        vs = np.array([veh_map.get(rf, 0.5) for rf in hr], dtype=np.float32)
        vh3 = np.array([vs[-1], vs[-1] - vs[0], float(vs.mean())], dtype=np.float32)
        dh_rate = float((boxes[hr[-1]]["h"] - boxes[hr[0]]["h"]) / href)
        yv = np.zeros(3, dtype=np.float32)
        if not is_neg:
            yv[c_id] = 1.0
        was_b = any(boxes.get(t0_r - 3 * d, {}).get("occ") in ("full", "part") for d in range(1, 16))
        was_s = any(boxes.get(f_on - 3 * d, {}).get("occ") in ("full", "part") for d in range(2, 16)) and (boxes.get(f_on, {}).get("occ") == "none")
        sk_l.append(kin5); sp12_l.append(p12); sq2_l.append(q2); sp20_l.append(p20); sq4_l.append(q4); sp24_l.append(p24); sq6_l.append(q6); sc8_l.append(c8)
        sh_l.append(hm5); sqh_l.append(qh2); sv_l.append(vh3); sdh_l.append(dh_rate); sy_l.append(yv); stau_l.append(tau_v)
        seid_l.append(eid); secls_l.append(c_id); sneg_l.append(is_neg); sdeocc_b_l.append(was_b); sdeocc_s_l.append(was_s)
        svid_l.append(vid); ssp_l.append(sp)

    return {
        "kin": np.asarray(sk_l, dtype=np.float32),
        "auto_pose12": np.asarray(sp12_l, dtype=np.float32), "auto_q2": np.asarray(sq2_l, dtype=np.float32),
        "auto_pose20": np.asarray(sp20_l, dtype=np.float32), "auto_q4": np.asarray(sq4_l, dtype=np.float32),
        "auto_pose24": np.asarray(sp24_l, dtype=np.float32), "auto_q6": np.asarray(sq6_l, dtype=np.float32),
        "cam_occ8": np.asarray(sc8_l, dtype=np.float32), "dh_rate": np.asarray(sdh_l, dtype=np.float64),
        "human_attr": np.asarray(sh_l, dtype=np.float32), "human_q": np.asarray(sqh_l, dtype=np.float32),
        "veh": np.asarray(sv_l, dtype=np.float32), "y": np.asarray(sy_l, dtype=np.float32),
        "tau_s": np.asarray(stau_l, dtype=np.float64), "event_id": np.asarray(seid_l, dtype=np.int64),
        "event_cls": np.asarray(secls_l, dtype=np.int64), "is_neg": np.asarray(sneg_l, dtype=bool),
        "is_deocc_broad": np.asarray(sdeocc_b_l, dtype=bool), "is_deocc_strict_recovered": np.asarray(sdeocc_s_l, dtype=bool),
        "vid": np.asarray(svid_l), "split": np.asarray(ssp_l),
    }


def fit_train_video_oof_probs(
    kin: np.ndarray,
    arms_spec: list[tuple[str, np.ndarray, np.ndarray, bool, bool]],
    veh: np.ndarray,
    y: np.ndarray,
    tau_s: np.ndarray,
    is_neg: np.ndarray,
    vid: np.ndarray,
    split: np.ndarray,
    seeds: list[int],
    device: torch.device,
    net_cls: type = JAADPostReappearPrecursorNet,
    n_folds: int = 5,
    epochs: int = 18,
) -> dict[str, np.ndarray]:
    """5-fold video-disjoint out-of-fold predictions on train split so train-OOF negatives are unseen-video exchangeable!"""
    tr = np.flatnonzero(split == "train")
    tr_vids = sorted(set(vid[tr].tolist()))
    vid_fold = {v: (i % n_folds) for i, v in enumerate(tr_vids)}
    fold_ids = np.array([vid_fold[v] for v in vid[tr]], dtype=np.int64)

    kt = torch.from_numpy(kin).to(device)
    vt = torch.from_numpy(veh).to(device)
    yt = torch.from_numpy(y).to(device)
    dt_tgt = torch.from_numpy(np.clip(-tau_s, 0.0, 2.0).astype(np.float32)).to(device)
    nt = torch.from_numpy(is_neg).to(device)
    oof_out = {nm: np.zeros((len(seeds), len(tr), 3), dtype=np.float64) for nm, *_ in arms_spec}

    for si, seed in enumerate(seeds):
        for fid in range(n_folds):
            f_va_m = fold_ids == fid
            itr, iva = tr[~f_va_m], tr[f_va_m]
            itr_t, iva_t = torch.from_numpy(itr).to(device), torch.from_numpy(iva).to(device)
            pw = ((len(itr) - yt[itr_t].sum(0)) / yt[itr_t].sum(0).clamp_min(1.0)).clamp(1.0, 12.0)
            for nm, p_arr, q_arr, up, uv in arms_spec:
                pt, qt = torch.from_numpy(p_arr).to(device), torch.from_numpy(q_arr).to(device)
                q_obs = (qt[:, :2].mean(dim=1).clamp(0.0, 1.0)) if up else torch.ones(len(kin), device=device)
                w_vis = torch.where(nt, torch.ones_like(q_obs), (0.35 + 0.65 * torch.exp(-dt_tgt / 0.85)) * (0.45 + 0.55 * q_obs))
                torch.manual_seed(seed + 41 + 17 * fid)
                net = net_cls(kin.shape[-1], p_arr.shape[-1], q_arr.shape[-1], veh.shape[-1], use_pose=up, use_veh=uv).to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=2.2e-3, weight_decay=2.5e-4)
                gen = torch.Generator().manual_seed(seed + 233 + 17 * fid)
                for _ in range(epochs):
                    net.train()
                    for b in torch.randperm(len(itr_t), generator=gen).split(256):
                        ib = itr_t[b.to(device)]
                        opt.zero_grad(set_to_none=True)
                        lg, dl = net(kt[ib], pt[ib], qt[ib], vt[ib])
                        bce = F.binary_cross_entropy_with_logits(lg, yt[ib], pos_weight=pw, reduction="none").mean(dim=1)
                        pos_m = ~nt[ib]
                        l_dl = F.smooth_l1_loss((dl[pos_m] * yt[ib][pos_m]).sum(dim=1), dt_tgt[ib][pos_m]) if pos_m.any() else lg.new_tensor(0.0)
                        ((bce * w_vis[ib]).mean() + 0.15 * l_dl).backward()
                        opt.step()
                net.eval()
                with torch.inference_mode():
                    oof_out[nm][si, f_va_m] = torch.sigmoid(net(kt[iva_t], pt[iva_t], qt[iva_t], vt[iva_t])[0]).cpu().numpy()
    return {k: v.mean(0) for k, v in oof_out.items()}


def audit_mondrian_and_video_oof_conformal(
    p_tr: dict[str, np.ndarray],
    p_tr_oof: dict[str, np.ndarray],
    p_va: dict[str, np.ndarray],
    p_te: dict[str, np.ndarray],
    slide_ds: dict[str, np.ndarray],
    target_fpr: float = 0.05,
) -> dict:
    """Compare Legacy Val-NP vs Val-Mondrian-Ego vs VideoOOF+Val-Mondrian-Ego on all 3 action classes (zero test labels!)."""
    tr = np.flatnonzero(slide_ds["split"] == "train")
    va = np.flatnonzero(slide_ds["split"] == "val")
    te = np.flatnonzero(slide_ds["split"] == "test")
    neg_tr, neg_va, neg_te = slide_ds["is_neg"][tr], slide_ds["is_neg"][va], slide_ds["is_neg"][te]
    tau_te, eid_te, cls_te = slide_ds["tau_s"][te], slide_ds["event_id"][te], slide_ds["event_cls"][te]
    strict_te = slide_ds["is_deocc_strict_recovered"][te] & (~neg_te)
    kin, dh = slide_ds["kin"], slide_ds["dh_rate"]

    legacy = audit_np_conformal_fpr_stability(p_tr, p_va, p_te, slide_ds)
    val_mond, oof_mond = {}, {}
    for nm in p_te:
        # Protocol B: Val-only calibration with Mondrian-Ego nonconformity fitted on in-sample train negatives
        z_va_b = compute_mondrian_ego_nonconformity(p_tr[nm][neg_tr], kin[tr][neg_tr], dh[tr][neg_tr], p_va[nm], kin[va], dh[va])
        z_te_b = compute_mondrian_ego_nonconformity(p_tr[nm][neg_tr], kin[tr][neg_tr], dh[tr][neg_tr], p_te[nm], kin[te], dh[te])
        thr_b = calibrate_conformal_np_thresholds(z_va_b[neg_va], target_fpr=target_fpr)

        # Protocol C: Unseen-video pool (5-fold Video-OOF train negatives + Val negatives) — 100% unseen-video exchangeable!
        p_pool_neg = np.concatenate([p_tr_oof[nm][neg_tr], p_va[nm][neg_va]], axis=0)
        k_pool_neg = np.concatenate([kin[tr][neg_tr], kin[va][neg_va]], axis=0)
        d_pool_neg = np.concatenate([dh[tr][neg_tr], dh[va][neg_va]], axis=0)
        z_pool_c = compute_mondrian_ego_nonconformity(p_tr_oof[nm][neg_tr], kin[tr][neg_tr], dh[tr][neg_tr], p_pool_neg, k_pool_neg, d_pool_neg)
        z_te_c = compute_mondrian_ego_nonconformity(p_tr_oof[nm][neg_tr], kin[tr][neg_tr], dh[tr][neg_tr], p_te[nm], kin[te], dh[te])
        thr_c = calibrate_conformal_np_thresholds(z_pool_c, target_fpr=target_fpr)

        res_b, res_c = {}, {}
        for ci, cn in enumerate(("Start", "Stop", "Cross")):
            eids = sorted(set(eid_te[strict_te & (cls_te == ci)].tolist()))
            for store, zt, th in ((res_b, z_te_b, thr_b[ci]), (res_c, z_te_c, thr_c[ci])):
                fp = int((zt[neg_te, ci] >= th).sum())
                ht = sum(int(np.any(zt[(eid_te == e) & (tau_te <= 1e-9), ci] >= th)) for e in eids)
                store[cn] = {
                    "conformal_np_test_fp_count": fp,
                    "conformal_np_test_fpr": float(fp / max(int(neg_te.sum()), 1)),
                    "strict_deocc_hits": int(ht),
                    "strict_deocc_events": len(eids),
                    "strict_deocc_recall": float(ht / max(len(eids), 1)),
                }
        val_mond[nm], oof_mond[nm] = res_b, res_c
    return {
        "n_train_oof_neg": int(neg_tr.sum()),
        "n_val_neg": int(neg_va.sum()),
        "n_test_neg": int(neg_te.sum()),
        "val_only_legacy_speed_z": legacy["models"],
        "val_only_mondrian_ego": val_mond,
        "video_oof_plus_val_mondrian_ego": oof_mond,
    }


def summarize_visible_strictly_pre_onset_starts(event_audit: dict) -> dict:
    """Explicitly tabulate which of the 12 Start events satisfy BOTH f_alarm >= f_reappear AND f_alarm < f_onset."""
    evs = event_audit["per_event_strict_recovered_log"]["Start"]
    models = list(evs[0]["per_model"].keys()) if evs else []
    out = {}
    for m in models:
        hits_all = [e["event_id"] for e in evs if e["per_model"][m]["hit_pre_onset_iso_5p1"]]
        vis_pre = [
            {
                "event_id": int(e["event_id"]),
                "video_id": str(e["video_id"]),
                "ped_id": str(e["ped_id"]),
                "f_reappear_30hz": int(e["f_reappear_30hz"]),
                "f_first_visible_alarm_30hz": int(e["per_model"][m]["f_first_visible_alarm_30hz"]),
                "f_onset_30hz": int(e["f_onset_30hz"]),
                "lead_ms": float(e["per_model"][m]["lead_ms_from_first_visible_alarm"]),
            }
            for e in evs
            if (e["per_model"][m]["lead_ms_from_first_visible_alarm"] or 0.0) > 0.0
        ]
        out[m] = {
            "n_events": len(evs),
            "unrestricted_leq_onset_hits": len(hits_all),
            "visible_strictly_pre_onset_hits": len(vis_pre),
            "visible_strictly_pre_onset_mean_lead_ms": float(np.mean([x["lead_ms"] for x in vis_pre])) if vis_pre else 0.0,
            "visible_strictly_pre_onset_events": vis_pre,
        }
    return out


def compute_occ24_mcnemar_summary(event_audit: dict) -> dict:
    """Exact paired McNemar tests for 24D OccAware AutoPose against M0, 20D RTMPose-17, and M2_veh."""
    out = {}
    for cn, evs in event_audit["per_event_strict_recovered_log"].items():
        if not evs:
            continue
        hv = lambda m: np.array([bool(e["per_model"][m]["hit_pre_onset_iso_5p1"]) for e in evs], dtype=bool)
        hv_vis = lambda m: np.array([bool((e["per_model"][m]["lead_ms_from_first_visible_alarm"] or 0.0) > 0.0) for e in evs], dtype=bool)
        out[cn] = {
            "occ24_vs_kin_iso": exact_mcnemar_two_sided_p(hv("Lead_M0_kin_only"), hv("Lead_AutoPose_OccAware24")),
            "occ24_vs_rtmpose17_iso": exact_mcnemar_two_sided_p(hv("Lead_AutoPose_rtmpose17"), hv("Lead_AutoPose_OccAware24")),
            "occ24_veh_vs_veh_iso": exact_mcnemar_two_sided_p(hv("Lead_M2_kin_veh"), hv("Lead_AutoPose_OccAware24_veh")),
            "occ24_vs_kin_vis_strict_pre": exact_mcnemar_two_sided_p(hv_vis("Lead_M0_kin_only"), hv_vis("Lead_AutoPose_OccAware24")),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--zip-path", type=Path, default=Path("wave35_jaad_auto_occ_and_fpr.zip"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    slide_ds = build_jaad2_wave35_slide_cohort(args.scratch_dir)
    meta = extract_jaad_slide_reappearance_metadata((args.scratch_dir / "jaad2.zip").read_bytes())
    assert len(slide_ds["split"]) == len(meta["occ_at_t0"]), (len(slide_ds["split"]), len(meta["occ_at_t0"]))
    print(f"[Wave 35B] Built JAAD 2.0 slide cohort ({len(slide_ds['split'])} windows) on {device} in {time.perf_counter()-t0:.1f}s", flush=True)

    lead_arms = [
        ("Lead_M0_kin_only", slide_ds["auto_pose20"], slide_ds["auto_q4"], False, False),
        ("Lead_AutoPose_CovisSafe", slide_ds["auto_pose12"], slide_ds["auto_q2"], True, False),
        ("Lead_AutoPose_rtmpose17", slide_ds["auto_pose20"], slide_ds["auto_q4"], True, False),
        ("Lead_AutoPose_OccAware24", slide_ds["auto_pose24"], slide_ds["auto_q6"], True, False),
        ("Lead_M2_kin_veh", slide_ds["auto_pose20"], slide_ds["auto_q4"], False, True),
        ("Lead_AutoPose_veh", slide_ds["auto_pose20"], slide_ds["auto_q4"], True, True),
        ("Lead_AutoPose_OccAware24_veh", slide_ds["auto_pose24"], slide_ds["auto_q6"], True, True),
        ("Lead_HumanAttr_orient_gaze", slide_ds["human_attr"], slide_ds["human_q"], True, False),
    ]
    p_tr, p_va, p_te = fit_and_predict_wave26_lead_arms(
        slide_ds["kin"], lead_arms, slide_ds["veh"], slide_ds["y"], slide_ds["tau_s"],
        slide_ds["is_neg"], slide_ds["split"], list(SEEDS), device,
    )
    p_tr_oof = fit_train_video_oof_probs(
        slide_ds["kin"], lead_arms, slide_ds["veh"], slide_ds["y"], slide_ds["tau_s"],
        slide_ds["is_neg"], slide_ds["vid"], slide_ds["split"], list(SEEDS), device,
    )
    ev_start_audit = audit_per_event_timestamps_and_visible_alarms(p_va, p_te, slide_ds, meta)
    ev_start_mcnemar_occ24 = compute_occ24_mcnemar_summary(ev_start_audit)
    vis_pre_starts = summarize_visible_strictly_pre_onset_starts(ev_start_audit)
    np_conf = audit_mondrian_and_video_oof_conformal(p_tr, p_tr_oof, p_va, p_te, slide_ds)

    # Part 2: Symmetric 5-frame SPRT under strictly non-oracle automatic visibility gates vs oracle occ==0 reference
    s_tr, s_va, s_te = fit_and_predict_wave27_sprt_arms(
        slide_ds["kin"], lead_arms, slide_ds["veh"], slide_ds["y"], slide_ds["tau_s"],
        slide_ds["is_neg"], slide_ds["split"], list(SEEDS), device,
    )
    s_tr_oof = fit_train_video_oof_probs(
        slide_ds["kin"], lead_arms, slide_ds["veh"], slide_ds["y"], slide_ds["tau_s"],
        slide_ds["is_neg"], slide_ds["vid"], slide_ds["split"], list(SEEDS), device,
        net_cls=JAADIntra5FSPRTPrecursorNet,
    )
    sp = slide_ds["split"]
    tr_m, va_m, te_m = sp == "train", sp == "val", sp == "test"
    cam_occ8 = slide_ds["cam_occ8"]
    m_legacy_q = (0.65 * slide_ds["auto_q4"][:, 0] + 0.35 * slide_ds["auto_q4"][:, 1]) >= 0.32
    m_anat_zero_lbl = compute_zero_label_anatomical_vis_mask(cam_occ8)
    cam_clf = fit_train_camera_unoccluded_classifier(cam_occ8[tr_m], (meta["occ_at_t0"][tr_m] == "none").astype(np.float64))
    _, m_cam_tr = predict_camera_unoccluded_mask(cam_clf, cam_occ8[tr_m])
    _, m_cam_va = predict_camera_unoccluded_mask(cam_clf, cam_occ8[va_m])
    _, m_cam_te = predict_camera_unoccluded_mask(cam_clf, cam_occ8[te_m])
    m_oracle_gt = meta["occ_at_t0"] == "none"

    gates_map = {
        "ungated": (np.ones(tr_m.sum(), bool), np.ones(va_m.sum(), bool), np.ones(te_m.sum(), bool)),
        "legacy_head_torso_q0p32": (m_legacy_q[tr_m], m_legacy_q[va_m], m_legacy_q[te_m]),
        "zero_label_anatomical_lower_gate": (m_anat_zero_lbl[tr_m], m_anat_zero_lbl[va_m], m_anat_zero_lbl[te_m]),
        "train_fitted_camera_only_occ_gate": (m_cam_tr, m_cam_va, m_cam_te),
        "oracle_gt_occ_none_ref": (m_oracle_gt[tr_m], m_oracle_gt[va_m], m_oracle_gt[te_m]),
    }
    sprt_gates_out = {
        "camera_occ_gate_diagnostics_on_test": {
            "zero_label_anat_acc_vs_gt_unocc": float((m_anat_zero_lbl[te_m] == m_oracle_gt[te_m]).mean()),
            "train_cam_clf_acc_vs_gt_unocc": float((m_cam_te == m_oracle_gt[te_m]).mean()),
            "legacy_q0p32_acc_vs_gt_unocc": float((m_legacy_q[te_m] == m_oracle_gt[te_m]).mean()),
        }
    }
    for g_nm, (gm_tr, gm_va, gm_te) in gates_map.items():
        gt_tr = apply_symmetric_visibility_gate(s_tr, gm_tr)
        gt_tr_oof = apply_symmetric_visibility_gate(s_tr_oof, gm_tr)
        gt_va = apply_symmetric_visibility_gate(s_va, gm_va)
        gt_te = apply_symmetric_visibility_gate(s_te, gm_te)
        ev_g = audit_per_event_timestamps_and_visible_alarms(gt_va, gt_te, slide_ds, meta)
        sprt_gates_out[g_nm] = {
            "event_audit": ev_g,
            "occ24_mcnemar": compute_occ24_mcnemar_summary(ev_g),
            "conformal_np_protocols": audit_mondrian_and_video_oof_conformal(gt_tr, gt_tr_oof, gt_va, gt_te, slide_ds),
        }

    summary = {
        "wave": "wave35_jaad_auto_occ_and_fpr_5seed",
        "start_precursor_event_audit": ev_start_audit,
        "start_precursor_occ24_mcnemar": ev_start_mcnemar_occ24,
        "visible_strictly_pre_onset_starts_12": vis_pre_starts,
        "conformal_np_fpr_protocols": np_conf,
        "sprt_visibility_gates_comparison": sprt_gates_out,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    raw_b = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    sha_b = (json.dumps({"summary.json": hashlib.sha256(raw_b).hexdigest()}, indent=2) + "\n").encode("utf-8")
    args.zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary.json", raw_b); zf.writestr("sha256.json", sha_b)
    print(f"Saved {args.zip_path} ({args.zip_path.stat().st_size} bytes) in {time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
