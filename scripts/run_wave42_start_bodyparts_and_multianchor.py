"""Wave 42B/C: Kalantarov (2018) Body-Part Pre-Onset Start Warning & Wang-Tian (2025) Multi-Anchor Benchmark.

Evaluates:
  1. Fixed-motion-baseline & 5% source OOF FPR pre-onset start + <=45 deg direction warning across
     four anatomical arms (Motion_Only, Motion_Plus_UpperHeadShoulderTrunk, Motion_Plus_LowerKneeAnkle,
     Motion_Plus_FullPose), stratified by joint visibility on:
       (a) PINNS 192 natural low-speed decisions (91 starts / 101 non-starts, 4-site LOLO),
       (b) JRDB train10 -> held-out 3 recordings (766 natural near-stationary & 20 strict proxy).
  2. Wang & Tian (2025) 15 Hz 3D-landmark multi-anchor onset alignment (t_prep_3d vs. t_step_3d
     vs. t_speed_bev) separating truly pre-preparatory alarms, preparatory-before-step detection,
     and sub-threshold ongoing-step detection, plus standing-start vs. already-moving contrast.
  3. Two-track human annotation templates (Track-A 5-frame blind / Track-B full-video anchors)
     for the 37 anonymous PINNS hard-case boards (human_annotations_collected = False).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from scripts.ppt_mainline_o2_models import build_ground_pose_o2_inputs, fit_pinns_ground_homography
from scripts.run_jrdb_outdoor_o2_full_5seed import _jrdb_edges
from scripts.run_jrdb_rc1_pose_quality_and_initiation_5seed import (
    FUTURE_STEPS,
    POSE_OFFSETS,
    STEP,
    _scene_location,
    build_jrdb_3d_pose_o2_features,
)
from scripts.run_wave36_jrdb_untouched_blind_holdout import (
    BLIND_VAULT_MEMBERS,
    KP_BYTES,
    KP_URL,
    OD_BYTES,
    OD_URL,
    ST_BYTES,
    ST_URL,
    FullZipRangeArchive,
    _audit_odom,
    _read_tracks_with_boxes,
)
from src.models.cephalocaudal_and_car_gaze import (
    classify_visibility_strata,
    extract_blazepose33_cephalocaudal_and_gaze,
    extract_coco17_cephalocaudal_and_gaze,
)
from src.models.emergence_maneuver_6slot import compute_action_labels_with_onset
from src.models.multi_anchor_onset_benchmark import (
    build_two_track_human_kit_csvs,
    compute_blazepose_sequence_multi_anchors,
    summarize_multi_anchor_alarm_hits,
)
from src.models.new_site_start_direction import (
    _cluster_boot_paired_diff_ci,
    _exact_clopper_pearson_ci,
    build_causal_start_features,
    calibrate_source_lolo_fpr_thresholds,
    compute_initial_start_direction,
    evaluate_end_to_end_start_and_direction,
    fit_balanced_logistic_start,
    fit_o2_equivariant_direction_weights,
    predict_logistic_prob,
    predict_start_directions,
)

ANAT_ARMS = (
    "Motion_Only",
    "Motion_Plus_UpperHeadShoulderTrunk",
    "Motion_Plus_LowerKneeAnkle",
    "Motion_Plus_FullPose",
)


def _build_4arm_start_features(base_mot: np.ndarray, ceph: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    up = ceph["upper_feat10"]
    lo = ceph["lower_feat8"]
    return {
        "Motion_Only": base_mot,
        "Motion_Plus_UpperHeadShoulderTrunk": np.column_stack([base_mot, up]),
        "Motion_Plus_LowerKneeAnkle": np.column_stack([base_mot, lo]),
        "Motion_Plus_FullPose": np.column_stack([base_mot, up, lo]),
    }


def evaluate_pinns_192_anatomical_start(cohort_npz: Path, meta_dir: Path) -> dict:
    """4-site LOLO anatomical start-warning evaluation on PINNS 192 natural low-speed decisions."""
    with np.load(cohort_npz, allow_pickle=False) as z:
        m192 = z["mask_first_stationary"].astype(bool)
        site = z["site"][m192]
        clip = z["clip"][m192]
        hist = z["history"][m192].astype(np.float64)
        truth = z["truth"][m192].astype(np.float64)
        bbox = z["bbox"][m192].astype(np.float64)
        kpts = z["joints"][m192].astype(np.float64)
        y_start = z["is_start"][m192].astype(bool)
        delay_ticks = z["delay_ticks"][m192].astype(np.int64)

    n = len(hist)
    h_mats, y_sums = np.zeros((n, 3, 3), dtype=np.float64), np.zeros(n, dtype=np.float64)
    for c in sorted(set(clip.tolist())):
        cal_p = meta_dir / "videos" / c.rsplit("_", 1)[0] / "calib.json"
        hm, ys = fit_pinns_ground_homography(json.loads(cal_p.read_text(encoding="utf-8")))
        idx_c = np.flatnonzero(clip == c)
        h_mats[idx_c], y_sums[idx_c] = hm, ys

    gp = build_ground_pose_o2_inputs(
        torch.from_numpy(hist), torch.from_numpy(kpts), torch.from_numpy(bbox),
        torch.from_numpy(h_mats), torch.from_numpy(y_sums),
    )
    pv_np = gp["pose_vec_world"].numpy()
    be_np = gp["bio_even"].numpy()
    sk_np = gp["signed_knee"].numpy()
    mp_np = gp["m_pose"].numpy()
    ceph = extract_coco17_cephalocaudal_and_gaze(kpts, bbox, pv_np, be_np, sk_np)
    vis_st = classify_visibility_strata(ceph["vis_upper"], ceph["vis_lower"])

    base_mot = build_causal_start_features(hist, bbox, None, None, None, None, None, None, 0.1, include_pose=False)
    x_arms = _build_4arm_start_features(base_mot, ceph)

    # Onset index in 10Hz truth (0..29) and measurable initial direction (>=0.30m over 0.6s)
    onset_idx = np.where(y_start, np.clip(delay_ticks - 1, 0, 29), -1)
    truth_rel = truth - hist[:, -1:, :]
    u_true, measurable = compute_initial_start_direction(truth_rel, onset_idx, y_start, dt=0.1, target_window_s=0.60, min_disp_m=0.30)

    sites = sorted(set(site.tolist()))
    probs = {a: np.zeros(n, dtype=np.float64) for a in ANAT_ARMS}
    thrs5 = {a: np.zeros(n, dtype=np.float64) for a in ANAT_ARMS}
    thrs10 = {a: np.zeros(n, dtype=np.float64) for a in ANAT_ARMS}
    udir = {a: np.zeros((n, 2), dtype=np.float64) for a in ANAT_ARMS}
    uhas = {a: np.zeros(n, dtype=bool) for a in ANAT_ARMS}

    for held in sites:
        te = np.flatnonzero(site == held)
        tr = np.flatnonzero(site != held)
        cm_w = fit_o2_equivariant_direction_weights(hist[tr], pv_np[tr], mp_np[tr], u_true[tr], measurable[tr], site[tr], 0.1, include_pose=False)
        cp_w = fit_o2_equivariant_direction_weights(hist[tr], pv_np[tr], mp_np[tr], u_true[tr], measurable[tr], site[tr], 0.1, include_pose=True)
        dpred = predict_start_directions(hist[te], pv_np[te], mp_np[te], cm_w, cp_w, 0.1)
        u_m, has_m = dpred["motion_ridge"]
        u_p, has_p = dpred["pose_equivariant"]
        for a in ANAT_ARMS:
            th_d, _ = calibrate_source_lolo_fpr_thresholds(x_arms[a][tr], y_start[tr], site[tr], budgets=(0.05, 0.10))
            md = fit_balanced_logistic_start(x_arms[a][tr], y_start[tr], site[tr])
            probs[a][te] = predict_logistic_prob(x_arms[a][te], md)
            thrs5[a][te] = th_d["fpr_05pct"]
            thrs10[a][te] = th_d["fpr_10pct"]
            use_up_dir = a in ("Motion_Plus_UpperHeadShoulderTrunk", "Motion_Plus_FullPose")
            udir[a][te] = u_p if use_up_dir else u_m
            uhas[a][te] = has_p if use_up_dir else has_m

    alarms5 = {a: probs[a] >= thrs5[a] for a in ANAT_ARMS}
    alarms10 = {a: probs[a] >= thrs10[a] for a in ANAT_ARMS}
    p_strata = {
        "all_192": np.ones(n, dtype=bool),
        "non_us_3sites_63": site != "america_crossroad",
        "us_site_only_129": site == "america_crossroad",
        "vis_upper_and_lower_clear": vis_st["upper_and_lower_clear"],
        "vis_upper_clear_lower_occluded": vis_st["upper_clear_lower_occluded"],
        "vis_upper_degraded": vis_st["upper_degraded"],
    }
    res = {}
    for snm, msk in p_strata.items():
        if not np.any(msk):
            continue
        ys_m = y_start[msk]
        ns_m = ~ys_m
        cl_m = clip[msk]
        arm_d5, arm_d10 = {}, {}
        for a in ANAT_ARMS:
            ev5 = evaluate_end_to_end_start_and_direction(
                alarms5[a][msk], udir[a][msk], uhas[a][msk], ys_m, onset_idx[msk],
                u_true[msk], measurable[msk], cl_m, dt=0.1,
            )
            ev5.pop("_masks", None)
            arm_d5[a] = ev5
            ev10 = evaluate_end_to_end_start_and_direction(
                alarms10[a][msk], udir[a][msk], uhas[a][msk], ys_m, onset_idx[msk],
                u_true[msk], measurable[msk], cl_m, dt=0.1,
            )
            ev10.pop("_masks", None)
            arm_d10[a] = ev10
        pairs = {}
        for pnm, a1, a0 in (
            ("upper_minus_motion", "Motion_Plus_UpperHeadShoulderTrunk", "Motion_Only"),
            ("lower_minus_motion", "Motion_Plus_LowerKneeAnkle", "Motion_Only"),
            ("full_minus_motion", "Motion_Plus_FullPose", "Motion_Only"),
            ("upper_minus_full", "Motion_Plus_UpperHeadShoulderTrunk", "Motion_Plus_FullPose"),
        ):
            rec_diff = _cluster_boot_paired_diff_ci(alarms5[a1][msk], alarms5[a0][msk], ys_m, cl_m)
            fpr_diff = _cluster_boot_paired_diff_ci(alarms5[a1][msk], alarms5[a0][msk], ns_m, cl_m)
            rec_diff10 = _cluster_boot_paired_diff_ci(alarms10[a1][msk], alarms10[a0][msk], ys_m, cl_m)
            fpr_diff10 = _cluster_boot_paired_diff_ci(alarms10[a1][msk], alarms10[a0][msk], ns_m, cl_m)
            pairs[pnm] = {
                "at_5pct_budget": {"preonset_recall_diff": rec_diff, "nonstarter_fpr_diff": fpr_diff},
                "at_10pct_budget": {"preonset_recall_diff": rec_diff10, "nonstarter_fpr_diff": fpr_diff10},
            }
        res[snm] = {
            "n_episodes": int(msk.sum()),
            "n_starts": int(ys_m.sum()),
            "n_non_starts": int(ns_m.sum()),
            "arms_at_5pct_source_fpr": arm_d5,
            "arms_at_10pct_source_fpr": arm_d10,
            "paired_differences": pairs,
        }
    return res


def evaluate_jrdb_anatomical_start_and_multianchor(repo_root: Path) -> dict:
    """JRDB train10 -> held-out 3 recordings 4-arm anatomical start warning + 15Hz 3D multi-anchor audit."""
    jrdb_dir = repo_root / "reviews/jrdb_development"
    odom_spec = json.loads((jrdb_dir / "train_split_odometry.json").read_text(encoding="utf-8"))["recordings"]
    tr_arc = FullZipRangeArchive(ST_URL, ST_BYTES)
    kp_arc = FullZipRangeArchive(KP_URL, KP_BYTES)
    od_arc = FullZipRangeArchive(OD_URL, OD_BYTES)
    roster = [(sc, f"jrdb/data/train/{sc}_shift_0.ndjson", False) for sc in sorted(odom_spec)] + [
        (sc, mem, True) for sc, mem in BLIND_VAULT_MEMBERS
    ]

    hm2, fm7 = np.ones(2, dtype=np.float32), np.ones(FUTURE_STEPS, dtype=np.float32)
    seq_offs = np.arange(-6, FUTURE_STEPS * STEP + 1, dtype=np.int64)  # 49 frames at 15Hz: -0.40s .. +2.80s
    seq_times_s = seq_offs.astype(np.float64) / 15.0

    rows: dict[str, list] = defaultdict(list)
    already_moving_stats = {"source_train10_n": 0, "heldout_3rec_n": 0, "heldout_continue_or_enter_n": 0}

    for sc, tr_mem, is_b in roster:
        cam_xy, _ = _audit_odom(od_arc.member(f"odometry/train/{sc}.json"))
        tracks, boxes = _read_tracks_with_boxes(tr_arc.member(tr_mem))
        poses: dict[tuple[int, int], np.ndarray] = {}
        for img_nm, plist in json.loads(kp_arc.member(f"labels_3d_keypoints/train/{sc}.json"))["labels"].items():
            fr = int(Path(img_nm).stem)
            for obj in plist:
                if obj["label_id"].startswith("pedestrian:"):
                    poses[(int(obj["label_id"].split(":")[1]), fr)] = np.asarray(obj["keypoints"], dtype=np.float64).reshape(33, 3)
        by_fr: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
        for p, rmap in tracks.items():
            for f, xy in rmap.items():
                by_fr[int(f)][int(p)] = xy
        min_sc_f = min(by_fr) if by_fr else 0

        for person, rmap in sorted(tracks.items()):
            times = np.asarray(sorted(rmap))
            next_free_f = -10**9
            next_mov_f = -10**9
            for r_idx, run in enumerate(np.split(times, np.flatnonzero(np.diff(times) != STEP) + 1)):
                if len(run) < 2:
                    continue
                for off in range(len(run) - 1):
                    f0, f1 = int(run[off]), int(run[off + 1])
                    h_xy = np.stack([by_fr[f0][person], by_fr[f1][person]], axis=0)
                    v_causal = float(np.linalg.norm(h_xy[1] - h_xy[0]) / 0.4)
                    # Track Wang & Tian (2025) "already walking (>=0.40 m/s)" contrast cohort
                    if v_causal >= 0.40 and f0 >= next_mov_f and (off + 1 + FUTURE_STEPS < len(run)):
                        next_mov_f = f1 + FUTURE_STEPS * STEP
                        if is_b:
                            already_moving_stats["heldout_3rec_n"] += 1
                            f_end = by_fr[int(run[off + 1 + FUTURE_STEPS])][person]
                            if float(np.linalg.norm(f_end - h_xy[1])) >= 0.80:
                                already_moving_stats["heldout_continue_or_enter_n"] += 1
                        else:
                            already_moving_stats["source_train10_n"] += 1
                    if v_causal > 0.20 or f0 < next_free_f:
                        continue

                    is_clip_st = (off == 0) and (r_idx == 0) and (f0 <= min_sc_f + STEP)
                    c0 = cam_xy.get(f0, np.zeros(2))
                    pe = h_xy[0] - c0
                    r_ego, ang_ego = float(np.hypot(pe[0], pe[1])), float(np.arctan2(pe[1], pe[0]))
                    j5 = np.full((5, 33, 3), np.nan, dtype=np.float64)
                    for si_o, fo in enumerate(POSE_OFFSETS):
                        if (person, f1 + fo) in poses:
                            j5[si_o] = poses[(person, f1 + fo)]

                    fg_ray_20deg = False
                    reappear_gap = False
                    if off == 0 and not is_clip_st and r_ego <= 12.0:
                        for fc in (f0 - 2 * STEP, f0 - STEP, f0):
                            cf = cam_xy.get(fc, c0)
                            for pid_o, xy_o in by_fr.get(fc, {}).items():
                                if pid_o == person:
                                    continue
                                po = xy_o - cf
                                r_o = float(np.hypot(po[0], po[1]))
                                da = abs(((np.arctan2(po[1], po[0]) - ang_ego + np.pi) % (2 * np.pi)) - np.pi)
                                if r_o < r_ego - 0.25 and da <= np.deg2rad(20.0):
                                    fg_ray_20deg = True
                        if r_idx > 0:
                            reappear_gap = True
                    ray_occ = bool(fg_ray_20deg or reappear_gap)
                    pose_emerge = (not is_clip_st) and (r_ego <= 12.0) and (not np.isfinite(j5[0]).all()) and np.isfinite(j5[-1, [11, 12, 23, 24]]).all()
                    is_post_occ = bool(ray_occ or pose_emerge)
                    next_free_f = f1 + FUTURE_STEPS * STEP + 1

                    if off + 1 + FUTURE_STEPS >= len(run):
                        continue

                    fut_f = [int(x) for x in run[off + 2 : off + 2 + FUTURE_STEPS]]
                    t_xy = np.stack([by_fr[fk][person] for fk in fut_f], axis=0)
                    ya, _, on = compute_action_labels_with_onset(h_xy - h_xy[-1:], hm2, t_xy - h_xy[-1:], fm7, dt=0.4, min_run=2)
                    ed12, nm12 = _jrdb_edges(by_fr, f0, f1, person)
                    bx2 = np.stack([boxes[person][f0], boxes[person][f1]], axis=0)

                    j49 = np.full((len(seq_offs), 33, 3), np.nan, dtype=np.float64)
                    for ki, fo in enumerate(seq_offs):
                        if (person, f1 + int(fo)) in poses:
                            j49[ki] = poses[(person, f1 + int(fo))]
                    anc_rec = (
                        compute_blazepose_sequence_multi_anchors(j49, seq_times_s, speed_onset_s=float(max(int(on[0]), 0) + 1) * 0.4)
                        if bool(ya[0])
                        else {"regime_at_t0": "non_starter", "t_prep_3d_s": float("nan"), "t_step_3d_s": float("nan"), "t_speed_bev_s": float("nan"), "lag_speed_minus_step_s": float("nan"), "lag_step_minus_prep_s": float("nan")}
                    )

                    rows["history"].append(h_xy)
                    rows["truth"].append(t_xy)
                    rows["boxes_2d"].append(bx2)
                    rows["joints"].append(j5)
                    rows["edges"].append(ed12)
                    rows["nbr_mask"].append(nm12)
                    rows["y_start"].append(bool(ya[0]))
                    rows["onset_idx"].append(int(on[0]))
                    rows["is_post_occ"].append(bool(is_post_occ))
                    rows["is_blind"].append(bool(is_b))
                    rows["scene"].append(sc)
                    rows["location"].append(_scene_location(sc))
                    rows["anchors"].append(anc_rec)

    hist = np.asarray(rows["history"], dtype=np.float64)
    truth = np.asarray(rows["truth"], dtype=np.float64)
    boxes = np.asarray(rows["boxes_2d"], dtype=np.float64)
    joints = np.asarray(rows["joints"], dtype=np.float64)
    edges = np.asarray(rows["edges"], dtype=np.float64)
    nbrm = np.asarray(rows["nbr_mask"], dtype=np.float64)
    ys = np.asarray(rows["y_start"], dtype=bool)
    on_i = np.asarray(rows["onset_idx"], dtype=np.int64)
    post_occ = np.asarray(rows["is_post_occ"], dtype=bool)
    is_b = np.asarray(rows["is_blind"], dtype=bool)
    scene = np.asarray(rows["scene"])
    loc = np.asarray(rows["location"])
    anc_all = rows["anchors"]

    pf = build_jrdb_3d_pose_o2_features(joints)
    pv_np = pf["pose_vec_world"].numpy()
    be_np = pf["bio_even"].numpy()
    sk_np = pf["signed_knee"].numpy()
    mp_np = pf["m_pose"].numpy()
    ceph = extract_blazepose33_cephalocaudal_and_gaze(joints, pv_np, be_np, sk_np)
    vis_st = classify_visibility_strata(ceph["vis_upper"], ceph["vis_lower"])

    base_mot = build_causal_start_features(hist, boxes, edges, nbrm, None, None, None, None, 0.4, include_pose=False)
    x_arms = _build_4arm_start_features(base_mot, ceph)

    tr, te = ~is_b, is_b
    u_true, meas = compute_initial_start_direction(truth - hist[:, -1:, :], on_i, ys, dt=0.4, target_window_s=0.80, min_disp_m=0.30)
    cm_w = fit_o2_equivariant_direction_weights(hist[tr], pv_np[tr], mp_np[tr], u_true[tr], meas[tr], loc[tr], 0.4, include_pose=False)
    cp_w = fit_o2_equivariant_direction_weights(hist[tr], pv_np[tr], mp_np[tr], u_true[tr], meas[tr], loc[tr], 0.4, include_pose=True)
    dpred_te = predict_start_directions(hist[te], pv_np[te], mp_np[te], cm_w, cp_w, 0.4)
    u_m_te, has_m_te = dpred_te["motion_ridge"]
    u_p_te, has_p_te = dpred_te["pose_equivariant"]

    oof_p_tr, p_te, thr5 = {}, {}, {}
    for a in ANAT_ARMS:
        th_d, oof_p = calibrate_source_lolo_fpr_thresholds(x_arms[a][tr], ys[tr], loc[tr], budgets=(0.05,))
        md = fit_balanced_logistic_start(x_arms[a][tr], ys[tr], loc[tr])
        oof_p_tr[a] = oof_p
        p_te[a] = predict_logistic_prob(x_arms[a][te], md)
        thr5[a] = float(th_d["fpr_05pct"])

    tr_locs = set(loc[tr].tolist())
    te_overlap = np.array([lc in tr_locs for lc in loc[te].tolist()], dtype=bool)
    te_vis = {k: v[te] for k, v in vis_st.items()}
    j_cohorts = {
        "all_natural_near_stat_766": np.ones(int(te.sum()), dtype=bool),
        "strict_proxy_post_occ_near_stat_20": post_occ[te],
        "distinct_location_gates_ai_lab_0_natural": ~te_overlap,
        "overlapping_location_2recordings_natural": te_overlap,
        "vis_upper_and_lower_clear": te_vis["upper_and_lower_clear"],
        "vis_upper_clear_lower_occluded": te_vis["upper_clear_lower_occluded"],
        "vis_upper_degraded": te_vis["upper_degraded"],
    }

    anc_tr = [anc_all[i] for i in np.flatnonzero(tr)]
    anc_te = [anc_all[i] for i in np.flatnonzero(te)]
    cohort_out = {}
    for cnm, msk in j_cohorts.items():
        if not np.any(msk):
            continue
        ys_c = ys[te][msk]
        ns_c = ~ys_c
        sc_c = scene[te][msk]
        anc_c = [anc_te[i] for i in np.flatnonzero(msk)]
        arms_c = {}
        for a in ANAT_ARMS:
            use_up_d = a in ("Motion_Plus_UpperHeadShoulderTrunk", "Motion_Plus_FullPose")
            al_c = p_te[a][msk] >= thr5[a]
            ev = evaluate_end_to_end_start_and_direction(
                al_c, (u_p_te if use_up_d else u_m_te)[msk], (has_p_te if use_up_d else has_m_te)[msk],
                ys_c, on_i[te][msk], u_true[te][msk], meas[te][msk], sc_c, dt=0.4,
            )
            ev.pop("_masks", None)
            ev["wang_tian_3d_multi_anchor_breakdown"] = summarize_multi_anchor_alarm_hits(
                anc_c, al_c, ys_c
            )
            arms_c[a] = ev
        pairs_c = {}
        for pnm, a1, a0 in (
            ("upper_minus_motion", "Motion_Plus_UpperHeadShoulderTrunk", "Motion_Only"),
            ("lower_minus_motion", "Motion_Plus_LowerKneeAnkle", "Motion_Only"),
            ("full_minus_motion", "Motion_Plus_FullPose", "Motion_Only"),
            ("upper_minus_full", "Motion_Plus_UpperHeadShoulderTrunk", "Motion_Plus_FullPose"),
        ):
            al1 = p_te[a1][msk] >= thr5[a1]
            al0 = p_te[a0][msk] >= thr5[a0]
            pairs_c[pnm] = {
                "preonset_recall_diff": _cluster_boot_paired_diff_ci(al1, al0, ys_c, sc_c),
                "nonstarter_fpr_diff": _cluster_boot_paired_diff_ci(al1, al0, ns_c, sc_c),
                "false_alarm_count_delta": int(al1[ns_c].sum()) - int(al0[ns_c].sum()),
            }
        cohort_out[cnm] = {
            "n_episodes": int(msk.sum()),
            "n_starts": int(ys_c.sum()),
            "n_non_starts": int(ns_c.sum()),
            "arms_at_5pct_source_fpr": arms_c,
            "paired_differences": pairs_c,
        }

    source_anchor_summary = {
        a: summarize_multi_anchor_alarm_hits(anc_tr, oof_p_tr[a] >= thr5[a], ys[tr])
        for a in ANAT_ARMS
    }
    cont_rate = round(
        already_moving_stats["heldout_continue_or_enter_n"] / max(already_moving_stats["heldout_3rec_n"], 1), 4
    )
    return {
        "blazepose_framewise_all_or_none_note": "Released JRDB 3D BlazePose skeletons are frame-wise all-33-finite or all-33-NaN (0 partial-frame lower-occluded episodes), so JRDB visibility separates >=3/5-frame clear (156) vs. <3/5-frame missing (610), whereas PINNS 2D COCO-17 confidence (>=0.28) separates upper-clear/lower-occluded from full-clear.",
        "source_train10_oof_multi_anchor_summary": source_anchor_summary,
        "heldout_3recordings_cohorts": cohort_out,
        "wang_tian_standing_vs_already_moving_contrast": {
            "standing_near_stat_le0p20mps_heldout_n": int(te.sum()),
            "standing_near_stat_heldout_starts_n": int(ys[te].sum()),
            "already_moving_ge0p40mps_source_n": already_moving_stats["source_train10_n"],
            "already_moving_ge0p40mps_heldout_n": already_moving_stats["heldout_3rec_n"],
            "already_moving_heldout_continued_ge0p80m_n": already_moving_stats["heldout_continue_or_enter_n"],
            "already_moving_continued_rate": cont_rate,
            "interpretation_note": f"Separates already-walking pedestrians ({cont_rate*100:.2f}% continue >=0.80 m across 2.8s without initiation ambiguity) from standing near-stationary pedestrians (only {int(ys[te].sum())}/{int(te.sum())} = {int(ys[te].sum())/max(int(te.sum()),1)*100:.2f}% start, where speed-threshold onset lags first step and upper-body shift).",
        },
    }


def audit_37_hard_cases_and_write_templates(
    cohort_npz: Path,
    first_sec_dir: Path,
    repo_root: Path,
) -> dict:
    """Audit 37 anonymous PINNS hard-case boards & write Track-A / Track-B human CSV templates."""
    case_ids = [f"S{i:02d}" for i in range(1, 38)]
    csv_a, csv_b = build_two_track_human_kit_csvs(case_ids)
    pa = repo_root / "data/annotations/wave42_37cases_track_a_blind_5frame_template.csv"
    pb = repo_root / "data/annotations/wave42_37cases_track_b_full_video_anchors_template.csv"
    pa.parent.mkdir(parents=True, exist_ok=True)
    pa.write_text(csv_a, encoding="utf-8")
    pb.write_text(csv_b, encoding="utf-8")

    unb = json.loads((first_sec_dir / "ai-unblinded.json").read_text(encoding="utf-8"))
    ver = json.loads((first_sec_dir / "verification.json").read_text(encoding="utf-8"))

    # Summarize first-second starter subset in cohort-uniform.npz without exposing any clip/actor IDs
    with np.load(cohort_npz, allow_pickle=False) as z:
        m192 = z["mask_first_stationary"].astype(bool)
        ys = z["is_start"][m192].astype(bool)
        dtk = z["delay_ticks"][m192].astype(np.int64)
        kp = z["joints"][m192].astype(np.float64)
        bb = z["bbox"][m192].astype(np.float64)

    first1s = ys & (dtk <= 10)
    usable = np.isfinite(bb[:, :, 3]) & (bb[:, :, 3] >= 50.0)
    good = np.isfinite(kp).all(axis=-1) & (kp[:, :, :, 2] >= 0.28) & usable[:, :, None]
    up_ok = good[:, :, :5].any(axis=-1) & good[:, :, 5] & good[:, :, 6] & good[:, :, 11] & good[:, :, 12]
    lo_ok = good[:, :, 13] & good[:, :, 14] & good[:, :, 15] & good[:, :, 16]

    return {
        "n_boards_total": int(ver["boards"]),
        "n_missed_first_second_cases": int(ver["cases"]),
        "n_matched_strict_stationary_controls": int(ver["pairs"]),
        "anonymous_zip_sha256": ver["zip_sha256"],
        "independent_human_blind_ratings_collected": False,
        "independent_human_full_video_anchors_collected": False,
        "ai_raters_only_not_human": True,
        "sealed_dual_ai_blind_reading_summary": unb,
        "pinns_first_second_starters_kinematic_and_visibility_diagnostic": {
            "n_first_second_starters_in_192": int(first1s.sum()),
            "median_speed_onset_delay_ms": round(float(np.median(dtk[first1s]) * 100.0), 1),
            "upper_body_clear_ge3of5_count": int((up_ok[first1s].mean(axis=1) >= 0.60).sum()),
            "lower_limb_clear_ge3of5_count": int((lo_ok[first1s].mean(axis=1) >= 0.60).sum()),
            "upper_clear_but_lower_occluded_count": int(((up_ok[first1s].mean(axis=1) >= 0.60) & (lo_ok[first1s].mean(axis=1) < 0.60)).sum()),
        },
        "two_track_human_kit_paths": {
            "track_a_blind_5frame_csv": "data/annotations/wave42_37cases_track_a_blind_5frame_template.csv",
            "track_b_full_video_anchors_csv": "data/annotations/wave42_37cases_track_b_full_video_anchors_template.csv",
            "scorer_function": "src.models.multi_anchor_onset_benchmark.score_two_track_human_annotations",
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cohort-npz", type=Path, required=True)
    ap.add_argument("--meta-dir", type=Path, required=True)
    ap.add_argument("--first-second-dir", type=Path, required=True)
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--out-json", type=Path, default=Path("results/wave42_start_bodyparts_and_multianchor_verified.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    pinns_192 = evaluate_pinns_192_anatomical_start(args.cohort_npz, args.meta_dir)
    jrdb_res = evaluate_jrdb_anatomical_start_and_multianchor(args.repo_root)
    hard37 = audit_37_hard_cases_and_write_templates(args.cohort_npz, args.first_second_dir, args.repo_root)

    out_doc = {
        "wave": "wave42_cephalocaudal_start_warning_and_wang_tian_multianchor_benchmark",
        "scientific_candor_disclosure": {
            "3d_pose_anchors_are_automated_proxies": True,
            "automated_ankle_proxy_measures_foot_liftoff": False,
            "independent_human_annotations_collected": False,
            "jrdb_heldout_location_overlap_note": "2 of 3 held-out JRDB recordings (packard_1, tressider_0) share physical site and date with train10 split segments; only gates-ai-lab_0 is a distinct physical site.",
            "privacy_and_id_redaction": "Zero raw actor IDs, person IDs, or video clip filenames are stored in this public JSON.",
        },
        "pinns_192_natural_low_speed_4site_lolo": pinns_192,
        "jrdb_heldout_anatomical_start_and_3d_multianchor": jrdb_res,
        "pinns_37_hard_cases_audit_and_two_track_kit": hard37,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    raw_b = (json.dumps(out_doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw_b)
    print(f"Saved {args.out_json} ({len(raw_b)} bytes, sha256={hashlib.sha256(raw_b).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
