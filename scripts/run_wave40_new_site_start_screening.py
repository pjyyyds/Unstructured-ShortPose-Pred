"""Wave 40: Locked start-screening on 3 held-out JRDB recordings (2 train-site overlap, 1 distinct site), yield census, & end-to-end evaluation."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from scripts.run_imptc_and_dair_o2_full_external import ensure_imptc_sample, load_imptc_with_neighbors
from scripts.run_jrdb_outdoor_o2_full_5seed import _jrdb_edges
from scripts.run_jrdb_rc1_pose_quality_and_initiation_5seed import (
    FUTURE_STEPS,
    POSE_OFFSETS,
    STEP,
    _scene_location,
    build_jrdb_3d_pose_o2_features,
)
from scripts.run_wave19_dut_imptc_conflict_and_conformal_5seed import adapt_imptc_cohort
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
from src.models.emergence_maneuver_6slot import compute_action_labels_with_onset
from src.models.new_site_start_direction import (
    _cluster_boot_paired_diff_ci,
    build_causal_start_features,
    calibrate_source_lolo_fpr_thresholds,
    compute_initial_start_direction,
    evaluate_end_to_end_start_and_direction,
    fit_balanced_logistic_start,
    fit_o2_equivariant_direction_weights,
    predict_logistic_prob,
    predict_start_directions,
)

ORIGINAL_V1_PREREG_SHA256 = "68784494159877a341e84bbbcc4c4e69b89f5a6d6193607565020b962218fbb8"
LOCKED_PREREG_SHA256 = "1bdae3992474fc1e663c5c031184322c280633bb1385965d5ddda45e2633277c"


def screen_jrdb_continuous_recordings(repo_root: Path) -> tuple[dict, dict]:
    """Screen JRDB recordings strictly by causal t<=t0 rules BEFORE inspecting t>t0."""
    prereg_p = repo_root / "data/annotations/wave40_new_site_preonset_preregistration.json"
    if hashlib.sha256(prereg_p.read_bytes()).hexdigest() != LOCKED_PREREG_SHA256:
        raise ValueError("Pre-registration lock SHA-256 mismatch!")

    jrdb_dir = repo_root / "reviews/jrdb_development"
    odom_spec = json.loads((jrdb_dir / "train_split_odometry.json").read_text())["recordings"]
    tr_arc = FullZipRangeArchive(ST_URL, ST_BYTES)
    kp_arc = FullZipRangeArchive(KP_URL, KP_BYTES)
    od_arc = FullZipRangeArchive(OD_URL, OD_BYTES)
    roster = [(sc, f"jrdb/data/train/{sc}_shift_0.ndjson", False) for sc in sorted(odom_spec)] + [
        (sc, mem, True) for sc, mem in BLIND_VAULT_MEMBERS
    ]

    hm2, fm7 = np.ones(2, dtype=np.float32), np.ones(FUTURE_STEPS, dtype=np.float32)
    rows_out: dict[str, list] = defaultdict(list)
    screening_stats: dict[str, dict] = {"source_train10": {}, "blind_new_sites3": {}}

    for sc, tr_mem, is_b in roster:
        cam_xy, od_meta = _audit_odom(od_arc.member(f"odometry/train/{sc}.json"))
        dur_s = float(max(int(od_meta["odometry_frames"]) - 1, 1)) / 15.0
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

        cnt = {
            "duration_s": round(dur_s, 3),
            "n_actors_raw": len(tracks),
            "n_track_runs": 0,
            "excluded_insufficient_history_lt2": 0,
            "enrolled_t0_post_occ_near_stat": 0,
            "excluded_future_lost_post_occ_near_stat": 0,
            "evaluable_post_occ_near_stat": 0,
            "enrolled_t0_natural_near_stat": 0,
            "excluded_future_lost_natural_near_stat": 0,
            "evaluable_natural_near_stat": 0,
        }

        for person, rmap in sorted(tracks.items()):
            times = np.asarray(sorted(rmap))
            next_free_f = -10**9
            for r_idx, run in enumerate(np.split(times, np.flatnonzero(np.diff(times) != STEP) + 1)):
                cnt["n_track_runs"] += 1
                if len(run) < 2:
                    cnt["excluded_insufficient_history_lt2"] += 1
                    continue
                for off in range(len(run) - 1):
                    f0, f1 = int(run[off]), int(run[off + 1])
                    if f0 < next_free_f:
                        continue
                    h_xy = np.stack([by_fr[f0][person], by_fr[f1][person]], axis=0)
                    v_causal = float(np.linalg.norm(h_xy[1] - h_xy[0]) / 0.4)
                    if v_causal > 0.20:
                        continue

                    # Strictly causal t <= t0 post-occlusion check
                    is_clip_st = (off == 0) and (r_idx == 0) and (f0 <= min_sc_f + STEP)
                    c0 = cam_xy.get(f0, np.zeros(2))
                    pe = h_xy[0] - c0
                    r_ego = float(np.hypot(pe[0], pe[1]))
                    ang_ego = float(np.arctan2(pe[1], pe[0]))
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

                    # Enrolled strictly at t0 BEFORE checking future frames!
                    cnt["enrolled_t0_natural_near_stat"] += 1
                    if is_post_occ:
                        cnt["enrolled_t0_post_occ_near_stat"] += 1
                    # Suppress overlapping windows for this actor across [f0, f1 + FUTURE_STEPS*STEP]
                    next_free_f = f1 + FUTURE_STEPS * STEP + 1

                    if off + 1 + FUTURE_STEPS >= len(run):
                        cnt["excluded_future_lost_natural_near_stat"] += 1
                        if is_post_occ:
                            cnt["excluded_future_lost_post_occ_near_stat"] += 1
                        continue

                    fut_f = [int(x) for x in run[off + 2 : off + 2 + FUTURE_STEPS]]
                    t_xy = np.stack([by_fr[ff][person] for ff in fut_f], axis=0)
                    b2 = np.stack([boxes[person][f0], boxes[person][f1]], axis=0)
                    ed, nm = _jrdb_edges(by_fr, f0, f1, person)
                    yk, vk, ok = compute_action_labels_with_onset(h_xy - h_xy[-1:], hm2, t_xy - h_xy[-1:], fm7, dt=0.4, min_run=2)
                    cnt["evaluable_natural_near_stat"] += 1
                    if is_post_occ:
                        cnt["evaluable_post_occ_near_stat"] += 1

                    rows_out["history"].append(h_xy - h_xy[-1:])
                    rows_out["truth"].append(t_xy - h_xy[-1:])
                    rows_out["joints"].append(j5)
                    rows_out["boxes"].append(b2)
                    rows_out["edges"].append(ed)
                    rows_out["nbr_mask"].append(nm)
                    rows_out["y_start"].append(bool(yk[0] and vk[0]))
                    rows_out["onset_idx"].append(int(ok[0]))
                    rows_out["scene"].append(sc)
                    rows_out["location"].append(_scene_location(sc))
                    rows_out["is_blind"].append(is_b)
                    rows_out["is_post_occ"].append(is_post_occ)
                    rows_out["proxy_fg_ray_20deg"].append(fg_ray_20deg)
                    rows_out["proxy_reappear_gap"].append(reappear_gap)
                    rows_out["proxy_pose_missing_early"].append(bool(pose_emerge))

        bucket = "blind_new_sites3" if is_b else "source_train10"
        screening_stats[bucket][sc] = cnt

    hist = np.asarray(rows_out["history"], dtype=np.float64)
    joints = np.asarray(rows_out["joints"], dtype=np.float64)
    pf = build_jrdb_3d_pose_o2_features(joints)
    bundle = {
        "history": hist,
        "truth": np.asarray(rows_out["truth"], dtype=np.float64),
        "boxes_2d": np.asarray(rows_out["boxes"], dtype=np.float64),
        "edges": np.asarray(rows_out["edges"], dtype=np.float64),
        "nbr_mask": np.asarray(rows_out["nbr_mask"], dtype=np.float64),
        "bio_even": pf["bio_even"].numpy(),
        "pose_vec_world": pf["pose_vec_world"].numpy(),
        "quality": pf["quality"].numpy(),
        "m_pose": pf["m_pose"].numpy(),
        "y_start": np.asarray(rows_out["y_start"], dtype=bool),
        "onset_idx": np.asarray(rows_out["onset_idx"], dtype=np.int64),
        "scene": np.asarray(rows_out["scene"]),
        "location": np.asarray(rows_out["location"]),
        "is_blind": np.asarray(rows_out["is_blind"], dtype=bool),
        "is_post_occ": np.asarray(rows_out["is_post_occ"], dtype=bool),
        "proxy_fg_ray_20deg": np.asarray(rows_out["proxy_fg_ray_20deg"], dtype=bool),
        "proxy_reappear_gap": np.asarray(rows_out["proxy_reappear_gap"], dtype=bool),
        "proxy_pose_missing_early": np.asarray(rows_out["proxy_pose_missing_early"], dtype=bool),
    }
    return bundle, screening_stats


def _summarize_yield_per_hour(rec_dict: dict[str, dict], y_start: np.ndarray, is_po: np.ndarray) -> dict:
    tot_s = float(sum(v["duration_s"] for v in rec_dict.values()))
    tot_h = max(tot_s / 3600.0, 1e-9)
    enr_po = int(sum(v["enrolled_t0_post_occ_near_stat"] for v in rec_dict.values()))
    evl_po = int(sum(v["evaluable_post_occ_near_stat"] for v in rec_dict.values()))
    enr_na = int(sum(v["enrolled_t0_natural_near_stat"] for v in rec_dict.values()))
    evl_na = int(sum(v["evaluable_natural_near_stat"] for v in rec_dict.values()))
    st_po = int((y_start & is_po).sum())
    ns_po = int((~y_start & is_po).sum())
    st_na = int(y_start.sum())
    ns_na = int((~y_start).sum())
    return {
        "n_recordings": len(rec_dict),
        "total_duration_s": round(tot_s, 2),
        "total_duration_hours": round(tot_h, 5),
        "per_recording_attrition": rec_dict,
        "post_occlusion_near_stationary": {
            "enrolled_by_history_t0": enr_po,
            "excluded_future_lost": enr_po - evl_po,
            "evaluable_episodes": evl_po,
            "true_starts": st_po,
            "non_starters": ns_po,
            "evaluable_episodes_per_hour": round(evl_po / tot_h, 2),
            "true_starts_per_hour": round(st_po / tot_h, 2),
            "hours_needed_for_30_starts_feasibility": round(30.0 / max(st_po / tot_h, 1e-6), 2) if st_po > 0 else None,
            "hours_needed_for_96_starts_confirmatory": round(96.0 / max(st_po / tot_h, 1e-6), 2) if st_po > 0 else None,
        },
        "natural_near_stationary_all": {
            "enrolled_by_history_t0": enr_na,
            "excluded_future_lost": enr_na - evl_na,
            "evaluable_episodes": evl_na,
            "true_starts": st_na,
            "non_starters": ns_na,
            "evaluable_episodes_per_hour": round(evl_na / tot_h, 2),
            "true_starts_per_hour": round(st_na / tot_h, 2),
        },
    }


def evaluate_locked_jrdb_new_sites(bundle: dict, screening_stats: dict) -> dict:
    is_b = bundle["is_blind"]
    tr, te = ~is_b, is_b
    u_true, meas = compute_initial_start_direction(
        bundle["truth"], bundle["onset_idx"], bundle["y_start"], dt=0.4, target_window_s=0.80, min_disp_m=0.30
    )
    xm = build_causal_start_features(
        bundle["history"], bundle["boxes_2d"], bundle["edges"], bundle["nbr_mask"],
        None, None, None, None, dt=0.4, include_pose=False,
    )
    xp = build_causal_start_features(
        bundle["history"], bundle["boxes_2d"], bundle["edges"], bundle["nbr_mask"],
        bundle["bio_even"], bundle["pose_vec_world"], bundle["quality"], bundle["m_pose"], dt=0.4, include_pose=True,
    )

    # Fit & calibrate STRICTLY on source_train10 (~is_b)
    thrs_m, _ = calibrate_source_lolo_fpr_thresholds(xm[tr], bundle["y_start"][tr], bundle["location"][tr])
    thrs_p, _ = calibrate_source_lolo_fpr_thresholds(xp[tr], bundle["y_start"][tr], bundle["location"][tr])
    mod_m = fit_balanced_logistic_start(xm[tr], bundle["y_start"][tr], bundle["location"][tr])
    mod_p = fit_balanced_logistic_start(xp[tr], bundle["y_start"][tr], bundle["location"][tr])

    cm = fit_o2_equivariant_direction_weights(
        bundle["history"][tr], None, None, u_true[tr], meas[tr], bundle["location"][tr], dt=0.4, include_pose=False
    )
    cp = fit_o2_equivariant_direction_weights(
        bundle["history"][tr], bundle["pose_vec_world"][tr], bundle["m_pose"][tr],
        u_true[tr], meas[tr], bundle["location"][tr], dt=0.4, include_pose=True,
    )

    prob_m_te = predict_logistic_prob(xm[te], mod_m)
    prob_p_te = predict_logistic_prob(xp[te], mod_p)
    dirs_te = predict_start_directions(bundle["history"][te], bundle["pose_vec_world"][te], bundle["m_pose"][te], cm, cp, dt=0.4)

    train_locs = sorted(set(bundle["location"][tr].tolist()))
    te_loc = bundle["location"][te]
    overlap_mask_te = np.isin(te_loc, train_locs)
    distinct_mask_te = ~overlap_mask_te
    po_te = bundle["is_post_occ"][te]

    cohorts_te = {
        "primary_post_occlusion_near_stationary": po_te,
        "secondary_natural_near_stationary_all": np.ones(int(te.sum()), dtype=bool),
        "distinct_location_only_gates_ai_lab_proxy_emergence": po_te & distinct_mask_te,
        "distinct_location_only_gates_ai_lab_natural_near_stationary": distinct_mask_te,
        "train_site_overlap_2recordings_proxy_emergence": po_te & overlap_mask_te,
        "train_site_overlap_2recordings_natural_near_stationary": overlap_mask_te,
    }
    eval_out = {}
    for cnm, cmask in cohorts_te.items():
        ys_c = bundle["y_start"][te][cmask]
        on_c = bundle["onset_idx"][te][cmask]
        ut_c = u_true[te][cmask]
        ms_c = meas[te][cmask]
        rc_c = bundle["scene"][te][cmask]
        bud_res = {}
        for bkey in ("fpr_05pct", "fpr_03pct", "fpr_10pct"):
            am = prob_m_te[cmask] >= thrs_m[bkey]
            ap = prob_p_te[cmask] >= thrs_p[bkey]
            m_slope = evaluate_end_to_end_start_and_direction(
                am, dirs_te["slope_baseline"][0][cmask], dirs_te["slope_baseline"][1][cmask],
                ys_c, on_c, ut_c, ms_c, rc_c, dt=0.4,
            )
            p_equiv = evaluate_end_to_end_start_and_direction(
                ap, dirs_te["pose_equivariant"][0][cmask], dirs_te["pose_equivariant"][1][cmask],
                ys_c, on_c, ut_c, ms_c, rc_c, dt=0.4,
            )
            p_fallb = evaluate_end_to_end_start_and_direction(
                ap, dirs_te["slope_then_pose_fallback"][0][cmask], dirs_te["slope_then_pose_fallback"][1][cmask],
                ys_c, on_c, ut_c, ms_c, rc_c, dt=0.4,
            )
            paired_diff = {
                "pose_minus_motion_pre_onset_recall": _cluster_boot_paired_diff_ci(
                    p_equiv["_masks"]["pre_onset_hit"], m_slope["_masks"]["pre_onset_hit"], ys_c, rc_c
                ),
                "pose_minus_motion_nonstarter_fpr": _cluster_boot_paired_diff_ci(
                    p_equiv["_masks"]["fp_mask"], m_slope["_masks"]["fp_mask"], ~ys_c, rc_c
                ),
                "pose_equiv_minus_motion_joint_early_and_45deg": _cluster_boot_paired_diff_ci(
                    p_equiv["_masks"]["joint_hit"], m_slope["_masks"]["joint_hit"], ys_c, rc_c
                ),
                "pose_fallback_minus_motion_joint_early_and_45deg": _cluster_boot_paired_diff_ci(
                    p_fallb["_masks"]["joint_hit"], m_slope["_masks"]["joint_hit"], ys_c, rc_c
                ),
            }
            for d in (m_slope, p_equiv, p_fallb):
                d.pop("_masks", None)
            bud_res[bkey] = {
                "motion_baseline_with_slope_dir": m_slope,
                "pose5f_model_with_pose_equiv_dir": p_equiv,
                "pose5f_model_with_slope_then_pose_fallback_dir": p_fallb,
                "paired_pose_minus_motion_clustered_ci": paired_diff,
            }
        eval_out[cnm] = bud_res

    heldout_recs = sorted(screening_stats["blind_new_sites3"])
    overlap_recs = [r for r in heldout_recs if _scene_location(r) in train_locs]
    distinct_recs = [r for r in heldout_recs if _scene_location(r) not in train_locs]
    fg_te = bundle["proxy_fg_ray_20deg"][te][po_te]
    rg_te = bundle["proxy_reappear_gap"][te][po_te]
    pm_te = bundle["proxy_pose_missing_early"][te][po_te]

    location_audit = {
        "source_train10_locations": train_locs,
        "heldout3_recordings": heldout_recs,
        "overlapping_train10_location_and_date_recordings": overlap_recs,
        "distinct_non_train10_location_recordings": distinct_recs,
        "prior_trajectory_holdout_disclosure": (
            "All 3 held-out recordings were previously evaluated as trajectory holdouts in Waves 36-41; "
            "2 of 3 (packard-poster-session-2019-03-20_1 and tressider-2019-03-16_0) share physical location "
            "and date with train10 split segments (_2 and _1). Only gates-ai-lab-2019-02-08_0 is a distinct location."
        ),
        "strict_20_proxy_enrollment_breakdown": {
            "evaluable_total": int(po_te.sum()),
            "from_overlapping_train_locations": int((po_te & overlap_mask_te).sum()),
            "from_distinct_location_gates_ai_lab": int((po_te & distinct_mask_te).sum()),
            "proxy_foreground_ray_within_20deg": int(fg_te.sum()),
            "proxy_track_reappearance_after_gap": int(rg_te.sum()),
            "proxy_missing_early_blazepose_joints_visible_t0_torso": int(pm_te.sum()),
            "human_verified_physical_occlusion": False,
        },
        "natural_766_breakdown": {
            "evaluable_total": int(te.sum()),
            "from_overlapping_train_locations": int(overlap_mask_te.sum()),
            "from_distinct_location_gates_ai_lab": int(distinct_mask_te.sum()),
        },
    }

    return {
        "location_overlap_and_proxy_audit": location_audit,
        "locked_thresholds": {"motion_baseline": thrs_m, "pose5f_model": thrs_p},
        "locked_direction_basis_weights": {"motion_ridge": cm.tolist(), "pose_equivariant": cp.tolist()},
        "yield_per_hour_source_train10": _summarize_yield_per_hour(
            screening_stats["source_train10"], bundle["y_start"][tr], bundle["is_post_occ"][tr]
        ),
        "yield_per_hour_blind_new_sites3": _summarize_yield_per_hour(
            screening_stats["blind_new_sites3"], bundle["y_start"][te], bundle["is_post_occ"][te]
        ),
        "blind_new_sites3_end_to_end_results": eval_out,
    }


def screen_imptc_intersection_yield(imptc_tar: Path) -> dict:
    """Quantify near-stationary yield per hour & 5-point slope <=45 deg bearing on 4 IMPTC intersection sequences."""
    raw = load_imptc_with_neighbors(ensure_imptc_sample(imptc_tar))
    imp = adapt_imptc_cohort(raw)
    h, truth, dt_obs = imp["history"], imp["truth"], imp["obs_dt"]
    seq = imp["group"]
    ts_us = raw["ts_us"]
    u_seqs = sorted(set(seq.tolist()))
    dur_by_seq = {s: float(ts_us[seq == s].max() - ts_us[seq == s].min()) / 1e6 for s in u_seqs}
    tot_s = float(sum(dur_by_seq.values()))
    tot_h = max(tot_s / 3600.0, 1e-9)

    step_spds = np.linalg.norm(np.diff(h, axis=1), axis=-1) / np.maximum(dt_obs, 1e-4)
    sm1 = 0.5 * (step_spds[:, 0] + step_spds[:, 1])
    sm2 = (step_spds[:, 0] + step_spds[:, 1] + step_spds[:, 2]) / 3.0
    sm3 = (step_spds[:, 1] + step_spds[:, 2] + step_spds[:, 3]) / 3.0
    v_causal3 = (sm1 + sm2 + sm3) / 3.0
    near_stat = v_causal3 <= 0.20

    hm5, fm30 = np.ones(5, dtype=np.float32), np.ones(30, dtype=np.float32)
    y_st, on_idx = np.zeros(len(h), dtype=bool), np.full(len(h), -1, dtype=np.int64)
    for i in range(len(h)):
        yk, vk, ok = compute_action_labels_with_onset(h[i], hm5, truth[i], fm30, dt=0.1)
        y_st[i] = bool(yk[0] and vk[0])
        on_idx[i] = int(ok[0])

    u_true, meas = compute_initial_start_direction(truth, on_idx, y_st, dt=0.1, target_window_s=0.60, min_disp_m=0.30)
    dirs = predict_start_directions(h, None, None, np.array([1.0, 0.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0, 0.0]), dt=0.1)
    u_sl, ok_sl = dirs["slope_baseline"]
    ns_m = near_stat
    ys_ns, ms_ns = y_st[ns_m], meas[ns_m]
    cos_s = np.clip((u_sl[ns_m] * u_true[ns_m]).sum(axis=-1), -1.0, 1.0)
    ang_s = np.rad2deg(np.arccos(cos_s))
    w45 = int((ok_sl[ns_m] & ys_ns & ms_ns & (ang_s <= 45.0)).sum())
    return {
        "n_sequences": len(u_seqs),
        "total_window_span_s": round(tot_s, 2),
        "total_window_span_hours": round(tot_h, 5),
        "n_non_overlapping_actor_windows": int(len(h)),
        "near_stationary_le_0p20_mps": {
            "evaluable_episodes": int(ns_m.sum()),
            "true_starts": int(ys_ns.sum()),
            "measurable_dir_starts": int((ys_ns & ms_ns).sum()),
            "non_starters": int((~ys_ns).sum()),
            "evaluable_episodes_per_hour": round(int(ns_m.sum()) / tot_h, 2),
            "true_starts_per_hour": round(int(ys_ns.sum()) / tot_h, 2),
            "five_point_slope_answered_on_measurable": int((ok_sl[ns_m] & ys_ns & ms_ns).sum()),
            "five_point_slope_within_45deg": w45,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--imptc-tar", type=Path, default=Path("/tmp/w40_imptc.tar.gz"))
    ap.add_argument("--out-json", type=Path, default=Path("results/wave40_new_site_preonset_screening_verified.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    bundle, stats = screen_jrdb_continuous_recordings(args.repo_root)
    jrdb_res = evaluate_locked_jrdb_new_sites(bundle, stats)
    imptc_res = screen_imptc_intersection_yield(args.imptc_tar)
    payload = {
        "wave": "wave40_heldout3_start_screening_and_end_to_end_evaluation",
        "preregistration_path": "data/annotations/wave40_new_site_preonset_preregistration.json",
        "preregistration_sha256": LOCKED_PREREG_SHA256,
        "original_v1_preregistration_sha256": ORIGINAL_V1_PREREG_SHA256,
        "evaluation_scope_disclosure": (
            "New start-screening evaluation on the 3 existing JRDB holdout recordings (2 same-location/same-date split "
            "segments as train10, 1 distinct location gates-ai-lab-2019-02-08_0) plus 4 external IMPTC intersection sequences; "
            "NOT a blind validation on three brand-new sites."
        ),
        "privacy_and_id_redaction": "Contains strictly recording-level attrition and aggregate/clustered statistics; zero individual actor identifiers or per-person coordinates.",
        "jrdb_eye_level_3d_pose_new_sites": jrdb_res,
        "imptc_outdoor_intersection_yield_and_motion": imptc_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    raw = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    print(f"Saved {args.out_json} ({len(raw)} bytes, sha256={hashlib.sha256(raw).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
