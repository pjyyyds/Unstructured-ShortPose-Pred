"""Wave 42C: Wang & Tian (2025) multi-anchor temporal onset benchmark & 2-track human kit.

Reference:
  Wang & Tian, "When Do They Cross? Temporal Dynamics of Pedestrian Intention Prediction
  and Crossing Actions," Proc. HFES Annual Meeting, 69(1):821-825, 2025.

Distinguishes three physical temporal anchors relative to decision time t0 = 0:
  1. t_prep  : First upper-body (head/shoulder-to-hip) preparatory shift
  2. t_step  : First lower-limb (ankle/foot) step swing displacement
  3. t_speed : BEV center-of-mass speed threshold crossing
And provides strictly separated Track-A (5-frame blind) and Track-B (full-video frame anchor)
human annotation schemas and alignment scoring without fabricating human labels.
"""
from __future__ import annotations

import numpy as np


def compute_blazepose_sequence_multi_anchors(
    j_seq: np.ndarray,
    rel_times_s: np.ndarray,
    speed_onset_s: float,
    prep_shift_thr_m: float = 0.045,
    step_swing_thr_m: float = 0.080,
) -> dict[str, float | str | bool]:
    """Compute 3D-landmark physical anchors (t_prep_3d_s, t_step_3d_s) vs. t_speed_bev_s.

    j_seq: (L, 33, 3) 3D BlazePose coordinates ordered along rel_times_s (e.g. -0.40s .. +2.80s).
    """
    j = np.asarray(j_seq, dtype=np.float64)
    ts = np.asarray(rel_times_s, dtype=np.float64)
    fin = np.isfinite(j).all(axis=-1)
    xyz = np.where(fin[..., None], j, 0.0)

    head_idx = [0, 2, 5, 7, 8]
    hm = fin[:, head_idx]
    up_ok = hm.any(axis=-1) & fin[:, 11] & fin[:, 12] & fin[:, 23] & fin[:, 24]
    lo_ok = fin[:, 23] & fin[:, 24] & fin[:, 27] & fin[:, 28]

    head_xy = np.sum(xyz[:, head_idx, :2] * hm[..., None], axis=1) / np.maximum(hm.sum(axis=-1, keepdims=True), 1.0)
    sh_xy = 0.5 * (xyz[:, 11, :2] + xyz[:, 12, :2])
    hp_xy = 0.5 * (xyz[:, 23, :2] + xyz[:, 24, :2])
    upper_rel = 0.5 * (head_xy - hp_xy) + 0.5 * (sh_xy - hp_xy)

    l_ank_rel = xyz[:, 27, :2] - hp_xy
    r_ank_rel = xyz[:, 28, :2] - hp_xy
    ank_span = np.linalg.norm(xyz[:, 27, :2] - xyz[:, 28, :2], axis=-1)

    # Reference baseline from earliest valid frame in [-0.40s, 0.0s]
    hist_u = np.flatnonzero(up_ok & (ts <= 0.001))
    hist_l = np.flatnonzero(lo_ok & (ts <= 0.001))
    t_spd = float(speed_onset_s)

    t_prep = float("nan")
    t_prep_all = float("nan")
    if len(hist_u) >= 1:
        u0 = upper_rel[hist_u[0]]
        for idx in np.flatnonzero(up_ok & (ts > ts[hist_u[0]] + 1e-4)):
            if float(np.linalg.norm(upper_rel[idx] - u0)) >= float(prep_shift_thr_m):
                t_prep_all = float(ts[idx])
                if ts[idx] <= t_spd + 1e-4:
                    t_prep = float(ts[idx])
                break

    # Automated planar ankle-to-hip / inter-ankle 8cm proxy (NOT vertical ground foot-liftoff)
    t_step = float("nan")
    t_step_all = float("nan")
    if len(hist_l) >= 1:
        la0, ra0, sp0 = l_ank_rel[hist_l[0]], r_ank_rel[hist_l[0]], ank_span[hist_l[0]]
        for idx in np.flatnonzero(lo_ok & (ts > ts[hist_l[0]] + 1e-4)):
            swing = max(
                float(np.linalg.norm(l_ank_rel[idx] - la0)),
                float(np.linalg.norm(r_ank_rel[idx] - ra0)),
                abs(float(ank_span[idx] - sp0)),
            )
            if swing >= float(step_swing_thr_m):
                t_step_all = float(ts[idx])
                if ts[idx] <= t_spd + 1e-4:
                    t_step = float(ts[idx])
                break

    # Classify t0 = 0 relative to automated proxy hierarchy (two-sided untruncated + pre-speed)
    if np.isfinite(t_step) and t_step <= 1e-6:
        regime_at_t0 = "step_already_started_before_t0"
    elif np.isfinite(t_prep) and t_prep <= 1e-6:
        regime_at_t0 = "prep_started_step_not_yet_at_t0"
    elif np.isfinite(t_prep) or np.isfinite(t_step):
        regime_at_t0 = "truly_pre_preparatory_at_t0"
    else:
        regime_at_t0 = "pose_missing_or_subthreshold_before_speed"

    return {
        "t_prep_3d_s": t_prep,
        "t_step_3d_s": t_step,
        "t_prep_proxy_untruncated_s": t_prep_all,
        "t_ankle_proxy_untruncated_s": t_step_all,
        "t_speed_bev_s": t_spd,
        "lag_speed_minus_step_s": (t_spd - t_step) if np.isfinite(t_step) else float("nan"),
        "lag_speed_minus_ankle_proxy_untruncated_s": (t_spd - t_step_all) if np.isfinite(t_step_all) else float("nan"),
        "ankle_proxy_occurs_after_speed": bool(np.isfinite(t_step_all) and (t_step_all > t_spd + 1e-4)),
        "lag_step_minus_prep_s": (t_step - t_prep) if (np.isfinite(t_step) and np.isfinite(t_prep)) else float("nan"),
        "regime_at_t0": regime_at_t0,
        "has_valid_hist_upper": bool(len(hist_u) >= 1),
        "has_valid_hist_lower": bool(len(hist_l) >= 1),
    }


def summarize_multi_anchor_alarm_hits(
    anchor_records: list[dict],
    alarms_t0: np.ndarray,
    y_start: np.ndarray,
) -> dict[str, int | float | None]:
    """Decompose t0 alarms on true starters across Wang & Tian (2025) 3-anchor regimes."""
    al = np.asarray(alarms_t0, dtype=bool)
    ys = np.asarray(y_start, dtype=bool)
    st_idx = np.flatnonzero(ys)
    hits = np.flatnonzero(ys & al)

    counts = {
        "n_starters_total": int(len(st_idx)),
        "n_hits_before_speed": int(len(hits)),
        "hits_truly_pre_preparatory": 0,
        "hits_prep_started_step_not_yet": 0,
        "hits_step_already_started_before_t0": 0,
        "hits_pose_missing_or_subthreshold": 0,
        "starters_truly_pre_preparatory_at_t0": 0,
        "starters_prep_started_step_not_yet_at_t0": 0,
        "starters_step_already_started_before_t0": 0,
        "starters_pose_missing_or_subthreshold": 0,
    }
    lags_sp_st, lags_sp_all, lags_st_pr = [], [], []
    n_after_spd = 0
    for i in st_idx:
        rec = anchor_records[int(i)]
        rg = str(rec["regime_at_t0"])
        if rg == "truly_pre_preparatory_at_t0":
            counts["starters_truly_pre_preparatory_at_t0"] += 1
        elif rg == "prep_started_step_not_yet_at_t0":
            counts["starters_prep_started_step_not_yet_at_t0"] += 1
        elif rg == "step_already_started_before_t0":
            counts["starters_step_already_started_before_t0"] += 1
        else:
            counts["starters_pose_missing_or_subthreshold"] += 1
        if np.isfinite(rec["lag_speed_minus_step_s"]):
            lags_sp_st.append(float(rec["lag_speed_minus_step_s"]))
        if np.isfinite(rec.get("lag_speed_minus_ankle_proxy_untruncated_s", float("nan"))):
            lags_sp_all.append(float(rec["lag_speed_minus_ankle_proxy_untruncated_s"]))
        if bool(rec.get("ankle_proxy_occurs_after_speed", False)):
            n_after_spd += 1
        if np.isfinite(rec["lag_step_minus_prep_s"]):
            lags_st_pr.append(float(rec["lag_step_minus_prep_s"]))

    for i in hits:
        rg = str(anchor_records[int(i)]["regime_at_t0"])
        if rg == "truly_pre_preparatory_at_t0":
            counts["hits_truly_pre_preparatory"] += 1
        elif rg == "prep_started_step_not_yet_at_t0":
            counts["hits_prep_started_step_not_yet"] += 1
        elif rg == "step_already_started_before_t0":
            counts["hits_step_already_started_before_t0"] += 1
        else:
            counts["hits_pose_missing_or_subthreshold"] += 1

    counts["n_measurable_pre_speed_ankle_proxy"] = len(lags_sp_st)
    counts["n_measurable_untruncated_ankle_proxy"] = len(lags_sp_all)
    counts["n_ankle_proxy_occurs_after_speed"] = n_after_spd
    counts["median_lag_speed_minus_step_ms"] = round(float(np.median(lags_sp_st) * 1000.0), 1) if lags_sp_st else None
    counts["median_lag_speed_minus_ankle_proxy_untruncated_ms"] = (
        round(float(np.median(lags_sp_all) * 1000.0), 1) if lags_sp_all else None
    )
    counts["min_lag_speed_minus_ankle_proxy_untruncated_ms"] = (
        round(float(np.min(lags_sp_all) * 1000.0), 1) if lags_sp_all else None
    )
    counts["median_lag_step_minus_prep_ms"] = round(float(np.median(lags_st_pr) * 1000.0), 1) if lags_st_pr else None
    return counts


def build_two_track_human_kit_csvs(case_ids: list[str]) -> tuple[str, str]:
    """Return strictly separated CSV templates for Track-A (5-frame blind) and Track-B (full-video)."""
    track_a = ["case_id,rater_id,decision_5f(will_start|stay_still|cannot_tell),primary_cue(head_shoulder|trunk_lean|lower_limb|none),confidence_1to3,notes"]
    track_b = ["case_id,annotator_id,state_at_t0(standing_still|already_moving),first_visible_prep_rel_frame,first_visible_step_rel_frame,visibility_at_t0(clear|partial_upper_only|heavy_occlusion),notes"]
    for cid in case_ids:
        track_a.append(f"{cid},,,,,")
        track_b.append(f"{cid},,,,,,")
    return "\n".join(track_a) + "\n", "\n".join(track_b) + "\n"


def score_two_track_human_annotations(
    track_a_decisions: dict[str, str],
    track_b_anchors: dict[str, dict[str, float | str | None]],
    true_is_start: dict[str, bool],
    model_alarm_t0: dict[str, bool],
) -> dict[str, int | float]:
    """Deterministic scorer once independent human Track-A and Track-B sheets are returned.

    Never conflates missing/unobservable human anchors with pre-preparatory hits:
      - both prep and step missing -> model_hits_indeterminate_missing_anchors
      - prep missing while step > 0 -> model_hits_before_step_prep_missing
    """
    cids = sorted(true_is_start)
    pos = [c for c in cids if true_is_start[c]]
    neg = [c for c in cids if not true_is_start[c]]
    hum_hit = sum(1 for c in pos if track_a_decisions.get(c) == "will_start")
    hum_abstain = sum(1 for c in pos if track_a_decisions.get(c) == "cannot_tell")
    hum_fa = sum(1 for c in neg if track_a_decisions.get(c) == "will_start")
    mod_pre_prep, mod_prep, mod_step, mod_before_step_no_prep, mod_indet = 0, 0, 0, 0, 0
    for c in pos:
        if not model_alarm_t0.get(c, False):
            continue
        anc = track_b_anchors.get(c, {})
        raw_p, raw_s = anc.get("first_visible_prep_rel_frame"), anc.get("first_visible_step_rel_frame")
        tp = float("nan") if raw_p in (None, "") else float(raw_p)
        ts = float("nan") if raw_s in (None, "") else float(raw_s)
        if not np.isfinite(tp) and not np.isfinite(ts):
            mod_indet += 1
        elif np.isfinite(ts) and ts <= 0.0:
            mod_step += 1
        elif np.isfinite(tp) and tp <= 0.0:
            mod_prep += 1
        elif np.isfinite(tp) and tp > 0.0:
            mod_pre_prep += 1
        else:
            mod_before_step_no_prep += 1
    return {
        "n_positive_cases": len(pos),
        "n_negative_controls": len(neg),
        "human_5f_hit_count": hum_hit,
        "human_5f_abstain_on_positives": hum_abstain,
        "human_5f_false_alarm_count": hum_fa,
        "model_hits_pre_visible_prep": mod_pre_prep,
        "model_hits_during_visible_prep_before_step": mod_prep,
        "model_hits_after_visible_step_started": mod_step,
        "model_hits_before_step_prep_missing": mod_before_step_no_prep,
        "model_hits_indeterminate_missing_anchors": mod_indet,
    }
