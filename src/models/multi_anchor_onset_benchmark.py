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
    fut_l = np.flatnonzero(lo_ok & (ts > ts[hist_l[0]] + 1e-4)) if len(hist_l) >= 1 else np.array([], dtype=np.int64)
    max_swing = float("nan")
    if len(hist_l) >= 1 and len(fut_l) >= 1:
        la0, ra0, sp0 = l_ank_rel[hist_l[0]], r_ank_rel[hist_l[0]], ank_span[hist_l[0]]
        max_swing = 0.0
        for idx in fut_l:
            swing = max(
                float(np.linalg.norm(l_ank_rel[idx] - la0)),
                float(np.linalg.norm(r_ank_rel[idx] - ra0)),
                abs(float(ank_span[idx] - sp0)),
            )
            max_swing = max(max_swing, swing)
            if not np.isfinite(t_step_all) and swing >= float(step_swing_thr_m):
                t_step_all = float(ts[idx])
                if ts[idx] <= t_spd + 1e-4:
                    t_step = float(ts[idx])

    n_lo_valid = int(lo_ok.sum())
    lo_cov = float(n_lo_valid) / max(len(ts), 1)
    if np.isfinite(t_step_all):
        unmeas_reason = "measured"
    elif len(hist_l) == 0 or len(fut_l) == 0:
        unmeas_reason = "no_3d_pose_baseline_or_future"
    elif lo_cov >= 0.80 - 1e-9:
        unmeas_reason = "pose_present_subthreshold_8cm_continuous_ge80pct"
    else:
        unmeas_reason = "pose_present_subthreshold_8cm_partial_lt80pct"

    # Classify t0 = 0: require finite t_step > 0 before claiming step_not_yet or truly_pre_preparatory
    if np.isfinite(t_step) and t_step <= 1e-6:
        regime_at_t0 = "step_already_started_before_t0"
    elif np.isfinite(t_step) and t_step > 1e-6 and np.isfinite(t_prep) and t_prep <= 1e-6:
        regime_at_t0 = "prep_started_step_not_yet_at_t0"
    elif np.isfinite(t_step) and t_step > 1e-6:
        regime_at_t0 = "truly_pre_preparatory_at_t0" if (not np.isfinite(t_prep) or t_prep > 1e-6) else "prep_started_step_not_yet_at_t0"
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
        "unmeasured_ankle_reason": unmeas_reason,
        "n_valid_lower_frames": n_lo_valid,
        "lower_frame_coverage_rate": round(lo_cov, 4),
        "max_planar_ankle_swing_m": max_swing,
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
        "hits_no_3d_pose_baseline_or_future": 0,
        "hits_pose_present_subthreshold_8cm": 0,
        "hits_pose_continuous_ge80pct_subthreshold_8cm": 0,
        "hits_pose_partial_lt80pct_subthreshold_8cm": 0,
        "starters_truly_pre_preparatory_at_t0": 0,
        "starters_prep_started_step_not_yet_at_t0": 0,
        "starters_step_already_started_before_t0": 0,
        "starters_pose_missing_or_subthreshold": 0,
        "starters_no_3d_pose_baseline_or_future": 0,
        "starters_pose_present_subthreshold_8cm": 0,
        "starters_pose_continuous_ge80pct_subthreshold_8cm": 0,
        "starters_pose_partial_lt80pct_subthreshold_8cm": 0,
    }
    lags_sp_st, lags_sp_all, lags_st_pr = [], [], []
    n_after_spd = 0
    for i in st_idx:
        rec = anchor_records[int(i)]
        rg = str(rec["regime_at_t0"])
        ur = str(rec.get("unmeasured_ankle_reason", "no_3d_pose_baseline_or_future"))
        if rg == "truly_pre_preparatory_at_t0":
            counts["starters_truly_pre_preparatory_at_t0"] += 1
        elif rg == "prep_started_step_not_yet_at_t0":
            counts["starters_prep_started_step_not_yet_at_t0"] += 1
        elif rg == "step_already_started_before_t0":
            counts["starters_step_already_started_before_t0"] += 1
        else:
            counts["starters_pose_missing_or_subthreshold"] += 1
            if ur == "no_3d_pose_baseline_or_future":
                counts["starters_no_3d_pose_baseline_or_future"] += 1
            else:
                counts["starters_pose_present_subthreshold_8cm"] += 1
                if ur == "pose_present_subthreshold_8cm_continuous_ge80pct":
                    counts["starters_pose_continuous_ge80pct_subthreshold_8cm"] += 1
                elif ur == "pose_present_subthreshold_8cm_partial_lt80pct":
                    counts["starters_pose_partial_lt80pct_subthreshold_8cm"] += 1
        if np.isfinite(rec["lag_speed_minus_step_s"]):
            lags_sp_st.append(float(rec["lag_speed_minus_step_s"]))
        if np.isfinite(rec.get("lag_speed_minus_ankle_proxy_untruncated_s", float("nan"))):
            lags_sp_all.append(float(rec["lag_speed_minus_ankle_proxy_untruncated_s"]))
        if bool(rec.get("ankle_proxy_occurs_after_speed", False)):
            n_after_spd += 1
        if np.isfinite(rec["lag_step_minus_prep_s"]):
            lags_st_pr.append(float(rec["lag_step_minus_prep_s"]))

    for i in hits:
        rec = anchor_records[int(i)]
        rg = str(rec["regime_at_t0"])
        ur = str(rec.get("unmeasured_ankle_reason", "no_3d_pose_baseline_or_future"))
        if rg == "truly_pre_preparatory_at_t0":
            counts["hits_truly_pre_preparatory"] += 1
        elif rg == "prep_started_step_not_yet_at_t0":
            counts["hits_prep_started_step_not_yet"] += 1
        elif rg == "step_already_started_before_t0":
            counts["hits_step_already_started_before_t0"] += 1
        else:
            counts["hits_pose_missing_or_subthreshold"] += 1
            if ur == "no_3d_pose_baseline_or_future":
                counts["hits_no_3d_pose_baseline_or_future"] += 1
            else:
                counts["hits_pose_present_subthreshold_8cm"] += 1
                if ur == "pose_present_subthreshold_8cm_continuous_ge80pct":
                    counts["hits_pose_continuous_ge80pct_subthreshold_8cm"] += 1
                elif ur == "pose_present_subthreshold_8cm_partial_lt80pct":
                    counts["hits_pose_partial_lt80pct_subthreshold_8cm"] += 1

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
    mod_pre_prep, mod_prep, mod_step = 0, 0, 0
    mod_before_step_no_prep, mod_indet = 0, 0
    mod_prep_seen_step_missing, mod_pre_prep_step_missing, mod_incons = 0, 0, 0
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
            if np.isfinite(tp) and tp > ts:
                mod_incons += 1
        elif not np.isfinite(ts):
            if tp <= 0.0:
                mod_prep_seen_step_missing += 1
            else:
                mod_pre_prep_step_missing += 1
        elif not np.isfinite(tp):
            mod_before_step_no_prep += 1
        elif tp > ts:
            mod_incons += 1
        elif tp <= 0.0:
            mod_prep += 1
        else:
            mod_pre_prep += 1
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
        "model_hits_prep_seen_step_missing_indeterminate": mod_prep_seen_step_missing,
        "model_hits_pre_prep_step_missing_indeterminate": mod_pre_prep_step_missing,
        "model_hits_inconsistent_anchor_order_count": mod_incons,
        "model_hits_indeterminate_missing_anchors": mod_indet,
    }


def build_jrdb24_blind_dual_rater_kit(case_ids: list[str]) -> tuple[str, str]:
    """Return two independent blinded CSV sheets (Rater-1, Rater-2) with zero model-alarm exposure."""
    hdr = (
        "case_id,rater_id,prep_observable(yes|cannot_tell),first_visible_prep_rel_frame,"
        "step_observable(yes|cannot_tell),first_visible_step_rel_frame,"
        "visibility_at_t0(clear|partial_occlusion|heavy_occlusion),notes"
    )
    r1 = [hdr] + [f"{cid},R1,,,,,," for cid in case_ids]
    r2 = [hdr] + [f"{cid},R2,,,,,," for cid in case_ids]
    return "\n".join(r1) + "\n", "\n".join(r2) + "\n"


def _single_rater_stage_at_t0(anc: dict[str, float | str | None]) -> tuple[str, float, float]:
    rp, rs = anc.get("first_visible_prep_rel_frame"), anc.get("first_visible_step_rel_frame")
    tp = float("nan") if rp in (None, "") else float(rp)
    ts = float("nan") if rs in (None, "") else float(rs)
    if np.isfinite(ts) and ts <= 0.0:
        return "step_already_started", tp, ts
    if not np.isfinite(ts) or (np.isfinite(tp) and tp > ts):
        return "indeterminate", tp, ts
    if not np.isfinite(tp):
        return "before_step_prep_missing", tp, ts
    return ("during_prep_before_step" if tp <= 0.0 else "pre_visible_prep"), tp, ts


def score_dual_rater_jrdb24_blind_annotations(
    rater1_anchors: dict[str, dict[str, float | str | None]],
    rater2_anchors: dict[str, dict[str, float | str | None]],
    model_alarm_t0: dict[str, bool],
    frame_tol: int = 2,
    fps: float = 15.0,
) -> dict[str, int | float | dict | None]:
    """Score two blinded raters on JRDB-24 starts: agreement, indeterminate counts, and 8-hit stage audit."""
    cids = sorted(model_alarm_t0)
    n = len(cids)
    cats = ("pre_visible_prep", "during_prep_before_step", "before_step_prep_missing", "step_already_started", "indeterminate")
    s1_list, s2_list, dp_abs, ds_abs = [], [], [], []
    cons_all = {k: 0 for k in ("pre_visible_prep", "during_prep_before_step", "before_step_prep_missing", "step_already_started_either_rater", "indeterminate_or_disagreed")}
    cons_hits = dict(cons_all)
    for c in cids:
        st1, tp1, ts1 = _single_rater_stage_at_t0(rater1_anchors.get(c, {}))
        st2, tp2, ts2 = _single_rater_stage_at_t0(rater2_anchors.get(c, {}))
        s1_list.append(st1)
        s2_list.append(st2)
        if np.isfinite(tp1) and np.isfinite(tp2):
            dp_abs.append(abs(tp1 - tp2))
        if np.isfinite(ts1) and np.isfinite(ts2):
            ds_abs.append(abs(ts1 - ts2))
        if st1 == "step_already_started" or st2 == "step_already_started":
            ck = "step_already_started_either_rater"
        elif st1 == "indeterminate" or st2 == "indeterminate":
            ck = "indeterminate_or_disagreed"
        elif st1 == st2:
            ck = st1
        else:
            ck = "during_prep_before_step" if ("during_prep_before_step" in (st1, st2)) else "before_step_prep_missing"
        cons_all[ck] += 1
        if model_alarm_t0.get(c, False):
            cons_hits[ck] += 1

    po = sum(1 for a, b in zip(s1_list, s2_list) if a == b) / max(n, 1)
    pe = sum((s1_list.count(k) / max(n, 1)) * (s2_list.count(k) / max(n, 1)) for k in cats)
    kappa = (po - pe) / max(1.0 - pe, 1e-12) if pe < 1.0 - 1e-9 else (1.0 if po > 0.999 else 0.0)
    return {
        "n_starts_total": n,
        "n_model_hits_before_speed": int(sum(1 for c in cids if model_alarm_t0[c])),
        "stage_exact_agreement_rate": round(float(po), 4),
        "stage_cohens_kappa": round(float(kappa), 4),
        "rater1_indeterminate_count": int(s1_list.count("indeterminate")),
        "rater2_indeterminate_count": int(s2_list.count("indeterminate")),
        "either_rater_indeterminate_count": int(sum(1 for a, b in zip(s1_list, s2_list) if a == "indeterminate" or b == "indeterminate")),
        "both_raters_indeterminate_count": int(sum(1 for a, b in zip(s1_list, s2_list) if a == "indeterminate" and b == "indeterminate")),
        "prep_frame_mae_frames": round(float(np.mean(dp_abs)), 3) if dp_abs else None,
        "step_frame_mae_frames": round(float(np.mean(ds_abs)), 3) if ds_abs else None,
        "step_frame_mae_ms": round(float(np.mean(ds_abs) * 1000.0 / fps), 1) if ds_abs else None,
        "step_within_tol_rate": round(float(np.mean([d <= frame_tol for d in ds_abs])), 4) if ds_abs else None,
        "consensus_all_24_starts": cons_all,
        "consensus_8_model_hits": cons_hits,
        "consensus_confirmed_pre_step_hits": int(
            cons_hits["pre_visible_prep"] + cons_hits["during_prep_before_step"] + cons_hits["before_step_prep_missing"]
        ),
    }
