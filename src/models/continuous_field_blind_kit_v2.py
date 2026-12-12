"""Continuous-video 4-timestamp, 7-label dual-rater field blind-evaluation scorer (v2).

Supports full negative retention (`straight_pass`, `quiet_standing`, `pose_active_non_starter`),
4 causal timestamps (`reappear_frame`, `prep_frame`, `foot_liftoff_frame`, `turn_onset_frame`),
per-model `first_start_alarm_frame`, false alarms per hour (`FA/hr`), pre-locked `>= 0.3 s`
early-detection rate, miss count, and post-reappearance pre-liftoff lead time in milliseconds.
"""
from __future__ import annotations

import csv
import io
import numpy as np

VALID_V2_LABELS = (
    "step_start",
    "turn_left",
    "turn_right",
    "straight_pass",
    "quiet_standing",
    "pose_active_non_starter",
    "cannot_tell",
)
NEGATIVE_NON_STARTER_LABELS = ("quiet_standing", "pose_active_non_starter", "straight_pass")


def _opt_int(val: str | None) -> int | None:
    s = (val or "").strip()
    return int(s) if s != "" else None


def parse_continuous_field_rater_row(
    row: dict[str, str], min_f: int = 0, max_f: int = 36000
) -> dict[str, object]:
    """Parse & validate one rater row with 7 outcome labels and 4 causal timestamps."""
    st = (row.get("outcome_label") or "").strip()
    if not st:
        return {"blank": True}
    if st not in VALID_V2_LABELS:
        raise ValueError(f"Invalid v2 outcome_label: {st!r}")

    f_reap = _opt_int(row.get("reappear_frame"))
    f_prep = _opt_int(row.get("prep_frame"))
    f_lift = _opt_int(row.get("foot_liftoff_frame"))
    f_turn = _opt_int(row.get("turn_onset_frame"))
    dur_f = _opt_int(row.get("track_duration_frames"))

    for nm, fv in (("reappear", f_reap), ("prep", f_prep), ("liftoff", f_lift), ("turn", f_turn)):
        if fv is not None and not (min_f <= fv <= max_f):
            raise ValueError(f"{nm}_frame={fv} outside [{min_f}, {max_f}]")
    if dur_f is not None and dur_f <= 0:
        raise ValueError(f"track_duration_frames must be > 0, got {dur_f}")

    if st in ("quiet_standing", "pose_active_non_starter", "straight_pass", "cannot_tell"):
        if f_lift is not None or f_turn is not None:
            raise ValueError(f"Negative/indeterminate label {st!r} must not set liftoff or turn frame")
    if st == "step_start" and f_lift is None:
        raise ValueError("step_start requires foot_liftoff_frame")
    if st in ("turn_left", "turn_right") and f_turn is None:
        raise ValueError(f"{st} requires turn_onset_frame")

    if f_reap is not None and f_prep is not None and f_prep < f_reap:
        raise ValueError(f"prep_frame ({f_prep}) precedes reappear_frame ({f_reap})")
    if f_lift is not None:
        if f_reap is None or f_lift < f_reap:
            raise ValueError(f"foot_liftoff_frame ({f_lift}) requires reappear_frame <= liftoff")
        if f_prep is not None and f_prep > f_lift:
            raise ValueError(f"prep_frame ({f_prep}) > foot_liftoff_frame ({f_lift})")
    if f_turn is not None:
        if f_reap is None or f_turn < f_reap:
            raise ValueError(f"turn_onset_frame ({f_turn}) requires reappear_frame <= turn_onset")
        if f_prep is not None and f_prep > f_turn:
            raise ValueError(f"prep_frame ({f_prep}) > turn_onset_frame ({f_turn})")

    return {
        "blank": False, "label": st, "reappear": f_reap, "prep": f_prep,
        "liftoff": f_lift, "turn": f_turn, "dur_frames": dur_f,
    }


def score_continuous_field_blind_kit_v2(
    csv_r1: str,
    csv_r2: str,
    model_arms_pred: dict[str, dict[str, dict[str, object]]],
    fps: float = 10.0,
    video_duration_hours: float | None = None,
    locked_min_lead_s: float = 0.30,
    reference_arm: str = "Pose_Disabled",
    min_f: int = 0,
    max_f: int = 36000,
) -> dict[str, object]:
    """Score continuous-video dual-rater field kit across multiple model arms (`FA/hr`, `>=0.3s` rate, lead ms)."""
    r1 = {r["track_id"].strip(): r for r in csv.DictReader(io.StringIO(csv_r1)) if (r.get("track_id") or "").strip()}
    r2 = {r["track_id"].strip(): r for r in csv.DictReader(io.StringIO(csv_r2)) if (r.get("track_id") or "").strip()}
    if set(r1) != set(r2):
        raise ValueError("Rater track_id sets do not match")

    p1 = {k: parse_continuous_field_rater_row(v, min_f, max_f) for k, v in r1.items()}
    p2 = {k: parse_continuous_field_rater_row(v, min_f, max_f) for k, v in r2.items()}
    if all(v["blank"] for v in p1.values()) and all(v["blank"] for v in p2.values()):
        return {"status": "未收表，κ 不可计算", "cohens_kappa": None, "completed_tracks": 0}

    labs1, labs2 = [], []
    both_ct, step_tracks, neg_tracks, turn_tracks = 0, [], [], []
    neg_ped_frames = 0
    for tid in sorted(p1):
        a, b = p1[tid], p2[tid]
        if a["blank"] or b["blank"]:
            continue
        labs1.append(a["label"])
        labs2.append(b["label"])
        if a["label"] == "cannot_tell" and b["label"] == "cannot_tell":
            both_ct += 1
        if a["liftoff"] is not None and b["liftoff"] is not None:
            step_tracks.append((tid, max(int(a["reappear"]), int(b["reappear"])), min(int(a["liftoff"]), int(b["liftoff"]))))
        elif a["label"] in NEGATIVE_NON_STARTER_LABELS and b["label"] in NEGATIVE_NON_STARTER_LABELS:
            neg_cls = a["label"] if a["label"] == b["label"] else "mixed_non_starter"
            neg_tracks.append((tid, neg_cls))
            neg_ped_frames += int(a["dur_frames"] or b["dur_frames"] or 30)
        if a["label"] == b["label"] and a["label"] in ("turn_left", "turn_right"):
            turn_tracks.append((tid, str(a["label"])))

    n_c = len(labs1)
    po = sum(x == y for x, y in zip(labs1, labs2)) / max(n_c, 1)
    pe = sum((labs1.count(c) / max(n_c, 1)) * (labs2.count(c) / max(n_c, 1)) for c in VALID_V2_LABELS)
    kap = None if pe >= 1.0 - 1e-12 else round((po - pe) / (1.0 - pe), 4)
    neg_ped_hr = max(neg_ped_frames / float(fps) / 3600.0, 1e-9)
    cam_hr = float(video_duration_hours) if (video_duration_hours is not None and video_duration_hours > 0) else neg_ped_hr
    arms_out: dict[str, dict[str, object]] = {}
    lead_by_arm_tid: dict[str, dict[str, float]] = {}
    early_set_by_arm: dict[str, set[str]] = {}
    n_step = len(step_tracks)

    for anm, pred_map in model_arms_pred.items():
        strict_hits, early_ge_lock, misses, premature_occ = 0, 0, 0, 0
        leads_ms: dict[str, float] = {}
        fp_tot, fp_by_cls = 0, {"quiet_standing": 0, "pose_active_non_starter": 0, "straight_pass": 0, "mixed_non_starter": 0}
        turn_ok = 0

        for tid, f_reap_c, f_lift_c in step_tracks:
            fa = (pred_map.get(tid) or {}).get("first_start_alarm_frame")
            if fa is None or int(fa) >= f_lift_c:
                misses += 1
            elif int(fa) < f_reap_c:
                premature_occ += 1
                misses += 1
            else:
                strict_hits += 1
                ld_s = (f_lift_c - int(fa)) / float(fps)
                leads_ms[tid] = ld_s * 1000.0
                if ld_s + 1e-9 >= locked_min_lead_s:
                    early_ge_lock += 1

        for tid, ncls in neg_tracks:
            fa = (pred_map.get(tid) or {}).get("first_start_alarm_frame")
            if fa is not None:
                fp_tot += 1
                fp_by_cls[ncls] = fp_by_cls.get(ncls, 0) + 1

        for tid, tdir in turn_tracks:
            if (pred_map.get(tid) or {}).get("selected_turn_dir") == tdir:
                turn_ok += 1

        lead_by_arm_tid[anm] = leads_ms
        early_set_by_arm[anm] = {t for t, ms in leads_ms.items() if ms + 1e-6 >= locked_min_lead_s * 1000.0}
        vals = list(leads_ms.values())
        arms_out[anm] = {
            "false_alarms_total": fp_tot,
            "negative_tracks_denom": len(neg_tracks),
            "false_alarms_by_negative_stratum": fp_by_cls,
            "false_alarms_per_camera_hour": round(fp_tot / cam_hr, 3),
            "false_alarms_per_ped_exposure_hour": round(fp_tot / neg_ped_hr, 3),
            "detected_early_ge_locked_s_num": early_ge_lock,
            "detected_early_ge_locked_s_denom": n_step,
            "detected_early_ge_locked_s_rate": round(early_ge_lock / max(n_step, 1), 4),
            "strict_post_reappear_pre_liftoff_hits": strict_hits,
            "miss_count": misses,
            "premature_pre_reappear_alarm_count": premature_occ,
            "mean_pre_liftoff_lead_ms": round(float(np.mean(vals)), 2) if vals else None,
            "median_pre_liftoff_lead_ms": round(float(np.median(vals)), 2) if vals else None,
            "turn_dir_correct": turn_ok,
            "turn_dir_denom": len(turn_tracks),
        }

    paired_vs_ref: dict[str, dict[str, object]] = {}
    if reference_arm in arms_out:
        ref_leads = lead_by_arm_tid[reference_arm]
        ref_early = early_set_by_arm[reference_arm]
        for anm in arms_out:
            if anm == reference_arm:
                continue
            common = sorted(set(lead_by_arm_tid[anm]) & set(ref_leads))
            diffs = [lead_by_arm_tid[anm][t] - ref_leads[t] for t in common]
            paired_vs_ref[f"{anm}_minus_{reference_arm}"] = {
                "extra_early_hits_ge_locked_s": len(early_set_by_arm[anm]) - len(ref_early),
                "newly_early_detected_tracks": len(early_set_by_arm[anm] - ref_early),
                "lost_early_detected_tracks": len(ref_early - early_set_by_arm[anm]),
                "common_pre_liftoff_hit_count": len(common),
                "common_hit_mean_lead_gain_ms": round(float(np.mean(diffs)), 2) if diffs else None,
                "fa_per_camera_hour_diff": round(
                    arms_out[anm]["false_alarms_per_camera_hour"] - arms_out[reference_arm]["false_alarms_per_camera_hour"], 3
                ),
            }

    return {
        "status": "scored",
        "completed_tracks": n_c,
        "cohens_kappa": kap,
        "valid_both_explicit_cannot_tell": both_ct,
        "locked_min_lead_s": locked_min_lead_s,
        "fps": fps,
        "camera_duration_hours": round(cam_hr, 6),
        "pedestrian_negative_exposure_hours": round(neg_ped_hr, 6),
        "consensus_counts": {
            "step_start": n_step,
            "negative_non_starters": len(neg_tracks),
            "turns": len(turn_tracks),
        },
        "arms": arms_out,
        "paired_vs_reference": paired_vs_ref,
    }
