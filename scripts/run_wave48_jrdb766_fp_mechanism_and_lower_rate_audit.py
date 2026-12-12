"""Wave 48: JRDB-766 Non-Starter False-Alarm Suppression Mechanism Audit (78/742 -> 63/742)
& Standalone Measurement of JRDB Lower-Limb Temporal-Rate Removal + 25-Draw Leak-Free Noise Control.

Note on Fig. 25(c) compatibility:
  Wave 42/43 result JSONs and Fig. 25(c) remain untouched so Fig. 25(c) continues to mark the
  historical Wave 42/43 JRDB `-3 lower-rate` slot as `Not Tested` (`未测`) per Wave 45 Task I.1.
  This standalone Wave 48 experiment conducts the previously unmeasured JRDB-766 ablation cleanly
  from scratch and decomposes WHERE full 3D pose suppresses the 15 non-starter false alarms
  (78/742 -> 63/742 at identical 8/24 speed-precursor hits: J01, J10, J13, J15, J17, J20, J22, J24).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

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
from src.models.cephalocaudal_and_car_gaze import extract_blazepose33_cephalocaudal_and_gaze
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


def _collect_jrdb_stationary_episodes(repo_root: Path) -> dict[str, np.ndarray]:
    jrdb_dir = repo_root / "reviews/jrdb_development"
    odom_spec = json.loads((jrdb_dir / "train_split_odometry.json").read_text(encoding="utf-8"))["recordings"]
    tr_arc = FullZipRangeArchive(ST_URL, ST_BYTES)
    kp_arc = FullZipRangeArchive(KP_URL, KP_BYTES)
    od_arc = FullZipRangeArchive(OD_URL, OD_BYTES)
    roster = [(sc, f"jrdb/data/train/{sc}_shift_0.ndjson", False) for sc in sorted(odom_spec)] + [
        (sc, mem, True) for sc, mem in BLIND_VAULT_MEMBERS
    ]
    hm2, fm7 = np.ones(2, dtype=np.float32), np.ones(FUTURE_STEPS, dtype=np.float32)
    rows: dict[str, list] = defaultdict(list)

    for sc, tr_mem, is_b in roster:
        _ = _audit_odom(od_arc.member(f"odometry/train/{sc}.json"))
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

        for person, rmap in sorted(tracks.items()):
            times = np.asarray(sorted(rmap))
            next_free_f = -10**9
            for _, run in enumerate(np.split(times, np.flatnonzero(np.diff(times) != STEP) + 1)):
                if len(run) < 2:
                    continue
                for off in range(len(run) - 1):
                    f0, f1 = int(run[off]), int(run[off + 1])
                    h_xy = np.stack([by_fr[f0][person], by_fr[f1][person]], axis=0)
                    v_c = float(np.linalg.norm(h_xy[1] - h_xy[0]) / 0.4)
                    if v_c > 0.20 or f0 < next_free_f:
                        continue
                    next_free_f = f1 + FUTURE_STEPS * STEP + 1
                    if off + 1 + FUTURE_STEPS >= len(run):
                        continue
                    fut_f = [int(x) for x in run[off + 2 : off + 2 + FUTURE_STEPS]]
                    t_xy = np.stack([by_fr[fk][person] for fk in fut_f], axis=0)
                    ya, _, on = compute_action_labels_with_onset(h_xy - h_xy[-1:], hm2, t_xy - h_xy[-1:], fm7, dt=0.4, min_run=2)
                    ed12, nm12 = _jrdb_edges(by_fr, f0, f1, person)
                    bx2 = np.stack([boxes[person][f0], boxes[person][f1]], axis=0)
                    j5 = np.full((5, 33, 3), np.nan, dtype=np.float64)
                    for si_o, fo in enumerate(POSE_OFFSETS):
                        if (person, f1 + fo) in poses:
                            j5[si_o] = poses[(person, f1 + fo)]
                    rows["history"].append(h_xy)
                    rows["truth"].append(t_xy)
                    rows["boxes_2d"].append(bx2)
                    rows["joints"].append(j5)
                    rows["edges"].append(ed12)
                    rows["nbr_mask"].append(nm12)
                    rows["y_start"].append(bool(ya[0]))
                    rows["onset_idx"].append(int(on[0]))
                    rows["is_blind"].append(bool(is_b))
                    rows["scene"].append(sc)
                    rows["location"].append(_scene_location(sc))
                    rows["v_causal"].append(v_c)

    return {k: np.asarray(v) for k, v in rows.items()}


def run_jrdb766_fp_and_lower_rate_audit(repo_root: Path, n_draws: int = 25) -> dict:
    d = _collect_jrdb_stationary_episodes(repo_root)
    hist, truth = d["history"].astype(np.float64), d["truth"].astype(np.float64)
    boxes, joints = d["boxes_2d"].astype(np.float64), d["joints"].astype(np.float64)
    edges, nbrm = d["edges"].astype(np.float64), d["nbr_mask"].astype(np.float64)
    ys, on_i = d["y_start"].astype(bool), d["onset_idx"].astype(np.int64)
    is_b, scene, loc = d["is_blind"].astype(bool), d["scene"], d["location"]
    v_causal = d["v_causal"].astype(np.float64)

    pf = build_jrdb_3d_pose_o2_features(joints)
    pv_np, be_np, sk_np, mp_np = pf["pose_vec_world"].numpy(), pf["bio_even"].numpy(), pf["signed_knee"].numpy(), pf["m_pose"].numpy()
    ceph = extract_blazepose33_cephalocaudal_and_gaze(joints, pv_np, be_np, sk_np)
    base_mot = build_causal_start_features(hist, boxes, edges, nbrm, None, None, None, None, 0.4, include_pose=False)
    up, lo = ceph["upper_feat10"], ceph["lower_feat8"]
    lo_zero_rates = lo.copy()
    lo_zero_rates[:, [5, 6, 7]] = 0.0

    arms = {
        "Motion_Only": base_mot,
        "Motion_Plus_UpperHeadShoulderTrunk": np.column_stack([base_mot, up]),
        "Motion_Plus_LowerKneeAnkle": np.column_stack([base_mot, lo]),
        "Motion_Plus_FullPose": np.column_stack([base_mot, up, lo]),
        "Motion_Plus_FullPose_ZeroLowerTemporalJitter": np.column_stack([base_mot, up, lo_zero_rates]),
    }

    tr, te = ~is_b, is_b
    u_true, meas = compute_initial_start_direction(truth - hist[:, -1:, :], on_i, ys, dt=0.4, target_window_s=0.80, min_disp_m=0.30)
    cm_w = fit_o2_equivariant_direction_weights(hist[tr], pv_np[tr], mp_np[tr], u_true[tr], meas[tr], loc[tr], 0.4, include_pose=False)
    cp_w = fit_o2_equivariant_direction_weights(hist[tr], pv_np[tr], mp_np[tr], u_true[tr], meas[tr], loc[tr], 0.4, include_pose=True)
    dpred_te = predict_start_directions(hist[te], pv_np[te], mp_np[te], cm_w, cp_w, 0.4)
    u_m_te, has_m_te = dpred_te["motion_ridge"]
    u_p_te, has_p_te = dpred_te["pose_equivariant"]

    al5, al10, arm_sum5, arm_sum10 = {}, {}, {}, {}
    for a, xa in arms.items():
        th_d, _ = calibrate_source_lolo_fpr_thresholds(xa[tr], ys[tr], loc[tr], budgets=(0.05, 0.10))
        md = fit_balanced_logistic_start(xa[tr], ys[tr], loc[tr])
        pte = predict_logistic_prob(xa[te], md)
        al5[a] = pte >= float(th_d["fpr_05pct"])
        al10[a] = pte >= float(th_d["fpr_10pct"])
        use_up = a in ("Motion_Plus_UpperHeadShoulderTrunk", "Motion_Plus_FullPose", "Motion_Plus_FullPose_ZeroLowerTemporalJitter")
        ev5 = evaluate_end_to_end_start_and_direction(al5[a], u_p_te if use_up else u_m_te, has_p_te if use_up else has_m_te, ys[te], on_i[te], u_true[te], meas[te], scene[te], dt=0.4)
        ev10 = evaluate_end_to_end_start_and_direction(al10[a], u_p_te if use_up else u_m_te, has_p_te if use_up else has_m_te, ys[te], on_i[te], u_true[te], meas[te], scene[te], dt=0.4)
        ev5.pop("_masks", None); ev10.pop("_masks", None)
        arm_sum5[a], arm_sum10[a] = ev5, ev10

    # Strictly train10-only 25-draw Gaussian noise control replacing 8D lower features
    mu_tr = lo[tr].mean(axis=0, keepdims=True)
    sd_tr = np.maximum(lo[tr].std(axis=0, keepdims=True), 1e-4)
    n_hits, n_fas = [], []
    for dr in range(int(n_draws)):
        rng = np.random.default_rng(48000 + 97 * dr)
        x_tr_n = np.column_stack([base_mot[tr], up[tr], rng.normal(mu_tr, sd_tr, size=(int(tr.sum()), lo.shape[1]))])
        x_te_n = np.column_stack([base_mot[te], up[te], rng.normal(mu_tr, sd_tr, size=(int(te.sum()), lo.shape[1]))])
        th_n, _ = calibrate_source_lolo_fpr_thresholds(x_tr_n, ys[tr], loc[tr], budgets=(0.05,))
        md_n = fit_balanced_logistic_start(x_tr_n, ys[tr], loc[tr])
        al_n = predict_logistic_prob(x_te_n, md_n) >= float(th_n["fpr_05pct"])
        n_hits.append(int(al_n[ys[te]].sum()))
        n_fas.append(int(al_n[~ys[te]].sum()))

    # Non-starter false-alarm mechanism decomposition across 742 held-out non-starters
    ns_te = ~ys[te]
    min_nbr_d = np.where(nbrm[te] > 0.5, edges[te, :, 4], 99.0).min(axis=1)
    fp_subcohorts = {
        "all_nonstarters_742": ns_te,
        "pose_3d_available": ns_te & (mp_np[te] > 0.5),
        "pose_3d_missing": ns_te & (mp_np[te] <= 0.5),
        "micro_drift_0p08_to_0p20_mps": ns_te & (v_causal[te] >= 0.08),
        "strictly_still_lt0p08_mps": ns_te & (v_causal[te] < 0.08),
        "social_proximity_le2p0m": ns_te & (min_nbr_d <= 2.0),
        "isolated_gt2p0m": ns_te & (min_nbr_d > 2.0),
        **{f"recording_{s}": ns_te & (scene[te] == s) for s in sorted(set(scene[te].tolist()))},
    }
    fp_decomp = {}
    for knm, m_ns in fp_subcohorts.items():
        n_c = int(m_ns.sum())
        c_mot = int(al5["Motion_Only"][m_ns].sum())
        c_up = int(al5["Motion_Plus_UpperHeadShoulderTrunk"][m_ns].sum())
        c_lo = int(al5["Motion_Plus_LowerKneeAnkle"][m_ns].sum())
        c_fl = int(al5["Motion_Plus_FullPose"][m_ns].sum())
        c_zr = int(al5["Motion_Plus_FullPose_ZeroLowerTemporalJitter"][m_ns].sum())
        fp_decomp[knm] = {
            "n_nonstarters": n_c,
            "false_alarms": {"Motion_Only": c_mot, "Upper": c_up, "Lower": c_lo, "FullPose": c_fl, "FullPose_ZeroLowerRates": c_zr},
            "fpr_pct": {k: round(100.0 * v / max(n_c, 1), 2) for k, v in (("Motion_Only", c_mot), ("Upper", c_up), ("Lower", c_lo), ("FullPose", c_fl), ("FullPose_ZeroLowerRates", c_zr))},
            "delta_FullPose_minus_Motion": c_fl - c_mot,
        }

    return {
        "wave": "wave48_jrdb766_fp_mechanism_and_standalone_lower_rate_measurement",
        "fig25c_historical_note": "Fig. 25(c) and Wave 42/43 JSONs remain untouched (`JRDB: Not Tested` in Wave 42/43). This standalone Wave 48 JSON provides the newly executed JRDB-766 `-3 lower-rate` measurement and non-starter FP sub-cohort decomposition.",
        "n_heldout_episodes": int(te.sum()),
        "n_starts": int(ys[te].sum()),
        "n_non_starts": int(ns_te.sum()),
        "all_5_arms_at_5pct_source_fpr": arm_sum5,
        "all_5_arms_at_10pct_source_fpr": arm_sum10,
        "paired_zero_lower_rates_minus_raw_fullpose_5pct": {
            "recall_diff": _cluster_boot_paired_diff_ci(al5["Motion_Plus_FullPose_ZeroLowerTemporalJitter"], al5["Motion_Plus_FullPose"], ys[te], scene[te]),
            "fpr_diff": _cluster_boot_paired_diff_ci(al5["Motion_Plus_FullPose_ZeroLowerTemporalJitter"], al5["Motion_Plus_FullPose"], ns_te, scene[te]),
            "hit_delta_out_of_24": int(al5["Motion_Plus_FullPose_ZeroLowerTemporalJitter"][ys[te]].sum()) - int(al5["Motion_Plus_FullPose"][ys[te]].sum()),
            "fa_delta_out_of_742": int(al5["Motion_Plus_FullPose_ZeroLowerTemporalJitter"][ns_te].sum()) - int(al5["Motion_Plus_FullPose"][ns_te].sum()),
        },
        "leak_free_train10_gaussian_noise_control_25draws": {
            "n_draws": int(n_draws),
            "hits_out_of_24": {"mean": round(float(np.mean(n_hits)), 2), "median": float(np.median(n_hits)), "min": int(np.min(n_hits)), "max": int(np.max(n_hits))},
            "false_alarms_out_of_742": {"mean": round(float(np.mean(n_fas)), 2), "median": float(np.median(n_fas)), "min": int(np.min(n_fas)), "max": int(np.max(n_fas))},
        },
        "nonstarter_false_alarm_mechanism_decomposition": fp_decomp,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-json", type=Path, default=Path("results/wave48_jrdb766_fp_mechanism_and_lower_rate_audit_verified.json"))
    args = ap.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    doc = run_jrdb766_fp_and_lower_rate_audit(repo_root)
    raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()})")


if __name__ == "__main__":
    main()
