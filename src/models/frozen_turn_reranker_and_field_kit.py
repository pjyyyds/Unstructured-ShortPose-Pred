"""Wave 79: Frozen-Generator Strict-O(2) Turn Reranker, Pose-Active Non-Starter Audit,
and Dual-Rater New-Intersection Turn + First-Step Field Evaluation Scorer.
"""
from __future__ import annotations

import csv
import io
import numpy as np

from src.models.continuous_field_blind_kit_v2 import (
    NEGATIVE_NON_STARTER_LABELS,
    VALID_V2_LABELS,
    parse_continuous_field_rater_row,
    score_continuous_field_blind_kit_v2,
)


def extract_strict_o2_turn_cues(
    hist: np.ndarray,
    obs_dt: np.ndarray,
    pose_vec_world: np.ndarray | None = None,
    q_upper: np.ndarray | None = None,
    bbox_h: np.ndarray | None = None,
    edges: np.ndarray | None = None,
    is_car: np.ndarray | None = None,
    nbr_mask: np.ndarray | None = None,
    turn_logits_lr: np.ndarray | None = None,
    mode_logits_lr: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute strictly O(2)-equivariant (even readiness + odd directional) causal cues at t0."""
    h = np.asarray(hist, dtype=np.float64)
    dt = np.maximum(np.asarray(obs_dt, dtype=np.float64), 1e-4)
    n, t_obs, _ = h.shape
    diffs = h[:, 1:] - h[:, :-1]
    vels = diffs / dt[:, :, None]
    path_len = np.linalg.norm(diffs, axis=-1).sum(axis=1)
    chord = h[:, -1] - h[:, 0]
    chord_len = np.linalg.norm(chord, axis=-1)

    v_last = vels[:, -1]
    spd_last = np.linalg.norm(v_last, axis=-1)
    u_fwd = np.where(spd_last[:, None] > 1e-4, v_last / np.maximum(spd_last[:, None], 1e-4), 0.0)
    u_chr = np.where(chord_len[:, None] > 1e-4, chord / np.maximum(chord_len[:, None], 1e-4), 0.0)
    mob_gate = np.tanh((path_len / 0.35) ** 2) * np.tanh((spd_last / 0.30) ** 2)

    # 1. Chord-to-last-velocity signed sine (positive = curving left over causal window)
    sin_chord_last = (u_chr[:, 0] * u_fwd[:, 1] - u_chr[:, 1] * u_fwd[:, 0]) * mob_gate
    if t_obs >= 3:
        vp = vels[:, -2]
        sp_p = np.linalg.norm(vp, axis=-1)
        u_prev = np.where(sp_p[:, None] > 1e-4, vp / np.maximum(sp_p[:, None], 1e-4), 0.0)
        sin_step_yaw = (u_prev[:, 0] * u_fwd[:, 1] - u_prev[:, 1] * u_fwd[:, 0]) * mob_gate
    else:
        sin_step_yaw = sin_chord_last.copy()

    # 2. Quality-gated upper-body coronal anticipation & 5-frame coronal rotation
    cor_lead_odd = np.zeros(n, dtype=np.float64)
    cor_rot_odd = np.zeros(n, dtype=np.float64)
    vis_up = np.zeros(n, dtype=np.float64)
    if pose_vec_world is not None:
        pv = np.asarray(pose_vec_world, dtype=np.float64)
        fc_last = pv[:, -1, 0]  # forward coronal normal in world frame
        fc_norm = np.linalg.norm(fc_last, axis=-1)
        u_fc = np.where(fc_norm[:, None] > 1e-4, fc_last / np.maximum(fc_norm[:, None], 1e-4), 0.0)
        qu = np.ones(n, dtype=np.float64) if q_upper is None else np.clip(np.asarray(q_upper, dtype=np.float64), 0.0, 1.0)
        bh = np.full(n, 80.0, dtype=np.float64) if bbox_h is None else np.asarray(bbox_h, dtype=np.float64)[:, -1]
        vis_up = qu * (bh >= 50.0).astype(np.float64) * (fc_norm > 1e-3).astype(np.float64)
        # Positive when body faces left of current velocity vector: u_fwd x u_fc > 0
        cor_lead_odd = (u_fwd[:, 0] * u_fc[:, 1] - u_fwd[:, 1] * u_fc[:, 0]) * vis_up * mob_gate
        fc0 = pv[:, 0, 0]
        fn0 = np.linalg.norm(fc0, axis=-1)
        u_fc0 = np.where(fn0[:, None] > 1e-4, fc0 / np.maximum(fn0[:, None], 1e-4), 0.0)
        cor_rot_odd = (u_fc0[:, 0] * u_fc[:, 1] - u_fc0[:, 1] * u_fc[:, 0]) * vis_up * (fn0 > 1e-3)

    # 3. Signed lateral vehicle/neighbor conflict avoidance & upstream odd turn logits
    nbr_lat_odd = np.zeros(n, dtype=np.float64)
    if edges is not None and nbr_mask is not None:
        ed = np.asarray(edges, dtype=np.float64)
        nm = np.asarray(nbr_mask, dtype=np.float64) > 0.5
        ic = np.ones_like(nm, dtype=np.float64) if is_car is None else (1.0 + np.asarray(is_car, dtype=np.float64))
        dp, dist, vrad = ed[:, :, 0:2], np.maximum(ed[:, :, 4], 0.2), np.maximum(ed[:, :, 5], 0.0)
        u_left = np.stack([-u_fwd[:, 1], u_fwd[:, 0]], axis=-1)
        lat_n = np.einsum("nmk,nk->nm", dp, u_left)
        urg = nm * ic * np.exp(-dist / 4.5) * (0.3 + np.tanh(vrad / 0.8))
        # Neighbor on right (lat_n < 0) pushes pedestrian left (+odd)
        nbr_lat_odd = (-np.tanh(lat_n / 1.2) * urg).sum(axis=1) * mob_gate

    act_odd = np.zeros(n, dtype=np.float64) if turn_logits_lr is None else 0.5 * (turn_logits_lr[:, 0] - turn_logits_lr[:, 1])
    act_even = np.zeros(n, dtype=np.float64) if turn_logits_lr is None else 0.5 * (turn_logits_lr[:, 0] + turn_logits_lr[:, 1])
    mod_odd = np.zeros(n, dtype=np.float64) if mode_logits_lr is None else 0.5 * (mode_logits_lr[:, 0] - mode_logits_lr[:, 1])
    mod_even = np.zeros(n, dtype=np.float64) if mode_logits_lr is None else 0.5 * (mode_logits_lr[:, 0] + mode_logits_lr[:, 1])

    odd_feat = np.column_stack([sin_step_yaw, sin_chord_last, cor_lead_odd, cor_rot_odd, nbr_lat_odd, np.tanh(act_odd), np.tanh(mod_odd)])
    even_feat = np.column_stack([mob_gate, np.abs(sin_step_yaw), np.abs(sin_chord_last), vis_up, np.tanh(act_even / 2.0), np.tanh(mod_even / 2.0)])
    return {"odd": odd_feat, "even": even_feat, "mob_gate": mob_gate, "vis_upper": vis_up}


def _fit_parity3_newton(
    odd_z: np.ndarray, even_z: np.ndarray, ade_3: np.ndarray, w_win: np.ndarray,
    tau: float = 0.08, l2: float = 2.0, n_iter: int = 30,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit symmetric 3-slot multinomial softmin weights (w_odd, w_even, b_turn) with exact L<->R parity."""
    n, d_o = odd_z.shape
    d_e = even_z.shape[1]
    p_dim = d_o + d_e + 1
    # Design X: shape (N, 3, p_dim), slot 0 = 0, slot 1 (L) = [+odd, +even, 1], slot 2 (R) = [-odd, +even, 1]
    x = np.zeros((n, 3, p_dim), dtype=np.float64)
    x[:, 1, :d_o] = odd_z
    x[:, 2, :d_o] = -odd_z
    x[:, 1, d_o : d_o + d_e] = even_z
    x[:, 2, d_o : d_o + d_e] = even_z
    x[:, 1, -1] = 1.0
    x[:, 2, -1] = 1.0

    rel = ade_3 - ade_3.min(axis=1, keepdims=True)
    q = np.exp(-rel / max(float(tau), 1e-3))
    q /= np.maximum(q.sum(axis=1, keepdims=True), 1e-12)
    wn = w_win / np.maximum(w_win.mean(), 1e-8)
    th = np.zeros(p_dim, dtype=np.float64)
    pen = np.eye(p_dim, dtype=np.float64) * (float(l2) * float(n))
    pen[-1, -1] *= 0.10  # weak L2 on scalar turn intercept
    for _ in range(n_iter):
        s = np.einsum("nmp,p->nm", x, th)
        s -= s.max(axis=1, keepdims=True)
        pr = np.exp(np.clip(s, -30.0, 0.0))
        pr /= np.maximum(pr.sum(axis=1, keepdims=True), 1e-12)
        grad = np.einsum("nmp,nm->p", x, (pr - q) * wn[:, None]) + pen @ th
        xb = np.einsum("nm,nmp->np", pr, x)
        wx = (x - xb[:, None, :]) * np.sqrt(np.maximum(pr * wn[:, None], 1e-8))[:, :, None]
        step = np.linalg.solve(np.einsum("nmp,nmq->pq", wx, wx) + pen, grad)
        th -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break
    return th[:d_o], th[d_o : d_o + d_e], float(th[-1])


def predict_frozen_3slot_turn_reranker(
    cues: dict[str, np.ndarray], cand_3: np.ndarray, model: dict
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Select one trajectory from frozen {Primary_0, LeftTurn_1, RightTurn_2} with exact O(2) parity."""
    oz = np.clip(cues["odd"] / np.asarray(model["odd_scale"])[None, :], -4.0, 4.0)
    ez = np.clip((cues["even"] - np.asarray(model["even_mean"])[None, :]) / np.asarray(model["even_scale"])[None, :], -4.0, 4.0)
    s_odd = oz @ np.asarray(model["w_odd"])
    s_ev = ez @ np.asarray(model["w_even"]) + float(model["b_turn"]) - float(model.get("hold_margin", 0.0))
    scores = np.column_stack([np.zeros(len(oz)), s_ev + s_odd, s_ev - s_odd])
    best = np.argmax(scores, axis=1)
    # Strict O(2) tie-guard & stationary safety gate: keep Slot-0 if |s_odd|<=1e-9 or mob_gate<0.15
    keep0 = (np.abs(s_odd) <= 1e-9) | (cues["mob_gate"] < 0.15)
    best = np.where(keep0, 0, best)
    return cand_3[np.arange(len(oz)), best], best, scores


def fit_oof_frozen_3slot_turn_reranker(
    cues_oof: dict[str, np.ndarray], cand_3_oof: np.ndarray, truth_oof: np.ndarray,
    grp_oof: np.ndarray, turn_mask_oof: np.ndarray | None = None,
) -> dict:
    """Fit frozen-candidate 3-slot turn reranker strictly on source OOF folds (zero test leakage)."""
    ade_3 = np.linalg.norm(cand_3_oof - truth_oof[:, None], axis=-1).mean(axis=-1)
    odd_sc = np.maximum(np.sqrt(np.mean(cues_oof["odd"] ** 2, axis=0)), 0.05)
    ev_mn = cues_oof["even"].mean(axis=0)
    ev_sc = np.maximum(cues_oof["even"].std(axis=0), 0.05)
    oz = np.clip(cues_oof["odd"] / odd_sc[None, :], -4.0, 4.0)
    ez = np.clip((cues_oof["even"] - ev_mn[None, :]) / ev_sc[None, :], -4.0, 4.0)

    ug = sorted(set(np.asarray(grp_oof).tolist()))
    t_m = (ade_3[:, 0] - np.minimum(ade_3[:, 1], ade_3[:, 2]) > 0.05) if turn_mask_oof is None else np.asarray(turn_mask_oof, dtype=bool)
    w_base = np.ones(len(truth_oof), dtype=np.float64)
    for g in ug:
        mg = grp_oof == g
        if np.any(mg):
            w_base[mg] = len(truth_oof) / (float(len(ug)) * float(mg.sum()))

    best_cfg = (0.08, 2.0, 1.0, 0.20)
    best_obj = float("inf")
    base_all = float(ade_3[:, 0].mean())
    if len(ug) >= 2:
        for tau in (0.05, 0.10):
            for l2 in (1.0, 4.0):
                for tw in (1.0, 3.0):
                    w_tr = w_base * np.where(t_m, tw, 1.0)
                    sc_oof = np.zeros((len(truth_oof), 3), dtype=np.float64)
                    for g in ug:
                        va = grp_oof == g
                        wo, we, bt = _fit_parity3_newton(oz[~va], ez[~va], ade_3[~va], w_tr[~va], tau=tau, l2=l2)
                        so, se = oz[va] @ wo, ez[va] @ we + bt
                        sc_oof[va] = np.column_stack([np.zeros(va.sum()), se + so, se - so])
                    for hm in (-2.8, -2.2, -1.7, -1.2, -0.8, -0.4, -0.15, 0.0, 0.25, 0.70, 1.50):
                        adj = sc_oof.copy()
                        adj[:, 1:] -= hm
                        ix = np.where((np.abs(adj[:, 1] - adj[:, 2]) <= 1e-9) | (cues_oof["mob_gate"] < 0.15), 0, np.argmax(adj, axis=1))
                        va_ade = ade_3[np.arange(len(truth_oof)), ix]
                        all_m = float(va_ade.mean())
                        if all_m <= base_all + 0.0015:  # <= 1.5 mm non-turn safety guard on source OOF
                            t_ade = float(va_ade[t_m].mean()) if np.any(t_m) else all_m
                            obj = 0.55 * all_m + 0.45 * t_ade
                            if obj + 1e-7 < best_obj:
                                best_obj, best_cfg = obj, (tau, l2, tw, hm)

    w_fin = w_base * np.where(t_m, best_cfg[2], 1.0)
    wo, we, bt = _fit_parity3_newton(oz, ez, ade_3, w_fin, tau=best_cfg[0], l2=best_cfg[1])
    # Also calibrate an explicitly active threshold hm_active on source OOF (requiring >=2% switch rate on turns)
    so_all, se_all = oz @ wo, ez @ we + bt
    sc_all = np.column_stack([np.zeros(len(oz)), se_all + so_all, se_all - so_all])
    hm_act = best_cfg[3]
    best_sw_gain = -1e9
    for hm_cand in (-3.2, -2.6, -2.1, -1.7, -1.3, -0.9, -0.5, -0.2, 0.1, 0.4):
        adj = sc_all.copy()
        adj[:, 1:] -= hm_cand
        ix = np.where((np.abs(adj[:, 1] - adj[:, 2]) <= 1e-9) | (cues_oof["mob_gate"] < 0.15), 0, np.argmax(adj, axis=1))
        sw_t = (ix[t_m] != 0).mean() if np.any(t_m) else 0.0
        if 0.04 <= sw_t <= 0.50:
            gain = float(ade_3[:, 0].mean() - ade_3[np.arange(len(oz)), ix].mean())
            if gain > best_sw_gain:
                best_sw_gain, hm_act = gain, hm_cand
    return {"odd_scale": odd_sc, "even_mean": ev_mn, "even_scale": ev_sc, "w_odd": wo, "w_even": we, "b_turn": bt, "hold_margin": best_cfg[3], "active_hold_margin": hm_act, "cfg": best_cfg}


def decompose_turn_headroom_by_onset_and_visibility(
    ade_slot0: np.ndarray,
    ade_min_turn3: np.ndarray,
    ade_reranked: np.ndarray,
    turn_onset_step: np.ndarray,
    vis_upper: np.ndarray,
) -> dict[str, object]:
    """Decompose turn candidate headroom & actual reranker gain by onset timing and upper-body clarity."""
    early = (turn_onset_step >= 0) & (turn_onset_step <= 5)  # turn begins within <=0.5 s after t0
    late = turn_onset_step > 5
    clear_up = vis_upper >= 0.70
    out: dict[str, object] = {}
    for name, m in (
        ("all_turns", np.ones(len(ade_slot0), dtype=bool)),
        ("early_onset_le_0p5s", early),
        ("late_onset_gt_0p5s", late),
        ("upper_body_clear_ge0p70", clear_up),
        ("upper_body_degraded_lt0p70", ~clear_up),
    ):
        if not np.any(m):
            out[name] = {"n": 0}
            continue
        s0, m3, rr = ade_slot0[m], ade_min_turn3[m], ade_reranked[m]
        out[name] = {
            "n": int(m.sum()),
            "slot0_ade_m": round(float(s0.mean()), 6),
            "reranked_ade_m": round(float(rr.mean()), 6),
            "posthoc_min3_diagnostic_ade_m": round(float(m3.mean()), 6),
            "reranker_minus_slot0_cm": round(float((rr - s0).mean() * 100.0), 3),
            "posthoc_3slot_headroom_cm": round(float((s0 - m3).mean() * 100.0), 3),
        }
    return out


def audit_pose_active_non_starters(
    pose_motion_mag: np.ndarray,
    is_starter: np.ndarray,
    arm_alarms: dict[str, np.ndarray],
    pose_available: np.ndarray | None = None,
) -> dict[str, object]:
    """Stratify non-starter false alarms into pose-active (moving torso/limbs while standing) vs quiet."""
    ns = ~np.asarray(is_starter, dtype=bool)
    pm = np.asarray(pose_motion_mag, dtype=np.float64)
    pa = (pm > 1e-8) if pose_available is None else np.asarray(pose_available, dtype=bool)
    ns_pa = ns & pa
    q50 = float(np.median(pm[ns_pa])) if np.any(ns_pa) else 0.0
    q75 = float(np.quantile(pm[ns_pa], 0.75)) if np.any(ns_pa) else 0.0
    strata = {
        "all_non_starters": ns,
        "pose_available_non_starters": ns_pa,
        "pose_active_above_median": ns_pa & (pm > q50),
        "pose_active_top_quartile": ns_pa & (pm >= q75),
        "pose_quiet_below_median": ns_pa & (pm <= q50),
        "pose_missing_non_starters": ns & (~pa),
    }
    res: dict[str, object] = {"non_starter_pose_motion_median": round(q50, 5), "non_starter_pose_motion_q75": round(q75, 5), "strata": {}}
    for snm, m in strata.items():
        denom = int(m.sum())
        arms_d = {}
        for anm, al in arm_alarms.items():
            fp = int(np.asarray(al, dtype=bool)[m].sum())
            arms_d[anm] = {"false_alarms": fp, "denom": denom, "fpr": round(fp / max(denom, 1), 5)}
        res["strata"][snm] = arms_d
    return res


def score_dual_rater_field_turn_and_step_kit(
    csv_r1: str, csv_r2: str, model_pred: dict[str, dict[str, object]], min_f: int = -5, max_f: int = 30
) -> dict[str, object]:
    """Validate & score blinded dual-rater annotations for new-intersection post-occlusion Turn + First-Step clips."""
    r1 = {r["case_id"].strip(): r for r in csv.DictReader(io.StringIO(csv_r1)) if r.get("case_id", "").strip()}
    r2 = {r["case_id"].strip(): r for r in csv.DictReader(io.StringIO(csv_r2)) if r.get("case_id", "").strip()}
    if set(r1) != set(r2):
        raise ValueError("Rater case_id sets do not match")

    def _parse(row: dict[str, str]) -> dict[str, object]:
        st = row.get("outcome_label", "").strip()
        if not st:
            return {"blank": True}
        if st not in ("turn_left", "turn_right", "step_start", "pose_active_non_starter", "cannot_tell"):
            raise ValueError(f"Invalid outcome_label: {st}")
        pf_s, af_s = row.get("prep_frame", "").strip(), row.get("action_onset_frame", "").strip()
        if st in ("pose_active_non_starter", "cannot_tell"):
            if af_s:
                raise ValueError(f"{st} must not set action_onset_frame")
            return {"blank": False, "label": st, "prep": int(pf_s) if pf_s else None, "onset": None}
        if not af_s:
            raise ValueError(f"{st} requires action_onset_frame")
        af = int(af_s)
        pf = int(pf_s) if pf_s else None
        if not (min_f <= af <= max_f) or (pf is not None and (not (min_f <= pf <= max_f) or pf > af)):
            raise ValueError(f"Frame out of bounds or prep > onset: prep={pf}, onset={af}")
        return {"blank": False, "label": st, "prep": pf, "onset": af}

    p1 = {k: _parse(v) for k, v in r1.items()}
    p2 = {k: _parse(v) for k, v in r2.items()}
    if all(v["blank"] for v in p1.values()) and all(v["blank"] for v in p2.values()):
        return {"status": "未收表，κ 不可计算", "cohens_kappa": None, "completed_cases": 0}

    cats = ("turn_left", "turn_right", "step_start", "pose_active_non_starter", "cannot_tell")
    labs1, labs2 = [], []
    pre_step_hits, pose_ns_fps, pose_ns_n, turn_dir_ok, turn_n, leads = 0, 0, 0, 0, 0, []
    both_ct = 0
    for cid in sorted(p1):
        a, b = p1[cid], p2[cid]
        if a["blank"] or b["blank"]:
            continue
        labs1.append(a["label"])
        labs2.append(b["label"])
        mp = model_pred.get(cid, {})
        if a["label"] == "cannot_tell" and b["label"] == "cannot_tell":
            both_ct += 1
        elif a["label"] == "step_start" and b["label"] == "step_start":
            on_c = min(int(a["onset"]), int(b["onset"]))
            if on_c > 0 and bool(mp.get("start_alarm_t0", False)):
                pre_step_hits += 1
                leads.append(on_c)
        elif a["label"] == "pose_active_non_starter" and b["label"] == "pose_active_non_starter":
            pose_ns_n += 1
            if bool(mp.get("start_alarm_t0", False)):
                pose_ns_fps += 1
        elif a["label"] == b["label"] and a["label"] in ("turn_left", "turn_right"):
            turn_n += 1
            if mp.get("selected_turn_dir") == a["label"]:
                turn_dir_ok += 1

    n_c = len(labs1)
    po = sum(x == y for x, y in zip(labs1, labs2)) / max(n_c, 1)
    pe = sum((labs1.count(c) / max(n_c, 1)) * (labs2.count(c) / max(n_c, 1)) for c in cats)
    kap = None if pe >= 1.0 - 1e-12 else round((po - pe) / (1.0 - pe), 4)
    return {
        "status": "scored",
        "completed_cases": n_c,
        "cohens_kappa": kap,
        "valid_both_explicit_cannot_tell": both_ct,
        "consensus_pre_liftoff_hits": pre_step_hits,
        "mean_pre_liftoff_lead_frames": round(float(np.mean(leads)), 2) if leads else None,
        "pose_active_non_starter_fp": pose_ns_fps,
        "pose_active_non_starter_denom": pose_ns_n,
        "consensus_turn_dir_correct": turn_dir_ok,
        "consensus_turn_denom": turn_n,
    }
