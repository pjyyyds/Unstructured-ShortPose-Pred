"""Pre-registered single-experiment blind post-occlusion emergence evaluator for unseen intersections.

Locks the protocol, causal 5-frame (0.4 s) post-reappearance trigger rule, and 3.0 s ADE/FDE metrics
before viewing unseen-intersection ground truth, comparing:
  1. Frozen_Full (locked Primary_Top1_StrictO2 weights, zero target retraining or tuning),
  2. Last2_CV (last-two-point constant-velocity extrapolation),
  3. OLS5_CV (five-point ordinary-least-squares linear trajectory fit),
plus optional Frozen_MotionOnly (nbr_mask=0) to isolate active vehicle-closing (Car TTC <= 4 s) gains.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import numpy as np

from src.models.continuous_field_blind_kit_v2 import parse_continuous_field_rater_row
from src.models.frenet_long_lat_hybrid import predict_5pt_ols_rel

LOCKED_TITS_BLIND_EMERGENCE_SPEC: dict[str, object] = {
    "protocol_id": "TITS-Preregistered-Unseen-Intersection-Emergence-v1",
    "obs_frames": 5,
    "obs_dt_s": 0.10,
    "obs_span_s": 0.40,
    "fut_steps": 30,
    "fut_dt_s": 0.10,
    "fut_horizon_s": 3.00,
    "trigger_rule": "t0 = max(reappear_r1, reappear_r2) + 4 (first 5 strictly post-occlusion visible frames)",
    "dual_rater_max_reappear_diff_frames": 2,
    "min_bbox_height_px": 50.0,
    "car_closing_ttc_max_s": 4.0,
    "car_closing_dist_max_m": 10.0,
    "locked_methods": ["Frozen_Full", "Last2_CV", "OLS5_CV"],
    "optional_conflict_control": "Frozen_MotionOnly",
    "primary_metrics": ["ade_3s_m", "fde_3s_m"],
    "paired_contrasts": ["Frozen_Full_minus_Last2_CV", "Frozen_Full_minus_OLS5_CV"],
    "bootstrap_draws": 20000,
    "bootstrap_seed": 20261208,
    "zero_target_retraining": True,
    "zero_target_hyperparameter_tuning": True,
}


def preregistration_digest_sha256() -> str:
    """Deterministic SHA-256 digest of the locked blind-emergence evaluation protocol."""
    canon = json.dumps(LOCKED_TITS_BLIND_EMERGENCE_SPEC, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canon).hexdigest()


def filter_dual_rater_verified_emergences(
    csv_r1: str,
    csv_r2: str,
    max_reappear_diff_frames: int = 2,
) -> dict[str, object]:
    """Extract consensus physical-occlusion emergence triggers t0 from two blinded raters."""
    r1 = {r["track_id"].strip(): r for r in csv.DictReader(io.StringIO(csv_r1)) if (r.get("track_id") or "").strip()}
    r2 = {r["track_id"].strip(): r for r in csv.DictReader(io.StringIO(csv_r2)) if (r.get("track_id") or "").strip()}
    if set(r1) != set(r2):
        raise ValueError("Rater track_id sets do not match")
    p1 = {k: parse_continuous_field_rater_row(v) for k, v in r1.items()}
    p2 = {k: parse_continuous_field_rater_row(v) for k, v in r2.items()}
    if all(v["blank"] for v in p1.values()) and all(v["blank"] for v in p2.values()):
        return {"status": "未收表，新路口盲测待执行", "n_verified": 0, "verified_events": []}
    events: list[dict[str, object]] = []
    for tid in sorted(p1):
        a, b = p1[tid], p2[tid]
        if a["blank"] or b["blank"] or a["label"] == "cannot_tell" or b["label"] == "cannot_tell":
            continue
        if a["reappear"] is None or b["reappear"] is None:
            continue
        fa, fb = int(a["reappear"]), int(b["reappear"])
        if abs(fa - fb) <= int(max_reappear_diff_frames):
            f_reap = max(fa, fb)
            events.append({"track_id": tid, "consensus_reappear_frame": f_reap, "locked_t0_frame": f_reap + 4})
    return {"status": "ok", "n_verified": len(events), "verified_events": events}


def predict_last2_cv_world(hist_xy: np.ndarray, obs_dt: np.ndarray, fut_s: np.ndarray) -> np.ndarray:
    """Last-two-point constant-velocity extrapolation anchored at hist_xy[:, -1]."""
    h = np.asarray(hist_xy, dtype=np.float64)
    dt_last = np.maximum(np.asarray(obs_dt, dtype=np.float64)[..., -1], 1e-6)
    v_last2 = (h[:, -1] - h[:, -2]) / dt_last[:, None] if dt_last.ndim == 1 else (h[:, -1] - h[:, -2]) / float(dt_last)
    fs = np.asarray(fut_s, dtype=np.float64)
    fs = fs[None, :] if fs.ndim == 1 else fs
    return h[:, -1:, :] + v_last2[:, None, :] * fs[:, :, None]


def predict_ols5_cv_world(hist_xy: np.ndarray, obs_dt: np.ndarray, fut_s: np.ndarray) -> np.ndarray:
    """Five-point OLS linear fit extrapolation anchored at hist_xy[:, -1]."""
    h = np.asarray(hist_xy, dtype=np.float64)
    return h[:, -1:, :] + predict_5pt_ols_rel(h, obs_dt, fut_s)


def _cluster_bootstrap_paired_ci95(
    ade_a: np.ndarray, fde_a: np.ndarray, ade_b: np.ndarray, fde_b: np.ndarray,
    clusters: np.ndarray, n_draws: int = 20000, seed: int = 20261208,
) -> dict[str, object]:
    d_ade = ade_a - ade_b
    d_fde = fde_a - fde_b
    uniq, inv = np.unique(np.asarray(clusters, dtype=str), return_inverse=True)
    m = len(uniq)
    if m <= 1:
        return {
            "mean": {"ade_m": float(d_ade.mean()), "fde_m": float(d_fde.mean())},
            "ci95": {"ade_m": [float(d_ade.mean())] * 2, "fde_m": [float(d_fde.mean())] * 2},
            "n_clusters": int(m),
        }
    c_cnt = np.bincount(inv, minlength=m).astype(np.float64)
    c_ade = np.bincount(inv, weights=d_ade, minlength=m)
    c_fde = np.bincount(inv, weights=d_fde, minlength=m)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, m, size=(int(n_draws), m))
    w_sum = np.maximum(c_cnt[idx].sum(axis=1), 1.0)
    b_ade = c_ade[idx].sum(axis=1) / w_sum
    b_fde = c_fde[idx].sum(axis=1) / w_sum
    return {
        "mean": {"ade_m": float(d_ade.mean()), "fde_m": float(d_fde.mean())},
        "ci95": {
            "ade_m": [float(np.quantile(b_ade, 0.025)), float(np.quantile(b_ade, 0.975))],
            "fde_m": [float(np.quantile(b_fde, 0.025)), float(np.quantile(b_fde, 0.975))],
        },
        "n_clusters": int(m),
    }


def evaluate_preregistered_blind_emergence(
    hist_xy: np.ndarray,
    fut_gt_xy: np.ndarray,
    pred_frozen_full_xy: np.ndarray,
    cluster_ids: np.ndarray | list[str],
    obs_dt: np.ndarray | None = None,
    fut_s: np.ndarray | None = None,
    pred_frozen_motion_only_xy: np.ndarray | None = None,
    car_ttc_le4s_mask: np.ndarray | None = None,
) -> dict[str, object]:
    """Run locked 3-way (Frozen_Full vs Last2_CV vs OLS5_CV) + vehicle-closing evaluation."""
    h = np.asarray(hist_xy, dtype=np.float64)
    gt = np.asarray(fut_gt_xy, dtype=np.float64)
    pf = np.asarray(pred_frozen_full_xy, dtype=np.float64)
    n = len(h)
    if n == 0 or h.shape != (n, 5, 2) or gt.shape != (n, 30, 2) or pf.shape != (n, 30, 2):
        raise ValueError(f"Expected non-empty (N,5,2) history and (N,30,2) futures, got {h.shape}, {gt.shape}, {pf.shape}")
    if not (np.isfinite(h).all() and np.isfinite(gt).all() and np.isfinite(pf).all()):
        raise ValueError("Non-finite coordinates in blind emergence evaluation inputs")
    dt = np.full((n, 4), 0.10, dtype=np.float64) if obs_dt is None else np.asarray(obs_dt, dtype=np.float64)
    fs = np.arange(1, 31, dtype=np.float64) * 0.10 if fut_s is None else np.asarray(fut_s, dtype=np.float64)
    cl = np.asarray(cluster_ids, dtype=str)
    preds: dict[str, np.ndarray] = {
        "Frozen_Full": pf,
        "Last2_CV": predict_last2_cv_world(h, dt, fs),
        "OLS5_CV": predict_ols5_cv_world(h, dt, fs),
    }
    if pred_frozen_motion_only_xy is not None:
        pm = np.asarray(pred_frozen_motion_only_xy, dtype=np.float64)
        if pm.shape != (n, 30, 2) or not np.isfinite(pm).all():
            raise ValueError("Invalid pred_frozen_motion_only_xy shape or non-finite entries")
        preds["Frozen_MotionOnly"] = pm

    def _score_slice(mask: np.ndarray) -> dict[str, object]:
        m_idx = np.flatnonzero(mask)
        per_m: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        models_out: dict[str, dict[str, float]] = {}
        for k, pr in preds.items():
            err = np.linalg.norm(pr[m_idx] - gt[m_idx], axis=-1)
            ade_i, fde_i = err.mean(axis=1), err[:, -1]
            per_m[k] = (ade_i, fde_i)
            models_out[k] = {"ade_3s_m": float(ade_i.mean()), "fde_3s_m": float(fde_i.mean())}
        pairs = {
            "Frozen_Full_minus_Last2_CV": _cluster_bootstrap_paired_ci95(*per_m["Frozen_Full"], *per_m["Last2_CV"], cl[m_idx]),
            "Frozen_Full_minus_OLS5_CV": _cluster_bootstrap_paired_ci95(*per_m["Frozen_Full"], *per_m["OLS5_CV"], cl[m_idx]),
        }
        if "Frozen_MotionOnly" in per_m:
            pairs["Frozen_Full_minus_Frozen_MotionOnly"] = _cluster_bootstrap_paired_ci95(
                *per_m["Frozen_Full"], *per_m["Frozen_MotionOnly"], cl[m_idx]
            )
        return {"n_windows": int(len(m_idx)), "models": models_out, "paired_ci95": pairs}

    out: dict[str, object] = {
        "preregistration_sha256": preregistration_digest_sha256(),
        "spec": dict(LOCKED_TITS_BLIND_EMERGENCE_SPEC),
        "verified_emergence_all": _score_slice(np.ones(n, dtype=bool)),
    }
    if car_ttc_le4s_mask is not None:
        cm = np.asarray(car_ttc_le4s_mask, dtype=bool)
        if cm.shape != (n,):
            raise ValueError("car_ttc_le4s_mask shape mismatch")
        if cm.any():
            out["car_closing_ttc_le4s"] = _score_slice(cm)
    return out
