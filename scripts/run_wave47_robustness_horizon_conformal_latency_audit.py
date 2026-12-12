"""Wave 47: Multi-Horizon Profile, Observation-Length & Jitter Robustness, Zero-Retraining
Split-Conformal Coverage, and Inference Latency Audit on Wave 45/46 Models.

Evaluates on identical 5-seed predictions and trained models (zero Core-74/Explicit-118 leakage):
  1. Fine-grained horizon curve: PINNS (0.5, 1.0, 1.5, 2.0, 2.5, 3.0 s) & JRDB (0.4..2.8 s)
     across Core-74, Explicit-118, Turn-55, All-1482, LowDisp-76, Turn-47, and All-1124.
  2. Zero-retraining Split-Conformal Prediction (alpha = 0.10 -> 90%, alpha = 0.05 -> 95%)
     comparing tube/endpoint empirical coverage and calibrated radius (m) on PINNS & JRDB.
  3. Ground-trajectory localization jitter sweep (sigma_xy = 0, 1, 2, 3, 5 cm) comparing
     Last-2 CV blow-up against Zigzag_Inertial_Anchor and IP_RIMM_SCPA_StrictO2_Top1.
  4. Single-pedestrian (B=1) and crowd-scene (B=12) CPU latency & parameter-count benchmark.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch

from scripts.run_wave29_pinns_pcr6_emergence import SEEDS
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40
from scripts.run_wave45_same_path_o2_and_cache_5seed import _build_args_ns
from src.models.cv_fallback_selector import compute_last2_cv
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.ip_rimm_scpa import (
    O2InnovationPassivitySCPA6SlotNet,
    calibrate_source_zigzag_anchor,
    compute_zigzag_inertial_anchor,
)
from src.models.rimm_ah_scpa import O2RIMMAdaptiveHorizonSCPA6SlotNet


def _horizon_profile(
    preds_dict: dict[str, np.ndarray],
    truth: np.ndarray,
    mask: np.ndarray,
    grp: np.ndarray,
    step_dt: float,
    horizons_s: tuple[float, ...],
) -> dict:
    """Compute group-equal & pooled ADE(0..h) and FDE(h) at each horizon h in horizons_s."""
    idx = np.flatnonzero(mask)
    tr_m = truth[idx]
    g_m = grp[idx]
    ug = sorted(set(g_m.tolist()))
    out = {}
    for arm, pr_5s in preds_dict.items():
        # pr_5s: (S, N, T, 2) or (N, T, 2)
        p_sub = pr_5s[:, idx] if pr_5s.ndim == 4 else pr_5s[None, idx]
        d_st = np.linalg.norm(p_sub - tr_m[None], axis=-1).mean(axis=0)  # (M, T)
        h_map = {}
        for hs in horizons_s:
            k_end = max(1, min(tr_m.shape[1], int(round(hs / step_dt))))
            ade_h = d_st[:, :k_end].mean(axis=1)
            fde_h = d_st[:, k_end - 1]
            eq_ade = float(np.mean([ade_h[g_m == g].mean() for g in ug]))
            eq_fde = float(np.mean([fde_h[g_m == g].mean() for g in ug]))
            h_map[f"{hs:.1f}s"] = {
                "group_equal_ade_m": round(eq_ade, 6),
                "group_equal_fde_m": round(eq_fde, 6),
                "pooled_ade_m": round(float(ade_h.mean()), 6),
                "pooled_fde_m": round(float(fde_h.mean()), 6),
            }
        out[arm] = h_map
    return out


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    lvl = min(1.0, float(np.ceil((n + 1) * (1.0 - alpha))) / max(n, 1))
    return float(np.quantile(scores, lvl, method="higher"))


def _split_conformal_pinns_loso(oof_5s_fold: np.ndarray | None, pred_te_5s: np.ndarray, truth: np.ndarray, grp: np.ndarray) -> dict:
    """Zero-retraining split-conformal calibration across 4-site LOSO (5 seeds)."""
    ns, n, tf, _ = pred_te_5s.shape
    scale_t = np.sqrt(np.arange(1, tf + 1, dtype=np.float64) / float(tf))[None, :]
    groups = sorted(set(grp.tolist()))
    res = {}
    for alpha, tag in ((0.10, "target_90pct"), (0.05, "target_95pct")):
        cov_end, cov_tube, rad_end, rad_tube = [], [], [], []
        for si in range(ns):
            ce_all = np.zeros(n, dtype=bool)
            ct_all = np.zeros(n, dtype=bool)
            for gi, held in enumerate(groups):
                te, tr = np.flatnonzero(grp == held), np.flatnonzero(grp != held)
                cal_pred = oof_5s_fold[si, gi, tr] if oof_5s_fold is not None else pred_te_5s[si, tr]
                d_cal = np.linalg.norm(cal_pred - truth[tr], axis=-1)
                qe = _conformal_quantile(d_cal[:, -1], alpha)
                qt = _conformal_quantile((d_cal / scale_t).max(axis=1), alpha)
                d_te = np.linalg.norm(pred_te_5s[si, te] - truth[te], axis=-1)
                ce_all[te] = d_te[:, -1] <= qe
                ct_all[te] = (d_te / scale_t).max(axis=1) <= qt
                rad_end.append(qe)
                rad_tube.append(qt)
            cov_end.append(float(ce_all.mean()))
            cov_tube.append(float(ct_all.mean()))
        res[tag] = {
            "nominal_coverage": round(1.0 - alpha, 2),
            "empirical_endpoint_coverage_5seed_mean": round(float(np.mean(cov_end)), 4),
            "empirical_tube_coverage_5seed_mean": round(float(np.mean(cov_tube)), 4),
            "mean_endpoint_radius_m": round(float(np.mean(rad_end)), 4),
            "mean_scaled_tube_radius_m": round(float(np.mean(rad_tube)), 4),
        }
    return res


def _benchmark_cpu_latency(device: torch.device) -> dict:
    """Measure warm-cache CPU forward latency (ms) and exact parameter counts for B=1 and B=12."""
    m_rimm = O2RIMMAdaptiveHorizonSCPA6SlotNet(use_pose=True, use_interaction=True, use_ray_aniso_gain=True).to(device).eval()
    m_ip = O2InnovationPassivitySCPA6SlotNet(use_pose=True, use_interaction=True, use_ray_aniso_gain=True, use_innov_passivity=True).to(device).eval()
    out = {
        "rimm_scpa_param_count": sum(p.numel() for p in m_rimm.parameters()),
        "ip_rimm_scpa_param_count": sum(p.numel() for p in m_ip.parameters()),
    }
    for bsz in (1, 12):
        h = torch.randn(bsz, 5, 2, dtype=torch.float64, device=device) * 0.1
        be = torch.rand(bsz, 5, 11, device=device)
        pv = torch.randn(bsz, 5, 2, 2, dtype=torch.float64, device=device) * 0.4
        sk = torch.randn(bsz, 5, 1, device=device) * 0.2
        qv = torch.rand(bsz, 4, device=device)
        mp = torch.ones(bsz, device=device)
        bh = torch.full((bsz, 5), 110.0, device=device)
        jac = torch.eye(2, dtype=torch.float64, device=device)[None, None].expand(bsz, 5, 2, 2).contiguous()
        ed = torch.randn(bsz, 12, 7, device=device)
        ic = torch.zeros(bsz, 12, device=device)
        nm = torch.ones(bsz, 12, device=device)
        with torch.inference_mode():
            sc = compute_split_anatomical_covisibility(None, None, be, pv, sk, qv)
            for _ in range(15):
                _ = m_rimm(h, be, pv, sk, qv, mp, sc, jac, bh, None, ed, ic, nm)
                _ = m_ip(h, be, pv, sk, qv, mp, sc, jac, bh, None, ed, ic, nm)
            t_r, t_i = [], []
            for _ in range(80):
                t0 = time.perf_counter()
                _ = m_rimm(h, be, pv, sk, qv, mp, sc, jac, bh, None, ed, ic, nm)
                t_r.append((time.perf_counter() - t0) * 1000.0)
                t0 = time.perf_counter()
                _ = m_ip(h, be, pv, sk, qv, mp, sc, jac, bh, None, ed, ic, nm)
                t_i.append((time.perf_counter() - t0) * 1000.0)
        out[f"batch_{bsz}_cpu_ms"] = {
            "RIMM_SCPA_median_ms": round(float(np.median(t_r)), 3),
            "RIMM_SCPA_p95_ms": round(float(np.percentile(t_r, 95)), 3),
            "IP_RIMM_SCPA_median_ms": round(float(np.median(t_i)), 3),
            "IP_RIMM_SCPA_p95_ms": round(float(np.percentile(t_i, 95)), 3),
        }
    return out


def _jitter_and_truncation_audit(b: dict, device: torch.device) -> dict:
    from src.models.rimm_ah_scpa import calibrate_source_rimm_params, compute_von_neumann_rimm_anchor

    hist, truth, grp = b["hist"], b["truth"], b["grp"]
    obs_dt = b["gd"]["obs_dt"].cpu().numpy()
    fut_s = b["gd"]["fut_s"].cpu().numpy()
    groups = sorted(set(grp.tolist()))
    c74 = b["strata"]["core_explicit_short_phys_lt0p5m"]

    # Calibrate RIMM & Zigzag anchors strictly on clean source sites
    rcfgs, zcfgs = {}, {}
    for held in groups:
        tr_g = torch.from_numpy(np.flatnonzero(grp != held)).to(device)
        rcfgs[held] = calibrate_source_rimm_params(b["gd"]["history"][tr_g], b["gd"]["obs_dt"][tr_g], b["gd"]["fut_s"][tr_g], b["gd"]["truth"][tr_g], grp[grp != held])
        zcfgs[held] = calibrate_source_zigzag_anchor(b["gd"]["history"][tr_g], b["gd"]["obs_dt"][tr_g], b["gd"]["fut_s"][tr_g], b["gd"]["truth"][tr_g], grp[grp != held])

    def _eq(ade_v: np.ndarray, msk: np.ndarray) -> float:
        ug = sorted(set(grp[msk].tolist()))
        return round(float(np.mean([ade_v[msk & (grp == g)].mean() for g in ug])), 6)

    jitter_res = {}
    for sig in (0.0, 0.01, 0.02, 0.03, 0.05):
        n_dr = 1 if sig == 0.0 else 8
        a_cv, a_rm, a_zg = np.zeros(len(hist)), np.zeros(len(hist)), np.zeros(len(hist))
        for d in range(n_dr):
            rng = np.random.default_rng(4700 + int(sig * 1000) * 17 + d)
            hj = hist + (0.0 if sig == 0.0 else rng.normal(0.0, sig, size=hist.shape))
            cv_j, _ = compute_last2_cv(hj, obs_dt, fut_s)
            a_cv += np.linalg.norm(cv_j - truth, axis=-1).mean(axis=-1) / n_dr
            hj_t = torch.from_numpy(hj).to(device)
            for held in groups:
                te = np.flatnonzero(grp == held)
                te_g = torch.from_numpy(te).to(device)
                with torch.inference_mode():
                    pr_r = hj[te, -1:, :] + compute_von_neumann_rimm_anchor(hj_t[te_g], b["gd"]["obs_dt"][te_g], b["gd"]["fut_s"][te_g], **rcfgs[held])["disp_world"].cpu().numpy()
                    pr_z = hj[te, -1:, :] + compute_zigzag_inertial_anchor(hj_t[te_g], b["gd"]["obs_dt"][te_g], b["gd"]["fut_s"][te_g], **zcfgs[held])["disp_world"].cpu().numpy()
                a_rm[te] += np.linalg.norm(pr_r - truth[te], axis=-1).mean(axis=-1) / n_dr
                a_zg[te] += np.linalg.norm(pr_z - truth[te], axis=-1).mean(axis=-1) / n_dr
        jitter_res[f"sigma_{int(round(sig*100))}cm"] = {
            "all_1482": {"Last2_CV": _eq(a_cv, np.ones(len(hist), dtype=bool)), "VN_RIMM_Anchor": _eq(a_rm, np.ones(len(hist), dtype=bool)), "Zigzag_Inertial_Anchor": _eq(a_zg, np.ones(len(hist), dtype=bool))},
            "core_74": {"Last2_CV": _eq(a_cv, c74), "VN_RIMM_Anchor": _eq(a_rm, c74), "Zigzag_Inertial_Anchor": _eq(a_zg, c74)},
        }

    trunc_res = {}
    for t_keep in (2, 3, 4, 5):
        hk = hist[:, -t_keep:, :]
        dtk = obs_dt[:, -(t_keep - 1) :]
        hk_t, dtk_t = torch.from_numpy(hk).to(device), torch.from_numpy(dtk).to(device)
        a_zg = np.zeros(len(hist))
        for held in groups:
            te, tr = np.flatnonzero(grp == held), np.flatnonzero(grp != held)
            te_g, tr_g = torch.from_numpy(te).to(device), torch.from_numpy(tr).to(device)
            zc = calibrate_source_zigzag_anchor(hk_t[tr_g], dtk_t[tr_g], b["gd"]["fut_s"][tr_g], b["gd"]["truth"][tr_g], grp[tr])
            with torch.inference_mode():
                pz = hk[te, -1:, :] + compute_zigzag_inertial_anchor(hk_t[te_g], dtk_t[te_g], b["gd"]["fut_s"][te_g], **zc)["disp_world"].cpu().numpy()
            a_zg[te] = np.linalg.norm(pz - truth[te], axis=-1).mean(axis=-1)
        trunc_res[f"T_obs_{t_keep}_frames"] = {"all_1482_ade_m": _eq(a_zg, np.ones(len(hist), dtype=bool)), "core_74_ade_m": _eq(a_zg, c74)}
    return {"ground_jitter_sweep": jitter_res, "causal_obs_frame_truncation": trunc_res}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--w45-cache-npz", type=Path, required=True)
    ap.add_argument("--w46-cache-npz", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=Path("results/wave47_horizon_conformal_robustness_latency_verified.json"))
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    device = torch.device("cpu")
    torch.set_num_threads(2)
    b = _load_pinns_bundle_w40(_build_args_ns(args.inp_dir, repo_dir), device)
    with open(args.inp_dir / "jrdb_cache.pkl", "rb") as f:
        j_data, _ = pickle.load(f)
    w45c = np.load(args.w45_cache_npz, allow_pickle=False)
    w46c = np.load(args.w46_cache_npz, allow_pickle=False)

    cv_p, _ = compute_last2_cv(b["hist"], b["gd"]["obs_dt"].cpu().numpy(), b["gd"]["fut_s"].cpu().numpy())
    p_preds = {
        "Last2_CV": cv_p,
        "Primary_Top1_CondMedoid": w45c["ppred__Primary_Top1_CondMedoid"],
        "EB_DualCV_Top1": w45c["ppred__EB_DualCV_Top1"],
        "IP_RIMM_SCPA_StrictO2_Top1": w46c["ppred__IP_RIMM_SCPA_StrictO2_Top1"],
    }
    p_masks = {
        "core_74": b["strata"]["core_explicit_short_phys_lt0p5m"],
        "explicit_118": b["strata"]["explicit_phys_emergence_118"],
        "turn_55": b["strata"]["explicit_phys_emergence_turn_only"],
        "all_1482": b["strata"]["all_1482"],
    }
    p_horiz = {sk: _horizon_profile(p_preds, b["truth"], sm, b["grp"], 0.1, (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)) for sk, sm in p_masks.items()}

    te_j = np.flatnonzero(j_data["is_blind"])
    hist_j = j_data["history"].numpy()[te_j]
    truth_j = j_data["truth"].numpy()[te_j]
    tf_j = truth_j.shape[1]
    cv_j, _ = compute_last2_cv(hist_j, np.full((len(te_j), 1), 0.4), np.broadcast_to(np.arange(1, tf_j + 1, dtype=np.float64)[None, :] * 0.4, (len(te_j), tf_j)))
    j_preds = {
        "Last2_CV": cv_j,
        "Primary_Top1_CondMedoid": w45c["jpred__Primary_Top1_CondMedoid"],
        "EB_DualCV_Top1": w45c["jpred__EB_DualCV_Top1"],
        "IP_RIMM_SCPA_StrictO2_Top1": w46c["jpred__IP_RIMM_SCPA_StrictO2_Top1"],
    }
    j_ya, j_va = j_data["y_act"][te_j], j_data["valid_act"][te_j]
    j_d = np.linalg.norm(np.diff(hist_j, axis=1), axis=-1).sum(axis=1)
    j_grp = np.array([str(x) for x in j_data["scene"][te_j]])
    j_masks = {
        "lowdisp_76": j_data["e_true"][te_j] & (j_d < 0.50),
        "turn_47": (j_ya[:, 2] & j_va[:, 2]) | (j_ya[:, 3] & j_va[:, 3]),
        "all_1124": np.ones(len(te_j), dtype=bool),
    }
    j_horiz = {sk: _horizon_profile(j_preds, truth_j, sm, j_grp, 0.4, (0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8)) for sk, sm in j_masks.items()}

    doc = {
        "wave": "wave47_multi_horizon_conformal_robustness_and_latency_audit",
        "seeds": list(SEEDS),
        "pinns_multi_horizon_profiles": p_horiz,
        "jrdb_multi_horizon_profiles": j_horiz,
        "zero_retraining_split_conformal_pinns_4site_loso": {
            "Primary_Top1_CondMedoid": _split_conformal_pinns_loso(w45c["poof_top1_u"], w45c["ppred__Primary_Top1_CondMedoid"], b["truth"], b["grp"]),
            "IP_RIMM_SCPA_StrictO2_Top1": _split_conformal_pinns_loso(None, w46c["ppred__IP_RIMM_SCPA_StrictO2_Top1"], b["truth"], b["grp"]),
        },
        "robustness_and_truncation": _jitter_and_truncation_audit(b, device),
        "cpu_inference_latency_and_params": _benchmark_cpu_latency(device),
    }
    raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()})")


if __name__ == "__main__":
    main()
