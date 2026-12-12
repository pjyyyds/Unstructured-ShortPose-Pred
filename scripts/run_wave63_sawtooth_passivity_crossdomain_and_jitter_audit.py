"""Wave 63: Sawtooth-Equivariant Causal Observation Pre-Filter (SAW), André's Euler
Zigzag Constant (5/12 = 41.67%), Multi-Noise Jitter Curve, and 20-Seed Cross-Domain Audit.

Calibrates `(tau0, tau1)` strictly on source-fold clean + synthetic jittered trajectories
(`tau0 = Q_0.995(a_saw(S_tr^clean))`, zero target-site, zero JRDB-test, zero DUT reading)
and evaluates `SAW + IP-RIMM-SCPA` / `SAW + HN-IP` / `SAW + TA-IP*` across:
  (A) PINNS 4-site LOSO (5 seeds): clean `All-1,482`, `Core-74`, `Turn-55`, `VehClose-99`
      plus ground-position jitter curve `sigma in {0, 1, 2, 3, 5} cm`.
  (B) Held-out JRDB-1,124 (5 seeds, calibrated strictly on `train10`): `All-1,124`,
      `LowDisp-76`, `Turn-47`, and distinct physical site `gates-ai-lab_0`.
  (C) External zero-shot `DUT-3,066` (20 seeds, calibrated strictly on PINNS): `All-3,066`,
      `CarClosing-214`, `AllLowDisp-400`, `NewMidClip-52`, 72-pair conformal, and end-to-end
      5-transform full-O(2) equivariance (`My, Mx, R37, R143, Imp37` applied BEFORE prefilter).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import pickle
import time

import numpy as np
import torch

from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci
from scripts.run_wave19_dut_imptc_conflict_and_conformal_5seed import _eval_zero_retrain_conformal
from scripts.run_wave29_pinns_pcr6_emergence import SEEDS
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm
from scripts.run_wave40_single_version_and_cv_selector import _load_pinns_bundle_w40
from scripts.run_wave45_same_path_o2_and_cache_5seed import (
    O2_TRANSFORMS,
    _build_args_ns,
    _build_state_from_extracted,
)
from scripts.run_wave49_hn_ip_pareto_frontier_5seed import _fit_hn_pipeline_fold, _infer_w49_single_path
from scripts.run_wave53_causal_track_age_vs_pure5f_5seed import compute_pinns_causal_midclip_new_bit
from scripts.run_wave55_10seed_ip_rimm_and_ta_ip_audit import _fit_joint_ip_and_ta_fold, _infer_joint_ip_and_ta
from scripts.run_wave59_20seed_grand_convergence_audit import ALL_SEEDS_20
from scripts.run_wave62_dut3066_zeroshot_transfer_conformal_and_o2_audit import (
    _load_dut_3066_bundle,
    _summarize_dut_slice,
)
from src.models.cephalocaudal_and_car_gaze import (
    extract_blazepose33_cephalocaudal_and_gaze,
    extract_coco17_cephalocaudal_and_gaze,
)
from src.models.cv_fallback_selector import compute_five_point_ols_cv, compute_last2_cv
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.ip_rimm_scpa import compute_zigzag_inertial_anchor
from src.models.sawtooth_equivariant_prefilter import (
    apply_sawtooth_ols_prefilter,
    calibrate_sawtooth_thresholds_source_only,
    compute_sawtooth_amplitude,
)

EULER_ZIGZAG_4STEP_CONSTANT = 10.0 / 24.0  # 2 * E_4 / 4! = 5/12 = 0.416667


def _sawtooth_stats(hist: np.ndarray, obs_dt: np.ndarray | float, tau_ref: float) -> dict:
    dt4 = np.broadcast_to(np.asarray(obs_dt, dtype=np.float64), (len(hist), 4))
    sp = np.linalg.norm(np.diff(hist[:, -5:, :], axis=1), axis=-1) / np.maximum(dt4, 1e-4)
    ds = np.diff(sp, axis=1)
    strict_alt = ((ds[:, 0] * ds[:, 1]) < -1e-12) & ((ds[:, 1] * ds[:, 2]) < -1e-12)
    a = compute_sawtooth_amplitude(hist, obs_dt)
    return {
        "n_windows": int(len(hist)),
        "strict_alternating_sign_fraction": round(float(strict_alt.mean()), 6),
        "euler_zigzag_iid_reference_5_over_12": round(EULER_ZIGZAG_4STEP_CONSTANT, 6),
        "q50_mps": round(float(np.quantile(a, 0.50)), 5),
        "q95_mps": round(float(np.quantile(a, 0.95)), 5),
        "q99_mps": round(float(np.quantile(a, 0.99)), 5),
        "q995_mps": round(float(np.quantile(a, 0.995)), 5),
        "frac_gt_tau_ref": round(float((a > tau_ref).mean()), 6),
        "n_gt_tau_ref": int((a > tau_ref).sum()),
    }


def _make_pinns_state_with_hist(b: dict, h_new: np.ndarray, sc0: dict, ceph0: dict, device: torch.device) -> dict:
    b2 = dict(b)
    b2["hist"] = h_new
    gd2 = dict(b["gd"])
    gd2["history"] = torch.from_numpy(h_new).to(dtype=b["gd"]["history"].dtype, device=device)
    b2["gd"] = gd2
    return _build_state_from_extracted(b2, sc0, ceph0, np.eye(2, dtype=np.float64), device)


def _pinns_slice_summary(err: dict[str, np.ndarray], msk: np.ndarray, grp: np.ndarray) -> dict:
    ug = sorted(set(grp[msk].tolist()))
    g_m = grp[msk]
    out, mw = {}, {}
    for k, e in err.items():
        mw[k] = e[:, msk].mean(axis=0)
        sa = np.array([np.mean([e[i, msk][g_m == g, 0].mean() for g in ug]) for i in range(e.shape[0])], dtype=np.float64)
        sf = np.array([np.mean([e[i, msk][g_m == g, 1].mean() for g in ug]) for i in range(e.shape[0])], dtype=np.float64)
        out[k] = {
            "site_equal_ade_m": round(float(sa.mean()), 6),
            "site_equal_fde_m": round(float(sf.mean()), 6),
            "pooled_ade_m": round(float(e[:, msk, 0].mean()), 6),
            "between_seed_sd_mm": round(float(sa.std(ddof=1) * 1000.0), 3) if len(sa) > 1 else 0.0,
        }
    for k in out:
        if k != "Last2_CV":
            out[k]["delta_vs_last2_cv_ci95"] = _loc_bootstrap_ci(mw[k] - mw["Last2_CV"], g_m, 2000, 6301)
    return {"n_windows": int(msk.sum()), "models": out}


def _run_part_a_pinns_loso_and_jitter(
    b: dict, sc0: dict, ceph0: dict, st_id: dict, b_new_p: np.ndarray, epochs: int, device: torch.device
) -> dict:
    n = len(b["hist"])
    gd, grp = b["gd"], b["grp"]
    obs_dt = gd["obs_dt"].cpu().numpy()
    fut_s = gd["fut_s"].cpu().numpy()
    groups = sorted(set(grp.tolist()))
    sigmas = (0.0, 0.01, 0.02, 0.03, 0.05)
    arms = (
        "Last2_CV",
        "IP_RIMM_SCPA_StrictO2_Top1",
        "SAW_IP_RIMM_SCPA_StrictO2",
        "TA_IP_SharedHigh_NewTrackPassivity",
        "SAW_TA_IP_SharedHigh_NewTrackPassivity",
    )
    clean_err = {a: np.zeros((len(SEEDS), n, 2), dtype=np.float64) for a in arms}
    jit_ade = {f"{int(round(s*100))}cm": {a: np.zeros((len(SEEDS), n), dtype=np.float64) for a in arms} for s in sigmas}
    fold_taus = {}

    for gi, held in enumerate(groups):
        tr = np.flatnonzero(grp != held)
        t0_f, t1_f = calibrate_sawtooth_thresholds_source_only(b["hist"][tr], obs_dt[tr], fut_s[tr], b["truth"][tr], seed=6300 + gi)
        fold_taus[str(held)] = {"tau0_mps": round(t0_f, 5), "tau1_mps": round(t1_f, 5)}

    for si, seed in enumerate(SEEDS):
        for gi, held in enumerate(groups):
            te, tr = np.flatnonzero(grp == held), np.flatnonzero(grp != held)
            t0_f, t1_f = fold_taus[str(held)]["tau0_mps"], fold_taus[str(held)]["tau1_mps"]
            fit = _fit_joint_ip_and_ta_fold(seed, True, grp, gd, sc0, b["jac"], st_id, b["truth"], b["ya"], b["va"], b["onset"], b_new_p, tr, 0.1, 128, epochs, device)
            te_t = torch.from_numpy(te).to(device)
            for sig in sigmas:
                stag = f"{int(round(sig*100))}cm"
                rng = np.random.default_rng(63100 + 100 * si + int(round(sig * 1000)))
                h_in = b["hist"].copy() if sig == 0.0 else (b["hist"] + rng.normal(0.0, sig, size=b["hist"].shape))
                h_in = h_in - h_in[:, -1:, :]
                h_saw, _, _ = apply_sawtooth_ols_prefilter(h_in, obs_dt, t0_f, t1_f)
                st_raw = st_id if sig == 0.0 else _make_pinns_state_with_hist(b, h_in, sc0, ceph0, device)
                st_saw = _make_pinns_state_with_hist(b, h_saw, sc0, ceph0, device)
                cv_r, _ = compute_last2_cv(h_in[te], obs_dt[te], fut_s[te])
                o_raw = _infer_joint_ip_and_ta(st_raw, b_new_p, te, te_t, fit)
                o_saw = _infer_joint_ip_and_ta(st_saw, b_new_p, te, te_t, fit)
                pmap = {
                    "Last2_CV": cv_r,
                    "IP_RIMM_SCPA_StrictO2_Top1": o_raw["IP_RIMM_SCPA_StrictO2_Top1"],
                    "SAW_IP_RIMM_SCPA_StrictO2": o_saw["IP_RIMM_SCPA_StrictO2_Top1"],
                    "TA_IP_SharedHigh_NewTrackPassivity": o_raw["TA_IP_SharedHigh_NewTrackPassivity"],
                    "SAW_TA_IP_SharedHigh_NewTrackPassivity": o_saw["TA_IP_SharedHigh_NewTrackPassivity"],
                }
                for k_nm, pr in pmap.items():
                    dd = np.linalg.norm(pr - b["truth"][te], axis=-1)
                    jit_ade[stag][k_nm][si, te] = dd.mean(axis=1)
                    if sig == 0.0:
                        clean_err[k_nm][si, te] = np.column_stack((dd.mean(1), dd[:, -1]))
    st = b["strata"]
    ug = sorted(set(grp.tolist()))
    return {
        "source_only_fold_thresholds": fold_taus,
        "clean_4site_loso_5seed": {
            "all_1482": _pinns_slice_summary(clean_err, st["all_1482"], grp),
            "core_74": _pinns_slice_summary(clean_err, st["core_explicit_short_phys_lt0p5m"], grp),
            "turn_55": _pinns_slice_summary(clean_err, st["explicit_phys_emergence_turn_only"], grp),
        },
        "jitter_curve_4site_equal_ade_m": {
            stag: {k: round(float(np.mean([jit_ade[stag][k][:, grp == g].mean(axis=1).mean() for g in ug])), 6) for k in arms}
            for stag in jit_ade
        },
    }


def _run_part_b_jrdb_5seed(inp_dir: Path, epochs: int, device: torch.device) -> dict:
    with open(inp_dir / "jrdb_cache.pkl", "rb") as f:
        j_data, _ = pickle.load(f)
    h_j, t_j = j_data["history"].numpy().astype(np.float64), j_data["truth"].numpy().astype(np.float64)
    ya_j, va_j, on_j, is_b = j_data["y_act"], j_data["valid_act"], j_data["onset"], j_data["is_blind"]
    b_new_j = np.asarray(j_data["e_true"], dtype=bool)
    tr_j, te_j = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    fut_j = np.broadcast_to(np.arange(1, t_j.shape[1] + 1, dtype=np.float64)[None, :] * 0.4, (len(h_j), t_j.shape[1])).copy()
    tau0_j, tau1_j = calibrate_sawtooth_thresholds_source_only(h_j[tr_j], 0.4, fut_j[tr_j], t_j[tr_j], seed=6302)
    h_j_saw, _, _ = apply_sawtooth_ols_prefilter(h_j, 0.4, tau0_j, tau1_j)

    def _mk_jst(h_arr: np.ndarray) -> dict:
        gd_j = {k: j_data[k].to(device) for k in ("truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
        gd_j["history"] = torch.from_numpy(h_arr).to(dtype=j_data["history"].dtype, device=device)
        gd_j["obs_dt"] = torch.full((len(h_arr), 1), 0.4, dtype=torch.float64, device=device)
        gd_j["fut_s"] = torch.from_numpy(fut_j).to(device)
        gd_j["y_act"], gd_j["valid_act"] = torch.from_numpy(ya_j).to(device), torch.from_numpy(va_j).to(device)
        jb = {"gd": gd_j, "jac": None, "hist": h_arr, "bbox": torch.from_numpy(j_data["boxes_2d"])}
        ceph3 = extract_blazepose33_cephalocaudal_and_gaze(j_data["joints_3d"], j_data["pose_vec_world"].numpy(), j_data["bio_even"].numpy(), j_data["signed_knee"].numpy())
        with torch.inference_mode():
            scj = compute_split_anatomical_covisibility(None, None, gd_j["bio_even"], gd_j["pose_vec_world"], gd_j["signed_knee"], gd_j["quality"])
        return _build_state_from_extracted(jb, scj, ceph3, np.eye(2, dtype=np.float64), device)

    stj_raw, stj_saw = _mk_jst(h_j), _mk_jst(h_j_saw)
    arms_j = ("Last2_CV", "IP_RIMM_SCPA_StrictO2_Top1", "SAW_IP_RIMM_SCPA_StrictO2", "TA_IP_SharedHigh_NewTrackPassivity", "SAW_TA_IP_SharedHigh_NewTrackPassivity")
    ej = {a: np.zeros((len(SEEDS), len(te_j), 2), dtype=np.float64) for a in arms_j}
    cv_j, _ = compute_last2_cv(h_j[te_j], np.full((len(te_j), 4), 0.4, dtype=np.float64), fut_j[te_j])
    dc = np.linalg.norm(cv_j - t_j[te_j], axis=-1)
    te_t = torch.from_numpy(te_j).to(device)
    for si, seed in enumerate(SEEDS):
        ej["Last2_CV"][si] = np.column_stack((dc.mean(1), dc[:, -1]))
        fitj = _fit_joint_ip_and_ta_fold(seed, False, j_data["location"], stj_raw["gd"], stj_raw["sc"], None, stj_raw, t_j, ya_j, va_j, on_j, b_new_j, tr_j, 0.4, 96, epochs, device)
        oraw = _infer_joint_ip_and_ta(stj_raw, b_new_j, te_j, te_t, fitj)
        osaw = _infer_joint_ip_and_ta(stj_saw, b_new_j, te_j, te_t, fitj)
        for k_nm, pr in (("IP_RIMM_SCPA_StrictO2_Top1", oraw["IP_RIMM_SCPA_StrictO2_Top1"]), ("SAW_IP_RIMM_SCPA_StrictO2", osaw["IP_RIMM_SCPA_StrictO2_Top1"]), ("TA_IP_SharedHigh_NewTrackPassivity", oraw["TA_IP_SharedHigh_NewTrackPassivity"]), ("SAW_TA_IP_SharedHigh_NewTrackPassivity", osaw["TA_IP_SharedHigh_NewTrackPassivity"])):
            dd = np.linalg.norm(pr - t_j[te_j], axis=-1)
            ej[k_nm][si] = np.column_stack((dd.mean(1), dd[:, -1]))
    j_d = np.linalg.norm(np.diff(h_j[te_j], axis=1), axis=-1).sum(axis=1)
    j_sc = np.array([str(x) for x in j_data["scene"][te_j]])
    return {
        "train10_calibrated_thresholds": {"tau0_mps": round(tau0_j, 5), "tau1_mps": round(tau1_j, 5)},
        "sawtooth_distribution_heldout_1124": _sawtooth_stats(h_j[te_j], 0.4, tau0_j),
        "heldout_5seed_scene_equal": {
            "all_1124": _pinns_slice_summary(ej, np.ones(len(te_j), dtype=bool), j_sc),
            "lowdisp_76": _pinns_slice_summary(ej, b_new_j[te_j] & (j_d < 0.50), j_sc),
            "turn_47": _pinns_slice_summary(ej, (ya_j[te_j, 2] & va_j[te_j, 2]) | (ya_j[te_j, 3] & va_j[te_j, 3]), j_sc),
            "distinct_gates_ai_lab_0": _pinns_slice_summary(ej, j_sc == "gates-ai-lab-2019-02-08_0", j_sc),
        },
    }


def _make_dut_saw_state_one(
    d: dict, use_graph: bool, gmat: np.ndarray, tau0: float | None, tau1: float, device: torch.device
) -> dict:
    """Apply `gmat` to raw DUT history & edges FIRST, then run `apply_sawtooth_ols_prefilter`."""
    n = d["n"]
    g = d["g"]
    h_g = d["h_rel"] @ gmat.T
    if tau0 is not None:
        h_g, _, _ = apply_sawtooth_ols_prefilter(h_g, d["obs_dt"], tau0, tau1)
    ed = g["edges"].astype(np.float64).copy()
    ed[:, :, 0:2] = ed[:, :, 0:2] @ gmat.T
    ed[:, :, 2:4] = ed[:, :, 2:4] @ gmat.T
    nbr_m = (g["source"] >= 0).astype(np.float32) if use_graph else np.zeros((n, 12), dtype=np.float32)
    gd = {
        "history": torch.from_numpy(h_g).to(device),
        "truth": torch.from_numpy(d["truth"] @ gmat.T).to(device),
        "bio_even": torch.zeros((n, 5, 11), dtype=torch.float32, device=device),
        "pose_vec_world": torch.zeros((n, 5, 2, 2), dtype=torch.float64, device=device),
        "signed_knee": torch.zeros((n, 5, 1), dtype=torch.float32, device=device),
        "quality": torch.zeros((n, 4), dtype=torch.float32, device=device),
        "m_pose": torch.zeros(n, dtype=torch.float32, device=device),
        "bbox_h": torch.full((n, 5), 100.0, dtype=torch.float32, device=device),
        "ank_conf": torch.zeros((n, 5), dtype=torch.float32, device=device),
        "edges": torch.from_numpy(ed.astype(np.float32)).to(device),
        "is_car": torch.from_numpy((g["source"] == 1).astype(np.float32)).to(device),
        "nbr_mask": torch.from_numpy(nbr_m).to(device),
        "obs_dt": torch.from_numpy(d["obs_dt"]).to(device),
        "fut_s": torch.from_numpy(d["fut_s"]).to(device),
    }
    det_s = 1.0 if float(np.linalg.det(gmat)) >= 0.0 else -1.0
    s_uv = torch.tensor([[det_s, 0.0], [0.0, 1.0]], dtype=d["jac"].dtype, device=device)
    gt_j = torch.tensor(gmat, dtype=d["jac"].dtype, device=device)
    jac_g = torch.einsum("ab,ntbc,dc->ntad", s_uv, d["jac"], gt_j)
    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    ceph_z = extract_coco17_cephalocaudal_and_gaze(
        np.zeros((n, 5, 17, 3), dtype=np.float32),
        np.full((n, 5, 4), 100.0, dtype=np.float32),
        np.zeros((n, 5, 2, 2), dtype=np.float64),
        np.zeros((n, 5, 11), dtype=np.float32),
        np.zeros((n, 5, 1), dtype=np.float32),
    )
    jb = {"gd": gd, "jac": jac_g, "hist": h_g, "bbox": torch.full((n, 5, 4), 100.0, dtype=torch.float32)}
    return _build_state_from_extracted(jb, sc, ceph_z, np.eye(2, dtype=np.float64), device)


def _dut_slice_w63(err_map: dict[str, np.ndarray], mask: np.ndarray, clips: np.ndarray) -> dict:
    idx = np.flatnonzero(mask)
    c_sub = clips[idx]
    uc = sorted(set(c_sub.tolist()))
    models_out = {}
    mw = {k: v[:, idx].mean(axis=0) for k, v in err_map.items()}
    for k, ew in mw.items():
        ce = np.mean([ew[c_sub == c].mean(axis=0) for c in uc], axis=0)
        pe = ew.mean(axis=0)
        s_ade = np.array([np.mean([err_map[k][si, idx][c_sub == c, 0].mean() for c in uc]) for si in range(err_map[k].shape[0])], dtype=np.float64)
        sd_mm = float(s_ade.std(ddof=1) * 1000.0)
        models_out[k] = {
            "clip_equal": {"ade_m": round(float(ce[0]), 6), "fde_m": round(float(ce[1]), 6)},
            "window_pooled": {"ade_m": round(float(pe[0]), 6), "fde_m": round(float(pe[1]), 6)},
            "mc_se_20seed_ade_mm": round(sd_mm / np.sqrt(len(s_ade)), 3),
        }
    pairs = {}
    for a, b in (
        ("SAW_IP_RIMM_SCPA_StrictO2_NoGraph", "Last2_CV"),
        ("SAW_IP_RIMM_SCPA_StrictO2_NoGraph", "IP_RIMM_SCPA_StrictO2_NoGraph"),
        ("SAW_IP_RIMM_SCPA_StrictO2", "Last2_CV"),
        ("SAW_IP_RIMM_SCPA_StrictO2", "IP_RIMM_SCPA_StrictO2"),
        ("SAW_HN_IP_StrictO2_PopOpt", "Last2_CV"),
        ("SAW_TA_IP_SharedHigh_NewTrackPassivity", "Last2_CV"),
    ):
        pairs[f"{a}_minus_{b}"] = _loc_bootstrap_ci(mw[a] - mw[b], c_sub, seed=6305) if len(uc) >= 2 else None
    return {"n_windows": int(len(idx)), "n_clips": int(len(uc)), "models": models_out, "paired_clip_ci95": pairs}


def _run_part_c_dut3066_20seed(
    b_p: dict, sc_p: dict, st_p: dict, b_new_p: np.ndarray, dut: dict, tau0_p: float, tau1_p: float, epochs: int, device: torch.device
) -> dict:
    eye = np.eye(2, dtype=np.float64)
    st_raw_g = _make_dut_saw_state_one(dut, True, eye, None, tau1_p, device)
    st_raw_ng = _make_dut_saw_state_one(dut, False, eye, None, tau1_p, device)
    st_saw_g = _make_dut_saw_state_one(dut, True, eye, tau0_p, tau1_p, device)
    st_saw_ng = _make_dut_saw_state_one(dut, False, eye, tau0_p, tau1_p, device)
    st_saw_o2_g = {tn: _make_dut_saw_state_one(dut, True, gm, tau0_p, tau1_p, device) for tn, gm in O2_TRANSFORMS.items()}
    st_saw_o2_ng = {tn: _make_dut_saw_state_one(dut, False, gm, tau0_p, tau1_p, device) for tn, gm in O2_TRANSFORMS.items()}

    n_d = dut["n"]
    all_d = np.arange(n_d, dtype=np.int64)
    all_d_t = torch.from_numpy(all_d).to(device)
    all_tr_p = np.arange(len(b_p["hist"]), dtype=np.int64)
    cv2, _ = compute_last2_cv(dut["h_rel"], dut["obs_dt"], dut["fut_s"])
    cv5, _ = compute_five_point_ols_cv(dut["h_rel"], dut["obs_dt"], dut["fut_s"])
    d_cv2 = np.linalg.norm(cv2 - dut["truth"], axis=-1)
    d_cv5 = np.linalg.norm(cv5 - dut["truth"], axis=-1)

    arms = (
        "Last2_CV",
        "Window5_OLS_CV",
        "IP_RIMM_SCPA_StrictO2_NoGraph",
        "IP_RIMM_SCPA_StrictO2",
        "SAW_Zigzag_Inertial_Anchor",
        "SAW_IP_RIMM_SCPA_StrictO2_NoGraph",
        "SAW_IP_RIMM_SCPA_StrictO2",
        "SAW_HN_IP_StrictO2_PopOpt",
        "SAW_TA_IP_SharedHigh_NewTrackPassivity",
    )
    err = {a: np.zeros((len(ALL_SEEDS_20), n_d, 2), dtype=np.float64) for a in arms}
    o2_arms = ("SAW_IP_RIMM_SCPA_StrictO2_NoGraph", "SAW_IP_RIMM_SCPA_StrictO2", "SAW_HN_IP_StrictO2_PopOpt", "SAW_TA_IP_SharedHigh_NewTrackPassivity")
    tubes = {a: np.zeros((len(ALL_SEEDS_20), n_d, 2), dtype=np.float64) for a in o2_arms}
    o2_max = {a: {tn: 0.0 for tn in O2_TRANSFORMS} for a in o2_arms}

    for si, seed in enumerate(ALL_SEEDS_20):
        err["Last2_CV"][si] = np.column_stack((d_cv2.mean(1), d_cv2[:, -1]))
        err["Window5_OLS_CV"][si] = np.column_stack((d_cv5.mean(1), d_cv5[:, -1]))
        fit_ip = _fit_joint_ip_and_ta_fold(seed, True, b_p["grp"], b_p["gd"], sc_p, b_p["jac"], st_p, b_p["truth"], b_p["ya"], b_p["va"], b_p["onset"], b_new_p, all_tr_p, 0.1, 128, epochs, device)
        fit_hn = _fit_hn_pipeline_fold(seed, b_p["grp"], b_p["gd"], sc_p, b_p["jac"], st_p, b_p["truth"], b_p["ya"], b_p["va"], b_p["onset"], all_tr_p, 0.1, 128, args.epochs if False else epochs, device)
        with torch.inference_mode():
            p_zig_s = compute_zigzag_inertial_anchor(st_saw_g["gd"]["history"], st_saw_g["gd"]["obs_dt"], st_saw_g["gd"]["fut_s"], **fit_ip["ip_cfg"])["disp_world"].cpu().numpy()
            p6_ip_g = _fwd_rimm(fit_ip["m_ip"], st_saw_g["gd"], st_saw_g["sc"], st_saw_g["jac"], all_d_t)["paths"].cpu().numpy()
            p6_ip_ng = _fwd_rimm(fit_ip["m_ip"], st_saw_ng["gd"], st_saw_ng["sc"], st_saw_ng["jac"], all_d_t)["paths"].cpu().numpy()
            p6_hn_g = _fwd_rimm(fit_hn["m_hn"], st_saw_g["gd"], st_saw_g["sc"], st_saw_g["jac"], all_d_t)["paths"].cpu().numpy()
        o_rg = _infer_joint_ip_and_ta(st_raw_g, dut["b_new"], all_d, all_d_t, fit_ip)
        o_rng = _infer_joint_ip_and_ta(st_raw_ng, dut["b_new"], all_d, all_d_t, fit_ip)
        o_sg = _infer_joint_ip_and_ta(st_saw_g, dut["b_new"], all_d, all_d_t, fit_ip)
        o_sng = _infer_joint_ip_and_ta(st_saw_ng, dut["b_new"], all_d, all_d_t, fit_ip)
        o_shn = _infer_w49_single_path(st_saw_g, all_d, all_d_t, fit_hn)
        pmap = {
            "IP_RIMM_SCPA_StrictO2_NoGraph": o_rng["IP_RIMM_SCPA_StrictO2_Top1"],
            "IP_RIMM_SCPA_StrictO2": o_rg["IP_RIMM_SCPA_StrictO2_Top1"],
            "SAW_Zigzag_Inertial_Anchor": p_zig_s,
            "SAW_IP_RIMM_SCPA_StrictO2_NoGraph": o_sng["IP_RIMM_SCPA_StrictO2_Top1"],
            "SAW_IP_RIMM_SCPA_StrictO2": o_sg["IP_RIMM_SCPA_StrictO2_Top1"],
            "SAW_HN_IP_StrictO2_PopOpt": o_shn["HN_IP_StrictO2_PopOpt"],
            "SAW_TA_IP_SharedHigh_NewTrackPassivity": o_sg["TA_IP_SharedHigh_NewTrackPassivity"],
        }
        for k_nm, pr in pmap.items():
            dd = np.linalg.norm(pr - dut["truth"], axis=-1)
            err[k_nm][si] = np.column_stack((dd.mean(1), dd[:, -1]))
        u6_g = np.linalg.norm(p6_ip_g - dut["truth"][:, None], axis=-1).max(axis=-1).min(axis=-1)
        u6_ng = np.linalg.norm(p6_ip_ng - dut["truth"][:, None], axis=-1).max(axis=-1).min(axis=-1)
        u6_hn = np.linalg.norm(p6_hn_g - dut["truth"][:, None], axis=-1).max(axis=-1).min(axis=-1)
        for k_nm, p6_u in (("SAW_IP_RIMM_SCPA_StrictO2_NoGraph", u6_ng), ("SAW_IP_RIMM_SCPA_StrictO2", u6_g), ("SAW_HN_IP_StrictO2_PopOpt", u6_hn), ("SAW_TA_IP_SharedHigh_NewTrackPassivity", u6_g)):
            tubes[k_nm][si] = np.column_stack((np.linalg.norm(pmap[k_nm] - dut["truth"], axis=-1).max(axis=1), p6_u))
        for tn, gm in O2_TRANSFORMS.items():
            oi_tg = _infer_joint_ip_and_ta(st_saw_o2_g[tn], dut["b_new"], all_d, all_d_t, fit_ip)
            oi_tng = _infer_joint_ip_and_ta(st_saw_o2_ng[tn], dut["b_new"], all_d, all_d_t, fit_ip)
            oh_tg = _infer_w49_single_path(st_saw_o2_g[tn], all_d, all_d_t, fit_hn)
            tmap = {
                "SAW_IP_RIMM_SCPA_StrictO2_NoGraph": oi_tng["IP_RIMM_SCPA_StrictO2_Top1"],
                "SAW_IP_RIMM_SCPA_StrictO2": oi_tg["IP_RIMM_SCPA_StrictO2_Top1"],
                "SAW_HN_IP_StrictO2_PopOpt": oh_tg["HN_IP_StrictO2_PopOpt"],
                "SAW_TA_IP_SharedHigh_NewTrackPassivity": oi_tg["TA_IP_SharedHigh_NewTrackPassivity"],
            }
            for k_nm, pr_t in tmap.items():
                mx = float(np.linalg.norm((pmap[k_nm] @ gm.T) - pr_t, axis=-1).max())
                o2_max[k_nm][tn] = max(o2_max[k_nm][tn], mx)
        print(f"[W63 DUT-3066 SAW] seed={seed} ({si+1}/{len(ALL_SEEDS_20)})", flush=True)

    d5 = np.linalg.norm(np.diff(dut["h_rel"], axis=1), axis=-1).sum(axis=1)
    g = dut["g"]
    has_car = (g["source"] == 1).any(axis=1)
    car_close = ((g["source"] == 1) & (g["edges"][:, :, 5] > 0.20) & (g["edges"][:, :, 4] <= 10.0)).any(axis=1)
    m_lo = d5 < 0.50
    return {
        "pinns_source_calibrated_thresholds": {"tau0_mps": round(tau0_p, 5), "tau1_mps": round(tau1_p, 5)},
        "sawtooth_distribution_dut_3066": _sawtooth_stats(dut["h_rel"], dut["obs_dt"], tau0_p),
        "same_path_5transform_o2_max_discrepancy_m": {k: {tn: round(v, 10) for tn, v in d.items()} for k, d in o2_max.items()},
        "strata_20seed": {
            "all_3066": _dut_slice_w63(err, np.ones(n_d, dtype=bool), dut["clips"]),
            "car_closing_214": _dut_slice_w63(err, car_close, dut["clips"]),
            "car_present_392": _dut_slice_w63(err, has_car, dut["clips"]),
            "all_lowdisp_400": _dut_slice_w63(err, m_lo, dut["clips"]),
            "new_midclip_lowdisp_52": _dut_slice_w63(err, dut["b_new"] & m_lo, dut["clips"]),
        },
        "zero_retrain_split_conformal_72pair": _eval_zero_retrain_conformal(tubes, d_cv2.max(axis=1), dut["clips"]),
    }


def main() -> None:
    import hashlib

    ap = argparse.ArgumentParser()
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=30)
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    device = torch.device("cpu")
    torch.set_num_threads(2)
    t0 = time.time()

    b_p = _load_pinns_bundle_w40(_build_args_ns(args.inp_dir, repo_dir), device)
    b_p["gd"]["bbox_h"] = b_p["bbox"][:, :, 3].to(device)
    b_p["gd"]["ank_conf"] = (0.5 * (b_p["kpts"][:, :, 15, 2] + b_p["kpts"][:, :, 16, 2])).clamp(0.0, 1.0).to(device)
    b_new_p = compute_pinns_causal_midclip_new_bit(args.inp_dir)
    with torch.inference_mode():
        sc_p = compute_split_anatomical_covisibility(b_p["kpts"].to(device), b_p["bbox"].to(device), b_p["gd"]["bio_even"], b_p["gd"]["pose_vec_world"], b_p["gd"]["signed_knee"], b_p["gd"]["quality"])
    ceph_p = extract_coco17_cephalocaudal_and_gaze(b_p["kpts"].numpy(), b_p["bbox"].numpy(), b_p["gd"]["pose_vec_world"].cpu().numpy(), b_p["gd"]["bio_even"].cpu().numpy(), b_p["gd"]["signed_knee"].cpu().numpy())
    st_p = _build_state_from_extracted(b_p, sc_p, ceph_p, np.eye(2, dtype=np.float64), device)

    obs_dt_p = b_p["gd"]["obs_dt"].cpu().numpy()
    fut_s_p = b_p["gd"]["fut_s"].cpu().numpy()
    tau0_p, tau1_p = calibrate_sawtooth_thresholds_source_only(b_p["hist"], obs_dt_p, fut_s_p, b_p["truth"], seed=6399)
    dut = _load_dut_3066_bundle(repo_dir, args.inp_dir / "dut_csv_cache", device)

    part_a = _run_part_a_pinns_loso_and_jitter(b_p, sc_p, ceph_p, st_p, b_new_p, args.epochs, device)
    print(f"[W63] Part A PINNS LOSO + jitter done ({time.time()-t0:.1f}s)", flush=True)
    part_b = _run_part_b_jrdb_5seed(args.inp_dir, args.epochs, device)
    print(f"[W63] Part B JRDB-1124 done ({time.time()-t0:.1f}s)", flush=True)
    part_c = _run_part_c_dut3066_20seed(b_p, sc_p, st_p, b_new_p, dut, tau0_p, tau1_p, args.epochs, device)

    doc = {
        "wave": "wave63_sawtooth_passivity_crossdomain_and_jitter_audit",
        "euler_zigzag_4step_constant_5_over_12": round(EULER_ZIGZAG_4STEP_CONSTANT, 6),
        "sawtooth_distribution_pinns_clean_1482": _sawtooth_stats(b_p["hist"], obs_dt_p, tau0_p),
        "sawtooth_distribution_pinns_core74": _sawtooth_stats(b_p["hist"][b_p["strata"]["core_explicit_short_phys_lt0p5m"]], obs_dt_p[b_p["strata"]["core_explicit_short_phys_lt0p5m"]], tau0_p),
        "sawtooth_distribution_pinns_turn55": _sawtooth_stats(b_p["hist"][b_p["strata"]["explicit_phys_emergence_turn_only"]], obs_dt_p[b_p["strata"]["explicit_phys_emergence_turn_only"]], tau0_p),
        "part_a_pinns_loso_and_jitter": part_a,
        "part_b_jrdb_heldout_5seed": part_b,
        "part_c_dut3066_20seed_zeroshot": part_c,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_bytes(raw)
    print(f"SAVED {args.out_json} (sha256={hashlib.sha256(raw).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
