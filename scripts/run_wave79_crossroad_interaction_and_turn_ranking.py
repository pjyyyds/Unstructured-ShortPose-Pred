"""Wave 79: Cross-Road Vehicle-Approach Interaction Replication (DUT & IMPTC),
Frozen-Candidate Strict-O(2) Turn Reranking on Unseen Sites/Intersections,
Pose-Active Non-Starter Audit (JRDB-766), and Blinded Field Turn+Step Kit.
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

from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci, safe_site_clip_ci
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave26_pinns_jrdb_ekr6_emergence import _fwd_ekr6, fit_ekr6_arm_fold
from scripts.run_wave29_pinns_pcr6_emergence import SEEDS
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm
from scripts.run_wave42_tnt_bodyparts_and_kooij_5seed import _fit_matched_rimm_variant
from scripts.run_wave45_same_path_o2_and_cache_5seed import O2_TRANSFORMS
from scripts.run_wave48_jrdb766_fp_mechanism_and_lower_rate_audit import _collect_jrdb_stationary_episodes
from scripts.run_wave62_dut3066_zeroshot_transfer_conformal_and_o2_audit import _load_dut_3066_bundle
from scripts.run_wave66_imptc564_zeroshot_saw_conformal_and_o2_audit import _load_imptc_bundle_w66
from scripts.run_wave69_canonical_span_crossrate_transfer_audit import causal_canonical_linear_resample
from scripts.run_wave78_equal_input_official_st_and_subgroups import _ade_fde_arr, load_pinns_bundle_from_staged
from scripts.run_jrdb_rc1_pose_quality_and_initiation_5seed import build_jrdb_3d_pose_o2_features
from src.models.cephalocaudal_and_car_gaze import extract_blazepose33_cephalocaudal_and_gaze, mask_neighbors_by_type
from src.models.cv_fallback_selector import compute_five_point_ols_cv, compute_last2_cv
from src.models.emergence_kalman_residual_6slot import calibrate_coherence_kalman_params, compute_split_anatomical_covisibility
from src.models.emergence_maneuver_6slot import compute_action_labels_with_onset
from src.models.frozen_turn_reranker_and_field_kit import (
    audit_pose_active_non_starters,
    decompose_turn_headroom_by_onset_and_visibility,
    extract_strict_o2_turn_cues,
    fit_oof_frozen_3slot_turn_reranker,
    predict_frozen_3slot_turn_reranker,
    score_dual_rater_field_turn_and_step_kit,
)
from src.models.new_site_start_direction import (
    build_causal_start_features,
    calibrate_source_lolo_fpr_thresholds,
    fit_balanced_logistic_start,
    predict_logistic_prob,
)
from src.models.rimm_ah_scpa import calibrate_source_rimm_params
from src.models.sawtooth_equivariant_prefilter import (
    apply_sawtooth_ols_prefilter,
    calibrate_sawtooth_thresholds_source_only,
)


def _car_ttc_masks(edges: np.ndarray, is_car: np.ndarray, nbr_mask: np.ndarray) -> dict[str, np.ndarray]:
    nm = nbr_mask > 0.5
    cm = nm & (is_car > 0.5)
    dist_c = np.where(cm, np.maximum(edges[:, :, 4], 1e-4), 99.0)
    vrad_c = np.where(cm, edges[:, :, 5], 0.0)
    dist_n = np.where(nm, np.maximum(edges[:, :, 4], 1e-4), 99.0)
    vrad_n = np.where(nm, edges[:, :, 5], 0.0)
    return {
        "all": np.ones(len(edges), dtype=bool),
        "nbr_present_10m": nm.any(axis=1),
        "nbr_closing_ttc_le4s": (nm & (vrad_n > 0.05) & (dist_n / np.maximum(vrad_n, 1e-4) <= 4.0)).any(axis=1),
        "car_present_10m": cm.any(axis=1),
        "car_closing_any_vrad": (cm & (vrad_c > 0.0)).any(axis=1),
        "car_closing_ttc_le4s": (cm & (vrad_c > 0.05) & (dist_c / np.maximum(vrad_c, 1e-4) <= 4.0)).any(axis=1),
    }


def _ext_gd(h_rel: np.ndarray, truth: np.ndarray, dt: np.ndarray, fut_s: np.ndarray, ed: np.ndarray, ic: np.ndarray, nm: np.ndarray, dev: torch.device) -> dict[str, torch.Tensor]:
    n = len(h_rel)
    return {
        "history": torch.from_numpy(h_rel).to(dev),
        "truth": torch.from_numpy(truth).to(dev),
        "bio_even": torch.zeros((n, 5, 11), dtype=torch.float32, device=dev),
        "pose_vec_world": torch.zeros((n, 5, 2, 2), dtype=torch.float64, device=dev),
        "signed_knee": torch.zeros((n, 5, 1), dtype=torch.float32, device=dev),
        "quality": torch.zeros((n, 4), dtype=torch.float32, device=dev),
        "m_pose": torch.zeros(n, dtype=torch.float32, device=dev),
        "bbox_h": torch.full((n, 5), 100.0, dtype=torch.float32, device=dev),
        "ank_conf": torch.zeros((n, 5), dtype=torch.float32, device=dev),
        "edges": torch.from_numpy(ed.astype(np.float32)).to(dev),
        "is_car": torch.from_numpy(ic.astype(np.float32)).to(dev),
        "nbr_mask": torch.from_numpy(nm.astype(np.float32)).to(dev),
        "obs_dt": torch.from_numpy(dt).to(dev),
        "fut_s": torch.from_numpy(fut_s).to(dev),
    }


def _agg_ext_slices(
    err_map: dict[str, np.ndarray], masks: dict[str, np.ndarray], grp: np.ndarray, pairs: list[tuple[str, str, str]]
) -> dict[str, object]:
    out: dict[str, object] = {}
    mw = {k: (v.mean(axis=0) if v.ndim == 3 else v) for k, v in err_map.items()}
    for snm, m in masks.items():
        idx = np.flatnonzero(m)
        if len(idx) == 0:
            out[snm] = {"n_windows": 0}
            continue
        gs = grp[idx]
        ug = sorted(set(gs.tolist()))
        mods = {}
        for k, ew in mw.items():
            es = ew[idx]
            ge = np.mean([es[gs == g].mean(axis=0) for g in ug], axis=0)
            pe = es.mean(axis=0)
            mods[k] = {
                "group_equal": {"ade_m": round(float(ge[0]), 6), "fde_m": round(float(ge[1]), 6)},
                "window_pooled": {"ade_m": round(float(pe[0]), 6), "fde_m": round(float(pe[1]), 6)},
            }
        prs = {}
        for pk, a, b in pairs:
            d = (mw[a] - mw[b])[idx]
            prs[pk] = {
                "group_equal": _loc_bootstrap_ci(d, gs, seed=7901) if len(ug) >= 2 else None,
                "window_pooled": _pooled_clip_bootstrap_ci(d, gs),
            }
        out[snm] = {"n_windows": int(len(idx)), "n_groups": int(len(ug)), "models": mods, "paired_ci95": prs}
    return out


def run_part_a_and_b3_external_roads(b_p: dict, inp_dir: Path, repo_dir: Path, dev: torch.device) -> dict[str, object]:
    """Train 4 Kooij interaction arms + frozen turn reranker strictly on PINNS (5 seeds); evaluate zero-shot on DUT & IMPTC."""
    gd_p, grp_p = b_p["gd"], b_p["grp"]
    all_tr = np.arange(len(b_p["hist"]), dtype=np.int64)
    rcfg = calibrate_source_rimm_params(gd_p["history"], gd_p["obs_dt"], gd_p["fut_s"], gd_p["truth"], grp_p)
    tau0, tau1 = calibrate_sawtooth_thresholds_source_only(
        b_p["hist"] - b_p["hist"][:, -1:, :], np.full((len(all_tr), 4), 0.1), gd_p["fut_s"].numpy(), b_p["truth"] - b_p["hist"][:, -1:, :]
    )

    # Fit OOF frozen-candidate 3-slot turn reranker strictly on PINNS 4-site LOSO (pure trajectory + neighbor)
    n_p = len(all_tr)
    cand3_oof = np.zeros((n_p, 3, 30, 2), dtype=np.float64)
    tlr_oof, mlr_oof = np.zeros((n_p, 2), dtype=np.float64), np.zeros((n_p, 2), dtype=np.float64)
    for held in sorted(set(grp_p.tolist())):
        te, tr = np.flatnonzero(grp_p == held), np.flatnonzero(grp_p != held)
        m_f = _fit_matched_rimm_variant(42, False, True, True, rcfg, grp_p, gd_p, None, None, tr, 128, 30, 1.8e-3, dev)
        with torch.inference_mode():
            fo = _fwd_rimm(m_f, gd_p, None, None, torch.from_numpy(te))
            cand3_oof[te] = fo["paths"][:, [0, 3, 4]].numpy()
            tlr_oof[te] = fo["act_logits"][:, [2, 3]].numpy()
            mlr_oof[te] = fo["logits"][:, [3, 4]].numpy()
    cues_p = extract_strict_o2_turn_cues(b_p["hist"], np.full((n_p, 4), 0.1), None, None, None, gd_p["edges"].numpy(), gd_p["is_car"].numpy(), gd_p["nbr_mask"].numpy(), tlr_oof, mlr_oof)
    turn_all_p = (b_p["ya"][:, 2] & b_p["va"][:, 2]) | (b_p["ya"][:, 3] & b_p["va"][:, 3])
    ext_reranker = fit_oof_frozen_3slot_turn_reranker(cues_p, cand3_oof, b_p["truth"], grp_p, turn_all_p)

    # Load unseen external benchmarks: DUT-3,066 (China campus) & IMPTC-564 (Germany signalized intersections)
    dut = _load_dut_3066_bundle(repo_dir, inp_dir / "dut_csv_cache", dev)
    h_dut_saw, _, _ = apply_sawtooth_ols_prefilter(dut["h_rel"], dut["obs_dt"], tau0, tau1)
    h_dut_ccsr, dt_dut_ccsr = causal_canonical_linear_resample(h_dut_saw, dut["obs_dt"], dt_canon=0.1)
    ed_dut = dut["g"]["edges"].astype(np.float64)
    ic_dut = (dut["g"]["source"] == 1).astype(np.float64)
    nm_dut = (dut["g"]["source"] >= 0).astype(np.float64)
    gd_dut = _ext_gd(h_dut_ccsr, dut["truth"], dt_dut_ccsr, dut["fut_s"], ed_dut, ic_dut, nm_dut, dev)

    im = _load_imptc_bundle_w66(inp_dir / "imptc_samples.tar.gz", dev)
    h_im_saw, _, _ = apply_sawtooth_ols_prefilter(im["h_rel"], im["obs_dt"], tau0, tau1)
    h_im_ccsr, dt_im_ccsr = causal_canonical_linear_resample(h_im_saw, im["obs_dt"], dt_canon=0.1)
    ed_im, ic_im, nm_im = im["edges"].astype(np.float64), im["is_car"].astype(np.float64), im["nbr_mask"].astype(np.float64)
    gd_im = _ext_gd(h_im_ccsr, im["truth"], dt_im_ccsr, im["fut_s"], ed_im, ic_im, nm_im, dev)

    arms = ("Train_MotionOnly", "Train_MotionPlusVehicleOnly", "Train_MotionPlusPedOnly", "Train_MotionPlusAllNeighbors", "SameWeight_MaskNeighbors", "FrozenGen_TurnReranked")
    e_dut = {k: np.zeros((len(SEEDS), dut["n"], 2), dtype=np.float64) for k in arms}
    e_im = {k: np.zeros((len(SEEDS), im["n"], 2), dtype=np.float64) for k in arms}
    e_dut["Last2_CV"] = _ade_fde_arr(compute_last2_cv(dut["h_rel"], dut["obs_dt"], dut["fut_s"])[0], dut["truth"])
    e_dut["OLS5_CV"] = _ade_fde_arr(compute_five_point_ols_cv(dut["h_rel"], dut["obs_dt"], dut["fut_s"])[0], dut["truth"])
    e_im["Last2_CV"] = _ade_fde_arr(compute_last2_cv(im["h_rel"], im["obs_dt"], im["fut_s"])[0], im["truth"])
    e_im["OLS5_CV"] = _ade_fde_arr(compute_five_point_ols_cv(im["h_rel"], im["obs_dt"], im["fut_s"])[0], im["truth"])
    return _eval_ext_5seed_loop(SEEDS, rcfg, grp_p, gd_p, all_tr, dut, gd_dut, e_dut, im, gd_im, e_im, ext_reranker, dev)


def _turn_mask_from_trajs(hist: np.ndarray, truth: np.ndarray, dt_fut: float = 0.1) -> np.ndarray:
    hm, fm = np.ones(hist.shape[1], dtype=np.float32), np.ones(truth.shape[1], dtype=np.float32)
    out = np.zeros(len(hist), dtype=bool)
    for i in range(len(hist)):
        ya, va, _ = compute_action_labels_with_onset(hist[i] - hist[i, -1:], hm, truth[i] - hist[i, -1:], fm, dt=dt_fut)
        out[i] = bool((ya[2] & va[2]) | (ya[3] & va[3]))
    return out


def _eval_ext_5seed_loop(
    seeds, rcfg, grp_p, gd_p, all_tr, dut, gd_dut, e_dut, im, gd_im, e_im, ext_reranker, dev: torch.device
) -> dict[str, object]:
    gd_p_none = mask_neighbors_by_type(gd_p, "none")
    gd_p_veh = mask_neighbors_by_type(gd_p, "vehicle_only")
    gd_p_ped = mask_neighbors_by_type(gd_p, "ped_only")

    idx_d = torch.arange(dut["n"], device=dev)
    idx_i = torch.arange(im["n"], device=dev)
    gd_d_none, gd_d_veh, gd_d_ped = mask_neighbors_by_type(gd_dut, "none"), mask_neighbors_by_type(gd_dut, "vehicle_only"), mask_neighbors_by_type(gd_dut, "ped_only")
    gd_i_none, gd_i_veh, gd_i_ped = mask_neighbors_by_type(gd_im, "none"), mask_neighbors_by_type(gd_im, "vehicle_only"), mask_neighbors_by_type(gd_im, "ped_only")

    for si, sd in enumerate(seeds):
        m_m0 = _fit_matched_rimm_variant(sd, False, False, True, rcfg, grp_p, gd_p_none, None, None, all_tr, 128, 30, 1.8e-3, dev)
        m_vh = _fit_matched_rimm_variant(sd, False, True, True, rcfg, grp_p, gd_p_veh, None, None, all_tr, 128, 30, 1.8e-3, dev)
        m_pd = _fit_matched_rimm_variant(sd, False, True, True, rcfg, grp_p, gd_p_ped, None, None, all_tr, 128, 30, 1.8e-3, dev)
        m_al = _fit_matched_rimm_variant(sd, False, True, True, rcfg, grp_p, gd_p, None, None, all_tr, 128, 30, 1.8e-3, dev)
        with torch.inference_mode():
            for tgt, gd_t, gd_tn, gd_tv, gd_tp, idx_t, err_d in (
                (dut, gd_dut, gd_d_none, gd_d_veh, gd_d_ped, idx_d, e_dut),
                (im, gd_im, gd_i_none, gd_i_veh, gd_i_ped, idx_i, e_im),
            ):
                gt = tgt["truth"]
                err_d["Train_MotionOnly"][si] = _ade_fde_arr(_fwd_rimm(m_m0, gd_tn, None, None, idx_t)["paths"][:, 0].numpy(), gt)
                err_d["Train_MotionPlusVehicleOnly"][si] = _ade_fde_arr(_fwd_rimm(m_vh, gd_tv, None, None, idx_t)["paths"][:, 0].numpy(), gt)
                err_d["Train_MotionPlusPedOnly"][si] = _ade_fde_arr(_fwd_rimm(m_pd, gd_tp, None, None, idx_t)["paths"][:, 0].numpy(), gt)
                fo_al = _fwd_rimm(m_al, gd_t, None, None, idx_t)
                err_d["Train_MotionPlusAllNeighbors"][si] = _ade_fde_arr(fo_al["paths"][:, 0].numpy(), gt)
                err_d["SameWeight_MaskNeighbors"][si] = _ade_fde_arr(_fwd_rimm(m_al, gd_tn, None, None, idx_t)["paths"][:, 0].numpy(), gt)
                c3 = fo_al["paths"][:, [0, 3, 4]].numpy()
                cues = extract_strict_o2_turn_cues(
                    gd_t["history"].numpy(), gd_t["obs_dt"].numpy(), None, None, None,
                    gd_t["edges"].numpy(), gd_t["is_car"].numpy(), gd_t["nbr_mask"].numpy(),
                    fo_al["act_logits"][:, [2, 3]].numpy(), fo_al["logits"][:, [3, 4]].numpy(),
                )
                sel_tr, _, _ = predict_frozen_3slot_turn_reranker(cues, c3, {**ext_reranker, "hold_margin": ext_reranker["active_hold_margin"]})
                err_d["FrozenGen_TurnReranked"][si] = _ade_fde_arr(sel_tr, gt)

    prs = [
        ("AllNeighbors_minus_MotionOnly", "Train_MotionPlusAllNeighbors", "Train_MotionOnly"),
        ("AllNeighbors_minus_VehicleOnly", "Train_MotionPlusAllNeighbors", "Train_MotionPlusVehicleOnly"),
        ("AllNeighbors_minus_PedOnly", "Train_MotionPlusAllNeighbors", "Train_MotionPlusPedOnly"),
        ("SameWeight_AllNbr_minus_MaskNbr", "Train_MotionPlusAllNeighbors", "SameWeight_MaskNeighbors"),
        ("AllNeighbors_minus_Last2_CV", "Train_MotionPlusAllNeighbors", "Last2_CV"),
        ("FrozenTurnReranked_minus_AllNeighbors", "FrozenGen_TurnReranked", "Train_MotionPlusAllNeighbors"),
    ]
    d_masks = {**_car_ttc_masks(dut["g"]["edges"], (dut["g"]["source"] == 1), (dut["g"]["source"] >= 0)), "turn_windows": _turn_mask_from_trajs(dut["h_rel"], dut["truth"], 3.0 / 30.0)}
    i_masks = {**_car_ttc_masks(im["edges"], im["is_car"], im["nbr_mask"]), "turn_windows": _turn_mask_from_trajs(im["h_rel"], im["truth"], float(im["fut_s"][0, 0]))}
    return {
        "dut_3066_unseen_campus_roads": _agg_ext_slices(e_dut, d_masks, dut["clips"], prs),
        "imptc_564_unseen_signalized_intersections": _agg_ext_slices(e_im, i_masks, im["seq"], prs),
    }


def run_part_b_pinns_and_jrdb_turn_reranking(b_p: dict, j_data: dict, dev: torch.device) -> dict[str, object]:
    """Evaluate Frozen-Generator Strict-O(2) 3-Slot Turn Reranker on unseen PINNS sites & unseen JRDB recordings."""
    # --- B1: PINNS 4-Site LOSO (5 seeds, frozen RIMM-SCPA 6-slot generator) ---
    gd_p, grp_p, unit_p, jac_p = b_p["gd"], b_p["grp"], b_p["unit"], b_p["jac"]
    n_p = len(b_p["hist"])
    with torch.inference_mode():
        sc_p = compute_split_anatomical_covisibility(b_p["kpts"], b_p["bbox"], gd_p["bio_even"], gd_p["pose_vec_world"], gd_p["signed_knee"], gd_p["quality"])
    qu_p = sc_p["q_upper"].numpy()
    bh_p = b_p["bbox"][:, :, 3].numpy()
    turn_all_p = (b_p["ya"][:, 2] & b_p["va"][:, 2]) | (b_p["ya"][:, 3] & b_p["va"][:, 3])
    turn_on_p = np.where(b_p["ya"][:, 2] & b_p["va"][:, 2], b_p["onset"][:, 2], b_p["onset"][:, 3])

    e_s0 = np.zeros((len(SEEDS), n_p, 2), dtype=np.float64)
    e_rr = np.zeros((len(SEEDS), n_p, 2), dtype=np.float64)
    e_rr_act = np.zeros((len(SEEDS), n_p, 2), dtype=np.float64)
    e_min3 = np.zeros((len(SEEDS), n_p), dtype=np.float64)
    sw_rate_p = np.zeros((len(SEEDS), n_p), dtype=np.float64)
    sw_act_p = np.zeros((len(SEEDS), n_p), dtype=np.float64)

    sites = sorted(set(grp_p.tolist()))
    # Precompute source-site OOF candidates on seed=42 for inner OOF reranker fitting per LOSO fold
    c3_s42 = np.zeros((n_p, 3, 30, 2), dtype=np.float64)
    tlr_s42, mlr_s42 = np.zeros((n_p, 2), dtype=np.float64), np.zeros((n_p, 2), dtype=np.float64)
    for g in sites:
        va, tr_g = np.flatnonzero(grp_p == g), np.flatnonzero(grp_p != g)
        rc = calibrate_source_rimm_params(gd_p["history"][tr_g], gd_p["obs_dt"][tr_g], gd_p["fut_s"][tr_g], gd_p["truth"][tr_g], grp_p[tr_g])
        mf = _fit_matched_rimm_variant(42, True, True, True, rc, grp_p, gd_p, sc_p, jac_p, tr_g, 128, 30, 1.8e-3, dev)
        with torch.inference_mode():
            fo = _fwd_rimm(mf, gd_p, sc_p, jac_p, torch.from_numpy(va))
            c3_s42[va] = fo["paths"][:, [0, 3, 4]].numpy()
            tlr_s42[va], mlr_s42[va] = fo["act_logits"][:, [2, 3]].numpy(), fo["logits"][:, [3, 4]].numpy()
    cues_s42 = extract_strict_o2_turn_cues(b_p["hist"], np.full((n_p, 4), 0.1), gd_p["pose_vec_world"].numpy(), qu_p, bh_p, gd_p["edges"].numpy(), gd_p["is_car"].numpy(), gd_p["nbr_mask"].numpy(), tlr_s42, mlr_s42)

    fold_rr = {}
    for held in sites:
        tr = np.flatnonzero(grp_p != held)
        cs_tr = {k: v[tr] for k, v in cues_s42.items()}
        fold_rr[held] = fit_oof_frozen_3slot_turn_reranker(cs_tr, c3_s42[tr], b_p["truth"][tr], grp_p[tr], turn_all_p[tr])

    for si, sd in enumerate(SEEDS):
        for held in sites:
            te, tr = np.flatnonzero(grp_p == held), np.flatnonzero(grp_p != held)
            rc = calibrate_source_rimm_params(gd_p["history"][tr], gd_p["obs_dt"][tr], gd_p["fut_s"][tr], gd_p["truth"][tr], grp_p[tr])
            mf = _fit_matched_rimm_variant(sd, True, True, True, rc, grp_p, gd_p, sc_p, jac_p, tr, 128, 30, 1.8e-3, dev)
            with torch.inference_mode():
                fo = _fwd_rimm(mf, gd_p, sc_p, jac_p, torch.from_numpy(te))
                c3 = fo["paths"][:, [0, 3, 4]].numpy()
                tlr, mlr = fo["act_logits"][:, [2, 3]].numpy(), fo["logits"][:, [3, 4]].numpy()
            cs_te = extract_strict_o2_turn_cues(b_p["hist"][te], np.full((len(te), 4), 0.1), gd_p["pose_vec_world"][te].numpy(), qu_p[te], bh_p[te], gd_p["edges"][te].numpy(), gd_p["is_car"][te].numpy(), gd_p["nbr_mask"][te].numpy(), tlr, mlr)
            sel, ix, _ = predict_frozen_3slot_turn_reranker(cs_te, c3, fold_rr[held])
            md_act = {**fold_rr[held], "hold_margin": fold_rr[held]["active_hold_margin"]}
            sel_a, ix_a, _ = predict_frozen_3slot_turn_reranker(cs_te, c3, md_act)
            e_s0[si, te] = _ade_fde_arr(c3[:, 0], b_p["truth"][te])
            e_rr[si, te] = _ade_fde_arr(sel, b_p["truth"][te])
            e_rr_act[si, te] = _ade_fde_arr(sel_a, b_p["truth"][te])
            e_min3[si, te] = np.linalg.norm(c3 - b_p["truth"][te, None], axis=-1).mean(axis=-1).min(axis=1)
            sw_rate_p[si, te] = (ix != 0).astype(np.float64)
            sw_act_p[si, te] = (ix_a != 0).astype(np.float64)

    p_turn_masks = {
        "all_1482": b_p["masks"]["all_1482"],
        "core_74": b_p["masks"]["core_74"],
        "turn_55_emergence": b_p["masks"]["turn_55"],
        "all_turns_4sites": turn_all_p,
        "non_usa_turns": turn_all_p & (grp_p != "america_crossroad"),
        "upper_clear_turns": turn_all_p & (cues_s42["vis_upper"] >= 0.70),
    }
    t55 = b_p["masks"]["turn_55"]
    t55_decomp = decompose_turn_headroom_by_onset_and_visibility(
        e_s0.mean(0)[t55, 0], e_min3.mean(0)[t55], e_rr_act.mean(0)[t55, 0], turn_on_p[t55], cues_s42["vis_upper"][t55]
    )
    return {
        "pinns_4site_loso_frozen_reranking": _agg_ext_slices(
            {"Frozen_Slot0_Primary": e_s0, "FrozenGen_StrictO2_TurnReranked": e_rr, "FrozenGen_ActiveTurn_Reranked": e_rr_act},
            p_turn_masks, grp_p, [
                ("TurnReranked_minus_FrozenSlot0", "FrozenGen_StrictO2_TurnReranked", "Frozen_Slot0_Primary"),
                ("ActiveTurnReranked_minus_FrozenSlot0", "FrozenGen_ActiveTurn_Reranked", "Frozen_Slot0_Primary"),
            ],
        ),
        "pinns_turn55_active_switch_rate": round(float(sw_rate_p[:, t55].mean()), 5),
        "pinns_turn55_active_mode_switch_rate": round(float(sw_act_p[:, t55].mean()), 5),
        "pinns_core74_active_switch_rate": round(float(sw_rate_p[:, b_p["masks"]["core_74"]].mean()), 5),
        "pinns_turn55_onset_and_visibility_decomposition": t55_decomp,
        "jrdb_heldout_frozen_reranking": _run_jrdb_frozen_turn_reranking(j_data, dev),
    }


def _run_jrdb_frozen_turn_reranking(j_data: dict, dev: torch.device) -> dict[str, object]:
    is_b = j_data["is_blind"]
    tr_ids, te_ids = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    hist_np, truth_np = j_data["history"].numpy(), j_data["truth"].numpy()
    gd = {k: j_data[k].to(dev) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd["obs_dt"] = torch.full((len(hist_np), 1), 0.4, dtype=torch.float64, device=dev)
    gd["fut_s"] = torch.arange(1, 8, dtype=torch.float64, device=dev)[None].expand(len(hist_np), -1) * 0.4
    gd["y_act"], gd["valid_act"] = torch.from_numpy(j_data["y_act"]).to(dev), torch.from_numpy(j_data["valid_act"]).to(dev)
    with torch.inference_mode():
        sc_j = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    qu_j = sc_j["q_upper"].numpy()
    kal_cfg = calibrate_coherence_kalman_params(gd["history"][tr_ids], gd["obs_dt"][tr_ids], gd["fut_s"][tr_ids], gd["truth"][tr_ids], None)

    # Fit OOF reranker strictly across 9 source locations of train10 (zero blind3 access)
    loc_tr = j_data["location"][tr_ids]
    c3_oof = np.zeros((len(tr_ids), 3, 7, 2), dtype=np.float64)
    tlr_oof, mlr_oof = np.zeros((len(tr_ids), 2), dtype=np.float64), np.zeros((len(tr_ids), 2), dtype=np.float64)
    for g in sorted(set(loc_tr.tolist())):
        va_m = loc_tr == g
        itr, iva = tr_ids[~va_m], tr_ids[va_m]
        net = fit_ekr6_arm_fold(42, True, True, kal_cfg, j_data["location"], gd, sc_j, None, itr, 96, 30, 1.8e-3, dev)
        net.eval()
        with torch.inference_mode():
            fo = _fwd_ekr6(net, gd, sc_j, None, torch.from_numpy(iva))
            c3_oof[va_m] = fo["paths"][:, [0, 3, 4]].numpy()
            tlr_oof[va_m], mlr_oof[va_m] = fo["act_logits"][:, [2, 3]].numpy(), fo["logits"][:, [3, 4]].numpy()
    ya_tr, va_tr = j_data["y_act"][tr_ids], j_data["valid_act"][tr_ids]
    t_m_tr = (ya_tr[:, 2] & va_tr[:, 2]) | (ya_tr[:, 3] & va_tr[:, 3])
    cues_tr = extract_strict_o2_turn_cues(hist_np[tr_ids], np.full((len(tr_ids), 1), 0.4), gd["pose_vec_world"][tr_ids].numpy(), qu_j[tr_ids], None, gd["edges"][tr_ids].numpy(), gd["is_car"][tr_ids].numpy(), gd["nbr_mask"][tr_ids].numpy(), tlr_oof, mlr_oof)
    rr_j = fit_oof_frozen_3slot_turn_reranker(cues_tr, c3_oof, truth_np[tr_ids], loc_tr, t_m_tr)

    e_s0 = np.zeros((len(SEEDS), len(te_ids), 2), dtype=np.float64)
    e_rr = np.zeros((len(SEEDS), len(te_ids), 2), dtype=np.float64)
    e_rr_act = np.zeros((len(SEEDS), len(te_ids), 2), dtype=np.float64)
    sw_j = np.zeros((len(SEEDS), len(te_ids)), dtype=np.float64)
    sw_j_act = np.zeros((len(SEEDS), len(te_ids)), dtype=np.float64)
    rr_j_act = {**rr_j, "hold_margin": rr_j["active_hold_margin"]}
    for si, sd in enumerate(SEEDS):
        net = fit_ekr6_arm_fold(sd, True, True, kal_cfg, j_data["location"], gd, sc_j, None, tr_ids, 96, 30, 1.8e-3, dev)
        net.eval()
        with torch.inference_mode():
            fo = _fwd_ekr6(net, gd, sc_j, None, torch.from_numpy(te_ids))
            c3 = fo["paths"][:, [0, 3, 4]].numpy()
            tlr, mlr = fo["act_logits"][:, [2, 3]].numpy(), fo["logits"][:, [3, 4]].numpy()
        cues_te = extract_strict_o2_turn_cues(hist_np[te_ids], np.full((len(te_ids), 1), 0.4), gd["pose_vec_world"][te_ids].numpy(), qu_j[te_ids], None, gd["edges"][te_ids].numpy(), gd["is_car"][te_ids].numpy(), gd["nbr_mask"][te_ids].numpy(), tlr, mlr)
        sel, ix, _ = predict_frozen_3slot_turn_reranker(cues_te, c3, rr_j)
        sel_a, ix_a, _ = predict_frozen_3slot_turn_reranker(cues_te, c3, rr_j_act)
        e_s0[si] = _ade_fde_arr(c3[:, 0], truth_np[te_ids])
        e_rr[si] = _ade_fde_arr(sel, truth_np[te_ids])
        e_rr_act[si] = _ade_fde_arr(sel_a, truth_np[te_ids])
        sw_j[si] = (ix != 0).astype(np.float64)
        sw_j_act[si] = (ix_a != 0).astype(np.float64)

    sc_te = np.asarray(j_data["scene"][te_ids], dtype=str)
    ya_te, va_te = j_data["y_act"][te_ids], j_data["valid_act"][te_ids]
    turn_47 = (ya_te[:, 2] & va_te[:, 2]) | (ya_te[:, 3] & va_te[:, 3])
    d_te = np.linalg.norm(np.diff(hist_np[te_ids], axis=1), axis=-1).sum(axis=1)
    j_masks = {
        "all_1124": np.ones(len(te_ids), dtype=bool),
        "lowdisp_76": j_data["e_true"][te_ids] & (d_te < 0.50),
        "turn_47_all": turn_47,
        "turn_gates_distinct_site": turn_47 & np.char.startswith(sc_te, "gates-ai-lab"),
        "turn_upper_clear_ge0p70": turn_47 & (qu_j[te_ids] >= 0.70),
    }
    return {
        "slices": _agg_ext_slices(
            {"Frozen_EKR6_Slot0": e_s0, "FrozenGen_StrictO2_TurnReranked": e_rr, "FrozenGen_ActiveTurn_Reranked": e_rr_act},
            j_masks, sc_te, [
                ("TurnReranked_minus_FrozenSlot0", "FrozenGen_StrictO2_TurnReranked", "Frozen_EKR6_Slot0"),
                ("ActiveTurnReranked_minus_FrozenSlot0", "FrozenGen_ActiveTurn_Reranked", "Frozen_EKR6_Slot0"),
            ],
        ),
        "turn_47_active_switch_rate": round(float(sw_j[:, turn_47].mean()), 5),
        "turn_47_active_mode_switch_rate": round(float(sw_j_act[:, turn_47].mean()), 5),
        "lowdisp_76_active_switch_rate": round(float(sw_j[:, j_masks["lowdisp_76"]].mean()), 5),
    }


def run_part_c_pose_active_non_starters_and_field_kit(repo_root: Path) -> dict[str, object]:
    """Audit JRDB-766 non-starter false alarms on pose-active (moving torso/limbs while standing) people & write field kit."""
    d = _collect_jrdb_stationary_episodes(repo_root)
    hist, boxes, joints = d["history"].astype(np.float64), d["boxes_2d"].astype(np.float64), d["joints"].astype(np.float64)
    edges, nbrm = d["edges"].astype(np.float64), d["nbr_mask"].astype(np.float64)
    ys, is_b, scene, loc = d["y_start"].astype(bool), d["is_blind"].astype(bool), d["scene"], d["location"]
    pf = build_jrdb_3d_pose_o2_features(joints)
    pv_np, be_np, sk_np = pf["pose_vec_world"].numpy(), pf["bio_even"].numpy(), pf["signed_knee"].numpy()
    ceph = extract_blazepose33_cephalocaudal_and_gaze(joints, pv_np, be_np, sk_np)
    base_mot = build_causal_start_features(hist, boxes, edges, nbrm, None, None, None, None, 0.4, include_pose=False)
    up, lo = ceph["upper_feat10"], ceph["lower_feat8"]

    # Causal 3D knee-ankle EMA smoothing (same 18D retention as Wave 60)
    j_ema = joints.copy()
    for t in range(1, 5):
        valid_prev = np.isfinite(j_ema[:, t - 1, [25, 26, 27, 28], :]).all(axis=-1, keepdims=True)
        cur_k = j_ema[:, t, [25, 26, 27, 28], :]
        prev_k = j_ema[:, t - 1, [25, 26, 27, 28], :]
        j_ema[:, t, [25, 26, 27, 28], :] = np.where(np.isfinite(cur_k) & valid_prev, 0.55 * cur_k + 0.45 * prev_k, cur_k)
    pf_ema = build_jrdb_3d_pose_o2_features(j_ema)
    ceph_ema = extract_blazepose33_cephalocaudal_and_gaze(j_ema, pf_ema["pose_vec_world"].numpy(), pf_ema["bio_even"].numpy(), pf_ema["signed_knee"].numpy())

    arms = {
        "Motion_Only": base_mot,
        "Motion_Plus_Upper": np.column_stack([base_mot, up]),
        "Motion_Plus_FullPose": np.column_stack([base_mot, up, lo]),
        "Motion_Plus_FullPose_3DKneeAnkleEMA": np.column_stack([base_mot, ceph_ema["upper_feat10"], ceph_ema["lower_feat8"]]),
    }
    tr, te = ~is_b, is_b
    al5, hits_24 = {}, {}
    for a, xa in arms.items():
        th_d, _ = calibrate_source_lolo_fpr_thresholds(xa[tr], ys[tr], loc[tr], budgets=(0.05,))
        md = fit_balanced_logistic_start(xa[tr], ys[tr], loc[tr])
        al = predict_logistic_prob(xa[te], md) >= float(th_d["fpr_05pct"])
        al5[a] = al
        hits_24[a] = int(al[ys[te]].sum())

    # Root-centered 3D skeletal movement magnitude across the 5-frame causal window on JRDB-766
    hip_ctr = 0.5 * (joints[:, :, 23:24, :] + joints[:, :, 24:25, :])
    rel_j = joints - hip_ctr
    step_d = np.linalg.norm(np.diff(rel_j, axis=1), axis=-1)
    pose_mot_te = np.nanmean(np.where(np.isfinite(step_d), step_d, 0.0), axis=(1, 2))[te]

    gates_m = np.char.startswith(np.asarray(scene[te], dtype=str), "gates-ai-lab")
    pose_avail_te = pf["m_pose"].numpy()[te] > 0.5
    # Write turnkey blinded dual-rater templates for future self-collected new-intersection Turn + First-Step clips
    ann_dir = repo_root / "data/annotations"
    hdr = "case_id,intersection_id,outcome_label,prep_frame,action_onset_frame,notes\n"
    rows_blank = "".join(f"F{k:02d},NEW_SITE_TBD,,,,\n" for k in range(1, 33))
    (ann_dir / "wave79_field_turn_step_rater1_blind_template.csv").write_text(hdr + rows_blank, encoding="utf-8")
    (ann_dir / "wave79_field_turn_step_rater2_blind_template.csv").write_text(hdr + rows_blank, encoding="utf-8")
    empty_check = score_dual_rater_field_turn_and_step_kit(hdr + rows_blank, hdr + rows_blank, {})

    return {
        "jrdb766_starter_hits_of_24": hits_24,
        "jrdb766_all3_pose_active_non_starter_audit": audit_pose_active_non_starters(pose_mot_te, ys[te], al5, pose_avail_te),
        "jrdb_gates_distinct_site_pose_active_audit": audit_pose_active_non_starters(pose_mot_te[gates_m], ys[te][gates_m], {k: v[gates_m] for k, v in al5.items()}, pose_avail_te[gates_m]),
        "field_turn_and_step_blind_kit": {
            "rater1_template": "data/annotations/wave79_field_turn_step_rater1_blind_template.csv",
            "rater2_template": "data/annotations/wave79_field_turn_step_rater2_blind_template.csv",
            "target_enrollment": "16 post-occlusion clear-head-shoulder turns + 8 post-occlusion first-step starters + 8 pose-active non-starters across >=2 new intersections",
            "independent_human_annotations_collected": False,
            "blank_template_scorer_verdict": empty_check,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=Path("results/wave79_crossroad_interaction_and_turn_ranking_verified.json"))
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    dev = torch.device("cpu")
    torch.set_num_threads(1)
    t0 = time.time()

    b_p = load_pinns_bundle_from_staged(args.inp_dir, repo_dir, dev)
    with open(args.inp_dir / "jrdb_cache.pkl", "rb") as f:
        j_data, _ = pickle.load(f)

    part_a_b3 = run_part_a_and_b3_external_roads(b_p, args.inp_dir, repo_dir, dev)
    print(f"[W79 Part A+B3 external roads] done ({time.time()-t0:.1f}s)", flush=True)
    part_b = run_part_b_pinns_and_jrdb_turn_reranking(b_p, j_data, dev)
    print(f"[W79 Part B PINNS+JRDB turn reranking] done ({time.time()-t0:.1f}s)", flush=True)
    part_c = run_part_c_pose_active_non_starters_and_field_kit(repo_dir)
    print(f"[W79 Part C pose-active non-starters & field kit] done ({time.time()-t0:.1f}s)", flush=True)

    doc = {
        "wave": "wave79_crossroad_interaction_frozen_turn_reranking_and_pose_active_nonstarters_5seed",
        "seeds": list(SEEDS),
        "part_a_and_b3_unseen_external_roads_dut_and_imptc": part_a_b3,
        "part_b_frozen_generator_turn_reranking_pinns_and_jrdb": part_b,
        "part_c_pose_active_non_starter_audit_and_field_kit": part_c,
    }
    raw_s = json.dumps(doc, indent=2, allow_nan=False) + "\n"
    if "pedestrian:" in raw_s:
        raise RuntimeError("Privacy check failed: raw pedestrian ID leaked")
    raw = raw_s.encode("utf-8")
    out_p = args.out_json if args.out_json.is_absolute() else (repo_dir / args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(raw)
    print(f"SAVED {out_p} (sha256={hashlib.sha256(raw).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
