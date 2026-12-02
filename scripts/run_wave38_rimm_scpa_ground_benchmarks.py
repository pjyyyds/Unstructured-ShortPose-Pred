"""Wave 38A: Dual-GPU Sharded 5-Seed Ground Benchmark of RIMM-SCPA (PINNS LOSO + Blind JRDB + Zero-Shot IMPTC)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from scripts.run_imptc_and_dair_o2_full_external import ensure_imptc_sample, load_imptc_with_neighbors
from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci, safe_site_clip_ci
from scripts.run_wave19_dut_imptc_conflict_and_conformal_5seed import ROT5, adapt_imptc_cohort
from scripts.run_wave23_pinns_video_audit_and_6slot_ranker import _fit_cond_precursor_head
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave29_pinns_pcr6_emergence import SEEDS
from scripts.run_wave34_pinns_aid_scpa_fast import _load_pinns_bundle
from scripts.run_wave36_jrdb_untouched_blind_holdout import load_jrdb_train10_and_blind3
from src.models.apa_precursor_leadtime import build_delayed_onset_start_stop_candidates
from src.models.cond_precursor_ranker import build_conditioned_precursor_features, select_medoid_expected_ade
from src.models.emergence_kalman_residual_6slot import (
    apply_ekr6_regime_selector,
    compute_split_anatomical_covisibility,
)
from src.models.emergence_maneuver_6slot import (
    fit_strict_source_platt_and_slot_selector,
    horizon_and_post_onset_errors,
)
from src.models.passivity_ray_pcr6 import fit_site_balanced_pcr6_oof_selector
from src.models.pose_trust_gate import (
    apply_foot_turn_pose_trust,
    compute_pose_trust_observables,
    fit_source_pose_trust_rules,
)
from src.models.rimm_ah_scpa import (
    O2RIMMAdaptiveHorizonSCPA6SlotNet,
    calibrate_source_rimm_params,
    compute_von_neumann_rimm_anchor,
    compute_weiszfeld_geometric_median,
    rimm_ah_scpa_loss,
)

PINNS_MODELS = (
    "VN_RIMM_Kinematic",
    "RIMM_SCPA_NoPose_Slot0",
    "RIMM_SCPA_Full_Slot0",
    "RIMM_SCPA_FootTurn_Slot0",
    "RIMM_SCPA_Top1_CondMedoid",
    "RIMM_SCPA_BayesL1_GeoMed",
)
JRDB_MODELS = (
    "VN_RIMM_Kinematic",
    "RIMM_SCPA_NoPose_Slot0",
    "RIMM_SCPA_Full_Slot0",
    "RIMM_SCPA_FootTurn_Slot0",
    "RIMM_SCPA_Top1_CondMedoid",
    "RIMM_SCPA_BayesL1_GeoMed",
)


def _fwd_rimm(
    model: O2RIMMAdaptiveHorizonSCPA6SlotNet,
    gd: dict[str, torch.Tensor],
    split_covis: dict[str, torch.Tensor] | None,
    jac_t: torch.Tensor | None,
    idx_t: torch.Tensor,
) -> dict[str, torch.Tensor]:
    sc_sub = {k: v[idx_t] for k, v in split_covis.items()} if split_covis is not None else None
    return model(
        history=gd["history"][idx_t],
        bio_even=gd["bio_even"][idx_t],
        pose_vec_world=gd["pose_vec_world"][idx_t],
        signed_knee=gd["signed_knee"][idx_t],
        q_vec=gd["quality"][idx_t],
        m_pose=gd["m_pose"][idx_t],
        split_covis=sc_sub,
        jac_uv_world=jac_t[idx_t] if jac_t is not None else None,
        bbox_h=gd["bbox_h"][idx_t] if "bbox_h" in gd else None,
        ank_conf=gd["ank_conf"][idx_t] if "ank_conf" in gd else None,
        edges=gd["edges"][idx_t],
        is_car=gd["is_car"][idx_t],
        nbr_mask=gd["nbr_mask"][idx_t],
        obs_dt=gd["obs_dt"][idx_t],
        fut_times_s=gd["fut_s"][idx_t],
    )


def _fwd_rimm_nopose(model: O2RIMMAdaptiveHorizonSCPA6SlotNet, gd: dict, split_covis: dict | None, jac_t: torch.Tensor | None, idx_t: torch.Tensor):
    return _fwd_rimm(model, {**gd, "m_pose": torch.zeros_like(gd["m_pose"])}, split_covis, jac_t, idx_t)


def _sub_obs(obs: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[idx] for k, v in obs.items()}


def fit_rimm_scpa_swa_fold(
    seed: int,
    use_pose: bool,
    use_usable_shutoff: bool,
    rimm_cfg: dict[str, float],
    grp_arr: np.ndarray,
    gd: dict[str, torch.Tensor],
    split_covis: dict[str, torch.Tensor] | None,
    jac_t: torch.Tensor | None,
    tr_ids: np.ndarray,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> O2RIMMAdaptiveHorizonSCPA6SlotNet:
    torch.manual_seed(seed + (173 if use_pose else 0) + 409)
    model = O2RIMMAdaptiveHorizonSCPA6SlotNet(
        use_pose=use_pose, use_interaction=True, use_ray_aniso_gain=(jac_t is not None),
        use_aid_pose=True, use_usable_shutoff=use_usable_shutoff, rimm_cfg=rimm_cfg,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.12)
    g_tr = grp_arr[tr_ids]
    u_g = sorted(set(g_tr.tolist()))
    w_np = np.zeros(len(tr_ids), dtype=np.float64)
    for g in u_g:
        m = g_tr == g
        w_np[m] = len(tr_ids) / (len(u_g) * max(int(m.sum()), 1))
    w_all = torch.zeros(gd["history"].size(0), dtype=torch.float64, device=device)
    tr_t = torch.from_numpy(tr_ids).to(device)
    w_all[tr_t] = torch.from_numpy(w_np).to(device)
    ya_tr, va_tr = gd["y_act"][tr_t], gd["valid_act"][tr_t]
    pw = ((va_tr.float().sum(0) - ya_tr.float().sum(0)) / ya_tr.float().sum(0).clamp_min(1.0)).clamp(1.0, 14.0)
    rng = np.random.default_rng(seed + 127)
    swa_start = max(epochs - max(4, epochs // 4), 0)
    swa_sum: dict[str, torch.Tensor] | None = None
    swa_n = 0
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(tr_ids)
        for s in range(0, len(perm), batch_size):
            b_t = torch.from_numpy(perm[s : s + batch_size]).to(device)
            opt.zero_grad(set_to_none=True)
            out = _fwd_rimm(model, gd, split_covis, jac_t, b_t)
            loss = rimm_ah_scpa_loss(out, gd["truth"][b_t], gd["history"][b_t], w_all[b_t], gd["y_act"][b_t], gd["valid_act"][b_t], pw)
            if loss is not None:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
        sch.step()
        if ep >= swa_start:
            sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
            swa_sum = sd if swa_sum is None else {k: swa_sum[k] + sd[k] for k in sd}
            swa_n += 1
    if swa_sum is not None and swa_n > 0:
        model.load_state_dict({k: swa_sum[k] / float(swa_n) for k in swa_sum})
    model.eval()
    return model


def run_pinns_rimm_shard(b: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
    dt = 0.1
    n, tf = len(b["hist"]), b["truth"].shape[1]
    gd, grp_arr, jac_g = b["gd"], b["grp"], b["jac"]
    groups = sorted(set(grp_arr.tolist()))
    fut_s_np = gd["fut_s"].detach().cpu().numpy()
    cor_xy = gd["pose_vec_world"][:, -1, 0].detach().cpu().numpy()
    path_len_all = np.linalg.norm(np.diff(b["hist"], axis=1), axis=-1).sum(axis=1)
    cv_world = b["hist"][:, -1:, :] + ((b["hist"][:, -1] - b["hist"][:, -2]) / dt)[:, None, :] * fut_s_np[:, :, None]
    obs_all = compute_pose_trust_observables(b["hist"], gd["pose_vec_world"].cpu().numpy(), gd["m_pose"].cpu().numpy(), b["bbox"][:, :, 3].numpy())
    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(b["kpts"].to(device), b["bbox"].to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
        feat20 = build_conditioned_precursor_features(gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"], gd["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"])

    err_s = {nm: np.zeros((len(seed_list), n, 6), dtype=np.float64) for nm in PINNS_MODELS}
    jit_s = {nm: np.zeros((len(seed_list), n, 2), dtype=np.float64) for nm in ("Last2_CV_Jit5cm", "VN_RIMM_Kin_Jit5cm", "RIMM_SCPA_Full_Jit5cm")}
    t0 = time.perf_counter()

    for si, seed in enumerate(seed_list):
        jrng = np.random.default_rng(seed + 9001)
        h_jit_np = b["hist"] + jrng.normal(0.0, 0.05, size=b["hist"].shape)
        gd_jit = {**gd, "history": torch.from_numpy(h_jit_np).to(device)}
        for held in groups:
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_g, tr_g = torch.from_numpy(te).to(device), torch.from_numpy(tr).to(device)
            rcfg = calibrate_source_rimm_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], grp_arr[tr])
            with torch.inference_mode():
                pk_te = b["hist"][te, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g], **rcfg)["disp_world"].cpu().numpy()
            err_s["VN_RIMM_Kinematic"][si, te] = horizon_and_post_onset_errors(pk_te, b["truth"][te], b["onset"][te], dt=dt)

            m_np = fit_rimm_scpa_swa_fold(seed, False, True, rcfg, grp_arr, gd, sc, jac_g, tr, 128, epochs, 1.8e-3, device)
            m_po = fit_rimm_scpa_swa_fold(seed, True, True, rcfg, grp_arr, gd, sc, jac_g, tr, 128, epochs, 1.8e-3, device)
            with torch.inference_mode():
                p_np_ind = _fwd_rimm(m_np, gd, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()
                ot = _fwd_rimm(m_po, gd, sc, jac_g, te_g)
                pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
                p_same_np = _fwd_rimm_nopose(m_po, gd, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()
            err_s["RIMM_SCPA_NoPose_Slot0"][si, te] = horizon_and_post_onset_errors(p_np_ind, b["truth"][te], b["onset"][te], dt=dt)
            err_s["RIMM_SCPA_Full_Slot0"][si, te] = horizon_and_post_onset_errors(pwt[:, 0], b["truth"][te], b["onset"][te], dt=dt)

            src_gs = sorted(set(grp_arr[tr].tolist()))
            oof_ml, oof_cal, oof_pk, oof_snp = np.zeros((len(tr), 6)), np.zeros((len(tr), 5)), np.zeros((len(tr), 6, tf, 2)), np.zeros((len(tr), tf, 2))
            for gv in src_gs:
                vml = grp_arr[tr] == gv; itr, iva = tr[~vml], tr[vml]
                iva_g, itr_g = torch.from_numpy(iva).to(device), torch.from_numpy(itr).to(device)
                mi = fit_rimm_scpa_swa_fold(seed + 19, True, True, rcfg, grp_arr, gd, sc, jac_g, itr, 128, max(16, epochs // 2), 1.8e-3, device)
                with torch.inference_mode():
                    oo, otr = _fwd_rimm(mi, gd, sc, jac_g, iva_g), _fwd_rimm(mi, gd, sc, jac_g, itr_g)
                    oof_ml[vml], oof_pk[vml] = oo["logits"].cpu().numpy(), oo["paths"].cpu().numpy()
                    oof_snp[vml] = _fwd_rimm_nopose(mi, gd, sc, jac_g, iva_g)["paths"][:, 0].cpu().numpy()
                chi = _fit_cond_precursor_head(seed + 19, feat20, otr["act_logits"].detach(), gd["y_act"][itr_g], gd["valid_act"][itr_g], itr, device)
                with torch.inference_mode():
                    oof_cal[vml] = chi(feat20[iva_g], oo["act_logits"]).cpu().numpy()

            pt_rules = fit_source_pose_trust_rules(cv_world[tr], oof_snp, oof_pk[:, 0], b["truth"][tr], _sub_obs(obs_all, tr), grp_arr[tr])
            p_ft, _ = apply_foot_turn_pose_trust(p_same_np, pwt[:, 0], _sub_obs(obs_all, te), pt_rules["foot_turn_pose"])
            err_s["RIMM_SCPA_FootTurn_Slot0"][si, te] = horizon_and_post_onset_errors(p_ft, b["truth"][te], b["onset"][te], dt=dt)

            med_st = float(np.median(b["onset"][tr][b["ya"][tr, 0], 0]) * dt) if b["ya"][tr, 0].any() else 0.7
            st_o, sp_o = build_delayed_onset_start_stop_candidates(b["hist"][tr], cor_xy[tr], np.full(len(tr), med_st), fut_s_np[tr], dt_obs=dt)
            oof_a = oof_pk.copy(); oof_a[:, 1], oof_a[:, 2] = st_o, sp_o
            cc = fit_strict_source_platt_and_slot_selector(oof_ml, oof_cal, oof_a, b["truth"][tr], b["ya"][tr], b["va"][tr])
            pco = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
            ixo = select_medoid_expected_ade(oof_a, oof_ml, pco, b["va"][tr], beta=max(float(cc["beta"]), 0.15))
            rcfg_s = fit_site_balanced_pcr6_oof_selector(pk_te[:0] if False else (b["hist"][tr, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **rcfg)["disp_world"].cpu().numpy()), oof_pk[:, 0], oof_a[np.arange(len(tr)), ixo], b["truth"][tr], path_len_all[tr], grp_arr[tr])

            with torch.inference_mode():
                otrf = _fwd_rimm(m_po, gd, sc, jac_g, tr_g)
            chf = _fit_cond_precursor_head(seed, feat20, otrf["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr, device)
            with torch.inference_mode():
                cal_te = chf(feat20[te_g], ot["act_logits"]).cpu().numpy()
            stt, spt = build_delayed_onset_start_stop_candidates(b["hist"][te], cor_xy[te], np.full(len(te), med_st), fut_s_np[te], dt_obs=dt)
            pwa = pwt.copy(); pwa[:, 1], pwa[:, 2] = stt, spt; pwa[:, 0] = p_ft
            pct = 1.0 / (1.0 + np.exp(-np.clip(cal_te * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
            ixt = select_medoid_expected_ade(pwa, lgt, pct, b["va"][te], beta=max(float(cc["beta"]), 0.15))
            p_top1 = apply_ekr6_regime_selector(pk_te, p_ft, pwa[np.arange(len(te)), ixt], path_len_all[te], rcfg_s)
            p_gm = apply_ekr6_regime_selector(pk_te, p_ft, compute_weiszfeld_geometric_median(pwa, lgt, pct, beta=max(float(cc["beta"]), 0.15)), path_len_all[te], rcfg_s)
            err_s["RIMM_SCPA_Top1_CondMedoid"][si, te] = horizon_and_post_onset_errors(p_top1, b["truth"][te], b["onset"][te], dt=dt)
            err_s["RIMM_SCPA_BayesL1_GeoMed"][si, te] = horizon_and_post_onset_errors(p_gm, b["truth"][te], b["onset"][te], dt=dt)

            cv_j = h_jit_np[te, -1:, :] + ((h_jit_np[te, -1] - h_jit_np[te, -2]) / dt)[:, None, :] * fut_s_np[te, :, None]
            with torch.inference_mode():
                rk_j = h_jit_np[te, -1:, :] + compute_von_neumann_rimm_anchor(gd_jit["history"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g], **rcfg)["disp_world"].cpu().numpy()
                net_j = _fwd_rimm(m_po, gd_jit, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()
            for jn, jp in (("Last2_CV_Jit5cm", cv_j), ("VN_RIMM_Kin_Jit5cm", rk_j), ("RIMM_SCPA_Full_Jit5cm", net_j)):
                dj = np.linalg.norm(jp - b["truth"][te], axis=-1)
                jit_s[jn][si, te] = np.column_stack((dj.mean(1), dj[:, -1]))
        print(f"[Wave 38 PINNS Shard] seed={seed} ({si+1}/{len(seed_list)}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return {**{f"err__{k}": v for k, v in err_s.items()}, **{f"jit__{k}": v for k, v in jit_s.items()}}


def summarize_pinns_rimm(b: dict, merged: dict[str, np.ndarray]) -> dict:
    dt = 0.1
    grp_arr, unit_arr = b["grp"], b["unit"]
    groups = sorted(set(grp_arr.tolist()))
    fut_s_np = b["gd"]["fut_s"].detach().cpu().numpy()
    cv_world = b["hist"][:, -1:, :] + ((b["hist"][:, -1] - b["hist"][:, -2]) / dt)[:, None, :] * fut_s_np[:, :, None]
    err_cv = horizon_and_post_onset_errors(cv_world, b["truth"], b["onset"], dt=dt)
    gt_disp3s = np.linalg.norm(b["truth"] - b["hist"][:, -1:, :], axis=-1).max(axis=-1)
    strata = {**b["strata"], "true_standing_gt_lt0p25m": gt_disp3s < 0.25}
    em = {nm: merged[f"err__{nm}"].mean(axis=0) for nm in PINNS_MODELS}
    jm = {nm: merged[f"jit__{nm}"].mean(axis=0) for nm in ("Last2_CV_Jit5cm", "VN_RIMM_Kin_Jit5cm", "RIMM_SCPA_Full_Jit5cm")}
    k6 = ("ade1_full_m", "fde1_full_m", "ade1_trig_0p5s_m", "ade1_trig_1p0s_m", "ade1_post_onset_0p5s_m", "ade1_post_onset_1p0s_m")
    _eq = lambda a6, m: {k: float(np.mean([a6[m & (grp_arr == g)].mean(axis=0) for g in groups if np.any(m & (grp_arr == g))], axis=0)[j]) for j, k in enumerate(k6)}
    _pl = lambda a6, m: {k: float(a6[m].mean(axis=0)[j]) for j, k in enumerate(k6)}
    _pr = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"group_equal": safe_site_clip_ci(d2[m], grp_arr[m], unit_arr[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], unit_arr[m])}

    out = {}
    for snm, msk in strata.items():
        if not msk.any():
            continue
        out[snm] = {
            "n_windows": int(msk.sum()),
            "models_group_equal": {"Last2_CV": _eq(err_cv, msk), **{nm: _eq(em[nm], msk) for nm in PINNS_MODELS}},
            "models_pooled_window_weighted": {"Last2_CV": _pl(err_cv, msk), **{nm: _pl(em[nm], msk) for nm in PINNS_MODELS}},
            "paired_ci": {
                "rimm_top1_condmedoid_minus_CV": _pr(em["RIMM_SCPA_Top1_CondMedoid"][:, :2] - err_cv[:, :2], msk),
                "rimm_slot0_minus_CV": _pr(em["RIMM_SCPA_Full_Slot0"][:, :2] - err_cv[:, :2], msk),
                "rimm_slot0_minus_nopose": _pr(em["RIMM_SCPA_Full_Slot0"][:, :2] - em["RIMM_SCPA_NoPose_Slot0"][:, :2], msk),
                "rimm_footturn_minus_nopose": _pr(em["RIMM_SCPA_FootTurn_Slot0"][:, :2] - em["RIMM_SCPA_NoPose_Slot0"][:, :2], msk),
                "rimm_bayes_l1_geomed_minus_CV": _pr(em["RIMM_SCPA_BayesL1_GeoMed"][:, :2] - err_cv[:, :2], msk),
                "vn_rimm_kin_minus_CV": _pr(em["VN_RIMM_Kinematic"][:, :2] - err_cv[:, :2], msk),
            },
        }
    jit_summary = {
        nm: {
            "group_equal_ade_m": float(np.mean([jm[nm][grp_arr == g, 0].mean() for g in groups])),
            "pooled_ade_m": float(jm[nm][:, 0].mean()),
            "us_site_ade_m": float(jm[nm][grp_arr == "us", 0].mean()) if np.any(grp_arr == "us") else None,
        }
        for nm in jm
    }
    return {"n_windows": len(b["hist"]), "strata": out, "jitter_5cm_stress_test": jit_summary}


def run_jrdb_rimm_shard(data: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    tr_ids, te_ids = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    n_te, tf = len(te_ids), truth_np.shape[1]
    t_steps = np.arange(1, tf + 1, dtype=np.float64)[None, :, None] * 0.4
    cv_all = hist_np[:, -1:, :] + ((hist_np[:, -1:] - hist_np[:, -2:-1]) / 0.4) * t_steps
    path_len_all = np.linalg.norm(np.diff(hist_np, axis=1), axis=-1).sum(axis=1)
    gd = {k: data[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd["obs_dt"] = torch.full((len(hist_np), 1), 0.4, dtype=torch.float64, device=device)
    gd["fut_s"] = torch.arange(1, tf + 1, dtype=torch.float64, device=device)[None].expand(len(hist_np), -1) * 0.4
    gd["y_act"], gd["valid_act"] = torch.from_numpy(ya_np).to(device), torch.from_numpy(va_np).to(device)
    tr_g, te_g = torch.from_numpy(tr_ids).to(device), torch.from_numpy(te_ids).to(device)
    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
        feat20 = build_conditioned_precursor_features(gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"], gd["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"])
    rcfg = calibrate_source_rimm_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], data["location"][tr_ids])
    obs_all = compute_pose_trust_observables(hist_np, data["pose_vec_world"].numpy(), data["m_pose"].numpy(), data["boxes_2d"][:, :, 3])
    with torch.inference_mode():
        pk_tr = hist_np[tr_ids, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], **rcfg)["disp_world"].cpu().numpy()
        pk_te = hist_np[te_ids, -1:, :] + compute_von_neumann_rimm_anchor(gd["history"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g], **rcfg)["disp_world"].cpu().numpy()
    err_s = {nm: np.zeros((len(seed_list), n_te, 6), dtype=np.float64) for nm in JRDB_MODELS}
    locs_tr = sorted(set(data["location"][tr_ids].tolist()))
    cor_xy = data["pose_vec_world"][:, -1, 0].numpy()
    fut_s_np = gd["fut_s"].detach().cpu().numpy()

    for si, sd in enumerate(seed_list):
        err_s["VN_RIMM_Kinematic"][si] = horizon_and_post_onset_errors(pk_te, truth_np[te_ids], on_np[te_ids], dt=0.4)
        m_np = fit_rimm_scpa_swa_fold(sd, False, False, rcfg, data["location"], gd, sc, None, tr_ids, 96, epochs, 1.8e-3, device)
        m_po = fit_rimm_scpa_swa_fold(sd, True, False, rcfg, data["location"], gd, sc, None, tr_ids, 96, epochs, 1.8e-3, device)
        with torch.inference_mode():
            p_np_ind = _fwd_rimm(m_np, gd, sc, None, te_g)["paths"][:, 0].cpu().numpy()
            ot = _fwd_rimm(m_po, gd, sc, None, te_g)
            pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
            p_snp = _fwd_rimm_nopose(m_po, gd, sc, None, te_g)["paths"][:, 0].cpu().numpy()
        err_s["RIMM_SCPA_NoPose_Slot0"][si] = horizon_and_post_onset_errors(p_np_ind, truth_np[te_ids], on_np[te_ids], dt=0.4)
        err_s["RIMM_SCPA_Full_Slot0"][si] = horizon_and_post_onset_errors(pwt[:, 0], truth_np[te_ids], on_np[te_ids], dt=0.4)

        oof_ml, oof_cal, oof_pk, oof_snp = np.zeros((len(tr_ids), 6)), np.zeros((len(tr_ids), 5)), np.zeros((len(tr_ids), 6, tf, 2)), np.zeros((len(tr_ids), tf, 2))
        for lv in locs_tr:
            vml = data["location"][tr_ids] == lv; itr, iva = tr_ids[~vml], tr_ids[vml]
            if len(itr) == 0:
                continue
            iva_g, itr_g = torch.from_numpy(iva).to(device), torch.from_numpy(itr).to(device)
            mi = fit_rimm_scpa_swa_fold(sd + 29, True, False, rcfg, data["location"], gd, sc, None, itr, 96, max(14, epochs // 2), 1.8e-3, device)
            with torch.inference_mode():
                oo, otr = _fwd_rimm(mi, gd, sc, None, iva_g), _fwd_rimm(mi, gd, sc, None, itr_g)
                oof_ml[vml], oof_pk[vml] = oo["logits"].cpu().numpy(), oo["paths"].cpu().numpy()
                oof_snp[vml] = _fwd_rimm_nopose(mi, gd, sc, None, iva_g)["paths"][:, 0].cpu().numpy()
            chi = _fit_cond_precursor_head(sd + 29, feat20, otr["act_logits"].detach(), gd["y_act"][itr_g], gd["valid_act"][itr_g], itr, device)
            with torch.inference_mode():
                oof_cal[vml] = chi(feat20[iva_g], oo["act_logits"]).cpu().numpy()
        pt_r = fit_source_pose_trust_rules(cv_all[tr_ids], oof_snp, oof_pk[:, 0], truth_np[tr_ids], _sub_obs(obs_all, tr_ids), data["location"][tr_ids])
        p_ft, _ = apply_foot_turn_pose_trust(p_snp, pwt[:, 0], _sub_obs(obs_all, te_ids), pt_r["foot_turn_pose"])
        err_s["RIMM_SCPA_FootTurn_Slot0"][si] = horizon_and_post_onset_errors(p_ft, truth_np[te_ids], on_np[te_ids], dt=0.4)

        med_st = float(np.median(on_np[tr_ids][ya_np[tr_ids, 0], 0]) * 0.4) if ya_np[tr_ids, 0].any() else 0.8
        st_o, sp_o = build_delayed_onset_start_stop_candidates(hist_np[tr_ids], cor_xy[tr_ids], np.full(len(tr_ids), med_st), fut_s_np[tr_ids], dt_obs=0.4)
        oof_a = oof_pk.copy(); oof_a[:, 1], oof_a[:, 2] = st_o, sp_o
        cc = fit_strict_source_platt_and_slot_selector(oof_ml, oof_cal, oof_a, truth_np[tr_ids], ya_np[tr_ids], va_np[tr_ids])
        pco = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
        ixo = select_medoid_expected_ade(oof_a, oof_ml, pco, va_np[tr_ids], beta=max(float(cc["beta"]), 0.15))
        rcfg_s = fit_site_balanced_pcr6_oof_selector(pk_tr, oof_pk[:, 0], oof_a[np.arange(len(tr_ids)), ixo], truth_np[tr_ids], path_len_all[tr_ids], data["location"][tr_ids])
        with torch.inference_mode():
            otrf = _fwd_rimm(m_po, gd, sc, None, tr_g)
        chf = _fit_cond_precursor_head(sd, feat20, otrf["act_logits"].detach(), gd["y_act"][tr_g], gd["valid_act"][tr_g], tr_ids, device)
        with torch.inference_mode():
            cal_te = chf(feat20[te_g], ot["act_logits"]).cpu().numpy()
        stt, spt = build_delayed_onset_start_stop_candidates(hist_np[te_ids], cor_xy[te_ids], np.full(n_te, med_st), fut_s_np[te_ids], dt_obs=0.4)
        pwa = pwt.copy(); pwa[:, 1], pwa[:, 2] = stt, spt; pwa[:, 0] = p_ft
        pct = 1.0 / (1.0 + np.exp(-np.clip(cal_te * np.asarray(cc["a_pl"])[None] + np.asarray(cc["b_pl"])[None], -30.0, 30.0)))
        ixt = select_medoid_expected_ade(pwa, lgt, pct, va_np[te_ids], beta=max(float(cc["beta"]), 0.15))
        err_s["RIMM_SCPA_Top1_CondMedoid"][si] = horizon_and_post_onset_errors(apply_ekr6_regime_selector(pk_te, p_ft, pwa[np.arange(n_te), ixt], path_len_all[te_ids], rcfg_s), truth_np[te_ids], on_np[te_ids], dt=0.4)
        err_s["RIMM_SCPA_BayesL1_GeoMed"][si] = horizon_and_post_onset_errors(apply_ekr6_regime_selector(pk_te, p_ft, compute_weiszfeld_geometric_median(pwa, lgt, pct, beta=max(float(cc["beta"]), 0.15)), path_len_all[te_ids], rcfg_s), truth_np[te_ids], on_np[te_ids], dt=0.4)
    return {f"jerr__{k}": v for k, v in err_s.items()}


def summarize_jrdb_rimm(data: dict, merged: dict[str, np.ndarray]) -> dict:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    te_ids = np.flatnonzero(is_b)
    n_te, tf = len(te_ids), truth_np.shape[1]
    t_steps = np.arange(1, tf + 1, dtype=np.float64)[None, :, None] * 0.4
    cv_te = hist_np[te_ids, -1:, :] + ((hist_np[te_ids, -1:] - hist_np[te_ids, -2:-1]) / 0.4) * t_steps
    err_cv = horizon_and_post_onset_errors(cv_te, truth_np[te_ids], on_np[te_ids], dt=0.4)
    em = {nm: merged[f"jerr__{nm}"].mean(axis=0) for nm in JRDB_MODELS}
    sc_te, act_te = data["scene"][te_ids], data["actors"][te_ids]
    disp_te = np.linalg.norm(hist_np[te_ids, 1] - hist_np[te_ids, 0], axis=-1)
    gt_d = np.linalg.norm(truth_np[te_ids] - hist_np[te_ids, -1:, :], axis=-1).max(axis=-1)
    turn_te = (ya_np[te_ids, 2] & va_np[te_ids, 2]) | (ya_np[te_ids, 3] & va_np[te_ids, 3])
    strata = {
        "all_blind_windows": np.ones(n_te, bool),
        "blind_turn_active_maneuvers": turn_te,
        "blind_deocc_lowdisp_lt0p5m": data["e_true"][te_ids] & (disp_te < 0.50),
        "blind_true_standing_gt_lt0p25m": gt_d < 0.25,
    }
    scenes = sorted(set(sc_te.tolist()))
    k6 = ("ade1_full_m", "fde1_full_m", "ade_early1s_m", "fde_1s_m", "post_onset_0p5s_err_m", "post_onset_1p0s_err_m")
    _eq = lambda a, m: {k: float(np.mean([a[m & (sc_te == s)].mean(0) for s in scenes if np.any(m & (sc_te == s))], 0)[j]) for j, k in enumerate(k6)}
    _pl = lambda a, m: {k: float(a[m].mean(0)[j]) for j, k in enumerate(k6)}
    _pr = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"scene_equal": _loc_bootstrap_ci(d2[m], sc_te[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], act_te[m])}
    out_s = {}
    for snm, msk in strata.items():
        if msk.any():
            out_s[snm] = {
                "n_windows": int(msk.sum()),
                "models_scene_equal": {"Last2_CV": _eq(err_cv, msk), **{nm: _eq(em[nm], msk) for nm in JRDB_MODELS}},
                "models_pooled_window_weighted": {"Last2_CV": _pl(err_cv, msk), **{nm: _pl(em[nm], msk) for nm in JRDB_MODELS}},
                "paired_ci": {
                    "rimm_top1_condmedoid_minus_CV": _pr(em["RIMM_SCPA_Top1_CondMedoid"][:, :2] - err_cv[:, :2], msk),
                    "rimm_slot0_minus_CV": _pr(em["RIMM_SCPA_Full_Slot0"][:, :2] - err_cv[:, :2], msk),
                    "rimm_slot0_minus_nopose": _pr(em["RIMM_SCPA_Full_Slot0"][:, :2] - em["RIMM_SCPA_NoPose_Slot0"][:, :2], msk),
                    "rimm_footturn_minus_nopose": _pr(em["RIMM_SCPA_FootTurn_Slot0"][:, :2] - em["RIMM_SCPA_NoPose_Slot0"][:, :2], msk),
                    "rimm_bayes_l1_geomed_minus_CV": _pr(em["RIMM_SCPA_BayesL1_GeoMed"][:, :2] - err_cv[:, :2], msk),
                },
            }
    return {"n_blind_windows": n_te, "strata": out_s}


def _pad_nbr12(edges: np.ndarray, is_car: np.ndarray, nbr_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, m, d = edges.shape
    if m > 12:
        return edges[:, :12], is_car[:, :12], nbr_mask[:, :12]
    if m < 12:
        p = 12 - m
        return (
            np.pad(edges, ((0, 0), (0, p), (0, 0))),
            np.pad(is_car, ((0, 0), (0, p))),
            np.pad(nbr_mask, ((0, 0), (0, p))),
        )
    return edges, is_car, nbr_mask


def evaluate_imptc_zeroshot_and_o2(b_pinns: dict, imptc_tar_path: Path, epochs: int, device: torch.device, seeds: tuple[int, ...] = SEEDS) -> dict:
    imptc = adapt_imptc_cohort(load_imptc_with_neighbors(ensure_imptc_sample(imptc_tar_path)))
    ed12, ic12, nm12 = _pad_nbr12(imptc["edges"], imptc["is_car"], imptc["nbr_mask"])
    n_i = len(imptc["history"])
    h_t = torch.from_numpy(imptc["history"]).to(device)
    dt_t = torch.from_numpy(imptc["obs_dt"]).to(device)
    ft_t = torch.from_numpy(imptc["fut_s"]).to(device)
    ed_t, ic_t, nm_t = torch.from_numpy(ed12).to(device), torch.from_numpy(ic12).to(device), torch.from_numpy(nm12).to(device)

    gd_p = b_pinns["gd"]
    all_idx = np.arange(len(b_pinns["hist"]))
    rcfg = calibrate_source_rimm_params(gd_p["history"], gd_p["obs_dt"], gd_p["fut_s"], gd_p["truth"], b_pinns["grp"])
    with torch.inference_mode():
        pk_i = imptc["history"][:, -1:, :] + compute_von_neumann_rimm_anchor(h_t, dt_t, ft_t, **rcfg)["disp_world"].cpu().numpy()
    d_rk = np.linalg.norm(pk_i - imptc["truth"], axis=-1)
    rk_err = np.column_stack((d_rk.mean(1), d_rk[:, -1]))

    pred_sum = np.zeros((n_i, 30, 2), dtype=np.float64)
    max_swing = 0.0
    for sd in seeds:
        m0 = fit_rimm_scpa_swa_fold(sd, False, False, rcfg, b_pinns["grp"], gd_p, None, b_pinns["jac"], all_idx, 128, max(20, epochs - 6), 1.8e-3, device)
        with torch.inference_mode():
            p0 = m0(h_t, edges=ed_t, is_car=ic_t, nbr_mask=nm_t, obs_dt=dt_t, fut_times_s=ft_t)["paths"][:, 0].cpu().numpy()
            pred_sum += p0 / float(len(seeds))
            if sd == seeds[0]:
                for _, rm in ROT5[1:]:
                    rt = torch.from_numpy(rm).to(device=device, dtype=torch.float64)
                    hr = h_t @ rt.T
                    er = ed_t.clone()
                    er[:, :, 0:2] = (ed_t[:, :, 0:2].double() @ rt.T).float()
                    er[:, :, 2:4] = (ed_t[:, :, 2:4].double() @ rt.T).float()
                    pr = m0(hr, edges=er, is_car=ic_t, nbr_mask=nm_t, obs_dt=dt_t, fut_times_s=ft_t)["paths"][:, 0].cpu().numpy() @ rm
                    max_swing = max(max_swing, float(np.max(np.linalg.norm(pr - p0, axis=-1))))
    d_m = np.linalg.norm(pred_sum - imptc["truth"], axis=-1)
    m_err = np.column_stack((d_m.mean(1), d_m[:, -1]))
    grp = imptc["group"]
    u_g = sorted(set(grp.tolist()))
    _eq2 = lambda e2: {"ade_m": float(np.mean([e2[grp == g, 0].mean() for g in u_g])), "fde_m": float(np.mean([e2[grp == g, 1].mean() for g in u_g]))}
    return {
        "n_windows": n_i,
        "max_5axis_o2_swing_m": max_swing,
        "models_seq_equal": {"Last2_CV": _eq2(imptc["cv_err"]), "VN_RIMM_Kinematic": _eq2(rk_err), "RIMM_SCPA_NoPose_ZeroShot": _eq2(m_err)},
        "paired_seq_ci_minus_CV": _loc_bootstrap_ci(m_err - imptc["cv_err"], grp),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta-dir", type=Path, required=True)
    ap.add_argument("--pose-npz", type=Path, required=True)
    ap.add_argument("--joint-zip", type=Path, required=True)
    ap.add_argument("--causal-map-bin", type=Path, required=True)
    ap.add_argument("--video-cache-dir", type=Path, default=Path("/tmp/w38_vids"))
    ap.add_argument("--explicit-audit-json", type=Path, default=Path("data/annotations/pinns_explicit_241_visual_audit.json"))
    ap.add_argument("--wave24-labels-json", type=Path, default=Path("data/annotations/pinns_blind_raw_video_emergence_labels.json"))
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--imptc-tar", type=Path, default=Path("/tmp/w38_imptc.tar.gz"))
    ap.add_argument("--seeds", type=str, default="42,1024,2025,3407,4096")
    ap.add_argument("--pinns-shard-out", type=Path, default=None)
    ap.add_argument("--jrdb-shard-out", type=Path, default=None)
    ap.add_argument("--merge-pinns-shards", type=Path, nargs="*", default=None)
    ap.add_argument("--merge-jrdb-shards", type=Path, nargs="*", default=None)
    ap.add_argument("--zip-path", type=Path, default=Path("wave38_rimm_scpa_ground_benchmarks.zip"))
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--jrdb-epochs", type=int, default=30)
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    s_list = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.pinns_shard_out is not None or args.merge_pinns_shards:
        b = _load_pinns_bundle(args, dev)
        b["gd"]["bbox_h"] = b["bbox"][:, :, 3].to(dev)
        b["gd"]["ank_conf"] = (0.5 * (b["kpts"][:, :, 15, 2] + b["kpts"][:, :, 16, 2])).clamp(0.0, 1.0).to(dev)
    if args.pinns_shard_out is not None:
        np.savez_compressed(args.pinns_shard_out, **run_pinns_rimm_shard(b, s_list, args.epochs, dev))
    if args.jrdb_shard_out is not None:
        j_data, _ = load_jrdb_train10_and_blind3(args.repo_root)
        np.savez_compressed(args.jrdb_shard_out, **run_jrdb_rimm_shard(j_data, s_list, args.jrdb_epochs, dev))
    if args.merge_pinns_shards and args.merge_jrdb_shards:
        ps = [np.load(p, allow_pickle=False) for p in args.merge_pinns_shards]
        p_merged = {k: np.concatenate([s[k] for s in ps], axis=0) for k in ps[0].files}
        js = [np.load(p, allow_pickle=False) for p in args.merge_jrdb_shards]
        j_merged = {k: np.concatenate([s[k] for s in js], axis=0) for k in js[0].files}
        j_data, _ = load_jrdb_train10_and_blind3(args.repo_root)
        summary = {
            "wave": "wave38_rimm_scpa_ground_benchmarks_5seed",
            "pinns_4site_loso": summarize_pinns_rimm(b, p_merged),
            "jrdb_untouched_blind": summarize_jrdb_rimm(j_data, j_merged),
            "imptc_zeroshot_and_o2": evaluate_imptc_zeroshot_and_o2(b, args.imptc_tar, args.epochs, dev, SEEDS),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        raw_b = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
        sha_b = (json.dumps({"summary.json": hashlib.sha256(raw_b).hexdigest()}, indent=2) + "\n").encode("utf-8")
        args.zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("summary.json", raw_b)
            zf.writestr("sha256.json", sha_b)
        print(f"Saved {args.zip_path} ({args.zip_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
