"""Wave 37A: Fixed-predictor 'when to trust pose' comparison on PINNS (4-site LOSO) & untouched blind JRDB.

Fixes ONE single predictor per fold/seed and compares strictly on that same predictor:
  1. SamePred_NoPose (m_pose = 0)
  2. SamePred_AlwaysPose (m_pose = m_pose_obs, w_pose = 1)
  3. SamePred_DispOnly_PoseTrust (w_pose from historical displacement only, source-site calibrated)
  4. SamePred_FootTurn_PoseTrust (w_pose from displacement + footpoint stability + multi-frame turn consistency)
  5. BlendCV_DispOnly vs. BlendCV_FootTurn (combining with CV blend calibrated strictly on training sites)
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci, safe_site_clip_ci
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave26_pinns_jrdb_ekr6_emergence import SEEDS, _fwd_ekr6, fit_ekr6_arm_fold
from scripts.run_wave34_pinns_aid_scpa_fast import _load_pinns_bundle
from scripts.run_wave35_pinns_deocc_usable_scpa import ZERO_JUMP, _fwd_ud, fit_ud_scpa_fold
from scripts.run_wave36_jrdb_untouched_blind_holdout import load_jrdb_train10_and_blind3
from src.models.emergence_kalman_residual_6slot import (
    calibrate_coherence_kalman_params,
    compute_split_anatomical_covisibility,
)
from src.models.emergence_maneuver_6slot import horizon_and_post_onset_errors
from src.models.pose_trust_gate import (
    apply_cv_blend_disp,
    apply_cv_blend_foot_turn,
    apply_disp_only_pose_trust,
    apply_foot_turn_pose_trust,
    compute_pose_trust_observables,
    fit_source_pose_trust_rules,
)

RULE_NAMES = (
    "SamePred_NoPose",
    "SamePred_AlwaysPose",
    "SamePred_DispOnly_PoseTrust",
    "SamePred_FootTurn_PoseTrust",
    "BlendCV_DispOnly",
    "BlendCV_FootTurn",
)


def _fwd_ud_nopose(model, gd: dict[str, torch.Tensor], split_covis: dict | None, jac_t: torch.Tensor | None, idx_t: torch.Tensor):
    gd_z = {**gd, "m_pose": torch.zeros_like(gd["m_pose"])}
    return _fwd_ud(model, gd_z, split_covis, jac_t, idx_t)


def _fwd_ekr_nopose(model, gd: dict[str, torch.Tensor], split_covis: dict | None, jac_t: torch.Tensor | None, idx_t: torch.Tensor):
    gd_z = {**gd, "m_pose": torch.zeros_like(gd["m_pose"])}
    return _fwd_ekr6(model, gd_z, split_covis, jac_t, idx_t)


def _sub_obs(obs: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[idx] for k, v in obs.items()}


def run_pinns_pose_trust_shard(b: dict, seed_list: list[int], epochs: int, device: torch.device) -> dict[str, np.ndarray]:
    dt = 0.1
    n, tf = len(b["hist"]), b["truth"].shape[1]
    gd, grp_arr, jac_g = b["gd"], b["grp"], b["jac"]
    groups = sorted(set(grp_arr.tolist()))
    fut_s_np = gd["fut_s"].detach().cpu().numpy()
    cv_world = b["hist"][:, -1:, :] + ((b["hist"][:, -1] - b["hist"][:, -2]) / dt)[:, None, :] * fut_s_np[:, :, None]
    obs_all = compute_pose_trust_observables(b["hist"], gd["pose_vec_world"].cpu().numpy(), gd["m_pose"].cpu().numpy(), b["bbox"][:, :, 3].numpy())
    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(b["kpts"].to(device), b["bbox"].to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])

    err_s = {nm: np.zeros((len(seed_list), n, 6), dtype=np.float64) for nm in RULE_NAMES}
    spurious_disp_s = {nm: np.zeros((len(seed_list), n), dtype=np.float64) for nm in RULE_NAMES}
    w_pose_s = {nm: np.zeros((len(seed_list), n), dtype=np.float64) for nm in ("DispOnly", "FootTurn")}
    t0 = time.perf_counter()

    for si, seed in enumerate(seed_list):
        for held in groups:
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_g = torch.from_numpy(te).to(device)
            # Single fixed predictor per fold/seed: UD_SCPA_Usable50 (zero jump filter confound!)
            mf = fit_ud_scpa_fold(seed, True, True, ZERO_JUMP, grp_arr, gd, sc, jac_g, tr, 128, epochs, 1.8e-3, device)

            # Source-sites inner OOF calibration (strictly training sites only!)
            src_gs = sorted(set(grp_arr[tr].tolist()))
            oof_np, oof_po = np.zeros((len(tr), tf, 2)), np.zeros((len(tr), tf, 2))
            for gv in src_gs:
                vml = grp_arr[tr] == gv
                itr, iva = tr[~vml], tr[vml]
                mi = fit_ud_scpa_fold(seed + 19, True, True, ZERO_JUMP, grp_arr, gd, sc, jac_g, itr, 128, max(16, epochs // 2), 1.8e-3, device)
                iva_g = torch.from_numpy(iva).to(device)
                with torch.inference_mode():
                    oof_po[vml] = _fwd_ud(mi, gd, sc, jac_g, iva_g)["paths"][:, 0].cpu().numpy()
                    oof_np[vml] = _fwd_ud_nopose(mi, gd, sc, jac_g, iva_g)["paths"][:, 0].cpu().numpy()
            rules_cfg = fit_source_pose_trust_rules(cv_world[tr], oof_np, oof_po, b["truth"][tr], _sub_obs(obs_all, tr), grp_arr[tr])

            with torch.inference_mode():
                p_po = _fwd_ud(mf, gd, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()
                p_np = _fwd_ud_nopose(mf, gd, sc, jac_g, te_g)["paths"][:, 0].cpu().numpy()
            obs_te = _sub_obs(obs_all, te)
            p_do, w_do = apply_disp_only_pose_trust(p_np, p_po, obs_te, rules_cfg["disp_only_pose"])
            p_ft, w_ft = apply_foot_turn_pose_trust(p_np, p_po, obs_te, rules_cfg["foot_turn_pose"])
            p_cv_do = apply_cv_blend_disp(cv_world[te], p_do, obs_te, rules_cfg["cv_blend_disp"])
            p_cv_ft = apply_cv_blend_foot_turn(cv_world[te], p_ft, obs_te, rules_cfg["cv_blend_foot_turn"])

            preds_te = {
                "SamePred_NoPose": p_np,
                "SamePred_AlwaysPose": p_po,
                "SamePred_DispOnly_PoseTrust": p_do,
                "SamePred_FootTurn_PoseTrust": p_ft,
                "BlendCV_DispOnly": p_cv_do,
                "BlendCV_FootTurn": p_cv_ft,
            }
            p0_te = b["hist"][te, -1:, :]
            for nm, pr in preds_te.items():
                err_s[nm][si, te] = horizon_and_post_onset_errors(pr, b["truth"][te], b["onset"][te], dt=dt)
                spurious_disp_s[nm][si, te] = np.linalg.norm(pr - p0_te, axis=-1).mean(axis=-1)
            w_pose_s["DispOnly"][si, te] = w_do
            w_pose_s["FootTurn"][si, te] = w_ft
        print(f"[Wave 37 PINNS Shard] seed={seed} ({si+1}/{len(seed_list)}) elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    return {**{f"err__{k}": v for k, v in err_s.items()}, **{f"sp__{k}": v for k, v in spurious_disp_s.items()}, "wp_disp": w_pose_s["DispOnly"], "wp_ft": w_pose_s["FootTurn"]}


def summarize_pinns_pose_trust(b: dict, merged: dict[str, np.ndarray]) -> dict:
    dt = 0.1
    grp_arr, unit_arr = b["grp"], dict(b["strata"])
    groups = sorted(set(grp_arr.tolist()))
    fut_s_np = b["gd"]["fut_s"].detach().cpu().numpy()
    cv_world = b["hist"][:, -1:, :] + ((b["hist"][:, -1] - b["hist"][:, -2]) / dt)[:, None, :] * fut_s_np[:, :, None]
    err_cv = horizon_and_post_onset_errors(cv_world, b["truth"], b["onset"], dt=dt)
    p0 = b["hist"][:, -1:, :]
    gt_disp3s = np.linalg.norm(b["truth"] - p0, axis=-1).max(axis=-1)
    cv_spurious = np.linalg.norm(cv_world - p0, axis=-1).mean(axis=-1)

    strata = dict(b["strata"])
    strata["true_standing_gt_lt0p25m"] = gt_disp3s < 0.25
    strata["core_74_true_standing"] = strata["core_explicit_short_phys_lt0p5m"] & (gt_disp3s < 0.25)

    em = {nm: merged[f"err__{nm}"].mean(axis=0) for nm in RULE_NAMES}
    spm = {nm: merged[f"sp__{nm}"].mean(axis=0) for nm in RULE_NAMES}
    wp_d, wp_f = merged["wp_disp"].mean(axis=0), merged["wp_ft"].mean(axis=0)
    keys6 = ("ade1_full_m", "fde1_full_m", "ade1_trig_0p5s_m", "ade1_trig_1p0s_m", "ade1_post_onset_0p5s_m", "ade1_post_onset_1p0s_m")
    _agg_eq = lambda a6, m: {k: float(np.mean([a6[m & (grp_arr == g)].mean(axis=0) for g in groups if np.any(m & (grp_arr == g))], axis=0)[j]) for j, k in enumerate(keys6)}
    _agg_pl = lambda a6, m: {k: float(a6[m].mean(axis=0)[j]) for j, k in enumerate(keys6)}
    _pair = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"group_equal": safe_site_clip_ci(d2[m], grp_arr[m], b["unit"][m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], b["unit"][m])}

    out = {}
    for snm, msk in strata.items():
        if not msk.any():
            continue
        out[snm] = {
            "n_windows": int(msk.sum()),
            "n_units": len(set(b["unit"][msk].tolist())),
            "n_groups": len(set(grp_arr[msk].tolist())),
            "mean_pose_weight_disp_only": float(wp_d[msk].mean()),
            "mean_pose_weight_foot_turn": float(wp_f[msk].mean()),
            "mean_pred_disp_m_pooled": {"Last2_CV": float(cv_spurious[msk].mean()), **{nm: float(spm[nm][msk].mean()) for nm in RULE_NAMES}},
            "models_group_equal": {"Last2_CV": _agg_eq(err_cv, msk), **{nm: _agg_eq(em[nm], msk) for nm in RULE_NAMES}},
            "models_pooled_window_weighted": {"Last2_CV": _agg_pl(err_cv, msk), **{nm: _agg_pl(em[nm], msk) for nm in RULE_NAMES}},
            "paired_ci": {
                "foot_turn_minus_disp_only_slot0": _pair(em["SamePred_FootTurn_PoseTrust"][:, :2] - em["SamePred_DispOnly_PoseTrust"][:, :2], msk),
                "foot_turn_minus_always_pose_slot0": _pair(em["SamePred_FootTurn_PoseTrust"][:, :2] - em["SamePred_AlwaysPose"][:, :2], msk),
                "foot_turn_minus_nopose_slot0": _pair(em["SamePred_FootTurn_PoseTrust"][:, :2] - em["SamePred_NoPose"][:, :2], msk),
                "disp_only_minus_nopose_slot0": _pair(em["SamePred_DispOnly_PoseTrust"][:, :2] - em["SamePred_NoPose"][:, :2], msk),
                "always_pose_minus_nopose_slot0": _pair(em["SamePred_AlwaysPose"][:, :2] - em["SamePred_NoPose"][:, :2], msk),
                "blend_foot_turn_minus_blend_disp": _pair(em["BlendCV_FootTurn"][:, :2] - em["BlendCV_DispOnly"][:, :2], msk),
                "blend_foot_turn_minus_CV": _pair(em["BlendCV_FootTurn"][:, :2] - err_cv[:, :2], msk),
            },
        }
    return {"n_windows": len(b["hist"]), "strata": out}


def evaluate_jrdb_blind_pose_trust(data: dict, epochs: int, device: torch.device, seeds: tuple[int, ...] = SEEDS) -> dict:
    hist_np, truth_np = data["history"].numpy(), data["truth"].numpy()
    ya_np, va_np, on_np, is_b = data["y_act"], data["valid_act"], data["onset"], data["is_blind"]
    tr_ids, te_ids = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    n_te, tf = len(te_ids), truth_np.shape[1]
    t_steps = np.arange(1, tf + 1, dtype=np.float64)[None, :, None] * 0.4
    cv_all = ((hist_np[:, -1:] - hist_np[:, -2:-1]) / 0.4) * t_steps
    err_cv = horizon_and_post_onset_errors(cv_all[te_ids], truth_np[te_ids], on_np[te_ids], dt=0.4)

    gd = {k: data[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd["obs_dt"] = torch.full((len(hist_np), 1), 0.4, dtype=torch.float64, device=device)
    gd["fut_s"] = torch.arange(1, tf + 1, dtype=torch.float64, device=device)[None].expand(len(hist_np), -1) * 0.4
    gd["y_act"], gd["valid_act"] = torch.from_numpy(ya_np).to(device), torch.from_numpy(va_np).to(device)
    with torch.inference_mode():
        sc = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    tr_g, te_g = torch.from_numpy(tr_ids).to(device), torch.from_numpy(te_ids).to(device)
    kal_cfg = calibrate_coherence_kalman_params(gd["history"][tr_g], gd["obs_dt"][tr_g], gd["fut_s"][tr_g], gd["truth"][tr_g], None)
    obs_all = compute_pose_trust_observables(hist_np, data["pose_vec_world"].numpy(), data["m_pose"].numpy(), data["boxes_2d"][:, :, 3])

    err_s = {nm: np.zeros((len(seeds), n_te, 6), dtype=np.float64) for nm in RULE_NAMES}
    sp_s = {nm: np.zeros((len(seeds), n_te), dtype=np.float64) for nm in RULE_NAMES}
    locs_tr = sorted(set(data["location"][tr_ids].tolist()))
    for si, sd in enumerate(seeds):
        mf = fit_ekr6_arm_fold(sd, True, True, kal_cfg, data["location"], gd, sc, None, tr_ids, 96, epochs, 1.8e-3, device)
        oof_np, oof_po = np.zeros((len(tr_ids), tf, 2)), np.zeros((len(tr_ids), tf, 2))
        for lv in locs_tr:
            vml = data["location"][tr_ids] == lv
            itr, iva = tr_ids[~vml], tr_ids[vml]
            if len(itr) == 0:
                continue
            mi = fit_ekr6_arm_fold(sd + 29, True, True, kal_cfg, data["location"], gd, sc, None, itr, 96, max(14, epochs // 2), 1.8e-3, device)
            iva_g = torch.from_numpy(iva).to(device)
            with torch.inference_mode():
                oof_po[vml] = _fwd_ekr6(mi, gd, sc, None, iva_g)["paths"][:, 0].cpu().numpy()
                oof_np[vml] = _fwd_ekr_nopose(mi, gd, sc, None, iva_g)["paths"][:, 0].cpu().numpy()
        rcfg = fit_source_pose_trust_rules(cv_all[tr_ids], oof_np, oof_po, truth_np[tr_ids], _sub_obs(obs_all, tr_ids), data["location"][tr_ids])
        with torch.inference_mode():
            p_po = _fwd_ekr6(mf, gd, sc, None, te_g)["paths"][:, 0].cpu().numpy()
            p_np = _fwd_ekr_nopose(mf, gd, sc, None, te_g)["paths"][:, 0].cpu().numpy()
        obs_te = _sub_obs(obs_all, te_ids)
        p_do, _ = apply_disp_only_pose_trust(p_np, p_po, obs_te, rcfg["disp_only_pose"])
        p_ft, _ = apply_foot_turn_pose_trust(p_np, p_po, obs_te, rcfg["foot_turn_pose"])
        preds = {"SamePred_NoPose": p_np, "SamePred_AlwaysPose": p_po, "SamePred_DispOnly_PoseTrust": p_do, "SamePred_FootTurn_PoseTrust": p_ft, "BlendCV_DispOnly": apply_cv_blend_disp(cv_all[te_ids], p_do, obs_te, rcfg["cv_blend_disp"]), "BlendCV_FootTurn": apply_cv_blend_foot_turn(cv_all[te_ids], p_ft, obs_te, rcfg["cv_blend_foot_turn"])}
        for nm, pr in preds.items():
            err_s[nm][si] = horizon_and_post_onset_errors(pr, truth_np[te_ids], on_np[te_ids], dt=0.4)
            sp_s[nm][si] = np.linalg.norm(pr, axis=-1).mean(axis=-1)

    em, spm = {k: v.mean(0) for k, v in err_s.items()}, {k: v.mean(0) for k, v in sp_s.items()}
    sc_te, act_te = data["scene"][te_ids], data["actors"][te_ids]
    disp_te = np.linalg.norm(hist_np[te_ids, 1] - hist_np[te_ids, 0], axis=-1)
    gt_d = np.linalg.norm(truth_np[te_ids], axis=-1).max(axis=-1)
    turn_te = (ya_np[te_ids, 2] & va_np[te_ids, 2]) | (ya_np[te_ids, 3] & va_np[te_ids, 3])
    strata = {"all_blind_windows": np.ones(n_te, bool), "blind_turn_active_maneuvers": turn_te, "blind_deocc_lowdisp_lt0p5m": data["e_true"][te_ids] & (disp_te < 0.50), "blind_true_standing_gt_lt0p25m": gt_d < 0.25}
    scenes = sorted(set(sc_te.tolist()))
    k6 = ("ade1_full_m", "fde1_full_m", "ade_early1s_m", "fde_1s_m", "post_onset_0p5s_err_m", "post_onset_1p0s_err_m")
    _eq = lambda a, m: {k: float(np.mean([a[m & (sc_te == s)].mean(0) for s in scenes if np.any(m & (sc_te == s))], 0)[j]) for j, k in enumerate(k6)}
    _pl = lambda a, m: {k: float(a[m].mean(0)[j]) for j, k in enumerate(k6)}
    _pr = lambda d2, m: {"n": int(m.sum())} if int(m.sum()) < 4 else {"scene_equal": _loc_bootstrap_ci(d2[m], sc_te[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], act_te[m])}
    out_s = {}
    for snm, msk in strata.items():
        if msk.any():
            out_s[snm] = {"n_windows": int(msk.sum()), "mean_pred_disp_m_pooled": {nm: float(spm[nm][msk].mean()) for nm in RULE_NAMES}, "models_scene_equal": {"Last2_CV": _eq(err_cv, msk), **{nm: _eq(em[nm], msk) for nm in RULE_NAMES}}, "models_pooled_window_weighted": {"Last2_CV": _pl(err_cv, msk), **{nm: _pl(em[nm], msk) for nm in RULE_NAMES}}, "paired_ci": {"foot_turn_minus_disp_only_slot0": _pr(em["SamePred_FootTurn_PoseTrust"][:, :2] - em["SamePred_DispOnly_PoseTrust"][:, :2], msk), "foot_turn_minus_always_pose_slot0": _pr(em["SamePred_FootTurn_PoseTrust"][:, :2] - em["SamePred_AlwaysPose"][:, :2], msk), "foot_turn_minus_nopose_slot0": _pr(em["SamePred_FootTurn_PoseTrust"][:, :2] - em["SamePred_NoPose"][:, :2], msk), "blend_foot_turn_minus_CV": _pr(em["BlendCV_FootTurn"][:, :2] - err_cv[:, :2], msk)}}
    return {"n_blind_windows": n_te, "strata": out_s}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta-dir", type=Path, required=True)
    ap.add_argument("--pose-npz", type=Path, required=True)
    ap.add_argument("--joint-zip", type=Path, required=True)
    ap.add_argument("--causal-map-bin", type=Path, required=True)
    ap.add_argument("--video-cache-dir", type=Path, default=Path("/tmp/w37_vids"))
    ap.add_argument("--explicit-audit-json", type=Path, default=Path("data/annotations/pinns_explicit_241_visual_audit.json"))
    ap.add_argument("--wave24-labels-json", type=Path, default=Path("data/annotations/pinns_blind_raw_video_emergence_labels.json"))
    ap.add_argument("--repo-root", type=Path, default=Path("."))
    ap.add_argument("--seeds", type=str, default="42,1024,2025,3407,4096")
    ap.add_argument("--shard-out", type=Path, default=None)
    ap.add_argument("--merge-shards", type=Path, nargs="*", default=None)
    ap.add_argument("--zip-path", type=Path, default=Path("wave37_pose_trust_same_predictor.zip"))
    ap.add_argument("--epochs", type=int, default=34)
    ap.add_argument("--jrdb-epochs", type=int, default=28)
    args = ap.parse_args()

    t0 = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    b = _load_pinns_bundle(args, dev)
    b["gd"]["bbox_h"] = b["bbox"][:, :, 3].to(dev)
    b["gd"]["ank_conf"] = (0.5 * (b["kpts"][:, :, 15, 2] + b["kpts"][:, :, 16, 2])).clamp(0.0, 1.0).to(dev)
    if args.merge_shards:
        shards = [np.load(p, allow_pickle=False) for p in args.merge_shards]
        merged = {k: np.concatenate([s[k] for s in shards], axis=0) for k in shards[0].files}
        assert merged[f"err__{RULE_NAMES[0]}"].shape[0] == len(SEEDS)
        pinns_res = summarize_pinns_pose_trust(b, merged)
        j_data, _ = load_jrdb_train10_and_blind3(args.repo_root)
        jrdb_res = evaluate_jrdb_blind_pose_trust(j_data, args.jrdb_epochs, dev, SEEDS)
        summary = {
            "wave": "wave37_pose_trust_same_predictor_5seed",
            "pinns_4site_loso_same_predictor": pinns_res,
            "jrdb_untouched_blind_same_predictor": jrdb_res,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        raw_b = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
        sha_b = (json.dumps({"summary.json": hashlib.sha256(raw_b).hexdigest()}, indent=2) + "\n").encode("utf-8")
        args.zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("summary.json", raw_b)
            zf.writestr("sha256.json", sha_b)
        print(f"Saved {args.zip_path} ({args.zip_path.stat().st_size} bytes)", flush=True)
    else:
        s_list = [int(x) for x in args.seeds.split(",") if x.strip()]
        es = run_pinns_pose_trust_shard(b, s_list, args.epochs, dev)
        assert args.shard_out is not None
        np.savez_compressed(args.shard_out, **es)
        print(f"Saved shard {args.shard_out} for seeds={s_list}", flush=True)


if __name__ == "__main__":
    main()
