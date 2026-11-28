"""Wave 31: Exact O(2)-Invariant CPA-Tube Conflict Gating (CPAR6) vs Radial-Only PCR6 on PINNS Emergence (5 Seeds)."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np
import torch

from scripts.benchmark_heldout_sites import load_site_windows
from scripts.ppt_mainline_o2_models import build_ground_pose_o2_inputs, fit_pinns_ground_homography
from scripts.run_ppt_mainline_o2_m0_m3_and_fixed_conformal import load_ppt_cohort_with_causal_maps
from scripts.run_wave18_conflict_gated_interaction_5seed import safe_site_clip_ci
from scripts.run_wave23_pinns_video_audit_and_6slot_ranker import (
    _fit_cond_precursor_head,
    blind_pinns_homography_and_raw_video_audit,
)
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave29_pinns_pcr6_emergence import SEEDS, _fwd_pcr6
from src.models.apa_precursor_leadtime import build_delayed_onset_start_stop_candidates
from src.models.cond_precursor_ranker import build_conditioned_precursor_features, select_medoid_expected_ade
from src.models.cpa_tube_pcr6 import O2CPATubePassivityRay6SlotNet
from src.models.emergence_kalman_residual_6slot import (
    apply_ekr6_regime_selector,
    compute_split_anatomical_covisibility,
    ekr6_decoupled_slot0_and_maneuver_loss,
)
from src.models.emergence_maneuver_6slot import (
    compute_action_labels_with_onset,
    fit_strict_source_platt_and_slot_selector,
    horizon_and_post_onset_errors,
)
from src.models.passivity_ray_pcr6 import O2PassivityRay6SlotNet, fit_site_balanced_pcr6_oof_selector
from src.models.ray_kalman_and_cusum import compute_homography_jacobian_world


def fit_cpa_or_radial_fold(
    cls_net: type[O2PassivityRay6SlotNet],
    seed: int,
    use_pose: bool,
    use_nbr: bool,
    use_ray: bool,
    grp_arr: np.ndarray,
    gd: dict[str, torch.Tensor],
    split_covis: dict[str, torch.Tensor] | None,
    jac_t: torch.Tensor | None,
    tr_ids: np.ndarray,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> O2PassivityRay6SlotNet:
    torch.manual_seed(seed + (163 if use_pose else 0) + (317 if use_nbr else 0) + (23 if use_ray else 0))
    model = cls_net(use_pose=use_pose, use_interaction=use_nbr, use_ray_aniso_gain=use_ray).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    g_tr = grp_arr[tr_ids]
    u_g = sorted(set(g_tr.tolist()))
    w_np = np.zeros(len(tr_ids), dtype=np.float64)
    for g in u_g:
        m = g_tr == g
        w_np[m] = len(tr_ids) / (len(u_g) * max(int(m.sum()), 1))
    w_all = torch.zeros(gd["history"].size(0), dtype=torch.float64, device=device)
    w_all[torch.from_numpy(tr_ids).to(device)] = torch.from_numpy(w_np).to(device)
    tr_t = torch.from_numpy(tr_ids).to(device)
    ya_tr, va_tr = gd["y_act"][tr_t], gd["valid_act"][tr_t]
    pw = ((va_tr.float().sum(0) - ya_tr.float().sum(0)) / ya_tr.float().sum(0).clamp_min(1.0)).clamp(1.0, 14.0)
    rng = np.random.default_rng(seed + 109)
    for _ in range(epochs):
        perm = rng.permutation(tr_ids)
        for s in range(0, len(perm), batch_size):
            b_t = torch.from_numpy(perm[s : s + batch_size]).to(device)
            out = _fwd_pcr6(model, gd, split_covis, jac_t, b_t)
            loss = ekr6_decoupled_slot0_and_maneuver_loss(out, gd["truth"][b_t], gd["history"][b_t], w_all[b_t], gd["y_act"][b_t], gd["valid_act"][b_t], pw)
            if loss is not None:
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sch.step()
    model.eval()
    return model


def eval_cpar6_vs_pcr6_pinns_5seed(
    grp_arr: np.ndarray,
    unit_arr: np.ndarray,
    gd: dict[str, torch.Tensor],
    kpts_t: torch.Tensor,
    bbox_t: torch.Tensor,
    h_mats_t: torch.Tensor,
    y_sums_t: torch.Tensor,
    jac_t: torch.Tensor,
    hist_np: np.ndarray,
    truth_np: np.ndarray,
    ya_np: np.ndarray,
    va_np: np.ndarray,
    onset_np: np.ndarray,
    strata: dict[str, np.ndarray],
    device: torch.device,
    seeds: tuple[int, ...] = SEEDS,
    epochs: int = 34,
    batch_size: int = 128,
    lr: float = 1.8e-3,
) -> dict:
    dt = 0.1
    n, tf = len(hist_np), truth_np.shape[1]
    fut_s_np = gd["fut_s"].detach().cpu().numpy()
    cor_xy = gd["pose_vec_world"][:, -1, 0].detach().cpu().numpy()
    path_len_all = np.linalg.norm(np.diff(hist_np, axis=1), axis=-1).sum(axis=1)
    v_last = (hist_np[:, -1] - hist_np[:, -2]) / dt
    cv_world = hist_np[:, -1:, :] + v_last[:, None, :] * fut_s_np[:, :, None]
    err_cv = horizon_and_post_onset_errors(cv_world, truth_np, onset_np, dt=dt)

    gd["y_act"] = torch.from_numpy(ya_np).to(device)
    gd["valid_act"] = torch.from_numpy(va_np).to(device)
    jac_g = jac_t.to(device)
    with torch.inference_mode():
        split_covis = compute_split_anatomical_covisibility(
            kpts_t.to(device), bbox_t.to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"]
        )
        feat20 = build_conditioned_precursor_features(
            gd["history"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"],
            gd["quality"], gd["m_pose"], gd["edges"], gd["is_car"], gd["nbr_mask"], gd["obs_dt"],
        )
        # Deterministic 20px Gaussian keypoint jitter stress-test inputs
        g_jit = torch.Generator().manual_seed(20261129)
        kp_jit = kpts_t.clone()
        kp_jit[:, :, :, :2] = kp_jit[:, :, :, :2] + torch.randn(kp_jit[:, :, :, :2].shape, generator=g_jit) * 20.0
        gp_jit = build_ground_pose_o2_inputs(gd["history"].cpu(), kp_jit, bbox_t, h_mats_t, y_sums_t)
        gd_jit = {**gd, "bio_even": gp_jit["bio_even"].to(device), "pose_vec_world": gp_jit["pose_vec_world"].to(device), "signed_knee": gp_jit["signed_knee"].to(device)}
        sc_jit = compute_split_anatomical_covisibility(kp_jit.to(device), bbox_t.to(device), gd_jit["bio_even"], gd_jit["pose_vec_world"], gd_jit["signed_knee"], gd_jit["quality"])

    arms = (
        ("PCR6_M2b_Radial", O2PassivityRay6SlotNet, False, True, True),
        ("PCR6_Full_Radial", O2PassivityRay6SlotNet, True, True, True),
        ("CPAR6_M0_nopose_nonbr", O2CPATubePassivityRay6SlotNet, False, False, True),
        ("CPAR6_M1_splitpose_nonbr", O2CPATubePassivityRay6SlotNet, True, False, True),
        ("CPAR6_M2b_nopose_cpa", O2CPATubePassivityRay6SlotNet, False, True, True),
        ("CPAR6_NoRayGain_Full", O2CPATubePassivityRay6SlotNet, True, True, False),
        ("CPAR6_Full_Slot0", O2CPATubePassivityRay6SlotNet, True, True, True),
    )
    all_names = [a[0] for a in arms] + ["CPAR6_Full_OOFRegime", "CPAR6_Full_Slot0_Jitter20px"]
    err_s = {nm: np.zeros((len(seeds), n, 6), dtype=np.float64) for nm in all_names}
    groups = sorted(set(grp_arr.tolist()))
    ep_oof = max(16, epochs // 2)
    t_start = time.perf_counter()
    for si, seed in enumerate(seeds):
        for held in groups:
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_g, tr_g = torch.from_numpy(te).to(device), torch.from_numpy(tr).to(device)
            kin_tr_path, kin_te_path = cv_world[tr], cv_world[te]
            for arm_nm, cls_n, u_pose, u_nbr, u_ray in arms:
                m_f = fit_cpa_or_radial_fold(cls_n, seed, u_pose, u_nbr, u_ray, grp_arr, gd, split_covis, jac_g, tr, batch_size, epochs, lr, device)
                with torch.inference_mode():
                    ot = _fwd_pcr6(m_f, gd, split_covis, jac_g, te_g)
                    pwt, lgt = ot["paths"].cpu().numpy(), ot["logits"].cpu().numpy()
                err_s[arm_nm][si, te] = horizon_and_post_onset_errors(pwt[:, 0], truth_np[te], onset_np[te], dt=dt)

                if arm_nm == "CPAR6_Full_Slot0":
                    with torch.inference_mode():
                        oj = _fwd_pcr6(m_f, gd_jit, sc_jit, jac_g, te_g)
                    err_s["CPAR6_Full_Slot0_Jitter20px"][si, te] = horizon_and_post_onset_errors(oj["paths"][:, 0].cpu().numpy(), truth_np[te], onset_np[te], dt=dt)

                    src_gs = sorted(set(grp_arr[tr].tolist()))
                    oof_ml = np.zeros((len(tr), 6), dtype=np.float64)
                    oof_cal = np.zeros((len(tr), 5), dtype=np.float64)
                    oof_pk = np.zeros((len(tr), 6, tf, 2), dtype=np.float64)
                    for g_val in src_gs:
                        vm_l = grp_arr[tr] == g_val
                        in_tr, in_va = tr[~vm_l], tr[vm_l]
                        m_in = fit_cpa_or_radial_fold(O2CPATubePassivityRay6SlotNet, seed + 19, True, True, True, grp_arr, gd, split_covis, jac_g, in_tr, batch_size, ep_oof, lr, device)
                        with torch.inference_mode():
                            oo = _fwd_pcr6(m_in, gd, split_covis, jac_g, torch.from_numpy(in_va).to(device))
                            otr = _fwd_pcr6(m_in, gd, split_covis, jac_g, torch.from_numpy(in_tr).to(device))
                            oof_ml[vm_l], oof_pk[vm_l] = oo["logits"].cpu().numpy(), oo["paths"].cpu().numpy()
                        ch_in = _fit_cond_precursor_head(seed + 19, feat20, otr["act_logits"].detach(), gd["y_act"][in_tr], gd["valid_act"][in_tr], in_tr, device)
                        with torch.inference_mode():
                            oof_cal[vm_l] = ch_in(feat20[torch.from_numpy(in_va).to(device)], oo["act_logits"]).cpu().numpy()

                    med_st = float(np.median(onset_np[tr][ya_np[tr, 0], 0]) * dt) if ya_np[tr, 0].any() else 0.7
                    st_o, sp_o = build_delayed_onset_start_stop_candidates(hist_np[tr], cor_xy[tr], np.full(len(tr), med_st), fut_s_np[tr], dt_obs=dt)
                    oof_pk_a = oof_pk.copy(); oof_pk_a[:, 1], oof_pk_a[:, 2] = st_o, sp_o
                    cal_c = fit_strict_source_platt_and_slot_selector(oof_ml, oof_cal, oof_pk_a, truth_np[tr], ya_np[tr], va_np[tr])
                    pc_oof = 1.0 / (1.0 + np.exp(-np.clip(oof_cal * np.asarray(cal_c["a_pl"])[None] + np.asarray(cal_c["b_pl"])[None], -30.0, 30.0)))
                    ix_mo = select_medoid_expected_ade(oof_pk_a, oof_ml, pc_oof, va_np[tr], beta=max(float(cal_c["beta"]), 0.15))
                    rcfg_sel = fit_site_balanced_pcr6_oof_selector(kin_tr_path, oof_pk[:, 0], oof_pk_a[np.arange(len(tr)), ix_mo], truth_np[tr], path_len_all[tr], grp_arr[tr])

                    with torch.inference_mode():
                        otr_f = _fwd_pcr6(m_f, gd, split_covis, jac_g, tr_g)
                    ch_f = _fit_cond_precursor_head(seed, feat20, otr_f["act_logits"].detach(), gd["y_act"][tr], gd["valid_act"][tr], tr, device)
                    with torch.inference_mode():
                        cal_te = ch_f(feat20[te_g], ot["act_logits"]).cpu().numpy()
                    st_t, sp_t = build_delayed_onset_start_stop_candidates(hist_np[te], cor_xy[te], np.full(len(te), med_st), fut_s_np[te], dt_obs=dt)
                    pwt_a = pwt.copy(); pwt_a[:, 1], pwt_a[:, 2] = st_t, sp_t
                    pc_te = 1.0 / (1.0 + np.exp(-np.clip(cal_te * np.asarray(cal_c["a_pl"])[None] + np.asarray(cal_c["b_pl"])[None], -30.0, 30.0)))
                    ix_mt = select_medoid_expected_ade(pwt_a, lgt, pc_te, va_np[te], beta=max(float(cal_c["beta"]), 0.15))
                    p_reg = apply_ekr6_regime_selector(kin_te_path, pwt[:, 0], pwt_a[np.arange(len(te)), ix_mt], path_len_all[te], rcfg_sel)
                    err_s["CPAR6_Full_OOFRegime"][si, te] = horizon_and_post_onset_errors(p_reg, truth_np[te], onset_np[te], dt=dt)
            print(f"[Wave 31] Finished seed={seed} ({si+1}/{len(seeds)}) site={held} elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    em = {nm: err_s[nm].mean(axis=0) for nm in all_names}
    keys6 = ("ade1_full_m", "fde1_full_m", "ade1_trig_0p5s_m", "ade1_trig_1p0s_m", "ade1_post_onset_0p5s_m", "ade1_post_onset_1p0s_m")

    def _agg_eq(arr6: np.ndarray, m: np.ndarray) -> dict[str, float]:
        gs = [arr6[m & (grp_arr == g)].mean(axis=0) for g in groups if np.any(m & (grp_arr == g))]
        v = np.mean(gs, axis=0)
        return {k: float(v[j]) for j, k in enumerate(keys6)}

    def _agg_pool(arr6: np.ndarray, m: np.ndarray) -> dict[str, float]:
        v = arr6[m].mean(axis=0)
        return {k: float(v[j]) for j, k in enumerate(keys6)}

    def _pair_both(d2: np.ndarray, m: np.ndarray) -> dict:
        if int(m.sum()) < 4:
            return {"n": int(m.sum())}
        return {"group_equal": safe_site_clip_ci(d2[m], grp_arr[m], unit_arr[m]), "pooled_window_weighted": _pooled_clip_bootstrap_ci(d2[m], unit_arr[m])}

    strata_out = {}
    for s_nm, msk in strata.items():
        cnt = int(msk.sum())
        if cnt == 0:
            continue
        per_grp = {}
        for g in groups:
            gm = msk & (grp_arr == g)
            if gm.any():
                per_grp[str(g)] = {"n_windows": int(gm.sum()), "n_units": len(set(unit_arr[gm].tolist())), "models": {"Last2_CV": _agg_pool(err_cv, gm), **{nm: _agg_pool(em[nm], gm) for nm in all_names}}}
        strata_out[s_nm] = {
            "n_windows": cnt,
            "n_units": len(set(unit_arr[msk].tolist())),
            "n_groups": len(set(grp_arr[msk].tolist())),
            "models_group_equal": {"Last2_CV": _agg_eq(err_cv, msk), **{nm: _agg_eq(em[nm], msk) for nm in all_names}},
            "models_pooled_window_weighted": {"Last2_CV": _agg_pool(err_cv, msk), **{nm: _agg_pool(em[nm], msk) for nm in all_names}},
            "per_group_breakdown": per_grp,
            "paired_ci": {
                "cpa_vs_radial_m2b": _pair_both(em["CPAR6_M2b_nopose_cpa"][:, :2] - em["PCR6_M2b_Radial"][:, :2], msk),
                "cpa_vs_radial_full_slot0": _pair_both(em["CPAR6_Full_Slot0"][:, :2] - em["PCR6_Full_Radial"][:, :2], msk),
                "cpar6_full_slot0_minus_CV": _pair_both(em["CPAR6_Full_Slot0"][:, :2] - err_cv[:, :2], msk),
                "cpar6_oof_regime_minus_CV": _pair_both(em["CPAR6_Full_OOFRegime"][:, :2] - err_cv[:, :2], msk),
                "cpar6_m2b_minus_CV": _pair_both(em["CPAR6_M2b_nopose_cpa"][:, :2] - err_cv[:, :2], msk),
                "cpar6_ray_gain_minus_noray": _pair_both(em["CPAR6_Full_Slot0"][:, :2] - em["CPAR6_NoRayGain_Full"][:, :2], msk),
                "cpar6_pose_with_cpa": _pair_both(em["CPAR6_Full_Slot0"][:, :2] - em["CPAR6_M2b_nopose_cpa"][:, :2], msk),
                "cpar6_jitter20px_minus_CV": _pair_both(em["CPAR6_Full_Slot0_Jitter20px"][:, :2] - err_cv[:, :2], msk),
            },
        }
    return {"n_windows": n, "strata": strata_out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--meta-dir", type=Path, required=True)
    ap.add_argument("--pose-npz", type=Path, required=True)
    ap.add_argument("--joint-zip", type=Path, required=True)
    ap.add_argument("--causal-map-bin", type=Path, required=True)
    ap.add_argument("--video-cache-dir", type=Path, default=Path("/tmp/w31_vids"))
    ap.add_argument("--explicit-audit-json", type=Path, default=Path("data/annotations/pinns_explicit_241_visual_audit.json"))
    ap.add_argument("--wave24-labels-json", type=Path, default=Path("data/annotations/pinns_blind_raw_video_emergence_labels.json"))
    ap.add_argument("--zip-path", type=Path, default=Path("wave31_pinns_cpa_tube_pcr6.zip"))
    ap.add_argument("--epochs", type=int, default=34)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        torch.set_num_threads(4)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dp = load_ppt_cohort_with_causal_maps(args.meta_dir, args.pose_npz, args.joint_zip, args.causal_map_bin)
    groups_raw, _, _ = load_site_windows(args.meta_dir)
    rows = [r for s in sorted(groups_raw) for r in groups_raw[s]]
    keys = [(str(r.clip), int(r.person_id), int(r.t0)) for r in rows]
    n = len(rows)
    with np.load(args.pose_npz, allow_pickle=False) as pz:
        ord_map = {k: i for i, k in enumerate(zip(pz["clip"].tolist(), pz["person_id"].tolist(), pz["t0"].tolist()))}
        ids = [ord_map[k] for k in keys]
        kpts_t, bbox_t = torch.from_numpy(pz["hist_kpts"][ids].astype(np.float32)), torch.from_numpy(pz["hist_bbox"][ids].astype(np.float32))
    h_mats, y_sums = np.zeros((n, 3, 3), dtype=np.float64), np.zeros(n, dtype=np.float64)
    for c in sorted({r.clip for r in rows}):
        hm, ys = fit_pinns_ground_homography(json.loads((args.meta_dir / "videos" / c.rsplit("_", 1)[0] / "calib.json").read_text()))
        for i in [idx for idx, r in enumerate(rows) if r.clip == c]:
            h_mats[i], y_sums[i] = hm, ys
    h_mats_t, y_sums_t = torch.from_numpy(h_mats), torch.from_numpy(y_sums)
    jac_t = compute_homography_jacobian_world(bbox_t, h_mats_t, y_sums_t)
    hist_np, truth_np = dp["history"].numpy(), dp["truth"].numpy()
    hm5, fm30 = np.ones(5, dtype=np.float32), np.ones(30, dtype=np.float32)
    ya_p, va_p, on_p = np.zeros((n, 5), dtype=bool), np.zeros((n, 5), dtype=bool), np.full((n, 5), -1, dtype=np.int64)
    for i in range(n):
        ya_p[i], va_p[i], on_p[i] = compute_action_labels_with_onset(hist_np[i] - hist_np[i, -1:], hm5, truth_np[i] - hist_np[i, -1:], fm30, dt=0.1)
    exp_labels = json.loads(args.explicit_audit_json.read_text(encoding="utf-8"))["labels"]
    with tempfile.TemporaryDirectory() as td:
        exp_flat = Path(td) / "exp_flat.json"; exp_flat.write_text(json.dumps(exp_labels), encoding="utf-8")
        cen_w24 = blind_pinns_homography_and_raw_video_audit(args.meta_dir, args.pose_npz, dp, args.video_cache_dir, None, args.wave24_labels_json)
        cen_exp = blind_pinns_homography_and_raw_video_audit(args.meta_dir, args.pose_npz, dp, args.video_cache_dir, None, exp_flat)
    act_m = (ya_p[:, :4] & va_p[:, :4]).any(axis=1)
    turn_m = (ya_p[:, 2] & va_p[:, 2]) | (ya_p[:, 3] & va_p[:, 3])
    e_exp, e_w24, fs323 = cen_exp["e_phys_all"], cen_w24["e_phys_all"], dp["strata"]["first_short_323"]
    strata = {"all_1482": np.ones(n, dtype=bool), "explicit_phys_emergence_118": e_exp, "explicit_matched_visible_ctrl_118": cen_exp["matched_visible_ctrl"], "core_explicit_short_phys_lt0p5m": fs323 & e_exp, "core_wave24_short_phys_86": fs323 & e_w24, "explicit_phys_emergence_active_maneuvers": e_exp & act_m, "explicit_phys_emergence_turn_only": e_exp & turn_m, "first_short_323": fs323}
    gd_p = {k: dp[k].to(dev) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd_p["obs_dt"] = torch.full((n, 4), 0.1, dtype=torch.float64, device=dev)
    gd_p["fut_s"] = torch.arange(1, 31, dtype=torch.float64, device=dev)[None].expand(n, -1) * 0.1
    res_p = eval_cpar6_vs_pcr6_pinns_5seed(dp["site"], dp["clip"], gd_p, kpts_t, bbox_t, h_mats_t, y_sums_t, jac_t, hist_np, truth_np, ya_p, va_p, on_p, strata, dev, SEEDS, args.epochs)
    summary = {"wave": "wave31_pinns_cpa_tube_pcr6_5seed", "pinns_4site_loso": res_p}
    raw_b = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    sha_b = (json.dumps({"summary.json": hashlib.sha256(raw_b).hexdigest()}, indent=2) + "\n").encode("utf-8")
    args.zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary.json", raw_b); zf.writestr("sha256.json", sha_b)
    print(f"Saved {args.zip_path} ({args.zip_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
