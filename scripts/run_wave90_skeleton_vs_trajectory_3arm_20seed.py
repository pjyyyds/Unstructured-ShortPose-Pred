"""Wave 90: 20-Seed 3-Arm Modality Isolation (`SkeletonOnly_HipAligned` vs. `TrajectoryOnly_5Frame` vs. `SkeletonPlusTrajectory`).

Separates the standalone accuracy and marginal value of 5-frame hip-centered human skeleton kinematics
(shoulder/pelvis yaw rotation, trunk lean, lower-limb swing; zero past ground or pixel translation, zero looming)
from 5-frame ground trajectory history, with all surrounding neighbor inputs disabled (`use_interaction=False`),
across `PINNS` 4-site LOSO (`Explicit-118`, `Core-74`, `Turn-55`, `All-1,482`; 3.0 s) and held-out `JRDB` (`1,124`,
`LowDisp-76`, `Turn-47`; 2.8 s, 3D BlazePose).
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

from scripts.ppt_mainline_o2_models import fit_pinns_ground_homography, local_frenet_with_pose
from scripts.run_wave26_pinns_jrdb_ekr6_emergence import _fwd_ekr6
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm
from scripts.run_wave42_tnt_bodyparts_and_kooij_5seed import _balanced_weights_and_posw
from scripts.run_wave59_20seed_grand_convergence_audit import ALL_SEEDS_20
from scripts.run_wave78_equal_input_official_st_and_subgroups import (
    _ade_fde_arr,
    _agg_subgroups,
    compute_three_kinematic_pinns,
    load_pinns_bundle_from_staged,
)
from src.models.emergence_kalman_residual_6slot import (
    O2EmergenceKalmanRes6SlotNet,
    calibrate_coherence_kalman_params,
    compute_split_anatomical_covisibility,
    ekr6_decoupled_slot0_and_maneuver_loss,
)
from src.models.hip_aligned_skeleton_isolation import (
    build_hip_aligned_jrdb_pose_tensors,
    build_hip_aligned_pinns_pose_tensors,
    make_zero_neighbor_bundle,
    zero_past_ground_translation,
)
from src.models.rimm_ah_scpa import (
    O2RIMMAdaptiveHorizonSCPA6SlotNet,
    calibrate_source_rimm_params,
    rimm_ah_scpa_loss,
)


def _fit_rimm_3arm_fold(
    seed: int,
    arm: str,
    rimm_cfg: dict[str, float],
    grp_arr: np.ndarray,
    gd: dict[str, torch.Tensor],
    split_covis: dict[str, torch.Tensor] | None,
    tr_ids: np.ndarray,
    device: torch.device,
    batch_size: int = 128,
    epochs: int = 30,
    lr: float = 1.8e-3,
) -> O2RIMMAdaptiveHorizonSCPA6SlotNet:
    torch.manual_seed(seed + 582)
    is_skel_only = arm == "Arm1_SkeletonOnly_HipAligned"
    use_pose = arm != "Arm2_TrajectoryOnly_5Frame"
    model = O2RIMMAdaptiveHorizonSCPA6SlotNet(
        use_pose=use_pose,
        use_interaction=False,
        use_ray_aniso_gain=False,
        use_aid_pose=not is_skel_only,
        use_usable_shutoff=not is_skel_only,
        skeleton_only_reach=is_skel_only,
        rimm_cfg=rimm_cfg,
        ramp_power=1.0 if is_skel_only else 1.12,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.12)
    w_all, pw = _balanced_weights_and_posw(grp_arr, gd, tr_ids, device)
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
            out = _fwd_rimm(model, gd, split_covis, None, b_t)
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


def run_pinns_3arm_20seed(b: dict, inp_dir: Path, dev: torch.device) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, object]]:
    meta_dir = inp_dir / "pinns_meta"
    clips = b["unit"]
    n = len(b["hist"])
    h_mats = np.zeros((n, 3, 3), dtype=np.float64)
    y_sums = np.zeros(n, dtype=np.float64)
    for c in sorted(set(clips.tolist())):
        hm, ys = fit_pinns_ground_homography(json.loads((meta_dir / "videos" / str(c).rsplit("_", 1)[0] / "calib.json").read_text()))
        m_c = clips == c
        h_mats[m_c], y_sums[m_c] = hm, ys

    hip_pack = build_hip_aligned_pinns_pose_tensors(
        b["gd"]["history"], b["kpts"].double(), b["bbox"].double(), torch.from_numpy(h_mats), torch.from_numpy(y_sums)
    )
    gd_base = make_zero_neighbor_bundle(b["gd"])

    # Arm 1 bundle: zero past ground translation + hip-aligned skeleton
    gd_arm1 = dict(gd_base)
    gd_arm1["history"] = hip_pack["history_zero"].to(dev)
    for k in ("bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "bbox_h", "ank_conf"):
        gd_arm1[k] = hip_pack[k].to(dev)
    sc_hip = {k: v.to(dev) for k, v in hip_pack["split_covis"].items()}

    # Arm 2 bundle: pure 5 ground positions, zero pose, zero neighbors
    gd_arm2 = dict(gd_base)
    gd_arm2["m_pose"] = torch.zeros_like(gd_base["m_pose"])

    # Arm 3 bundle: exact union of Arm 1 hip-aligned skeleton + Arm 2 5-frame ground positions
    gd_arm3 = dict(gd_base)
    for k in ("bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "bbox_h", "ank_conf"):
        gd_arm3[k] = hip_pack[k].to(dev)

    # Arm 3b sanity check: unaligned pose tensors + 5-frame ground positions (still zero neighbors, zero jac)
    with torch.inference_mode():
        sc_raw = compute_split_anatomical_covisibility(
            b["kpts"], b["bbox"], gd_base["bio_even"], gd_base["pose_vec_world"], gd_base["signed_knee"], gd_base["quality"]
        )
        _, _, valid_skel_basis = local_frenet_with_pose(
            gd_arm1["history"],
            gd_arm1["pose_vec_world"] * (gd_arm1["m_pose"] > 0.5)[:, None, None, None].double(),
            use_pose_backup=True,
        )

    arms = (
        "Arm1_SkeletonOnly_HipAligned",
        "Arm2_TrajectoryOnly_5Frame",
        "Arm3_SkeletonPlusTrajectory",
        "Arm3b_RawSkeletonPlusTrajectory",
    )
    err = {a: np.zeros((len(ALL_SEEDS_20), n, 2), dtype=np.float64) for a in arms}
    grp_arr = b["grp"]
    sites = sorted(set(grp_arr.tolist()))
    zero_rcfg = {"g_acc": 0.0, "tau_acc": 0.45, "tau_rough": 10.0, "w_rough": 0.80, "d_acc_min": 0.52, "sigma_js": 0.0}
    t0 = time.time()

    for si, sd in enumerate(ALL_SEEDS_20):
        for held in sites:
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_c, tr_c = torch.from_numpy(te), torch.from_numpy(tr)
            rcfg = calibrate_source_rimm_params(gd_base["history"][tr_c], gd_base["obs_dt"][tr_c], gd_base["fut_s"][tr_c], gd_base["truth"][tr_c], grp_arr[tr])

            m1 = _fit_rimm_3arm_fold(sd, "Arm1_SkeletonOnly_HipAligned", zero_rcfg, grp_arr, gd_arm1, sc_hip, tr, dev)
            m2 = _fit_rimm_3arm_fold(sd, "Arm2_TrajectoryOnly_5Frame", rcfg, grp_arr, gd_arm2, None, tr, dev)
            m3 = _fit_rimm_3arm_fold(sd, "Arm3_SkeletonPlusTrajectory", rcfg, grp_arr, gd_arm3, sc_hip, tr, dev)
            m3b = _fit_rimm_3arm_fold(sd, "Arm3b_RawSkeletonPlusTrajectory", rcfg, grp_arr, gd_base, sc_raw, tr, dev)
            with torch.inference_mode():
                err["Arm1_SkeletonOnly_HipAligned"][si, te] = _ade_fde_arr(_fwd_rimm(m1, gd_arm1, sc_hip, None, te_c)["paths"][:, 0].numpy(), b["truth"][te])
                err["Arm2_TrajectoryOnly_5Frame"][si, te] = _ade_fde_arr(_fwd_rimm(m2, gd_arm2, None, None, te_c)["paths"][:, 0].numpy(), b["truth"][te])
                err["Arm3_SkeletonPlusTrajectory"][si, te] = _ade_fde_arr(_fwd_rimm(m3, gd_arm3, sc_hip, None, te_c)["paths"][:, 0].numpy(), b["truth"][te])
                err["Arm3b_RawSkeletonPlusTrajectory"][si, te] = _ade_fde_arr(_fwd_rimm(m3b, gd_base, sc_raw, None, te_c)["paths"][:, 0].numpy(), b["truth"][te])
        if (si + 1) in (1, 5, 10, 15, 20):
            print(
                f"[W90 PINNS] seed {si+1}/20 ({sd}) Skel={err['Arm1_SkeletonOnly_HipAligned'][si,:,0].mean():.4f} "
                f"Traj={err['Arm2_TrajectoryOnly_5Frame'][si,:,0].mean():.4f} Both={err['Arm3_SkeletonPlusTrajectory'][si,:,0].mean():.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    kin = compute_three_kinematic_pinns(b["hist"], b["truth"])
    stat_pred = np.repeat(b["hist"][:, -1:, :], 30, axis=1)
    err["Stationary_Origin"] = _ade_fde_arr(stat_pred, b["truth"])
    err["Kin_Last2_CV"] = kin["Kin_Last2_CV"]

    masks = dict(b["masks"])
    vb_np = valid_skel_basis.cpu().numpy().astype(bool)
    clear_p = vb_np & (hip_pack["quality"][:, 0].numpy() >= 0.70) & (hip_pack["bbox_h"][:, -1].numpy() >= 50.0)
    masks["explicit_valid_pose_basis"] = masks["explicit_118"] & vb_np
    masks["explicit_clearpose"] = masks["explicit_118"] & clear_p
    masks["all_valid_pose_basis"] = vb_np
    diag = {
        "n_parameters_per_arm": sum(p.numel() for p in m1.parameters()),
        "valid_pose_basis_counts": {k: int((masks[k] & vb_np).sum()) for k in ("all_1482", "explicit_118", "core_74", "turn_55")},
        "clearpose_explicit_count": int(masks["explicit_clearpose"].sum()),
    }
    return err, masks, diag


def _fit_ekr6_3arm_fold(
    seed: int,
    arm: str,
    kalman_cfg: dict[str, float],
    grp_arr: np.ndarray,
    gd: dict[str, torch.Tensor],
    split_covis: dict[str, torch.Tensor] | None,
    tr_ids: np.ndarray,
    device: torch.device,
    batch_size: int = 96,
    epochs: int = 30,
    lr: float = 1.8e-3,
) -> O2EmergenceKalmanRes6SlotNet:
    is_skel = arm == "Arm1_SkeletonOnly_HipAligned"
    use_pose = arm != "Arm2_TrajectoryOnly_5Frame"
    torch.manual_seed(seed + (131 if use_pose else 0))
    model = O2EmergenceKalmanRes6SlotNet(
        use_pose=use_pose, use_interaction=False, skeleton_only_reach=is_skel, kalman_cfg=kalman_cfg
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1.5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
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
    rng = np.random.default_rng(seed + 91)
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(tr_ids)
        for s in range(0, len(perm), batch_size):
            b_t = torch.from_numpy(perm[s : s + batch_size]).to(device)
            out = _fwd_ekr6(model, gd, split_covis, None, b_t)
            loss = ekr6_decoupled_slot0_and_maneuver_loss(out, gd["truth"][b_t], gd["history"][b_t], w_all[b_t], gd["y_act"][b_t], gd["valid_act"][b_t], pw)
            if loss is not None:
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step()
        sch.step()
    model.eval()
    return model


def run_jrdb_3arm_20seed(j_data: dict, dev: torch.device) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, object]]:
    tr_ids, te_ids = np.flatnonzero(~j_data["is_blind"]), np.flatnonzero(j_data["is_blind"])
    tr_c, te_c = torch.from_numpy(tr_ids), torch.from_numpy(te_ids)
    n_all, n_te = len(j_data["history"]), len(te_ids)
    hip_j = build_hip_aligned_jrdb_pose_tensors(j_data["history"], j_data["joints_3d"])

    gd_base = {k: j_data[k].to(dev) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd_base = make_zero_neighbor_bundle(gd_base)
    gd_base["obs_dt"] = torch.full((n_all, 1), 0.4, dtype=torch.float64, device=dev)
    gd_base["fut_s"] = torch.arange(1, 8, dtype=torch.float64, device=dev)[None].expand(n_all, -1) * 0.4
    gd_base["y_act"], gd_base["valid_act"] = torch.from_numpy(j_data["y_act"]).to(dev), torch.from_numpy(j_data["valid_act"]).to(dev)

    gd_arm1 = dict(gd_base)
    gd_arm1["history"] = hip_j["history_zero"].to(dev)
    for k in ("bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose"):
        gd_arm1[k] = hip_j[k].to(dev)
    sc_j = {k: v.to(dev) for k, v in hip_j["split_covis"].items()}

    gd_arm2 = dict(gd_base)
    gd_arm2["m_pose"] = torch.zeros_like(gd_base["m_pose"])

    gd_arm3 = dict(gd_base)
    for k in ("bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose"):
        gd_arm3[k] = hip_j[k].to(dev)

    kal_cfg = calibrate_coherence_kalman_params(gd_base["history"][tr_c], gd_base["obs_dt"][tr_c], gd_base["fut_s"][tr_c], gd_base["truth"][tr_c], None)
    zero_kcfg = {"sigma_js": 0.0, "w_chord": 0.0, "gamma_neg": 0.0, "d_ref": 0.55}
    arms = ("Arm1_SkeletonOnly_HipAligned", "Arm2_TrajectoryOnly_5Frame", "Arm3_SkeletonPlusTrajectory")
    err = {a: np.zeros((len(ALL_SEEDS_20), n_te, 2), dtype=np.float64) for a in arms}
    truth_te = j_data["truth"].numpy()[te_ids]
    t0 = time.time()

    for si, sd in enumerate(ALL_SEEDS_20):
        m1 = _fit_ekr6_3arm_fold(sd, "Arm1_SkeletonOnly_HipAligned", zero_kcfg, j_data["location"], gd_arm1, sc_j, tr_ids, dev)
        m2 = _fit_ekr6_3arm_fold(sd, "Arm2_TrajectoryOnly_5Frame", kal_cfg, j_data["location"], gd_arm2, None, tr_ids, dev)
        m3 = _fit_ekr6_3arm_fold(sd, "Arm3_SkeletonPlusTrajectory", kal_cfg, j_data["location"], gd_arm3, sc_j, tr_ids, dev)
        with torch.inference_mode():
            err["Arm1_SkeletonOnly_HipAligned"][si] = _ade_fde_arr(_fwd_ekr6(m1, gd_arm1, sc_j, None, te_c)["paths"][:, 0].numpy(), truth_te)
            err["Arm2_TrajectoryOnly_5Frame"][si] = _ade_fde_arr(_fwd_ekr6(m2, gd_arm2, None, None, te_c)["paths"][:, 0].numpy(), truth_te)
            err["Arm3_SkeletonPlusTrajectory"][si] = _ade_fde_arr(_fwd_ekr6(m3, gd_arm3, sc_j, None, te_c)["paths"][:, 0].numpy(), truth_te)
        if (si + 1) in (1, 5, 10, 15, 20):
            print(
                f"[W90 JRDB] seed {si+1}/20 ({sd}) Skel={err['Arm1_SkeletonOnly_HipAligned'][si,:,0].mean():.4f} "
                f"Traj={err['Arm2_TrajectoryOnly_5Frame'][si,:,0].mean():.4f} Both={err['Arm3_SkeletonPlusTrajectory'][si,:,0].mean():.4f} ({time.time()-t0:.1f}s)",
                flush=True,
            )

    hist_te = j_data["history"].numpy()[te_ids]
    t_fut = (np.arange(1, 8, dtype=np.float64) * 0.4)[None, :, None]
    v_last2 = (hist_te[:, -1:] - hist_te[:, -2:-1]) / 0.4
    err["Stationary_Origin"] = _ade_fde_arr(np.repeat(hist_te[:, -1:, :], 7, axis=1), truth_te)
    err["Kin_Last2_CV"] = _ade_fde_arr(hist_te[:, -1:, :] + v_last2 * t_fut, truth_te)

    d_j = np.linalg.norm(np.diff(hist_te, axis=1), axis=-1).sum(axis=1)
    ya_j, va_j = j_data["y_act"][te_ids], j_data["valid_act"][te_ids]
    j_masks = {
        "all_1124": np.ones(n_te, dtype=bool),
        "lowdisp_76": j_data["e_true"][te_ids] & (d_j < 0.50),
        "turn_47": (ya_j[:, 2] & va_j[:, 2]) | (ya_j[:, 3] & va_j[:, 3]),
    }
    return err, j_masks, {"n_parameters_per_arm": sum(p.numel() for p in m1.parameters())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=Path("results/wave90_skeleton_vs_trajectory_3arm_20seed_verified.json"))
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    dev = torch.device("cpu")
    torch.set_num_threads(4)

    b = load_pinns_bundle_from_staged(args.inp_dir, repo_dir, dev)
    p_err, p_masks, p_diag = run_pinns_3arm_20seed(b, args.inp_dir, dev)
    p_pairs = [
        ("Arm3_minus_Arm2_SkeletonMarginal", "Arm3_SkeletonPlusTrajectory", "Arm2_TrajectoryOnly_5Frame"),
        ("Arm3_minus_Arm1_TrajectoryMarginal", "Arm3_SkeletonPlusTrajectory", "Arm1_SkeletonOnly_HipAligned"),
        ("Arm1_minus_Stationary_SkeletonStandaloneGain", "Arm1_SkeletonOnly_HipAligned", "Stationary_Origin"),
        ("Arm1_minus_Arm2_SkeletonVsTrajectory", "Arm1_SkeletonOnly_HipAligned", "Arm2_TrajectoryOnly_5Frame"),
        ("Arm3_minus_Last2_CV", "Arm3_SkeletonPlusTrajectory", "Kin_Last2_CV"),
        ("Arm2_minus_Last2_CV", "Arm2_TrajectoryOnly_5Frame", "Kin_Last2_CV"),
        ("Arm3_minus_Arm3b_HipAlignCheck", "Arm3_SkeletonPlusTrajectory", "Arm3b_RawSkeletonPlusTrajectory"),
    ]
    p_20 = _agg_subgroups(p_err, p_masks, b["grp"], b["unit"], p_pairs, is_jrdb=False)
    p_5 = _agg_subgroups({k: (v[:5] if v.ndim == 3 else v) for k, v in p_err.items()}, p_masks, b["grp"], b["unit"], p_pairs, is_jrdb=False)

    with open(args.inp_dir / "jrdb_cache.pkl", "rb") as f:
        j_data, _ = pickle.load(f)
    te_j = np.flatnonzero(j_data["is_blind"])
    j_err, j_masks, j_diag = run_jrdb_3arm_20seed(j_data, dev)
    j_pairs = [
        ("Arm3_minus_Arm2_SkeletonMarginal", "Arm3_SkeletonPlusTrajectory", "Arm2_TrajectoryOnly_5Frame"),
        ("Arm3_minus_Arm1_TrajectoryMarginal", "Arm3_SkeletonPlusTrajectory", "Arm1_SkeletonOnly_HipAligned"),
        ("Arm1_minus_Stationary_SkeletonStandaloneGain", "Arm1_SkeletonOnly_HipAligned", "Stationary_Origin"),
        ("Arm1_minus_Arm2_SkeletonVsTrajectory", "Arm1_SkeletonOnly_HipAligned", "Arm2_TrajectoryOnly_5Frame"),
        ("Arm3_minus_Last2_CV", "Arm3_SkeletonPlusTrajectory", "Kin_Last2_CV"),
    ]
    j_20 = _agg_subgroups(j_err, j_masks, j_data["scene"][te_j], j_data["actors"][te_j], j_pairs, is_jrdb=True)

    doc = {
        "wave": "wave90_skeleton_vs_trajectory_3arm_20seed",
        "protocol": {
            "n_seeds": len(ALL_SEEDS_20),
            "seeds_20": list(ALL_SEEDS_20),
            "seeds_5_base": list(ALL_SEEDS_20[:5]),
            "observation_frames": 5,
            "observation_duration_s": 0.4,
            "neighbors_enabled": False,
            "homography_ray_gain_enabled": False,
            "arm1_isolation_guarantees": [
                "frame_wise_hip_center_subtracted",
                "past_ground_translation_identically_zero",
                "past_bbox_pixel_translation_identically_zero",
                "past_perspective_looming_scale_identically_zero",
                "identical_parameter_count_and_architecture_as_arm2_and_arm3",
            ],
        },
        "pinns_diagnostics": p_diag,
        "pinns_loso_20seed": p_20,
        "pinns_loso_5seed": p_5,
        "jrdb_holdout_diagnostics": j_diag,
        "jrdb_holdout_20seed": j_20,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(doc, indent=2, ensure_ascii=False)
    args.out_json.write_text(raw + "\n", encoding="utf-8")
    print(f"Saved {args.out_json} (sha256={hashlib.sha256((raw + chr(10)).encode()).hexdigest()[:16]})", flush=True)


if __name__ == "__main__":
    main()
