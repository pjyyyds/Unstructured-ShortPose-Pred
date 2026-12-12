"""Wave 78: Equal-Input, Inner-CV-Tuned Official Social-Transmotion & Subgroup Benchmark.

Places authentic upstream `vita-epfl/social-transmotion` (commit 7695ba3, 3.19M params)
and our O(2)-equivariant forecasters under strictly identical SO(2) Frenet input tiers
(`TrajOnly`, `Traj+Pose`, `Full: Traj+Box+Pose+AllNeighbors`), tunes hyperparameters and
stopping epochs strictly on inner source-site / source-recording validation splits (zero
test leakage), and reports paired 5-seed results + 20,000-draw cluster-bootstrap 95% CIs
across all PINNS key subgroups (`All-1,482`, `Explicit-118`, `Core-74`, `Car-99`, `Turn-55`)
and held-out JRDB (`All-1,124`, `LowDisp-76`, `Turn-47`), alongside all 3 kinematic
estimators (`Last-2 CV`, `5-Point OLS`, `Median-4 CV`) and shared-head external proxies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import tempfile
import time
import warnings

import numpy as np
import torch

from reviews.social_transmotion_adaptation.equal_input_official import (
    JTA_MODEL_SHA,
    REVISION,
    build_jrdb_equal_input_st_pack,
    build_pinns_equal_input_st_pack,
    fit_eval_official_st_checkpoints,
    slice_modality_tensors,
    tune_official_st_inner_cv,
)
from scripts.benchmark_heldout_sites import load_site_windows
from scripts.ppt_mainline_o2_models import build_ground_pose_o2_inputs, fit_pinns_ground_homography
from scripts.run_emergence_and_action_sensitivity import build_emergence_masks
from scripts.run_o2_hetero_graph_pinns_and_dut import load_pinns_graph_cohort
from scripts.run_pinns_bioeq_v2_benchmark import make_site_weights
from scripts.run_wave17_ppt_ext_baselines_loso_5seed import (
    _make_ext_model,
    build_jrdb_ext_tensors,
    build_pinns_ext_tensors,
    rotate_local_to_world,
    weighted_shared_winner_loss,
)
from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci, safe_site_clip_ci
from scripts.run_wave23_pinns_video_audit_and_6slot_ranker import blind_pinns_homography_and_raw_video_audit
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from scripts.run_wave26_pinns_jrdb_ekr6_emergence import _fwd_ekr6, fit_ekr6_arm_fold
from scripts.run_wave29_pinns_pcr6_emergence import SEEDS
from scripts.run_wave38_rimm_scpa_ground_benchmarks import _fwd_rimm
from scripts.run_wave42_tnt_bodyparts_and_kooij_5seed import _fit_matched_rimm_variant
from scripts.run_wave45_same_path_o2_and_cache_5seed import _build_state_from_extracted
from scripts.run_wave53_causal_track_age_vs_pure5f_5seed import compute_pinns_causal_midclip_new_bit
from scripts.run_wave55_10seed_ip_rimm_and_ta_ip_audit import _fit_joint_ip_and_ta_fold, _infer_joint_ip_and_ta
from src.models.cephalocaudal_and_car_gaze import extract_coco17_cephalocaudal_and_gaze, mask_neighbors_by_type
from src.models.cv_fallback_selector import compute_three_observable_cv_signals
from src.models.emergence_kalman_residual_6slot import (
    calibrate_coherence_kalman_params,
    compute_split_anatomical_covisibility,
)
from src.models.emergence_maneuver_6slot import compute_action_labels_with_onset
from src.models.ray_kalman_and_cusum import compute_homography_jacobian_world
from src.models.rimm_ah_scpa import calibrate_source_rimm_params

warnings.filterwarnings("ignore", category=UserWarning)


def _ade_fde_arr(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    d = np.linalg.norm(pred - truth, axis=-1)
    return np.column_stack((d.mean(axis=-1), d[..., -1]))


def load_pinns_bundle_from_staged(inp_dir: Path, repo_dir: Path, device_cpu: torch.device) -> dict:
    """Load PINNS 1,482 windows & exact subgroup masks directly from pinns_meta + pose.npz."""
    meta_dir, pose_npz = inp_dir / "pinns_meta", inp_dir / "pose.npz"
    base = load_pinns_graph_cohort(meta_dir, pose_npz)
    groups_raw, _, _ = load_site_windows(meta_dir)
    rows = [r for s in sorted(groups_raw) for r in groups_raw[s]]
    keys = [(str(r.clip), int(r.person_id), int(r.t0)) for r in rows]
    n = len(rows)
    with np.load(pose_npz, allow_pickle=False) as pz:
        ord_map = {k: i for i, k in enumerate(zip(pz["clip"].tolist(), pz["person_id"].tolist(), pz["t0"].tolist()))}
        ids = [ord_map[k] for k in keys]
        kpts_f64 = torch.from_numpy(pz["hist_kpts"][ids].copy())
        bbox_f64 = torch.from_numpy(pz["hist_bbox"][ids].copy())
        kpts_t, bbox_t = kpts_f64.float(), bbox_f64.float()

    h_mats, y_sums = np.zeros((n, 3, 3), dtype=np.float64), np.zeros(n, dtype=np.float64)
    for c in sorted({r.clip for r in rows}):
        hm, ys = fit_pinns_ground_homography(json.loads((meta_dir / "videos" / c.rsplit("_", 1)[0] / "calib.json").read_text()))
        for i in [idx for idx, r in enumerate(rows) if r.clip == c]:
            h_mats[i], y_sums[i] = hm, ys
    hm_t, ys_t = torch.from_numpy(h_mats), torch.from_numpy(y_sums)
    gp = build_ground_pose_o2_inputs(base["history"], kpts_f64, bbox_f64, hm_t, ys_t)
    dp = {**base, **gp, "strata": dict(build_emergence_masks(meta_dir, base))}
    jac_t = compute_homography_jacobian_world(bbox_t, hm_t, ys_t).to(device_cpu)
    hist_np, truth_np = dp["history"].numpy(), dp["truth"].numpy()
    ya_p, va_p, on_p = np.zeros((n, 5), dtype=bool), np.zeros((n, 5), dtype=bool), np.full((n, 5), -1, dtype=np.int64)
    hm5, fm30 = np.ones(5, dtype=np.float32), np.ones(30, dtype=np.float32)
    for i in range(n):
        ya_p[i], va_p[i], on_p[i] = compute_action_labels_with_onset(hist_np[i] - hist_np[i, -1:], hm5, truth_np[i] - hist_np[i, -1:], fm30, dt=0.1)

    exp_labels = json.loads((repo_dir / "data/annotations/pinns_explicit_241_visual_audit.json").read_text(encoding="utf-8"))["labels"]
    with tempfile.TemporaryDirectory() as td:
        ef = Path(td) / "exp_flat.json"
        ef.write_text(json.dumps(exp_labels), encoding="utf-8")
        cen_exp = blind_pinns_homography_and_raw_video_audit(meta_dir, pose_npz, dp, inp_dir / "vc", None, ef)
    e_exp, fs323 = cen_exp["e_phys_all"], dp["strata"]["first_short_323"]
    turn_m = (ya_p[:, 2] & va_p[:, 2]) | (ya_p[:, 3] & va_p[:, 3])
    sig = compute_three_observable_cv_signals(
        hist_np, np.full((n, 4), 0.1), np.arange(1, 31)[None, :] * 0.1,
        dp["quality"].numpy(), dp["m_pose"].numpy(), dp["pose_vec_world"].numpy(),
        bbox_t[:, :, 3].numpy(), dp["edges"].numpy(), dp["is_car"].numpy(), dp["nbr_mask"].numpy(),
    )
    gd = {k: dp[k].to(device_cpu) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd["obs_dt"] = torch.full((n, 4), 0.1, dtype=torch.float64, device=device_cpu)
    gd["fut_s"] = torch.arange(1, 31, dtype=torch.float64, device=device_cpu)[None].expand(n, -1) * 0.1
    gd["y_act"], gd["valid_act"] = torch.from_numpy(ya_p).to(device_cpu), torch.from_numpy(va_p).to(device_cpu)
    gd["bbox_h"] = bbox_t[:, :, 3].to(device_cpu)
    gd["ank_conf"] = (0.5 * (kpts_t[:, :, 15, 2] + kpts_t[:, :, 16, 2])).clamp(0.0, 1.0).to(device_cpu)
    masks = {
        "all_1482": np.ones(n, dtype=bool),
        "explicit_118": e_exp,
        "core_74": fs323 & e_exp,
        "car_99": sig["true_car_ttc_le4s"],
        "turn_55": e_exp & turn_m,
    }
    return {"grp": dp["site"], "unit": dp["clip"], "gd": gd, "kpts": kpts_t, "bbox": bbox_t, "jac": jac_t, "hist": hist_np, "truth": truth_np, "ya": ya_p, "va": va_p, "onset": on_p, "strata": dp["strata"], "masks": masks}


def compute_three_kinematic_pinns(hist_np: np.ndarray, truth_np: np.ndarray) -> dict[str, np.ndarray]:
    """Return per-window (N, 2) [ADE, FDE] for Last-2 CV, 5-Point OLS CV, and Median-4 CV."""
    t_fut = (np.arange(1, 31, dtype=np.float64) * 0.1)[None, :, None]
    p0 = hist_np[:, -1:, :]
    v_last2 = (hist_np[:, -1:] - hist_np[:, -2:-1]) / 0.1
    tc = np.array([-0.2, -0.1, 0.0, 0.1, 0.2], dtype=np.float64)[None, :, None]
    v_ols5 = ((hist_np * tc).sum(axis=1, keepdims=True)) / 0.10
    v_med4 = np.median(np.diff(hist_np, axis=1) / 0.1, axis=1, keepdims=True)
    return {
        "Kin_Last2_CV": _ade_fde_arr(p0 + v_last2 * t_fut, truth_np),
        "Kin_OLS5_CV": _ade_fde_arr(p0 + v_ols5 * t_fut, truth_np),
        "Kin_Median4_CV": _ade_fde_arr(p0 + v_med4 * t_fut, truth_np),
    }


def make_stratified_source_val_fold(tr_ids: np.ndarray, grp_arr: np.ndarray, unit_arr: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Hold out 1/3 of clips within each source group (zero clip overlap, zero test leakage)."""
    val_mask = np.zeros(len(tr_ids), dtype=bool)
    for g in sorted(set(grp_arr[tr_ids].tolist())):
        g_units = sorted(set(unit_arr[tr_ids][grp_arr[tr_ids] == g].tolist()))
        val_units = set(g_units[1::3] if len(g_units) >= 3 else g_units[-1:])
        val_mask |= (grp_arr[tr_ids] == g) & np.isin(unit_arr[tr_ids], list(val_units))
    return [(tr_ids[~val_mask], tr_ids[val_mask])]


def _fit_eval_ext_mps(
    seed: int, kind: str, pack_cpu: dict[str, torch.Tensor], truth_world_np: np.ndarray,
    tr_ids: np.ndarray, te_ids: np.ndarray, w_tr: torch.Tensor, fut_steps: int, dt: float,
    epochs: int, batch_size: int, device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    b_keys = ("x_m", "x_p", "p_env", "m_map", "nbr_edges", "nbr_mask", "nbr_type_oh")
    gp = {k: pack_cpu[k].float().to(device) for k in (*b_keys, "fut_xy")}
    rot_cpu = pack_cpu["rot"].detach().cpu().double()
    torch.manual_seed(seed)
    net = _make_ext_model(kind, fut_steps=fut_steps, dt=dt).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-4)
    tr_t = torch.from_numpy(tr_ids).to(device)
    gen = torch.Generator().manual_seed(seed)
    net.train()
    for _ in range(epochs):
        for ch in torch.randperm(len(tr_ids), generator=gen).split(batch_size):
            cg = ch.to(device)
            ig = tr_t[cg]
            loss = weighted_shared_winner_loss(net({k: gp[k][ig] for k in b_keys}), gp["fut_xy"][ig], w_tr[cg])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
    net.eval()
    with torch.inference_mode():
        te_t = torch.from_numpy(te_ids).to(device)
        out = net({k: gp[k][te_t] for k in b_keys})
        tr_w = rotate_local_to_world(out["trajs"].detach().cpu().double(), rot_cpu[te_ids]).numpy()
        top = out["mode_probs"].detach().cpu().numpy().argmax(axis=1)
    p_top = tr_w[np.arange(len(te_ids)), top]
    return _ade_fde_arr(p_top, truth_world_np[te_ids]), p_top


def run_pinns_refs_and_ext_5seed(b: dict, inp_dir: Path, ckpt_dir: Path, dev_cpu: torch.device, dev_mps: torch.device) -> dict[str, np.ndarray]:
    cp = ckpt_dir / "pinns_refs_ext.npz"
    if cp.is_file():
        with np.load(cp, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    gd, grp_arr, jac_g = b["gd"], b["grp"], b["jac"]
    n = len(b["hist"])
    gd_nonbr = mask_neighbors_by_type(gd, "none")
    with torch.inference_mode():
        sc0 = compute_split_anatomical_covisibility(b["kpts"], b["bbox"], gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    ceph0 = extract_coco17_cephalocaudal_and_gaze(b["kpts"].numpy(), b["bbox"].numpy(), gd["pose_vec_world"].numpy(), gd["bio_even"].numpy(), gd["signed_knee"].numpy())
    st_id = _build_state_from_extracted(b, sc0, ceph0, np.eye(2, dtype=np.float64), dev_cpu)
    b_new = compute_pinns_causal_midclip_new_bit(inp_dir)

    ext_in = {
        "history": gd["history"], "truth": gd["truth"], "edges": gd["edges"], "is_car": gd["is_car"],
        "nbr_mask": gd["nbr_mask"], "p_env": torch.zeros((n, 16, 10, 11)), "m_map": torch.zeros(n),
    }
    ext_fr = build_pinns_ext_tensors(ext_in, inp_dir / "pose.npz", inp_dir / "pinns_meta")["frenet"]

    arms = (
        "Ours_PureTrajOnly",
        "Ours_PureTrajAllNbr",
        "Ours_TrajOnly",
        "Ours_TrajPose",
        "Ours_TrajAllNbr",
        "Ours_IP_RIMM_SCPA",
        "Ext1_MCENET_Frenet_EqualInput",
        "Ext2_HST_Frenet",
        "Ext3_SocialTransmotion_Frenet",
    )
    out = {nm: np.zeros((len(SEEDS), n, 2), dtype=np.float64) for nm in arms}
    t0 = time.time()
    for si, seed in enumerate(SEEDS):
        for held in sorted(set(grp_arr.tolist())):
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            te_c, tr_c = torch.from_numpy(te), torch.from_numpy(tr)
            rcfg = calibrate_source_rimm_params(gd["history"][tr_c], gd["obs_dt"][tr_c], gd["fut_s"][tr_c], gd["truth"][tr_c], grp_arr[tr])
            m_pure0 = _fit_matched_rimm_variant(seed, False, False, True, rcfg, grp_arr, gd_nonbr, None, None, tr, 128, 30, 1.8e-3, dev_cpu)
            m_puren = _fit_matched_rimm_variant(seed, False, True, True, rcfg, grp_arr, gd, None, None, tr, 128, 30, 1.8e-3, dev_cpu)
            m_t0 = _fit_matched_rimm_variant(seed, False, False, True, rcfg, grp_arr, gd_nonbr, sc0, jac_g, tr, 128, 30, 1.8e-3, dev_cpu)
            m_tp = _fit_matched_rimm_variant(seed, True, False, True, rcfg, grp_arr, gd_nonbr, sc0, jac_g, tr, 128, 30, 1.8e-3, dev_cpu)
            m_tn = _fit_matched_rimm_variant(seed, False, True, True, rcfg, grp_arr, gd, sc0, jac_g, tr, 128, 30, 1.8e-3, dev_cpu)
            with torch.inference_mode():
                out["Ours_PureTrajOnly"][si, te] = _ade_fde_arr(_fwd_rimm(m_pure0, gd_nonbr, None, None, te_c)["paths"][:, 0].numpy(), b["truth"][te])
                out["Ours_PureTrajAllNbr"][si, te] = _ade_fde_arr(_fwd_rimm(m_puren, gd, None, None, te_c)["paths"][:, 0].numpy(), b["truth"][te])
                out["Ours_TrajOnly"][si, te] = _ade_fde_arr(_fwd_rimm(m_t0, gd_nonbr, sc0, jac_g, te_c)["paths"][:, 0].numpy(), b["truth"][te])
                out["Ours_TrajPose"][si, te] = _ade_fde_arr(_fwd_rimm(m_tp, gd_nonbr, sc0, jac_g, te_c)["paths"][:, 0].numpy(), b["truth"][te])
                out["Ours_TrajAllNbr"][si, te] = _ade_fde_arr(_fwd_rimm(m_tn, gd, sc0, jac_g, te_c)["paths"][:, 0].numpy(), b["truth"][te])
            fit_ip = _fit_joint_ip_and_ta_fold(seed, True, grp_arr, gd, sc0, jac_g, st_id, b["truth"], b["ya"], b["va"], b["onset"], b_new, tr, 0.1, 128, 30, dev_cpu)
            p_ip = _infer_joint_ip_and_ta(st_id, b_new, te, te_c, fit_ip)["IP_RIMM_SCPA_StrictO2_Top1"]
            out["Ours_IP_RIMM_SCPA"][si, te] = _ade_fde_arr(p_ip, b["truth"][te])

            w_tr = make_site_weights(grp_arr, tr).to(dev_mps)
            for enm, kind in (("Ext1_MCENET_Frenet_EqualInput", "mcenet"), ("Ext2_HST_Frenet", "hst"), ("Ext3_SocialTransmotion_Frenet", "st")):
                te_top, _ = _fit_eval_ext_mps(seed, kind, ext_fr, b["truth"], tr, te, w_tr, 30, 0.1, 32, 64, dev_mps)
                out[enm][si, te] = te_top
        print(f"[W78 PINNS refs+ext] seed={seed} ({si+1}/5) IP={out['Ours_IP_RIMM_SCPA'][si].mean(0)[0]:.4f} ST_Fr={out['Ext3_SocialTransmotion_Frenet'][si].mean(0)[0]:.4f} ({time.time()-t0:.1f}s)", flush=True)
    np.savez_compressed(cp, **out)
    return out


def run_pinns_official_st(b: dict, inp_dir: Path, repo_dir: Path, ckpt_dir: Path, dev_mps: torch.device) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    pk = build_pinns_equal_input_st_pack(inp_dir / "pinns_meta", inp_dir / "pose.npz", b["gd"]["history"], b["gd"]["truth"])
    grp_arr, unit_arr, truth_np = b["grp"], b["unit"], b["truth"]
    sites = sorted(set(grp_arr.tolist()))
    n = len(truth_np)
    err_out: dict[str, np.ndarray] = {}
    tune_log: dict[str, object] = {}

    for mod, label in (("traj", "Official_ST_TrajOnly_Tuned"), ("traj_pose", "Official_ST_TrajPose_Tuned"), ("full", "Official_ST_Full_Tuned")):
        cp = ckpt_dir / f"pinns_ost_{mod}.npz"
        meta_p = ckpt_dir / f"pinns_ost_{mod}_tune.json"
        if cp.is_file() and meta_p.is_file():
            with np.load(cp, allow_pickle=False) as z:
                for k in z.files:
                    err_out[k] = z[k]
            tune_log[mod] = json.loads(meta_p.read_text(encoding="utf-8"))
            continue
        t0 = time.time()
        mt = slice_modality_tensors(pk, mod, dev_mps)
        bsz = 32 if mod == "full" else 64
        fold_sel: dict[str, dict[str, object]] = {}
        e_tuned = np.zeros((len(SEEDS), n, 2), dtype=np.float64)
        e_def = np.zeros((len(SEEDS), n, 2), dtype=np.float64) if mod == "full" else None
        for held in sites:
            te, tr = np.flatnonzero(grp_arr == held), np.flatnonzero(grp_arr != held)
            f_cp = ckpt_dir / f"pinns_ost_{mod}_{held}.npz"
            if f_cp.is_file():
                with np.load(f_cp, allow_pickle=False) as fz:
                    e_tuned[:, te] = fz["e_tuned"]
                    if e_def is not None and "e_def" in fz.files:
                        e_def[:, te] = fz["e_def"]
                    fold_sel[str(held)] = json.loads(str(fz["sel_json"]))
                continue
            in_folds = make_stratified_source_val_fold(tr, grp_arr, unit_arr)
            sel = tune_official_st_inner_cv(repo_dir, mt, pk["rot"], truth_np, tr, grp_arr, in_folds, 5, 35, bsz, dev_mps, seed=42)
            fold_sel[str(held)] = sel
            b_cfg, b_ep = str(sel["best_cfg"]), int(sel["best_epoch"])
            for si, seed in enumerate(SEEDS):
                eps = tuple(sorted({b_ep, 20})) if (e_def is not None and b_cfg == "author_adam_1e4") else (b_ep,)
                pr = fit_eval_official_st_checkpoints(repo_dir, mt, pk["rot"], tr, te, grp_arr, 5, 35, b_cfg, eps, seed, bsz, dev_mps)
                e_tuned[si, te] = _ade_fde_arr(pr[b_ep], truth_np[te])
                if e_def is not None:
                    p20 = pr[20] if b_cfg == "author_adam_1e4" else fit_eval_official_st_checkpoints(repo_dir, mt, pk["rot"], tr, te, grp_arr, 5, 35, "author_adam_1e4", (20,), seed, bsz, dev_mps)[20]
                    e_def[si, te] = _ade_fde_arr(p20, truth_np[te])
            fd = {"e_tuned": e_tuned[:, te], "sel_json": np.array(json.dumps(sel))}
            if e_def is not None:
                fd["e_def"] = e_def[:, te]
            np.savez_compressed(f_cp, **fd)
            print(f"[W78 PINNS OfficialST {mod}] held={held} sel={b_cfg}@ep{b_ep} 5s_ADE={e_tuned[:, te, 0].mean():.4f} ({time.time()-t0:.1f}s)", flush=True)
        save_d = {label: e_tuned}
        if e_def is not None:
            save_d["Official_ST_Full_AuthorDefault"] = e_def
        np.savez_compressed(cp, **save_d)
        meta_p.write_text(json.dumps(fold_sel, indent=2), encoding="utf-8")
        err_out.update(save_d)
        tune_log[mod] = fold_sel
    return err_out, tune_log


def run_jrdb_all_equal_input(j_data: dict, repo_dir: Path, ckpt_dir: Path, dev_cpu: torch.device, dev_mps: torch.device) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    is_b = j_data["is_blind"]
    tr_ids, te_ids = np.flatnonzero(~is_b), np.flatnonzero(is_b)
    hist_np, truth_np = j_data["history"].numpy(), j_data["truth"].numpy()
    n_te = len(te_ids)
    out: dict[str, np.ndarray] = {}

    t_fut = (np.arange(1, 8, dtype=np.float64) * 0.4)[None, :, None]
    v_cv = (hist_np[te_ids, -1:] - hist_np[te_ids, -2:-1]) / 0.4
    out["Kin_Last2_CV"] = _ade_fde_arr(v_cv * t_fut, truth_np[te_ids])

    cp_ref = ckpt_dir / "jrdb_refs_ext.npz"
    if cp_ref.is_file():
        with np.load(cp_ref, allow_pickle=False) as z:
            for k in z.files:
                out[k] = z[k]
    else:
        t0 = time.time()
        gd = {k: j_data[k].to(dev_cpu) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
        gd["obs_dt"] = torch.full((len(hist_np), 1), 0.4, dtype=torch.float64, device=dev_cpu)
        gd["fut_s"] = torch.arange(1, 8, dtype=torch.float64, device=dev_cpu)[None].expand(len(hist_np), -1) * 0.4
        gd["y_act"], gd["valid_act"] = torch.from_numpy(j_data["y_act"]).to(dev_cpu), torch.from_numpy(j_data["valid_act"]).to(dev_cpu)
        with torch.inference_mode():
            sc_j = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
        tr_c, te_c = torch.from_numpy(tr_ids), torch.from_numpy(te_ids)
        kal_cfg = calibrate_coherence_kalman_params(gd["history"][tr_c], gd["obs_dt"][tr_c], gd["fut_s"][tr_c], gd["truth"][tr_c], None)
        ext_fr = build_jrdb_ext_tensors(j_data)["frenet"]
        w_tr = make_site_weights(j_data["location"], tr_ids).to(dev_mps)

        ref_arms = ("Ours_EKR6_TrajOnly", "Ours_EKR6_TrajPose", "Ours_EKR6_TrajAllNbr", "Ours_EKR6_Full", "Ext2_HST_Frenet_3DPose", "Ext3_SocialTransmotion_Frenet_3DPose")
        r_err = {nm: np.zeros((len(SEEDS), n_te, 2), dtype=np.float64) for nm in ref_arms}
        for si, sd in enumerate(SEEDS):
            for nm, up, un in (("Ours_EKR6_TrajOnly", False, False), ("Ours_EKR6_TrajPose", True, False), ("Ours_EKR6_TrajAllNbr", False, True), ("Ours_EKR6_Full", True, True)):
                net = fit_ekr6_arm_fold(sd, up, un, kal_cfg, j_data["location"], gd, sc_j, None, tr_ids, 96, 30, 1.8e-3, dev_cpu)
                net.eval()
                with torch.inference_mode():
                    p0 = _fwd_ekr6(net, gd, sc_j, None, te_c)["paths"][:, 0].numpy()
                r_err[nm][si] = _ade_fde_arr(p0, truth_np[te_ids])
            r_err["Ext2_HST_Frenet_3DPose"][si], _ = _fit_eval_ext_mps(sd + 67, "hst", ext_fr, truth_np, tr_ids, te_ids, w_tr, 7, 0.4, 30, 96, dev_mps)
            r_err["Ext3_SocialTransmotion_Frenet_3DPose"][si], _ = _fit_eval_ext_mps(sd + 31, "st", ext_fr, truth_np, tr_ids, te_ids, w_tr, 7, 0.4, 30, 96, dev_mps)
            print(f"[W78 JRDB refs+ext] seed={sd} ({si+1}/5) EKR6_Full={r_err['Ours_EKR6_Full'][si,:,0].mean():.4f} ({time.time()-t0:.1f}s)", flush=True)
        np.savez_compressed(cp_ref, **r_err)
        out.update(r_err)

    pk = build_jrdb_equal_input_st_pack(j_data)
    tr_scenes = sorted(set(j_data["scene"][tr_ids].tolist()))
    val_sc = set(tr_scenes[1::3])
    vm = np.isin(j_data["scene"][tr_ids], list(val_sc))
    in_folds = [(tr_ids[~vm], tr_ids[vm])]
    tune_log: dict[str, object] = {}

    for mod, label in (("traj", "Official_ST_TrajOnly_Tuned"), ("traj_pose", "Official_ST_TrajPose_Tuned"), ("full", "Official_ST_Full_Tuned")):
        cp = ckpt_dir / f"jrdb_ost_{mod}.npz"
        meta_p = ckpt_dir / f"jrdb_ost_{mod}_tune.json"
        if cp.is_file() and meta_p.is_file():
            with np.load(cp, allow_pickle=False) as z:
                for k in z.files:
                    out[k] = z[k]
            tune_log[mod] = json.loads(meta_p.read_text(encoding="utf-8"))
            continue
        t0 = time.time()
        mt = slice_modality_tensors(pk, mod, dev_mps)
        bsz = 64 if mod == "full" else 96
        sel = tune_official_st_inner_cv(repo_dir, mt, pk["rot"], truth_np, tr_ids, j_data["location"], in_folds, 2, 9, bsz, dev_mps, seed=42, ckpt_epochs=(5, 9, 12))
        tune_log[mod] = sel
        b_cfg, b_ep = str(sel["best_cfg"]), int(sel["best_epoch"])
        e_tuned = np.zeros((len(SEEDS), n_te, 2), dtype=np.float64)
        e_def = np.zeros((len(SEEDS), n_te, 2), dtype=np.float64) if mod == "full" else None
        for si, sd in enumerate(SEEDS):
            s_cp = ckpt_dir / f"jrdb_ost_{mod}_s{si}.npz"
            if s_cp.is_file():
                with np.load(s_cp, allow_pickle=False) as sz:
                    e_tuned[si] = sz["e_tuned"]
                    if e_def is not None and "e_def" in sz.files:
                        e_def[si] = sz["e_def"]
                continue
            eps = tuple(sorted({b_ep, 12})) if (e_def is not None and b_cfg == "author_adam_1e4") else (b_ep,)
            pr = fit_eval_official_st_checkpoints(repo_dir, mt, pk["rot"], tr_ids, te_ids, j_data["location"], 2, 9, b_cfg, eps, sd, bsz, dev_mps)
            e_tuned[si] = _ade_fde_arr(pr[b_ep], truth_np[te_ids])
            sd_save = {"e_tuned": e_tuned[si]}
            if e_def is not None:
                p12 = pr[12] if b_cfg == "author_adam_1e4" else fit_eval_official_st_checkpoints(repo_dir, mt, pk["rot"], tr_ids, te_ids, j_data["location"], 2, 9, "author_adam_1e4", (12,), sd, bsz, dev_mps)[12]
                e_def[si] = _ade_fde_arr(p12, truth_np[te_ids])
                sd_save["e_def"] = e_def[si]
            np.savez_compressed(s_cp, **sd_save)
            print(f"[W78 JRDB OfficialST {mod}] seed={sd} ({si+1}/5) sel={b_cfg}@ep{b_ep} ADE={e_tuned[si,:,0].mean():.4f} ({time.time()-t0:.1f}s)", flush=True)
        save_d = {label: e_tuned}
        if e_def is not None:
            save_d["Official_ST_Full_AuthorDefault"] = e_def
        np.savez_compressed(cp, **save_d)
        meta_p.write_text(json.dumps(sel, indent=2), encoding="utf-8")
        out.update(save_d)
    return out, tune_log


def _agg_subgroups(
    models_err: dict[str, np.ndarray], masks: dict[str, np.ndarray], grp_arr: np.ndarray,
    unit_arr: np.ndarray, pairs: list[tuple[str, str, str]], is_jrdb: bool = False,
) -> dict[str, object]:
    mean_w = {k: (v.mean(axis=0) if v.ndim == 3 else v) for k, v in models_err.items()}
    groups = sorted(set(grp_arr.tolist()))
    out_s: dict[str, object] = {}
    for snm, msk in masks.items():
        gm, um = grp_arr[msk], unit_arr[msk]
        ug = [g for g in groups if np.any(gm == g)]
        mod_stat = {}
        for mn, arr in models_err.items():
            mw = mean_w[mn][msk]
            by_g = {str(g): {"ade_m": round(float(mw[gm == g, 0].mean()), 6), "fde_m": round(float(mw[gm == g, 1].mean()), 6)} for g in ug}
            eq_ade = float(np.mean([by_g[str(g)]["ade_m"] for g in ug]))
            eq_fde = float(np.mean([by_g[str(g)]["fde_m"] for g in ug]))
            sd_ade = float(arr[:, msk, 0].mean(1).std(ddof=1)) if arr.ndim == 3 and len(arr) > 1 else 0.0
            mod_stat[mn] = {
                "group_equal": {"ade_m": round(eq_ade, 6), "fde_m": round(eq_fde, 6)},
                "window_pooled": {"ade_m": round(float(mw[:, 0].mean()), 6), "fde_m": round(float(mw[:, 1].mean()), 6)},
                "seed_sd_ade_m": round(sd_ade, 6),
                "by_group": by_g,
            }
        pair_stat = {}
        for p_key, m_a, m_b in pairs:
            d = (mean_w[m_a] - mean_w[m_b])[msk]
            if is_jrdb:
                pair_stat[p_key] = {"scene_equal": _loc_bootstrap_ci(d, gm), "window_pooled": _pooled_clip_bootstrap_ci(d, um)}
            else:
                pair_stat[p_key] = {"site_equal": safe_site_clip_ci(d, gm, um), "window_pooled": _pooled_clip_bootstrap_ci(d, um)}
        out_s[snm] = {
            "n_windows": int(msk.sum()),
            "group_counts": {str(g): int((gm == g).sum()) for g in groups},
            "models": mod_stat,
            "paired_ci95": pair_stat,
        }
    return out_s


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--inp-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=Path("results/wave78_equal_input_official_st_and_subgroups_verified.json"))
    args = ap.parse_args()

    repo_dir = Path(__file__).resolve().parents[1]
    ckpt_dir = args.inp_dir / "wave78_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dev_cpu = torch.device("cpu")
    torch.set_num_threads(1)
    dev_mps = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))

    b = load_pinns_bundle_from_staged(args.inp_dir, repo_dir, dev_cpu)
    kin_p = compute_three_kinematic_pinns(b["hist"], b["truth"])
    ref_v = json.loads((repo_dir / "results/pinns_velocity_estimators.json").read_text(encoding="utf-8"))["macro"]
    for k_loc, k_ref in (("Kin_Last2_CV", "last_two"), ("Kin_OLS5_CV", "ols_five"), ("Kin_Median4_CV", "median_four")):
        eq_a = float(np.mean([kin_p[k_loc][b["grp"] == g, 0].mean() for g in sorted(set(b["grp"].tolist()))]))
        if abs(eq_a - float(ref_v[k_ref]["ade_m"])) > 1e-8:
            raise ValueError(f"Kinematic mismatch on {k_loc}: {eq_a} vs {ref_v[k_ref]['ade_m']}")

    p_refs = run_pinns_refs_and_ext_5seed(b, args.inp_dir, ckpt_dir, dev_cpu, dev_mps)
    p_ost, p_tune = run_pinns_official_st(b, args.inp_dir, repo_dir, ckpt_dir, dev_mps)
    with open(args.inp_dir / "jrdb_cache.pkl", "rb") as f:
        j_data, _ = pickle.load(f)
    j_all, j_tune = run_jrdb_all_equal_input(j_data, repo_dir, ckpt_dir, dev_cpu, dev_mps)

    p_pairs = [
        ("Ours_PureTrajOnly_minus_Official_ST_TrajOnly_Tuned", "Ours_PureTrajOnly", "Official_ST_TrajOnly_Tuned"),
        ("Ours_TrajOnly_minus_Official_ST_TrajOnly_Tuned", "Ours_TrajOnly", "Official_ST_TrajOnly_Tuned"),
        ("Ours_PureTrajOnly_minus_Ours_TrajOnly", "Ours_PureTrajOnly", "Ours_TrajOnly"),
        ("Ours_IP_RIMM_minus_Official_ST_TrajOnly_Tuned", "Ours_IP_RIMM_SCPA", "Official_ST_TrajOnly_Tuned"),
        ("Ours_IP_RIMM_minus_Official_ST_Full_Tuned", "Ours_IP_RIMM_SCPA", "Official_ST_Full_Tuned"),
        ("Ours_TrajPose_minus_Official_ST_TrajPose_Tuned", "Ours_TrajPose", "Official_ST_TrajPose_Tuned"),
        ("Official_ST_TrajOnly_Tuned_minus_Last2_CV", "Official_ST_TrajOnly_Tuned", "Kin_Last2_CV"),
        ("Official_ST_Full_Tuned_minus_Last2_CV", "Official_ST_Full_Tuned", "Kin_Last2_CV"),
        ("Official_ST_TrajPose_minus_TrajOnly", "Official_ST_TrajPose_Tuned", "Official_ST_TrajOnly_Tuned"),
        ("Official_ST_Full_minus_TrajPose", "Official_ST_Full_Tuned", "Official_ST_TrajPose_Tuned"),
        ("Official_ST_Full_Tuned_minus_AuthorDefault", "Official_ST_Full_Tuned", "Official_ST_Full_AuthorDefault"),
        ("Ours_TrajAllNbr_minus_Ours_TrajOnly", "Ours_TrajAllNbr", "Ours_TrajOnly"),
        ("Ours_PureTrajAllNbr_minus_Ours_PureTrajOnly", "Ours_PureTrajAllNbr", "Ours_PureTrajOnly"),
        ("Ours_IP_RIMM_minus_Ext2_HST_Frenet", "Ours_IP_RIMM_SCPA", "Ext2_HST_Frenet"),
        ("Ours_IP_RIMM_minus_Ext3_ST_Frenet", "Ours_IP_RIMM_SCPA", "Ext3_SocialTransmotion_Frenet"),
    ]
    te_j = np.flatnonzero(j_data["is_blind"])
    d_j = np.linalg.norm(np.diff(j_data["history"].numpy()[te_j], axis=1), axis=-1).sum(axis=1)
    ya_j, va_j = j_data["y_act"][te_j], j_data["valid_act"][te_j]
    j_masks = {
        "all_1124": np.ones(len(te_j), dtype=bool),
        "lowdisp_76": j_data["e_true"][te_j] & (d_j < 0.50),
        "turn_47": (ya_j[:, 2] & va_j[:, 2]) | (ya_j[:, 3] & va_j[:, 3]),
    }
    j_pairs = [
        ("Ours_EKR6_Full_minus_Official_ST_Full_Tuned", "Ours_EKR6_Full", "Official_ST_Full_Tuned"),
        ("Ours_EKR6_TrajOnly_minus_Official_ST_TrajOnly_Tuned", "Ours_EKR6_TrajOnly", "Official_ST_TrajOnly_Tuned"),
        ("Ours_EKR6_TrajPose_minus_Official_ST_TrajPose_Tuned", "Ours_EKR6_TrajPose", "Official_ST_TrajPose_Tuned"),
        ("Official_ST_TrajOnly_Tuned_minus_Last2_CV", "Official_ST_TrajOnly_Tuned", "Kin_Last2_CV"),
        ("Official_ST_Full_Tuned_minus_Last2_CV", "Official_ST_Full_Tuned", "Kin_Last2_CV"),
        ("Official_ST_TrajPose_minus_TrajOnly", "Official_ST_TrajPose_Tuned", "Official_ST_TrajOnly_Tuned"),
        ("Official_ST_Full_minus_TrajPose", "Official_ST_Full_Tuned", "Official_ST_TrajPose_Tuned"),
        ("Official_ST_Full_Tuned_minus_AuthorDefault", "Official_ST_Full_Tuned", "Official_ST_Full_AuthorDefault"),
    ]
    doc = {
        "wave": "wave78_equal_input_inner_cv_tuned_official_social_transmotion_and_subgroups_5seed",
        "seeds": list(SEEDS),
        "upstream_provenance": {
            "repository": "https://github.com/vita-epfl/social-transmotion",
            "pinned_commit": REVISION,
            "model_jta_sha256": JTA_MODEL_SHA,
            "parameter_count": 3188802,
            "architecture": "Official 6-layer local CMT + 3-layer global ST Transformer (nhid=128, nhead=4, ff=1024, output_scale=1), trained from scratch on identical splits in SO(2) Frenet local coordinates",
            "equal_input_guarantee": (
                "Ours_PureTrajOnly (PINNS, use_ray_aniso_gain=False, jac=None) and Ours_EKR6_TrajOnly (JRDB) "
                "receive strictly 5-frame / 2-step ground (x, y) trajectories only, matching Official_ST_TrajOnly_Tuned. "
                "Ours_TrajOnly additionally reads the unitless homography ray-anisotropy scalar g_ray[0,0] derived from "
                "bounding-box footpoints and camera calibration. Multi-cue tiers (Traj+Pose, Full) draw from the same "
                "causal (t<=t0) ground trajectories, skeletons, boxes, and 10 m neighbor sets."
            ),
            "inner_cv_tuning_guarantee": (
                "9 candidate (3 optimizer/metamask configs in OPT_CONFIGS x 3 checkpoint_epoch values) configurations "
                "evaluated strictly on inner source-site clips (PINNS) or inner source /train/ recordings (JRDB) with "
                "zero held-out test access; Official_ST_Full_AuthorDefault is also evaluated across all 5 seeds."
            ),
        },
        "inner_cv_selected_configs": {"pinns_4site_loso": p_tune, "jrdb_train10_to_blind3": j_tune},
        "pinns_4site_loso_subgroups": _agg_subgroups({**kin_p, **p_refs, **p_ost}, b["masks"], b["grp"], b["unit"], p_pairs, is_jrdb=False),
        "jrdb_heldout_3recordings_subgroups": _agg_subgroups(j_all, j_masks, np.asarray(j_data["scene"][te_j], dtype=str), np.asarray(j_data["actors"][te_j], dtype=str), j_pairs, is_jrdb=True),
    }
    raw = (json.dumps(doc, indent=2, allow_nan=False) + "\n").encode("utf-8")
    out_p = args.out_json if args.out_json.is_absolute() else (repo_dir / args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(raw)
    print(f"SAVED {out_p} (sha256={hashlib.sha256(raw).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
