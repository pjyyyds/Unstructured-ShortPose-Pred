"""Wave 30B: JTA-228 (2-Frame 2.5Hz + Causal Viewing-Ray Jacobian) & ETH/UCY 5-Scene LODO PCR6 Evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import torch

from scripts.cloud_experiment_runner import ST_RELEASE_URL, _download_verified_zip
from scripts.ppt_mainline_o2_models import build_ground_pose_o2_inputs
from scripts.run_jrdb_rc1_pose_quality_and_initiation_5seed import _loc_bootstrap_ci
from scripts.run_pinns_matched_o2_multiduration import SEEDS
from scripts.run_wave18_conflict_gated_interaction_5seed import safe_site_clip_ci
from scripts.run_wave21_jaad_deocclusion_and_eth_ucy_6dataset import load_eth_ucy_5scene_emergence
from scripts.run_wave25_pinns_explicit_audit_and_emergence_safe import _pooled_clip_bootstrap_ci
from src.data.jta_builder import JTA22_TO_COCO17
from src.data.scene_graph import build_neighbor_edges
from src.models.emergence_kalman_residual_6slot import (
    compute_split_anatomical_covisibility,
    ekr6_decoupled_slot0_and_maneuver_loss,
)
from src.models.emergence_maneuver_6slot import compute_action_labels_with_onset, horizon_and_post_onset_errors
from src.models.passivity_ray_pcr6 import O2PassivityRay6SlotNet


def load_jta228_with_ray_jacobian(st_zip: Path, max_train_files: int = 80) -> tuple[dict, dict]:
    """Load uncorrupted JTA-228 2-frame (0.4s) -> 8-step (3.2s) cohort with causal 2x2 footpoint Jacobian."""
    hist_l, truth_l, kp_l, bb_l, pvw_l, jac_l = [], [], [], [], [], []
    ed_l, nm_l, ya_l, va_l, on_l, grp_l, unit_l = [], [], [], [], [], [], []
    e_occ_l, prior_l, split_l = [], [], []
    hm2, fm8 = np.ones(2, dtype=np.float32), np.ones(8, dtype=np.float32)

    with zipfile.ZipFile(st_zip) as zf:
        tr_f = sorted(n for n in zf.namelist() if n.startswith("jta/data/train/") and n.endswith(".ndjson"))[:max_train_files]
        va_f = sorted(n for n in zf.namelist() if n.startswith("jta/data/val/") and n.endswith(".ndjson"))
        te_f = sorted(n for n in zf.namelist() if n.startswith("jta/data/test/") and n.endswith(".ndjson"))
        for sp_tag, fn in [("train", f) for f in tr_f] + [("val", f) for f in va_f] + [("test", f) for f in te_f]:
            seq_id = Path(fn).stem
            by_f: dict[int, dict[int, dict]] = {}
            for ln in zf.read(fn).decode("utf-8", errors="ignore").splitlines():
                if ln.strip():
                    ob = json.loads(ln)
                    if "track" in ob:
                        t = ob["track"]
                        by_f.setdefault(int(t["f"]), {})[int(t["p"])] = t
            frames = sorted(by_f)
            if len(frames) < 12:
                continue
            f_step, min_f = int(np.median(np.diff(frames))), frames[0]
            duv_all, dxy_all = [], []
            for fi in frames[: min(len(frames) - 1, 25)]:
                if fi + f_step not in by_f:
                    continue
                for pid, r0 in by_f[fi].items():
                    r1 = by_f[fi + f_step].get(pid)
                    if r1 is None:
                        continue
                    u0, v0 = float(r0.get("bb_left", 0.0)) + 0.5 * float(r0.get("bb_width", 30.0)), float(r0.get("bb_top", 0.0)) + float(r0.get("bb_height", 60.0))
                    u1, v1 = float(r1.get("bb_left", 0.0)) + 0.5 * float(r1.get("bb_width", 30.0)), float(r1.get("bb_top", 0.0)) + float(r1.get("bb_height", 60.0))
                    if abs(u1 - u0) + abs(v1 - v0) > 2.0:
                        duv_all.append([u1 - u0, v1 - v0]); dxy_all.append([float(r1["x"]) - float(r0["x"]), float(r1["y"]) - float(r0["y"])])
            j_mat = np.linalg.lstsq(np.asarray(duv_all), np.asarray(dxy_all), rcond=None)[0] if len(duv_all) >= 8 else np.eye(2) * 0.02
            p_tracks: dict[int, list[int]] = {}
            for fi in frames:
                for pid in by_f[fi]:
                    p_tracks.setdefault(pid, []).append(fi)
            for pid, p_fs in sorted(p_tracks.items()):
                fts = np.asarray(sorted(p_fs))
                for r_i, run in enumerate(np.split(fts, np.flatnonzero(np.diff(fts) != f_step) + 1)):
                    if len(run) < 10:
                        continue
                    for off in (0, 12):
                        if off + 10 > len(run):
                            continue
                        f0, f1 = int(run[off]), int(run[off + 1])
                        futs = [int(x) for x in run[off + 2 : off + 10]]
                        h_xy = np.array([[float(by_f[f0][pid]["x"]), float(by_f[f0][pid]["y"])], [float(by_f[f1][pid]["x"]), float(by_f[f1][pid]["y"])]], dtype=np.float64)
                        t_xy = np.array([[float(by_f[ff][pid]["x"]), float(by_f[ff][pid]["y"])] for ff in futs], dtype=np.float64)
                        yk, vk, ok = compute_action_labels_with_onset(h_xy - h_xy[-1:], hm2, t_xy - h_xy[-1:], fm8, dt=0.4, min_run=2)
                        kp2, bb2, pvw2 = np.zeros((2, 17, 3), dtype=np.float32), np.zeros((2, 4), dtype=np.float32), np.zeros((2, 2, 2), dtype=np.float64)
                        for ti_h, fh in enumerate((f0, f1)):
                            rc = by_f[fh][pid]
                            bw, bh = max(float(rc.get("bb_width", 35.0)), 8.0), max(float(rc.get("bb_height", 65.0)), 16.0)
                            cx, cy = float(rc.get("bb_left", 400.0)) + 0.5 * bw, float(rc.get("bb_top", 270.0)) + 0.5 * bh
                            bb2[ti_h] = [cx, cy, bw, bh]
                            xx = np.array([float(rc.get(f"xx{j}", cx)) for j in JTA22_TO_COCO17], dtype=np.float32)
                            yy = np.array([float(rc.get(f"yy{j}", cy)) for j in JTA22_TO_COCO17], dtype=np.float32)
                            kp2[ti_h, :, 0], kp2[ti_h, :, 1], kp2[ti_h, :, 2] = xx, yy, 0.90
                            sh_uv, hp_uv = np.array([xx[5] - xx[6], yy[5] - yy[6]], dtype=np.float64), np.array([xx[11] - xx[12], yy[11] - yy[12]], dtype=np.float64)
                            lat_w = 0.5 * (sh_uv @ j_mat + hp_uv @ j_mat)
                            ln_n = np.linalg.norm(lat_w)
                            f_cor = (np.array([-lat_w[1], lat_w[0]]) / max(ln_n, 1e-6)) * min(ln_n, 0.45)
                            lean_uv = np.array([0.5 * (xx[5] + xx[6] - xx[11] - xx[12]), 0.0], dtype=np.float64)
                            pvw2[ti_h, 0], pvw2[ti_h, 1] = f_cor, (lean_uv @ j_mat) * 0.5
                        nb_p, nb_v, nb_vv = [], [], []
                        for po, ro in by_f[f1].items():
                            if po != pid:
                                xy_o = np.array([float(ro["x"]), float(ro["y"])], dtype=np.float64)
                                nb_p.append(xy_o)
                                rp = by_f.get(f0, {}).get(po)
                                if rp is not None:
                                    nb_v.append((xy_o - np.array([float(rp["x"]), float(rp["y"])])) / 0.4); nb_vv.append(1.0)
                                else:
                                    nb_v.append(np.zeros(2)); nb_vv.append(0.0)
                        ed, _, nmk = build_neighbor_edges(h_xy[1], (h_xy[1] - h_xy[0]) / 0.4, 1.0, 1.0, np.asarray(nb_p), np.asarray(nb_v), np.asarray(nb_vv), np.ones(len(nb_p)), np.zeros(len(nb_p), dtype=np.int64)) if nb_p else (np.zeros((12, 9), dtype=np.float32), None, np.zeros(12, dtype=np.float32))
                        fg_occ = False
                        if off == 0 and f0 > min_f + f_step:
                            rc0 = by_f[f0][pid]
                            cx0, yb0 = float(rc0.get("bb_left", 0.0)) + 0.5 * float(rc0.get("bb_width", 30.0)), float(rc0.get("bb_top", 0.0)) + float(rc0.get("bb_height", 60.0))
                            for fc in (f0 - f_step, f0):
                                for po, ro in by_f.get(fc, {}).items():
                                    if po != pid:
                                        cx_o, yb_o = float(ro.get("bb_left", 0.0)) + 0.5 * float(ro.get("bb_width", 30.0)), float(ro.get("bb_top", 0.0)) + float(ro.get("bb_height", 60.0))
                                        if abs(cx_o - cx0) <= 0.8 * (float(ro.get("bb_width", 30.0)) + float(rc0.get("bb_width", 30.0))) and yb_o >= yb0:
                                            fg_occ = True
                            if r_i > 0:
                                fg_occ = True
                        hist_l.append(h_xy - h_xy[-1:]); truth_l.append(t_xy - h_xy[-1:])
                        kp_l.append(kp2); bb_l.append(bb2); pvw_l.append(pvw2); jac_l.append(np.broadcast_to(j_mat, (2, 2, 2)).copy())
                        ed_l.append(ed); nm_l.append(nmk); ya_l.append(yk); va_l.append(vk); on_l.append(ok)
                        grp_l.append(f"{sp_tag}_{int(hashlib.md5(seq_id.encode()).hexdigest()[:4], 16) % 4}")
                        unit_l.append(seq_id); e_occ_l.append(fg_occ); prior_l.append(off >= 12); split_l.append(sp_tag)
    hist, truth = np.asarray(hist_l, dtype=np.float64), np.asarray(truth_l, dtype=np.float64)
    kp_np, bb_np, pvw = np.asarray(kp_l, dtype=np.float32), np.asarray(bb_l, dtype=np.float32), np.asarray(pvw_l, dtype=np.float64)
    disp = hist[:, -1] - hist[:, 0]
    mv = np.linalg.norm(disp, axis=-1) > 0.25
    if mv.sum() >= 20 and float((disp[mv] * pvw[mv, -1, 0]).sum()) < 0.0:
        pvw[:, :, 0] = -pvw[:, :, 0]
    gp_j = build_ground_pose_o2_inputs(torch.from_numpy(hist), torch.from_numpy(kp_np), torch.from_numpy(bb_np))
    bh_q = (torch.from_numpy(bb_np[:, :, 3].mean(axis=1)) / 80.0).clamp(0.0, 1.0).float()
    q4_j = torch.stack((gp_j["q_bio"].float(), bh_q, gp_j["m_pose"].float(), torch.ones_like(bh_q)), dim=-1)
    return {
        "history": torch.from_numpy(hist), "truth": torch.from_numpy(truth), "kpts": torch.from_numpy(kp_np), "bbox": torch.from_numpy(bb_np),
        "jac": torch.from_numpy(np.asarray(jac_l, dtype=np.float64)),
        "bio_even": gp_j["bio_even"], "pose_vec_world": torch.from_numpy(pvw), "signed_knee": gp_j["signed_knee"], "quality": q4_j, "m_pose": gp_j["m_pose"],
        "edges": torch.from_numpy(np.asarray(ed_l, dtype=np.float32)[:, :, :8]), "is_car": torch.zeros((len(hist), 12), dtype=torch.float32),
        "nbr_mask": torch.from_numpy(np.asarray(nm_l, dtype=np.float32)), "y_act": np.asarray(ya_l, dtype=bool), "valid_act": np.asarray(va_l, dtype=bool),
        "onset": np.asarray(on_l, dtype=np.int64), "group": np.asarray(grp_l), "seq": np.asarray(unit_l), "split": np.asarray(split_l),
    }, {"e_true": np.asarray(e_occ_l, dtype=bool), "prior_steady": np.asarray(prior_l, dtype=bool)}


def eval_jta228_pcr6(dt: dict, bt: dict, device: torch.device, epochs: int = 28) -> dict:
    n = len(dt["history"])
    sp = dt["split"]
    tr, te = np.flatnonzero(sp == "train"), np.flatnonzero(sp == "test")
    gd = {k: dt[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask", "jac")}
    gd["obs_dt"] = torch.full((n, 1), 0.4, dtype=torch.float64, device=device)
    gd["fut_s"] = torch.arange(1, 9, dtype=torch.float64, device=device)[None].expand(n, -1) * 0.4
    ya_t, va_t = torch.from_numpy(dt["y_act"]).to(device), torch.from_numpy(dt["valid_act"]).to(device)
    pw = (((~ya_t[tr]) & va_t[tr]).sum(0).float().clamp_min(1.0) / (ya_t[tr] & va_t[tr]).sum(0).float().clamp_min(1.0)).clamp(1.0, 12.0)
    with torch.inference_mode():
        sc_j = compute_split_anatomical_covisibility(dt["kpts"].to(device), dt["bbox"].to(device), gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])
    arms = (("PCR6_M0", False, False, True), ("PCR6_M1", True, False, True), ("PCR6_M2b", False, True, True), ("PCR6_NoRayGain", True, True, False), ("PCR6_Full", True, True, True))
    err_te = {a[0]: np.zeros((len(SEEDS), len(te), 6), dtype=np.float64) for a in arms}
    ht_np, tt_np = dt["history"].numpy(), dt["truth"].numpy()
    cv_te = ((ht_np[te, 1:2] - ht_np[te, 0:1]) / 0.4) * (np.arange(1, 9)[None, :, None] * 0.4)
    err_cv = horizon_and_post_onset_errors(cv_te, tt_np[te], dt["onset"][te], dt=0.4)
    w_one = torch.ones(n, dtype=torch.float64, device=device)
    te_g = torch.from_numpy(te).to(device)
    for si, seed in enumerate(SEEDS):
        for ai, (nm, up, un, ur) in enumerate(arms):
            torch.manual_seed(seed + ai * 131)
            net = O2PassivityRay6SlotNet(up, un, ur).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1.8e-3, weight_decay=1.5e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            rng = np.random.default_rng(seed + 17)
            for _ in range(epochs):
                perm = rng.permutation(tr)
                for st in range(0, len(perm), 256):
                    bt_i = torch.from_numpy(perm[st : st + 256]).to(device)
                    sc_b = {k: v[bt_i] for k, v in sc_j.items()}
                    o = net(gd["history"][bt_i], gd["bio_even"][bt_i], gd["pose_vec_world"][bt_i], gd["signed_knee"][bt_i], gd["quality"][bt_i], gd["m_pose"][bt_i], sc_b, gd["jac"][bt_i], None, None, gd["edges"][bt_i], gd["is_car"][bt_i], gd["nbr_mask"][bt_i], gd["obs_dt"][bt_i], gd["fut_s"][bt_i])
                    loss = ekr6_decoupled_slot0_and_maneuver_loss(o, gd["truth"][bt_i], gd["history"][bt_i], w_one[bt_i], ya_t[bt_i], va_t[bt_i], pw)
                    if loss is not None:
                        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                sch.step()
            net.eval()
            with torch.inference_mode():
                sc_t = {k: v[te_g] for k, v in sc_j.items()}
                p0 = net(gd["history"][te_g], gd["bio_even"][te_g], gd["pose_vec_world"][te_g], gd["signed_knee"][te_g], gd["quality"][te_g], gd["m_pose"][te_g], sc_t, gd["jac"][te_g], None, None, gd["edges"][te_g], gd["is_car"][te_g], gd["nbr_mask"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g])["paths"][:, 0].cpu().numpy()
                err_te[nm][si] = horizon_and_post_onset_errors(p0, tt_np[te], dt["onset"][te], dt=0.4)
    em = {k: v.mean(0) for k, v in err_te.items()}
    disp_te = np.linalg.norm(ht_np[te, 1] - ht_np[te, 0], axis=-1)
    seq_te = dt["seq"][te]
    e_te = bt["e_true"][te]
    strata = {"official_locked_test_all": np.ones(len(te), dtype=bool), "official_locked_test_true_emergence": e_te, "official_locked_test_emergence_lowdisp_lt0p5m": e_te & (disp_te < 0.50)}
    out = {}
    for sk, sm in strata.items():
        if not sm.any():
            continue
        mods = {"Last2_CV": {"ade_m": float(err_cv[sm, 0].mean()), "fde_m": float(err_cv[sm, 1].mean())}}
        for nm, arr in em.items():
            mods[nm] = {"ade_m": float(arr[sm, 0].mean()), "fde_m": float(arr[sm, 1].mean())}
        out[sk] = {
            "n_windows": int(sm.sum()), "n_seqs": int(len(set(seq_te[sm].tolist()))), "models": mods,
            "paired_seq_ci": {
                "pose_effect_M1_minus_M0": _pooled_clip_bootstrap_ci(em["PCR6_M1"][sm, :2] - em["PCR6_M0"][sm, :2], seq_te[sm]),
                "ray_gain_Full_minus_NoRay": _pooled_clip_bootstrap_ci(em["PCR6_Full"][sm, :2] - em["PCR6_NoRayGain"][sm, :2], seq_te[sm]),
                "Full_minus_CV": _pooled_clip_bootstrap_ci(em["PCR6_Full"][sm, :2] - err_cv[sm, :2], seq_te[sm]),
            },
        }
    return {"n_total": n, "n_test": len(te), "strata": out}


def eval_eth_ucy_pcr6(de: dict, be: dict, device: torch.device, epochs: int = 26) -> dict:
    n = len(de["history"])
    sc_arr, act_arr = de["scene"], de["actor"]
    gd = {k: de[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "is_car", "nbr_mask")}
    gd["edges"] = de["edges"][:, :, :8].to(device)
    gd["obs_dt"] = torch.full((n, 1), 0.4, dtype=torch.float64, device=device)
    gd["fut_s"] = torch.arange(1, 9, dtype=torch.float64, device=device)[None].expand(n, -1) * 0.4
    ya_t, va_t = torch.from_numpy(de["y_act"]).to(device), torch.from_numpy(de["valid_act"]).to(device)
    pw = torch.ones(5, device=device)
    he_np, te_np = de["history"].numpy(), de["truth"].numpy()
    cv_e = ((he_np[:, 1:2] - he_np[:, 0:1]) / 0.4) * (np.arange(1, 9)[None, :, None] * 0.4)
    err_cv = horizon_and_post_onset_errors(cv_e, te_np, de["onset"], dt=0.4)
    arms = (("PCR6_M0_ZeroPose", False, False), ("PCR6_M2b_Conflict_ZeroPose", False, True), ("PCR6_Full_ZeroPoseMask", True, True))
    err_a = {a[0]: np.zeros((len(SEEDS), n, 6), dtype=np.float64) for a in arms}
    max_zero_pose_swing = 0.0
    scenes = sorted(set(sc_arr.tolist()))
    for si, seed in enumerate(SEEDS):
        for sc in scenes:
            tr, te = np.flatnonzero(sc_arr != sc), np.flatnonzero(sc_arr == sc)
            g_tr = sc_arr[tr]
            ug = sorted(set(g_tr.tolist()))
            w_np = np.zeros(len(tr), dtype=np.float64)
            for g in ug:
                mg = g_tr == g
                w_np[mg] = len(tr) / (len(ug) * max(int(mg.sum()), 1))
            w_all = torch.zeros(n, dtype=torch.float64, device=device); w_all[torch.from_numpy(tr).to(device)] = torch.from_numpy(w_np).to(device)
            te_g = torch.from_numpy(te).to(device)
            for nm, up, un in arms:
                torch.manual_seed(seed + (101 if un else 0) + (37 if up else 0))
                net = O2PassivityRay6SlotNet(up, un, False).to(device)
                opt = torch.optim.AdamW(net.parameters(), lr=1.8e-3, weight_decay=1.5e-4)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
                rng = np.random.default_rng(seed + 31)
                for _ in range(epochs):
                    perm = rng.permutation(tr)
                    for st in range(0, len(perm), 256):
                        bt_i = torch.from_numpy(perm[st : st + 256]).to(device)
                        o = net(gd["history"][bt_i], gd["bio_even"][bt_i], gd["pose_vec_world"][bt_i], gd["signed_knee"][bt_i], gd["quality"][bt_i], gd["m_pose"][bt_i], None, None, None, None, gd["edges"][bt_i], gd["is_car"][bt_i], gd["nbr_mask"][bt_i], gd["obs_dt"][bt_i], gd["fut_s"][bt_i])
                        loss = ekr6_decoupled_slot0_and_maneuver_loss(o, gd["truth"][bt_i], gd["history"][bt_i], w_all[bt_i], ya_t[bt_i], va_t[bt_i], pw, act_weight=0.15)
                        if loss is not None:
                            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                    sch.step()
                net.eval()
                with torch.inference_mode():
                    p0 = net(gd["history"][te_g], gd["bio_even"][te_g], gd["pose_vec_world"][te_g], gd["signed_knee"][te_g], gd["quality"][te_g], gd["m_pose"][te_g], None, None, None, None, gd["edges"][te_g], gd["is_car"][te_g], gd["nbr_mask"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g])["paths"][:, 0].cpu().numpy()
                    err_a[nm][si, te] = horizon_and_post_onset_errors(p0, te_np[te], de["onset"][te], dt=0.4)
                    if si == 0 and up:
                        p_sw = net(gd["history"][te_g], torch.randn_like(gd["bio_even"][te_g]) * 4.0, torch.randn_like(gd["pose_vec_world"][te_g]) * 2.0, torch.randn_like(gd["signed_knee"][te_g]) * 3.0, torch.ones_like(gd["quality"][te_g]), gd["m_pose"][te_g], None, None, None, None, gd["edges"][te_g], gd["is_car"][te_g], gd["nbr_mask"][te_g], gd["obs_dt"][te_g], gd["fut_s"][te_g])["paths"][:, 0].cpu().numpy()
                        max_zero_pose_swing = max(max_zero_pose_swing, float(np.abs(p_sw - p0).max()))
    em = {k: v.mean(0) for k, v in err_a.items()}
    disp_e = np.linalg.norm(he_np[:, 1] - he_np[:, 0], axis=-1)
    strata = {"all_5scenes": np.ones(n, dtype=bool), "true_emergence_midclip": be["e_true"], "true_emergence_lowdisp_lt0p5m": be["e_true"] & (disp_e < 0.50)}
    out = {}
    for sk, sm in strata.items():
        if not sm.any():
            continue
        gs = [g for g in scenes if np.any(sm & (sc_arr == g))]
        mods = {"Last2_CV": {"ade_5scene_m": float(np.mean([err_cv[sm & (sc_arr == g), 0].mean() for g in gs])), "fde_5scene_m": float(np.mean([err_cv[sm & (sc_arr == g), 1].mean() for g in gs])), "ade_pool_m": float(err_cv[sm, 0].mean()), "fde_pool_m": float(err_cv[sm, 1].mean())}}
        for nm, arr in em.items():
            mods[nm] = {"ade_5scene_m": float(np.mean([arr[sm & (sc_arr == g), 0].mean() for g in gs])), "fde_5scene_m": float(np.mean([arr[sm & (sc_arr == g), 1].mean() for g in gs])), "ade_pool_m": float(arr[sm, 0].mean()), "fde_pool_m": float(arr[sm, 1].mean())}
        out[sk] = {"n_windows": int(sm.sum()), "models": mods, "paired_m2b_minus_CV_5scene": safe_site_clip_ci(em["PCR6_M2b_Conflict_ZeroPose"][sm, :2] - err_cv[sm, :2], sc_arr[sm], act_arr[sm]), "paired_m2b_minus_m0_5scene": safe_site_clip_ci(em["PCR6_M2b_Conflict_ZeroPose"][sm, :2] - em["PCR6_M0_ZeroPose"][sm, :2], sc_arr[sm], act_arr[sm])}
    return {"n_windows": n, "zero_pose_max_swing_m": max_zero_pose_swing, "strata": out}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", type=Path, default=Path("/tmp/w30_jta_eth_scratch"))
    ap.add_argument("--zip-path", type=Path, default=Path("wave30_jta228_and_eth_ucy_pcr6.zip"))
    args = ap.parse_args()
    t0 = time.perf_counter()
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    st_zip = args.scratch_dir / "st_releases.zip"
    if not st_zip.exists():
        _download_verified_zip(ST_RELEASE_URL, st_zip)
    dt, bt = load_jta228_with_ray_jacobian(st_zip, max_train_files=80)
    jta_r = eval_jta228_pcr6(dt, bt, dev)
    de, be = load_eth_ucy_5scene_emergence(args.scratch_dir)
    eth_r = eval_eth_ucy_pcr6(de, be, dev)
    summary = {"wave": "wave30_jta228_and_eth_ucy_pcr6_5seed", "device": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU", "elapsed_s": float(time.perf_counter() - t0), "jta228_native_emergence": jta_r, "eth_ucy_5scene_lodo": eth_r}
    raw_b = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    sha_b = (json.dumps({"summary.json": hashlib.sha256(raw_b).hexdigest()}, indent=2) + "\n").encode("utf-8")
    args.zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary.json", raw_b); zf.writestr("sha256.json", sha_b)
    print(f"Saved {args.zip_path} ({args.zip_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
