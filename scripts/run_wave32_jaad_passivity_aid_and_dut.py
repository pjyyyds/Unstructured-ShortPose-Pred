"""Wave 32B: JAAD 2.0 Passivity-AID Scale-Ray Trajectory & Zero-Shot DUT (3,066) Vehicle-Corridor CPA Transfer (5 Seeds)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.run_ppt_mainline_o2_m0_m3_and_fixed_conformal import load_ppt_cohort_with_causal_maps
from scripts.run_wave18_conflict_gated_interaction_5seed import _loc_bootstrap_ci
from scripts.run_wave19_dut_imptc_conflict_and_conformal_5seed import (
    ROT5,
    _eval_zero_retrain_conformal,
    load_dut_graph_cohort,
)
from scripts.run_wave23_jaad_autopose_and_isofpr_leadtime import SEEDS, _jaad_post_onset_err
from scripts.run_wave26_jaad_full17_reappear_and_conformal_fpr import build_jaad2_full17_cohorts
from src.metrics.metrics_and_stats import _binary_average_precision
from src.models.aid_vccpa_pcr6 import O2AIDPoseVehicleCPAPassivityRay6SlotNet
from src.models.emergence_kalman_residual_6slot import (
    compute_split_anatomical_covisibility,
    ekr6_decoupled_slot0_and_maneuver_loss,
)
from src.models.passivity_ray_pcr6 import O2PassivityRay6SlotNet
from src.models.ray_kalman_and_cusum import anisotropic_ray_kalman_filter, calibrate_ray_kalman_params


class JAADPassivityAIDScaleRayNet(nn.Module):
    """JAAD 2.0 Anisotropic Scale-Ray PJ-IAKF + Speed-Proportional Passivity & Pose-Innovation Gate (J32)."""

    def __init__(
        self,
        d_pose: int,
        d_q: int,
        use_pose: bool,
        use_veh: bool,
        ray_cfg: dict[str, float],
        use_passivity: bool = True,
        use_aid_pose: bool = True,
    ) -> None:
        super().__init__()
        self.use_pose = use_pose
        self.use_veh = use_veh
        self.ray_cfg = ray_cfg
        self.use_passivity = bool(use_passivity)
        self.use_aid_pose = bool(use_aid_pose)
        self.mot_gru = nn.GRU(4, 48, batch_first=True)
        self.ray_mlp = nn.Sequential(nn.Linear(4, 24), nn.SiLU(), nn.Linear(24, 48))
        d_in = 48
        if use_pose:
            self.pose_gru = nn.GRU(d_pose, 32, batch_first=True)
            self.dpose_mlp = nn.Sequential(nn.Linear(2 * d_pose, 32), nn.SiLU(), nn.Linear(32, 32))
            self.q_w_raw = nn.Parameter(torch.full((1, d_q), 0.70))
            self.q_b = nn.Parameter(torch.tensor([-0.15]))
            d_in += 32
        if use_veh:
            self.veh_gru = nn.GRU(3, 16, batch_first=True)
            d_in += 16
        self.slot0_knots = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, 32), nn.SiLU(), nn.Linear(32, 3 * 2))
        nn.init.zeros_(self.slot0_knots[-1].weight)
        nn.init.zeros_(self.slot0_knots[-1].bias)
        self.multi_res = nn.Linear(d_in, 3 * 20 * 2)
        nn.init.normal_(self.multi_res.weight, std=0.01)
        nn.init.zeros_(self.multi_res.bias)
        self.mode_lg = nn.Linear(d_in, 4)
        self.act_head = nn.Sequential(nn.Linear(d_in, 48), nn.SiLU(), nn.Linear(48, 4))

    def forward(
        self,
        hist: torch.Tensor,
        pose5: torch.Tensor,
        q_vec: torch.Tensor,
        veh5: torch.Tensor,
        jac: torch.Tensor,
        bh_rel: torch.Tensor,
        ank_c: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz = hist.size(0)
        dt_s = torch.full((bsz, 4), 0.1, dtype=torch.float64, device=hist.device)
        kf = anisotropic_ray_kalman_filter(hist, dt_s, jac, bh_rel, ank_c, **self.ray_cfg)
        dp0 = kf["p_filt"] - hist[:, -1].double()
        v_f = kf["v_filt"]
        v_spd = torch.linalg.vector_norm(v_f, dim=-1)
        pl = torch.linalg.vector_norm(hist[:, 1:] - hist[:, :-1], dim=-1).sum(dim=-1).double()
        ch = torch.linalg.vector_norm(hist[:, -1] - hist[:, 0], dim=-1).double()

        vel = torch.cat((torch.zeros_like(hist[:, :1]), (hist[:, 1:] - hist[:, :-1]) / 0.1), dim=1)
        _, hm = self.mot_gru(torch.cat((hist, vel), dim=-1).float())
        r_aux = torch.stack((pl, ch, v_spd, kf["P_vv"][:, 1, 1].clamp_min(0.0).sqrt()), dim=-1).float()
        feats = [hm[0] + self.ray_mlp(r_aux)]
        if self.use_pose:
            _, hp = self.pose_gru(pose5)
            d40, d43 = pose5[:, -1] - pose5[:, 0], pose5[:, -1] - pose5[:, -2]
            dp = torch.cat((d40, d43), dim=-1)
            gq = torch.sigmoid(F.linear(q_vec.clamp(0.0, 1.5), F.softplus(self.q_w_raw), self.q_b))
            if self.use_aid_pose:
                in_sq = (torch.linalg.vector_norm(d40, dim=-1) / 0.35).square() + (torch.linalg.vector_norm(d43, dim=-1) / 0.22).square()
                a_p = (0.18 + 0.82 * torch.tanh(in_sq))[:, None]
            else:
                a_p = 1.0
            feats.append((gq * a_p) * (hp[0] + self.dpose_mlp(dp)))
        if self.use_veh:
            _, hv = self.veh_gru(veh5)
            feats.append(hv[0])
        ctx = torch.cat(feats, dim=-1)

        t_s = torch.arange(1, 21, dtype=torch.float64, device=hist.device)[None, :] * 0.1
        kn_idx = ((t_s / 2.0) * 3.0 - 1e-9).floor().long().clamp(0, 2)
        kn_ph = ((t_s / 2.0) * 3.0 - kn_idx.double())[:, :, None]
        bi = torch.arange(bsz, device=hist.device)[:, None]

        mob_last = torch.tanh((v_spd / 0.18) ** 2)
        if self.use_passivity:
            r_cap = (0.34 * v_spd.clamp_max(1.20) * 2.0) * mob_last
        else:
            r_cap = (0.14 + 0.50 * torch.tanh(v_spd / 0.50)) * mob_last
        aniso_w = hist.new_tensor([[[0.75, 1.35]]], dtype=torch.float64)
        k0 = r_cap[:, None, None] * aniso_w * torch.tanh(self.slot0_knots(ctx).double().view(bsz, 3, 2))
        res0 = torch.cat((torch.zeros((bsz, 1, 2), dtype=torch.float64, device=hist.device), k0), dim=1)
        ramp_t = ((t_s / 2.0).clamp(0.0, 1.0) ** 1.45)[:, :, None]
        delta0 = (res0[bi, kn_idx] * (1.0 - kn_ph) + res0[bi, kn_idx + 1] * kn_ph) * ramp_t
        base0 = dp0[:, None, :] + v_f[:, None, :] * t_s[:, :, None]
        if self.use_passivity:
            u_v = v_f / v_spd.clamp_min(1e-6)[:, None]
            has_v = (v_spd > 0.04)[:, None, None]
            proj = (delta0 * u_v[:, None, :]).sum(dim=-1, keepdim=True)
            excess_back = F.relu(-(v_spd[:, None, None] * t_s[:, :, None] + proj))
            delta0 = delta0 + torch.where(has_v, excess_back * u_v[:, None, :], 0.0)
        slot0 = base0 + delta0
        m_res = self.multi_res(ctx.detach()).view(bsz, 3, 20, 2).double()
        stop_anc = dp0[:, None, :] + v_f[:, None, :] * (0.45 * (1.0 - torch.exp(-t_s[:, :, None] / 0.45)))
        p4 = torch.stack((slot0, base0 + m_res[:, 0], base0 + mob_last[:, None, None] * m_res[:, 1], stop_anc + 0.3 * m_res[:, 2]), dim=1)
        return {"paths": p4, "logits": self.mode_lg(ctx), "act_logits": self.act_head(ctx)}


def eval_jaad_wave32_passivity_aid_5seed(jd: dict, seeds: list[int], device: torch.device) -> dict:
    sp = jd["split"]
    tr, va, te = np.flatnonzero(sp == "train"), np.flatnonzero(sp == "val"), np.flatnonzero(sp == "test")
    trva = np.concatenate([tr, va])
    n = len(sp)
    ht, tt = torch.from_numpy(jd["hist"]).to(device), torch.from_numpy(jd["truth"]).to(device)
    dt_all = torch.full((n, 4), 0.1, dtype=torch.float64, device=device)
    ft_all = torch.arange(1, 21, dtype=torch.float64, device=device)[None].expand(n, -1) * 0.1
    jac = torch.zeros((n, 5, 2, 2), dtype=torch.float64, device=device)
    jac[:, :, 0, 0] = 0.010; jac[:, :, 1, 1] = 0.028
    bh_rel = 100.0 + torch.cumsum(torch.from_numpy(jd["veh5"][:, :, 1]).double().to(device) * 10.0, dim=1)
    ank_c = torch.from_numpy(jd["auto_q4"][:, 1:2]).double().expand(n, 5).to(device)
    trva_g, tr_t, va_t, te_t = (torch.from_numpy(x).to(device) for x in (trva, tr, va, te))
    rcfg = calibrate_ray_kalman_params(ht[trva_g], dt_all[trva_g], ft_all[trva_g], tt[trva_g], jac_src=jac[trva_g], bbox_h_src=bh_rel[trva_g], ank_conf_src=ank_c[trva_g], d_ref=0.25)

    t_s = np.arange(1, 21, dtype=np.float64)[None, :, None] * 0.1
    cv_all = ((jd["hist"][:, -1:] - jd["hist"][:, -2:-1]) / 0.1) * t_s
    err_cv = _jaad_post_onset_err(cv_all[te], jd["truth"][te], jd["onset"][te])
    with torch.inference_mode():
        ork = anisotropic_ray_kalman_filter(ht[te_t], dt_all[te_t], jac[te_t], bh_rel[te_t], ank_c[te_t], **rcfg)
        prk = (ork["p_filt"] - ht[te_t, -1]).cpu().numpy()[:, None, :] + ork["v_filt"].cpu().numpy()[:, None, :] * t_s
    err_rk = _jaad_post_onset_err(prk, jd["truth"][te], jd["onset"][te])

    vt = torch.from_numpy(jd["veh5"]).to(device)
    yat, vat = torch.from_numpy(jd["y_act"]).to(device), torch.from_numpy(jd["v_act"]).to(device)
    pw_c = ((vat[tr].float().sum(0) - yat[tr].float().sum(0)) / yat[tr].float().sum(0).clamp_min(1.0)).clamp(1.0, 12.0)

    arms = [
        ("J28_AutoPose17_Veh_Base", jd["auto_pose20"], jd["auto_q4"], True, True, False, False),
        ("J32_Passivity_RawPose_Veh", jd["auto_pose20"], jd["auto_q4"], True, True, True, False),
        ("J32_Passivity_M2_NoPose_Veh", jd["auto_pose20"], jd["auto_q4"], False, True, True, True),
        ("J32_PassivityAID_NoVeh", jd["auto_pose20"], jd["auto_q4"], True, False, True, True),
        ("J32_PassivityAID_Full_Veh", jd["auto_pose20"], jd["auto_q4"], True, True, True, True),
        ("J32_PassivityAID_Human_Veh", jd["human_attr5"], np.ones((n, 2), dtype=np.float32), True, True, True, True),
    ]
    err_s = {nm: np.zeros((len(seeds), len(te), 4), dtype=np.float64) for nm, *_ in arms}
    for si, seed in enumerate(seeds):
        for nm, p_arr, q_arr, up, uv, upass, uaid in arms:
            pt, qt = torch.from_numpy(p_arr).to(device), torch.from_numpy(q_arr).to(device)
            torch.manual_seed(seed + 37)
            net = JAADPassivityAIDScaleRayNet(p_arr.shape[-1], q_arr.shape[-1], up, uv, rcfg, use_passivity=upass, use_aid_pose=uaid).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=2.2e-3, weight_decay=2.5e-4)
            gen = torch.Generator().manual_seed(seed + 149)
            best_sd, best_vl = None, 1e9
            for _ in range(30):
                net.train()
                for b in torch.randperm(len(tr_t), generator=gen).split(64):
                    ib = tr_t[b.to(device)]
                    opt.zero_grad(set_to_none=True)
                    o = net(ht[ib], pt[ib], qt[ib], vt[ib], jac[ib], bh_rel[ib], ank_c[ib])
                    d_k = torch.linalg.vector_norm(o["paths"] - tt[ib][:, None], dim=-1)
                    l0 = (torch.sqrt(d_k[:, 0].square() + 0.0025) - 0.05).mean()
                    lm = d_k[:, 1:].mean(dim=-1).amin(dim=1).mean()
                    bce = F.binary_cross_entropy_with_logits(o["act_logits"], yat[ib].float(), pos_weight=pw_c, reduction="none")
                    lac = ((bce * vat[ib].float()).sum(1) / vat[ib].float().sum(1).clamp_min(1.0)).mean().double()
                    (l0 + 0.35 * lm + 0.25 * lac).backward()
                    opt.step()
                net.eval()
                with torch.inference_mode():
                    vl = float(torch.linalg.vector_norm(net(ht[va_t], pt[va_t], qt[va_t], vt[va_t], jac[va_t], bh_rel[va_t], ank_c[va_t])["paths"][:, 0] - tt[va_t], dim=-1).mean().item())
                    if vl < best_vl:
                        best_vl = vl; best_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if best_sd is not None:
                net.load_state_dict(best_sd)
            net.eval()
            with torch.inference_mode():
                otf = net(ht[te_t], pt[te_t], qt[te_t], vt[te_t], jac[te_t], bh_rel[te_t], ank_c[te_t])
                err_s[nm][si] = _jaad_post_onset_err(otf["paths"][:, 0].cpu().numpy(), jd["truth"][te], jd["onset"][te])
        print(f"[Wave 32B JAAD] Finished seed={seed} ({si+1}/{len(seeds)})", flush=True)

    em = {nm: err_s[nm].mean(axis=0) for nm, *_ in arms}
    v_te = jd["vid"][te]
    strata = {"all_locked_test_953": np.ones(len(te), dtype=bool), "strict_5frame_deoccluded_168": jd["strict_5f_deocc"][te], "strict_5f_deocc_lowdisp_lt0p25_bbox_h_84": jd["strict_deocc_lowdisp_lt0p25_bh"][te]}
    _r4 = lambda a4, m: {"ade_2s": float(a4[m].mean(0)[0]), "fde_2s": float(a4[m].mean(0)[1]), "post_0p5s": float(a4[m].mean(0)[2]), "post_1p0s": float(a4[m].mean(0)[3])}
    st_out = {}
    for sk, sm in strata.items():
        st_out[sk] = {
            "n_windows": int(sm.sum()),
            "n_videos": len(set(v_te[sm].tolist())),
            "models": {"Last2_CV": _r4(err_cv, sm), "AnisoScaleRay_KinOnly": _r4(err_rk, sm), **{nm: _r4(em[nm], sm) for nm, *_ in arms}},
            "paired_video_ci": {
                "j32_full_minus_CV": _loc_bootstrap_ci(em["J32_PassivityAID_Full_Veh"][sm, :2] - err_cv[sm, :2], v_te[sm]),
                "j32_full_minus_j28_base": _loc_bootstrap_ci(em["J32_PassivityAID_Full_Veh"][sm, :2] - em["J28_AutoPose17_Veh_Base"][sm, :2], v_te[sm]),
                "j32_passivity_minus_j28": _loc_bootstrap_ci(em["J32_Passivity_RawPose_Veh"][sm, :2] - em["J28_AutoPose17_Veh_Base"][sm, :2], v_te[sm]),
                "j32_aid_minus_rawpose": _loc_bootstrap_ci(em["J32_PassivityAID_Full_Veh"][sm, :2] - em["J32_Passivity_RawPose_Veh"][sm, :2], v_te[sm]),
                "j32_autopose17_minus_m2_veh": _loc_bootstrap_ci(em["J32_PassivityAID_Full_Veh"][sm, :2] - em["J32_Passivity_M2_NoPose_Veh"][sm, :2], v_te[sm]),
            },
        }
    return {"calibrated_scale_ray_params": rcfg, "test_strata": st_out}


def run_dut_zeroshot_aid_vccpa(
    meta_dir: Path,
    pose_npz: Path,
    joint_zip: Path,
    causal_map_bin: Path,
    dut_zip: Path,
    device: torch.device,
    epochs: int = 30,
) -> dict:
    dp = load_ppt_cohort_with_causal_maps(meta_dir, pose_npz, joint_zip, causal_map_bin)
    np_w = len(dp["history"])
    gd = {k: dp[k].to(device) for k in ("history", "truth", "bio_even", "pose_vec_world", "signed_knee", "quality", "m_pose", "edges", "is_car", "nbr_mask")}
    gd["obs_dt"] = torch.full((np_w, 4), 0.1, dtype=torch.float64, device=device)
    gd["fut_s"] = torch.arange(1, 31, dtype=torch.float64, device=device)[None].expand(np_w, -1) * 0.1
    ya_z = torch.zeros((np_w, 5), dtype=torch.bool, device=device); ya_z[:, 4] = True
    va_z, pw_z = torch.ones((np_w, 5), dtype=torch.bool, device=device), torch.ones(5, device=device)
    with torch.inference_mode():
        sc_p = compute_split_anatomical_covisibility(None, None, gd["bio_even"], gd["pose_vec_world"], gd["signed_knee"], gd["quality"])

    dut = load_dut_graph_cohort(dut_zip)
    nd = len(dut["history"])
    hd, odd, fsd = torch.from_numpy(dut["history"]).to(device), torch.from_numpy(dut["obs_dt"]).to(device), torch.from_numpy(dut["fut_s"]).to(device)
    edd, icd, nmd = torch.from_numpy(dut["edges"][:, :, :8]).to(device), torch.from_numpy(dut["is_car"]).to(device), torch.from_numpy(dut["nbr_mask"]).to(device)
    be_d, pv_d = torch.zeros((nd, 5, 11), device=device), torch.zeros((nd, 5, 2, 2), dtype=torch.float64, device=device)
    sk_d, qv_d, mp_d = torch.zeros((nd, 5, 1), device=device), torch.zeros((nd, 4), device=device), torch.zeros(nd, device=device)

    g_tr = dp["site"]
    ug = sorted(set(g_tr.tolist()))
    w_np = np.zeros(np_w, dtype=np.float64)
    for g in ug:
        mg = g_tr == g; w_np[mg] = np_w / (len(ug) * max(int(mg.sum()), 1))
    w_all = torch.from_numpy(w_np).to(device)
    tr_all = np.arange(np_w)

    arms_d = (
        ("VCCPA_M0_ZeroShot", O2AIDPoseVehicleCPAPassivityRay6SlotNet, False),
        ("PCR6_M2b_Radial_ZeroShot", O2PassivityRay6SlotNet, True),
        ("AID_VCCPA_M2b_ZeroShot", O2AIDPoseVehicleCPAPassivityRay6SlotNet, True),
    )
    err_d = {nm: np.zeros((len(SEEDS), nd, 2), dtype=np.float64) for nm, *_ in arms_d}
    tubes_d = {nm: np.zeros((len(SEEDS), nd, 2), dtype=np.float64) for nm, *_ in arms_d}
    max_pose_swing, max_o2_err = 0.0, 0.0
    for si, seed in enumerate(SEEDS):
        for nm, cls_n, u_nbr in arms_d:
            torch.manual_seed(seed + (211 if u_nbr else 0))
            net = cls_n(use_pose=True, use_interaction=u_nbr, use_ray_aniso_gain=False).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1.8e-3, weight_decay=1.5e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
            rng = np.random.default_rng(seed + 55)
            for _ in range(epochs):
                perm = rng.permutation(tr_all)
                for st in range(0, np_w, 128):
                    bt = torch.from_numpy(perm[st : st + 128]).to(device)
                    sc_b = {k: v[bt] for k, v in sc_p.items()}
                    o = net(gd["history"][bt], gd["bio_even"][bt], gd["pose_vec_world"][bt], gd["signed_knee"][bt], gd["quality"][bt], gd["m_pose"][bt], sc_b, None, None, None, gd["edges"][bt], gd["is_car"][bt], gd["nbr_mask"][bt], gd["obs_dt"][bt], gd["fut_s"][bt])
                    loss = ekr6_decoupled_slot0_and_maneuver_loss(o, gd["truth"][bt], gd["history"][bt], w_all[bt], ya_z[bt], va_z[bt], pw_z, act_weight=0.0)
                    if loss is not None:
                        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                sch.step()
            net.eval()
            with torch.inference_mode():
                p6 = net(hd, be_d, pv_d, sk_d, qv_d, mp_d, None, None, None, None, edd, icd, nmd, odd, fsd)["paths"].cpu().numpy()
                pd = p6[:, 0]
                dd = np.linalg.norm(pd - dut["truth"], axis=-1)
                du6 = np.linalg.norm(p6 - dut["truth"][:, None], axis=-1).min(axis=1).max(axis=1)
                err_d[nm][si] = np.column_stack((dd.mean(1), dd[:, -1]))
                tubes_d[nm][si] = np.column_stack((dd.max(1), du6))
                if si == 0 and nm == "AID_VCCPA_M2b_ZeroShot":
                    psw = net(hd, torch.randn_like(be_d) * 4.0, torch.randn_like(pv_d) * 2.0, torch.randn_like(sk_d) * 3.0, torch.ones_like(qv_d), mp_d, None, None, None, None, edd, icd, nmd, odd, fsd)["paths"][:, 0].cpu().numpy()
                    max_pose_swing = float(np.abs(psw - pd).max())
                    for _, rm in ROT5:
                        rt = torch.from_numpy(rm).to(device)
                        ed_r = edd.clone(); ed_r[:, :, 0:2] = (edd[:, :, 0:2].double() @ rt.T).float(); ed_r[:, :, 2:4] = (edd[:, :, 2:4].double() @ rt.T).float()
                        pr = net(hd @ rt.T, be_d, pv_d, sk_d, qv_d, mp_d, None, None, None, None, ed_r, icd, nmd, odd, fsd)["paths"][:, 0].cpu().numpy()
                        max_o2_err = max(max_o2_err, float(np.abs(pd @ rm.T - pr).max()))
        print(f"[Wave 32B DUT] Finished seed={seed} ({si+1}/{len(SEEDS)})", flush=True)

    em = {nm: v.mean(0) for nm, v in err_d.items()}
    ecv, grp_d = dut["cv_err"], dut["group"]
    pl_d = np.linalg.norm(np.diff(dut["history"], axis=1), axis=-1).sum(axis=1)
    car_app = ((dut["nbr_mask"] * dut["is_car"] * (dut["edges"][:, :, 5] > 0.20)).max(axis=1)) > 0.5
    strata_d = {"all_3066": np.ones(nd, dtype=bool), "car_approaching": car_app, "lowdisp_lt0p5m": pl_d < 0.50}
    out_d = {}
    for sk, sm in strata_d.items():
        if sm.any():
            out_d[sk] = {
                "n_windows": int(sm.sum()),
                "Last2_CV": {"ade_m": float(ecv[sm, 0].mean()), "fde_m": float(ecv[sm, 1].mean())},
                **{nm: {"ade_m": float(em[nm][sm, 0].mean()), "fde_m": float(em[nm][sm, 1].mean())} for nm in em},
                "paired_aid_vccpa_minus_CV": _loc_bootstrap_ci(em["AID_VCCPA_M2b_ZeroShot"][sm] - ecv[sm], grp_d[sm]),
                "paired_aid_vccpa_minus_m0": _loc_bootstrap_ci(em["AID_VCCPA_M2b_ZeroShot"][sm] - em["VCCPA_M0_ZeroShot"][sm], grp_d[sm]),
                "paired_aid_vccpa_minus_pcr6_radial": _loc_bootstrap_ci(em["AID_VCCPA_M2b_ZeroShot"][sm] - em["PCR6_M2b_Radial_ZeroShot"][sm], grp_d[sm]),
            }
    conf_d = _eval_zero_retrain_conformal(tubes_d, dut["cv_tube"], grp_d)
    return {"zero_pose_5axis_max_swing_m": max_pose_swing, "o2_5angle_equivariance_max_err_m": max_o2_err, "strata": out_d, "conformal_72pairs": conf_d}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scratch-dir", type=Path, required=True)
    ap.add_argument("--meta-dir", type=Path, required=True)
    ap.add_argument("--pose-npz", type=Path, required=True)
    ap.add_argument("--joint-zip", type=Path, required=True)
    ap.add_argument("--causal-map-bin", type=Path, required=True)
    ap.add_argument("--dut-zip", type=Path, required=True)
    ap.add_argument("--zip-path", type=Path, default=Path("wave32_jaad_passivity_aid_and_dut.zip"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    if not torch.cuda.is_available():
        torch.set_num_threads(4)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    traj_ds, _ = build_jaad2_full17_cohorts(args.scratch_dir)
    print(f"[Wave 32B] Built JAAD 2.0 cohort on {device} in {time.perf_counter()-t0:.1f}s", flush=True)
    res_jaad = eval_jaad_wave32_passivity_aid_5seed(traj_ds, list(SEEDS), device)
    res_dut = run_dut_zeroshot_aid_vccpa(args.meta_dir, args.pose_npz, args.joint_zip, args.causal_map_bin, args.dut_zip, device)

    summary = {
        "wave": "wave32_jaad_passivity_aid_and_dut_zeroshot_5seed",
        "jaad2_passivity_aid_scale_ray_5seed": res_jaad,
        "dut_3066_zeroshot_aid_vccpa_5seed": res_dut,
    }
    raw_b = (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8")
    sha_b = (json.dumps({"summary.json": hashlib.sha256(raw_b).hexdigest()}, indent=2) + "\n").encode("utf-8")
    args.zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("summary.json", raw_b); zf.writestr("sha256.json", sha_b)
    print(f"Saved {args.zip_path} ({args.zip_path.stat().st_size} bytes)", flush=True)


if __name__ == "__main__":
    main()
