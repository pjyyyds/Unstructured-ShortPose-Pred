"""Wave 38B: Zero-Label Unlabeled Camera-Stream Threshold Alignment & Fisheye Off-Axis Pose Gate for Dashcam."""
from __future__ import annotations

import numpy as np
import torch


def compute_fisheye_eccentricity_pose_gate(
    boxes5: np.ndarray | torch.Tensor,
    img_width: float | None = None,
    e_free: float = 0.42,
    e_span: float = 0.42,
    min_gate: float = 0.05,
) -> np.ndarray | torch.Tensor:
    """Attenuate barrel-distorted peripheral 2D skeleton residuals near wide-angle dashcam borders (zero GT!)."""
    is_torch = isinstance(boxes5, torch.Tensor)
    b = boxes5.detach().cpu().numpy() if is_torch else np.asarray(boxes5, dtype=np.float64)
    fcx = b[:, -1, 0].astype(np.float64)
    bw = np.maximum(b[:, -1, 2].astype(np.float64), 4.0)
    bh = np.maximum(b[:, -1, 3].astype(np.float64), 12.0)
    if img_width is None:
        mx = float(np.max(fcx + 0.5 * bw)) if len(fcx) > 0 else 1920.0
        w_img = 1920.0 if mx > 1320.0 else (1280.0 if mx > 760.0 else 1920.0)
    else:
        w_img = float(img_width)
    ecc = np.abs(fcx - 0.5 * w_img) / max(0.5 * w_img, 1.0)
    over = np.clip((ecc - float(e_free)) / max(float(e_span), 0.05), 0.0, 1.0)
    ar_pen = np.clip((bw / bh - 0.58) / 0.35, 0.0, 1.0)
    gate = np.clip((1.0 - over ** 2) * (1.0 - 0.55 * ar_pen), float(min_gate), 1.0)
    if is_torch:
        return torch.from_numpy(gate.astype(np.float32)).to(boxes5.device)
    return gate


def _observable_steady_masks(kin: np.ndarray, cam_vis: np.ndarray) -> list[np.ndarray]:
    """Purely observable (zero GT!) steady background masks per class [Start, Stop, Cross] from 5-frame bbox kinematics."""
    vis = np.asarray(cam_vis, dtype=bool)
    spd = np.median(kin[:, 1:, 4], axis=1).astype(np.float64)
    d_spd = np.abs(kin[:, -1, 4] - kin[:, 1, 4]).astype(np.float64)
    steady = vis & (d_spd <= np.quantile(d_spd[vis], 0.75) if np.any(vis) else True)
    m_start = steady & (spd <= 0.75)
    m_stop = steady & (spd >= 0.22)
    m_cross = steady
    out = []
    for m in (m_start, m_stop, m_cross):
        out.append(m if int(m.sum()) >= 25 else (vis if int(vis.sum()) >= 25 else np.ones(len(kin), dtype=bool)))
    return out


def _robust_loc_scale(vals: np.ndarray) -> tuple[float, float]:
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    iqr = float(np.quantile(vals, 0.75) - np.quantile(vals, 0.25)) / 1.349
    sd = max(mad, iqr, float(np.std(vals)) * 0.5, 0.20)
    return med, sd


def calibrate_unlabeled_camera_stream_thresholds(
    z_src_val: np.ndarray,
    src_val_locked_thr: np.ndarray,
    kin_src_val: np.ndarray,
    cam_vis_src_val: np.ndarray,
    z_tgt_all: np.ndarray,
    kin_tgt_all: np.ndarray,
    cam_vis_tgt_all: np.ndarray,
    vid_tgt_all: np.ndarray,
    blend_strength: float = 0.85,
) -> np.ndarray:
    """Video-OOF zero-label target-camera threshold alignment (reads ZERO target GT action or occ labels!).

    Returns per-sample aligned threshold array of shape (N_tgt, 3) where each video v's threshold is computed
    strictly from the unlabeled camera stream of OTHER target videos (v' != v) aligned to JAAD val's unlabeled stream.
    """
    src_masks = _observable_steady_masks(kin_src_val, cam_vis_src_val)
    src_stats = [_robust_loc_scale(z_src_val[src_masks[c], c]) for c in range(3)]
    k_src = [(float(src_val_locked_thr[c]) - src_stats[c][0]) / src_stats[c][1] for c in range(3)]
    p_ex_src = [float(np.clip((z_src_val[src_masks[c], c] >= float(src_val_locked_thr[c])).mean(), 0.015, 0.20)) for c in range(3)]

    vids = np.asarray(vid_tgt_all)
    uniq_v = sorted(set(vids.tolist()))
    thr_per_sample = np.repeat(np.asarray(src_val_locked_thr, dtype=np.float64)[None, :], len(z_tgt_all), axis=0)

    for v in uniq_v:
        cur = vids == v
        oth_idx = np.flatnonzero(~cur)
        if len(oth_idx) == 0:
            continue
        oth_masks = _observable_steady_masks(kin_tgt_all[oth_idx], cam_vis_tgt_all[oth_idx])
        z_oth = z_tgt_all[oth_idx]
        for c in range(3):
            m_c = oth_masks[c]
            tgt_v = z_oth[m_c, c] if int(m_c.sum()) >= 30 else z_oth[:, c]
            q_aligned = float(np.quantile(tgt_v, 1.0 - p_ex_src[c]))
            mu_t, sd_t = _robust_loc_scale(tgt_v)
            aligned_t = 0.80 * q_aligned + 0.20 * (mu_t + k_src[c] * sd_t)
            thr_per_sample[cur, c] = (1.0 - float(blend_strength)) * float(src_val_locked_thr[c]) + float(blend_strength) * aligned_t
    return thr_per_sample


def calibrate_causal_online_past5f_thresholds(
    z_src_val: np.ndarray,
    src_val_locked_thr: np.ndarray,
    kin_src_val: np.ndarray,
    cam_vis_src_val: np.ndarray,
    z_stream: np.ndarray,
    kin_stream: np.ndarray,
    cam_vis_stream: np.ndarray,
    vid_stream: np.ndarray,
    t0_stream: np.ndarray,
    vid_eval: np.ndarray,
    t0_eval: np.ndarray,
    max_blend: float = 0.85,
) -> np.ndarray:
    """Strictly causal single-video online threshold adaptation using ONLY past 5-frame windows (t_stream <= t_eval) of the SAME video."""
    src_masks = _observable_steady_masks(kin_src_val, cam_vis_src_val)
    src_stats = [_robust_loc_scale(z_src_val[src_masks[c], c]) for c in range(3)]
    k_src = [(float(src_val_locked_thr[c]) - src_stats[c][0]) / src_stats[c][1] for c in range(3)]
    p_ex_src = [float(np.clip((z_src_val[src_masks[c], c] >= float(src_val_locked_thr[c])).mean(), 0.015, 0.20)) for c in range(3)]

    thr_out = np.repeat(np.asarray(src_val_locked_thr, dtype=np.float64)[None, :], len(vid_eval), axis=0)
    vs_s, vs_e = np.asarray(vid_stream), np.asarray(vid_eval)
    ts_s, ts_e = np.asarray(t0_stream, dtype=np.int64), np.asarray(t0_eval, dtype=np.int64)
    for v in sorted(set(vs_e.tolist())):
        s_idx = np.flatnonzero(vs_s == v)
        e_idx = np.flatnonzero(vs_e == v)
        if len(s_idx) < 15:
            continue
        for ut in sorted(set(ts_e[e_idx].tolist())):
            past = s_idx[ts_s[s_idx] <= ut]
            q_rows = e_idx[ts_e[e_idx] == ut]
            if len(past) < 15:
                continue
            p_masks = _observable_steady_masks(kin_stream[past], cam_vis_stream[past])
            zp = z_stream[past]
            for c in range(3):
                tv = zp[p_masks[c], c] if int(p_masks[c].sum()) >= 15 else zp[:, c]
                w_b = min(float(len(tv)) / 45.0, 1.0) * float(max_blend)
                q_al = float(np.quantile(tv, 1.0 - p_ex_src[c]))
                mu_t, sd_t = _robust_loc_scale(tv)
                al = 0.80 * q_al + 0.20 * (mu_t + k_src[c] * sd_t)
                thr_out[q_rows, c] = (1.0 - w_b) * float(src_val_locked_thr[c]) + w_b * al
    return thr_out


def exact_video_signflip_two_sided_p(vid_arr: np.ndarray, hit_base: np.ndarray, hit_alt: np.ndarray) -> dict[str, float | int]:
    """Video-clustered paired sign-flip test (exact 2^K for K <= 20 non-zero video diffs)."""
    import itertools

    vids = sorted(set(np.asarray(vid_arr).tolist()))
    hb, ha = np.asarray(hit_base, dtype=np.int64), np.asarray(hit_alt, dtype=np.int64)
    va = np.asarray(vid_arr)
    diffs = np.array([int((ha[va == v] - hb[va == v]).sum()) for v in vids], dtype=np.float64)
    nz = diffs[diffs != 0]
    k_nz = len(nz)
    if k_nz == 0:
        return {"n_videos": len(vids), "n_nonzero_videos": 0, "video_signflip_two_sided_p": 1.0}
    obs = abs(float(nz.sum()))
    if k_nz <= 20:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=k_nz)), dtype=np.float64)
        pval = float((np.abs(signs @ nz) >= obs - 1e-12).mean())
    else:
        rng = np.random.default_rng(20261202)
        signs = rng.choice((-1.0, 1.0), size=(50000, k_nz))
        pval = float((np.abs(signs @ nz) >= obs - 1e-12).mean())
    return {"n_videos": len(vids), "n_nonzero_videos": k_nz, "video_signflip_two_sided_p": pval}


class JAADFisheyeSafeScaleRayNet(torch.nn.Module):
    """LayerNorm-decoupled dashcam Scale-Ray predictor with Fisheye & Low-Disp Safe 2D pose residual."""

    def __init__(self, d_pose: int, d_q: int, use_pose: bool, use_veh: bool, ray_cfg: dict[str, float]) -> None:
        super().__init__()
        import torch.nn as nn

        self.use_pose = bool(use_pose)
        self.use_veh = bool(use_veh)
        self.ray_cfg = ray_cfg
        self.mot_gru = nn.GRU(4, 48, batch_first=True)
        self.ray_mlp = nn.Sequential(nn.Linear(6, 24), nn.SiLU(), nn.Linear(24, 48))
        d_mv = 48 + (16 if use_veh else 0)
        if use_veh:
            self.veh_gru = nn.GRU(3, 16, batch_first=True)
        self.mv_knots = nn.Sequential(nn.LayerNorm(d_mv), nn.Linear(d_mv, 32), nn.SiLU(), nn.Linear(32, 3 * 2))
        nn.init.zeros_(self.mv_knots[-1].weight)
        nn.init.zeros_(self.mv_knots[-1].bias)
        self.multi_res = nn.Linear(d_mv, 3 * 20 * 2)
        nn.init.normal_(self.multi_res.weight, std=0.01)
        nn.init.zeros_(self.multi_res.bias)
        self.mode_lg = nn.Linear(d_mv, 4)
        self.act_mv = nn.Sequential(nn.Linear(d_mv, 48), nn.SiLU(), nn.Linear(48, 4))

        if use_pose:
            self.pose_gru = nn.GRU(d_pose, 32, batch_first=True)
            self.dpose_mlp = nn.Sequential(nn.Linear(2 * d_pose, 32), nn.SiLU(), nn.Linear(32, 32))
            self.q_w_raw = nn.Parameter(torch.full((1, d_q), 0.70))
            self.q_b = nn.Parameter(torch.tensor([-0.15]))
            self.pose_knots = nn.Sequential(nn.LayerNorm(32), nn.Linear(32, 24), nn.SiLU(), nn.Linear(24, 3 * 2))
            nn.init.zeros_(self.pose_knots[-1].weight)
            nn.init.zeros_(self.pose_knots[-1].bias)
            self.act_pose = nn.Linear(32, 4, bias=False)
            nn.init.zeros_(self.act_pose.weight)

    def forward(
        self,
        hist: torch.Tensor,
        pose5: torch.Tensor,
        q_vec: torch.Tensor,
        veh5: torch.Tensor,
        jac: torch.Tensor,
        bh_rel: torch.Tensor,
        ank_c: torch.Tensor,
        fisheye_gate: torch.Tensor | None = None,
        pose_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        import torch.nn.functional as F
        from src.models.ray_kalman_and_cusum import anisotropic_ray_kalman_filter

        bsz = hist.size(0)
        dt_s = torch.full((bsz, 4), 0.1, dtype=torch.float64, device=hist.device)
        kf = anisotropic_ray_kalman_filter(hist, dt_s, jac, bh_rel, ank_c, **self.ray_cfg)
        dp0, v_f = kf["p_filt"] - hist[:, -1].double(), kf["v_filt"]
        v_spd = torch.linalg.vector_norm(v_f, dim=-1)
        pl = torch.linalg.vector_norm(hist[:, 1:] - hist[:, :-1], dim=-1).sum(dim=-1).double()
        ch = torch.linalg.vector_norm(hist[:, -1] - hist[:, 0], dim=-1).double()
        vel = torch.cat((torch.zeros_like(hist[:, :1]), (hist[:, 1:] - hist[:, :-1]) / 0.1), dim=1)
        acc_x = (vel[:, -1, 0] - vel[:, 1, 0]).double()
        dh_tot = (bh_rel[:, -1] - bh_rel[:, 0]) / 100.0
        _, hm = self.mot_gru(torch.cat((hist, vel), dim=-1).float())
        r_aux = torch.stack((pl, ch, v_spd, kf["P_vv"][:, 1, 1].clamp_min(0.0).sqrt(), acc_x, dh_tot), dim=-1).float()
        mv_list = [hm[0] + self.ray_mlp(r_aux)]
        if self.use_veh:
            _, hv = self.veh_gru(veh5)
            mv_list.append(hv[0])
        ctx_mv = torch.cat(mv_list, dim=-1)

        k_raw = self.mv_knots(ctx_mv).double().view(bsz, 3, 2)
        act_lg = self.act_mv(ctx_mv)
        if self.use_pose and pose_scale > 0.0:
            _, hp = self.pose_gru(pose5)
            dp = torch.cat((pose5[:, -1] - pose5[:, 0], pose5[:, -1] - pose5[:, -2]), dim=-1)
            p_ctx = hp[0] + self.dpose_mlp(dp)
            gq = torch.sigmoid(F.linear(q_vec.clamp(0.0, 1.5), F.softplus(self.q_w_raw), self.q_b)).double()
            gf = torch.ones((bsz, 1), dtype=torch.float64, device=hist.device) if fisheye_gate is None else fisheye_gate.double().view(bsz, 1)
            gd = torch.tanh((pl / 0.14) ** 2)[:, None]
            g_tot = (gq * gf * gd) * float(pose_scale)
            k_raw = k_raw + g_tot[:, :, None] * 0.45 * torch.tanh(self.pose_knots(p_ctx).double().view(bsz, 3, 2))
            act_lg = act_lg + g_tot.float() * self.act_pose(p_ctx)

        t_s = torch.arange(1, 21, dtype=torch.float64, device=hist.device)[None, :] * 0.1
        kn_idx = ((t_s / 2.0) * 3.0 - 1e-9).floor().long().clamp(0, 2)
        kn_ph = ((t_s / 2.0) * 3.0 - kn_idx.double())[:, :, None]
        bi = torch.arange(bsz, device=hist.device)[:, None]
        mob_last = torch.tanh((v_spd / 0.16) ** 2)
        r_cap = (0.16 + 0.56 * torch.tanh(v_spd / 0.48)) * mob_last
        aniso_w = hist.new_tensor([[[0.78, 1.35]]], dtype=torch.float64)
        k0 = r_cap[:, None, None] * aniso_w * torch.tanh(k_raw)
        res0 = torch.cat((torch.zeros((bsz, 1, 2), dtype=torch.float64, device=hist.device), k0), dim=1)
        delta0 = (res0[bi, kn_idx] * (1.0 - kn_ph) + res0[bi, kn_idx + 1] * kn_ph) * (((t_s / 2.0).clamp(0.0, 1.0) ** 1.25)[:, :, None])
        base0 = dp0[:, None, :] + v_f[:, None, :] * t_s[:, :, None]
        slot0 = base0 + delta0
        m_res = self.multi_res(ctx_mv.detach()).view(bsz, 3, 20, 2).double()
        stop_anc = dp0[:, None, :] + v_f[:, None, :] * (0.45 * (1.0 - torch.exp(-t_s[:, :, None] / 0.45)))
        p4 = torch.stack((slot0, base0 + m_res[:, 0], base0 + mob_last[:, None, None] * m_res[:, 1], stop_anc + 0.3 * m_res[:, 2]), dim=1)
        return {"paths": p4, "logits": self.mode_lg(ctx_mv), "act_logits": act_lg, "kin_path": base0}
