"""Wave 46: Innovation-Passivity RIMM-SCPA (IP-RIMM-SCPA) with Zigzag-Only Zero-Lag Anchor & Full O(2).

Addresses the three structural candidate-generation bottlenecks diagnosed in Wave 45:
  1. Zigzag-Only Zero-Lag Inertial Anchor (`compute_zigzag_inertial_anchor`): preserves exact zero-lag
     `v_last` on collinear/accelerating walks (avoiding 5-pt OLS 0.2s phase lag and James-Stein standstill
     shrinkage), damping toward `v_chord` ONLY under consecutive-step reversal (`cos_adj < -0.15`).
  2. Innovation-Passivity Candidate Residual Bound (`O2InnovationPassivitySCPA6SlotNet`): scales low-speed
     Slot-0 residual capacity by observed dimensionless O(2)-invariant departure from rectilinear constant
     velocity (`s_kin`), neighbor CPA excitation (`w_nbr_act`), and usable coronal twist (`|fc_lat_odd|`),
     preventing regression-to-the-mean deceleration drift on straight constant-speed walkers.
  3. Continuous All-Speed Strict-O(2) Counterfactual Coupler (`fit_ip_oof_regime_coupler`): replaces the
     hard `path_len < 0.50 m` medoid blackout with smooth source-OOF-calibrated maneuver-excitation
     coupling while guaranteeing machine-precision O(2) equivariance across all rotations and reflections.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from scripts.ppt_mainline_o2_models import local_frenet_with_pose
from src.models.aid_vccpa_pcr6 import compute_aid_pose_precursor, compute_social_corridor_cpa_gate
from src.models.deocc_usable_scpa import compute_usable_pose_envelope
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.rimm_ah_scpa import O2RIMMAdaptiveHorizonSCPA6SlotNet, rimm_ah_scpa_loss
from src.models.tm_ray_rkr6 import compute_unitless_ray_gain_matrix


def compute_zigzag_inertial_anchor(
    history: torch.Tensor,
    obs_dt: torch.Tensor | None = None,
    fut_times_s: torch.Tensor | None = None,
    gamma_zig: float = 0.65,
    d_jit: float = 0.28,
    g_acc: float = 0.0,
    tau_acc: float = 0.45,
    d_acc_min: float = 0.56,
    d_pass: float = 0.52,
) -> dict[str, torch.Tensor]:
    """Exact O(2)-equivariant zero-lag inertial anchor damping ONLY consecutive-step reversals."""
    bsz, t_obs, _ = history.shape
    h = history.double()
    n_step = max(t_obs - 1, 1)
    dt = h.new_full((bsz, n_step), 0.1) if obs_dt is None else obs_dt.double().clamp_min(1e-4).expand(bsz, n_step)
    t_sec = torch.arange(1, 31, dtype=torch.float64, device=h.device)[None, :] * 0.1 if fut_times_s is None else fut_times_s.double()

    diffs = h[:, 1:] - h[:, :-1]
    step_d = torch.linalg.vector_norm(diffs, dim=-1)
    vels = diffs / dt[:, :, None]
    v_last = vels[:, -1]
    v_chord = (h[:, -1] - h[:, 0]) / dt.sum(dim=1, keepdim=True).clamp_min(1e-4)
    path_len = step_d.sum(dim=-1)
    chord_len = torch.linalg.vector_norm(h[:, -1] - h[:, 0], dim=-1)
    low_env = torch.exp(-((path_len / max(float(d_pass), 0.12)) ** 2))

    if t_obs >= 3:
        d_last, d_prev = diffs[:, -1], diffs[:, -2]
        ok_step = (step_d[:, -1] > 1e-4) & (step_d[:, -2] > 1e-4)
        den = (step_d[:, -1] * step_d[:, -2]).clamp_min(1e-8)
        cos_adj = torch.where(ok_step, ((d_last * d_prev).sum(dim=-1) / den).clamp(-1.0, 1.0), h.new_ones(bsz))
        kappa_dir = torch.where(path_len > 1e-4, (chord_len / path_len.clamp_min(1e-6)).clamp(0.0, 1.0), h.new_ones(bsz))
        i_vel = torch.linalg.vector_norm(v_last - v_chord, dim=-1) / (torch.linalg.vector_norm(v_last, dim=-1) + torch.linalg.vector_norm(v_chord, dim=-1) + 0.25)
        i_curv = 1.0 - kappa_dir
        dv = vels[:, 1:] - vels[:, :-1]
        r_rough = (dv.square().sum(dim=(1, 2)) + 1e-8) / (2.0 * (vels - vels.mean(dim=1, keepdim=True)).square().sum(dim=(1, 2)) + 1e-8)
    else:
        cos_adj = h.new_ones(bsz)
        kappa_dir = h.new_ones(bsz)
        i_vel = h.new_zeros(bsz)
        i_curv = h.new_zeros(bsz)
        r_rough = h.new_zeros(bsz)

    rev_exc = (-cos_adj - 0.15).clamp_min(0.0)
    jit_env = torch.exp(-((path_len / max(float(d_jit), 0.10)) ** 2))
    w_zig = (jit_env * float(gamma_zig) * rev_exc).clamp(0.0, 0.75)[:, None]
    v_base = (1.0 - w_zig) * v_last + w_zig * v_chord

    span_s = (dt[:, 1:].sum(dim=1) - 0.5 * dt[:, -1] + 0.5 * dt[:, 0]).clamp_min(0.12) if t_obs >= 3 else h.new_ones(bsz)
    a_raw = (v_last - vels[:, 0]) / span_s[:, None] if t_obs >= 3 else torch.zeros_like(v_base)
    a_norm = torch.linalg.vector_norm(a_raw, dim=-1, keepdim=True)
    a_cap = a_raw * (a_norm.clamp_max(1.60) / a_norm.clamp_min(1e-8))

    smooth_gate = (1.0 - r_rough / 0.52).clamp(0.0, 1.0)
    hi_gate = torch.sigmoid((path_len - float(d_acc_min)) / 0.10)
    g_mom = (float(g_acc) * smooth_gate * hi_gate)[:, None, None]
    s_damp = float(tau_acc) * (1.0 - torch.exp(-t_sec / max(float(tau_acc), 0.10)))
    disp_w = v_base[:, None, :] * t_sec[:, :, None] + 0.5 * g_mom * a_cap[:, None, :] * (t_sec * s_damp)[:, :, None]

    vb_n = torch.linalg.vector_norm(v_base, dim=-1, keepdim=True)
    u_par = torch.where(vb_n > 1e-5, v_base / vb_n.clamp_min(1e-5), torch.zeros_like(v_base))
    d_par = (disp_w * u_par[:, None, :]).sum(dim=-1, keepdim=True)
    disp_w = disp_w - d_par.clamp_max(0.0) * u_par[:, None, :]
    s_kin = torch.tanh(((2.2 * i_vel + 2.4 * i_curv).clamp(0.0, 4.0)) ** 2)
    return {
        "v_base": v_base, "v_chord": v_chord, "v_last": v_last, "a_cap": a_cap,
        "r_rough": r_rough, "low_env": low_env, "s_kin": s_kin, "path_len": path_len,
        "chord_len": chord_len, "disp_world": disp_w,
    }


def calibrate_source_zigzag_anchor(
    hist_src: torch.Tensor,
    obs_dt_src: torch.Tensor,
    fut_s_src: torch.Tensor,
    truth_src: torch.Tensor,
    src_grp: np.ndarray | None = None,
) -> dict[str, float]:
    """Select (gamma_zig, d_jit, g_acc, tau_acc) strictly on source folds via pure site-equal ADE."""
    with torch.inference_mode():
        p0 = hist_src[:, -1:, :].double()
        gt = truth_src.double()
        grp_t = None if src_grp is None else np.asarray(src_grp)
        u_g = [] if grp_t is None else sorted(set(grp_t.tolist()))

        def _score(cfg: dict[str, float]) -> float:
            disp = compute_zigzag_inertial_anchor(hist_src, obs_dt_src, fut_s_src, **cfg)["disp_world"]
            ade = torch.linalg.vector_norm(p0 + disp - gt, dim=-1).mean(dim=-1).cpu().numpy()
            if len(u_g) >= 2:
                return float(np.mean([ade[grp_t == g].mean() for g in u_g if np.any(grp_t == g)]))
            return float(ade.mean())

        best = {"gamma_zig": 0.0, "d_jit": 0.28, "g_acc": 0.0, "tau_acc": 0.45, "d_acc_min": 0.56, "d_pass": 0.52}
        best_s = _score(best)
        t_obs = hist_src.size(1)
        gz_grid = (0.0,) if t_obs < 3 else (0.0, 0.45, 0.75)
        dj_grid = (0.28,) if t_obs < 3 else (0.22, 0.32)
        ga_grid = (0.0,) if t_obs < 3 else (0.0, 0.16, 0.30)
        for gz in gz_grid:
            for dj in dj_grid:
                for ga in ga_grid:
                    cand = {"gamma_zig": float(gz), "d_jit": float(dj), "g_acc": float(ga), "tau_acc": 0.45, "d_acc_min": 0.56, "d_pass": 0.52}
                    sc = _score(cand)
                    if sc + 1e-7 < best_s:
                        best_s, best = sc, cand
        return best


class O2InnovationPassivitySCPA6SlotNet(O2RIMMAdaptiveHorizonSCPA6SlotNet):
    """O(2)-equivariant 6-slot network with Zigzag Zero-Lag Anchor & Innovation-Passivity Slot-0 Bound."""

    def __init__(
        self,
        use_pose: bool = True,
        use_interaction: bool = True,
        use_ray_aniso_gain: bool = True,
        use_aid_pose: bool = True,
        use_usable_shutoff: bool = True,
        use_innov_passivity: bool = True,
        ip_cfg: dict[str, float] | None = None,
    ) -> None:
        super().__init__(
            use_pose=use_pose, use_interaction=use_interaction, use_ray_aniso_gain=use_ray_aniso_gain,
            use_aid_pose=use_aid_pose, use_usable_shutoff=use_usable_shutoff,
        )
        self.use_innov_passivity = bool(use_innov_passivity)
        self.ip_cfg = ip_cfg or {"gamma_zig": 0.0, "d_jit": 0.28, "g_acc": 0.0, "tau_acc": 0.45, "d_acc_min": 0.56, "d_pass": 0.52}

    def forward(
        self,
        history: torch.Tensor,
        bio_even: torch.Tensor | None = None,
        pose_vec_world: torch.Tensor | None = None,
        signed_knee: torch.Tensor | None = None,
        q_vec: torch.Tensor | None = None,
        m_pose: torch.Tensor | None = None,
        split_covis: dict[str, torch.Tensor] | None = None,
        jac_uv_world: torch.Tensor | None = None,
        bbox_h: torch.Tensor | None = None,
        ank_conf: torch.Tensor | None = None,
        edges: torch.Tensor | None = None,
        is_car: torch.Tensor | None = None,
        nbr_mask: torch.Tensor | None = None,
        obs_dt: torch.Tensor | None = None,
        fut_times_s: torch.Tensor | None = None,
        slot0_res_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        bsz, t_obs, _ = history.shape
        use_p = self.use_pose and (m_pose is not None) and (pose_vec_world is not None) and (bio_even is not None)
        u_env = compute_usable_pose_envelope(m_pose, q_vec, bbox_h) if (use_p and self.use_usable_shutoff) else (m_pose.float() if m_pose is not None else history.new_zeros(bsz).float())
        m_frenet = (u_env > 1e-6).to(pose_vec_world.dtype) if use_p else None
        pvw_m = (pose_vec_world * m_frenet[:, None, None, None]) if use_p else None
        origin, basis, valid = local_frenet_with_pose(history, pvw_m, use_pose_backup=use_p)
        body = (history - origin) @ basis
        n_step = max(t_obs - 1, 1)
        dt_s = history.new_full((bsz, n_step), 0.1) if obs_dt is None else obs_dt.to(history.dtype).clamp_min(1e-4).expand(bsz, n_step)
        vel = torch.cat((torch.zeros_like(body[:, :1]), (body[:, 1:] - body[:, :-1]) / dt_s[:, :, None]), dim=1)
        spd = torch.linalg.vector_norm(vel, dim=2, keepdim=True)
        t_sec = torch.arange(1, 31, dtype=torch.float64, device=history.device)[None, :] * 0.1 if fut_times_s is None else fut_times_s.double()
        t_max = t_sec[:, -1:].clamp_min(1.0)

        anc = compute_zigzag_inertial_anchor(history, dt_s, t_sec, **self.ip_cfg)
        anc0_base = torch.einsum("btk,bks->bts", anc["disp_world"], basis.double())
        v_base_loc = torch.einsum("bk,bks->bs", anc["v_base"], basis.double())
        v_base_spd = torch.linalg.vector_norm(anc["v_base"], dim=-1)
        v_ch_spd = torch.linalg.vector_norm(anc["v_chord"], dim=-1)
        path_len, chord_len = anc["path_len"], anc["chord_len"]
        a_par = (anc["a_cap"] * basis[:, :, 0].double()).sum(dim=-1)
        yaw_abs = torch.atan2((vel[:, -2, 0].double() * vel[:, -1, 1].double() - vel[:, -2, 1].double() * vel[:, -1, 0].double()).abs(), (vel[:, -2].double() * vel[:, -1].double()).sum(dim=-1).clamp_min(1e-4)) if t_obs >= 3 else torch.zeros_like(path_len)

        g_ray = compute_unitless_ray_gain_matrix(jac_uv_world if self.use_ray_aniso_gain else None, basis)
        kin8 = torch.stack((path_len, chord_len, v_base_spd, v_ch_spd, anc["r_rough"].clamp(0.0, 4.0), a_par, yaw_abs, g_ray[:, 0, 0]), dim=-1).float()
        aux_emb = self.kin_aux_mlp(kin8)
        fp = torch.cat((body, vel, spd), dim=2).float()
        fn = fp * fp.new_tensor([1.0, -1.0, 1.0, -1.0, 1.0])
        _, hm = self.motion(torch.cat((fp, fn), dim=0))
        cb = self.ctx_proj(hm[0] + torch.cat((aux_emb, aux_emb), dim=0))
        c_pos, c_neg = cb[:bsz], cb[bsz:]

        disp_all = path_len.float()
        g_up, g_lo = disp_all.new_zeros(bsz), disp_all.new_zeros(bsz)
        hp_pos, hp_neg = disp_all.new_zeros((bsz, 24)), disp_all.new_zeros((bsz, 24))
        fc_lat_odd = history.new_zeros(bsz, dtype=torch.float64)
        if use_p and signed_knee is not None:
            qv = q_vec if q_vec is not None else disp_all.new_zeros((bsz, 4))
            sc = split_covis or compute_split_anatomical_covisibility(None, None, bio_even, pose_vec_world, signed_knee, qv)
            g_up, g_lo = self._split_gates(qv, sc["q_upper"], sc["q_lower"], m_pose)
            g_up, g_lo = g_up * u_env, g_lo * u_env
            pv_l = torch.einsum("btvk,bks->btvs", pose_vec_world.double(), basis.double()).float() * u_env[:, None, None, None]
            fc_p, fl_p = pv_l[:, :, 0], pv_l[:, :, 1]
            dfc_l = torch.einsum("bk,bks->bs", sc["d_fc"], basis.double()).float() * u_env[:, None]
            dfl_l = torch.einsum("bk,bks->bs", sc["d_fl"], basis.double()).float() * u_env[:, None]
            sk_u = signed_knee * u_env[:, None, None]
            flip = fc_p.new_tensor([1.0, -1.0])
            pp = torch.cat((bio_even * u_env[:, None, None], fc_p, fl_p, sk_u), dim=-1)
            pn = torch.cat((bio_even * u_env[:, None, None], fc_p * flip, fl_p * flip, -sk_u), dim=-1)
            _, hpb = self.pose_gru(F.silu(self.pose_in(torch.cat((pp, pn), dim=0))))
            de_v = self.dpose_even_mlp(torch.cat((sc["d_bio5"] * u_env[:, None], bio_even[:, -1, 5:8] * u_env[:, None], fc_p[:, -1, :1], dfl_l[:, :1], (sc["head_front"] * u_env)[:, None]), dim=-1))
            do_v = self.dpose_odd_lin(torch.stack((fc_p[:, -1, 1], dfc_l[:, 1], sc["d_knee"] * u_env), dim=-1))
            fc_lat_odd, a_pose = compute_aid_pose_precursor(pv_l, dfl_l, sc["d_knee"] * u_env, g_up, use_aid=self.use_aid_pose)
            g_slot0 = (0.60 * g_up + 0.40 * g_lo)[:, None] * a_pose
            hp_pos, hp_neg = hpb[0][:bsz] + de_v + do_v, hpb[0][bsz:] + de_v - do_v
            c_pos = c_pos + g_slot0 * self.pose_proj(hp_pos)
            c_neg = c_neg + g_slot0 * self.pose_proj(hp_neg)

        risk_f = disp_all.new_zeros((bsz, 5))
        w_nbr_act = disp_all.new_zeros(bsz)
        if self.use_interaction and edges is not None and is_car is not None and nbr_mask is not None:
            w_nbr_act, risk_f, edge_cor_w = compute_social_corridor_cpa_gate(edges, is_car, nbr_mask, v_base_spd, horizon_s=float(t_max[0, 0].item()))
            dp_l = torch.einsum("bmk,bks->bms", edges[:, :, 0:2].double(), basis.double()).float()
            dv_l = torch.einsum("bmk,bks->bms", edges[:, :, 2:4].double(), basis.double()).float()
            inv = torch.stack((edges[:, :, 4].float() / 10.0, edges[:, :, 5].float(), edges[:, :, 6].float(), is_car.float()), dim=-1)
            ep = torch.cat((dp_l, dv_l, inv), dim=-1)
            en = torch.cat((dp_l * ep.new_tensor([1.0, -1.0]), dv_l * ep.new_tensor([1.0, -1.0]), inv), dim=-1)
            for s_sgn, c_stream, e_stream in ((1, c_pos, ep), (-1, c_neg, en)):
                emb = self.edge_mlp(e_stream) * edge_cor_w[:, :, None]
                att = self.edge_att(torch.cat((c_stream[:, None, :].expand_as(emb), emb), dim=-1)).squeeze(-1).masked_fill(nbr_mask < 0.5, -1e9)
                w_a = torch.softmax(torch.cat((att, self.null_logit.expand(bsz, 1)), dim=1), dim=1)[:, :12]
                g_del = w_nbr_act[:, None] * self.graph_proj((w_a[:, :, None] * emb).sum(dim=1))
                if s_sgn == 1:
                    c_pos = c_pos + g_del
                else:
                    c_neg = c_neg + g_del

        c_even, c_odd = 0.5 * (c_pos + c_neg), 0.5 * (c_pos - c_neg)
        hp_even = 0.5 * (hp_pos + hp_neg)
        g_m = (0.60 * g_up + 0.40 * g_lo)[:, None]
        feat_even, feat_pos, feat_neg = torch.cat((c_even, g_m * hp_even, risk_f), dim=-1), torch.cat((c_pos, g_m * hp_pos, risk_f), dim=-1), torch.cat((c_neg, g_m * hp_neg, risk_f), dim=-1)
        ev_act = self.act_even(feat_even)
        act_logits = torch.cat((ev_act[:, :2], self.act_turn(feat_pos), self.act_turn(feat_neg), ev_act[:, 2:3]), dim=-1)
        ev_m = self.even_mode_logits(feat_even)
        m0_lg = ev_m[:, :1] + F.softplus(self.cv_hold_bias) * anc["low_env"].float()[:, None]
        logits = torch.where(valid[:, None], torch.cat((m0_lg, ev_m[:, 1:3], self.turn_mode_logit(feat_pos), self.turn_mode_logit(feat_neg), ev_m[:, 3:]), dim=1), 0.0)

        kn_idx = ((t_sec / t_max) * 4.0 - 1e-9).floor().long().clamp(0, 3)
        kn_ph = ((t_sec / t_max) * 4.0 - kn_idx.double())[:, None, :, None]
        bi = torch.arange(bsz, device=history.device)[:, None]
        mob_last = torch.tanh((v_base_spd / max(self.v_gate_mps, 0.05)) ** 2)
        turn_boost = self.beta_turn * (w_nbr_act.double() + fc_lat_odd.abs()) * t_max.squeeze(-1) * torch.tanh((v_base_spd / 0.20) ** 2)
        if self.use_innov_passivity:
            s_soc = torch.tanh(2.5 * w_nbr_act.double())
            s_pos = torch.tanh(2.0 * fc_lat_odd.abs() * torch.tanh((v_base_spd / 0.45) ** 2))
            exc_low = torch.maximum(anc["s_kin"], torch.maximum(s_soc, 0.50 * s_pos))
            g_pass = (1.0 - anc["low_env"]) + anc["low_env"] * exc_low
        else:
            g_pass = torch.ones_like(v_base_spd)
        r_cap = (self.alpha_prop * v_base_spd.clamp_max(2.10) * t_max.squeeze(-1) + turn_boost) * mob_last * g_pass * float(slot0_res_scale)
        k0_x = torch.tanh(self.slot0_dx(c_even).double())
        k0_y = torch.tanh(self.slot0_dy(c_odd).double() + torch.tanh(self.pose_steer_gain.double()) * fc_lat_odd[:, None])
        ray_res0 = torch.einsum("bij,bkj->bki", g_ray, torch.stack((k0_x, k0_y), dim=-1)) * r_cap[:, None, None]
        res0 = torch.cat((torch.zeros((bsz, 1, 2), dtype=torch.float64, device=history.device), ray_res0), dim=1)
        kn0_ph = kn_ph.squeeze(1)
        delta0 = (res0[bi, kn_idx] * (1.0 - kn0_ph) + res0[bi, kn_idx + 1] * kn0_ph) * (((t_sec / t_max).clamp(0.0, 1.0) ** self.ramp_power)[:, :, None])
        s0_raw = anc0_base + delta0
        slot0_loc = torch.stack((torch.where(anc0_base[:, :, 0] >= 0.0, s0_raw[:, :, 0].clamp_min(0.0), s0_raw[:, :, 0]), s0_raw[:, :, 1]), dim=-1)

        ce_d, co_d, cp_d, cn_d = c_even.detach(), c_odd.detach(), c_pos.detach(), c_neg.detach()
        s_dx, s_dy = self.slot125_dx(ce_d).view(bsz, 3, 4), self.slot125_dy(co_d).view(bsz, 3, 4)
        tp_p, tp_n = self.turn_pair_knots(cp_d).view(bsz, 4, 2), self.turn_pair_knots(cn_d).view(bsz, 4, 2)
        res5 = torch.cat((torch.stack((s_dx[:, :2], s_dy[:, :2]), dim=-1), tp_p[:, None], torch.stack((tp_n[..., 0], -tp_n[..., 1]), dim=-1)[:, None], torch.stack((s_dx[:, 2:], s_dy[:, 2:]), dim=-1)), dim=1).double()
        res5 = torch.cat((torch.zeros_like(res5[:, :, :1]), res5), dim=2)
        mi = torch.arange(5, device=history.device)[None, :, None]
        mob5 = torch.tanh((chord_len / 0.25) ** 2)
        damp5 = torch.ones((bsz, 5, t_sec.size(1), 2), dtype=torch.float64, device=history.device)
        damp5[:, 1:] = mob5[:, None, None, None]
        delta5 = (res5[bi[:, None], mi, kn_idx[:, None, :]] * (1.0 - kn_ph) + res5[bi[:, None], mi, (kn_idx + 1)[:, None, :]] * kn_ph) * damp5
        v_walk = (0.95 + 0.35 * torch.tanh(self.v_walk_head(ce_d).squeeze(-1))).double()
        s_acc = (v_walk - v_base_loc[:, 0]).clamp_min(0.45)[:, None] * (t_sec - 0.45 * (1.0 - torch.exp(-t_sec / 0.45)))
        anc1 = anc0_base + torch.stack((s_acc, 0.45 * fc_lat_odd.detach()[:, None] * s_acc), dim=-1)
        anc2 = v_base_loc[:, None, :] * (0.55 * (1.0 - torch.exp(-t_sec[:, :, None] / 0.55)))
        v_st = torch.maximum(v_base_loc[:, 0], 0.65 * mob5)[:, None]
        th_t = 0.60 * (t_sec / 1.8).clamp(0.0, 1.0)
        anc3 = torch.stack((v_st * t_sec * torch.cos(0.5 * th_t), v_st * t_sec * torch.sin(0.5 * th_t) + 0.5 * v_base_loc[:, 1:2] * t_sec), dim=-1)
        anc4 = torch.stack((v_st * t_sec * torch.cos(0.5 * th_t), -v_st * t_sec * torch.sin(0.5 * th_t) + 0.5 * v_base_loc[:, 1:2] * t_sec), dim=-1)
        anc5 = 0.55 * anc0_base
        paths_loc = torch.cat((slot0_loc[:, None], torch.stack((anc1, anc2, anc3, anc4, anc5), dim=1) + delta5), dim=1)
        return {"paths": origin.double()[:, None, :, :] + torch.einsum("bkts,bws->bktw", paths_loc, basis.double()), "logits": logits, "act_logits": act_logits, "valid": valid, "gate_upper": g_up, "gate_lower": g_lo}


def fit_ip_rimm_scpa_swa_fold(
    seed: int,
    use_pose: bool,
    use_usable_shutoff: bool,
    use_innov_passivity: bool,
    ip_cfg: dict[str, float],
    grp_arr: np.ndarray,
    gd: dict[str, torch.Tensor],
    split_covis: dict[str, torch.Tensor] | None,
    jac_t: torch.Tensor | None,
    tr_ids: np.ndarray,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
) -> O2InnovationPassivitySCPA6SlotNet:
    torch.manual_seed(seed + (173 if use_pose else 0) + 409)
    model = O2InnovationPassivitySCPA6SlotNet(
        use_pose=use_pose, use_interaction=True, use_ray_aniso_gain=(jac_t is not None),
        use_aid_pose=True, use_usable_shutoff=use_usable_shutoff,
        use_innov_passivity=use_innov_passivity, ip_cfg=ip_cfg,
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
            sc_sub = {k: v[b_t] for k, v in split_covis.items()} if split_covis is not None else None
            opt.zero_grad(set_to_none=True)
            out = model(
                history=gd["history"][b_t], bio_even=gd["bio_even"][b_t], pose_vec_world=gd["pose_vec_world"][b_t],
                signed_knee=gd["signed_knee"][b_t], q_vec=gd["quality"][b_t], m_pose=gd["m_pose"][b_t],
                split_covis=sc_sub, jac_uv_world=jac_t[b_t] if jac_t is not None else None,
                bbox_h=gd["bbox_h"][b_t] if "bbox_h" in gd else None, ank_conf=gd["ank_conf"][b_t] if "ank_conf" in gd else None,
                edges=gd["edges"][b_t], is_car=gd["is_car"][b_t], nbr_mask=gd["nbr_mask"][b_t],
                obs_dt=gd["obs_dt"][b_t], fut_times_s=gd["fut_s"][b_t],
            )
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


def apply_ip_regime_coupler(
    kin_path: np.ndarray,
    slot0_path: np.ndarray,
    medoid_path: np.ndarray,
    path_len: np.ndarray,
    s_kin: np.ndarray,
    p_man_max: np.ndarray,
    cfg: dict[str, float],
) -> np.ndarray:
    """Smooth O(2)-equivariant coupler over (ZigzagAnchor, IP-Slot0, StrictO2-Medoid)."""
    d_sw = float(cfg.get("disp_switch", 0.50))
    mu = 1.0 / (1.0 + np.exp(-np.clip((path_len - d_sw) / 0.12, -30.0, 30.0)))
    tau_m = float(cfg.get("tau_man", 0.55))
    exc = np.maximum(np.clip(s_kin, 0.0, 1.0), np.clip((p_man_max - tau_m) / 0.25, 0.0, 1.0))
    al = np.clip((1.0 - mu) * (float(cfg["alpha_low0"]) + float(cfg["alpha_low_inn"]) * exc) + mu * float(cfg["alpha_high"]), 0.0, 1.0)[:, None, None]
    wm = np.clip((1.0 - mu) * (float(cfg["wm_low_inn"]) * exc) + mu * float(cfg["wm_high"]), 0.0, 1.0)[:, None, None]
    p_base = (1.0 - al) * kin_path + al * slot0_path
    return (1.0 - wm) * p_base + wm * medoid_path


def fit_ip_oof_regime_coupler(
    oof_kin_path: np.ndarray,
    oof_slot0_path: np.ndarray,
    oof_medoid_path: np.ndarray,
    oof_truth: np.ndarray,
    oof_path_len: np.ndarray,
    oof_s_kin: np.ndarray,
    oof_p_man_max: np.ndarray,
    oof_grp: np.ndarray,
) -> dict[str, float]:
    """Fit smooth coupler strictly on source-only OOF via pure site-equal ADE (zero emergence labels)."""
    u_g = sorted(set(oof_grp.tolist()))
    low_m = oof_path_len < 0.50
    hi_m = ~low_m

    def _site_eq(pred_s: np.ndarray, gt_s: np.ndarray, g_s: np.ndarray) -> float:
        ade = np.linalg.norm(pred_s - gt_s, axis=-1).mean(axis=-1)
        return float(np.mean([ade[g_s == g].mean() for g in u_g if np.any(g_s == g)]))

    best_ah, best_wh = 1.0, 0.5
    best_eh = np.inf
    if hi_m.any():
        for ah in (0.35, 0.70, 1.0):
            for wh in (0.0, 0.50, 1.0):
                b_h = (1.0 - ah) * oof_kin_path[hi_m] + ah * oof_slot0_path[hi_m]
                pr = (1.0 - wh) * b_h + wh * oof_medoid_path[hi_m]
                eh = _site_eq(pr, oof_truth[hi_m], oof_grp[hi_m])
                if eh + 1e-7 < best_eh:
                    best_eh, best_ah, best_wh = eh, float(ah), float(wh)

    best_cfg = {
        "alpha_low0": 0.0, "alpha_low_inn": 0.0, "wm_low_inn": 0.0, "tau_man": 0.55,
        "alpha_high": best_ah, "wm_high": best_wh, "disp_switch": 0.50,
    }
    p0 = apply_ip_regime_coupler(oof_kin_path, oof_slot0_path, oof_medoid_path, oof_path_len, oof_s_kin, oof_p_man_max, best_cfg)
    best_obj = 0.5 * _site_eq(p0, oof_truth, oof_grp) + (0.5 * _site_eq(p0[low_m], oof_truth[low_m], oof_grp[low_m]) if low_m.any() else 0.5 * _site_eq(p0, oof_truth, oof_grp))

    for al0 in (0.0, 0.15, 0.35):
        for ali in (0.0, 0.35, 0.70):
            for wmi in (0.0, 0.25, 0.50):
                for tm in (0.45, 0.60):
                    cand = {
                        "alpha_low0": float(al0), "alpha_low_inn": float(ali), "wm_low_inn": float(wmi),
                        "tau_man": float(tm), "alpha_high": best_ah, "wm_high": best_wh, "disp_switch": 0.50,
                    }
                    pr = apply_ip_regime_coupler(oof_kin_path, oof_slot0_path, oof_medoid_path, oof_path_len, oof_s_kin, oof_p_man_max, cand)
                    sa = _site_eq(pr, oof_truth, oof_grp)
                    sl = _site_eq(pr[low_m], oof_truth[low_m], oof_grp[low_m]) if low_m.any() else sa
                    obj = 0.5 * sa + 0.5 * sl
                    if obj + 1e-7 < best_obj:
                        best_obj, best_cfg = obj, cand
    return best_cfg
