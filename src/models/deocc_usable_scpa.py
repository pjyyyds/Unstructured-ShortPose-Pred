"""Wave 35A: Usable-Pose (>=50px) Shutoff & Source-Calibrated De-Occlusion Footpoint-Jump Filter on AID-SCPA."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from scripts.ppt_mainline_o2_models import local_frenet_with_pose
from src.models.aid_vccpa_pcr6 import O2AIDSocialCPAPassivityRay6SlotNet, compute_aid_pose_precursor
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.tm_ray_rkr6 import compute_unitless_ray_gain_matrix


def compute_usable_pose_envelope(
    m_pose: torch.Tensor | None,
    q_vec: torch.Tensor | None,
    bbox_h: torch.Tensor | None,
    min_px: float = 48.0,
    full_px: float = 62.0,
    min_q1: float = 0.70,
    full_q1: float = 0.82,
) -> torch.Tensor:
    """Exact O(2)-invariant Wave-19 usable-pose envelope: 0.0 below 48px or q1<0.70 to block small-box pose drift."""
    if m_pose is None:
        return torch.zeros(1)
    u = m_pose.float().clamp(0.0, 1.0)
    if bbox_h is not None:
        bh_last = bbox_h[:, -1].float() if bbox_h.ndim == 2 else bbox_h.float()
        u = u * ((bh_last - float(min_px)) / max(float(full_px - min_px), 1.0)).clamp(0.0, 1.0)
    if q_vec is not None:
        q1 = (q_vec[:, 0] if q_vec.ndim == 2 else q_vec).float().clamp(0.0, 1.0)
        u = u * ((q1 - float(min_q1)) / max(float(full_q1 - min_q1), 1e-3)).clamp(0.0, 1.0)
    return u


def compute_deocc_jump_filtered_velocity(
    history: torch.Tensor,
    obs_dt: torch.Tensor | None = None,
    jac_uv_world: torch.Tensor | None = None,
    bbox_h: torch.Tensor | None = None,
    ank_conf: torch.Tensor | None = None,
    kappa_jump: float = 0.0,
    w_ray_damp: float = 0.0,
    sigma_ray_js: float = 0.0,
    d_ref: float = 0.55,
) -> dict[str, torch.Tensor]:
    """O(2)-equivariant terminal velocity filter suppressing footpoint box-expansion jumps along viewing ray j_v."""
    bsz, t_obs, _ = history.shape
    h = history.double()
    dt = h.new_full((bsz, t_obs - 1), 0.1) if obs_dt is None else obs_dt.double().clamp_min(1e-4)
    diffs = h[:, 1:] - h[:, :-1]
    vels = diffs / dt[:, :, None]
    v_last = vels[:, -1]
    path_len = torch.linalg.vector_norm(diffs, dim=-1).sum(dim=-1)
    chord_vec = h[:, -1] - h[:, 0]
    chord_len = torch.linalg.vector_norm(chord_vec, dim=-1)
    low_env = torch.exp(-((path_len / max(float(d_ref), 0.10)) ** 2))

    if max(abs(kappa_jump), abs(w_ray_damp), abs(sigma_ray_js)) <= 1e-8 or t_obs < 3:
        return {"p_filt": h[:, -1], "v_filt": v_last, "v_last": v_last, "low_env": low_env}

    # Step-wise inverse-jump precision weights across the 4 intervals (strictly O(2)-invariant scalars!)
    step_pen = h.new_zeros((bsz, t_obs - 1))
    if bbox_h is not None:
        bh = bbox_h.double().clamp_min(1.0)
        rel_dh = (bh[:, 1:] - bh[:, :-1]).abs() / torch.maximum(bh[:, 1:], bh[:, :-1]).clamp_min(10.0)
        step_pen = step_pen + ((rel_dh - 0.08).clamp_min(0.0) / 0.16).clamp(0.0, 1.5)
    if ank_conf is not None:
        ac = ank_conf.double().clamp(0.0, 1.0)
        ank_jump = (ac[:, 1:] - ac[:, :-1]).abs() + 0.5 * (1.0 - 0.5 * (ac[:, 1:] + ac[:, :-1]))
        step_pen = step_pen + 0.65 * (ank_jump - 0.25).clamp_min(0.0)

    recency = torch.linspace(0.45, 1.0, steps=t_obs - 1, dtype=torch.float64, device=h.device)[None, :]
    w_step = recency / (1.0 + float(kappa_jump) * step_pen.square())
    w_step = w_step / w_step.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    v_prec = (w_step[:, :, None] * vels).sum(dim=1)

    # Project difference (v_last - v_prec) onto camera viewing-ray unit vector u_ray (contravariant -> O(2)-equivariant!)
    dv = v_last - v_prec
    last_jump_gate = (low_env * (1.0 - torch.exp(-float(kappa_jump) * step_pen[:, -1].square()))).clamp(0.0, 1.0)
    if jac_uv_world is not None:
        jv = jac_uv_world[:, -1, 1].double()
        jv_n = torch.linalg.vector_norm(jv, dim=-1, keepdim=True)
        u_ray = torch.where(jv_n > 1e-6, jv / jv_n.clamp_min(1e-6), h.new_zeros((bsz, 2)))
        dv_ray = (dv * u_ray).sum(dim=-1, keepdim=True) * u_ray
        damp = (float(w_ray_damp) * (0.35 * low_env + 0.65 * last_jump_gate)).clamp(0.0, 0.95)[:, None]
        v_clean = v_last - damp * dv_ray
        if sigma_ray_js > 1e-6:
            v_ray_comp = (v_clean * u_ray).sum(dim=-1, keepdim=True)
            s_ray = 1.0 - low_env[:, None] * ((float(sigma_ray_js) ** 2) / (v_ray_comp.square() + float(sigma_ray_js) ** 2 + 1e-12))
            v_clean = v_clean - (1.0 - s_ray) * v_ray_comp * u_ray
    else:
        damp = (float(w_ray_damp) * last_jump_gate).clamp(0.0, 0.90)[:, None]
        v_clean = v_last - damp * dv
    return {"p_filt": h[:, -1], "v_filt": v_clean, "v_last": v_last, "low_env": low_env}


def calibrate_source_deocc_jump_params(
    hist_src: torch.Tensor,
    obs_dt_src: torch.Tensor,
    fut_s_src: torch.Tensor,
    truth_src: torch.Tensor,
    jac_src: torch.Tensor | None,
    bbox_h_src: torch.Tensor | None,
    ank_conf_src: torch.Tensor | None,
    src_grp: torch.Tensor | None = None,
    d_ref: float = 0.55,
) -> dict[str, float]:
    """Fit (kappa_jump, w_ray_damp, sigma_ray_js) strictly on 3 source sites (candidate 0 = exact Last-2 CV)."""
    with torch.inference_mode():
        p0 = hist_src[:, -1:, :].double()
        ft = fut_s_src.double()[:, :, None]
        gt = truth_src.double()
        pl = torch.linalg.vector_norm(hist_src[:, 1:] - hist_src[:, :-1], dim=-1).sum(dim=-1).double()
        w_low = torch.where(pl < 0.50, torch.full_like(pl, 3.0), torch.ones_like(pl))

        def _loss(cfg: dict[str, float]) -> float:
            vf = compute_deocc_jump_filtered_velocity(hist_src, obs_dt_src, jac_src, bbox_h_src, ank_conf_src, **cfg)["v_filt"]
            ade = torch.linalg.vector_norm(p0 + vf[:, None, :] * ft - gt, dim=-1).mean(dim=-1)
            if src_grp is not None:
                ug = torch.unique(src_grp)
                if ug.numel() >= 2:
                    g_means = [float((ade[src_grp == g] * w_low[src_grp == g]).sum() / w_low[src_grp == g].sum().clamp_min(1.0)) for g in ug]
                    return 0.5 * float(sum(g_means) / len(g_means)) + 0.5 * float((ade * w_low).sum() / w_low.sum().clamp_min(1.0))
            return float((ade * w_low).sum() / w_low.sum().clamp_min(1.0))

        best = {"kappa_jump": 0.0, "w_ray_damp": 0.0, "sigma_ray_js": 0.0, "d_ref": float(d_ref)}
        best_sc = _loss(best)
        for kj in (0.0, 2.0, 5.0, 10.0):
            for wr in (0.0, 0.35, 0.65, 0.85):
                for sr in (0.0, 0.04, 0.08, 0.14):
                    if kj == 0.0 and wr == 0.0 and sr == 0.0:
                        continue
                    cand = {"kappa_jump": float(kj), "w_ray_damp": float(wr), "sigma_ray_js": float(sr), "d_ref": float(d_ref)}
                    sc = _loss(cand)
                    if sc + 1e-7 < best_sc:
                        best_sc, best = sc, cand
        return best


class O2UsableDeoccSocialCPAPassivityRay6SlotNet(O2AIDSocialCPAPassivityRay6SlotNet):
    """Zero-extra-parameter (24,299 params) O(2) model uniting Usable-50px Shutoff, De-Occlusion Jump Filter, & AID-SCPA."""

    def __init__(
        self,
        use_pose: bool = True,
        use_interaction: bool = True,
        use_ray_aniso_gain: bool = True,
        use_aid_pose: bool = True,
        use_usable_shutoff: bool = True,
        jump_cfg: dict[str, float] | None = None,
        v_gate_mps: float = 0.42,
        alpha_prop: float = 0.28,
        ramp_power: float = 1.50,
    ) -> None:
        super().__init__(
            use_pose=use_pose,
            use_interaction=use_interaction,
            use_ray_aniso_gain=use_ray_aniso_gain,
            use_aid_pose=use_aid_pose,
            v_gate_mps=v_gate_mps,
            alpha_prop=alpha_prop,
            ramp_power=ramp_power,
        )
        self.use_usable_shutoff = bool(use_usable_shutoff)
        self.jump_cfg = jump_cfg or {"kappa_jump": 0.0, "w_ray_damp": 0.0, "sigma_ray_js": 0.0, "d_ref": 0.55}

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
        dt_s = history.new_full((bsz, t_obs - 1), 0.1) if obs_dt is None else obs_dt.to(history.dtype).clamp_min(1e-4)
        vel = torch.cat((torch.zeros_like(body[:, :1]), (body[:, 1:] - body[:, :-1]) / dt_s[:, :, None]), dim=1)
        spd = torch.linalg.vector_norm(vel, dim=2, keepdim=True)

        kf = compute_deocc_jump_filtered_velocity(history, dt_s, jac_uv_world=jac_uv_world, bbox_h=bbox_h, ank_conf=ank_conf, **self.jump_cfg)
        dp0_loc = torch.einsum("bk,bks->bs", kf["p_filt"] - history[:, -1].double(), basis.double())
        v_filt_loc = torch.einsum("bk,bks->bs", kf["v_filt"], basis.double())
        v_last_spd = torch.linalg.vector_norm(kf["v_filt"], dim=-1)
        path_len = torch.linalg.vector_norm(history[:, 1:] - history[:, :-1], dim=-1).sum(dim=-1).double()
        chord_len = torch.linalg.vector_norm(history[:, -1] - history[:, 0], dim=-1).double()

        g_ray = compute_unitless_ray_gain_matrix(jac_uv_world if self.use_ray_aniso_gain else None, basis)
        aux_emb = self.kin_aux_mlp(torch.stack((path_len, chord_len, v_last_spd, g_ray[:, 0, 0]), dim=-1).float())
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
            pv_l = torch.einsum("btvk,bks->btvs", pose_vec_world.double(), basis.double()).float()
            fc_p, fl_p = pv_l[:, :, 0], pv_l[:, :, 1]
            dfc_l = torch.einsum("bk,bks->bs", sc["d_fc"], basis.double()).float()
            dfl_l = torch.einsum("bk,bks->bs", sc["d_fl"], basis.double()).float()
            flip = fc_p.new_tensor([1.0, -1.0])
            _, hpb = self.pose_gru(F.silu(self.pose_in(torch.cat((torch.cat((bio_even, fc_p, fl_p, signed_knee), dim=-1), torch.cat((bio_even, fc_p * flip, fl_p * flip, -signed_knee), dim=-1)), dim=0))))
            de_v = self.dpose_even_mlp(torch.cat((sc["d_bio5"], bio_even[:, -1, 5:8], fc_p[:, -1, :1], dfl_l[:, :1], sc["head_front"][:, None]), dim=-1))
            do_v = self.dpose_odd_lin(torch.stack((fc_p[:, -1, 1], dfc_l[:, 1], sc["d_knee"]), dim=-1))
            fc_lat_odd, a_pose = compute_aid_pose_precursor(pv_l, dfl_l, sc["d_knee"], g_up, use_aid=self.use_aid_pose)
            g_slot0 = (0.60 * g_up + 0.40 * g_lo)[:, None] * a_pose
            hp_pos, hp_neg = hpb[0][:bsz] + de_v + do_v, hpb[0][bsz:] + de_v - do_v
            c_pos = c_pos + g_slot0 * self.pose_proj(hp_pos)
            c_neg = c_neg + g_slot0 * self.pose_proj(hp_neg)

        t_sec = torch.arange(1, 31, dtype=torch.float64, device=history.device)[None, :] * 0.1 if fut_times_s is None else fut_times_s.double()
        t_max = t_sec[:, -1:].clamp_min(1.0)
        risk_f = disp_all.new_zeros((bsz, 5))
        if bsz > 0 and self.use_interaction and edges is not None and is_car is not None and nbr_mask is not None:
            w_nbr_act, risk_f, edge_cor_w = self._interaction_gates(edges, is_car, nbr_mask, v_last_spd, float(t_max[0, 0].item()))
            dp_l = torch.einsum("bmk,bks->bms", edges[:, :, 0:2].double(), basis.double()).float()
            dv_l = torch.einsum("bmk,bks->bms", edges[:, :, 2:4].double(), basis.double()).float()
            inv = torch.stack((edges[:, :, 4].float() / 10.0, edges[:, :, 5].float(), edges[:, :, 6].float(), is_car.float()), dim=-1)
            ep = torch.cat((dp_l, dv_l, inv), dim=-1)
            en = torch.cat((dp_l * ep.new_tensor([1.0, -1.0]), dv_l * ep.new_tensor([1.0, -1.0]), inv), dim=-1)
            for s_sgn, c_stream, e_stream in ((1, c_pos, ep), (-1, c_neg, en)):
                emb = self.edge_mlp(e_stream) * edge_cor_w[:, :, None]
                att = self.edge_att(torch.cat((c_stream[:, None, :].expand_as(emb), emb), dim=-1)).squeeze(-1)
                att = att.masked_fill(nbr_mask < 0.5, -1e9)
                w_a = torch.softmax(torch.cat((att, self.null_logit.expand(bsz, 1)), dim=1), dim=1)[:, :12]
                g_del = w_nbr_act[:, None] * self.graph_proj((w_a[:, :, None] * emb).sum(dim=1))
                if s_sgn == 1:
                    c_pos = c_pos + g_del
                else:
                    c_neg = c_neg + g_del

        c_even, c_odd = 0.5 * (c_pos + c_neg), 0.5 * (c_pos - c_neg)
        hp_even = 0.5 * (hp_pos + hp_neg)
        g_m = (0.60 * g_up + 0.40 * g_lo)[:, None]
        feat_even = torch.cat((c_even, g_m * hp_even, risk_f), dim=-1)
        feat_pos = torch.cat((c_pos, g_m * hp_pos, risk_f), dim=-1)
        feat_neg = torch.cat((c_neg, g_m * hp_neg, risk_f), dim=-1)
        ev_act = self.act_even(feat_even)
        act_logits = torch.cat((ev_act[:, :2], self.act_turn(feat_pos), self.act_turn(feat_neg), ev_act[:, 2:3]), dim=-1)
        ev_m = self.even_mode_logits(feat_even)
        m0_lg = ev_m[:, :1] + F.softplus(self.cv_hold_bias) * kf["low_env"].float()[:, None]
        logits = torch.where(valid[:, None], torch.cat((m0_lg, ev_m[:, 1:3], self.turn_mode_logit(feat_pos), self.turn_mode_logit(feat_neg), ev_m[:, 3:]), dim=1), 0.0)

        kn_idx = ((t_sec / t_max) * 3.0 - 1e-9).floor().long().clamp(0, 2)
        kn_ph = ((t_sec / t_max) * 3.0 - kn_idx.double())[:, None, :, None]
        bi = torch.arange(bsz, device=history.device)[:, None]
        mob_last = torch.tanh((v_last_spd / max(self.v_gate_mps, 0.05)) ** 2)
        r_cap = (self.alpha_prop * v_last_spd.clamp_max(1.85) * t_max.squeeze(-1)) * mob_last * float(slot0_res_scale)
        k0_x = torch.tanh(self.slot0_dx(c_even).double())
        k0_y = torch.tanh(self.slot0_dy(c_odd).double() + torch.tanh(self.pose_steer_gain.double()) * fc_lat_odd[:, None])
        ray_res0 = torch.einsum("bij,bkj->bki", g_ray, torch.stack((k0_x, k0_y), dim=-1)) * r_cap[:, None, None]
        res0 = torch.cat((torch.zeros((bsz, 1, 2), dtype=torch.float64, device=history.device), ray_res0), dim=1)
        kn0_ph = kn_ph.squeeze(1)
        delta0 = (res0[bi, kn_idx] * (1.0 - kn0_ph) + res0[bi, kn_idx + 1] * kn0_ph) * (((t_sec / t_max).clamp(0.0, 1.0) ** self.ramp_power)[:, :, None])
        anc0_base = dp0_loc[:, None, :] + v_filt_loc[:, None, :] * t_sec[:, :, None]
        s0_raw = anc0_base + delta0
        slot0_loc = torch.stack((torch.where(anc0_base[:, :, 0] >= 0.0, s0_raw[:, :, 0].clamp_min(0.0), s0_raw[:, :, 0]), s0_raw[:, :, 1]), dim=-1)

        ce_d, co_d, cp_d, cn_d = c_even.detach(), c_odd.detach(), c_pos.detach(), c_neg.detach()
        s_dx, s_dy = self.slot125_dx(ce_d).view(bsz, 3, 3), self.slot125_dy(co_d).view(bsz, 3, 3)
        tp_p, tp_n = self.turn_pair_knots(cp_d).view(bsz, 3, 2), self.turn_pair_knots(cn_d).view(bsz, 3, 2)
        res5 = torch.cat((torch.stack((s_dx[:, :2], s_dy[:, :2]), dim=-1), tp_p[:, None], torch.stack((tp_n[..., 0], -tp_n[..., 1]), dim=-1)[:, None], torch.stack((s_dx[:, 2:], s_dy[:, 2:]), dim=-1)), dim=1).double()
        res5 = torch.cat((torch.zeros_like(res5[:, :, :1]), res5), dim=2)
        mi = torch.arange(5, device=history.device)[None, :, None]
        mob5 = torch.tanh((chord_len / 0.25) ** 2)
        damp5 = torch.ones((bsz, 5, t_sec.size(1), 2), dtype=torch.float64, device=history.device); damp5[:, 1:] = mob5[:, None, None, None]
        delta5 = (res5[bi[:, None], mi, kn_idx[:, None, :]] * (1.0 - kn_ph) + res5[bi[:, None], mi, (kn_idx + 1)[:, None, :]] * kn_ph) * damp5
        v_walk = (0.95 + 0.35 * torch.tanh(self.v_walk_head(ce_d).squeeze(-1))).double()
        s_acc = (v_walk - v_filt_loc[:, 0]).clamp_min(0.45)[:, None] * (t_sec - 0.45 * (1.0 - torch.exp(-t_sec / 0.45)))
        anc1 = anc0_base + torch.stack((s_acc, 0.45 * fc_lat_odd.detach()[:, None] * s_acc), dim=-1)
        anc2 = dp0_loc[:, None, :] + v_filt_loc[:, None, :] * (0.55 * (1.0 - torch.exp(-t_sec[:, :, None] / 0.55)))
        v_st = torch.maximum(v_filt_loc[:, 0], 0.65 * mob5)[:, None]
        th_t = 0.60 * (t_sec / 1.8).clamp(0.0, 1.0)
        anc3 = dp0_loc[:, None, :] + torch.stack((v_st * t_sec * torch.cos(0.5 * th_t), v_st * t_sec * torch.sin(0.5 * th_t) + 0.5 * v_filt_loc[:, 1:2] * t_sec), dim=-1)
        anc4 = dp0_loc[:, None, :] + torch.stack((v_st * t_sec * torch.cos(0.5 * th_t), -v_st * t_sec * torch.sin(0.5 * th_t) + 0.5 * v_filt_loc[:, 1:2] * t_sec), dim=-1)
        anc5 = dp0_loc[:, None, :] + 0.55 * (v_filt_loc[:, None, :] * t_sec[:, :, None])
        paths_loc = torch.cat((slot0_loc[:, None], torch.stack((anc1, anc2, anc3, anc4, anc5), dim=1) + delta5), dim=1)
        return {"paths": origin.double()[:, None, :, :] + torch.einsum("bkts,bws->bktw", paths_loc, basis.double()), "logits": logits, "act_logits": act_logits, "valid": valid, "gate_upper": g_up, "gate_lower": g_lo}
