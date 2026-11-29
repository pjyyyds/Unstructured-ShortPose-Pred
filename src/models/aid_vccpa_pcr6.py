"""Wave 32: Angular-Innovation Deadzoned Pose & Vehicle-Corridor CPA Passivity-Ray O(2) Model (AID-VCCPA)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from src.models.passivity_ray_pcr6 import O2PassivityRay6SlotNet
from src.models.ray_kalman_and_cusum import anisotropic_ray_kalman_filter
from src.models.tm_ray_rkr6 import compute_unitless_ray_gain_matrix


def compute_aid_pose_precursor(
    pv_local: torch.Tensor,
    dfl_local: torch.Tensor,
    d_knee: torch.Tensor,
    g_up: torch.Tensor,
    use_aid: bool = True,
    deadzone_sin: float = 0.24,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact O(2)-odd lateral pose steer & O(2)-even precursor innovation gate a_pose.

    Separates genuine 5-frame rotational/biomechanical precursors from static (<14 deg) oblique-camera
    homography shoulder perspective bias on straight-walking emerging pedestrians.
    """
    fc0 = pv_local[:, 0, 0].double()
    fc4 = pv_local[:, -1, 0].double()
    n0 = torch.linalg.vector_norm(fc0, dim=-1).clamp_min(1e-6)
    n4 = torch.linalg.vector_norm(fc4, dim=-1).clamp_min(1e-6)
    has_both = ((n0 > 1e-3) & (n4 > 1e-3)).double()

    # Exact O(2)-odd 5-frame intrinsic yaw rotation sine (cancels any static camera perspective offset!)
    s_rot = has_both * ((fc0[:, 0] * fc4[:, 1] - fc0[:, 1] * fc4[:, 0]) / (n0 * n4)).clamp(-1.0, 1.0)
    s_mis = (fc4[:, 1] / n4).clamp(-1.0, 1.0)

    if not use_aid:
        return g_up.double() * s_mis, pv_local.new_ones((pv_local.size(0), 1))

    dz = float(deadzone_sin)
    s_mis_dead = torch.sign(s_mis) * F.relu(s_mis.abs() - dz) / max(1.0 - dz, 1e-4)
    fc_lat_odd = g_up.double() * (0.60 * s_rot + 0.40 * s_mis_dead)

    dfl_norm = torch.linalg.vector_norm(dfl_local.double(), dim=-1)
    dk_abs = d_knee.double().abs()
    act_sq = (
        (s_rot.abs() / 0.11).square()
        + (s_mis_dead.abs() / 0.22).square()
        + (dfl_norm / 0.10).square()
        + (dk_abs / 0.12).square()
    )
    a_pose = (0.12 + 0.88 * torch.tanh(act_sq)).float()[:, None]
    return fc_lat_odd, a_pose


def compute_vehicle_corridor_cpa_gate(
    edges: torch.Tensor,
    is_car: torch.Tensor,
    nbr_mask: torch.Tensor,
    v_last_spd: torch.Tensor,
    horizon_s: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vehicle-specific O(2)-invariant CPA collision corridor + intact smooth pedestrian crowd envelope."""
    dp = edges[:, :, 0:2].double()
    dv = edges[:, :, 2:4].double()
    dist_n = edges[:, :, 4].float()
    vrad = edges[:, :, 5].float()
    valid_m = (nbr_mask.float() > 0.5).float()
    car_f = is_car.float()

    dv_sq = dv.square().sum(dim=-1)
    dot_pv = (dp * dv).sum(dim=-1)
    t_cpa = (-dot_pv / (dv_sq + 1e-4)).clamp(0.0, float(horizon_s)).float()
    d_cpa = torch.linalg.vector_norm(dp + t_cpa.double()[:, :, None] * dv, dim=-1).float()

    car_cor = torch.exp(-((d_cpa / 1.65) ** 2))
    ped_app = (1.0 - car_f) * torch.sigmoid((vrad - 0.18) / 0.25) * torch.exp(-dist_n / 5.0)
    car_app = car_f * torch.sigmoid((vrad - 0.20) / 0.25) * torch.exp(-dist_n / 5.0) * car_cor
    w_app = (valid_m * (ped_app + car_app)).amax(dim=1)

    mob_ego = torch.tanh((v_last_spd.float() / 0.42) ** 2)
    perp_d = torch.sqrt((dist_n.square() - (dot_pv.float() / dv_sq.sqrt().clamp_min(0.25).float()).square()).clamp_min(0.0))
    w_gap = mob_ego * (valid_m * car_f * torch.sigmoid((-vrad - 0.22) / 0.30) * torch.exp(-((perp_d / 1.55) ** 2)) * torch.exp(-dist_n / 4.2)).amax(dim=1)
    w_nbr_act = torch.maximum(w_app, 0.45 * w_gap)

    edge_cor_w = (1.0 - car_f) + car_f * torch.exp(-((d_cpa / 2.15) ** 2))
    eff_vr = valid_m * F.relu(vrad) * edge_cor_w
    max_vr = eff_vr.amax(dim=1)
    min_ttc_inv = (eff_vr / dist_n.clamp_min(0.5)).amax(dim=1)
    car_conf = (valid_m * car_f * (vrad > 0.25).float() * (d_cpa < 1.75).float()).amax(dim=1)
    risk_f = torch.stack((w_app, w_gap, max_vr / 3.0, min_ttc_inv, car_conf), dim=-1)
    return w_nbr_act, risk_f, edge_cor_w


class O2AIDPoseVehicleCPAPassivityRay6SlotNet(O2PassivityRay6SlotNet):
    """Zero-extra-parameter (24,299 params) O(2) model combining Viewing-Ray Gain, VC-CPA, & AID-Pose."""

    def __init__(
        self,
        use_pose: bool = True,
        use_interaction: bool = True,
        use_ray_aniso_gain: bool = True,
        use_aid_pose: bool = True,
        v_gate_mps: float = 0.42,
        alpha_prop: float = 0.28,
        ramp_power: float = 1.50,
        ray_cfg: dict[str, float] | None = None,
    ) -> None:
        super().__init__(
            use_pose=use_pose,
            use_interaction=use_interaction,
            use_ray_aniso_gain=use_ray_aniso_gain,
            v_gate_mps=v_gate_mps,
            alpha_prop=alpha_prop,
            ramp_power=ramp_power,
            ray_cfg=ray_cfg,
        )
        self.use_aid_pose = bool(use_aid_pose)

    def _interaction_gates(
        self,
        edges: torch.Tensor,
        is_car: torch.Tensor,
        nbr_mask: torch.Tensor,
        v_last_spd: torch.Tensor,
        horizon_s: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return compute_vehicle_corridor_cpa_gate(edges, is_car, nbr_mask, v_last_spd, horizon_s=horizon_s)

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
        from scripts.ppt_mainline_o2_models import local_frenet_with_pose
        from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility

        bsz, t_obs, _ = history.shape
        use_p = self.use_pose and (m_pose is not None) and (pose_vec_world is not None) and (bio_even is not None)
        pvw_m = (pose_vec_world * m_pose[:, None, None, None].to(pose_vec_world.dtype)) if use_p else None
        origin, basis, valid = local_frenet_with_pose(history, pvw_m, use_pose_backup=use_p)
        body = (history - origin) @ basis
        dt_s = history.new_full((bsz, t_obs - 1), 0.1) if obs_dt is None else obs_dt.to(history.dtype).clamp_min(1e-4)
        vel = torch.cat((torch.zeros_like(body[:, :1]), (body[:, 1:] - body[:, :-1]) / dt_s[:, :, None]), dim=1)
        spd = torch.linalg.vector_norm(vel, dim=2, keepdim=True)

        kf = anisotropic_ray_kalman_filter(history, dt_s, jac_uv_world=jac_uv_world, bbox_h=bbox_h, ank_conf=ank_conf, **self.ray_cfg)
        dp0_loc = torch.einsum("bk,bks->bs", kf["p_filt"] - history[:, -1].double(), basis.double())
        v_filt_loc = torch.einsum("bk,bks->bs", kf["v_filt"], basis.double())
        v_last_w = (history[:, -1] - history[:, -2]).double() / dt_s[:, -1:].double()
        v_last_spd = torch.linalg.vector_norm(v_last_w, dim=-1)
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
        if self.use_interaction and edges is not None and is_car is not None and nbr_mask is not None:
            w_nbr_act, risk_f, edge_cor_w = self._interaction_gates(
                edges, is_car, nbr_mask, v_last_spd, float(t_max[0, 0].item())
            )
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


def compute_social_corridor_cpa_gate(
    edges: torch.Tensor,
    is_car: torch.Tensor,
    nbr_mask: torch.Tensor,
    v_last_spd: torch.Tensor,
    horizon_s: float = 3.0,
    r_ped_m: float = 1.75,
    r_car_m: float = 1.65,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All-neighbor O(2)-invariant CPA corridor (r_ped=1.75m, r_car=1.65m): filters >3m sidewalk/lane passers while keeping crowd flow."""
    dp = edges[:, :, 0:2].double()
    dv = edges[:, :, 2:4].double()
    dist_n = edges[:, :, 4].float()
    vrad = edges[:, :, 5].float()
    valid_m = (nbr_mask.float() > 0.5).float()
    car_f = is_car.float()

    dv_sq = dv.square().sum(dim=-1)
    dot_pv = (dp * dv).sum(dim=-1)
    t_cpa = (-dot_pv / (dv_sq + 1e-4)).clamp(0.0, float(horizon_s)).float()
    d_cpa = torch.linalg.vector_norm(dp + t_cpa.double()[:, :, None] * dv, dim=-1).float()

    r_cor = float(r_ped_m) * (1.0 - car_f) + float(r_car_m) * car_f
    cor_w = torch.exp(-((d_cpa / r_cor) ** 2))
    w_app = (valid_m * torch.sigmoid((vrad - 0.18) / 0.25) * torch.exp(-dist_n / 5.0) * cor_w).amax(dim=1)

    mob_ego = torch.tanh((v_last_spd.float() / 0.42) ** 2)
    perp_d = torch.sqrt((dist_n.square() - (dot_pv.float() / dv_sq.sqrt().clamp_min(0.25).float()).square()).clamp_min(0.0))
    w_gap = mob_ego * (valid_m * car_f * torch.sigmoid((-vrad - 0.22) / 0.30) * torch.exp(-((perp_d / 1.55) ** 2)) * torch.exp(-dist_n / 4.2)).amax(dim=1)
    w_nbr_act = torch.maximum(w_app, 0.45 * w_gap)

    edge_cor_w = torch.exp(-((d_cpa / (r_cor * 1.30)) ** 2))
    eff_vr = valid_m * F.relu(vrad) * cor_w
    risk_f = torch.stack((w_app, w_gap, eff_vr.amax(dim=1) / 3.0, (eff_vr / dist_n.clamp_min(0.5)).amax(dim=1), (valid_m * car_f * (vrad > 0.25).float() * (d_cpa < 1.75).float()).amax(dim=1)), dim=-1)
    return w_nbr_act, risk_f, edge_cor_w


class O2AIDSocialCPAPassivityRay6SlotNet(O2AIDPoseVehicleCPAPassivityRay6SlotNet):
    """Zero-extra-parameter (24,299 params) O(2) model uniting Viewing-Ray Gain, Social+Vehicle CPA Corridor (1.75m/1.65m), & AID-Pose."""

    def _interaction_gates(self, edges: torch.Tensor, is_car: torch.Tensor, nbr_mask: torch.Tensor, v_last_spd: torch.Tensor, horizon_s: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return compute_social_corridor_cpa_gate(edges, is_car, nbr_mask, v_last_spd, horizon_s=horizon_s)
