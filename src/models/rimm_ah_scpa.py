"""Wave 38A: Von Neumann Roughness IMM Anchor & Unlocked 4-Knot Adaptive-Horizon SCPA Network (RIMM-SCPA)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.ppt_mainline_o2_models import local_frenet_with_pose
from src.models.aid_vccpa_pcr6 import compute_aid_pose_precursor, compute_social_corridor_cpa_gate
from src.models.deocc_usable_scpa import compute_usable_pose_envelope
from src.models.emergence_kalman_residual_6slot import compute_split_anatomical_covisibility
from src.models.tm_ray_rkr6 import compute_unitless_ray_gain_matrix


def compute_von_neumann_rimm_anchor(
    history: torch.Tensor,
    obs_dt: torch.Tensor | None = None,
    fut_times_s: torch.Tensor | None = None,
    g_acc: float = 0.0,
    tau_acc: float = 0.45,
    tau_rough: float = 0.78,
    w_rough: float = 0.80,
    d_acc_min: float = 0.52,
    sigma_js: float = 0.0,
    d_ref: float = 0.55,
) -> dict[str, torch.Tensor]:
    """Exact O(2)-equivariant Von Neumann Roughness IMM velocity & damped 2nd-order trajectory anchor."""
    bsz, t_obs, _ = history.shape
    h = history.double()
    dt = h.new_full((bsz, t_obs - 1), 0.1) if obs_dt is None else obs_dt.double().clamp_min(1e-4)
    t_sec = torch.arange(1, 31, dtype=torch.float64, device=h.device)[None, :] * 0.1 if fut_times_s is None else fut_times_s.double()

    # Exact cumulative observation timestamps relative to t_0 = 0
    t_cum = torch.cat((h.new_zeros((bsz, 1)), torch.cumsum(dt, dim=1)), dim=1)
    t_rel = t_cum - t_cum[:, -1:]
    t_centered = t_rel - t_rel.mean(dim=1, keepdim=True)
    h_centered = h - h.mean(dim=1, keepdim=True)
    denom_ols = t_centered.square().sum(dim=1, keepdim=True).clamp_min(1e-12)
    v_ols5 = (t_centered[:, :, None] * h_centered).sum(dim=1) / denom_ols

    diffs = h[:, 1:] - h[:, :-1]
    vels = diffs / dt[:, :, None]
    v_last = vels[:, -1]
    path_len = torch.linalg.vector_norm(diffs, dim=-1).sum(dim=-1)
    chord_len = torch.linalg.vector_norm(h[:, -1] - h[:, 0], dim=-1)
    low_env = torch.exp(-((path_len / max(float(d_ref), 0.10)) ** 2))

    if t_obs >= 3:
        dv = vels[:, 1:] - vels[:, :-1]
        v_mean = vels.mean(dim=1, keepdim=True)
        r_rough = (dv.square().sum(dim=(1, 2)) + 1e-8) / (2.0 * (vels - v_mean).square().sum(dim=(1, 2)) + 1e-8)
    else:
        r_rough = h.new_ones(bsz)

    w_jit = ((r_rough - float(tau_rough)) / max(float(w_rough), 0.10)).clamp(0.0, 0.85)[:, None]
    s_js = 1.0 - low_env * ((float(sigma_js) ** 2) / (chord_len.square() + float(sigma_js) ** 2 + 1e-12))
    v_base = s_js[:, None] * ((1.0 - w_jit) * v_last + w_jit * v_ols5)

    span_s = (dt[:, 1:].sum(dim=1) - 0.5 * dt[:, -1] + 0.5 * dt[:, 0]).clamp_min(0.12)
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
    return {
        "v_base": v_base, "v_ols5": v_ols5, "v_last": v_last, "a_cap": a_cap,
        "r_rough": r_rough, "low_env": low_env, "disp_world": disp_w,
    }


def calibrate_source_rimm_params(
    hist_src: torch.Tensor,
    obs_dt_src: torch.Tensor,
    fut_s_src: torch.Tensor,
    truth_src: torch.Tensor,
    src_grp: np.ndarray | None = None,
) -> dict[str, float]:
    """Select (g_acc, tau_acc, tau_rough) strictly on source training folds (includes exact Last-2 CV fallback)."""
    with torch.inference_mode():
        p0 = hist_src[:, -1:, :].double()
        gt = truth_src.double()
        grp_t = None if src_grp is None else np.asarray(src_grp)
        u_g = [] if grp_t is None else sorted(set(grp_t.tolist()))

        def _score(cfg: dict[str, float]) -> float:
            disp = compute_von_neumann_rimm_anchor(hist_src, obs_dt_src, fut_s_src, **cfg)["disp_world"]
            ade = torch.linalg.vector_norm(p0 + disp - gt, dim=-1).mean(dim=-1).cpu().numpy()
            if len(u_g) >= 2:
                gm = float(np.mean([ade[grp_t == g].mean() for g in u_g if np.any(grp_t == g)]))
                return 0.5 * gm + 0.5 * float(ade.mean())
            return float(ade.mean())

        best = {"g_acc": 0.0, "tau_acc": 0.45, "tau_rough": 10.0, "w_rough": 0.80, "d_acc_min": 0.52, "sigma_js": 0.0}
        best_s = _score(best)
        t_obs = hist_src.size(1)
        tr_grid = (10.0,) if t_obs < 3 else (10.0, 0.90, 0.75)
        ga_grid = (0.0,) if t_obs < 3 else (0.0, 0.18, 0.32, 0.45)
        ta_grid = (0.45,) if t_obs < 3 else (0.35, 0.55)
        for s_js in (0.0, 0.035, 0.065, 0.095):
            for tr_v in tr_grid:
                for ga in ga_grid:
                    for ta in ta_grid:
                        cand = {
                            "g_acc": float(ga), "tau_acc": float(ta), "tau_rough": float(tr_v),
                            "w_rough": 0.80, "d_acc_min": 0.52, "sigma_js": float(s_js),
                        }
                        sc = _score(cand)
                        if sc + 1e-7 < best_s:
                            best_s, best = sc, cand
        return best


def compute_weiszfeld_geometric_median(
    paths: np.ndarray,
    mode_logits: np.ndarray,
    cal_act_probs: np.ndarray | None = None,
    beta: float = 0.20,
    n_iter: int = 12,
) -> np.ndarray:
    """Exact O(2)-equivariant Weiszfeld spatial L1-median minimizing sum_k pi_k ||y_t - Y^{(k)}_t||_2."""
    lg = mode_logits - mode_logits.max(axis=1, keepdims=True)
    log_pi = lg - np.log(np.exp(lg).sum(axis=1, keepdims=True))
    if cal_act_probs is not None:
        slot_p = np.column_stack((
            cal_act_probs[:, 4], cal_act_probs[:, 0], cal_act_probs[:, 1],
            cal_act_probs[:, 2], cal_act_probs[:, 3], cal_act_probs[:, 4],
        ))
        log_pi = log_pi + float(beta) * np.log(np.clip(slot_p, 1e-4, 1.0 - 1e-4))
    log_pi = log_pi - log_pi.max(axis=1, keepdims=True)
    pi = np.exp(log_pi)
    pi = pi / np.maximum(pi.sum(axis=1, keepdims=True), 1e-8)  # (N, K)

    y = (pi[:, :, None, None] * paths).sum(axis=1)  # (N, T, 2)
    for _ in range(n_iter):
        dist = np.linalg.norm(y[:, None, :, :] - paths, axis=-1)  # (N, K, T)
        w = pi[:, :, None] / np.maximum(dist, 1e-5)
        y = (w[:, :, :, None] * paths).sum(axis=1) / np.maximum(w.sum(axis=1, keepdims=True), 1e-8)[:, 0, :, None]
    return y


class O2RIMMAdaptiveHorizonSCPA6SlotNet(nn.Module):
    """O(2)-equivariant 4-knot Adaptive-Horizon SCPA network with Von Neumann RIMM anchor & usable-50px shutoff."""

    def __init__(
        self,
        use_pose: bool = True,
        use_interaction: bool = True,
        use_ray_aniso_gain: bool = True,
        use_aid_pose: bool = True,
        use_usable_shutoff: bool = True,
        skeleton_only_reach: bool = False,
        rimm_cfg: dict[str, float] | None = None,
        v_gate_mps: float = 0.34,
        alpha_prop: float = 0.58,
        beta_turn: float = 0.22,
        ramp_power: float = 1.12,
    ) -> None:
        super().__init__()
        self.use_pose = bool(use_pose)
        self.use_interaction = bool(use_interaction)
        self.use_ray_aniso_gain = bool(use_ray_aniso_gain)
        self.use_aid_pose = bool(use_aid_pose)
        self.use_usable_shutoff = bool(use_usable_shutoff)
        self.skeleton_only_reach = bool(skeleton_only_reach)
        self.rimm_cfg = rimm_cfg or {"g_acc": 0.0, "tau_acc": 0.45, "tau_rough": 0.85, "w_rough": 0.80, "d_acc_min": 0.52}
        self.v_gate_mps = float(v_gate_mps)
        self.alpha_prop = float(alpha_prop)
        self.beta_turn = float(beta_turn)
        self.ramp_power = float(ramp_power)

        self.motion = nn.GRU(5, 48, batch_first=True)
        self.kin_aux_mlp = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 48))
        self.ctx_proj = nn.Sequential(nn.LayerNorm(48), nn.Linear(48, 48), nn.SiLU())

        self.q_gamma_raw = nn.Parameter(torch.tensor(-0.20))
        self.q_w_raw = nn.Parameter(torch.tensor([0.55, 0.55, 0.30, 0.30]))
        self.q_bias = nn.Parameter(torch.tensor(-0.05))
        self.pose_in = nn.Linear(16, 24)
        self.pose_gru = nn.GRU(24, 24, batch_first=True)
        self.dpose_even_mlp = nn.Sequential(nn.Linear(11, 24), nn.SiLU(), nn.Linear(24, 24))
        self.dpose_odd_lin = nn.Linear(3, 24, bias=False)
        self.pose_proj = nn.Linear(24, 48, bias=False)
        nn.init.zeros_(self.pose_proj.weight)

        self.edge_mlp = nn.Sequential(nn.Linear(8, 32), nn.SiLU(), nn.Linear(32, 48))
        self.edge_att = nn.Linear(96, 1)
        self.null_logit = nn.Parameter(torch.tensor(1.4))
        self.graph_proj = nn.Linear(48, 48, bias=False)
        nn.init.zeros_(self.graph_proj.weight)

        self.slot0_dx = nn.Linear(48, 4)
        self.slot0_dy = nn.Linear(48, 4, bias=False)
        nn.init.zeros_(self.slot0_dx.weight)
        nn.init.zeros_(self.slot0_dx.bias)
        nn.init.zeros_(self.slot0_dy.weight)
        self.pose_steer_gain = nn.Parameter(torch.tensor(0.0))

        self.v_walk_head = nn.Linear(48, 1)
        self.slot125_dx = nn.Linear(48, 3 * 4)
        self.slot125_dy = nn.Linear(48, 3 * 4, bias=False)
        self.turn_pair_knots = nn.Linear(48, 4 * 2)
        for m in (self.v_walk_head, self.slot125_dx, self.turn_pair_knots):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)
        nn.init.normal_(self.slot125_dy.weight, std=0.01)

        self.even_mode_logits = nn.Linear(48 + 24 + 5, 4)
        self.turn_mode_logit = nn.Linear(48 + 24 + 5, 1)
        self.act_even = nn.Linear(48 + 24 + 5, 3)
        self.act_turn = nn.Linear(48 + 24 + 5, 1)
        self.cv_hold_bias = nn.Parameter(torch.tensor(0.80))

    def _split_gates(self, q_vec: torch.Tensor, q_up: torch.Tensor, q_lo: torch.Tensor, m_pose: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        qc = q_vec.clamp(0.0, 1.0).float()
        if qc.ndim == 1:
            qc = qc[:, None].expand(-1, 4)
        elif qc.size(1) < 4:
            qc = F.pad(qc, (0, 4 - qc.size(1)), value=1.0)
        else:
            qc = qc[:, :4]
        gamma = F.softplus(self.q_gamma_raw) + 0.20
        base = m_pose.float() * ((qc[:, 0] * qc[:, 1]).clamp_min(1e-6) ** gamma) * torch.sigmoid(self.q_bias + (qc - 0.5) @ F.softplus(self.q_w_raw))
        return base * q_up.clamp(0.0, 1.0).float(), base * q_lo.clamp(0.0, 1.0).float()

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
        t_sec = torch.arange(1, 31, dtype=torch.float64, device=history.device)[None, :] * 0.1 if fut_times_s is None else fut_times_s.double()
        t_max = t_sec[:, -1:].clamp_min(1.0)

        rimm = compute_von_neumann_rimm_anchor(history, dt_s, t_sec, **self.rimm_cfg)
        anc0_base = torch.einsum("btk,bks->bts", rimm["disp_world"], basis.double())
        v_base_loc = torch.einsum("bk,bks->bs", rimm["v_base"], basis.double())
        v_base_spd = torch.linalg.vector_norm(rimm["v_base"], dim=-1)
        v_ols5_spd = torch.linalg.vector_norm(rimm["v_ols5"], dim=-1)
        path_len = torch.linalg.vector_norm(history[:, 1:] - history[:, :-1], dim=-1).sum(dim=-1).double()
        chord_len = torch.linalg.vector_norm(history[:, -1] - history[:, 0], dim=-1).double()
        a_par = (rimm["a_cap"] * basis[:, :, 0].double()).sum(dim=-1)
        if t_obs >= 3:
            v_prev, v_cur = vel[:, -2].double(), vel[:, -1].double()
            yaw_abs = torch.atan2((v_prev[:, 0] * v_cur[:, 1] - v_prev[:, 1] * v_cur[:, 0]).abs(), (v_prev * v_cur).sum(dim=-1).clamp_min(1e-4))
        else:
            yaw_abs = torch.zeros_like(path_len)

        g_ray = compute_unitless_ray_gain_matrix(jac_uv_world if self.use_ray_aniso_gain else None, basis)
        kin8 = torch.stack((path_len, chord_len, v_base_spd, v_ols5_spd, rimm["r_rough"].clamp(0.0, 4.0), a_par, yaw_abs, g_ray[:, 0, 0]), dim=-1).float()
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
        m0_lg = ev_m[:, :1] + F.softplus(self.cv_hold_bias) * rimm["low_env"].float()[:, None]
        logits = torch.where(valid[:, None], torch.cat((m0_lg, ev_m[:, 1:3], self.turn_mode_logit(feat_pos), self.turn_mode_logit(feat_neg), ev_m[:, 3:]), dim=1), 0.0)

        kn_idx = ((t_sec / t_max) * 4.0 - 1e-9).floor().long().clamp(0, 3)
        kn_ph = ((t_sec / t_max) * 4.0 - kn_idx.double())[:, None, :, None]
        bi = torch.arange(bsz, device=history.device)[:, None]
        mob_last = torch.tanh((v_base_spd / max(self.v_gate_mps, 0.05)) ** 2)
        turn_boost = self.beta_turn * (w_nbr_act.double() + fc_lat_odd.abs()) * t_max.squeeze(-1) * torch.tanh((v_base_spd / 0.20) ** 2)
        if self.skeleton_only_reach:
            r_cap = (2.10 * t_max.squeeze(-1)).expand(bsz) * float(slot0_res_scale)
        else:
            r_cap = (self.alpha_prop * v_base_spd.clamp_max(2.10) * t_max.squeeze(-1) + turn_boost) * mob_last * float(slot0_res_scale)
        k0_x = torch.tanh(self.slot0_dx(c_even).double())
        k0_y = torch.tanh(self.slot0_dy(c_odd).double() + torch.tanh(self.pose_steer_gain.double()) * fc_lat_odd[:, None])
        ray_res0 = torch.einsum("bij,bkj->bki", g_ray, torch.stack((k0_x, k0_y), dim=-1)) * r_cap[:, None, None]
        res0 = torch.cat((torch.zeros((bsz, 1, 2), dtype=torch.float64, device=history.device), ray_res0), dim=1)
        kn0_ph = kn_ph.squeeze(1)
        delta0 = (res0[bi, kn_idx] * (1.0 - kn0_ph) + res0[bi, kn_idx + 1] * kn0_ph) * (((t_sec / t_max).clamp(0.0, 1.0) ** self.ramp_power)[:, :, None])
        s0_raw = anc0_base + delta0
        if self.skeleton_only_reach:
            slot0_loc = s0_raw
        else:
            slot0_loc = torch.stack((torch.where(anc0_base[:, :, 0] >= 0.0, s0_raw[:, :, 0].clamp_min(0.0), s0_raw[:, :, 0]), s0_raw[:, :, 1]), dim=-1)

        ce_d, co_d, cp_d, cn_d = c_even.detach(), c_odd.detach(), c_pos.detach(), c_neg.detach()
        s_dx, s_dy = self.slot125_dx(ce_d).view(bsz, 3, 4), self.slot125_dy(co_d).view(bsz, 3, 4)
        tp_p, tp_n = self.turn_pair_knots(cp_d).view(bsz, 4, 2), self.turn_pair_knots(cn_d).view(bsz, 4, 2)
        res5 = torch.cat((torch.stack((s_dx[:, :2], s_dy[:, :2]), dim=-1), tp_p[:, None], torch.stack((tp_n[..., 0], -tp_n[..., 1]), dim=-1)[:, None], torch.stack((s_dx[:, 2:], s_dy[:, 2:]), dim=-1)), dim=1).double()
        res5 = torch.cat((torch.zeros_like(res5[:, :, :1]), res5), dim=2)
        mi = torch.arange(5, device=history.device)[None, :, None]
        mob5 = torch.tanh((chord_len / 0.25) ** 2)
        damp5 = torch.ones((bsz, 5, t_sec.size(1), 2), dtype=torch.float64, device=history.device); damp5[:, 1:] = mob5[:, None, None, None]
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


def rimm_ah_scpa_loss(
    out: dict[str, torch.Tensor],
    truth: torch.Tensor,
    hist: torch.Tensor,
    w_sample: torch.Tensor,
    y_act: torch.Tensor,
    valid_act: torch.Tensor,
    pos_weight: torch.Tensor,
    fde_weight: float = 0.16,
    act_weight: float = 0.30,
) -> torch.Tensor | None:
    """Direct 6cm-Charbonnier ADE + Endpoint FDE supervision on Slot-0 + decoupled 6-slot maneuver loss."""
    vm = out["valid"]
    if not torch.any(vm):
        return None
    p6, gt = out["paths"][vm], truth[vm, None]
    ws = w_sample[vm].double()
    pl = torch.linalg.vector_norm(hist[vm, 1:] - hist[vm, :-1], dim=-1).sum(dim=-1).double()
    w_reg0 = torch.where(pl < 0.55, 1.65 * ws, ws)
    d = torch.linalg.vector_norm(p6 - gt, dim=-1)
    charb0 = torch.sqrt(d[:, 0].square() + 0.0036) - 0.06
    slot0_l = (1.0 - float(fde_weight)) * charb0.mean(dim=-1) + float(fde_weight) * charb0[:, -1]
    huber = (torch.sqrt(d.square() + 0.04) - 0.20).mean(dim=-1)
    ade = d.detach().mean(dim=-1)
    ya = (y_act[vm] & valid_act[vm]).bool()
    slot_reg = huber[:, 1:].amin(dim=1)
    for ci, si in ((0, 1), (1, 2), (2, 3), (3, 4)):
        slot_reg = torch.where(ya[:, ci], 0.65 * huber[:, si] + 0.35 * slot_reg, slot_reg)
    slot_reg = torch.where(ya[:, 4] & (~ya[:, :4].any(dim=1)), 0.50 * huber[:, 5] + 0.50 * slot_reg, slot_reg)
    soft = (-ade / 0.15).softmax(dim=1).to(out["logits"].dtype)
    cls_l = -(soft * out["logits"][vm].log_softmax(dim=1)).sum(dim=1).double()
    bce = F.binary_cross_entropy_with_logits(out["act_logits"][vm], y_act[vm].float(), pos_weight=pos_weight, reduction="none")
    va_f = valid_act[vm].float()
    act_l = ((bce * va_f).sum(dim=1) / va_f.sum(dim=1).clamp_min(1.0)).double()
    l0 = (slot0_l * w_reg0).sum() / w_reg0.sum().clamp_min(1e-8)
    lm = ((0.55 * slot_reg + 0.20 * cls_l + float(act_weight) * act_l) * ws).sum() / ws.sum().clamp_min(1e-8)
    return l0 + lm
