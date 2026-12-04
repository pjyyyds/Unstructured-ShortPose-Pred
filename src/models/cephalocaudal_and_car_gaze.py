"""Wave 42B/D: Kalantarov (2018) cephalocaudal body-part decomposition & Kooij (2019) car-gaze cues.

References:
  - Kalantarov, Riemer, & Oron-Gilad (2018), Transp. Res. Part F 53:155-171.
  - Kooij, Flohr, Pool, & Gavrila (2019), IJCV 127(3):239-262.
"""
from __future__ import annotations

import numpy as np
import torch


def _earliest_to_latest_delta(seq: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute earliest-to-latest valid delta along axis=1 for seq (N, T, ...) and bool mask (N, T)."""
    n, t = mask.shape
    out = np.zeros((n, *seq.shape[2:]), dtype=np.float64)
    for i in range(n):
        idx = np.flatnonzero(mask[i])
        if len(idx) >= 2:
            out[i] = seq[i, idx[-1]] - seq[i, idx[0]]
    return out


def extract_coco17_cephalocaudal_and_gaze(
    kpts_2d: np.ndarray,
    bbox_2d: np.ndarray,
    pose_vec_world: np.ndarray,
    bio_even: np.ndarray,
    signed_knee: np.ndarray,
    conf_min: float = 0.28,
) -> dict[str, np.ndarray]:
    """Extract Kalantarov upper-body (head/shoulder/trunk) vs. lower-limb & world head-gaze vectors."""
    kp = np.asarray(kpts_2d, dtype=np.float64)
    bb = np.asarray(bbox_2d, dtype=np.float64)
    pv = np.asarray(pose_vec_world, dtype=np.float64)
    be = np.asarray(bio_even, dtype=np.float64)
    sk = np.asarray(signed_knee, dtype=np.float64)
    n, t_obs, _, _ = kp.shape

    bh = np.maximum(bb[:, :, 3], 1.0)
    usable_px = np.isfinite(bb[:, :, 3]) & (bb[:, :, 3] >= 50.0)
    good = np.isfinite(kp).all(axis=-1) & (kp[:, :, :, 2] >= conf_min) & usable_px[:, :, None]

    # Head centroid from COCO 0..4 (nose, eyes, ears) weighted by confidence
    hw = np.where(good[:, :, :5], kp[:, :, :5, 2], 0.0)
    head_ok = (hw.sum(axis=-1) > 1e-4)
    head_uv = np.sum(kp[:, :, :5, :2] * hw[:, :, :, None], axis=2) / np.maximum(hw.sum(axis=-1, keepdims=True), 1e-6)

    sh_ok = good[:, :, 5] & good[:, :, 6]
    hp_ok = good[:, :, 11] & good[:, :, 12]
    up_ok = head_ok & sh_ok & hp_ok
    kn_ok = good[:, :, 13] & good[:, :, 14]
    an_ok = good[:, :, 15] & good[:, :, 16]
    lo_ok = kn_ok & an_ok

    sh_uv = 0.5 * (kp[:, :, 5, :2] + kp[:, :, 6, :2])
    hp_uv = 0.5 * (kp[:, :, 11, :2] + kp[:, :, 12, :2])
    rel_head_hip = np.where(up_ok[:, :, None], (head_uv - hp_uv) / bh[:, :, None], 0.0)
    rel_sh_hip = np.where((sh_ok & hp_ok)[:, :, None], (sh_uv - hp_uv) / bh[:, :, None], 0.0)
    rel_head_sh = np.where((head_ok & sh_ok)[:, :, None], (head_uv - sh_uv) / bh[:, :, None], 0.0)

    d_head_hip = np.linalg.norm(_earliest_to_latest_delta(rel_head_hip, up_ok), axis=-1)
    d_sh_hip = np.linalg.norm(_earliest_to_latest_delta(rel_sh_hip, sh_ok & hp_ok), axis=-1)
    d_head_sh = np.linalg.norm(_earliest_to_latest_delta(rel_head_sh, head_ok & sh_ok), axis=-1)
    trunk_tilt_mean = np.linalg.norm(rel_sh_hip, axis=-1).mean(axis=1)
    world_lean_chg = np.linalg.norm(_earliest_to_latest_delta(pv[:, :, 1, :], sh_ok & hp_ok), axis=-1)
    world_cor_chg = np.linalg.norm(_earliest_to_latest_delta(pv[:, :, 0, :], sh_ok & hp_ok), axis=-1)

    vis_upper = up_ok.mean(axis=1)
    vis_sh_hip = (sh_ok & hp_ok).mean(axis=1)
    vis_lower = lo_ok.mean(axis=1)

    # Head-turn rotation of coronal shoulder vector in world BEV
    f_cor = pv[:, :, 0, :]  # (N, T, 2), world coronal normal
    f_norm = np.linalg.norm(f_cor, axis=-1, keepdims=True)
    u_cor = np.where(f_norm > 1e-4, f_cor / np.maximum(f_norm, 1e-4), 0.0)
    # Facial nose/eyes (0,1,2) lateral shift along shoulder axis -> head yaw offset relative to shoulders
    fw = np.where(good[:, :, :3], kp[:, :, :3, 2], 0.0)
    face_ok = (fw.sum(axis=-1) > 1e-4) & sh_ok & (f_norm[..., 0] > 1e-4)
    face_uv = np.sum(kp[:, :, :3, :2] * fw[:, :, :, None], axis=2) / np.maximum(fw.sum(axis=-1, keepdims=True), 1e-6)
    sh_vec = kp[:, :, 5, :2] - kp[:, :, 6, :2]
    sh_len = np.maximum(np.linalg.norm(sh_vec, axis=-1), 4.0)
    head_yaw_sin = np.where(
        face_ok,
        np.clip(((face_uv - sh_uv) * sh_vec).sum(axis=-1) / (sh_len ** 2), -0.65, 0.65),
        0.0,
    )
    head_yaw_cos = np.sqrt(np.maximum(1.0 - head_yaw_sin ** 2, 1e-4))
    u_left_cor = np.stack([-u_cor[:, :, 1], u_cor[:, :, 0]], axis=-1)
    u_gaze_world = head_yaw_cos[:, :, None] * u_cor + head_yaw_sin[:, :, None] * u_left_cor

    upper_feat10 = np.column_stack([
        vis_upper,
        vis_sh_hip,
        d_head_hip,
        d_sh_hip,
        d_head_sh,
        trunk_tilt_mean,
        world_lean_chg,
        world_cor_chg,
        be[:, :, 4].mean(axis=1) * (vis_sh_hip > 0),
        np.abs(be[:, -2:, 9]).mean(axis=1) * (vis_sh_hip > 0),
    ])
    lower_feat8 = np.column_stack([
        vis_lower,
        be[:, :, 0].mean(axis=1) * (vis_lower > 0),
        be[:, :, 1].mean(axis=1) * (vis_lower > 0),
        be[:, :, 2].mean(axis=1) * (vis_lower > 0),
        be[:, :, 3].mean(axis=1) * (vis_lower > 0),
        np.abs(be[:, -2:, 5:9]).mean(axis=(1, 2)) * (vis_lower > 0),
        np.abs(_earliest_to_latest_delta(sk[:, :, 0], lo_ok)),
        np.abs(_earliest_to_latest_delta(be[:, :, 0], an_ok)),
    ])
    return {
        "vis_upper": vis_upper,
        "vis_sh_hip": vis_sh_hip,
        "vis_lower": vis_lower,
        "upper_feat10": upper_feat10,
        "lower_feat8": lower_feat8,
        "u_gaze_world": u_gaze_world,
        "gaze_valid": (f_norm[..., 0] > 1e-4) & (sh_ok | hp_ok),
    }


def extract_blazepose33_cephalocaudal_and_gaze(
    joints_3d: np.ndarray,
    pose_vec_world: np.ndarray,
    bio_even: np.ndarray,
    signed_knee: np.ndarray,
) -> dict[str, np.ndarray]:
    """Extract Kalantarov 3D upper-body (head/shoulder/trunk) vs. lower-limb & 3D head-gaze vectors."""
    j = np.asarray(joints_3d, dtype=np.float64)  # (N, 5, 33, 3)
    pv = np.asarray(pose_vec_world, dtype=np.float64)
    be = np.asarray(bio_even, dtype=np.float64)
    sk = np.asarray(signed_knee, dtype=np.float64)
    fin = np.isfinite(j).all(axis=-1)
    xyz = np.where(fin[..., None], j, 0.0)

    head_idx = [0, 2, 5, 7, 8]
    hm = fin[:, :, head_idx]
    head_ok = hm.any(axis=-1)
    head_xyz = np.sum(xyz[:, :, head_idx, :] * hm[..., None], axis=2) / np.maximum(hm.sum(axis=-1, keepdims=True), 1.0)

    sh_ok = fin[:, :, 11] & fin[:, :, 12]
    hp_ok = fin[:, :, 23] & fin[:, :, 24]
    up_ok = head_ok & sh_ok & hp_ok
    kn_ok = fin[:, :, 25] & fin[:, :, 26]
    an_ok = fin[:, :, 27] & fin[:, :, 28]
    lo_ok = kn_ok & an_ok

    sh_xyz = 0.5 * (xyz[:, :, 11] + xyz[:, :, 12])
    hp_xyz = 0.5 * (xyz[:, :, 23] + xyz[:, :, 24])
    rel_head_hip = np.where(up_ok[:, :, None], head_xyz[:, :, :2] - hp_xyz[:, :, :2], 0.0)
    rel_sh_hip = np.where((sh_ok & hp_ok)[:, :, None], sh_xyz[:, :, :2] - hp_xyz[:, :, :2], 0.0)
    rel_head_sh = np.where((head_ok & sh_ok)[:, :, None], head_xyz[:, :, :2] - sh_xyz[:, :, :2], 0.0)

    d_head_hip = np.linalg.norm(_earliest_to_latest_delta(rel_head_hip, up_ok), axis=-1)
    d_sh_hip = np.linalg.norm(_earliest_to_latest_delta(rel_sh_hip, sh_ok & hp_ok), axis=-1)
    d_head_sh = np.linalg.norm(_earliest_to_latest_delta(rel_head_sh, head_ok & sh_ok), axis=-1)
    trunk_tilt_mean = np.linalg.norm(rel_sh_hip, axis=-1).mean(axis=1)

    d_sh = xyz[:, :, 11, :2] - xyz[:, :, 12, :2]
    f_sh = np.where(sh_ok[:, :, None], np.stack([d_sh[..., 1], -d_sh[..., 0]], axis=-1), 0.0)
    sh_cor_chg = np.linalg.norm(_earliest_to_latest_delta(f_sh, sh_ok), axis=-1)
    lean_chg = np.linalg.norm(_earliest_to_latest_delta(pv[:, :, 1, :], sh_ok & hp_ok), axis=-1)

    vis_upper = up_ok.mean(axis=1)
    vis_sh_hip = (sh_ok & hp_ok).mean(axis=1)
    vis_lower = lo_ok.mean(axis=1)

    # 3D nose-minus-ear/shoulder forward gaze direction in XY plane
    ear_ok = fin[:, :, 7] & fin[:, :, 8] & fin[:, :, 0]
    ear_mid = 0.5 * (xyz[:, :, 7, :2] + xyz[:, :, 8, :2])
    g_raw = np.where(ear_ok[:, :, None], xyz[:, :, 0, :2] - ear_mid, f_sh)
    gn = np.linalg.norm(g_raw, axis=-1, keepdims=True)
    u_gaze_world = np.where(gn > 1e-4, g_raw / np.maximum(gn, 1e-4), 0.0)

    upper_feat10 = np.column_stack([
        vis_upper,
        vis_sh_hip,
        d_head_hip,
        d_sh_hip,
        d_head_sh,
        trunk_tilt_mean,
        lean_chg,
        sh_cor_chg,
        be[:, :, 4].mean(axis=1) * (vis_sh_hip > 0),
        np.abs(be[:, -2:, 9]).mean(axis=1) * (vis_sh_hip > 0),
    ])
    lower_feat8 = np.column_stack([
        vis_lower,
        be[:, :, 0].mean(axis=1) * (vis_lower > 0),
        be[:, :, 1].mean(axis=1) * (vis_lower > 0),
        be[:, :, 2].mean(axis=1) * (vis_lower > 0),
        be[:, :, 3].mean(axis=1) * (vis_lower > 0),
        np.abs(be[:, -2:, 5:9]).mean(axis=(1, 2)) * (vis_lower > 0),
        np.abs(_earliest_to_latest_delta(sk[:, :, 0], lo_ok)),
        np.abs(_earliest_to_latest_delta(be[:, :, 0], an_ok)),
    ])
    return {
        "vis_upper": vis_upper,
        "vis_sh_hip": vis_sh_hip,
        "vis_lower": vis_lower,
        "upper_feat10": upper_feat10,
        "lower_feat8": lower_feat8,
        "u_gaze_world": u_gaze_world,
        "gaze_valid": (gn[..., 0] > 1e-4) & (ear_ok | sh_ok),
    }


def classify_visibility_strata(vis_upper: np.ndarray, vis_lower: np.ndarray) -> dict[str, np.ndarray]:
    """Partition windows into clear full-body, upper-clear/lower-occluded, and upper-degraded."""
    vu = np.asarray(vis_upper, dtype=np.float64)
    vl = np.asarray(vis_lower, dtype=np.float64)
    return {
        "upper_and_lower_clear": (vu >= 0.60) & (vl >= 0.60),
        "upper_clear_lower_occluded": (vu >= 0.60) & (vl < 0.60),
        "upper_clear_any": vu >= 0.60,
        "upper_degraded": vu < 0.60,
    }


def mask_anatomical_pose_tensors(
    gd: dict[str, torch.Tensor],
    sc: dict[str, torch.Tensor],
    mode: str,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Construct upper-only (head/shoulder/trunk) or lower-only (knee/ankle) masked pose inputs."""
    if mode == "full":
        return gd, sc
    gd_m = dict(gd)
    sc_m = dict(sc)
    if mode == "none":
        gd_m["m_pose"] = torch.zeros_like(gd["m_pose"])
        sc_m["q_upper"] = torch.zeros_like(sc["q_upper"])
        sc_m["q_lower"] = torch.zeros_like(sc["q_lower"])
        return gd_m, sc_m

    be = gd["bio_even"].clone()
    pv = gd["pose_vec_world"].clone()
    sk = gd["signed_knee"].clone()
    db5 = sc["d_bio5"].clone()

    if mode == "upper":
        # Zero all lower-limb channels: ank_span(0), k_mean(1), k_diff(2), leg_ext(3), rates(5..8), mask(10), knee
        be[:, :, [0, 1, 2, 3, 5, 6, 7, 8, 10]] = 0.0
        sk.zero_()
        db5[:, :4] = 0.0
        sc_m["d_bio5"] = db5
        sc_m["q_lower"] = torch.zeros_like(sc["q_lower"])
        sc_m["d_knee"] = torch.zeros_like(sc["d_knee"])
    elif mode == "lower":
        # Zero all upper-body channels: tr_up(4), d_tr_up(9), coronal/lean world vectors, q_upper
        be[:, :, [4, 9]] = 0.0
        pv.zero_()
        db5[:, 4] = 0.0
        sc_m["d_bio5"] = db5
        sc_m["q_upper"] = torch.zeros_like(sc["q_upper"])
        sc_m["d_fc"] = torch.zeros_like(sc["d_fc"])
        sc_m["d_fl"] = torch.zeros_like(sc["d_fl"])
        sc_m["head_front"] = torch.zeros_like(sc["head_front"])
    else:
        raise ValueError(f"Unknown anatomical mode: {mode}")

    gd_m["bio_even"] = be
    gd_m["pose_vec_world"] = pv
    gd_m["signed_knee"] = sk
    return gd_m, sc_m


def compute_kooij_edge_gaze_tensors(
    u_gaze_world: torch.Tensor,
    gaze_valid: torch.Tensor,
    vis_upper: torch.Tensor,
    edges: torch.Tensor,
    is_car: torch.Tensor,
    nbr_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute O(2)-even (B, M, 3) and O(2)-odd (B, M, 1) head/shoulder gaze-to-car alignment per edge."""
    dp = edges[:, :, 0:2].double()  # (B, M, 2), p_nbr - p_ego
    dist = torch.linalg.vector_norm(dp, dim=-1, keepdim=True).clamp_min(1e-4)
    u_to_nbr = dp / dist  # (B, M, 2)

    ug_last = u_gaze_world[:, -1].double()  # (B, 2)
    ug_first = u_gaze_world[:, 0].double()  # (B, 2)
    gv_last = gaze_valid[:, -1].double() * vis_upper.double().clamp(0.0, 1.0)
    gv_both = (gaze_valid[:, -1] & gaze_valid[:, 0]).double() * vis_upper.double().clamp(0.0, 1.0)
    car_gate = ((is_car.double() > 0.5) & (nbr_mask.double() > 0.5)).double()  # (B, M)

    cos_last = (ug_last[:, None, :] * u_to_nbr).sum(dim=-1) * gv_last[:, None] * car_gate
    cos_first = (ug_first[:, None, :] * u_to_nbr).sum(dim=-1) * gv_both[:, None] * car_gate
    d_cos = (cos_last - cos_first) * gv_both[:, None] * car_gate
    sin_last = (
        (ug_last[:, None, 0] * u_to_nbr[:, :, 1] - ug_last[:, None, 1] * u_to_nbr[:, :, 0])
        * gv_last[:, None]
        * car_gate
    )
    even3 = torch.stack((cos_last, sin_last.abs(), d_cos), dim=-1).float()
    odd1 = sin_last.unsqueeze(-1).float()
    return even3, odd1


class O2KooijCarGazeRIMMNet(torch.nn.Module):
    """Motion + Vehicle Conflict + Visible Head/Shoulder-to-Car Orientation O(2)-equivariant network.

    Matches O2RIMMAdaptiveHorizonSCPA6SlotNet(use_pose=False, use_interaction=True) identically except
    vehicle edges receive the 4-D Kooij head/shoulder gaze-to-car tensor (even3, +-odd1).
    """

    def __init__(self, rimm_cfg: dict[str, float] | None = None) -> None:
        super().__init__()
        from src.models.rimm_ah_scpa import O2RIMMAdaptiveHorizonSCPA6SlotNet

        self.core = O2RIMMAdaptiveHorizonSCPA6SlotNet(
            use_pose=False,
            use_interaction=True,
            rimm_cfg=rimm_cfg,
        )
        self.gaze_edge_mlp = torch.nn.Sequential(
            torch.nn.Linear(4, 24),
            torch.nn.SiLU(),
            torch.nn.Linear(24, 48),
        )
        torch.nn.init.zeros_(self.gaze_edge_mlp[-1].weight)
        torch.nn.init.zeros_(self.gaze_edge_mlp[-1].bias)

    def forward(
        self,
        history: torch.Tensor,
        u_gaze_world: torch.Tensor,
        gaze_valid: torch.Tensor,
        vis_upper: torch.Tensor,
        jac_uv_world: torch.Tensor | None = None,
        edges: torch.Tensor | None = None,
        is_car: torch.Tensor | None = None,
        nbr_mask: torch.Tensor | None = None,
        obs_dt: torch.Tensor | None = None,
        fut_times_s: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        from scripts.ppt_mainline_o2_models import local_frenet_with_pose
        from src.models.aid_vccpa_pcr6 import compute_social_corridor_cpa_gate
        from src.models.rimm_ah_scpa import compute_von_neumann_rimm_anchor
        from src.models.tm_ray_rkr6 import compute_unitless_ray_gain_matrix

        c = self.core
        bsz, t_obs, _ = history.shape
        origin, basis, valid = local_frenet_with_pose(history, None, use_pose_backup=False)
        body = (history - origin) @ basis
        dt_s = history.new_full((bsz, t_obs - 1), 0.1) if obs_dt is None else obs_dt.to(history.dtype).clamp_min(1e-4)
        vel = torch.cat((torch.zeros_like(body[:, :1]), (body[:, 1:] - body[:, :-1]) / dt_s[:, :, None]), dim=1)
        spd = torch.linalg.vector_norm(vel, dim=2, keepdim=True)
        t_sec = torch.arange(1, 31, dtype=torch.float64, device=history.device)[None, :] * 0.1 if fut_times_s is None else fut_times_s.double()
        t_max = t_sec[:, -1:].clamp_min(1.0)

        rimm = compute_von_neumann_rimm_anchor(history, dt_s, t_sec, **c.rimm_cfg)
        anc0_base = torch.einsum("btk,bks->bts", rimm["disp_world"], basis.double())
        v_base_loc = torch.einsum("bk,bks->bs", rimm["v_base"], basis.double())
        v_base_spd = torch.linalg.vector_norm(rimm["v_base"], dim=-1)
        v_ols5_spd = torch.linalg.vector_norm(rimm["v_ols5"], dim=-1)
        path_len = torch.linalg.vector_norm(history[:, 1:] - history[:, :-1], dim=-1).sum(dim=-1).double()
        chord_len = torch.linalg.vector_norm(history[:, -1] - history[:, 0], dim=-1).double()
        a_par = (rimm["a_cap"] * basis[:, :, 0].double()).sum(dim=-1)
        v_prev, v_cur = vel[:, -2].double(), vel[:, -1].double()
        yaw_abs = torch.atan2((v_prev[:, 0] * v_cur[:, 1] - v_prev[:, 1] * v_cur[:, 0]).abs(), (v_prev * v_cur).sum(dim=-1).clamp_min(1e-4)) if t_obs >= 3 else torch.zeros_like(path_len)

        g_ray = compute_unitless_ray_gain_matrix(jac_uv_world if c.use_ray_aniso_gain else None, basis)
        kin8 = torch.stack((path_len, chord_len, v_base_spd, v_ols5_spd, rimm["r_rough"].clamp(0.0, 4.0), a_par, yaw_abs, g_ray[:, 0, 0]), dim=-1).float()
        aux_emb = c.kin_aux_mlp(kin8)
        fp = torch.cat((body, vel, spd), dim=2).float()
        fn = fp * fp.new_tensor([1.0, -1.0, 1.0, -1.0, 1.0])
        _, hm = c.motion(torch.cat((fp, fn), dim=0))
        cb = c.ctx_proj(hm[0] + torch.cat((aux_emb, aux_emb), dim=0))
        c_pos, c_neg = cb[:bsz], cb[bsz:]

        risk_f = path_len.float().new_zeros((bsz, 5))
        w_nbr_act = path_len.float().new_zeros(bsz)
        if edges is not None and is_car is not None and nbr_mask is not None:
            w_nbr_act, risk_f, edge_cor_w = compute_social_corridor_cpa_gate(edges, is_car, nbr_mask, v_base_spd, horizon_s=float(t_max[0, 0].item()))
            dp_l = torch.einsum("bmk,bks->bms", edges[:, :, 0:2].double(), basis.double()).float()
            dv_l = torch.einsum("bmk,bks->bms", edges[:, :, 2:4].double(), basis.double()).float()
            inv = torch.stack((edges[:, :, 4].float() / 10.0, edges[:, :, 5].float(), edges[:, :, 6].float(), is_car.float()), dim=-1)
            ep = torch.cat((dp_l, dv_l, inv), dim=-1)
            en = torch.cat((dp_l * ep.new_tensor([1.0, -1.0]), dv_l * ep.new_tensor([1.0, -1.0]), inv), dim=-1)
            ev3, od1 = compute_kooij_edge_gaze_tensors(u_gaze_world, gaze_valid, vis_upper, edges, is_car, nbr_mask)
            gp_e = torch.cat((ev3, od1), dim=-1)
            gn_e = torch.cat((ev3, -od1), dim=-1)
            for s_sgn, c_stream, e_stream, g_stream in ((1, c_pos, ep, gp_e), (-1, c_neg, en, gn_e)):
                emb = (c.edge_mlp(e_stream) + self.gaze_edge_mlp(g_stream)) * edge_cor_w[:, :, None]
                att = c.edge_att(torch.cat((c_stream[:, None, :].expand_as(emb), emb), dim=-1)).squeeze(-1).masked_fill(nbr_mask < 0.5, -1e9)
                w_a = torch.softmax(torch.cat((att, c.null_logit.expand(bsz, 1)), dim=1), dim=1)[:, :12]
                g_del = w_nbr_act[:, None] * c.graph_proj((w_a[:, :, None] * emb).sum(dim=1))
                if s_sgn == 1:
                    c_pos = c_pos + g_del
                else:
                    c_neg = c_neg + g_del

        c_even, c_odd = 0.5 * (c_pos + c_neg), 0.5 * (c_pos - c_neg)
        z24 = c_even.new_zeros((bsz, 24))
        feat_even = torch.cat((c_even, z24, risk_f), dim=-1)
        feat_pos = torch.cat((c_pos, z24, risk_f), dim=-1)
        feat_neg = torch.cat((c_neg, z24, risk_f), dim=-1)
        ev_act = c.act_even(feat_even)
        act_logits = torch.cat((ev_act[:, :2], c.act_turn(feat_pos), c.act_turn(feat_neg), ev_act[:, 2:3]), dim=-1)
        ev_m = c.even_mode_logits(feat_even)
        m0_lg = ev_m[:, :1] + torch.nn.functional.softplus(c.cv_hold_bias) * rimm["low_env"].float()[:, None]
        logits = torch.where(valid[:, None], torch.cat((m0_lg, ev_m[:, 1:3], c.turn_mode_logit(feat_pos), c.turn_mode_logit(feat_neg), ev_m[:, 3:]), dim=1), 0.0)

        kn_idx = ((t_sec / t_max) * 4.0 - 1e-9).floor().long().clamp(0, 3)
        kn_ph = ((t_sec / t_max) * 4.0 - kn_idx.double())[:, None, :, None]
        bi = torch.arange(bsz, device=history.device)[:, None]
        mob_last = torch.tanh((v_base_spd / max(c.v_gate_mps, 0.05)) ** 2)
        turn_boost = c.beta_turn * w_nbr_act.double() * t_max.squeeze(-1) * torch.tanh((v_base_spd / 0.20) ** 2)
        r_cap = (c.alpha_prop * v_base_spd.clamp_max(2.10) * t_max.squeeze(-1) + turn_boost) * mob_last
        k0_x, k0_y = torch.tanh(c.slot0_dx(c_even).double()), torch.tanh(c.slot0_dy(c_odd).double())
        ray_res0 = torch.einsum("bij,bkj->bki", g_ray, torch.stack((k0_x, k0_y), dim=-1)) * r_cap[:, None, None]
        res0 = torch.cat((torch.zeros((bsz, 1, 2), dtype=torch.float64, device=history.device), ray_res0), dim=1)
        kn0_ph = kn_ph.squeeze(1)
        delta0 = (res0[bi, kn_idx] * (1.0 - kn0_ph) + res0[bi, kn_idx + 1] * kn0_ph) * (((t_sec / t_max).clamp(0.0, 1.0) ** c.ramp_power)[:, :, None])
        s0_raw = anc0_base + delta0
        slot0_loc = torch.stack((torch.where(anc0_base[:, :, 0] >= 0.0, s0_raw[:, :, 0].clamp_min(0.0), s0_raw[:, :, 0]), s0_raw[:, :, 1]), dim=-1)

        ce_d, co_d, cp_d, cn_d = c_even.detach(), c_odd.detach(), c_pos.detach(), c_neg.detach()
        s_dx, s_dy = c.slot125_dx(ce_d).view(bsz, 3, 4), c.slot125_dy(co_d).view(bsz, 3, 4)
        tp_p, tp_n = c.turn_pair_knots(cp_d).view(bsz, 4, 2), c.turn_pair_knots(cn_d).view(bsz, 4, 2)
        res5 = torch.cat((torch.stack((s_dx[:, :2], s_dy[:, :2]), dim=-1), tp_p[:, None], torch.stack((tp_n[..., 0], -tp_n[..., 1]), dim=-1)[:, None], torch.stack((s_dx[:, 2:], s_dy[:, 2:]), dim=-1)), dim=1).double()
        res5 = torch.cat((torch.zeros_like(res5[:, :, :1]), res5), dim=2)
        mi = torch.arange(5, device=history.device)[None, :, None]
        mob5 = torch.tanh((chord_len / 0.25) ** 2)
        damp5 = torch.ones((bsz, 5, t_sec.size(1), 2), dtype=torch.float64, device=history.device)
        damp5[:, 1:] = mob5[:, None, None, None]
        delta5 = (res5[bi[:, None], mi, kn_idx[:, None, :]] * (1.0 - kn_ph) + res5[bi[:, None], mi, (kn_idx + 1)[:, None, :]] * kn_ph) * damp5
        v_walk = (0.95 + 0.35 * torch.tanh(c.v_walk_head(ce_d).squeeze(-1))).double()
        s_acc = (v_walk - v_base_loc[:, 0]).clamp_min(0.45)[:, None] * (t_sec - 0.45 * (1.0 - torch.exp(-t_sec / 0.45)))
        anc1 = anc0_base + torch.stack((s_acc, torch.zeros_like(s_acc)), dim=-1)
        anc2 = v_base_loc[:, None, :] * (0.55 * (1.0 - torch.exp(-t_sec[:, :, None] / 0.55)))
        v_st = torch.maximum(v_base_loc[:, 0], 0.65 * mob5)[:, None]
        th_t = 0.60 * (t_sec / 1.8).clamp(0.0, 1.0)
        anc3 = torch.stack((v_st * t_sec * torch.cos(0.5 * th_t), v_st * t_sec * torch.sin(0.5 * th_t) + 0.5 * v_base_loc[:, 1:2] * t_sec), dim=-1)
        anc4 = torch.stack((v_st * t_sec * torch.cos(0.5 * th_t), -v_st * t_sec * torch.sin(0.5 * th_t) + 0.5 * v_base_loc[:, 1:2] * t_sec), dim=-1)
        anc5 = 0.55 * anc0_base
        paths_loc = torch.cat((slot0_loc[:, None], torch.stack((anc1, anc2, anc3, anc4, anc5), dim=1) + delta5), dim=1)
        return {"paths": origin.double()[:, None, :, :] + torch.einsum("bkts,bws->bktw", paths_loc, basis.double()), "logits": logits, "act_logits": act_logits, "valid": valid}


def mask_neighbors_by_type(gd: dict[str, torch.Tensor], mode: str) -> dict[str, torch.Tensor]:
    """Filter neighbor graph slots to isolate motor-vehicle vs. pedestrian contributions."""
    if mode == "all":
        return gd
    out = dict(gd)
    nm = gd["nbr_mask"].float()
    ic = gd["is_car"].float()
    if mode == "none":
        keep = torch.zeros_like(nm)
    elif mode == "vehicle_only":
        keep = nm * (ic > 0.5).float()
    elif mode == "ped_only":
        keep = nm * (ic <= 0.5).float()
    else:
        raise ValueError(f"Unknown neighbor mode: {mode}")
    out["nbr_mask"] = keep
    out["is_car"] = ic * keep
    out["edges"] = gd["edges"] * keep[:, :, None]
    return out


def extract_causal_5f_pose_lr_cues(
    hist: np.ndarray,
    obs_dt: np.ndarray,
    pose_vec_world: np.ndarray,
    m_pose: np.ndarray,
    u_gaze_world: np.ndarray | None = None,
    gaze_valid: np.ndarray | None = None,
    vis_upper: np.ndarray | None = None,
    act_turn_diff: np.ndarray | None = None,
    return_u_fwd: bool = False,
    use_coronal_axis_fallback: bool = True,
    use_body_pose_cues: bool = True,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Extract 5 strictly O(2)-odd causal t<=t0 left/right body orientation & turn cues (N, 5).

    Channels: [coronal_lat, d_coronal_lat, lean_lat, gaze_lat, act_turn_lr_diff].
    Supports independent factor switches (use_coronal_axis_fallback, use_body_pose_cues, act_turn_diff)
    to isolate pure 5-frame body-pose cues under a fixed reference axis and fixed action probabilities.
    """
    h = np.asarray(hist, dtype=np.float64)
    dt = np.maximum(np.asarray(obs_dt, dtype=np.float64), 1e-4)
    pv = np.asarray(pose_vec_world, dtype=np.float64)
    mp = np.clip(np.asarray(m_pose, dtype=np.float64), 0.0, 1.0)
    vu = mp if vis_upper is None else np.clip(np.asarray(vis_upper, dtype=np.float64), 0.0, 1.0) * mp

    vels = (h[:, 1:] - h[:, :-1]) / dt[:, :, None]
    v_last = vels[:, -1]
    v_spd = np.linalg.norm(v_last, axis=-1, keepdims=True)
    f_cor_last = pv[:, -1, 0, :]
    fc_norm = np.linalg.norm(f_cor_last, axis=-1, keepdims=True)
    u_cor = np.where(fc_norm > 1e-4, f_cor_last / np.maximum(fc_norm, 1e-4), 0.0)
    if use_coronal_axis_fallback:
        u_fwd = np.where(v_spd > 0.08, v_last / np.maximum(v_spd, 1e-4), u_cor)
    else:
        u_fwd = np.where(v_spd > 1e-4, v_last / np.maximum(v_spd, 1e-4), 0.0)
    u_left = np.stack([-u_fwd[:, 1], u_fwd[:, 0]], axis=-1)

    if use_body_pose_cues:
        cor_lat = np.clip((u_cor * u_left).sum(axis=-1), -1.0, 1.0) * vu
        f_cor_0 = pv[:, 0, 0, :]
        fc0_n = np.linalg.norm(f_cor_0, axis=-1, keepdims=True)
        u_cor0 = np.where(fc0_n > 1e-4, f_cor_0 / np.maximum(fc0_n, 1e-4), u_cor)
        d_cor_lat = np.clip(((u_cor - u_cor0) * u_left).sum(axis=-1), -1.0, 1.0) * vu
        f_lean = pv[:, -1, 1, :]
        lean_lat = np.tanh(((f_lean * u_left).sum(axis=-1)) / 0.25) * vu
        if u_gaze_world is not None and gaze_valid is not None:
            ug = np.asarray(u_gaze_world[:, -1, :], dtype=np.float64)
            gv = np.asarray(gaze_valid[:, -1], dtype=np.float64) * vu
            gaze_lat = np.clip((ug * u_left).sum(axis=-1), -1.0, 1.0) * gv
        else:
            gaze_lat = cor_lat.copy()
    else:
        cor_lat = np.zeros(len(h), dtype=np.float64)
        d_cor_lat = np.zeros(len(h), dtype=np.float64)
        lean_lat = np.zeros(len(h), dtype=np.float64)
        gaze_lat = np.zeros(len(h), dtype=np.float64)

    td = np.zeros(len(h), dtype=np.float64) if act_turn_diff is None else np.clip(np.asarray(act_turn_diff, dtype=np.float64), -1.0, 1.0)
    cues = np.column_stack([cor_lat, d_cor_lat, lean_lat, gaze_lat, td])
    return (cues, u_fwd) if return_u_fwd else cues
