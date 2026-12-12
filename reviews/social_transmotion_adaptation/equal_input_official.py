"""Equal-input, inner-CV-tuned adapter for official vita-epfl/social-transmotion.

Loads pinned upstream `model_jta.py` (commit 7695ba335f7cba7f41660d0edc66a57cd52da08a,
GNU AGPLv3; see THIRD_PARTY.md) verified by SHA-256, adapts temporal/joint counts to
PINNS (5+30, 17 COCO joints) and JRDB (2+7, 17 COCO joints), constructs strictly
matched SO(2) Frenet-canonicalized inputs across 3 modality tiers (`traj`, `traj_pose`,
`full` with causal t<=t0 neighbors), and tunes optimizer/metamask/epoch strictly on
inner source-site / source-location folds with zero held-out leakage.
"""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import tokenize
import urllib.request

import numpy as np
import torch
import torch.nn as nn

REVISION = "7695ba335f7cba7f41660d0edc66a57cd52da08a"
JTA_MODEL_SHA = "a8441d51a30ae9c4e046cdfed072f7a77a74fce1c31a35d4a4ef3e929ac53198"
JTA_RAW_URL = f"https://raw.githubusercontent.com/vita-epfl/social-transmotion/{REVISION}/model_jta.py"
COCO17_FROM_BLAZE33 = (0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)
MAX_NBR = 12


def _fetch_verified_jta_bytes(repo_root: Path) -> bytes:
    candidates = [
        repo_root / "reviews/social_transmotion_adaptation/source/model_jta.py",
        Path("/tmp/st_model_jta.py"),
        Path(tempfile.gettempdir()) / "st_model_jta.py",
    ]
    for p in candidates:
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == JTA_MODEL_SHA:
            return p.read_bytes()
    raw = urllib.request.urlopen(JTA_RAW_URL, timeout=30).read()
    if hashlib.sha256(raw).hexdigest() != JTA_MODEL_SHA:
        raise ValueError("Upstream official model_jta.py SHA-256 mismatch")
    (Path(tempfile.gettempdir()) / "st_model_jta.py").write_bytes(raw)
    return raw


def load_official_jta_transmotion_class(repo_root: Path, in_f: int, tot_f: int, joints_pose: int = 17):
    """Return SHA-256-verified upstream TransMotion class adapted to (in_f, tot_f, joints_pose)."""
    raw = _fetch_verified_jta_bytes(repo_root)
    subst = {
        "9": str(in_f),
        "21": str(tot_f),
        "22": str(joints_pose),
        "24": str(2 + joints_pose),
        "198": str(in_f * joints_pose),
    }
    toks = []
    for tok in tokenize.tokenize(io.BytesIO(raw).readline):
        if tok.type == tokenize.NUMBER and tok.string in subst:
            tok = tok._replace(string=subst[tok.string])
        toks.append(tok)
    adapted = tokenize.untokenize(toks)
    adapted_sha = hashlib.sha256(adapted).hexdigest()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / f"official_model_jta_{in_f}_{tot_f}.py"
        p.write_bytes(adapted)
        spec = importlib.util.spec_from_file_location(f"official_jta_{in_f}_{tot_f}", p)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod.TransMotion, adapted_sha


def _renorm_embeddings_gpu(module: nn.Module) -> None:
    """Enforce max_norm=1.0 on GPU without triggering MPS->CPU fallback syncs."""
    with torch.no_grad():
        for m in module.modules():
            if isinstance(m, nn.Embedding):
                if getattr(m, "max_norm", None) is not None:
                    m.max_norm = None
                nrm = m.weight.norm(2, dim=-1, keepdim=True)
                if bool((nrm > 1.0).any()):
                    m.weight.div_(nrm.clamp_min(1.0))


class OfficialPromptableST(nn.Module):
    """Exact 3.19M-param official Social-Transmotion (6L CMT + 3L ST, nhid=128, ff=1024)."""

    def __init__(self, repo_root: Path, in_f: int, tot_f: int, device: torch.device, dropout: float = 0.1) -> None:
        super().__init__()
        cls, self.adapted_sha256 = load_official_jta_transmotion_class(repo_root, in_f=in_f, tot_f=tot_f, joints_pose=17)
        self.in_f = int(in_f)
        self.tot_f = int(tot_f)
        self.joints_pose = 17
        tok_dim = tot_f + in_f * (2 + 2 * 17)
        self.core = cls(
            tok_dim=tok_dim, nhid=128, nhead=4, dim_feedfwd=1024,
            nlayers_local=6, nlayers_global=3, dropout=dropout,
            output_scale=1, obs_and_pred=tot_f, num_tokens=37, device=str(device),
        ).to(device)
        _renorm_embeddings_gpu(self.core)

    def forward(
        self, ego_tok: torch.Tensor, nbr_tok: torch.Tensor | None = None,
        nbr_pad: torch.Tensor | None = None, use_metamask: bool = False, modality: str = "full",
    ) -> torch.Tensor:
        """Run official CMT + ST forward; returns future local trajectory (B, out_F, 2)."""
        _renorm_embeddings_gpu(self.core)
        c = self.core
        bsz, in_f, _, _ = ego_tok.shape
        tot_f, out_f, dev = self.tot_f, self.tot_f - in_f, ego_tok.device
        idx = torch.cat([torch.arange(in_f, device=dev), torch.full((out_f,), in_f - 1, dtype=torch.long, device=dev)])
        ego_f = ego_tok[:, idx]  # (B, F, 37, 4)

        has_nbr = (modality == "full") and (nbr_tok is not None) and (nbr_pad is not None)
        if has_nbr:
            k_max = max(1, int((~nbr_pad).sum(dim=1).max().item()))
            nbr_tok = nbr_tok[:, :, :k_max]
            nbr_pad = nbr_pad[:, :k_max]
        n_nbr = int(nbr_tok.shape[2]) if has_nbr else 0
        n_ppl = 1 + n_nbr
        if has_nbr:
            nbr_f = nbr_tok[:, idx]  # (B, F, N_nbr, 2, 4): [traj, agent4d]
            traj_all = torch.cat([ego_f[:, :, 0:1, :2], nbr_f[:, :, :, 0, :2]], dim=2)
        else:
            traj_all = ego_f[:, :, 0:1, :2]

        if self.training and use_metamask:
            tm = (torch.rand((bsz, tot_f, n_ppl, 1), device=dev) > 0.10).float()
            traj_all = traj_all * tm
            ms = [(torch.rand((bsz, 1, 1, 1), device=dev) > 0.30).float() for _ in range(4)]
            jm3 = (torch.rand((bsz, in_f, 17, 1), device=dev) > 0.10).float()
            jm2 = (torch.rand((bsz, in_f, 17, 1), device=dev) > 0.10).float()
        else:
            ms = [1.0, 1.0, 1.0, 1.0]
            jm3 = jm2 = 1.0

        t_emb = c.double_id_encoder(c.fc_in_traj(traj_all), num_people=n_ppl)  # (B, F, N, D)
        if modality == "traj":
            # Exact configs/jta_all_visual_cues.yaml token_num=1 baseline (trajectory tokens only)
            ego_seq = t_emb[:, :, 0].transpose(0, 1)
        elif modality == "traj_pose":
            p3_e = c.pose3d_encoder(c.fc_in_3dpose((ego_f[:, :in_f, 3:20, :3] * ms[2] * jm3).reshape(bsz, in_f * 17, 1, 3)))
            p2_e = c.pose2d_encoder(c.fc_in_2dpose((ego_f[:, :in_f, 20:37, :2] * ms[3] * jm2).reshape(bsz, in_f * 17, 1, 2)))
            ego_seq = torch.cat([t_emb[:, :, 0], p3_e[:, :, 0], p2_e[:, :, 0]], dim=1).transpose(0, 1)
        else:
            b3_e = c.bb3d_encoder(c.fc_in_3dbb((ego_f[:, :in_f, 1:2, :4] * ms[0])))
            b2_e = c.bb2d_encoder(c.fc_in_2dbb((ego_f[:, :in_f, 2:3, :4] * ms[1])))
            p3_e = c.pose3d_encoder(c.fc_in_3dpose((ego_f[:, :in_f, 3:20, :3] * ms[2] * jm3).reshape(bsz, in_f * 17, 1, 3)))
            p2_e = c.pose2d_encoder(c.fc_in_2dpose((ego_f[:, :in_f, 20:37, :2] * ms[3] * jm2).reshape(bsz, in_f * 17, 1, 2)))
            ego_seq = torch.cat([t_emb[:, :, 0], b3_e[:, :, 0], b2_e[:, :, 0], p3_e[:, :, 0], p2_e[:, :, 0]], dim=1).transpose(0, 1)
        loc_ego = (c.local_former(ego_seq) * c.output_scale + ego_seq)[:tot_f]  # (F, B, D)

        if has_nbr:
            nb_ctx = c.bb3d_encoder(c.fc_in_3dbb(nbr_f[:, :in_f, :, 1, :4]))  # (B, in_F, N_nbr, D)
            nb_seq = torch.cat([t_emb[:, :, 1:], nb_ctx], dim=1).permute(1, 0, 2, 3).reshape(tot_f + in_f, bsz * n_nbr, c.nhid)
            act_m = (~nbr_pad).reshape(-1)
            loc_nb_flat = nb_seq.new_zeros((tot_f, bsz * n_nbr, c.nhid))
            if bool(act_m.any()):
                act_idx = torch.nonzero(act_m, as_tuple=False).squeeze(-1)
                parts = [(c.local_former(nb_seq[:, ch_i]) * c.output_scale + nb_seq[:, ch_i])[:tot_f] for ch_i in act_idx.split(160)]
                loc_nb_flat[:, act_idx] = torch.cat(parts, dim=1)
            loc_nb = loc_nb_flat.reshape(tot_f, bsz, n_nbr, c.nhid)
            loc_all = torch.cat([loc_ego.unsqueeze(2), loc_nb], dim=2).permute(2, 0, 1, 3).reshape(n_ppl * tot_f, bsz, c.nhid)
            pad_full = torch.cat([torch.zeros((bsz, 1), dtype=torch.bool, device=dev), nbr_pad], dim=1).repeat_interleave(tot_f, dim=1)
        else:
            loc_all = loc_ego
            pad_full = torch.zeros((bsz, tot_f), dtype=torch.bool, device=dev)

        glob = c.global_former(loc_all, mask=None, src_key_padding_mask=pad_full) * c.output_scale + loc_all
        out = c.fc_out_traj(glob.reshape(n_ppl, tot_f, bsz, c.nhid)[0]).transpose(0, 1)  # (B, F, 2)
        return out[:, in_f:, :]


def build_pinns_equal_input_st_pack(
    meta_dir: Path, pose_npz: Path, history_t: torch.Tensor, truth_t: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Build strictly matched SO(2) Frenet ego+neighbor tensors for PINNS (1,482, 5+30)."""
    from scripts.benchmark_heldout_sites import load_site_windows
    from scripts.ppt_mainline_o2_models import _map_uv_torch, fit_pinns_ground_homography
    from scripts.run_wave17_ppt_ext_baselines_loso_5seed import compute_so2_frenet_basis, rotate_world_to_local
    from src.data.pinns_extractor import _check_right_handed_homography, _parse_pinns_label_file

    groups, _, _ = load_site_windows(meta_dir)
    rows = [r for s in sorted(groups) for r in groups[s]]
    keys = [(str(r.clip), int(r.person_id), int(r.t0)) for r in rows]
    n = len(rows)
    with np.load(pose_npz, allow_pickle=False) as pz:
        ord_map = {k: i for i, k in enumerate(zip(pz["clip"].tolist(), pz["person_id"].tolist(), pz["t0"].tolist()))}
        ids = [ord_map[k] for k in keys]
        kpts = torch.from_numpy(pz["hist_kpts"][ids].astype(np.float64))  # (N, 5, 17, 3)
        bbox = torch.from_numpy(pz["hist_bbox"][ids].astype(np.float64))  # (N, 5, 4) cx,cy,w,h

    rot = compute_so2_frenet_basis(history_t)  # (N, 2, 2)
    h_loc = rotate_world_to_local(history_t - history_t[:, -1:], rot).float()
    y_loc = rotate_world_to_local(truth_t, rot).float()

    h_mats, y_sums = np.zeros((n, 3, 3), dtype=np.float64), np.zeros(n, dtype=np.float64)
    nbr_tok = np.zeros((n, 5, MAX_NBR, 2, 4), dtype=np.float32)
    nbr_pad = np.ones((n, MAX_NBR), dtype=bool)
    clips = np.array([r.clip for r in rows], dtype=str)
    for c in sorted(set(clips.tolist())):
        calib = json.loads((meta_dir / "videos" / c.rsplit("_", 1)[0] / "calib.json").read_text())
        hm, ys = fit_pinns_ground_homography(calib)
        parsed = _parse_pinns_label_file(meta_dir / "labels" / f"{c}.txt", _check_right_handed_homography(calib), calib["y_min"], calib["y_max"])
        snaps = {t: {(o["type"], int(o["id"])): np.array([o["wx"], o["wy"]], dtype=np.float64) for o in v if o["type"] in ("Person", "Car")} for t, v in parsed.items()}
        for i in np.flatnonzero(clips == c):
            h_mats[i], y_sums[i] = hm, ys
            w = rows[i]
            hs = [snaps.get(t, {}) for t in range(w.t0 - 4, w.t0 + 1)]
            ego_k = ("Person", int(w.person_id))
            p0_now = hs[-1][ego_k]
            pool = sorted((float(np.hypot(*(xy - p0_now))), k) for k, xy in hs[-1].items() if k != ego_k and 1e-5 < float(np.hypot(*(xy - p0_now))) <= 10.0)
            r_mat = rot[i].numpy()
            for j, (_, nk) in enumerate(pool[:MAX_NBR]):
                nbr_pad[i, j] = False
                first_xy = next(s[nk] for s in hs if nk in s)
                seq_xy = np.zeros((5, 2), dtype=np.float64)
                obs_f = np.zeros(5, dtype=np.float32)
                cur = first_xy
                for ti, s in enumerate(hs):
                    if nk in s:
                        cur, obs_f[ti] = s[nk], 1.0
                    seq_xy[ti] = (cur - p0_now) @ r_mat
                v_step = np.vstack([np.zeros((1, 2)), np.diff(seq_xy, axis=0) / 0.1])
                nbr_tok[i, :, j, 0, :2] = seq_xy.astype(np.float32)
                nbr_tok[i, :, j, 1, 0:2] = np.clip(v_step * 0.25, -3.0, 3.0).astype(np.float32)
                nbr_tok[i, :, j, 1, 2] = 1.0 if nk[0] == "Car" else 0.0
                nbr_tok[i, :, j, 1, 3] = obs_f

    hm_t, ys_t = torch.from_numpy(h_mats), torch.from_numpy(y_sums)
    f_ok = torch.isfinite(bbox[..., 3]) & (bbox[..., 3] > 1.0)
    good = torch.isfinite(kpts).all(-1) & (kpts[..., 2] >= 0.20) & f_ok[..., None]
    hb = torch.where(f_ok, bbox[..., 3], 1.0)[..., None]
    v_foot = torch.where(good[:, :, 15] & good[:, :, 16], 0.5 * (kpts[:, :, 15, 1] + kpts[:, :, 16, 1]), bbox[:, :, 1] + 0.5 * bbox[:, :, 3])
    uv_f = torch.stack((bbox[:, :, 0], v_foot), dim=-1)
    p0, ok0 = _map_uv_torch(uv_f, hm_t, ys_t)
    pu, oku = _map_uv_torch(uv_f + uv_f.new_tensor([2.0, 0.0]), hm_t, ys_t)
    du_loc = rotate_world_to_local(0.5 * (pu - p0), rot) * (ok0 & oku).double()[..., None]
    du_px = (kpts[..., 0] - bbox[:, :, 0:1]).clamp(-2.0 * hb, 2.0 * hb)
    g_xy = (du_px[..., None] * du_loc[:, :, None, :]).clamp(-1.5, 1.5)
    z_rel = (-(kpts[..., 1] - v_foot[..., None]) / hb).clamp(-0.5, 1.8)
    p3 = torch.where(good[..., None], torch.cat([g_xy, z_rel[..., None]], dim=-1), 0.0).float()
    p2 = torch.where(good[..., None], ((kpts[..., :2] - bbox[:, :, None, :2]) / hb[..., None]).clamp(-2.0, 2.0), 0.0).float()

    ltwh = bbox.clone().float()
    ltwh[:, :, :2] -= 0.5 * ltwh[:, :, 2:]
    ego_full = torch.zeros((n, 5, 37, 4), dtype=torch.float32)
    ego_full[:, :, 0, :2] = h_loc
    ego_full[:, :, 1, 0] = good.float().mean(-1)
    ego_full[:, :, 2, :] = 0.25 * (ltwh - ltwh[:, -1:])
    ego_full[:, :, 3:20, :3] = p3
    ego_full[:, :, 20:37, :2] = p2
    return {"ego_full": ego_full, "nbr_tok": torch.from_numpy(nbr_tok), "nbr_pad": torch.from_numpy(nbr_pad), "y_loc": y_loc, "rot": rot}


def build_jrdb_equal_input_st_pack(j_data: dict) -> dict[str, torch.Tensor]:
    """Build strictly matched SO(2) Frenet ego+neighbor tensors for JRDB (6,960, 2+7)."""
    from scripts.run_wave17_ppt_ext_baselines_loso_5seed import compute_so2_frenet_basis, rotate_world_to_local

    history_t = j_data["history"].double()
    truth_t = j_data["truth"].double()
    n = len(history_t)
    rot = compute_so2_frenet_basis(history_t)
    h_loc = rotate_world_to_local(history_t - history_t[:, -1:], rot).float()
    y_loc = rotate_world_to_local(truth_t, rot).float()

    j_all = j_data["joints_3d"][:, :, COCO17_FROM_BLAZE33, :]  # (N, 5, 17, 3)
    j2 = j_all[:, [0, 4]]  # (N, 2, 17, 3) aligned with [f0, f1]
    fin = np.isfinite(j2).all(-1)
    xyz = np.where(fin[..., None], j2, 0.0)
    hip_ok = fin[:, :, 11] & fin[:, :, 12]
    root = np.where(hip_ok[:, :, None, None], 0.5 * (xyz[:, :, 11:12] + xyz[:, :, 12:13]), xyz.mean(axis=2, keepdims=True))
    rel3 = np.where(fin[..., None], np.clip(xyz - root, -1.5, 1.5), 0.0)
    rel_xy_loc = rotate_world_to_local(torch.from_numpy(rel3[..., :2]), rot).float()
    p3 = torch.cat([rel_xy_loc, torch.from_numpy(rel3[..., 2:3].astype(np.float32))], dim=-1) * torch.from_numpy(fin[..., None]).float()

    # Sub-interval 3D joint velocity cue across the 5 sub-frames in local SO(2) frame
    fin_sub = np.isfinite(j_all[:, 2]).all(-1) & np.isfinite(j_all[:, 4]).all(-1)
    d_sub = np.where(fin_sub[..., None], np.clip(j_all[:, 4, :, :2] - j_all[:, 2, :, :2], -0.8, 0.8), 0.0)
    d_sub_loc = rotate_world_to_local(torch.from_numpy(d_sub), rot).float()
    p2 = torch.stack([p3[:, :, :, 0], p3[:, :, :, 2]], dim=-1)
    p2[:, 1] = torch.where(torch.from_numpy(fin_sub[..., None]), d_sub_loc * 2.5, p2[:, 1])

    boxes = torch.from_numpy(j_data["boxes_2d"].astype(np.float32))
    ltwh = boxes.clone()
    ltwh[:, :, :2] -= 0.5 * ltwh[:, :, 2:]
    ego_full = torch.zeros((n, 2, 37, 4), dtype=torch.float32)
    ego_full[:, :, 0, :2] = h_loc
    ego_full[:, :, 1, 0] = torch.from_numpy(fin.mean(-1).astype(np.float32))
    ego_full[:, :, 2, :] = 0.25 * (ltwh - ltwh[:, -1:])
    ego_full[:, :, 3:20, :3] = p3
    ego_full[:, :, 20:37, :2] = p2

    ed = j_data["edges"].double()  # (N, 12, 9)
    nm = j_data["nbr_mask"].numpy() > 0.5
    dp = ed[:, :, 0:2]
    dv = ed[:, :, 2:4]
    ok = (ed[:, :, 6:7] > 0.5).double()
    ego_v = -(history_t[:, 0:1, :] / 0.4)
    v_nbr = (dv + ego_v) * ok
    p_s1 = dp
    p_s0 = torch.where(ok > 0.5, dp - 0.4 * v_nbr, dp)
    seq_loc = rotate_world_to_local(torch.stack([p_s0, p_s1], dim=1), rot).float()  # (N, 2, 12, 2)
    vn_loc = (rotate_world_to_local(v_nbr, rot).float() * 0.25).clamp(-3.0, 3.0)
    nbr_tok = torch.zeros((n, 2, MAX_NBR, 2, 4), dtype=torch.float32)
    nbr_tok[:, :, :, 0, :2] = seq_loc
    nbr_tok[:, 1, :, 1, 0:2] = vn_loc
    nbr_tok[:, :, :, 1, 3] = torch.from_numpy(nm.astype(np.float32))[:, None, :]
    return {"ego_full": ego_full, "nbr_tok": nbr_tok, "nbr_pad": torch.from_numpy(~nm), "y_loc": y_loc, "rot": rot}


def slice_modality_tensors(pack: dict[str, torch.Tensor], modality: str, device: torch.device) -> dict[str, object]:
    ego = pack["ego_full"].clone()
    if modality == "traj":
        ego[:, :, 1:, :] = 0.0
        return {"ego": ego.to(device), "nbr_tok": None, "nbr_pad": None, "y_loc": pack["y_loc"].to(device), "modality": "traj"}
    if modality == "traj_pose":
        ego[:, :, 1:3, :] = 0.0
        return {"ego": ego.to(device), "nbr_tok": None, "nbr_pad": None, "y_loc": pack["y_loc"].to(device), "modality": "traj_pose"}
    if modality == "full":
        return {"ego": ego.to(device), "nbr_tok": pack["nbr_tok"].to(device), "nbr_pad": pack["nbr_pad"].to(device), "y_loc": pack["y_loc"].to(device), "modality": "full"}
    raise ValueError(f"Unknown modality: {modality}")


OPT_CONFIGS: dict[str, dict[str, object]] = {
    "author_adam_1e4": {"opt": "adam", "lr": 1.0e-4, "wd": 0.0, "metamask": False, "site_balance": False, "sched": "step80"},
    "adamw_bal_1p5e4": {"opt": "adamw", "lr": 1.5e-4, "wd": 1.0e-4, "metamask": True, "site_balance": True, "sched": "cosine"},
    "adamw_metamask_2p5e4": {"opt": "adamw", "lr": 2.5e-4, "wd": 2.0e-4, "metamask": True, "site_balance": True, "sched": "cosine"},
}
CHECKPOINT_EPOCHS = (8, 14, 20)


def fit_eval_official_st_checkpoints(
    repo_root: Path, mod_tensors: dict[str, torch.Tensor | None], rot_cpu: torch.Tensor,
    tr_ids: np.ndarray, te_ids: np.ndarray, grp_arr: np.ndarray, in_f: int, tot_f: int,
    cfg_name: str, eval_epochs: tuple[int, ...], seed: int, batch_size: int, device: torch.device,
) -> dict[int, np.ndarray]:
    """Train OfficialPromptableST from scratch; return world-frame predictions at eval_epochs."""
    from scripts.run_pinns_bioeq_v2_benchmark import make_site_weights
    from scripts.run_wave17_ppt_ext_baselines_loso_5seed import rotate_local_to_world

    cfg = OPT_CONFIGS[cfg_name]
    max_ep = max(eval_epochs)
    torch.manual_seed(seed + 701)
    net = OfficialPromptableST(repo_root, in_f=in_f, tot_f=tot_f, device=device)
    lr0, wd = float(cfg["lr"]), float(cfg["wd"])
    opt = (torch.optim.Adam(net.parameters(), lr=lr0, weight_decay=wd) if cfg["opt"] == "adam"
           else torch.optim.AdamW(net.parameters(), lr=lr0, weight_decay=wd))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep, eta_min=lr0 * 0.1) if cfg["sched"] == "cosine" else None

    w_tr = make_site_weights(grp_arr, tr_ids).to(device) if bool(cfg["site_balance"]) else torch.ones(len(tr_ids), device=device)
    tr_t, te_t = torch.from_numpy(tr_ids).to(device), torch.from_numpy(te_ids).to(device)
    ego, nbr_tok, nbr_pad, y_loc = mod_tensors["ego"], mod_tensors["nbr_tok"], mod_tensors["nbr_pad"], mod_tensors["y_loc"]
    mod_name = str(mod_tensors.get("modality", "full"))
    assert isinstance(ego, torch.Tensor) and isinstance(y_loc, torch.Tensor)
    use_mm = bool(cfg["metamask"])
    gen = torch.Generator().manual_seed(seed + 19)
    preds_by_ep: dict[int, np.ndarray] = {}

    for ep in range(1, max_ep + 1):
        if cfg["sched"] == "step80" and ep == int(0.8 * max_ep) + 1:
            for pg in opt.param_groups:
                pg["lr"] = lr0 * 0.1
        net.train()
        for ch in torch.randperm(len(tr_ids), generator=gen).split(batch_size):
            cg = ch.to(device)
            ig = tr_t[cg]
            pr = net(ego[ig], None if nbr_tok is None else nbr_tok[ig], None if nbr_pad is None else nbr_pad[ig], use_metamask=use_mm, modality=mod_name)
            # Exact upstream utils/metrics.py MSE_LOSS (mean Euclidean error * 100) weighted by w_tr
            step_euc = torch.linalg.vector_norm(pr - y_loc[ig], dim=-1).mean(dim=-1) * 100.0
            loss = (step_euc * w_tr[cg]).sum() / w_tr[cg].sum().clamp_min(1e-6)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if sched is not None:
            sched.step()
        if ep in eval_epochs:
            net.eval()
            chunks = []
            with torch.inference_mode():
                for tc in te_t.split(max(batch_size * 2, 128)):
                    pl = net(ego[tc], None if nbr_tok is None else nbr_tok[tc], None if nbr_pad is None else nbr_pad[tc], use_metamask=False, modality=mod_name)
                    chunks.append(pl.detach().cpu().double())
            p_loc = torch.cat(chunks, dim=0)
            preds_by_ep[ep] = rotate_local_to_world(p_loc, rot_cpu[te_ids]).numpy()
    return preds_by_ep


def tune_official_st_inner_cv(
    repo_root: Path, mod_tensors: dict[str, object], rot_cpu: torch.Tensor,
    truth_np: np.ndarray, tr_ids: np.ndarray, grp_arr: np.ndarray, inner_folds: list[tuple[np.ndarray, np.ndarray]],
    in_f: int, tot_f: int, batch_size: int, device: torch.device, seed: int = 42,
    ckpt_epochs: tuple[int, ...] = CHECKPOINT_EPOCHS,
) -> dict[str, object]:
    """Select (cfg_name, epoch) strictly on inner source folds (zero outer-test access)."""
    grid_scores: dict[str, float] = {}
    for cfg_name in OPT_CONFIGS:
        ep_fold_ades: dict[int, list[float]] = {ep: [] for ep in ckpt_epochs}
        for itr, iva in inner_folds:
            preds = fit_eval_official_st_checkpoints(
                repo_root, mod_tensors, rot_cpu, itr, iva, grp_arr, in_f, tot_f,
                cfg_name, ckpt_epochs, seed=seed, batch_size=batch_size, device=device,
            )
            g_va = grp_arr[iva]
            ug = sorted(set(g_va.tolist()))
            for ep, pw in preds.items():
                ade_w = np.linalg.norm(pw - truth_np[iva], axis=-1).mean(axis=-1)
                ep_fold_ades[ep].append(float(np.mean([ade_w[g_va == g].mean() for g in ug])))
        for ep in ckpt_epochs:
            grid_scores[f"{cfg_name}@ep{ep}"] = float(np.mean(ep_fold_ades[ep]))
    best_key = min(grid_scores, key=grid_scores.__getitem__)
    best_cfg, ep_s = best_key.split("@ep")
    return {"best_cfg": best_cfg, "best_epoch": int(ep_s), "best_inner_ade_m": round(grid_scores[best_key], 6), "grid_ade_m": {k: round(v, 6) for k, v in grid_scores.items()}}
