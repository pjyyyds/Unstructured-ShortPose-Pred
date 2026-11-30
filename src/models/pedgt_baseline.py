"""PedGT baseline (Riaz et al., IEEE IV 2025, doi:10.1109/IV64158.2025.11097602).

Skeleton-based Graph-Transformer coupling anatomical 17-joint spatial GCN layers
with a temporal Transformer encoder over 5-frame causal skeleton + box-center sequences.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

COCO17_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
    (0, 5), (0, 6),
)


def build_coco17_norm_adj() -> torch.Tensor:
    adj = np.eye(17, dtype=np.float32)
    for i, j in COCO17_EDGES:
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    deg_inv_sqrt = np.diag(1.0 / np.sqrt(adj.sum(axis=1)))
    return torch.from_numpy(deg_inv_sqrt @ adj @ deg_inv_sqrt)


def build_pedgt_joint_and_box_Sequence(kpts5: np.ndarray, boxes5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build [5, 17, 4] box-normalized joint tokens and [5, 6] box-center motion tokens."""
    fcx = boxes5[:, 0]
    fby = boxes5[:, 1]
    w = np.maximum(boxes5[:, 2], 4.0)
    h = np.maximum(boxes5[:, 3], 12.0)
    cy = fby - 0.5 * h

    u = (kpts5[:, :, 0] - fcx[:, None]) / h[:, None]
    v = (kpts5[:, :, 1] - cy[:, None]) / h[:, None]
    c = np.clip(kpts5[:, :, 2], 0.0, 1.0)
    vis = (c >= 0.20).astype(np.float32)
    j_tok = np.stack([np.clip(u, -2.5, 2.5) * vis, np.clip(v, -2.5, 2.5) * vis, c, vis], axis=-1).astype(np.float32)

    h0 = max(float(h[-1]), 12.0)
    dx = (fcx - fcx[-1]) / h0
    dy = (fby - fby[-1]) / h0
    vx = np.diff(fcx, prepend=fcx[0]) / h0
    vy = np.diff(fby, prepend=fby[0]) / h0
    ls = np.log(h / h0)
    ar = w / h
    b_tok = np.stack([dx, dy, vx, vy, ls, ar], axis=-1).astype(np.float32)
    return np.nan_to_num(j_tok, 0.0), np.nan_to_num(b_tok, 0.0)


class PedGTGraphTransformerNet(nn.Module):
    """Streamlined PedGT (IEEE IV 2025): 2-layer anatomical GCN + temporal Transformer."""

    def __init__(self, d_model: int = 64, nhead: int = 4, num_actions: int = 3) -> None:
        super().__init__()
        self.register_buffer("adj", build_coco17_norm_adj())
        self.gcn1 = nn.Linear(4, d_model)
        self.gcn2 = nn.Linear(d_model, d_model)
        self.j_norm = nn.LayerNorm(d_model)
        self.box_proj = nn.Linear(6, d_model)
        self.time_emb = nn.Parameter(torch.randn(1, 5, d_model * 2) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model * 2, nhead=nhead, dim_feedforward=d_model * 4, dropout=0.1, batch_first=True
        )
        self.temporal_tf = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, num_actions),
        )

    def forward(self, j_seq: torch.Tensor, b_seq: torch.Tensor) -> torch.Tensor:
        # j_seq: [B, 5, 17, 4], b_seq: [B, 5, 6]
        h = torch.relu(torch.einsum("ij,btjd->btid", self.adj, self.gcn1(j_seq)))
        h = self.j_norm(h + torch.relu(torch.einsum("ij,btjd->btid", self.adj, self.gcn2(h))))
        j_pool = h.mean(dim=2)
        tok = torch.cat([j_pool, self.box_proj(b_seq)], dim=-1) + self.time_emb[:, : j_seq.size(1)]
        out = self.temporal_tf(tok)
        return self.head(out[:, -1])


class PedGTTrajectoryNet(nn.Module):
    """PedGT (IEEE IV 2025) spatial GCN + temporal Transformer adapted to 2.0s (20-step) 4-mode trajectories."""

    def __init__(self, d_model: int = 64, nhead: int = 4, fut_steps: int = 20) -> None:
        super().__init__()
        self.fut_steps = fut_steps
        self.backbone = PedGTGraphTransformerNet(d_model=d_model, nhead=nhead, num_actions=d_model)
        self.veh_gru = nn.GRU(3, 16, batch_first=True)
        d_ctx = d_model + 16
        self.slot0_res = nn.Sequential(nn.LayerNorm(d_ctx), nn.Linear(d_ctx, 64), nn.SiLU(), nn.Linear(64, fut_steps * 2))
        nn.init.zeros_(self.slot0_res[-1].weight)
        nn.init.zeros_(self.slot0_res[-1].bias)
        self.multi_res = nn.Linear(d_ctx, 3 * fut_steps * 2)
        nn.init.normal_(self.multi_res.weight, std=0.01)
        nn.init.zeros_(self.multi_res.bias)

    def forward(self, hist: torch.Tensor, j_seq: torch.Tensor, b_seq: torch.Tensor, veh5: torch.Tensor) -> dict[str, torch.Tensor]:
        bsz = hist.size(0)
        h_ped = self.backbone(j_seq, b_seq)
        _, h_veh = self.veh_gru(veh5)
        ctx = torch.cat([h_ped, h_veh[0]], dim=-1)
        t_s = torch.arange(1, self.fut_steps + 1, dtype=torch.float64, device=hist.device)[None, :, None] * 0.1
        v_cv = (hist[:, -1:] - hist[:, -2:-1]).double() / 0.1
        base = v_cv * t_s
        r0 = 0.35 * torch.tanh(self.slot0_res(ctx).double().view(bsz, self.fut_steps, 2))
        rm = self.multi_res(ctx.detach()).double().view(bsz, 3, self.fut_steps, 2)
        p4 = torch.stack([base + r0, base + rm[:, 0], base + rm[:, 1], base + rm[:, 2]], dim=1)
        return {"paths": p4}
