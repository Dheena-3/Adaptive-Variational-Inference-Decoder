"""WP5 Model Families: Four Supervised Decoders (MLP, LSTM, AlphaQubit-Inspired ST-Transformer, Typed Topology GNN)."""

from __future__ import annotations

import io
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# Empirical rotated d=3 bulk 8-detector adjacency validated on Google Sycamore topology
# (pairs with shared data qubit or two-qubit hook support; X checks 0..3, Z checks 4..7 interleaved).
GOOGLE_D3_SPATIAL_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (0, 3),
    (1, 2), (1, 3), (1, 4), (1, 6),
    (2, 4),
    (3, 4), (3, 5), (3, 6),
    (4, 6), (4, 7),
    (5, 6),
    (6, 7),
)

# Canonical [[9,1,3]] AVID stabilizer adjacency derived from Hx/Hz shared physical qubits.
AVID_D3_SPATIAL_EDGES: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (1, 3), (2, 3),
    (4, 6), (4, 7), (5, 7), (6, 7),
    # Cross X/Z qubit overlap edges
    (0, 4), (1, 4), (1, 5), (1, 7),
    (2, 4), (2, 6), (2, 7),
    (3, 7),
)


def _row_normalize(mat: np.ndarray) -> np.ndarray:
    row_sum = np.sum(mat, axis=1, keepdims=True)
    return np.divide(mat, np.maximum(row_sum, 1.0), dtype=np.float32)


def build_spatial_8x8_adjacency(topology: str = "google_d3") -> torch.Tensor:
    """Build exact 8x8 row-normalized spatial adjacency matrix (O(W^2) message passing)."""
    edges = GOOGLE_D3_SPATIAL_EDGES if topology == "google_d3" else AVID_D3_SPATIAL_EDGES
    a_sp = np.zeros((8, 8), dtype=np.float32)
    for u, v in edges:
        a_sp[u, v] = 1.0
        a_sp[v, u] = 1.0
    for u in range(4):
        for v in range(u + 1, 4):
            a_sp[u, v] = 1.0
            a_sp[v, u] = 1.0
    return torch.from_numpy(_row_normalize(a_sp))


def build_spacetime_adjacency(
    time_steps: int,
    width: int = 8,
    topology: str = "google_d3",
) -> Dict[str, torch.Tensor]:
    """Build row-normalized typed adjacency matrices over N = time_steps * width space-time nodes."""
    edges = GOOGLE_D3_SPATIAL_EDGES if topology == "google_d3" else AVID_D3_SPATIAL_EDGES
    n_nodes = time_steps * width

    a_spatial = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    a_temp_fwd = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    a_temp_bwd = np.zeros((n_nodes, n_nodes), dtype=np.float32)
    a_diag = np.zeros((n_nodes, n_nodes), dtype=np.float32)

    for t in range(time_steps):
        base = t * width
        for u, v in edges:
            if u < width and v < width:
                a_spatial[base + u, base + v] = 1.0
                a_spatial[base + v, base + u] = 1.0
        # Boundary clique fallback for t=0 and t=T-1 where active slots are indices 0..3
        for u in range(4):
            for v in range(u + 1, 4):
                a_spatial[base + u, base + v] = 1.0
                a_spatial[base + v, base + u] = 1.0

        if t + 1 < time_steps:
            nxt = (t + 1) * width
            for s in range(width):
                a_temp_fwd[base + s, nxt + s] = 1.0
                a_temp_bwd[nxt + s, base + s] = 1.0
            for u, v in edges:
                if u < width and v < width:
                    a_diag[base + u, nxt + v] = 1.0
                    a_diag[base + v, nxt + u] = 1.0
                    a_diag[nxt + u, base + v] = 1.0
                    a_diag[nxt + v, base + u] = 1.0

    return {
        "spatial": torch.from_numpy(_row_normalize(a_spatial)),
        "temp_fwd": torch.from_numpy(_row_normalize(a_temp_fwd)),
        "temp_bwd": torch.from_numpy(_row_normalize(a_temp_bwd)),
        "diag": torch.from_numpy(_row_normalize(a_diag)),
    }


def model_param_count_and_mb(model: nn.Module) -> Tuple[int, float]:
    """Return exact trainable parameter count and serialized state_dict MB."""
    params = sum(int(p.numel()) for p in model.parameters())
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return params, float(len(buf.getvalue()) / (1024.0 * 1024.0))


class MLPDecoder(nn.Module):
    """Candidate 1: Non-sequential flattened neural decoder baseline."""

    def __init__(
        self,
        time_steps: int,
        width: int,
        node_feat_dim: int,
        meta_dim: int,
        out_dim: int = 1,
        hidden: Tuple[int, int] = (128, 64),
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        in_dim = time_steps * width * node_feat_dim + meta_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden[0]),
            nn.LayerNorm(hidden[0]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden[0], hidden[1]),
            nn.LayerNorm(hidden[1]),
            nn.GELU(),
            nn.Linear(hidden[1], out_dim),
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        valid_mask: torch.Tensor,
        role_ids: torch.Tensor,
        meta: torch.Tensor,
    ) -> torch.Tensor:
        del role_ids
        masked = node_feats * valid_mask.unsqueeze(-1)
        flat = torch.cat([masked.reshape(masked.shape[0], -1), meta], dim=-1)
        return self.net(flat)


class LSTMDecoder(nn.Module):
    """Candidate 2: Causal multi-round 2-layer LSTM syndrome decoder."""

    def __init__(
        self,
        time_steps: int,
        width: int,
        node_feat_dim: int,
        meta_dim: int,
        out_dim: int = 1,
        hidden_dim: int = 48,
        num_layers: int = 1,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        del time_steps
        step_in = width * node_feat_dim + meta_dim + 1
        self.in_proj = nn.Sequential(
            nn.Linear(step_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + meta_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        valid_mask: torch.Tensor,
        role_ids: torch.Tensor,
        meta: torch.Tensor,
    ) -> torch.Tensor:
        bsz, t_steps, width, c_in = node_feats.shape
        masked = (node_feats * valid_mask.unsqueeze(-1)).reshape(bsz, t_steps, width * c_in)
        t_valid = (valid_mask.sum(dim=-1) > 0).float()  # (B, T)
        t_pos = torch.linspace(0.0, 1.0, t_steps, device=node_feats.device).view(1, t_steps, 1).expand(bsz, -1, -1)
        meta_exp = meta.unsqueeze(1).expand(-1, t_steps, -1)
        del role_ids

        x = self.in_proj(torch.cat([masked, meta_exp, t_pos], dim=-1))
        out, _ = self.lstm(x)
        # Gather final valid timestep + valid-step mean
        last_idx = torch.clamp(t_valid.sum(dim=1).long() - 1, min=0)
        last_h = out[torch.arange(bsz, device=out.device), last_idx]
        mean_h = (out * t_valid.unsqueeze(-1)).sum(dim=1) / torch.clamp(t_valid.sum(dim=1, keepdim=True), min=1.0)
        return self.head(torch.cat([last_h, mean_h, meta], dim=-1))


class _FastMHSABlock(nn.Module):
    """Lightweight vectorized multi-head self-attention without nn.MultiheadAttention CPU overhead."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # x: (..., L, D), valid_mask: (..., L)
        prefix = x.shape[:-2]
        seq_len, d_model = x.shape[-2], x.shape[-1]
        qkv = self.qkv(x).reshape(*prefix, seq_len, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=-3)
        q = q.transpose(-3, -2)  # (..., H, L, dh)
        k = k.transpose(-3, -2)
        v = v.transpose(-3, -2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.d_head ** -0.5)
        m = (valid_mask > 0.5).unsqueeze(-2).unsqueeze(-2)
        has_any = valid_mask.sum(dim=-1, keepdim=True) > 0.5
        m_safe = torch.where(has_any.unsqueeze(-2).unsqueeze(-2), m, torch.ones_like(m))
        scores = scores.masked_fill(~m_safe, -1e4)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(-3, -2).reshape(*prefix, seq_len, d_model)
        return self.out(out) * valid_mask.unsqueeze(-1)


class _SpatiotemporalBlock(nn.Module):
    """AlphaQubit-inspired block: local temporal Conv1d + vectorized spatial MHSA + temporal MHSA + GRU."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.conv_t = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.norm_conv = nn.LayerNorm(d_model)

        self.spatial_attn = _FastMHSABlock(d_model, n_heads)
        self.norm_sp = nn.LayerNorm(d_model)

        self.temp_attn = _FastMHSABlock(d_model, n_heads)
        self.norm_tm = nn.LayerNorm(d_model)

        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm_ffn = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        bsz, t_steps, width, d_model = x.shape

        # 1. Local temporal 1D convolution per spatial detector
        xc = x.permute(0, 2, 3, 1).reshape(bsz * width, d_model, t_steps)
        xc = F.gelu(self.conv_t(xc)).reshape(bsz, width, d_model, t_steps).permute(0, 3, 1, 2)
        x = self.norm_conv(x + xc)

        # 2. Vectorized spatial attention across W detectors inside every round
        x = self.norm_sp(x + self.spatial_attn(x, valid_mask))

        # 3. Temporal attention across rounds + C++ GRU recurrent update
        w_cnt = torch.clamp(valid_mask.sum(dim=2, keepdim=True), min=1.0)
        round_tok = (x * valid_mask.unsqueeze(-1)).sum(dim=2) / w_cnt  # (B, T, D)
        t_valid = (valid_mask.sum(dim=2) > 0.5).float()
        attn_t = self.temp_attn(round_tok, t_valid)
        gru_out, _ = self.gru(round_tok + attn_t)
        round_delta = self.norm_tm(round_tok + attn_t + gru_out).unsqueeze(2)
        x = self.norm_ffn(x + self.ffn(x + round_delta)) * valid_mask.unsqueeze(-1)
        return x


class SpatiotemporalTransformerDecoder(nn.Module):
    """Candidate 3: AlphaQubit-inspired recurrent spatiotemporal syndrome transformer."""

    def __init__(
        self,
        time_steps: int,
        width: int,
        node_feat_dim: int,
        meta_dim: int,
        out_dim: int = 1,
        d_model: int = 24,
        n_heads: int = 4,
        n_layers: int = 1,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.node_proj = nn.Linear(node_feat_dim, d_model)
        self.spatial_emb = nn.Embedding(width, d_model)
        self.temp_emb = nn.Embedding(time_steps, d_model)
        self.role_emb = nn.Embedding(4, d_model)
        self.in_norm = nn.LayerNorm(d_model)

        self.blocks = nn.ModuleList([_SpatiotemporalBlock(d_model, n_heads, dropout=dropout) for _ in range(n_layers)])
        self.pool_attn = nn.Linear(d_model, 1)
        self.head = nn.Sequential(
            nn.Linear(d_model * 2 + meta_dim, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, out_dim),
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        valid_mask: torch.Tensor,
        role_ids: torch.Tensor,
        meta: torch.Tensor,
    ) -> torch.Tensor:
        bsz, t_steps, width, _ = node_feats.shape
        dev = node_feats.device
        s_ids = torch.arange(width, device=dev).view(1, 1, width).expand(bsz, t_steps, width)
        t_ids = torch.arange(t_steps, device=dev).view(1, t_steps, 1).expand(bsz, t_steps, width)

        x = (
            self.node_proj(node_feats)
            + self.spatial_emb(s_ids)
            + self.temp_emb(t_ids)
            + self.role_emb(role_ids.long())
        )
        x = self.in_norm(x) * valid_mask.unsqueeze(-1)
        for blk in self.blocks:
            x = blk(x, valid_mask)

        # Masked attention pool over all valid space-time detectors + final-round summary
        flat_x = x.reshape(bsz, t_steps * width, -1)
        flat_m = valid_mask.reshape(bsz, t_steps * width)
        scores = self.pool_attn(flat_x).squeeze(-1)
        scores = scores.masked_fill(flat_m <= 0.5, -1e9)
        w = torch.softmax(scores, dim=-1).unsqueeze(-1)
        pooled = (flat_x * w).sum(dim=1)

        t_valid = (valid_mask.sum(dim=2) > 0.5).float()
        last_idx = torch.clamp(t_valid.sum(dim=1).long() - 1, min=0)
        last_round = (x[torch.arange(bsz, device=dev), last_idx]).mean(dim=1)
        return self.head(torch.cat([pooled, last_round, meta], dim=-1))


class _TypedMPNNLayer(nn.Module):
    """Factored O(T * W^2) typed message passing over (spatial, temp_fwd, temp_bwd, diag) edges."""

    def __init__(self, d_model: int, dropout: float = 0.10) -> None:
        super().__init__()
        self.w_self = nn.Linear(d_model, d_model)
        self.w_sp = nn.Linear(d_model, d_model, bias=False)
        self.w_tf = nn.Linear(d_model, d_model, bias=False)
        self.w_tb = nn.Linear(d_model, d_model, bias=False)
        self.w_dg = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        valid_mask: torch.Tensor,
        a_spatial: torch.Tensor,
    ) -> torch.Tensor:
        # h: (B, T, W, D)
        m_sp = torch.einsum("uv,btvd->btud", a_spatial, h)
        m_tf = torch.zeros_like(h)
        m_tf[:, 1:] = h[:, :-1]
        m_tb = torch.zeros_like(h)
        m_tb[:, :-1] = h[:, 1:]
        m_dg = torch.zeros_like(h)
        m_dg[:, 1:] += 0.5 * m_sp[:, :-1]
        m_dg[:, :-1] += 0.5 * m_sp[:, 1:]
        upd = self.w_self(h) + self.w_sp(m_sp) + self.w_tf(m_tf) + self.w_tb(m_tb) + self.w_dg(m_dg)
        h_next = self.norm(h + self.drop(F.gelu(upd)))
        return h_next * valid_mask.unsqueeze(-1)


class GNNDecoder(nn.Module):
    """Candidate 4: Surface-code topology graph neural network with spatial + temporal + diagonal edges."""

    def __init__(
        self,
        time_steps: int,
        width: int,
        node_feat_dim: int,
        meta_dim: int,
        topology: str = "google_d3",
        out_dim: int = 1,
        d_model: int = 24,
        n_layers: int = 2,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        del time_steps
        self.register_buffer("a_spatial", build_spatial_8x8_adjacency(topology=topology))

        self.node_enc = nn.Linear(node_feat_dim, d_model)
        self.spatial_emb = nn.Embedding(width, d_model)
        self.role_emb = nn.Embedding(4, d_model)
        self.t_proj = nn.Linear(1, d_model)
        self.in_norm = nn.LayerNorm(d_model)

        self.layers = nn.ModuleList([_TypedMPNNLayer(d_model, dropout=dropout) for _ in range(n_layers)])
        self.head = nn.Sequential(
            nn.Linear(d_model * 2 + meta_dim, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, out_dim),
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        valid_mask: torch.Tensor,
        role_ids: torch.Tensor,
        meta: torch.Tensor,
    ) -> torch.Tensor:
        bsz, t_steps, width, _ = node_feats.shape
        dev = node_feats.device
        s_ids = torch.arange(width, device=dev).view(1, 1, width).expand(bsz, t_steps, width)
        t_pos = torch.linspace(0.0, 1.0, t_steps, device=dev).view(1, t_steps, 1, 1).expand(bsz, t_steps, width, 1)

        h = (
            self.node_enc(node_feats)
            + self.spatial_emb(s_ids)
            + self.role_emb(role_ids.long())
            + self.t_proj(t_pos)
        )
        h = self.in_norm(h) * valid_mask.unsqueeze(-1)
        for lyr in self.layers:
            h = lyr(h, valid_mask, self.a_spatial)

        valid_flat = valid_mask.reshape(bsz, t_steps * width)
        h_flat = h.reshape(bsz, t_steps * width, -1)
        denom = torch.clamp(valid_flat.sum(dim=1, keepdim=True), min=1.0)
        mean_h = h_flat.sum(dim=1) / denom
        max_h = h_flat.masked_fill(valid_flat.unsqueeze(-1) <= 0.5, -1e9).max(dim=1).values
        return self.head(torch.cat([mean_h, max_h, meta], dim=-1))


def build_supervised_model(
    model_id: str,
    time_steps: int,
    width: int,
    node_feat_dim: int,
    meta_dim: int,
    topology: str,
    out_dim: int,
) -> nn.Module:
    if model_id == "mlp":
        return MLPDecoder(time_steps, width, node_feat_dim, meta_dim, out_dim=out_dim)
    if model_id == "lstm":
        return LSTMDecoder(time_steps, width, node_feat_dim, meta_dim, out_dim=out_dim)
    if model_id == "st_transformer":
        return SpatiotemporalTransformerDecoder(time_steps, width, node_feat_dim, meta_dim, out_dim=out_dim)
    if model_id == "gnn":
        return GNNDecoder(time_steps, width, node_feat_dim, meta_dim, topology=topology, out_dim=out_dim)
    raise ValueError(f"Unknown supervised model_id: {model_id}")
