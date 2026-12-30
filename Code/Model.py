"""Lineage-conditioned, binding-aware MutationGNN.

Expected node inputs:
  x_struct: [N, 37] structural + amino-acid + physicochemical features
  pos_index: [N] canonical reference positions (0..max_positions-1)
  edge_index: [2, E]
  edge_attr: [E, 18] radial basis + sequence separation features
  contact_mask: [N] binary contact indicator
  lineage_fingerprint: [B, 384] (96 positions x 4 categorical states)
  batch: [N] graph assignment (PyG Batch)

This module deliberately contains no ESM-C or EGNN pathway.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.utils import softmax


class EdgeAwareAttentionLayer(nn.Module):
    """Multi-head graph attention with edge terms and a contact-key bias."""

    def __init__(self, hidden_dim: int = 128, heads: int = 4,
                 edge_dim: int = 18, dropout: float = 0.2,
                 contact_bias_init: float = 2.0):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.hidden_dim, self.heads = hidden_dim, heads
        self.head_dim = hidden_dim // heads
        self.q = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_score = nn.Linear(edge_dim, heads, bias=False)
        self.contact_bias = nn.Parameter(torch.full((heads,), float(contact_bias_init)))
        self.out = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index, edge_attr, contact_mask):
        src, dst = edge_index[0], edge_index[1]
        n = x.size(0)
        q = self.q(x).view(n, self.heads, self.head_dim)
        k = self.k(x).view(n, self.heads, self.head_dim)
        v = self.v(x).view(n, self.heads, self.head_dim)
        score = (q[dst] * k[src]).sum(-1) / (self.head_dim ** 0.5)
        score = score + self.edge_score(edge_attr)
        score = score + contact_mask[src].float().unsqueeze(-1) * self.contact_bias
        alpha = softmax(score, dst, num_nodes=n)
        alpha = self.dropout(alpha)
        msg = v[src] * alpha.unsqueeze(-1)
        aggregated = x.new_zeros((n, self.heads, self.head_dim))
        aggregated.index_add_(0, dst, msg)
        aggregated = aggregated.reshape(n, self.hidden_dim)
        return self.norm(x + self.dropout(F.elu(self.out(aggregated))))


class MutationGNN(nn.Module):
    """Three-layer binding-aware GAT conditioned by a lineage fingerprint."""

    def __init__(self, structural_dim: int = 37, position_dim: int = 16,
                 hidden_dim: int = 128, edge_dim: int = 18,
                 heads: int = 4, num_layers: int = 3,
                 max_positions: int = 3000, lineage_dim: int = 384,
                 dropout: float = 0.2):
        super().__init__()
        self.position_embedding = nn.Embedding(max_positions, position_dim)
        self.node_encoder = nn.Sequential(
            nn.Linear(structural_dim + position_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.lineage_encoder = nn.Sequential(
            nn.Linear(lineage_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim * 2))
        self.layers = nn.ModuleList([
            EdgeAwareAttentionLayer(hidden_dim, heads, edge_dim, dropout)
            for _ in range(num_layers)
        ])
        self.global_context = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Dropout(dropout))
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim + 64, hidden_dim // 2), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1))
        self.max_positions = max_positions

    def forward(self, data):
        x_struct = data.x_struct
        pos = data.pos_index.long().clamp(0, self.max_positions - 1)
        x = self.node_encoder(torch.cat([x_struct, self.position_embedding(pos)], dim=-1))

        fingerprint = data.lineage_fingerprint
        if fingerprint.dim() == 1:
            fingerprint = fingerprint.unsqueeze(0)
        gamma, beta = self.lineage_encoder(fingerprint).chunk(2, dim=-1)
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        x = x * (1.0 + gamma[batch]) + beta[batch]

        contact = data.contact_mask.float().view(-1)
        for layer in self.layers:
            x = layer(x, data.edge_index, data.edge_attr, contact)

        num_graphs = int(batch.max().item()) + 1 if batch.numel() else 1
        pooled = x.new_zeros((num_graphs, x.size(-1)))
        pooled.index_add_(0, batch, x)
        counts = torch.bincount(batch, minlength=num_graphs).clamp_min(1).to(x.dtype)
        pooled = pooled / counts.unsqueeze(-1)
        context = self.global_context(pooled)
        logits = self.classifier(torch.cat([x, context[batch]], dim=-1)).squeeze(-1)
        return logits

    @staticmethod
    def probabilities(logits):
        return torch.sigmoid(logits)
