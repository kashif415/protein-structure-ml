"""
Graph neural network for ligand binding pocket prediction.

Takes a 3D structure and predicts per-residue binding probability via
message passing over the residue-level contact graph.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeConv(nn.Module):
    """Edge-conditioned message passing layer."""

    def __init__(self, node_dim: int, edge_dim: int, out_dim: int):
        super().__init__()
        self.msg_mlp = nn.Sequential(
            nn.Linear(2 * node_dim + edge_dim, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.update_mlp = nn.Sequential(
            nn.Linear(node_dim + out_dim, out_dim), nn.ReLU()
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_index
        messages = self.msg_mlp(torch.cat([x[src], x[dst], edge_attr], dim=-1))
        agg = torch.zeros(x.size(0), messages.size(-1), device=x.device)
        agg.index_add_(0, dst, messages)
        return self.update_mlp(torch.cat([x, agg], dim=-1))


class BindingSiteGNN(nn.Module):
    """
    GNN predicting per-residue binding-site probability.

    Node features: one-hot amino acid + hydrophobicity + charge (22 dims)
    Edge features: distance + contact buckets (4 dims)
    """

    def __init__(
        self,
        node_dim: int = 22,
        edge_dim: int = 4,
        hidden_dim: int = 128,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.node_encoder = nn.Linear(node_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)

        self.layers = nn.ModuleList(
            [EdgeConv(hidden_dim, hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        node_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> torch.Tensor:
        x = self.node_encoder(node_features)
        e = self.edge_encoder(edge_features)
        for layer, norm in zip(self.layers, self.norms):
            h = layer(x, edge_index, e)
            x = norm(x + self.dropout(h))
        return self.classifier(x).squeeze(-1)


def build_residue_graph(
    coords: np.ndarray, sequence: str, contact_threshold: float = 8.0
):
    """Build a residue-level contact graph from Cα coordinates."""
    n = len(sequence)
    assert coords.shape == (n, 3)

    aa_to_idx = {aa: i for i, aa in enumerate("ACDEFGHIKLMNPQRSTVWY")}
    hydrophobicity = {
        "A": 1.8, "C": 2.5, "D": -3.5, "E": -3.5, "F": 2.8, "G": -0.4, "H": -3.2,
        "I": 4.5, "K": -3.9, "L": 3.8, "M": 1.9, "N": -3.5, "P": -1.6, "Q": -3.5,
        "R": -4.5, "S": -0.8, "T": -0.7, "V": 4.2, "W": -0.9, "Y": -1.3,
    }
    charge = {"D": -1, "E": -1, "K": 1, "R": 1, "H": 0.1}

    node_feats = np.zeros((n, 22), dtype=np.float32)
    for i, aa in enumerate(sequence):
        if aa in aa_to_idx:
            node_feats[i, aa_to_idx[aa]] = 1.0
        node_feats[i, 20] = hydrophobicity.get(aa, 0.0)
        node_feats[i, 21] = charge.get(aa, 0.0)

    dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    src, dst = np.where((dists < contact_threshold) & (dists > 0))
    edge_dists = dists[src, dst]

    edge_feats = np.zeros((len(src), 4), dtype=np.float32)
    edge_feats[:, 0] = edge_dists / contact_threshold
    edge_feats[:, 1] = (edge_dists < 4.0).astype(np.float32)
    edge_feats[:, 2] = ((edge_dists >= 4.0) & (edge_dists < 6.0)).astype(np.float32)
    edge_feats[:, 3] = ((edge_dists >= 6.0) & (edge_dists < 8.0)).astype(np.float32)

    return (
        torch.from_numpy(node_feats),
        torch.from_numpy(np.stack([src, dst], axis=0)).long(),
        torch.from_numpy(edge_feats),
    )


def predict_binding_sites(
    model: BindingSiteGNN,
    coords: np.ndarray,
    sequence: str,
) -> np.ndarray:
    """Return per-residue binding-site probabilities."""
    model.eval()
    nf, ei, ef = build_residue_graph(coords, sequence)
    with torch.no_grad():
        return torch.sigmoid(model(nf, ei, ef)).cpu().numpy()
