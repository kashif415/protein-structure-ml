"""
Structural metrics for evaluating protein structure predictions.

Implements:
  - Kabsch-aligned RMSD
  - TM-score (Zhang & Skolnick, 2004)
  - GDT-TS (global distance test)
  - lDDT (local distance difference test)
  - pLDDT aggregation helpers
"""

from __future__ import annotations

import numpy as np


def kabsch_rmsd(p: np.ndarray, q: np.ndarray) -> float:
    """Kabsch-aligned RMSD between two coordinate sets."""
    assert p.shape == q.shape, "Shape mismatch"

    p_c = p - p.mean(axis=0)
    q_c = q - q.mean(axis=0)
    h = p_c.T @ q_c
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1, 1, d]) @ u.T
    p_rot = p_c @ rotation.T
    return float(np.sqrt(np.mean(np.sum((p_rot - q_c) ** 2, axis=-1))))


def tm_score(p: np.ndarray, q: np.ndarray, l_target: int | None = None) -> float:
    """
    TM-score (higher = better). Values > 0.5 imply roughly the same fold.
    """
    assert p.shape == q.shape
    n = p.shape[0]
    l_target = l_target or n
    d0 = 1.24 * (l_target - 15) ** (1 / 3) - 1.8 if l_target > 21 else 0.5

    p_c = p - p.mean(axis=0)
    q_c = q - q.mean(axis=0)
    h = p_c.T @ q_c
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1, 1, d]) @ u.T
    p_rot = p_c @ rot.T
    dists = np.linalg.norm(p_rot - q_c, axis=-1)
    return float(np.mean(1.0 / (1.0 + (dists / d0) ** 2)))


def gdt_ts(
    p: np.ndarray, q: np.ndarray, cutoffs: tuple = (1.0, 2.0, 4.0, 8.0)
) -> float:
    """GDT-TS: average fraction of residues within distance cutoffs."""
    assert p.shape == q.shape
    p_c = p - p.mean(axis=0)
    q_c = q - q.mean(axis=0)
    h = p_c.T @ q_c
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1, 1, d]) @ u.T
    p_rot = p_c @ rot.T
    dists = np.linalg.norm(p_rot - q_c, axis=-1)
    return float(100 * np.mean([np.mean(dists <= c) for c in cutoffs]))


def lddt(
    pred_coords: np.ndarray,
    true_coords: np.ndarray,
    cutoff: float = 15.0,
    thresholds: tuple = (0.5, 1.0, 2.0, 4.0),
) -> float:
    """Superposition-free local distance difference test."""
    assert pred_coords.shape == true_coords.shape
    true_d = np.linalg.norm(
        true_coords[:, None, :] - true_coords[None, :, :], axis=-1
    )
    pred_d = np.linalg.norm(
        pred_coords[:, None, :] - pred_coords[None, :, :], axis=-1
    )
    mask = (true_d < cutoff) & (true_d > 0)
    np.fill_diagonal(mask, False)
    diffs = np.abs(true_d - pred_d)

    scores = []
    for t in thresholds:
        preserved = (diffs < t) & mask
        scores.append(preserved.sum() / mask.sum() if mask.sum() > 0 else 0.0)
    return float(100 * np.mean(scores))


def plddt_to_confidence(plddt: np.ndarray) -> dict:
    """Bucket pLDDT scores into AlphaFold confidence bands."""
    return {
        "very_high": float(np.mean(plddt >= 90)),
        "confident": float(np.mean((plddt >= 70) & (plddt < 90))),
        "low": float(np.mean((plddt >= 50) & (plddt < 70))),
        "very_low": float(np.mean(plddt < 50)),
        "mean": float(np.mean(plddt)),
        "median": float(np.median(plddt)),
    }
