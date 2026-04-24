"""Tests for protein structure metrics and binding-site GNN."""

import numpy as np
import pytest
import torch


def test_rmsd_of_identical_is_zero():
    from protein_ml.analysis.metrics import kabsch_rmsd

    coords = np.random.randn(50, 3)
    assert kabsch_rmsd(coords, coords) == pytest.approx(0.0, abs=1e-6)


def test_tm_score_bounds():
    from protein_ml.analysis.metrics import tm_score

    p = np.random.randn(80, 3) * 5
    q = np.random.randn(80, 3) * 5
    score = tm_score(p, q)
    assert 0.0 <= score <= 1.0


def test_tm_score_identical():
    from protein_ml.analysis.metrics import tm_score

    coords = np.random.randn(100, 3) * 10
    score = tm_score(coords, coords)
    assert score == pytest.approx(1.0, abs=1e-6)


def test_lddt_identical():
    from protein_ml.analysis.metrics import lddt

    coords = np.random.randn(60, 3) * 5
    assert lddt(coords, coords) == pytest.approx(100.0, abs=1e-4)


def test_plddt_to_confidence_keys():
    from protein_ml.analysis.metrics import plddt_to_confidence

    plddt = np.random.uniform(50, 100, size=200)
    result = plddt_to_confidence(plddt)
    assert set(result.keys()) == {"very_high", "confident", "low", "very_low", "mean", "median"}


def test_binding_site_gnn_forward():
    from protein_ml.models.binding_site_gnn import BindingSiteGNN, build_residue_graph

    coords = np.random.randn(30, 3) * 5
    sequence = "".join(np.random.choice(list("ACDEFGHIKLMNPQRSTVWY"), 30))

    nf, ei, ef = build_residue_graph(coords, sequence)
    model = BindingSiteGNN(hidden_dim=32, num_layers=2)
    out = model(nf, ei, ef)
    assert out.shape == (30,)
