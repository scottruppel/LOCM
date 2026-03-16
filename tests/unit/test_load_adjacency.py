"""Unit tests for load_adjacency."""
import numpy as np
import pytest
from scipy import sparse
from pathlib import Path
import tempfile

from locm.connectome.load_adjacency import load_adjacency, _checksum


def test_load_npz_coo():
    row = np.array([0, 1, 2])
    col = np.array([1, 2, 0])
    data = np.array([1.0, 2.0, 3.0])
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "adj.npz"
        np.savez(path, row=row, col=col, data=data)
        W, neuron_ids = load_adjacency(path)
        assert W.shape[0] == W.shape[1]
        assert W.shape[0] >= 3 and W.nnz == 3
        assert neuron_ids is None or len(neuron_ids) == W.shape[0]


def test_checksum_stable():
    W = sparse.csr_matrix([[0, 1], [2, 0]])
    c1 = _checksum(W)
    c2 = _checksum(W)
    assert c1 == c2
