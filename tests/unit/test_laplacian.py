"""Unit tests for connectome Laplacian."""
import numpy as np
import pytest
from scipy import sparse

from locm.connectome.laplacian import signed_laplacian


def test_laplacian_shape():
    n = 20
    rng = np.random.default_rng(42)
    row = rng.integers(0, n, size=50)
    col = rng.integers(0, n, size=50)
    data = rng.uniform(0.1, 1.0, size=50)
    W = sparse.csr_matrix((data, (row, col)), shape=(n, n))
    L = signed_laplacian(W)
    assert L.shape == (n, n)
    assert sparse.isspmatrix(L)


def test_laplacian_null_space_constant_eigenvector():
    # Connected undirected graph: L @ ones = 0
    n = 10
    row = np.arange(n - 1)
    col = np.arange(1, n)
    data = np.ones(n - 1)
    W = sparse.csr_matrix((np.concatenate([data, data]), (np.concatenate([row, col]), np.concatenate([col, row]))), shape=(n, n))
    L = signed_laplacian(W)
    ones = np.ones(n)
    L_ones = L @ ones
    np.testing.assert_allclose(L_ones, 0.0, atol=1e-10)
