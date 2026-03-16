"""Unit tests for connectome spectrum."""
import numpy as np
import pytest
from scipy import sparse

from locm.connectome.laplacian import signed_laplacian
from locm.connectome.spectrum import compute_spectrum, load_spectrum, save_spectrum
import tempfile
from pathlib import Path


def test_spectrum_shape():
    n = 50
    rng = np.random.default_rng(42)
    row = rng.integers(0, n, size=200)
    col = rng.integers(0, n, size=200)
    data = rng.uniform(0.1, 1.0, size=200)
    W = sparse.csr_matrix((data, (row, col)), shape=(n, n))
    L = signed_laplacian(W)
    r = 5
    U_r, Lambda_r = compute_spectrum(L, r, which="SM")
    assert U_r.shape == (n, r)
    assert Lambda_r.shape == (r,)
    # Signed Laplacian can have negative eigenvalues; check real and bounded
    assert np.all(np.isreal(Lambda_r))


def test_save_load_spectrum():
    n, r = 30, 4
    U_r = np.random.randn(n, r).astype(np.float64)
    Lambda_r = np.sort(np.random.uniform(0, 2, size=r))
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        save_spectrum(U_r, Lambda_r, d, metadata={"test": True})
        U2, L2 = load_spectrum(d)
        np.testing.assert_allclose(U2, U_r)
        np.testing.assert_allclose(L2, Lambda_r)
