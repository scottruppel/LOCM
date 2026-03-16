"""Unit tests for signed_weights."""
import numpy as np
from scipy import sparse

from locm.connectome.signed_weights import apply_signed_weights, signed_weights_metadata


def test_signed_weights_no_change_when_no_sign():
    W = sparse.csr_matrix([[0, 1.0], [2.0, 0]])
    W_conn = apply_signed_weights(W)
    np.testing.assert_allclose(W_conn.toarray(), W.toarray())


def test_signed_weights_with_sign_per_edge():
    W = sparse.csr_matrix([[0, 1.0, 2.0], [0, 0, 0], [0, 0, 0]])
    # W has edges (0,1) and (0,2); give -1 for (0,1) and +1 for (0,2)
    sign_per_edge = np.array([-1.0, 1.0])
    W_conn = apply_signed_weights(W, sign_per_edge=sign_per_edge)
    assert W_conn[0, 1] == -1.0
    assert W_conn[0, 2] == 2.0


def test_signed_weights_metadata():
    meta = signed_weights_metadata()
    assert "convention" in meta
    assert "sign_map" in meta
