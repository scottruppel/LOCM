"""Signed in-degree Laplacian L_conn = D_in - W_conn."""

import numpy as np
from scipy import sparse

from locm.utils.logging import get_logger

logger = get_logger(__name__)


def signed_laplacian(W_conn: sparse.spmatrix) -> sparse.spmatrix:
    """
    Compute signed (in-degree) Laplacian: L_conn = D_in - W_conn.

    D_in[i,i] = sum_j W_conn[j,i] (in-degree). For connected component,
    L_conn has one zero eigenvalue with constant eigenvector.
    """
    W_conn = sparse.csr_matrix(W_conn)
    in_degree = np.array(W_conn.sum(axis=0)).ravel()
    D_in = sparse.diags(in_degree, format="csr")
    L_conn = D_in - W_conn
    logger.info(
        "Laplacian: shape=%s, nnz=%s, in_degree range=[%s, %s]",
        L_conn.shape,
        L_conn.nnz,
        float(in_degree.min()),
        float(in_degree.max()),
    )
    return L_conn
