"""Apply FlyGM-style signed weights (neurotransmitter polarity) to adjacency."""

from typing import Optional, Dict, Any

import numpy as np
from scipy import sparse

from locm.utils.logging import get_logger

logger = get_logger(__name__)

# Convention: excitatory +1, inhibitory -1 (documented in metadata)
NEUROTRANSMITTER_SIGN = {"acetylcholine": 1, "gaba": -1, "glutamate": 1, "other": 1}


def apply_signed_weights(
    W: sparse.spmatrix,
    *,
    sign_per_edge: Optional[np.ndarray] = None,
    nt_column: Optional[np.ndarray] = None,
    sign_map: Optional[Dict[str, int]] = None,
) -> sparse.spmatrix:
    """
    Return signed adjacency W_conn from raw weights and neurotransmitter polarity.

    Options:
    - sign_per_edge: 1d array of +1/-1 per edge (same order as W.nonzero())
    - nt_column: 1d array of neurotransmitter labels per edge; use sign_map (default NEUROTRANSMITTER_SIGN)
    - If neither given, returns W unchanged (all excitatory convention).

    W_conn[i,j] = W[i,j] * sign(j) so that inhibitory inputs reduce effective input.
    """
    W = sparse.csr_matrix(W)
    if sign_per_edge is not None:
        signs = np.asarray(sign_per_edge, dtype=np.float64).ravel()
        if signs.size != W.nnz:
            raise ValueError("sign_per_edge length must equal W.nnz")
    elif nt_column is not None:
        sign_map = sign_map or NEUROTRANSMITTER_SIGN
        nt = np.asarray(nt_column).ravel()
        if nt.size != W.nnz:
            raise ValueError("nt_column length must equal W.nnz")
        signs = np.array([sign_map.get(str(x).lower(), 1) for x in nt], dtype=np.float64)
    else:
        logger.info("No sign map provided; using raw weights (all excitatory convention).")
        return W

    data = W.data * signs
    W_conn = sparse.csr_matrix((data, W.indices, W.indptr), shape=W.shape)
    return W_conn


def signed_weights_metadata() -> Dict[str, Any]:
    """Return metadata dict documenting the signed weight convention."""
    return {
        "convention": "FlyGM-style neurotransmitter polarity",
        "sign_map": dict(NEUROTRANSMITTER_SIGN),
        "note": "excitatory +1, inhibitory -1; W_conn[i,j] = W[i,j] * sign(nt)",
    }
