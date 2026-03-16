"""Load FlyWire connectome data into sparse adjacency matrix and neuron IDs."""

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
from scipy import sparse

from locm.utils.logging import get_logger

logger = get_logger(__name__)


def load_adjacency(
    path: Union[str, Path],
    *,
    n_neurons: Optional[int] = None,
    dtype: type = np.float64,
) -> Tuple[sparse.spmatrix, np.ndarray]:
    """
    Load connectome from file into sparse adjacency W and neuron IDs.

    Accepts:
    - .npz with keys 'row', 'col', 'data' (COO) or 'adj' (matrix) and optional 'neuron_ids'
    - .npy for dense matrix (avoid for large connectomes)
    - .csv/.tsv: pre_synaptic, post_synaptic, weight [, neurotransmitter]

    Returns:
        W: scipy sparse matrix (CSR), shape (N, N)
        neuron_ids: 1d array of neuron identifiers (or 0..N-1 if not in file)
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Connectome path not found: {path}")

    if path.suffix == ".npz":
        W, neuron_ids = _load_npz(path, dtype)
    elif path.suffix in (".npy",):
        W, neuron_ids = _load_npy(path, dtype)
    elif path.suffix in (".csv", ".tsv"):
        W, neuron_ids = _load_csv(path, n_neurons, dtype)
    else:
        raise ValueError(f"Unsupported connectome format: {path.suffix}")

    W = sparse.csr_matrix(W)
    n = W.shape[0]
    if neuron_ids is None:
        neuron_ids = np.arange(n, dtype=np.int64)

    checksum = _checksum(W)
    logger.info(
        "Loaded adjacency: shape=%s, nnz=%s, checksum=%s",
        W.shape,
        W.nnz,
        checksum,
    )
    return W, neuron_ids


def _checksum(W: sparse.spmatrix) -> str:
    """Stable hash-like checksum for reproducibility."""
    import hashlib
    W_coo = sparse.coo_matrix(W)
    h = hashlib.sha256()
    h.update(W_coo.row.tobytes())
    h.update(W_coo.col.tobytes())
    h.update(W_coo.data.tobytes())
    return h.hexdigest()[:16]


def _load_npz(path: Path, dtype: type) -> Tuple[sparse.spmatrix, Optional[np.ndarray]]:
    data = np.load(path, allow_pickle=True)
    if "adj" in data:
        W = sparse.csr_matrix(data["adj"].astype(dtype))
    elif "row" in data and "col" in data and "data" in data:
        row, col, dat = data["row"], data["col"], data["data"].astype(dtype)
        n = int(max(row.max(), col.max()) + 1) if len(row) else 0
        W = sparse.coo_matrix((dat, (row, col)), shape=(n, n)).tocsr()
    else:
        raise ValueError("npz must contain 'adj' or ('row','col','data')")
    neuron_ids = data["neuron_ids"] if "neuron_ids" in data else None
    return W, neuron_ids


def _load_npy(path: Path, dtype: type) -> Tuple[sparse.spmatrix, None]:
    W = sparse.csr_matrix(np.load(path).astype(dtype))
    return W, None


def _load_csv(
    path: Path, n_neurons: Optional[int], dtype: type
) -> Tuple[sparse.spmatrix, None]:
    delim = "\t" if path.suffix == ".tsv" else ","
    raw = np.genfromtxt(path, delimiter=delim, dtype=None, encoding="utf-8", names=True)
    names = raw.dtype.names
    if names is None or len(raw) == 0:
        raise ValueError("CSV must have header with pre/post/weight columns")
    pre_col = "pre" if "pre" in names else "pre_synaptic"
    post_col = "post" if "post" in names else "post_synaptic"
    w_col = "weight" if "weight" in names else "synapse_count"
    pre = np.asarray(raw[pre_col], dtype=np.int64)
    post = np.asarray(raw[post_col], dtype=np.int64)
    w = np.asarray(raw[w_col], dtype=dtype)
    if n_neurons is None:
        n_neurons = int(max(pre.max(), post.max()) + 1)
    W = sparse.coo_matrix((w, (pre, post)), shape=(n_neurons, n_neurons)).tocsr()
    return W, None
