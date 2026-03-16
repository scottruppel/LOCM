"""Top-r eigendecomposition of L_conn; save/load U_r and Lambda_r."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh

from locm.utils.logging import get_logger

logger = get_logger(__name__)


def compute_spectrum(
    L_conn: sparse.spmatrix,
    r: int,
    *,
    which: str = "SM",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute top-r eigenvalues and eigenvectors of L_conn using ARPACK.

    which: 'SM' for smallest magnitude (null space / low frequencies), 'LA' for largest algebraic.
    Returns:
        U_r: (N, r) eigenvectors
        Lambda_r: (r,) eigenvalues
    """
    L_conn = sparse.csr_matrix(L_conn)
    n = L_conn.shape[0]
    if r >= n:
        r = n - 1
    try:
        eigenvalues, U_r = eigsh(L_conn, k=r, which=which, return_eigenvectors=True)
    except Exception as e:
        logger.exception("eigsh failed: %s", e)
        raise
    Lambda_r = np.asarray(eigenvalues, dtype=np.float64)
    cond = float(Lambda_r.max() / (Lambda_r.min() + 1e-12)) if r > 0 else 0.0
    logger.info(
        "Spectrum: r=%s, lambda range=[%s, %s], cond_approx=%s",
        r,
        float(Lambda_r.min()),
        float(Lambda_r.max()),
        cond,
    )
    return U_r, Lambda_r


def save_spectrum(
    U_r: np.ndarray,
    Lambda_r: np.ndarray,
    out_dir: Union[str, Path],
    *,
    metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Save U_r, Lambda_r and optional manifest to out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "U_r.npy", U_r)
    np.save(out_dir / "Lambda_r.npy", Lambda_r)
    manifest = {
        "r": int(U_r.shape[1]),
        "n": int(U_r.shape[0]),
        "lambda_min": float(np.min(Lambda_r)),
        "lambda_max": float(np.max(Lambda_r)),
        **(metadata or {}),
    }
    import json
    manifest_path = out_dir / "spectrum_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Saved spectrum to %s", out_dir)
    return out_dir


def load_spectrum(
    path: Union[str, Path],
) -> Tuple[np.ndarray, np.ndarray]:
    """Load U_r and Lambda_r from directory containing U_r.npy and Lambda_r.npy."""
    path = Path(path)
    U_r = np.load(path / "U_r.npy")
    Lambda_r = np.load(path / "Lambda_r.npy")
    return U_r, Lambda_r
