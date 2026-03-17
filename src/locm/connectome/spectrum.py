"""Top-r eigendecomposition of L_conn; save/load U_r and Lambda_r."""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigs, eigsh

from locm.utils.logging import get_logger

logger = get_logger(__name__)


def compute_spectrum(
    L_conn: sparse.spmatrix,
    r: int,
    *,
    which: str = "SM",
    maxiter: int = 5000,
    tol: float = 1e-6,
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

    # Heuristic symmetry check (cheap): compare nnz pattern & values vs transpose
    is_symmetric = False
    try:
        diff_nnz = (L_conn - L_conn.T).nnz
        is_symmetric = diff_nnz == 0
    except Exception:
        is_symmetric = False

    logger.info(
        "Computing spectrum: n=%s r=%s which=%s symmetric=%s maxiter=%s tol=%s",
        n,
        r,
        which,
        is_symmetric,
        maxiter,
        tol,
    )

    try:
        if is_symmetric:
            eigenvalues, U_r = eigsh(
                L_conn,
                k=r,
                which=which,
                return_eigenvectors=True,
                maxiter=maxiter,
                tol=tol,
            )
        else:
            # Non-symmetric directed Laplacian: fall back to eigs.
            # Pragmatic approach: discard imaginary component and keep real parts for downstream real-valued LOCM.
            eigenvalues, U_r = eigs(L_conn, k=r, which=which, maxiter=maxiter, tol=tol)
    except Exception as e:
        logger.exception("ARPACK eigensolve failed: %s", e)
        raise

    Lambda_r = np.asarray(eigenvalues)
    U_r = np.asarray(U_r)

    lam_real = np.real(Lambda_r)
    lam_imag = np.imag(Lambda_r)
    u_imag_max = float(np.max(np.abs(np.imag(U_r)))) if np.iscomplexobj(U_r) else 0.0
    logger.info(
        "Spectrum: r=%s, real(lambda) range=[%s, %s], max|imag(lambda)|=%s",
        r,
        float(lam_real.min()) if lam_real.size else 0.0,
        float(lam_real.max()) if lam_real.size else 0.0,
        float(np.max(np.abs(lam_imag))) if lam_imag.size else 0.0,
    )

    if (not is_symmetric) and (np.iscomplexobj(Lambda_r) or np.iscomplexobj(U_r)):
        logger.warning(
            "Pragmatic real-mode projection: discarding imaginary parts (max|imag(lambda)|=%s, max|imag(U)|=%s).",
            float(np.max(np.abs(lam_imag))) if lam_imag.size else 0.0,
            u_imag_max,
        )
        Lambda_r = lam_real.astype(np.float64, copy=False)
        U_r = np.real(U_r).astype(np.float64, copy=False)
    else:
        Lambda_r = np.asarray(Lambda_r, dtype=np.float64)
        U_r = np.asarray(U_r, dtype=np.float64)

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
    # Ensure real-valued artifacts on disk (pragmatic approach).
    lam_real = np.real(Lambda_r)
    lam_imag = np.imag(Lambda_r)
    U_real = np.real(U_r)
    U_imag_max = float(np.max(np.abs(np.imag(U_r)))) if np.iscomplexobj(U_r) else 0.0

    np.save(out_dir / "U_r.npy", U_real)
    np.save(out_dir / "Lambda_r.npy", lam_real)
    manifest = {
        "r": int(U_r.shape[1]),
        "n": int(U_r.shape[0]),
        "lambda_min_real": float(np.min(lam_real)),
        "lambda_max_real": float(np.max(lam_real)),
        "lambda_max_abs_imag": float(np.max(np.abs(lam_imag))) if lam_imag.size else 0.0,
        "U_max_abs_imag": U_imag_max,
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
