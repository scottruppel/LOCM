"""
Load connectome, compute signed Laplacian and top-r spectrum, save to data/connectome and metadata.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml
import numpy as np

from locm.connectome import (
    load_adjacency,
    apply_signed_weights,
    signed_laplacian,
    compute_spectrum,
    save_spectrum,
)
from locm.connectome.signed_weights import signed_weights_metadata
from locm.utils.logging import get_logger

logger = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Precompute connectome spectrum")
    parser.add_argument("--config", type=str, default="configs/connectome.yaml")
    parser.add_argument("--input", type=str, help="Override raw connectome path")
    parser.add_argument("--r", type=int, help="Override number of modes")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    with open(root / args.config) as f:
        config = yaml.safe_load(f)

    raw_path = args.input or (root / config["raw_data_path"])
    out_dir = root / config["output_dir"]
    meta_dir = root / config["metadata_dir"]
    r = args.r or config.get("r", 512)

    # Resolve input: may be a directory with a single file or a file
    raw_path = root / raw_path if not str(raw_path).startswith("/") else Path(raw_path)
    if raw_path.is_dir():
        feather_files = list(raw_path.glob("*.feather"))
        if feather_files:
            # Prefer feather adjacency (already signed) when present.
            src = feather_files[0]
            W_conn, neuron_ids = load_adjacency(src)
        else:
            candidates = (
                list(raw_path.glob("*.npz"))
                + list(raw_path.glob("*.csv"))
                + list(raw_path.glob("*.npy"))
            )
            if not candidates:
                logger.warning("No connectome file in %s; creating synthetic small graph for testing.", raw_path)
                from scipy import sparse

                n = 500
                rng = np.random.default_rng(42)
                row = rng.integers(0, n, size=2000)
                col = rng.integers(0, n, size=2000)
                data = rng.uniform(0.1, 1.0, size=2000)
                W = sparse.csr_matrix((data, (row, col)), shape=(n, n))
                neuron_ids = np.arange(n)
                W_conn = W
            else:
                src = candidates[0]
                W, neuron_ids = load_adjacency(src)
                W_conn = apply_signed_weights(W)
    else:
        if not raw_path.exists():
            logger.warning("No connectome file in %s; creating synthetic small graph for testing.", raw_path)
            from scipy import sparse

            n = 500
            rng = np.random.default_rng(42)
            row = rng.integers(0, n, size=2000)
            col = rng.integers(0, n, size=2000)
            data = rng.uniform(0.1, 1.0, size=2000)
            W = sparse.csr_matrix((data, (row, col)), shape=(n, n))
            neuron_ids = np.arange(n)
            W_conn = W
        else:
            if str(raw_path).endswith(".feather"):
                W_conn, neuron_ids = load_adjacency(raw_path)
            else:
                W, neuron_ids = load_adjacency(raw_path)
                W_conn = apply_signed_weights(W)

    L_conn = signed_laplacian(W_conn)
    # For large directed Laplacians, 'SM' can be extremely slow/unreliable.
    # Prefer 'SR' (smallest real part) which is supported by eigs for non-symmetric matrices.
    U_r, Lambda_r = compute_spectrum(L_conn, r, which="SR")

    meta = {
        **signed_weights_metadata(),
        "n": int(W_conn.shape[0]),
        "nnz": int(W_conn.nnz),
    }
    save_spectrum(U_r, Lambda_r, out_dir, metadata=meta)

    meta_dir.mkdir(parents=True, exist_ok=True)
    with open(meta_dir / "spectrum_manifest.json", "w") as f:
        lam_real = np.real(Lambda_r)
        lam_imag = np.imag(Lambda_r)
        json.dump(
            {
                "r": int(r),
                "lambda_min_real": float(lam_real.min()) if lam_real.size else 0.0,
                "lambda_max_real": float(lam_real.max()) if lam_real.size else 0.0,
                "lambda_max_abs_imag": float(np.max(np.abs(lam_imag))) if lam_imag.size else 0.0,
                "output_dir": str(out_dir),
            },
            f,
            indent=2,
        )
    logger.info("Done. Spectrum in %s", out_dir)


if __name__ == "__main__":
    main()
