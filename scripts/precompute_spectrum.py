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
        candidates = list(raw_path.glob("*.npz")) + list(raw_path.glob("*.csv")) + list(raw_path.glob("*.npy"))
        if not candidates:
            logger.warning("No connectome file in %s; creating synthetic small graph for testing.", raw_path)
            from scipy import sparse
            n = 500
            rng = np.random.default_rng(42)
            row = rng.integers(0, n, size=2000)
            col = rng.integers(0, n, size=2000)
            data = rng.uniform(0.1, 1.0, size=2000)
            W, _ = sparse.csr_matrix((data, (row, col)), shape=(n, n)), np.arange(n)
        else:
            W, neuron_ids = load_adjacency(candidates[0])
    else:
        if not raw_path.exists():
            logger.warning("Input %s not found; creating synthetic 500-node graph.", raw_path)
            from scipy import sparse
            n = 500
            rng = np.random.default_rng(42)
            row = rng.integers(0, n, size=2000)
            col = rng.integers(0, n, size=2000)
            data = rng.uniform(0.1, 1.0, size=2000)
            W = sparse.csr_matrix((data, (row, col)), shape=(n, n))
            neuron_ids = np.arange(n)
        else:
            W, neuron_ids = load_adjacency(raw_path)

    W_conn = apply_signed_weights(W)
    L_conn = signed_laplacian(W_conn)
    U_r, Lambda_r = compute_spectrum(L_conn, r, which="SM")

    meta = {
        **signed_weights_metadata(),
        "n": int(W.shape[0]),
        "nnz": int(W.nnz),
    }
    save_spectrum(U_r, Lambda_r, out_dir, metadata=meta)

    meta_dir.mkdir(parents=True, exist_ok=True)
    with open(meta_dir / "spectrum_manifest.json", "w") as f:
        json.dump({"r": r, "lambda_min": float(Lambda_r.min()), "lambda_max": float(Lambda_r.max()), "output_dir": str(out_dir)}, f, indent=2)
    logger.info("Done. Spectrum in %s", out_dir)


if __name__ == "__main__":
    main()
