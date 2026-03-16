"""
Plot 2-3 spectral modes (eigenvectors) and save to experiments/sprint0_spectrum/.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from locm.connectome import load_spectrum
from locm.utils.logging import get_logger

logger = get_logger(__name__)


def main():
    root = Path(__file__).resolve().parent.parent
    spec_dir = root / "data" / "connectome"
    out_dir = root / "experiments" / "sprint0_spectrum"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (spec_dir / "U_r.npy").exists():
        logger.warning("No U_r.npy in %s; run scripts/precompute_spectrum.py first.", spec_dir)
        return

    U_r, Lambda_r = load_spectrum(spec_dir)
    n, r = U_r.shape
    num_plot = min(3, r)

    fig, axes = plt.subplots(num_plot, 1, figsize=(8, 2 * num_plot), sharex=True)
    if num_plot == 1:
        axes = [axes]
    for i in range(num_plot):
        axes[i].plot(U_r[:, i], alpha=0.8)
        axes[i].set_ylabel(f"Mode {i} (λ≈{Lambda_r[i]:.4f})")
        axes[i].grid(True, alpha=0.3)
    axes[-1].set_xlabel("Neuron index")
    fig.suptitle("Spectral modes (top eigenvectors of L_conn)")
    plt.tight_layout()
    fig.savefig(out_dir / "spectral_modes.png", dpi=150)
    plt.close()
    logger.info("Saved %s", out_dir / "spectral_modes.png")


if __name__ == "__main__":
    main()
