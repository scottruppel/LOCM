"""Run ablation experiments and write to experiments/sprint6_analysis."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from locm.training.ablations import run_ablations


def main():
    root = Path(__file__).resolve().parent.parent
    connectome_dir = root / "data" / "connectome"
    if not (connectome_dir / "U_r.npy").exists():
        print("Run scripts/precompute_spectrum.py first.")
        return
    run_ablations(connectome_dir, out_dir=root / "experiments" / "sprint6_analysis", bc_epochs=15)


if __name__ == "__main__":
    main()
