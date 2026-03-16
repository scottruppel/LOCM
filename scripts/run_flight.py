"""Run flight BC training and write results to experiments/sprint4_flight."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from locm.training.flight_train import run_flight_training


def main():
    root = Path(__file__).resolve().parent.parent
    connectome_dir = root / "data" / "connectome"
    if not (connectome_dir / "U_r.npy").exists():
        print("Run scripts/precompute_spectrum.py first.")
        return
    run_flight_training(connectome_dir, out_dir=root / "experiments" / "sprint4_flight", bc_epochs=20)


if __name__ == "__main__":
    main()
