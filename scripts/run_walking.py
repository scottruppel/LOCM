"""Run walking BC training and write results to experiments/sprint3_walking."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from locm.training.walking_train import run_walking_training


def main():
    root = Path(__file__).resolve().parent.parent
    connectome_dir = root / "data" / "connectome"
    if not (connectome_dir / "U_r.npy").exists():
        print("Run scripts/precompute_spectrum.py first.")
        return
    run_walking_training(connectome_dir, out_dir=root / "experiments" / "sprint3_walking", bc_epochs=20)


if __name__ == "__main__":
    main()
