"""Run curriculum (mixed + transition episodes) and log to experiments/sprint5_transition."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from locm.training.curriculum import run_curriculum


def main():
    root = Path(__file__).resolve().parent.parent
    connectome_dir = root / "data" / "connectome"
    if not (connectome_dir / "U_r.npy").exists():
        print("Run scripts/precompute_spectrum.py first.")
        return
    run_curriculum(connectome_dir, out_dir=root / "experiments" / "sprint5_transition", mixed_episodes=5, transition_episodes=3)


if __name__ == "__main__":
    main()
