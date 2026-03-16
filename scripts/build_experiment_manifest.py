"""Build experiments/manifest.json from all experiment dirs."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from locm.utils.experiment_manifest import write_manifest


def main():
    root = Path(__file__).resolve().parent.parent
    experiments_root = root / "experiments"
    out = root / "experiments" / "manifest.json"
    if not experiments_root.exists():
        experiments_root.mkdir(parents=True)
    write_manifest(experiments_root, out)
    print("Wrote", out)


if __name__ == "__main__":
    main()
