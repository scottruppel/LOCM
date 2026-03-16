"""
Prepare connectome data directory and document FlyWire/Codex download steps.

Does not download large files automatically; creates raw dir and a README with instructions.
"""
from pathlib import Path
import json
import sys

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

def main():
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "connectome" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = root / "data" / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    readme = raw_dir / "README.txt"
    readme.write_text("""
FlyWire connectome data (LOCM)

1. Codex (codex.flywire.ai): Use "Download Data" to export connectivity.
   FAFB v783: ~139K neurons, ~3.7M connections.

2. Format for LOCM:
   - Option A: CSV/TSV with columns: pre_synaptic, post_synaptic, weight [, neurotransmitter]
   - Option B: .npz with 'row', 'col', 'data' (COO) and optional 'neuron_ids'

3. Place file(s) in this directory, then run:
   python scripts/precompute_spectrum.py
""", encoding="utf-8")

    manifest = {
        "step": "download_connectome",
        "raw_dir": str(raw_dir),
        "note": "User must download from Codex or FlyConnectome; see raw/README.txt",
    }
    with open(meta_dir / "connectome_download_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Created {raw_dir} and {readme}")
    print("See data/connectome/raw/README.txt for download instructions.")


if __name__ == "__main__":
    main()
