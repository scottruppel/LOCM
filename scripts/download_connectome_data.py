"""
Attempt to download FlyWire connectome data from Zenodo, or prepare raw dir for manual/Codex export.

If Zenodo download succeeds, saves to data/connectome/raw/. If it fails (e.g. no network,
API change, or no suitable file), the raw dir is left empty and precompute_spectrum.py
will use a synthetic graph when run.
"""
from pathlib import Path
import json
import sys
import urllib.request
import urllib.error

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Zenodo record for FlyWire whole-brain connectome (DOI 10.5281/zenodo.10676866)
ZENODO_RECORD_ID = "10676866"
ZENODO_API = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"


def main():
    root = Path(__file__).resolve().parent.parent
    raw_dir = root / "data" / "connectome" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Check if we already have a connectome file
    existing = list(raw_dir.glob("*.npz")) + list(raw_dir.glob("*.csv")) + list(raw_dir.glob("*.tsv"))
    if existing:
        print(f"Connectome file(s) already present: {[f.name for f in existing]}")
        print("Run: python scripts/precompute_spectrum.py")
        return

    # Try Zenodo API for file list and download link
    try:
        req = urllib.request.Request(ZENODO_API, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
    except (urllib.error.URLError, OSError, json.JSONDecodeError) as e:
        print(f"Could not reach Zenodo API: {e}")
        _print_manual_instructions(raw_dir)
        return

    files = data.get("files") or []
    if isinstance(files, dict):
        files = files.get("entries", list(files.values()))
    if not files:
        print("No files in Zenodo record.")
        _print_manual_instructions(raw_dir)
        return

    target = None
    for f in files:
        key = (f.get("key") or f.get("filename") or f.get("name") or "").lower()
        if key.endswith(".npz") or key.endswith(".csv") or key.endswith(".tsv") or ".connect" in key:
            target = f
            break
    if not target and files:
        target = files[0]

    if not target:
        print("No suitable file found in Zenodo record.")
        _print_manual_instructions(raw_dir)
        return

    links = target.get("links") or {}
    link = links.get("self") or links.get("content") or target.get("href")
    if isinstance(link, dict):
        link = link.get("href") or link.get("self")
    filename = target.get("key") or target.get("filename") or target.get("name", "connectome_download")
    if "/" in filename:
        filename = filename.split("/")[-1]
    out_path = raw_dir / filename

    if not link:
        print("Could not determine download URL for file.")
        _print_manual_instructions(raw_dir)
        return

    try:
        print(f"Downloading {filename} ...")
        urllib.request.urlretrieve(link, out_path)
        print(f"Saved to {out_path}")
        print("Run: python scripts/precompute_spectrum.py")
    except Exception as e:
        print(f"Download failed: {e}")
        _print_manual_instructions(raw_dir)


def _print_manual_instructions(raw_dir: Path) -> None:
    print()
    print("Manual options:")
    print("  1. Zenodo: https://zenodo.org/record/10676866 — download a connectivity file and place it in:")
    print(f"     {raw_dir}")
    print("  2. Codex: https://codex.flywire.ai — export connectivity, then place CSV/NPZ in the same directory.")
    print("  3. Run precompute without real data (synthetic graph): python scripts/precompute_spectrum.py")
    print()


if __name__ == "__main__":
    main()
