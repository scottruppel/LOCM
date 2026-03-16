"""Build experiment manifest from experiment dirs for reproducibility."""
from pathlib import Path
import json
from typing import Any, Dict, List


def collect_manifest(experiments_root: Path) -> List[Dict[str, Any]]:
    """Scan experiments_root for config.json + metrics.json; return list of run records."""
    records = []
    for d in experiments_root.iterdir():
        if not d.is_dir():
            continue
        config_path = d / "config.json"
        metrics_path = d / "metrics.json"
        if not config_path.exists():
            continue
        rec = {"run_id": d.name, "path": str(d)}
        try:
            rec["config"] = json.loads(config_path.read_text())
        except Exception:
            rec["config"] = None
        if metrics_path.exists():
            try:
                rec["metrics"] = json.loads(metrics_path.read_text())
            except Exception:
                rec["metrics"] = None
        else:
            rec["metrics"] = None
        records.append(rec)
    return records


def write_manifest(experiments_root: Path, output_path: Path) -> Path:
    """Write experiment_index.json (or manifest.json) to output_path."""
    records = collect_manifest(experiments_root)
    manifest = {"experiments": records, "n": len(records)}
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2))
    return output_path
