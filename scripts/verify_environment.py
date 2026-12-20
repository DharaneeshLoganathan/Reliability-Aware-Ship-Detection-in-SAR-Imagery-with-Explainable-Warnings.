"""Verify Python environment, GPU availability, package versions, and project folders."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import ensure_dir, get_hardware_info, load_config, resolve_path, save_json


def main() -> None:
    cfg = load_config("config.yaml")
    info = get_hardware_info()

    # Ensure standard output directories exist
    for key in [
        "ssdd_dir",
        "hrsid_dir",
        "background_dir",
        "processed_dir",
        "models_dir",
        "predictions_dir",
        "metrics_dir",
        "tables_dir",
        "graphs_dir",
        "explanations_dir",
        "paper_dir",
    ]:
        ensure_dir(resolve_path(cfg["paths"][key]))

    out_path = resolve_path(cfg["paths"]["metrics_dir"]) / "environment_info.json"
    save_json(info, out_path)
    print(json.dumps(info, indent=2))
    print(f"\nSaved environment snapshot to: {out_path}")

    missing = [k for k, v in info["packages"].items() if v is None]
    if missing:
        print(f"\nMissing optional/required packages: {missing}")
        print("Install with: pip install -r requirements.txt")
    else:
        print("\nAll listed packages are installed.")


if __name__ == "__main__":
    main()
