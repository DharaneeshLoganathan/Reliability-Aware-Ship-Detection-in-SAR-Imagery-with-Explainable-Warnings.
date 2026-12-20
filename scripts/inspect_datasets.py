"""Inspect actual dataset directories before running any conversion script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing import inspect_directory_structure
from src.utils import load_config, resolve_path, save_json


def main() -> None:
    cfg = load_config("config.yaml")
    report = {
        "SSDD": inspect_directory_structure(resolve_path(cfg["paths"]["ssdd_dir"])),
        "HRSID": inspect_directory_structure(resolve_path(cfg["paths"]["hrsid_dir"])),
        "background": inspect_directory_structure(resolve_path(cfg["paths"]["background_dir"])),
    }
    out_path = resolve_path(cfg["paths"]["metrics_dir"]) / "dataset_inspection.json"
    save_json(report, out_path)
    print(json.dumps(report, indent=2))
    print(f"\nSaved dataset inspection report to: {out_path}")


if __name__ == "__main__":
    main()
