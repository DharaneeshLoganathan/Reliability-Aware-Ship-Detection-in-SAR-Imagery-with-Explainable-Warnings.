"""Shared utilities: config loading, seeding, logging, hardware info, safe paths."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Load YAML configuration relative to current dir or project root."""
    path = Path(config_path)
    if not path.is_file():
        candidate = PROJECT_ROOT / path
        if candidate.is_file():
            path = candidate
        else:
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def resolve_path(path_value: str | Path, base_dir: str | Path | None = None) -> Path:
    """Resolve a relative path against base_dir (defaults to project root)."""
    p = Path(path_value)
    if p.is_absolute():
        return p
    root = Path(base_dir) if base_dir is not None else PROJECT_ROOT
    return (root / p).resolve()


def ensure_dir(path: str | Path) -> Path:
    """Create directory if missing and return Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int = 42) -> None:
    """Set deterministic random seeds for Python, NumPy, and PyTorch (if available)."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def get_logger(name: str = "sar_reliability", level: int = logging.INFO) -> logging.Logger:
    """Create or retrieve a formatted console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def get_hardware_info() -> Dict[str, Any]:
    """Collect reproducible Python, hardware, and key library version information."""
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cuda_available": False,
        "gpu_name": None,
        "packages": {},
    }
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception as exc:
        info["torch_error"] = str(exc)

    for pkg in [
        "torch",
        "torchvision",
        "ultralytics",
        "cv2",
        "numpy",
        "scipy",
        "pandas",
        "sklearn",
        "shap",
        "streamlit",
        "matplotlib",
        "seaborn",
        "joblib",
        "yaml",
        "PIL",
    ]:
        try:
            mod = __import__(pkg)
            info["packages"][pkg] = getattr(mod, "__version__", "installed")
        except Exception:
            info["packages"][pkg] = None
    return info


def save_json(data: Any, path: str | Path) -> Path:
    """Save a JSON object safely with UTF-8 encoding."""
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=_json_default)
    return p


def load_json(path: str | Path) -> Any:
    """Load JSON file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def config_fingerprint(cfg: Dict[str, Any]) -> str:
    """Compute a short deterministic SHA-256 hash of a config dictionary."""
    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]
