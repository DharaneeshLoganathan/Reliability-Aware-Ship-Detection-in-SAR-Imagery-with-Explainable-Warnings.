"""Controlled synthetic image degradations for robustness evaluation (Experiment 4).

Scientific note
---------------
These transformations simulate controlled visual degradations (multiplicative
speckle, Gaussian blur, contrast reduction, and resolution loss) for systematic
stress-testing. They MUST be clearly distinguished from real physical SAR
imaging variations such as sea-state clutter, radar incidence angle, or raw
complex speckle statistics.
"""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np

from src.lee_filter import to_grayscale_uint8


def add_synthetic_speckle(image: np.ndarray, variance: float, seed: int = 42) -> np.ndarray:
    """Apply zero-mean multiplicative noise: y = x + x * N(0, variance)."""
    gray = to_grayscale_uint8(image).astype(np.float64) / 255.0
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, np.sqrt(max(variance, 0.0)), size=gray.shape)
    noisy = np.clip(gray + gray * noise, 0.0, 1.0)
    return np.rint(noisy * 255.0).astype(np.uint8)


def apply_gaussian_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    """Apply Gaussian blur with standard deviation sigma."""
    gray = to_grayscale_uint8(image)
    if sigma <= 0:
        return gray
    ksize = int(max(3, 2 * int(np.ceil(3.0 * sigma)) + 1))
    return cv2.GaussianBlur(gray, (ksize, ksize), sigmaX=float(sigma), sigmaY=float(sigma))


def reduce_contrast(image: np.ndarray, factor: float) -> np.ndarray:
    """Linearly shrink intensity deviation around the image mean by ``factor`` (0..1]."""
    gray = to_grayscale_uint8(image).astype(np.float64)
    mean_val = float(np.mean(gray))
    out = mean_val + float(factor) * (gray - mean_val)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def reduce_resolution(image: np.ndarray, scale: float) -> np.ndarray:
    """Downsample by ``scale`` (0..1] and upsample back to original (H, W)."""
    gray = to_grayscale_uint8(image)
    h, w = gray.shape[:2]
    s = float(np.clip(scale, 0.1, 1.0))
    nw = max(8, int(round(w * s)))
    nh = max(8, int(round(h * s)))
    down = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA)
    up = cv2.resize(down, (w, h), interpolation=cv2.INTER_LINEAR)
    return up


def apply_degradation(
    image: np.ndarray,
    kind: str,
    level: str,
    config: Dict[str, Dict[str, float]],
    seed: int = 42,
) -> np.ndarray:
    """Apply a named synthetic degradation at low/medium/high severity."""
    if kind == "speckle":
        return add_synthetic_speckle(image, variance=float(config["speckle_variance"][level]), seed=seed)
    if kind == "blur":
        return apply_gaussian_blur(image, sigma=float(config["gaussian_blur_sigma"][level]))
    if kind == "contrast":
        return reduce_contrast(image, factor=float(config["contrast_factor"][level]))
    if kind == "resolution":
        return reduce_resolution(image, scale=float(config["resolution_scale"][level]))
    raise ValueError(f"Unknown synthetic degradation kind: {kind}")
