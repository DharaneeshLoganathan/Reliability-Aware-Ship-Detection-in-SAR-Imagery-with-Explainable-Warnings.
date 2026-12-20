"""SAR image quality and texture indicator extraction.

Scientific note
---------------
These features quantify pixel-intensity statistics, local variation, entropy,
and edge/gradient sharpness on the input image representation. They are useful
*image quality indicators* for reliability estimation and unfamiliar-condition
detection, but they do NOT individually establish true physical radar speckle
noise (ENL/sigma0).
"""

from __future__ import annotations

from typing import Dict

import cv2
import numpy as np

from src.lee_filter import to_grayscale_uint8

QUALITY_FEATURE_NAMES = [
    "mean_intensity",
    "std_intensity",
    "rms_contrast",
    "entropy",
    "local_cv",
    "laplacian_var",
    "gradient_magnitude_mean",
]


def shannon_entropy(gray_u8: np.ndarray, bins: int = 256) -> float:
    """Compute discrete Shannon entropy (in bits) of an 8-bit grayscale image."""
    hist = cv2.calcHist([gray_u8], [0], None, [bins], [0, 256]).ravel().astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.0
    probs = hist / total
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def local_coefficient_of_variation(
    gray_f: np.ndarray,
    window_size: int = 5,
    eps: float = 1e-6,
) -> float:
    """Compute mean local coefficient of variation (local_std / (local_mean + eps))."""
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError(f"window_size must be an odd integer >= 3, got {window_size}")
    mean = cv2.boxFilter(gray_f, ddepth=-1, ksize=(window_size, window_size), borderType=cv2.BORDER_REFLECT)
    sqr_mean = cv2.boxFilter(
        gray_f * gray_f, ddepth=-1, ksize=(window_size, window_size), borderType=cv2.BORDER_REFLECT
    )
    var = np.maximum(sqr_mean - mean * mean, 0.0)
    local_std = np.sqrt(var)
    local_cv_map = local_std / (np.abs(mean) + eps)
    return float(np.mean(local_cv_map))


def extract_quality_features(
    image: np.ndarray,
    entropy_bins: int = 256,
    local_window_size: int = 5,
) -> Dict[str, float]:
    """Extract scalar image quality indicators from a single image."""
    gray_u8 = to_grayscale_uint8(image)
    gray_f = gray_u8.astype(np.float64)

    mean_val = float(np.mean(gray_f))
    std_val = float(np.std(gray_f))
    # RMS contrast: std of intensities normalized to [0, 1]
    rms_contrast = float(np.sqrt(np.mean((gray_f - mean_val) ** 2)) / 255.0)
    ent = shannon_entropy(gray_u8, bins=entropy_bins)
    lcv = local_coefficient_of_variation(gray_f, window_size=local_window_size)

    lap = cv2.Laplacian(gray_f, ddepth=cv2.CV_64F)
    lap_var = float(np.var(lap))

    gx = cv2.Sobel(gray_f, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_f, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = float(np.mean(np.sqrt(gx * gx + gy * gy)))

    return {
        "mean_intensity": mean_val,
        "std_intensity": std_val,
        "rms_contrast": rms_contrast,
        "entropy": ent,
        "local_cv": lcv,
        "laplacian_var": lap_var,
        "gradient_magnitude_mean": grad_mag,
    }
