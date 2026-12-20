"""SAR image enhancement: documented Lee Filter, CLAHE, and combined pipeline.

Scientific note on input representation
--------------------------------------
Public ship-detection benchmarks such as SSDD and HRSID are commonly distributed
as 8-bit normalized grayscale display images (values 0..255), NOT calibrated
linear radar intensity/power measurements (sigma0). The classical Lee (1980)
filter assumes a multiplicative speckle model on intensity imagery:

    y = x * n,  with E[n] = 1, Var[n] = sigma_n^2

When applied to normalized 8-bit display imagery, the estimated variance term
serves as an adaptive local-smoothing parameter rather than a physically
calibrated equivalent number of looks (ENL) estimator. We therefore document
this explicitly and keep the local-variance computation reproducible.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np


def to_grayscale_uint8(image: np.ndarray) -> np.ndarray:
    """Convert BGR/BGRA/RGB/float image to single-channel uint8 grayscale (0..255)."""
    if image is None or image.size == 0:
        raise ValueError("Input image is empty or None.")
    arr = image
    if arr.ndim == 3:
        if arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        elif arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.shape[2] == 1:
            arr = arr[:, :, 0]
        else:
            raise ValueError(f"Unsupported channel count: {arr.shape[2]}")
    elif arr.ndim != 2:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")

    if arr.dtype == np.uint8:
        return arr.copy()
    arr_f = arr.astype(np.float64)
    if arr_f.max() <= 1.0 and arr_f.min() >= 0.0:
        arr_f = arr_f * 255.0
    return np.clip(np.rint(arr_f), 0, 255).astype(np.uint8)


def ensure_3channel_bgr(image: np.ndarray) -> np.ndarray:
    """Return a 3-channel uint8 BGR image suitable for YOLOv8 inference."""
    gray = to_grayscale_uint8(image)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def lee_filter(
    image: np.ndarray,
    window_size: int = 5,
    noise_variance: float | None = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Apply the adaptive Lee (1980) speckle-reduction filter.

    Parameters
    ----------
    image : np.ndarray
        2D grayscale or 3-channel BGR SAR image (typically 8-bit normalized display).
    window_size : int, default 5
        Odd spatial window size for local mean and variance estimation.
    noise_variance : float or None, default None
        Assumed overall variance. If None, estimated robustly as the median of
        local window variances (for additive/display-scaled proxy filtering).
    eps : float, default 1e-8
        Numerical stability term preventing division by zero.

    Returns
    -------
    np.ndarray
        Filtered image matching the input dimensionality (uint8).
    """
    if window_size < 3 or window_size % 2 == 0:
        raise ValueError(f"window_size must be an odd integer >= 3, got {window_size}")

    is_color = image.ndim == 3 and image.shape[2] >= 3
    gray = to_grayscale_uint8(image).astype(np.float64)

    img_mean = cv2.boxFilter(gray, ddepth=-1, ksize=(window_size, window_size), borderType=cv2.BORDER_REFLECT)
    img_sqr_mean = cv2.boxFilter(
        gray * gray, ddepth=-1, ksize=(window_size, window_size), borderType=cv2.BORDER_REFLECT
    )
    img_variance = np.maximum(img_sqr_mean - img_mean * img_mean, 0.0)

    if noise_variance is None:
        overall_variance = float(np.median(img_variance))
    else:
        overall_variance = float(noise_variance)

    if overall_variance <= eps:
        filtered = gray
    else:
        weights = img_variance / (img_variance + overall_variance + eps)
        filtered = img_mean + weights * (gray - img_mean)

    out_u8 = np.clip(np.rint(filtered), 0, 255).astype(np.uint8)
    if is_color:
        return cv2.cvtColor(out_u8, cv2.COLOR_GRAY2BGR)
    return out_u8


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE)."""
    if clip_limit <= 0:
        raise ValueError(f"clip_limit must be > 0, got {clip_limit}")
    is_color = image.ndim == 3 and image.shape[2] >= 3
    gray = to_grayscale_uint8(image)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size))
    enhanced = clahe.apply(gray)
    if is_color:
        return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    return enhanced


def generate_enhanced_versions(
    image: np.ndarray,
    lee_window_size: int = 5,
    lee_noise_variance: float | None = None,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid_size: Tuple[int, int] = (8, 8),
    as_bgr: bool = True,
) -> Dict[str, np.ndarray]:
    """Generate the four aligned image versions used for consistency assessment.

    Returns dict with keys: ``original``, ``lee``, ``clahe``, ``lee_clahe``.
    All outputs preserve exact spatial dimensions (H, W) so bounding-box
    coordinate systems remain identically aligned.
    """
    gray = to_grayscale_uint8(image)
    img_lee = lee_filter(gray, window_size=lee_window_size, noise_variance=lee_noise_variance)
    img_clahe = apply_clahe(gray, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid_size)
    img_lee_clahe = apply_clahe(img_lee, clip_limit=clahe_clip_limit, tile_grid_size=clahe_tile_grid_size)

    versions = {
        "original": gray,
        "lee": img_lee,
        "clahe": img_clahe,
        "lee_clahe": img_lee_clahe,
    }
    if as_bgr:
        return {k: cv2.cvtColor(v, cv2.COLOR_GRAY2BGR) for k, v in versions.items()}
    return versions


def save_enhanced_versions(
    image_path: str | Path,
    output_root: str | Path,
    **kwargs,
) -> Dict[str, Path]:
    """Read an image from disk and save its four enhanced versions."""
    src = Path(image_path)
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise IOError(f"Could not read image: {src}")
    versions = generate_enhanced_versions(img, as_bgr=True, **kwargs)
    saved: Dict[str, Path] = {}
    out_root = Path(output_root)
    for name, arr in versions.items():
        dest_dir = out_root / name
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"{src.stem}.png"
        cv2.imwrite(str(dest_path), arr)
        saved[name] = dest_path
    return saved
