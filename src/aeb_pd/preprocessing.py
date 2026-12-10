"""Image preprocessing: exposure normalisation and lens undistortion."""
from __future__ import annotations

import numpy as np

MIN_GAIN = 0.5
MAX_GAIN = 4.0


def normalize_exposure(image: np.ndarray, target_mean: float = 0.45) -> np.ndarray:
    """Scale an image to a target mean luminance with a bounded gain.

    Accepts uint8 (0-255) or float (0-1) images and returns float32 in [0, 1].
    The gain is clamped so that very dark frames are not amplified into noise.
    """
    img = image.astype(np.float32)
    if image.dtype == np.uint8:
        img /= 255.0
    mean = float(img.mean())
    if mean <= 1e-6:
        return np.zeros_like(img, dtype=np.float32)
    gain = float(np.clip(target_mean / mean, MIN_GAIN, MAX_GAIN))
    return np.clip(img * gain, 0.0, 1.0).astype(np.float32)


def undistort_points(
    points: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    k1: float,
    k2: float,
    iterations: int = 8,
) -> np.ndarray:
    """Remove radial distortion (Brown model, k1/k2) from pixel coordinates."""
    pts = np.asarray(points, dtype=np.float64)
    xd = (pts[:, 0] - cx) / fx
    yd = (pts[:, 1] - cy) / fy
    x, y = xd.copy(), yd.copy()
    for _ in range(iterations):
        r2 = x * x + y * y
        factor = 1.0 + k1 * r2 + k2 * r2 * r2
        x = xd / factor
        y = yd / factor
    return np.stack([x * fx + cx, y * fy + cy], axis=1)
