"""Operational design domain (ODD) and sensor-health monitor."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import OddState

MIN_SHARPNESS = 2.0e-4
MIN_MEAN_LUMA = 0.03
MAX_BLOCKED_FRACTION_DEGRADED = 0.15
MAX_BLOCKED_FRACTION_UNAVAILABLE = 0.40


@dataclass(frozen=True)
class OddAssessment:
    state: OddState
    reasons: tuple[str, ...]


def laplacian_variance(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def blocked_fraction(gray: np.ndarray, dark: float = 0.02, sat: float = 0.98) -> float:
    g = gray.astype(np.float32)
    return float(((g <= dark) | (g >= sat)).mean())


def assess(gray: np.ndarray, heavy_rain: bool = False, fog: bool = False) -> OddAssessment:
    """Classify a normalised grayscale frame (float, 0-1) against ODD limits."""
    bf = blocked_fraction(gray)
    if bf > MAX_BLOCKED_FRACTION_UNAVAILABLE:
        return OddAssessment(OddState.UNAVAILABLE, ("lens_blocked",))
    checks = {
        "partial_blockage": bf > MAX_BLOCKED_FRACTION_DEGRADED,
        "low_light": float(gray.mean()) < MIN_MEAN_LUMA,
        "blur": laplacian_variance(gray) < MIN_SHARPNESS,
        "heavy_rain": heavy_rain,
        "fog": fog,
    }
    reasons = tuple(name for name, hit in checks.items() if hit)
    return OddAssessment(OddState.DEGRADED if reasons else OddState.NOMINAL, reasons)
