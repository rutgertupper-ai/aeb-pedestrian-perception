"""Time-to-collision and in-path assessment."""
from __future__ import annotations

import math

EGO_HALF_WIDTH_M = 0.95
LATERAL_SAFETY_MARGIN_M = 0.5


def time_to_collision(distance_m: float, range_rate_mps: float) -> float:
    """TTC in seconds; range_rate < 0 means closing. Returns inf if not closing."""
    if distance_m <= 0:
        return 0.0
    closing = -range_rate_mps
    if closing <= 1e-3:
        return math.inf
    return distance_m / closing


def predicted_lateral_at_impact(lateral_m: float, lateral_rate_mps: float, ttc_s: float) -> float:
    if math.isinf(ttc_s):
        return lateral_m
    return lateral_m + lateral_rate_mps * ttc_s


def is_in_path(lateral_m: float, lateral_rate_mps: float, ttc_s: float) -> bool:
    """A crossing pedestrian is in path if predicted lateral offset at impact
    falls within the ego corridor plus margin."""
    y = predicted_lateral_at_impact(lateral_m, lateral_rate_mps, ttc_s)
    return abs(y) <= EGO_HALF_WIDTH_M + LATERAL_SAFETY_MARGIN_M
