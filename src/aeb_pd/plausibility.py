"""Radar/camera plausibility gate for full braking."""
from __future__ import annotations

from .types import RadarTarget

MAX_DISTANCE_DELTA_M = 1.5
MAX_LATERAL_DELTA_M = 0.75
CAMERA_ONLY_MIN_SCORE = 0.90
CAMERA_ONLY_MIN_TRACK_AGE = 5


def radar_confirms(distance_m: float, lateral_m: float, radar: list[RadarTarget]) -> bool:
    return any(
        abs(r.distance_m - distance_m) <= MAX_DISTANCE_DELTA_M
        and abs(r.lateral_m - lateral_m) <= MAX_LATERAL_DELTA_M
        for r in radar
    )


def full_brake_plausible(
    distance_m: float,
    lateral_m: float,
    score: float,
    track_age: int,
    radar: list[RadarTarget],
) -> bool:
    """Full braking needs radar confirmation, or a high-confidence, mature
    camera-only track (pedestrians have low radar cross-section)."""
    if radar_confirms(distance_m, lateral_m, radar):
        return True
    return score >= CAMERA_ONLY_MIN_SCORE and track_age >= CAMERA_ONLY_MIN_TRACK_AGE
