"""Shared data types for the perception and decision pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


@dataclass(frozen=True)
class BBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0


@dataclass(frozen=True)
class Detection:
    box: BBox
    score: float
    label: str = "pedestrian"
    logits: tuple[float, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class RadarTarget:
    distance_m: float
    lateral_m: float
    range_rate_mps: float


class OddState(str, Enum):
    NOMINAL = "NOMINAL"
    DEGRADED = "DEGRADED"
    UNAVAILABLE = "UNAVAILABLE"


class AebLevel(str, Enum):
    NONE = "NONE"
    WARNING = "WARNING"
    PARTIAL_BRAKE = "PARTIAL_BRAKE"
    FULL_BRAKE = "FULL_BRAKE"
