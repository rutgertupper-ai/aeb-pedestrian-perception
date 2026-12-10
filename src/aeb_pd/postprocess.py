"""Detection post-processing: NMS, confidence gating, range estimate."""
from __future__ import annotations

from .types import BBox, Detection

DEFAULT_SCORE_THRESHOLD = 0.35
DEFAULT_NMS_IOU = 0.5
ADULT_HEIGHT_M = 1.70
CHILD_HEIGHT_M = 1.10


def iou(a: BBox, b: BBox) -> float:
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def filter_by_score(dets: list[Detection], threshold: float = DEFAULT_SCORE_THRESHOLD) -> list[Detection]:
    return [d for d in dets if d.score >= threshold]


def nms(dets: list[Detection], iou_threshold: float = DEFAULT_NMS_IOU) -> list[Detection]:
    """Greedy non-maximum suppression, highest score first."""
    remaining = sorted(dets, key=lambda d: d.score, reverse=True)
    kept: list[Detection] = []
    while remaining:
        best = remaining.pop(0)
        kept.append(best)
        remaining = [d for d in remaining if iou(best.box, d.box) < iou_threshold]
    return kept


def estimate_distance_m(box: BBox, focal_px: float, assumed_height_m: float = ADULT_HEIGHT_M) -> float:
    """Pinhole range estimate from bounding box height.

    Using the adult prior for a child over-estimates range, so the conservative
    choice for braking is the *child* prior; the caller selects the prior.
    """
    if box.height <= 0:
        return float("inf")
    return focal_px * assumed_height_m / box.height
