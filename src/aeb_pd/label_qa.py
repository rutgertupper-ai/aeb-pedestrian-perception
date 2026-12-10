"""Label quality audit (inter-annotator agreement)."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

MIN_MEAN_IOU = 0.85
MIN_AGREEMENT_RATE = 0.98
AGREEMENT_IOU = 0.5


@dataclass(frozen=True)
class LabelQaReport:
    n: int
    mean_iou: float
    agreement_rate: float

    @property
    def ok(self) -> bool:
        return self.mean_iou >= MIN_MEAN_IOU and self.agreement_rate >= MIN_AGREEMENT_RATE


def audit(path: str | Path) -> LabelQaReport:
    with open(path, newline="") as f:
        ious = [float(r["iou"]) for r in csv.DictReader(f)]
    n = len(ious)
    return LabelQaReport(n, sum(ious) / n, sum(1 for i in ious if i >= AGREEMENT_IOU) / n)
