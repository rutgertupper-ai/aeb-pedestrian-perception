"""Training-data coverage checker (offline tool, ISO/PAS 8800 data requirements)."""
from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# Minimum share of frames (in the train split) per attribute value.
MIN_SHARE = {
    ("age_group", "child"): 0.10,
    ("age_group", "elderly"): 0.08,
    ("mobility_aid", "wheelchair"): 0.01,
    ("mobility_aid", "stroller"): 0.01,
    ("lighting", "night_unlit"): 0.08,
    ("lighting", "night_lit"): 0.10,
    ("weather", "rain"): 0.08,
    ("weather", "fog"): 0.02,
    ("weather", "snow"): 0.02,
    ("occlusion_pct", "50"): 0.08,
    ("occlusion_pct", "75"): 0.03,
}
MIN_REGION_SHARE = 0.03


@dataclass(frozen=True)
class CoverageFinding:
    attribute: str
    value: str
    share: float
    required: float

    @property
    def ok(self) -> bool:
        return self.share >= self.required


def load_manifest(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def check_coverage(rows: list[dict[str, str]], split: str = "train") -> list[CoverageFinding]:
    rows = [r for r in rows if r["split"] == split]
    n = len(rows)
    findings = []
    for (attr, value), req in MIN_SHARE.items():
        share = sum(1 for r in rows if r[attr] == value) / n
        findings.append(CoverageFinding(attr, value, share, req))
    for region, c in Counter(r["region"] for r in rows).items():
        findings.append(CoverageFinding("region", region, c / n, MIN_REGION_SHARE))
    return findings
