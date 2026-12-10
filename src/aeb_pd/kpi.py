"""Detection KPI evaluation against release acceptance criteria."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ACCEPTANCE = {
    "recall_day": 0.99,
    "recall_night": 0.97,
    "recall_child_occluded": 0.95,
    "false_activations_per_1e6_km_max": 1.0,
    "latency_p99_ms_max": 100.0,
}


@dataclass(frozen=True)
class KpiResult:
    name: str
    value: float
    limit: float
    ok: bool


def load_results(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def _recall(scenarios: list[dict]) -> float:
    hits = sum(s["detected"] for s in scenarios)
    runs = sum(s["runs"] for s in scenarios)
    return hits / runs


def evaluate(results: dict) -> list[KpiResult]:
    sc = results["scenarios"]
    day = [s for s in sc if s["lighting"] == "day"]
    night = [s for s in sc if s["lighting"].startswith("night")]
    child = [s for s in sc if s["scenario_id"].startswith("CPNC")]
    out = [
        KpiResult("recall_day", _recall(day), ACCEPTANCE["recall_day"], _recall(day) >= ACCEPTANCE["recall_day"]),
        KpiResult("recall_night", _recall(night), ACCEPTANCE["recall_night"], _recall(night) >= ACCEPTANCE["recall_night"]),
        KpiResult(
            "recall_child_occluded", _recall(child), ACCEPTANCE["recall_child_occluded"],
            _recall(child) >= ACCEPTANCE["recall_child_occluded"],
        ),
    ]
    fa = results["shadow_mode"]["false_activations_per_1e6_km"]
    out.append(KpiResult("false_activations_per_1e6_km", fa, ACCEPTANCE["false_activations_per_1e6_km_max"],
                         fa <= ACCEPTANCE["false_activations_per_1e6_km_max"]))
    lat = results["latency_ms"]["p99"]
    out.append(KpiResult("latency_p99_ms", lat, ACCEPTANCE["latency_p99_ms_max"], lat <= ACCEPTANCE["latency_p99_ms_max"]))
    return out
