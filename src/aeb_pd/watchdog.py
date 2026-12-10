"""End-to-end latency budget supervision."""
from __future__ import annotations

from dataclasses import dataclass

STAGE_BUDGET_MS = {
    "capture": 15.0,
    "preprocess": 8.0,
    "inference": 45.0,
    "postprocess": 7.0,
    "tracking": 10.0,
    "decision": 5.0,
}
END_TO_END_BUDGET_MS = 100.0
CONSECUTIVE_VIOLATIONS_TO_DEGRADE = 3


@dataclass
class LatencyWatchdog:
    consecutive_violations: int = 0

    def check(self, stage_ms: dict[str, float]) -> list[str]:
        violations = [s for s, ms in stage_ms.items() if ms > STAGE_BUDGET_MS.get(s, float("inf"))]
        if sum(stage_ms.values()) > END_TO_END_BUDGET_MS:
            violations.append("end_to_end")
        self.consecutive_violations = self.consecutive_violations + 1 if "end_to_end" in violations else 0
        return violations

    @property
    def degrade(self) -> bool:
        return self.consecutive_violations >= CONSECUTIVE_VIOLATIONS_TO_DEGRADE
