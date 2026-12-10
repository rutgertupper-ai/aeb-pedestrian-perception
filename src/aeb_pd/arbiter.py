"""AEB request arbiter: warning -> partial brake -> full brake cascade."""
from __future__ import annotations

from dataclasses import dataclass

from .types import AebLevel, OddState

TTC_WARNING_S = 2.6
TTC_PARTIAL_S = 1.6
TTC_FULL_S = 0.9
PARTIAL_DECEL_MPS2 = 4.0
FULL_DECEL_MPS2 = 9.8


@dataclass(frozen=True)
class AebRequest:
    level: AebLevel
    decel_mps2: float
    reason: str
    driver_notification: bool = False


def arbitrate(
    ttc_s: float,
    in_path: bool,
    odd_state: OddState,
    plausible_for_full: bool,
    is_ood: bool,
    driver_override: bool = False,
) -> AebRequest:
    if odd_state is OddState.UNAVAILABLE:
        return AebRequest(AebLevel.NONE, 0.0, "camera_unavailable", driver_notification=True)
    if driver_override:
        return AebRequest(AebLevel.NONE, 0.0, "driver_override")
    if not in_path or ttc_s > TTC_WARNING_S:
        return AebRequest(AebLevel.NONE, 0.0, "no_threat")
    if ttc_s > TTC_PARTIAL_S:
        return AebRequest(AebLevel.WARNING, 0.0, "fcw")
    full_allowed = plausible_for_full and odd_state is OddState.NOMINAL and not is_ood
    if ttc_s <= TTC_FULL_S and full_allowed:
        return AebRequest(AebLevel.FULL_BRAKE, FULL_DECEL_MPS2, "full_brake")
    if ttc_s <= TTC_FULL_S:
        return AebRequest(AebLevel.PARTIAL_BRAKE, PARTIAL_DECEL_MPS2, "full_brake_inhibited")
    return AebRequest(AebLevel.PARTIAL_BRAKE, PARTIAL_DECEL_MPS2, "partial_brake")
