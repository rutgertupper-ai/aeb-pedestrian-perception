import math

import pytest

from aeb_pd.arbiter import FULL_DECEL_MPS2, PARTIAL_DECEL_MPS2, arbitrate
from aeb_pd.plausibility import full_brake_plausible
from aeb_pd.ttc import is_in_path, time_to_collision
from aeb_pd.types import AebLevel, OddState, RadarTarget


def test_ttc_and_in_path():
    ttc = time_to_collision(20.0, -10.0)
    assert ttc == pytest.approx(2.0)
    assert is_in_path(3.0, -1.5, ttc)
    assert not is_in_path(3.0, +1.5, ttc)
    assert math.isinf(time_to_collision(20.0, 2.0))


@pytest.mark.parametrize(
    "ttc, level, decel",
    [(3.0, AebLevel.NONE, 0.0), (2.0, AebLevel.WARNING, 0.0),
     (1.2, AebLevel.PARTIAL_BRAKE, PARTIAL_DECEL_MPS2), (0.8, AebLevel.FULL_BRAKE, FULL_DECEL_MPS2)],
)
def test_brake_cascade(ttc, level, decel):
    req = arbitrate(ttc, True, OddState.NOMINAL, plausible_for_full=True, is_ood=False)
    assert (req.level, req.decel_mps2) == (level, decel)


def test_full_brake_requires_plausibility():
    radar = [RadarTarget(12.3, 0.4, -9.0)]
    assert not full_brake_plausible(12.0, 0.2, score=0.85, track_age=10, radar=[])
    assert full_brake_plausible(12.0, 0.2, score=0.85, track_age=10, radar=radar)
    assert full_brake_plausible(12.0, 0.2, score=0.95, track_age=6, radar=[])
    req = arbitrate(0.8, True, OddState.NOMINAL, plausible_for_full=False, is_ood=False)
    assert req.level is AebLevel.PARTIAL_BRAKE and req.reason == "full_brake_inhibited"
