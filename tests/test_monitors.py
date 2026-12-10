import numpy as np
import pytest

from aeb_pd.arbiter import arbitrate
from aeb_pd.odd_monitor import assess
from aeb_pd.types import AebLevel, OddState
from aeb_pd.watchdog import LatencyWatchdog


def _textured(seed=1):
    return np.random.default_rng(seed).uniform(0.2, 0.8, (120, 160)).astype(np.float32)


def test_odd_states():
    assert assess(_textured()).state is OddState.NOMINAL
    blocked = _textured()
    blocked[:, :80] = 0.0
    assert assess(blocked).state is OddState.UNAVAILABLE
    dark = (_textured() * 0.012 + 0.0195).astype(np.float32)
    a = assess(dark)
    assert a.state is OddState.DEGRADED and "low_light" in a.reasons
    rain = assess(_textured(), heavy_rain=True)
    assert rain.state is OddState.DEGRADED and rain.reasons == ("heavy_rain",)
    req = arbitrate(0.8, True, rain.state, plausible_for_full=True, is_ood=False)
    assert req.level is AebLevel.PARTIAL_BRAKE


def test_latency_watchdog():
    wd = LatencyWatchdog()
    nominal = {"capture": 12, "preprocess": 6, "inference": 40, "postprocess": 5, "tracking": 8, "decision": 4}
    assert wd.check(nominal) == [] and not wd.degrade
    slow = dict(nominal, inference=70)
    for _ in range(3):
        v = wd.check(slow)
    assert v == ["inference", "end_to_end"]
    assert wd.degrade
