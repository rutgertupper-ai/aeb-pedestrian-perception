import pytest

from aeb_pd.postprocess import ADULT_HEIGHT_M, CHILD_HEIGHT_M, estimate_distance_m, filter_by_score, nms
from aeb_pd.types import BBox, Detection


def test_nms_suppresses_duplicates():
    dets = [
        Detection(BBox(100, 100, 150, 220), 0.92),
        Detection(BBox(104, 102, 152, 224), 0.81),
        Detection(BBox(600, 120, 640, 210), 0.66),
        Detection(BBox(900, 300, 910, 320), 0.10),
    ]
    kept = nms(filter_by_score(dets))
    assert [d.score for d in kept] == [0.92, 0.66]


def test_child_prior_is_conservative():
    box = BBox(500, 400, 540, 510)  # 110 px tall
    focal = 1400.0
    adult = estimate_distance_m(box, focal, ADULT_HEIGHT_M)
    child = estimate_distance_m(box, focal, CHILD_HEIGHT_M)
    assert child < adult
    assert child == pytest.approx(14.0, rel=1e-6)
