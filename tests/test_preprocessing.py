import numpy as np
import pytest

from aeb_pd.preprocessing import MAX_GAIN, MIN_GAIN, normalize_exposure, undistort_points


def test_exposure_gain_is_bounded():
    rng = np.random.default_rng(0)
    dark = rng.uniform(0.0, 0.04, (64, 64)).astype(np.float32)
    bright = rng.uniform(0.8, 1.0, (64, 64)).astype(np.float32)
    for img in (dark, bright):
        out = normalize_exposure(img)
        assert out.dtype == np.float32
        assert 0.0 <= out.min() and out.max() <= 1.0
        gain = out.mean() / img.mean()
        assert MIN_GAIN - 1e-3 <= gain <= MAX_GAIN + 1e-3
    assert not normalize_exposure(np.zeros((8, 8), dtype=np.uint8)).any()


def test_undistort_round_trip():
    fx = fy = 1400.0
    cx, cy, k1, k2 = 960.0, 540.0, -0.28, 0.09
    xs, ys = np.meshgrid(np.linspace(100, 1820, 9), np.linspace(80, 1000, 7))
    ideal = np.stack([xs.ravel(), ys.ravel()], axis=1)
    x, y = (ideal[:, 0] - cx) / fx, (ideal[:, 1] - cy) / fy
    r2 = x * x + y * y
    f = 1 + k1 * r2 + k2 * r2 * r2
    distorted = np.stack([x * f * fx + cx, y * f * fy + cy], axis=1)
    recovered = undistort_points(distorted, fx, fy, cx, cy, k1, k2, iterations=20)
    assert np.abs(recovered - ideal).max() < 0.05
