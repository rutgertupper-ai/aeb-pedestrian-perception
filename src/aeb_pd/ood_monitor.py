"""Out-of-distribution monitor using an energy score on logits."""
from __future__ import annotations

import numpy as np

DEFAULT_TEMPERATURE = 1.0
# Calibrated on the synthetic validation split (see models/model_manifest.json).
DEFAULT_ENERGY_THRESHOLD = -4.0


def energy_score(logits: np.ndarray | list[float], temperature: float = DEFAULT_TEMPERATURE) -> float:
    z = np.asarray(logits, dtype=np.float64) / temperature
    m = z.max()
    return float(-temperature * (m + np.log(np.exp(z - m).sum())))


def is_out_of_distribution(logits, threshold: float = DEFAULT_ENERGY_THRESHOLD) -> bool:
    """Higher energy means less familiar input."""
    return energy_score(logits) > threshold
