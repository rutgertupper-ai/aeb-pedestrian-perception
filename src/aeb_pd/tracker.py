"""Multi-object tracker (alpha-beta filter with greedy association)."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

GATE_DISTANCE_M = 2.0
GATE_LATERAL_M = 1.0
MAX_MISSES = 3


@dataclass
class Track:
    track_id: int
    distance_m: float
    lateral_m: float
    range_rate_mps: float = 0.0
    lateral_rate_mps: float = 0.0
    age: int = 1
    misses: int = 0
    history: list[tuple[float, float]] = field(default_factory=list)


class Tracker:
    def __init__(self, dt: float = 0.05, alpha: float = 0.6, beta: float = 0.3) -> None:
        self.dt, self.alpha, self.beta = dt, alpha, beta
        self.tracks: list[Track] = []
        self._ids = count(1)

    def _predict(self, t: Track) -> tuple[float, float]:
        return t.distance_m + t.range_rate_mps * self.dt, t.lateral_m + t.lateral_rate_mps * self.dt

    def update(self, measurements: list[tuple[float, float]]) -> list[Track]:
        """Update with (distance_m, lateral_m) measurements; returns live tracks."""
        unmatched = list(measurements)
        for t in self.tracks:
            pd, pl = self._predict(t)
            best, best_cost = None, None
            for m in unmatched:
                dd, dl = abs(m[0] - pd), abs(m[1] - pl)
                if dd <= GATE_DISTANCE_M and dl <= GATE_LATERAL_M:
                    cost = dd + dl
                    if best_cost is None or cost < best_cost:
                        best, best_cost = m, cost
            if best is None:
                t.misses += 1
                t.distance_m, t.lateral_m = pd, pl
                continue
            unmatched.remove(best)
            rd, rl = best[0] - pd, best[1] - pl
            t.distance_m = pd + self.alpha * rd
            t.lateral_m = pl + self.alpha * rl
            t.range_rate_mps += self.beta * rd / self.dt
            t.lateral_rate_mps += self.beta * rl / self.dt
            t.age += 1
            t.misses = 0
            t.history.append((t.distance_m, t.lateral_m))
        for m in unmatched:
            self.tracks.append(Track(next(self._ids), m[0], m[1], history=[m]))
        self.tracks = [t for t in self.tracks if t.misses <= MAX_MISSES]
        return self.tracks
