"""Shared water-resource tank model (FAIRO Type II)."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from fairo.core.utility import average_fairness_vector, get_fairness_vector


class Tank:
    def __init__(self, threshold: float = 10.0):
        self.threshold = threshold
        self.supply = 0.0
        self.demand = 0.0
        self.reserve = 0.0
        self.counter = np.ones((2,), dtype=float)

    def update_status(self, demand: float, supply: float, reserve: float) -> None:
        self.demand = float(demand)
        self.supply = float(supply)
        self.reserve = float(reserve)

    def update_counter(self, supply: float) -> None:
        self.supply = float(supply)
        demand = self.demand if self.demand != 0 else 1.0
        if (self.supply + self.reserve) / demand >= 0.8:
            self.counter[1] += 0.01
        else:
            self.counter[0] += 0.01
        norm = np.sqrt(np.sum(self.counter ** 2))
        if norm > 0:
            self.counter = self.counter / norm


class TankSociety:
    def __init__(self, n: int = 3):
        self.tanks: List[Tank] = [Tank() for _ in range(n)]

    @property
    def counters(self) -> List[np.ndarray]:
        return [t.counter.copy() for t in self.tanks]

    def update_status(self, demands, supplies, reserves) -> None:
        for tank, d, s, r in zip(self.tanks, demands, supplies, reserves):
            tank.update_status(d, s, r)

    def update_all(self, supplies: Sequence[float]) -> None:
        for tank, s in zip(self.tanks, supplies):
            tank.update_counter(s)

    def afv(self, supplies: Sequence[float]) -> List[float]:
        self.update_all(supplies)
        return average_fairness_vector(get_fairness_vector(self.counters))

    def satisfaction_index(self) -> List[float]:
        return [float(t.counter[1] / np.sum(t.counter)) for t in self.tanks]

    def directional_obs(self, option: int) -> np.ndarray:
        si = self.satisfaction_index()
        flag = 1.0 if si[min(option, 2)] == max(si) else 0.0
        return np.asarray([si[0], si[1], si[2], flag], dtype=np.float32)
