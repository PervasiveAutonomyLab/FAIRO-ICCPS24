"""Human agents for categorical shared-action application (smart education)."""

from __future__ import annotations

from typing import List

import numpy as np

from fairo.core.utility import average_fairness_vector, get_fairness_vector


class Human:
    def __init__(self, threshold: float = 10.0):
        self.threshold = threshold
        self.risk = 0.0
        self.fb = 0.0
        self.counter = np.ones((2,), dtype=float)

    def update_status(self, risk: float, feedback: float) -> None:
        self.risk = float(risk)
        self.fb = float(feedback)

    def update_counter(self) -> None:
        if self.fb >= 0:
            self.counter[1] += 0.01
        else:
            self.counter[0] += 0.01
        norm = np.sqrt(np.sum(self.counter ** 2))
        if norm > 0:
            self.counter = self.counter / norm


class HumanSociety:
    def __init__(self, n: int = 3):
        self.humans: List[Human] = [Human() for _ in range(n)]

    @property
    def counters(self):
        return [h.counter.copy() for h in self.humans]

    def afv(self) -> List[float]:
        return average_fairness_vector(get_fairness_vector(self.counters))

    def satisfaction_index(self) -> List[float]:
        return [float(h.counter[1] / np.sum(h.counter)) for h in self.humans]
