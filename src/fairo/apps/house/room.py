"""Thermal room / human preference model for the smart-home application."""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from fairo.core.utility import average_fairness_vector, cosine_similarity, get_fairness_vector


STATUS_TDES = {
    "sleeping": 80,
    "working": 75,
    "exercising": 70,
}


class Room:
    def __init__(self, status: str = "working", threshold: float = 2.5):
        self.status = status
        self.tdes = STATUS_TDES.get(status, 75)
        self.threshold = threshold
        self.tcurr: Optional[float] = None
        self.counter = np.ones((2,), dtype=float)

    def update_tdes(self, status, tdes: float) -> None:
        self.status = status
        self.tdes = float(tdes)

    def update_counter(self, tin: float, all_tdes: Sequence[float]) -> None:
        self.tcurr = float(tin)
        if abs(self.tdes - self.tcurr) <= self.threshold:
            self.counter[1] += 0.01
        else:
            self.counter[0] += 0.01
        norm = np.sqrt(np.sum(self.counter ** 2))
        if norm > 0:
            self.counter = self.counter / norm


class RoomSociety:
    """Collection of rooms with AFV / SI helpers."""

    def __init__(self, n: int = 3):
        self.rooms: List[Room] = [Room("working") for _ in range(n)]

    @property
    def tdes(self) -> List[float]:
        return [r.tdes for r in self.rooms]

    @property
    def counters(self) -> List[np.ndarray]:
        return [r.counter.copy() for r in self.rooms]

    def update_preferences(self, activities, tdes_list: Sequence[float]) -> None:
        for room, ha, td in zip(self.rooms, activities, tdes_list):
            room.update_tdes(ha, td)

    def update_all(self, tin: float) -> None:
        all_tdes = self.tdes
        for room in self.rooms:
            room.update_counter(tin, all_tdes)

    def satisfaction_index(self, tin: float = 60.0) -> List[float]:
        self.update_all(tin)
        return [float(r.counter[1] / np.sum(r.counter)) for r in self.rooms]

    def afv(self, tin: float = 60.0) -> List[float]:
        self.update_all(tin)
        return average_fairness_vector(get_fairness_vector(self.counters))

    def pairwise_cos_excluding(self, option: int) -> List[float]:
        if option == 3:
            return [0.0, 0.0]
        cos_list = []
        counters = self.counters
        for j, c in enumerate(counters):
            if j != option:
                cos_list.append(cosine_similarity(counters[option], c))
        return cos_list

    def directional_obs(self, option: int) -> np.ndarray:
        """Observation used by option DQNs: 2-cos + directional flag + pad."""
        cos2 = self.pairwise_cos_excluding(option if option < 3 else 0)
        si = [float(r.counter[1] / np.sum(r.counter)) for r in self.rooms]
        flag = 1.0 if si[min(option, 2)] == max(si) else 0.0
        # Match legacy input_dims=[4]
        while len(cos2) < 2:
            cos2.append(0.0)
        return np.asarray([cos2[0], cos2[1], flag, float(option)], dtype=np.float32)

    def all_pairwise_cos(self) -> List[float]:
        counters = self.counters
        return [
            cosine_similarity(counters[0], counters[1]),
            cosine_similarity(counters[0], counters[2]),
            cosine_similarity(counters[1], counters[2]),
        ]
