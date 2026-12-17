"""Fairness / AFV helpers shared across FAIRO applications."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
from numpy.linalg import norm


def cosine_similarity(counter_a: Sequence[float], counter_b: Sequence[float]) -> float:
    a = np.asarray(counter_a, dtype=float)
    b = np.asarray(counter_b, dtype=float)
    denom = norm(a) * norm(b)
    if denom == 0:
        return 0.0
    return float(np.inner(a, b) / denom)


def get_fairness_vector(room_counters: Sequence[Sequence[float]]) -> List[float]:
    """Per-agent fairness scores from pairwise cosine similarity of counters."""
    fairness_vector: List[float] = []
    n = len(room_counters)
    for i in range(n):
        fairness_value = 0.0
        for j in range(n):
            if i != j:
                fairness_value += cosine_similarity(room_counters[i], room_counters[j])
        fairness_vector.append(fairness_value)
    return fairness_vector


def average_fairness_vector(fairness_vector: Sequence[float]) -> List[float]:
    n = len(fairness_vector)
    if n <= 1:
        return list(fairness_vector)
    return [v / (n - 1) for v in fairness_vector]


def option_selection(afv: Sequence[float]) -> int:
    return int(np.argmin(afv))


def action_set_selection(option: int, delta: float = 1.0) -> List[List[float]]:
    """Weight-adjustment actions for option ``option`` (or all weights if option==3)."""
    if option == 0:
        return [[0, 0, 0], [delta, 0, 0], [-delta, 0, 0]]
    if option == 1:
        return [[0, 0, 0], [0, delta, 0], [0, -delta, 0]]
    if option == 2:
        return [[0, 0, 0], [0, 0, delta], [0, 0, -delta]]
    if option == 3:
        return [
            [0, 0, 0],
            [delta, 0, 0],
            [-delta, 0, 0],
            [0, delta, 0],
            [0, -delta, 0],
            [0, 0, delta],
            [0, 0, -delta],
        ]
    raise ValueError(f"Unknown option index: {option}")


def weight_normalize(weight: Sequence[float]) -> List[float]:
    w = np.asarray(weight, dtype=float).copy()
    if w.min() < 0:
        w = w - w.min()
    w = np.where(w == 0, 0.001, w)
    return (w / w.sum()).tolist()
