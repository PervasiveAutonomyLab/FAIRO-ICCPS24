"""Run-time experiment state (replaces module-level globals)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class MetricsLogger:
    """Collects time-series metrics and optionally saves NumPy arrays."""

    series: Dict[str, List[Any]] = field(default_factory=dict)

    def append(self, key: str, value: Any) -> None:
        self.series.setdefault(key, []).append(value)

    def get(self, key: str) -> List[Any]:
        return self.series.get(key, [])

    def save(self, output_dir: Path, keys: Optional[List[str]] = None) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        selected = keys or list(self.series.keys())
        for key in selected:
            if key in self.series and self.series[key]:
                np.save(output_dir / key, np.asarray(self.series[key], dtype=object))


@dataclass
class RunContext:
    """Shared mutable state for a simulation run."""

    method: str = "options"
    host: str = "localhost"
    port: int = 8081
    n_agents: int = 3
    warmup_steps: int = 1200
    save_at_step: int = 30000
    output_dir: Path = field(default_factory=lambda: Path("experiments/outputs"))

    # Control
    option: int = 0
    option_flag: bool = False
    option_counter: int = 0
    setpoint: Any = 75
    setpoint_ready: bool = True
    rr_index: int = 0
    episode: int = 0
    communication_errors: int = 0

    # Desired preferences (temps / demands / categories)
    preferences: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    weights: List[float] = field(default_factory=lambda: [1 / 3, 1 / 3, 1 / 3])

    metrics: MetricsLogger = field(default_factory=MetricsLogger)
    extras: Dict[str, Any] = field(default_factory=dict)

    def select_option_from_si(self, si: List[float]) -> int:
        return int(np.argmin(si))
