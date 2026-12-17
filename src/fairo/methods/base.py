"""Strategy interface for FAIRO decision methods."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Type

from fairo.bridge.tcp_server import HouseObservation
from fairo.core.state import RunContext


class Method(ABC):
    name: str = "base"

    def __init__(self, ctx: RunContext, society: Any):
        self.ctx = ctx
        self.society = society

    @abstractmethod
    def decide(self, obs: HouseObservation) -> Any:
        """Return a setpoint given the latest observation."""


METHOD_REGISTRY: Dict[str, Type[Method]] = {}


def register(cls: Type[Method]) -> Type[Method]:
    METHOD_REGISTRY[cls.name] = cls
    return cls


def get_method(name: str) -> Type[Method]:
    if name not in METHOD_REGISTRY:
        raise KeyError(f"Unknown method '{name}'. Available: {sorted(METHOD_REGISTRY)}")
    return METHOD_REGISTRY[name]
