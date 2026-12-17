from .base import Method, METHOD_REGISTRY, get_method
from . import options as _options  # noqa: F401
from . import round_robin as _rr  # noqa: F401
from . import average as _avg  # noqa: F401
from . import single_dqn as _sdqn  # noqa: F401

__all__ = ["Method", "METHOD_REGISTRY", "get_method"]
