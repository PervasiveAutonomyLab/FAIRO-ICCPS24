from __future__ import annotations

import numpy as np

from fairo.bridge.tcp_server import HouseObservation
from fairo.methods.base import Method, register


@register
class AverageMethod(Method):
    name = "avg"

    def decide(self, obs: HouseObservation):
        sp = float(np.mean(obs.tdes))
        self.ctx.setpoint = sp
        return sp
