from __future__ import annotations

from fairo.bridge.tcp_server import HouseObservation
from fairo.methods.base import Method, register


@register
class RoundRobinMethod(Method):
    name = "rr"

    def decide(self, obs: HouseObservation):
        td = list(obs.tdes)
        sp = td[self.ctx.rr_index % len(td)]
        self.ctx.rr_index += 1
        self.ctx.setpoint = sp
        return sp
