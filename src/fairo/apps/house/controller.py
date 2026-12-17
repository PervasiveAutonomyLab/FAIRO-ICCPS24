"""House HITL controller: warmup + method strategy + logging."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fairo.bridge.tcp_server import Controller, HouseObservation
from fairo.core.state import RunContext
from fairo.methods import get_method
from fairo.apps.house.room import RoomSociety

logger = logging.getLogger(__name__)


class HouseController(Controller):
    def __init__(self, ctx: RunContext):
        self.ctx = ctx
        self.society = RoomSociety(n=ctx.n_agents)
        method_cls = get_method(ctx.method)
        self.method = method_cls(ctx, self.society)

    def on_observation(self, obs: HouseObservation) -> Optional[str]:
        self.society.update_preferences(obs.activity, obs.tdes)
        self.ctx.preferences = list(obs.tdes)

        # Hold previous setpoint until indoor temp is close
        if abs(obs.tin[0] - float(self.ctx.setpoint)) > 1:
            return str(self.ctx.setpoint)

        # Identical preferences → apply shared preference directly
        if obs.tdes[0] == obs.tdes[1] == obs.tdes[2]:
            self.ctx.setpoint = obs.tdes[0]
            self._log_step(obs, heterogeneous=False)
            return str(self.ctx.setpoint)

        # Warmup: round-robin exploration of preferences
        if obs.counter <= self.ctx.warmup_steps:
            td = list(obs.tdes)
            self.ctx.setpoint = td[self.ctx.rr_index % 3]
            self.ctx.rr_index += 1
            self.society.afv(float(self.ctx.setpoint))
            self._log_step(obs, heterogeneous=True)
            return str(self.ctx.setpoint)

        # Active method
        sp = self.method.decide(obs)
        self.ctx.setpoint = sp
        self._log_step(obs, heterogeneous=True)

        if obs.counter >= self.ctx.save_at_step:
            self._save()
        return str(self.ctx.setpoint)

    def _log_step(self, obs: HouseObservation, heterogeneous: bool) -> None:
        m = self.ctx.metrics
        m.append("counter", obs.counter)
        m.append("act", self.ctx.setpoint)
        m.append("rt1", obs.tdes[0])
        m.append("rt2", obs.tdes[1])
        m.append("rt3", obs.tdes[2])
        m.append("pmv1", obs.pmv[0])
        m.append("pmv2", obs.pmv[1])
        m.append("pmv3", obs.pmv[2])
        m.append("hetertd", 1 if heterogeneous else 0)
        afv = self.society.afv(float(np_mean(obs.tin)))
        m.append("afv1", afv[0])
        m.append("afv2", afv[1])
        m.append("afv3", afv[2])
        logger.info(
            "step=%s method=%s setpoint=%s tdes=%s afv=%s",
            obs.counter,
            self.ctx.method,
            self.ctx.setpoint,
            obs.tdes,
            afv,
        )

    def _save(self) -> None:
        out = Path(self.ctx.output_dir)
        self.ctx.metrics.save(out)
        logger.info("Saved metrics to %s", out.resolve())


def np_mean(values):
    return sum(values) / max(len(values), 1)
