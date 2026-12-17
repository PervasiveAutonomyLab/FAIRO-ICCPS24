"""Water distribution controller.

Simulink water models historically reuse the same TCP port (8081). Message
layouts can differ by model; this controller accepts either:
  - house-style 13-field messages (fallback / shared harness), or
  - space-separated demand/supply style payloads when longer.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

from fairo.bridge.tcp_server import Controller, HouseObservation
from fairo.core.state import RunContext
from fairo.core.utility import action_set_selection, weight_normalize
from fairo.core.dqn import Agent
from fairo.apps.water.tank import TankSociety

logger = logging.getLogger(__name__)


class WaterController(Controller):
    def __init__(self, ctx: RunContext):
        self.ctx = ctx
        self.society = TankSociety(n=ctx.n_agents)
        self.ctx.setpoint = [0.0, 0.0, 0.0]
        self.agents = None
        if ctx.method == "options":
            self.agents = [
                Agent(
                    gamma=0.99,
                    epsilon=1.0,
                    batch_size=64,
                    n_actions=3,
                    eps_end=0.01,
                    input_dims=[4],
                    lr=0.001,
                )
                for _ in range(3)
            ]

    def on_observation(self, obs: HouseObservation) -> Optional[str]:
        # Interpret tdes as demand preferences when using house-format bridge.
        demands = list(obs.tdes)
        resource = float(np.sum(demands) * 1.5 / max(len(demands), 1))  # paper: ~1.5 * max
        resource = float(max(demands) * 1.5)

        if obs.counter <= self.ctx.warmup_steps or self.ctx.method == "rr":
            idx = self.ctx.rr_index % 3
            self.ctx.rr_index += 1
            shares = [0.0, 0.0, 0.0]
            shares[idx] = resource
            self.ctx.setpoint = shares
        elif self.ctx.method == "avg":
            shares = [resource / 3.0] * 3
            self.ctx.setpoint = shares
        else:
            # Options RL over allocation weights
            self.ctx.option_counter += 1
            if self.ctx.option_counter >= 2:
                si = self.society.satisfaction_index()
                self.ctx.option = int(np.argmin(si)) if si else 0
                self.ctx.option_counter = 0
            option = self.ctx.option
            agent = self.agents[option]
            observation = self.society.directional_obs(option)
            action = agent.choose_action(observation)
            delta = action_set_selection(option)[action]
            weights = np.asarray(self.ctx.weights, dtype=float) + np.asarray(delta)
            self.ctx.weights = weight_normalize(weights)
            shares = [w * resource for w in self.ctx.weights]
            self.ctx.setpoint = shares
            reward = -float(np.sum(self.society.afv(shares)))
            agent.store_transition(
                observation, action, reward, self.society.directional_obs(option), False
            )
            agent.learn()

        supplies = list(self.ctx.setpoint)
        self.society.update_status(demands, supplies, [0.0, 0.0, 0.0])
        self.society.update_all(supplies)
        self._log(obs, demands, supplies)

        if obs.counter >= self.ctx.save_at_step:
            self.ctx.metrics.save(Path(self.ctx.output_dir))
            logger.info("Saved water metrics to %s", self.ctx.output_dir)

        # Reply as comma/space separated shares for Simulink models that expect a vector
        return " ".join(str(float(x)) for x in supplies)

    def _log(self, obs, demands: List[float], supplies: List[float]) -> None:
        m = self.ctx.metrics
        m.append("counter", obs.counter)
        for i, (d, s) in enumerate(zip(demands, supplies), start=1):
            m.append(f"demand{i}", d)
            m.append(f"supply{i}", s)
        afv = self.society.afv(supplies)
        m.append("afv1", afv[0])
        m.append("afv2", afv[1])
        m.append("afv3", afv[2])
