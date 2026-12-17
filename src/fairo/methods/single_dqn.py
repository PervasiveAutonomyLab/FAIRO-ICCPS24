from __future__ import annotations

import numpy as np

from fairo.bridge.tcp_server import HouseObservation
from fairo.core.dqn import Agent
from fairo.core.utility import action_set_selection, weight_normalize
from fairo.methods.base import Method, register


@register
class SingleDQNMethod(Method):
    """Baseline: one DQN over all weight adjustments (option index 3)."""

    name = "single_dqn"

    def __init__(self, ctx, society):
        super().__init__(ctx, society)
        self.agent = Agent(
            gamma=0.99,
            epsilon=1.0,
            batch_size=64,
            n_actions=7,
            eps_end=0.01,
            input_dims=[4],
            lr=0.001,
        )
        self.ctx.option = 3

    def decide(self, obs: HouseObservation):
        observation = self.society.directional_obs(3)
        action = self.agent.choose_action(observation)
        delta_w = action_set_selection(3)[action]
        weights = np.asarray(self.ctx.weights, dtype=float) + np.asarray(delta_w, dtype=float)
        self.ctx.weights = weight_normalize(weights)
        sp = float(np.inner(self.ctx.weights, obs.tdes))
        self.ctx.setpoint = round(sp)

        afv = self.society.afv(float(np.mean(obs.tin)))
        reward = -float(np.sum(afv))
        next_obs = self.society.directional_obs(3)
        self.agent.store_transition(observation, action, reward, next_obs, False)
        self.agent.learn()
        return self.ctx.setpoint
