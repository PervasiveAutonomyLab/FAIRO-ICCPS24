"""FAIRO Options-RL method (hierarchical option selection + per-option DQN)."""

from __future__ import annotations

from typing import List

import numpy as np

from fairo.bridge.tcp_server import HouseObservation
from fairo.core.dqn import Agent
from fairo.core.utility import action_set_selection, weight_normalize
from fairo.methods.base import Method, register


@register
class OptionsMethod(Method):
    """Paper method: select the least-fair option, then adjust its weight via DQN."""

    name = "options"

    def __init__(self, ctx, society):
        super().__init__(ctx, society)
        self.agents: List[Agent] = [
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
        self.eta = 1.0  # fairness vs performance tradeoff (FinP variants change this)

    def _update_option(self) -> None:
        self.ctx.option_counter += 1
        if self.ctx.option_counter >= 2:
            self.ctx.option_flag = True
            self.ctx.option_counter = 0
        if self.ctx.option_flag:
            si = [float(r.counter[1] / np.sum(r.counter)) for r in self.society.rooms]
            self.ctx.option = int(np.argmin(si))
            self.ctx.option_flag = False

    def decide(self, obs: HouseObservation):
        self._update_option()
        option = self.ctx.option
        agent = self.agents[option]
        observation = self.society.directional_obs(option)

        action = agent.choose_action(observation)
        action_set = action_set_selection(option)
        delta_w = action_set[action]

        weights = np.asarray(self.ctx.weights, dtype=float) + np.asarray(delta_w, dtype=float)
        self.ctx.weights = weight_normalize(weights)

        # Shared numerical global action: weighted sum of preferences
        sp = float(np.inner(self.ctx.weights, obs.tdes))
        self.ctx.setpoint = round(sp)

        # Reward: improve AFV of selected option (lower is fairer historically;
        # legacy env used shaped rewards — here use negative AFV of option).
        afv = self.society.afv(float(np.mean(obs.tin)))
        reward = -float(afv[option])
        next_obs = self.society.directional_obs(option)
        agent.store_transition(observation, action, reward, next_obs, False)
        agent.learn()

        self.ctx.metrics.append("option", option + 1)
        self.ctx.metrics.append("epsilon", agent.epsilon)
        self.ctx.episode += 1
        return self.ctx.setpoint
