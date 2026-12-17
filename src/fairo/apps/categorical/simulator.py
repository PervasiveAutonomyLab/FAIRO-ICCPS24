"""Offline categorical shared-action simulator (FAIRO Type III).

The ICCPS experiments used subject-specific Markov transition tables embedded
in Colab-exported scripts. Those originals are preserved under
``archive/legacy/categorical/``. This module provides a clean, runnable
simulator with synthetic transitions so the package is usable without MATLAB.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import numpy as np

from fairo.core.dqn import Agent
from fairo.core.state import RunContext
from fairo.core.utility import action_set_selection, weight_normalize
from fairo.apps.categorical.human import HumanSociety

logger = logging.getLogger(__name__)

# Example categorical actions (e.g., instructional modes / content choices)
ACTIONS = ["lecture", "discussion", "quiz", "project"]


def _synthetic_preferences(n_humans: int, n_actions: int, rng: np.random.Generator):
    """Sample preferred action indices and risk vectors."""
    prefs = rng.integers(0, n_actions, size=n_humans)
    # Risk of applying action j on human i
    risk = rng.random((n_humans, n_actions))
    return prefs, risk


def run_categorical_simulation(ctx: RunContext, steps: int = 2000, seed: int = 0) -> Path:
    rng = np.random.default_rng(seed)
    society = HumanSociety(n=ctx.n_agents)
    n_actions = len(ACTIONS)
    agents = None
    if ctx.method == "options":
        agents = [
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
    elif ctx.method == "single_dqn":
        agents = [
            Agent(
                gamma=0.99,
                epsilon=1.0,
                batch_size=64,
                n_actions=7,
                eps_end=0.01,
                input_dims=[4],
                lr=0.001,
            )
        ]

    out = Path(ctx.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for t in range(steps):
        prefs, risk = _synthetic_preferences(ctx.n_agents, n_actions, rng)

        if t < ctx.warmup_steps or ctx.method == "rr":
            action_idx = int(t % n_actions)
        elif ctx.method == "avg":
            # median preference index
            action_idx = int(np.median(prefs))
        elif ctx.method == "options":
            si = society.satisfaction_index()
            option = int(np.argmin(si))
            ctx.option = option
            agent = agents[option]
            obs = np.asarray([*si, float(option)], dtype=np.float32)
            # pad/truncate to 4
            if obs.shape[0] < 4:
                obs = np.pad(obs, (0, 4 - obs.shape[0]))
            else:
                obs = obs[:4]
            a = agent.choose_action(obs)
            delta = action_set_selection(option)[a]
            weights = np.asarray(ctx.weights, dtype=float) + np.asarray(delta)
            ctx.weights = weight_normalize(weights)
            # Weighted categorical choice: argmax_j sum_i w_i * effect
            scores = risk.T @ np.asarray(ctx.weights)
            # Prefer lower risk → choose argmin
            action_idx = int(np.argmin(scores))
            reward = -float(np.sum(society.afv()))
            agent.store_transition(obs, a, reward, obs, False)
            agent.learn()
        else:  # single_dqn
            agent = agents[0]
            si = society.satisfaction_index()
            obs = np.asarray([*si, 0.0], dtype=np.float32)[:4]
            if obs.shape[0] < 4:
                obs = np.pad(obs, (0, 4 - obs.shape[0]))
            a = agent.choose_action(obs)
            delta = action_set_selection(3)[a]
            weights = np.asarray(ctx.weights, dtype=float) + np.asarray(delta)
            ctx.weights = weight_normalize(weights)
            scores = risk.T @ np.asarray(ctx.weights)
            action_idx = int(np.argmin(scores))
            reward = -float(np.sum(society.afv()))
            agent.store_transition(obs, a, reward, obs, False)
            agent.learn()

        # Feedback: positive if chosen action matches preference
        for i, human in enumerate(society.humans):
            fb = 1.0 if prefs[i] == action_idx else -1.0
            human.update_status(risk=float(risk[i, action_idx]), feedback=fb)
            human.update_counter()

        afv = society.afv()
        ctx.metrics.append("act", action_idx)
        ctx.metrics.append("afv1", afv[0])
        ctx.metrics.append("afv2", afv[1])
        ctx.metrics.append("afv3", afv[2])
        for i, h in enumerate(society.humans, start=1):
            ctx.metrics.append(f"fb{i}", h.fb)

        if t % 200 == 0:
            logger.info("t=%d action=%s afv=%s", t, ACTIONS[action_idx], afv)

    ctx.metrics.save(out)
    logger.info("Saved categorical metrics to %s", out.resolve())
    return out
