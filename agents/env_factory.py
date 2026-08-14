"""
Environment factory + action wrappers so PPO, A2C, and DQN can all train on the same
DomSimEnv.

* PPO / A2C accept the native MultiDiscrete([top_k, n_interactions]) action space.
* DQN is discrete-only, so `MultiDiscreteToDiscrete` flattens the two sub-actions into a
  single Discrete(top_k * n_interactions) and unflattens on step().

All algorithms share FlattenObservation (Dict -> Box) for the MlpPolicy.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.wrappers import FlattenObservation

from env.dom_sim import DomSimEnv
from env.mutations import MutationSchedule


class MultiDiscreteToDiscrete(gym.ActionWrapper):
    """Flatten a 2-dim MultiDiscrete into a single Discrete for value-based agents (DQN)."""

    def __init__(self, env):
        super().__init__(env)
        assert isinstance(env.action_space, spaces.MultiDiscrete)
        self.nvec = np.asarray(env.action_space.nvec)
        assert len(self.nvec) == 2, "wrapper assumes [top_k, n_interactions]"
        self.action_space = spaces.Discrete(int(np.prod(self.nvec)))

    def action(self, action):
        a = int(action)
        n1 = int(self.nvec[1])
        return np.array([a // n1, a % n1], dtype=np.int64)


def make_nav_env(cfg, curriculum: bool, seed: int, discrete: bool = False):
    """Build the navigation env, optionally with a Discrete action space for DQN."""
    schedule = MutationSchedule(
        operator_rates=cfg["mutations"]["operators"],
        curriculum_fraction=cfg["mutations"]["curriculum_fraction"] if curriculum else 0.0,
        total_timesteps=cfg["ppo"]["total_timesteps"],
    )
    env = DomSimEnv(
        top_k=cfg["env"]["top_k"],
        embed_dim=cfg["env"]["embed_dim"],
        max_steps=cfg["env"]["max_steps"],
        mutation_schedule=schedule,
        use_sentence_transformers=cfg["env"]["use_sentence_transformers"],
        seed=seed,
    )
    if discrete:
        env = MultiDiscreteToDiscrete(env)
    env = FlattenObservation(env)
    return env
