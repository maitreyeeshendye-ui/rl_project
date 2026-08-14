"""
Environment factory + action wrappers so all algorithms can train on DomSimEnv.

* PPO / A2C / RecurrentPPO — native MultiDiscrete([top_k, n_interactions]) action space.
* DQN — discrete-only: MultiDiscreteToDiscrete flattens into Discrete(top_k * n_interactions).
* SAC — continuous: MultiDiscreteToContinuous exposes Box([-1,1]^2) and maps via nearest-bin.

All algorithms share FlattenObservation (Dict -> Box) for MlpPolicy / MlpLstmPolicy.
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


class MultiDiscreteToContinuous(gym.ActionWrapper):
    """Map Box([-1,1]^2) -> MultiDiscrete([top_k, n_interactions]) for SAC.

    Each continuous dimension is linearly mapped to [0, n-1] and rounded to the nearest
    integer bin. This gives SAC a differentiable action space while preserving the same
    discrete semantics used by the other algorithms.
    """

    def __init__(self, env):
        super().__init__(env)
        assert isinstance(env.action_space, spaces.MultiDiscrete)
        self.nvec = np.asarray(env.action_space.nvec, dtype=np.float32)
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(len(self.nvec),), dtype=np.float32
        )

    def action(self, action: np.ndarray) -> np.ndarray:
        # Map [-1, 1] -> [0, n-1] for each sub-action, then round to nearest int.
        clipped = np.clip(action, -1.0, 1.0)
        bins = ((clipped + 1.0) / 2.0 * (self.nvec - 1)).round().astype(np.int64)
        return np.clip(bins, 0, (self.nvec - 1).astype(np.int64))


def make_nav_env(
    cfg,
    curriculum: bool,
    seed: int,
    discrete: bool = False,
    continuous: bool = False,
):
    """Build the navigation env, optionally wrapped for DQN (discrete) or SAC (continuous)."""
    schedule = MutationSchedule(
        operator_rates=cfg["mutations"]["operators"],
        curriculum_fraction=cfg["mutations"]["curriculum_fraction"] if curriculum else 0.0,
        total_timesteps=cfg["ppo"]["total_timesteps"],
    )
    env = DomSimEnv(
        task_names=cfg["env"].get("task_names", ["login", "add_todo"]),
        top_k=cfg["env"]["top_k"],
        embed_dim=cfg["env"]["embed_dim"],
        max_steps=cfg["env"]["max_steps"],
        mutation_schedule=schedule,
        use_sentence_transformers=cfg["env"]["use_sentence_transformers"],
        seed=seed,
        reward_cfg=cfg["env"].get("reward"),
    )
    if discrete:
        env = MultiDiscreteToDiscrete(env)
    elif continuous:
        env = MultiDiscreteToContinuous(env)
    env = FlattenObservation(env)
    return env
