"""
Custom SB3 callbacks for richer TensorBoard logging.

MetricsCallback logs per-step environment signals that SB3's default logging misses:
  - env/mutation_difficulty  : current curriculum fraction (0 → 1)
  - env/subgoal_idx          : which sub-goal the agent is currently on
  - env/task_id              : integer index of the active task
  - train/success_rate_ma50  : 50-episode moving average of is_success

Wire it into training with:
    from agents.callbacks.metrics_callback import MetricsCallback
    callback = MetricsCallback(cfg)
    model.learn(..., callback=callback)
"""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, Optional

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback


class MetricsCallback(BaseCallback):
    """Log curriculum state, per-step env info, and success-rate MA to TensorBoard."""

    def __init__(self, cfg: Dict[str, Any], verbose: int = 0):
        super().__init__(verbose)
        self._total_ts = cfg["ppo"]["total_timesteps"]
        self._curriculum_frac = cfg["mutations"].get("curriculum_fraction", 0.4)
        # Rolling window for success rate
        self._success_window: deque = deque(maxlen=50)

    def _on_step(self) -> bool:
        # locals["infos"] is a list with one entry per env in the VecEnv.
        for info in self.locals.get("infos", []):
            if "is_success" in info:
                self._success_window.append(float(info["is_success"]))
            if "subgoal_idx" in info:
                self.logger.record("env/subgoal_idx", info["subgoal_idx"])
            if "task_idx" in info:
                self.logger.record("env/task_id", info["task_idx"])

        # Curriculum difficulty: linearly ramps over the first curriculum_frac of training.
        t = self.num_timesteps
        ramp_end = self._total_ts * self._curriculum_frac
        difficulty = min(1.0, t / max(1, ramp_end))
        self.logger.record("env/mutation_difficulty", difficulty)

        if self._success_window:
            self.logger.record(
                "train/success_rate_ma50", float(np.mean(self._success_window))
            )
        return True
