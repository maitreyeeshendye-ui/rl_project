"""
Metrics matching the SLR's evaluation set:
task success rate, recovery success rate, recovery time, retries, average reward,
plus learning convergence helpers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class EpisodeRecord:
    success: bool
    mutated: bool                 # was the page mutated this episode
    recovered: bool               # succeeded despite mutation
    steps: int
    retries: int                  # wrong/exception actions before success
    reward: float
    wall_time_s: float
    # Optional per-step healing decision trace (populated by playwright_eval in debug mode).
    heal_decisions: Optional[List[dict]] = field(default=None, repr=False)


@dataclass
class MetricAccumulator:
    records: List[EpisodeRecord] = field(default_factory=list)

    def add(self, rec: EpisodeRecord) -> None:
        self.records.append(rec)

    def summary(self) -> Dict[str, float]:
        if not self.records:
            return {}
        succ = [r.success for r in self.records]
        mutated = [r for r in self.records if r.mutated]
        recovered = [r for r in mutated if r.recovered]
        return {
            "episodes": len(self.records),
            "task_success_rate": float(np.mean(succ)),
            "recovery_success_rate": (
                float(len(recovered) / len(mutated)) if mutated else float("nan")
            ),
            "avg_recovery_time_s": (
                float(np.mean([r.wall_time_s for r in recovered])) if recovered else float("nan")
            ),
            "avg_retries": float(np.mean([r.retries for r in self.records])),
            "avg_reward": float(np.mean([r.reward for r in self.records])),
            "avg_steps": float(np.mean([r.steps for r in self.records])),
        }


def moving_average(x: List[float], window: int = 50) -> np.ndarray:
    if len(x) < 1:
        return np.array([])
    window = max(1, min(window, len(x)))
    return np.convolve(x, np.ones(window) / window, mode="valid")


def convergence_step(returns: List[float], threshold: float, window: int = 50) -> int:
    """First index at which the moving-average return crosses `threshold` (-1 if never)."""
    ma = moving_average(returns, window)
    idx = np.where(ma >= threshold)[0]
    return int(idx[0]) if len(idx) else -1
