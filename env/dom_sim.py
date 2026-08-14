"""
Fast in-memory DOM Gymnasium environment for training a navigation policy.

Each episode:
  * loads a task (login / add_todo) as a list of ground-truth Elements,
  * applies UI mutations (curriculum-scaled) to the observable attributes,
  * shuffles/truncates elements into `top_k` observable candidates,
  * asks the agent to complete the task's sub-goals in order.

Observation:  Dict{
    "candidates": (top_k, feat_dim) float matrix (features vs. the current sub-goal target),
    "context":    small vector [progress, prev_action_onehot..., steps_left]
  }
Action:       MultiDiscrete([top_k, n_interactions])  -> (which candidate, which interaction)

Reward (matches RL_idea.docx shaping, scaled to sane RL magnitudes):
  +1.0   correct element + correct interaction  (sub-goal progress)
  +10.0  final sub-goal completed               (task success)
  -0.1   wrong element or wrong interaction
  -0.5   exception-like action (e.g. type on non-input)
  -0.02  per-step time penalty

Run `python -m env.dom_sim` for a random-agent smoke test.
"""
from __future__ import annotations

import random
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:  # pragma: no cover - allows import before deps installed
    gym = None
    spaces = None

from agents.features import (
    Embedder,
    INTERACTIONS,
    candidate_feature_dim,
    encode_candidates,
)
from env.mutations import Element, MutationSchedule
from env.tasks import Task, get_task


class DomSimEnv(gym.Env if gym is not None else object):
    """Gymnasium env over the synthetic DOM."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        task_names: Optional[List[str]] = None,
        top_k: int = 15,
        embed_dim: int = 32,
        max_steps: int = 40,
        mutation_schedule: Optional[MutationSchedule] = None,
        use_sentence_transformers: bool = False,
        seed: int = 0,
    ):
        super().__init__()
        self.task_names = task_names or ["login", "add_todo"]
        self.top_k = top_k
        self.max_steps = max_steps
        self.embedder = Embedder(embed_dim, use_sentence_transformers)
        self.schedule = mutation_schedule
        self.rng = random.Random(seed)
        self._global_step = 0  # for curriculum

        feat_dim = candidate_feature_dim(embed_dim)
        self.n_interactions = len(INTERACTIONS)
        # context = [progress_frac, steps_left_frac] + prev_action_interaction onehot
        self.context_dim = 2 + self.n_interactions

        if spaces is not None:
            self.observation_space = spaces.Dict(
                {
                    "candidates": spaces.Box(
                        low=-1.0, high=1.0, shape=(top_k, feat_dim), dtype=np.float32
                    ),
                    "context": spaces.Box(
                        low=0.0, high=1.0, shape=(self.context_dim,), dtype=np.float32
                    ),
                }
            )
            self.action_space = spaces.MultiDiscrete([top_k, self.n_interactions])

        # episode state
        self._task: Optional[Task] = None
        self._candidates: List[Element] = []
        self._ref_to_original: Dict[str, Element] = {}
        self._subgoal_idx = 0
        self._steps = 0
        self._prev_interaction = 0

    # ------------------------------------------------------------------ helpers
    def _current_target_original(self) -> Element:
        """The pristine (pre-mutation) element for the current sub-goal — the 'broken locator'.

        After the final sub-goal the index points past the end; we clamp to the last
        sub-goal so the terminal observation still encodes cleanly.
        """
        idx = min(self._subgoal_idx, len(self._task.subgoals) - 1)
        ref = self._task.subgoals[idx].target_ref
        return self._ref_to_original[ref]

    def _build_observation(self) -> Dict[str, np.ndarray]:
        target = self._current_target_original()
        cand_mat = encode_candidates(self._candidates, self.embedder, self.top_k, target)
        progress = self._subgoal_idx / max(1, len(self._task.subgoals))
        steps_left = (self.max_steps - self._steps) / self.max_steps
        ctx = np.zeros(self.context_dim, dtype=np.float32)
        ctx[0] = progress
        ctx[1] = steps_left
        ctx[2 + self._prev_interaction] = 1.0
        return {"candidates": cand_mat.astype(np.float32), "context": ctx}

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: Optional[int] = None, options=None):
        if seed is not None:
            self.rng.seed(seed)
        name = self.rng.choice(self.task_names)
        self._task = get_task(name)

        base = self._task.base_elements()
        self._ref_to_original = {e.ref: e.clone() for e in base}

        # Apply mutations (curriculum-scaled) to produce the observed page.
        if self.schedule is not None:
            mutated = self.schedule.apply(base, self.rng, self._global_step)
        else:
            mutated = base
        # Shuffle so element index carries no positional leak of identity.
        self.rng.shuffle(mutated)
        self._candidates = mutated

        self._subgoal_idx = 0
        self._steps = 0
        self._prev_interaction = 0
        return self._build_observation(), {}

    def step(self, action) -> Tuple[Dict[str, np.ndarray], float, bool, bool, dict]:
        cand_idx = int(action[0])
        interaction = int(action[1])
        self._prev_interaction = interaction
        self._steps += 1
        self._global_step += 1

        reward = -0.02  # time penalty
        terminated = False
        info: dict = {}

        subgoal = self._task.subgoals[self._subgoal_idx]
        want_interaction = INTERACTIONS.index(subgoal.interaction)

        # Out-of-range candidate index (padding row) -> wrong action.
        if cand_idx >= len(self._candidates):
            reward += -0.1
            info["result"] = "empty_slot"
        else:
            chosen = self._candidates[cand_idx]
            correct_element = chosen.ref == subgoal.target_ref

            # typing on a non-input is an "exception".
            if interaction == INTERACTIONS.index("type") and chosen.tag != "input":
                reward += -0.5
                info["result"] = "exception_type_on_noninput"
            elif correct_element and interaction == want_interaction:
                reward += 1.0
                self._subgoal_idx += 1
                info["result"] = "subgoal_ok"
                if self._subgoal_idx >= len(self._task.subgoals):
                    reward += 10.0
                    terminated = True
                    info["result"] = "task_success"
            else:
                reward += -0.1
                info["result"] = "wrong"

        truncated = self._steps >= self.max_steps and not terminated
        obs = self._build_observation()
        info["subgoal_idx"] = self._subgoal_idx
        info["task"] = self._task.name
        return obs, reward, terminated, truncated, info


def _smoke_test():
    """Random-agent rollout to confirm the env runs and rewards flow."""
    from common import load_config

    cfg = load_config()
    schedule = MutationSchedule(
        operator_rates=cfg["mutations"]["operators"],
        curriculum_fraction=0.0,  # full difficulty immediately for the smoke test
        total_timesteps=cfg["ppo"]["total_timesteps"],
    )
    env = DomSimEnv(
        top_k=cfg["env"]["top_k"],
        embed_dim=cfg["env"]["embed_dim"],
        max_steps=cfg["env"]["max_steps"],
        mutation_schedule=schedule,
        use_sentence_transformers=cfg["env"]["use_sentence_transformers"],
        seed=cfg["seed"],
    )

    n_episodes = 5
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=cfg["seed"] + ep)
        assert obs["candidates"].shape == env.observation_space["candidates"].shape
        total = 0.0
        done = False
        results = []
        while not done:
            action = env.action_space.sample()
            obs, r, term, trunc, info = env.step(action)
            total += r
            results.append(info.get("result"))
            done = term or trunc
        print(f"episode {ep}: return={total:6.2f} steps={env._steps:2d} "
              f"last={results[-1]:24s} success={'task_success' in results}")
    print("smoke test OK — env steps and rewards without error.")


if __name__ == "__main__":
    _smoke_test()
