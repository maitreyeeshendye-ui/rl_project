"""
Generate a locator-healing dataset from the DOM simulator.

Each sample is:
    features:  (top_k, feat_dim) matrix — candidates encoded vs. the broken target
    label:     index of the correct candidate (the one whose ref matches the target)

We take a task page, pick a random sub-goal target as the "broken locator", mutate the
page (full difficulty), then encode the mutated candidates against the *original* target.
Because refs survive mutation, the label is always known.
"""
from __future__ import annotations

import random
from typing import List, Tuple

import numpy as np

from agents.features import Embedder, candidate_feature_dim, encode_candidates
from env.mutations import Element, MutationSchedule
from env.tasks import TASKS
from heal.page_gen import random_page


def generate(
    n_samples: int,
    top_k: int,
    embedder: Embedder,
    operator_rates: dict,
    seed: int = 0,
    return_raw: bool = False,
    mode: str = "random",
):
    """Generate the heal dataset.

    mode="random" (default) draws from a broad distribution of synthetic pages so a learned
    model generalizes to unseen real sites. mode="tasks" uses only the two fixed task pages
    (kept for reference / ablation).

    Returns (X, y). If return_raw=True, also returns a list of (candidates, target)
    tuples aligned with X/y so the deterministic heuristic can be scored on the exact
    same pages (no feature-proxy mismatch).
    """
    rng = random.Random(seed)
    schedule = MutationSchedule(
        operator_rates=operator_rates,
        curriculum_fraction=0.0,   # always full difficulty for heal training
        total_timesteps=1,
    )
    feat_dim = candidate_feature_dim(embedder.dim)
    X = np.zeros((n_samples, top_k, feat_dim), dtype=np.float32)
    y = np.zeros((n_samples,), dtype=np.int64)
    raw: List[Tuple[List[Element], Element]] = []

    task_list = list(TASKS.values())
    produced = 0
    attempts = 0
    while produced < n_samples and attempts < n_samples * 10:
        attempts += 1
        if mode == "random":
            base, target_ref = random_page(rng)
        else:
            task = rng.choice(task_list)
            base = task.base_elements()
            target_ref = rng.choice([e.ref for e in base])
        original_target = next(e.clone() for e in base if e.ref == target_ref)

        mutated: List[Element] = schedule.apply(base, rng, timestep=1)
        rng.shuffle(mutated)

        # Find where the correct element landed after shuffle/truncation.
        label = next((i for i, e in enumerate(mutated[:top_k]) if e.ref == target_ref), None)
        if label is None:
            continue  # correct element fell outside top_k; skip

        X[produced] = encode_candidates(mutated, embedder, top_k, original_target)
        y[produced] = label
        if return_raw:
            raw.append(([e.clone() for e in mutated[:top_k]], original_target))
        produced += 1

    if produced < n_samples:
        X, y = X[:produced], y[:produced]
    if return_raw:
        return X, y, raw
    return X, y
