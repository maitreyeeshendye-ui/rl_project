"""
DQN locator-healing module.

We frame healing as a one-step contextual bandit: the state is the (top_k, feat_dim)
candidate matrix (flattened), the action is choosing which candidate is the true target,
reward is +1 for correct, -1 for wrong, and the episode ends after one step. SB3's DQN
learns a Q-value per candidate slot. We compare its accuracy against the deterministic
heuristic (heal/heuristic.py) on a held-out set — the DQN should meet or beat it,
especially under heavier mutation.

Usage:
    python heal/dqn_heal.py --train
    python heal/dqn_heal.py --eval
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on path

try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:  # pragma: no cover
    gym = None
    spaces = None

from common import load_config, set_seed


class HealBanditEnv(gym.Env if gym is not None else object):
    """One-step env over a precomputed heal dataset (X: (N,top_k,feat), y: (N,))."""

    metadata = {"render_modes": []}

    def __init__(self, X: np.ndarray, y: np.ndarray, seed: int = 0):
        super().__init__()
        self.X = X
        self.y = y
        self.top_k = X.shape[1]
        self.feat_dim = X.shape[2]
        self.rng = np.random.default_rng(seed)
        self._i = 0
        if spaces is not None:
            self.observation_space = spaces.Box(
                low=-1.0, high=1.0, shape=(self.top_k * self.feat_dim,), dtype=np.float32
            )
            self.action_space = spaces.Discrete(self.top_k)

    def reset(self, *, seed: Optional[int] = None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._i = int(self.rng.integers(0, len(self.X)))
        return self.X[self._i].reshape(-1).astype(np.float32), {}

    def step(self, action):
        correct = int(action) == int(self.y[self._i])
        reward = 1.0 if correct else -1.0
        obs = self.X[self._i].reshape(-1).astype(np.float32)
        return obs, reward, True, False, {"correct": correct, "is_success": correct}


def _build_datasets(cfg) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    from agents.features import Embedder
    from heal.dataset import generate

    embedder = Embedder(cfg["env"]["embed_dim"], cfg["env"]["use_sentence_transformers"])
    ops = cfg["mutations"]["operators"]
    Xtr, ytr = generate(cfg["dqn_heal"]["n_train_samples"], cfg["env"]["top_k"],
                        embedder, ops, seed=cfg["seed"])
    Xte, yte, raw_te = generate(cfg["dqn_heal"]["n_eval_samples"], cfg["env"]["top_k"],
                                embedder, ops, seed=cfg["seed"] + 777, return_raw=True)
    return Xtr, ytr, Xte, yte, raw_te


def _heuristic_accuracy(cfg, raw_eval, yte) -> float:
    """Score the deterministic heuristic (heal/heuristic.py) on the exact same eval pages.

    `raw_eval` is a list of (candidates, target) — the real Elements — so this runs the
    SLR-proposed tree-distance/similarity engine directly, with no feature-proxy mismatch.
    """
    from agents.features import Embedder
    from heal.heuristic import heal as heuristic_heal

    embedder = Embedder(cfg["env"]["embed_dim"], cfg["env"]["use_sentence_transformers"])
    correct = 0
    for (cands, target), label in zip(raw_eval, yte):
        pred = heuristic_heal(target, cands, embedder)
        correct += int(pred == int(label))
    return correct / max(1, len(raw_eval))


def train(cfg, timesteps: Optional[int] = None):
    from stable_baselines3 import DQN

    set_seed(cfg["seed"])
    Xtr, ytr, Xte, yte, raw_te = _build_datasets(cfg)
    print(f"heal dataset: train={len(Xtr)} eval={len(Xte)} top_k={Xtr.shape[1]}")

    env = HealBanditEnv(Xtr, ytr, seed=cfg["seed"])
    tb_dir = Path(cfg["dqn_heal"].get("tensorboard_dir", "runs/dqn_heal"))
    tb_dir.mkdir(parents=True, exist_ok=True)
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=cfg["dqn_heal"]["learning_rate"],
        buffer_size=cfg["dqn_heal"]["buffer_size"],
        batch_size=cfg["dqn_heal"]["batch_size"],
        gamma=cfg["dqn_heal"]["gamma"],
        exploration_fraction=cfg["dqn_heal"]["exploration_fraction"],
        learning_starts=cfg["dqn_heal"].get("learning_starts", 1000),
        seed=cfg["seed"],
        tensorboard_log=str(tb_dir),
        verbose=1,
    )
    ts = timesteps or cfg["dqn_heal"]["total_timesteps"]
    model.learn(total_timesteps=ts, progress_bar=True)

    ckpt_dir = Path(cfg["dqn_heal"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(ckpt_dir / "dqn_heal.zip"))
    np.savez(ckpt_dir / "eval_set.npz", X=Xte, y=yte)
    with open(ckpt_dir / "eval_raw.pkl", "wb") as fh:
        pickle.dump(raw_te, fh)
    print(f"Saved DQN heal model -> {ckpt_dir / 'dqn_heal.zip'}")
    evaluate(cfg, model=model, Xte=Xte, yte=yte, raw_eval=raw_te)


def evaluate(cfg, model=None, Xte=None, yte=None, raw_eval=None):
    from stable_baselines3 import DQN

    ckpt_dir = Path(cfg["dqn_heal"]["checkpoint_dir"])
    if Xte is None:
        data = np.load(ckpt_dir / "eval_set.npz")
        Xte, yte = data["X"], data["y"]
    if raw_eval is None:
        with open(ckpt_dir / "eval_raw.pkl", "rb") as fh:
            raw_eval = pickle.load(fh)
    if model is None:
        model = DQN.load(str(ckpt_dir / "dqn_heal.zip"))

    # DQN accuracy
    obs = Xte.reshape(len(Xte), -1).astype(np.float32)
    actions, _ = model.predict(obs, deterministic=True)
    dqn_acc = float(np.mean(actions.astype(np.int64) == yte.astype(np.int64)))

    heur_acc = _heuristic_accuracy(cfg, raw_eval, yte)

    result = {"dqn_heal_accuracy": dqn_acc, "heuristic_accuracy": heur_acc,
              "n_eval": int(len(Xte))}
    results_dir = Path(cfg["eval"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "heal_accuracy.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)

    print("\n=== Heal module comparison ===")
    print(f"  DQN heal accuracy:      {dqn_acc:.3f}")
    print(f"  Heuristic accuracy:     {heur_acc:.3f}")
    print(f"  -> results/heal_accuracy.json")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.train or not args.eval:
        train(cfg, timesteps=args.timesteps)
    else:
        evaluate(cfg)


if __name__ == "__main__":
    main()
