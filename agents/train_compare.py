"""
Train and compare multiple RL algorithms on the same navigation environment.

Trains PPO, A2C, DQN (+ a no-learning random baseline) on DomSimEnv, logging per-episode
returns for each so eval/plots.py can draw them on one chart. This is the "different RL
algorithms" comparison for the team presentation.

Usage:
    python agents/train_compare.py                       # all algos, timesteps from config
    python agents/train_compare.py --timesteps 40000     # quick
    python agents/train_compare.py --algos PPO A2C        # subset

Outputs (per algo):
    models/compare/<ALGO>/monitor.csv     episode returns
    models/compare/<ALGO>/model.zip       trained policy (except RANDOM)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from common import load_config, set_seed

ALGO_SPECS = {
    "PPO": {"discrete": False},
    "A2C": {"discrete": False},
    "DQN": {"discrete": True},
    "RANDOM": {"discrete": False},  # baseline, no training
}


def _train_one(name: str, cfg, timesteps: int, out_dir: Path):
    from stable_baselines3 import PPO, A2C, DQN
    from stable_baselines3.common.monitor import Monitor
    from agents.env_factory import make_nav_env

def _train_one(name: str, cfg, timesteps: int, out_dir: Path, seed: int):
    from stable_baselines3 import PPO, A2C, DQN
    from stable_baselines3.common.monitor import Monitor
    from agents.env_factory import make_nav_env

    out_dir.mkdir(parents=True, exist_ok=True)
    discrete = ALGO_SPECS[name]["discrete"]
    env = make_nav_env(cfg, curriculum=True, seed=seed, discrete=discrete)
    env = Monitor(env, filename=str(out_dir / "monitor.csv"))

    if name == "RANDOM":
        # Measure random-policy returns over the same budget (no learning).
        obs, _ = env.reset(seed=seed)
        steps = 0
        while steps < timesteps:
            action = env.action_space.sample()
            obs, r, term, trunc, info = env.step(action)
            steps += 1
            if term or trunc:
                obs, _ = env.reset()
        print(f"    RANDOM baseline: {steps} steps logged")
        return

    common_kw = dict(seed=seed, verbose=0)
    if name == "PPO":
        model = PPO("MlpPolicy", env, learning_rate=cfg["ppo"]["learning_rate"],
                    n_steps=cfg["ppo"]["n_steps"], batch_size=cfg["ppo"]["batch_size"],
                    gamma=cfg["ppo"]["gamma"], ent_coef=cfg["ppo"]["ent_coef"], **common_kw)
    elif name == "A2C":
        model = A2C("MlpPolicy", env, learning_rate=cfg["ppo"]["learning_rate"],
                    gamma=cfg["ppo"]["gamma"], ent_coef=cfg["ppo"]["ent_coef"], **common_kw)
    elif name == "DQN":
        model = DQN("MlpPolicy", env, learning_rate=cfg["dqn_heal"]["learning_rate"],
                    buffer_size=50000, learning_starts=1000, batch_size=128,
                    gamma=cfg["ppo"]["gamma"], exploration_fraction=0.3, **common_kw)
    else:
        raise ValueError(name)

    print(f"    training {name} (seed {seed}) for {timesteps} steps...")
    model.learn(total_timesteps=timesteps, progress_bar=True)
    model.save(str(out_dir / "model.zip"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algos", nargs="+", default=["PPO", "A2C", "DQN", "RANDOM"],
                        choices=list(ALGO_SPECS))
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="one or more seeds (default: the config seed). Multiple -> mean+/-std bands.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    timesteps = args.timesteps or cfg["ppo"]["total_timesteps"]
    seeds = args.seeds or [cfg["seed"]]

    base = Path("models/compare")
    print(f"Comparing {args.algos} over seeds {seeds}  ({timesteps} steps each)")
    for name in args.algos:
        print(f"\n=== {name} ===")
        for seed in seeds:
            set_seed(seed)
            # single seed -> write directly under the algo dir (back-compat with old plots);
            # multiple seeds -> write under seed<N>/ subdirs for aggregation.
            out = base / name if len(seeds) == 1 else base / name / f"seed{seed}"
            _train_one(name, cfg, timesteps, out, seed)

    print("\nDone. Draw the comparison with:  python eval/plots.py")


if __name__ == "__main__":
    main()
