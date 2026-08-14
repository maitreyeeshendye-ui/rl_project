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
    "PPO":          {"discrete": False, "continuous": False},
    "A2C":          {"discrete": False, "continuous": False},
    "DQN":          {"discrete": True,  "continuous": False},
    "RecurrentPPO": {"discrete": False, "continuous": False},
    "SAC":          {"discrete": False, "continuous": True},
    "RANDOM":       {"discrete": False, "continuous": False},
}


def _train_one(name: str, cfg, timesteps: int, out_dir: Path, seed: int):
    from stable_baselines3 import PPO, A2C, DQN, SAC
    from stable_baselines3.common.monitor import Monitor
    from agents.env_factory import make_nav_env

    out_dir.mkdir(parents=True, exist_ok=True)
    spec = ALGO_SPECS[name]
    env = make_nav_env(cfg, curriculum=True, seed=seed,
                       discrete=spec["discrete"], continuous=spec["continuous"])
    env = Monitor(env, filename=str(out_dir / "monitor.csv"))

    tb_base = Path("runs/compare")

    if name == "RANDOM":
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

    common_kw = dict(seed=seed, verbose=0, tensorboard_log=str(tb_base / name))
    if name == "PPO":
        model = PPO("MlpPolicy", env, learning_rate=cfg["ppo"]["learning_rate"],
                    n_steps=cfg["ppo"]["n_steps"], batch_size=cfg["ppo"]["batch_size"],
                    gamma=cfg["ppo"]["gamma"], ent_coef=cfg["ppo"]["ent_coef"], **common_kw)
    elif name == "RecurrentPPO":
        from sb3_contrib import RecurrentPPO
        model = RecurrentPPO(
            "MlpLstmPolicy", env, learning_rate=cfg["ppo"]["learning_rate"],
            n_steps=cfg["ppo"]["n_steps"], batch_size=cfg["ppo"]["batch_size"],
            gamma=cfg["ppo"]["gamma"], ent_coef=cfg["ppo"]["ent_coef"],
            policy_kwargs=dict(
                lstm_hidden_size=cfg["ppo"]["lstm_hidden_size"],
                n_lstm_layers=cfg["ppo"]["n_lstm_layers"],
            ),
            **common_kw)
    elif name == "A2C":
        a2c_cfg = cfg.get("a2c", cfg["ppo"])
        model = A2C("MlpPolicy", env, learning_rate=a2c_cfg["learning_rate"],
                    gamma=a2c_cfg["gamma"], ent_coef=a2c_cfg["ent_coef"], **common_kw)
    elif name == "DQN":
        model = DQN("MlpPolicy", env, learning_rate=cfg["dqn_heal"]["learning_rate"],
                    buffer_size=cfg["dqn_heal"]["buffer_size"],
                    learning_starts=cfg["dqn_heal"].get("learning_starts", 1000),
                    batch_size=cfg["dqn_heal"]["batch_size"],
                    gamma=cfg["ppo"]["gamma"],
                    exploration_fraction=cfg["dqn_heal"]["exploration_fraction"],
                    **common_kw)
    elif name == "SAC":
        model = SAC("MlpPolicy", env, learning_rate=cfg["sac"]["learning_rate"],
                    buffer_size=cfg["sac"]["buffer_size"],
                    batch_size=cfg["sac"]["batch_size"],
                    gamma=cfg["sac"]["gamma"], tau=cfg["sac"]["tau"], **common_kw)
    else:
        raise ValueError(f"Unknown algorithm: {name}")

    print(f"    training {name} (seed {seed}) for {timesteps} steps...")
    model.learn(total_timesteps=timesteps, progress_bar=True)
    model.save(str(out_dir / "model.zip"))



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algos", nargs="+",
                        default=["PPO", "A2C", "DQN", "RANDOM"],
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
            out = base / name if len(seeds) == 1 else base / name / f"seed{seed}"
            _train_one(name, cfg, timesteps, out, seed)

    print("\nDone. Draw the comparison with:  python eval/plots.py")


if __name__ == "__main__":
    main()
