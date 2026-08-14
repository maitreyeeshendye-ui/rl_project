"""
Train the PPO navigation agent over the DOM simulator.

Usage:
    python agents/train_ppo.py                    # full run per config.yaml
    python agents/train_ppo.py --timesteps 20000  # quick run
    python agents/train_ppo.py --no-curriculum    # disable difficulty ramp

Outputs:
    models/ppo/ppo_dom.zip           trained policy
    models/ppo/monitor.csv           episode returns (used by eval/plots.py)
    runs/ppo/                        TensorBoard logs
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on path

from common import load_config, set_seed
from env.dom_sim import DomSimEnv
from env.mutations import MutationSchedule


def make_env(cfg, curriculum: bool, seed: int):
    from gymnasium.wrappers import FlattenObservation  # Dict -> Box for MlpPolicy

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
    return FlattenObservation(env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--no-curriculum", action="store_true")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    timesteps = args.timesteps or cfg["ppo"]["total_timesteps"]

    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor

    ckpt_dir = Path(cfg["ppo"]["checkpoint_dir"])
    tb_dir = Path(cfg["ppo"]["tensorboard_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(cfg, curriculum=not args.no_curriculum, seed=cfg["seed"])
    env = Monitor(env, filename=str(ckpt_dir / "monitor.csv"))

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=cfg["ppo"]["learning_rate"],
        n_steps=cfg["ppo"]["n_steps"],
        batch_size=cfg["ppo"]["batch_size"],
        gamma=cfg["ppo"]["gamma"],
        ent_coef=cfg["ppo"]["ent_coef"],
        seed=cfg["seed"],
        tensorboard_log=str(tb_dir),
        verbose=1,
    )

    print(f"Training PPO for {timesteps} timesteps "
          f"(curriculum={'off' if args.no_curriculum else 'on'})...")
    model.learn(total_timesteps=timesteps, progress_bar=True)

    out = ckpt_dir / "ppo_dom.zip"
    model.save(str(out))
    print(f"Saved policy -> {out}")
    print(f"Episode log  -> {ckpt_dir / 'monitor.csv'}")
    print(f"TensorBoard  -> tensorboard --logdir {tb_dir}")


if __name__ == "__main__":
    main()
