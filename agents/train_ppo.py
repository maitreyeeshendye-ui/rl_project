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
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on path

from stable_baselines3.common.monitor import Monitor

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
        task_names=cfg["env"].get("task_names", ["login", "add_todo"]),
        top_k=cfg["env"]["top_k"],
        embed_dim=cfg["env"]["embed_dim"],
        max_steps=cfg["env"]["max_steps"],
        mutation_schedule=schedule,
        use_sentence_transformers=cfg["env"]["use_sentence_transformers"],
        seed=seed,
        reward_cfg=cfg["env"].get("reward"),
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
    policy_name = cfg["ppo"].get("policy", "MlpPolicy")

    ckpt_dir = Path(cfg["ppo"]["checkpoint_dir"])
    tb_dir = Path(cfg["ppo"]["tensorboard_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    env = make_env(cfg, curriculum=not args.no_curriculum, seed=cfg["seed"])
    env = Monitor(env, filename=str(ckpt_dir / "monitor.csv"))

    policy_kwargs = {}
    if policy_name == "MlpLstmPolicy":
        from sb3_contrib import RecurrentPPO as _PolicyClass
        policy_kwargs = dict(
            lstm_hidden_size=cfg["ppo"].get("lstm_hidden_size", 64),
            n_lstm_layers=cfg["ppo"].get("n_lstm_layers", 1),
        )
        ModelClass = _PolicyClass
    else:
        from stable_baselines3 import PPO as _PolicyClass
        ModelClass = _PolicyClass

    model = ModelClass(
        policy_name,
        env,
        learning_rate=cfg["ppo"]["learning_rate"],
        n_steps=cfg["ppo"]["n_steps"],
        batch_size=cfg["ppo"]["batch_size"],
        gamma=cfg["ppo"]["gamma"],
        ent_coef=cfg["ppo"]["ent_coef"],
        seed=cfg["seed"],
        tensorboard_log=str(tb_dir),
        verbose=1,
        **({"policy_kwargs": policy_kwargs} if policy_kwargs else {}),
    )

    print(f"Training PPO for {timesteps} timesteps "
          f"(curriculum={'off' if args.no_curriculum else 'on'}, "
          f"policy={policy_name})...")

    from stable_baselines3.common.callbacks import CheckpointCallback, CallbackList
    from agents.callbacks.metrics_callback import MetricsCallback

    callbacks = [
        MetricsCallback(cfg),
        CheckpointCallback(
            save_freq=10_000,
            save_path=str(ckpt_dir / "checkpoints"),
            name_prefix="ppo_dom",
            verbose=0,
        ),
    ]

    if cfg["ppo"].get("use_icm", False):
        from agents.callbacks.icm_callback import ICMCallback
        obs_dim = env.observation_space.shape[0]
        # For MultiDiscrete the total discrete actions = product of nvec; for the
        # flattened env action_space is already Box (continuous) — use n_steps as proxy.
        from gymnasium import spaces as _sp
        raw_env = env
        while hasattr(raw_env, "env"):
            raw_env = raw_env.env
        if hasattr(raw_env, "action_space") and isinstance(raw_env.action_space, _sp.MultiDiscrete):
            n_actions = int(np.prod(raw_env.action_space.nvec))
        else:
            n_actions = int(env.action_space.shape[0]) if hasattr(env.action_space, "shape") else 90
        callbacks.append(ICMCallback(cfg, obs_dim=obs_dim, n_actions=n_actions))
        print(f"  ICM enabled (beta={cfg['ppo']['icm_beta']}, n_actions={n_actions})")

    model.learn(total_timesteps=timesteps, progress_bar=True,
                callback=CallbackList(callbacks))

    out = ckpt_dir / "ppo_dom.zip"
    model.save(str(out))
    print(f"Saved policy -> {out}")
    print(f"Episode log  -> {ckpt_dir / 'monitor.csv'}")
    print(f"TensorBoard  -> tensorboard --logdir {tb_dir}")


if __name__ == "__main__":
    main()
