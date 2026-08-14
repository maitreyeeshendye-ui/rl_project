"""
Structured ablation experiment — measures the contribution of each new component.

6 conditions, each trained from scratch across N seeds, evaluated via the sim env:
  base           — flat MLP PPO, no ICM, login+add_todo only
  recurrent      — same but RecurrentPPO (MlpLstmPolicy)
  icm            — flat MLP PPO + ICM intrinsic reward
  multitask      — flat MLP PPO + checkout task + task-conditioned policy
  all            — RecurrentPPO + ICM + multitask (everything)
  heuristic_only — no PPO; heuristic heal directly (healing accuracy only)

Each condition writes:
  results/ablation_{condition}_{seed}.json    per-seed summary
  models/ablation/{condition}/seed{N}/        model checkpoints

Run:
    python scripts/run_ablations.py                   # all conditions, 3 seeds, config timesteps
    python scripts/run_ablations.py --quick           # 10k steps, 1 seed per condition
    python scripts/run_ablations.py --conditions base icm   # subset
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from common import load_config, set_seed
from eval.metrics import convergence_step


# ---------------------------------------------------------------------------
# Condition definitions — each entry overrides config keys
# ---------------------------------------------------------------------------
CONDITIONS = {
    "base": {
        "ppo.policy": "MlpPolicy",
        "ppo.use_icm": False,
        "env.task_names": ["login", "add_todo"],
    },
    "recurrent": {
        "ppo.policy": "MlpLstmPolicy",
        "ppo.use_icm": False,
        "env.task_names": ["login", "add_todo"],
    },
    "icm": {
        "ppo.policy": "MlpPolicy",
        "ppo.use_icm": True,
        "env.task_names": ["login", "add_todo"],
    },
    "multitask": {
        "ppo.policy": "MlpPolicy",
        "ppo.use_icm": False,
        "env.task_names": ["login", "add_todo", "checkout"],
    },
    "all": {
        "ppo.policy": "MlpLstmPolicy",
        "ppo.use_icm": True,
        "env.task_names": ["login", "add_todo", "checkout"],
    },
    "heuristic_only": None,   # special case — no RL training
}


def _apply_overrides(cfg: dict, overrides: dict) -> dict:
    """Apply dot-separated key overrides to a config dict copy."""
    cfg = copy.deepcopy(cfg)
    for dotkey, value in overrides.items():
        keys = dotkey.split(".")
        node = cfg
        for k in keys[:-1]:
            node = node[k]
        node[keys[-1]] = value
    return cfg


def _read_monitor(path: Path):
    returns = []
    if not path.exists():
        return returns
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("r,"):
                continue
            try:
                returns.append(float(line.split(",")[0]))
            except ValueError:
                pass
    return returns


def _eval_policy(model, cfg_cond: dict, seed: int) -> dict:
    """Run the trained model on the sim env for 200 episodes, return summary stats."""
    from gymnasium.wrappers import FlattenObservation
    from env.dom_sim import DomSimEnv
    from env.mutations import MutationSchedule

    schedule = MutationSchedule(
        operator_rates=cfg_cond["mutations"]["operators"],
        curriculum_fraction=0.0,  # full difficulty for eval
        total_timesteps=cfg_cond["ppo"]["total_timesteps"],
    )
    env = DomSimEnv(
        task_names=cfg_cond["env"]["task_names"],
        top_k=cfg_cond["env"]["top_k"],
        embed_dim=cfg_cond["env"]["embed_dim"],
        max_steps=cfg_cond["env"]["max_steps"],
        mutation_schedule=schedule,
        use_sentence_transformers=cfg_cond["env"]["use_sentence_transformers"],
        seed=seed + 1000,
        reward_cfg=cfg_cond["env"].get("reward"),
    )
    env = FlattenObservation(env)

    successes, rewards = [], []
    n_eval = 200
    obs, _ = env.reset(seed=seed + 1000)
    for _ in range(n_eval):
        done = False
        total_r = 0.0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, info = env.step(action)
            total_r += r
            done = term or trunc
        successes.append(info.get("is_success", False))
        rewards.append(total_r)
        obs, _ = env.reset()

    return {
        "task_success_rate": float(np.mean(successes)),
        "avg_reward": float(np.mean(rewards)),
        "n_eval_episodes": n_eval,
    }


def _run_one(condition: str, overrides: dict, cfg_base: dict,
             timesteps: int, seed: int, out_dir: Path, results_dir: Path) -> dict:
    """Train one condition+seed and return the result dict."""
    set_seed(seed)
    cfg = _apply_overrides(cfg_base, overrides)
    cfg["ppo"]["total_timesteps"] = timesteps

    out_dir.mkdir(parents=True, exist_ok=True)
    monitor_path = out_dir / "monitor.csv"

    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.callbacks import CallbackList, CheckpointCallback
    from agents.env_factory import make_nav_env
    from agents.callbacks.metrics_callback import MetricsCallback

    policy_name = cfg["ppo"].get("policy", "MlpPolicy")
    env = make_nav_env(cfg, curriculum=True, seed=seed)
    env = Monitor(env, filename=str(monitor_path))

    callbacks = [MetricsCallback(cfg)]
    if cfg["ppo"].get("use_icm", False):
        from agents.callbacks.icm_callback import ICMCallback
        obs_dim = env.observation_space.shape[0]
        from gymnasium import spaces as _sp
        raw_env = env
        while hasattr(raw_env, "env"):
            raw_env = raw_env.env
        if hasattr(raw_env, "action_space") and isinstance(raw_env.action_space, _sp.MultiDiscrete):
            n_actions = int(np.prod(raw_env.action_space.nvec))
        else:
            n_actions = 90
        callbacks.append(ICMCallback(cfg, obs_dim=obs_dim, n_actions=n_actions))

    if policy_name == "MlpLstmPolicy":
        from sb3_contrib import RecurrentPPO
        ModelClass = RecurrentPPO
    else:
        from stable_baselines3 import PPO
        ModelClass = PPO

    policy_kwargs = {}
    if policy_name == "MlpLstmPolicy":
        policy_kwargs = dict(
            lstm_hidden_size=cfg["ppo"].get("lstm_hidden_size", 64),
            n_lstm_layers=cfg["ppo"].get("n_lstm_layers", 1),
        )

    model = ModelClass(
        policy_name, env,
        learning_rate=cfg["ppo"]["learning_rate"],
        n_steps=cfg["ppo"]["n_steps"],
        batch_size=cfg["ppo"]["batch_size"],
        gamma=cfg["ppo"]["gamma"],
        ent_coef=cfg["ppo"]["ent_coef"],
        seed=seed,
        tensorboard_log=str(Path("runs/ablation") / condition),
        verbose=0,
        **({"policy_kwargs": policy_kwargs} if policy_kwargs else {}),
    )
    model.learn(total_timesteps=timesteps, callback=CallbackList(callbacks),
                progress_bar=True)
    model.save(str(out_dir / "model.zip"))

    # Convergence step from monitor
    returns = _read_monitor(monitor_path)
    conv = convergence_step(returns, threshold=5.0, window=50)

    # Sim-env evaluation
    eval_stats = _eval_policy(model, cfg, seed)
    eval_stats["condition"] = condition
    eval_stats["seed"] = seed
    eval_stats["convergence_step"] = conv
    eval_stats["n_train_episodes"] = len(returns)
    return eval_stats


def _run_heuristic_only(cfg_base: dict, seed: int, results_dir: Path) -> dict:
    """Evaluate heuristic heal accuracy (no RL training)."""
    from heal.dqn_heal import _build_datasets, _heuristic_accuracy
    cfg = copy.deepcopy(cfg_base)
    cfg["dqn_heal"]["n_eval_samples"] = 1000
    _, _, _, yte, raw_te = _build_datasets(cfg)
    acc = _heuristic_accuracy(cfg, raw_te, yte)
    return {
        "condition": "heuristic_only",
        "seed": seed,
        "task_success_rate": acc,   # repurpose field for comparison
        "avg_reward": float("nan"),
        "n_eval_episodes": len(yte),
        "convergence_step": -1,
        "n_train_episodes": 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS.keys()),
                        choices=list(CONDITIONS.keys()))
    parser.add_argument("--quick", action="store_true",
                        help="1 seed, 10k steps per condition")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg_base = load_config(args.config)
    ablation_cfg = cfg_base.get("ablation", {})

    n_seeds    = 1 if args.quick else ablation_cfg.get("n_seeds", 3)
    base_ts    = 10_000 if args.quick else ablation_cfg.get("timesteps_per_run", 50_000)
    seeds      = [cfg_base["seed"] + i for i in range(n_seeds)]
    results_dir = Path(cfg_base["eval"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"Running ablations: {args.conditions}  |  seeds={seeds}  |  timesteps={base_ts}")

    all_results = []
    for condition in args.conditions:
        print(f"\n{'='*55}\nCondition: {condition}\n{'='*55}")
        overrides = CONDITIONS[condition]

        for seed in seeds:
            print(f"  seed {seed} ...", flush=True)
            out_dir = Path("models/ablation") / condition / f"seed{seed}"
            out_json = results_dir / f"ablation_{condition}_{seed}.json"

            if condition == "heuristic_only":
                result = _run_heuristic_only(cfg_base, seed, results_dir)
            else:
                result = _run_one(condition, overrides, cfg_base,
                                  base_ts, seed, out_dir, results_dir)

            with open(out_json, "w", encoding="utf-8") as fh:
                # NaN serialisation: replace with null
                safe = {k: (None if isinstance(v, float) and v != v else v)
                        for k, v in result.items()}
                json.dump(safe, fh, indent=2)
            print(f"    success={result['task_success_rate']:.3f}  "
                  f"conv={result['convergence_step']}")
            all_results.append(result)

    # Generate ablation plot + table
    from eval.plots import plot_ablation
    plot_ablation(results_dir)
    print("\nAblation run complete.")


if __name__ == "__main__":
    main()
