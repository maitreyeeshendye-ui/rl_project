"""
End-to-end pipeline: train PPO -> train DQN heal -> real-browser eval -> plots.

Usage:
    python scripts/run_all.py            # full settings from config.yaml
    python scripts/run_all.py --quick    # reduced timesteps/episodes for a fast pass
    python scripts/run_all.py --no-browser   # skip Playwright eval (env/heal/plots only)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on path

from common import load_config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)

    ppo_ts = 20_000 if args.quick else cfg["ppo"]["total_timesteps"]
    dqn_ts = 8_000 if args.quick else cfg["dqn_heal"]["total_timesteps"]

    # 1. PPO navigation
    print("\n" + "=" * 60 + "\n[1/4] Train PPO navigation agent\n" + "=" * 60)
    from agents import train_ppo
    import sys
    sys.argv = ["train_ppo.py", "--timesteps", str(ppo_ts)]
    train_ppo.main()

    # 2. DQN heal
    print("\n" + "=" * 60 + "\n[2/4] Train + eval DQN heal module\n" + "=" * 60)
    from heal import dqn_heal
    dqn_heal.train(cfg, timesteps=dqn_ts)

    # 3. Real-browser eval
    if not args.no_browser:
        print("\n" + "=" * 60 + "\n[3/4] Real-browser evaluation\n" + "=" * 60)
        from eval import playwright_eval
        if args.quick:
            cfg["eval"]["episodes_per_site"] = 6
        for site in cfg["eval"]["sites"]:
            for strategy in ["static", "dqn"]:
                try:
                    playwright_eval.run(site, strategy, cfg, mutate_mode="mixed",
                                        headed=False)
                except Exception as e:
                    print(f"[warn] eval {site}/{strategy} failed: {e}")
    else:
        print("\n[3/4] skipped browser eval (--no-browser)")

    # 4. Plots
    print("\n" + "=" * 60 + "\n[4/4] Plots\n" + "=" * 60)
    from eval import plots
    plots.main()

    print("\nDone. See results/ for JSON + PNG, runs/ for TensorBoard logs.")


if __name__ == "__main__":
    main()
