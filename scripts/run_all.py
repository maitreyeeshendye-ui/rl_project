"""
End-to-end pipeline: train PPO -> train DQN heal -> real-browser eval -> plots.

Usage:
    python scripts/run_all.py                    # full settings from config.yaml
    python scripts/run_all.py --quick            # reduced timesteps/episodes for a fast pass
    python scripts/run_all.py --no-browser       # skip Playwright eval (env/heal/plots only)
    python scripts/run_all.py --dashboard        # start live dashboard at http://localhost:8000
    python scripts/run_all.py --quick --dashboard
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
    parser.add_argument("--dashboard", action="store_true",
                        help="Start the live training dashboard at http://localhost:8000")
    parser.add_argument("--dashboard-port", type=int, default=8000)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)

    # Start dashboard before training so it's ready as soon as logs appear.
    if args.dashboard:
        from dashboard.server import start_background, set_stage, register_monitor
        start_background(cfg, port=args.dashboard_port)
    else:
        def set_stage(s): pass       # no-op stubs
        def register_monitor(l, p): pass

    ppo_ts = 20_000 if args.quick else cfg["ppo"]["total_timesteps"]
    dqn_ts = 8_000 if args.quick else cfg["dqn_heal"]["total_timesteps"]

    # 1. PPO navigation
    print("\n" + "=" * 60 + "\n[1/4] Train PPO navigation agent\n" + "=" * 60)
    set_stage("training PPO")
    ppo_monitor = Path(cfg["ppo"]["checkpoint_dir"]) / "monitor.csv"
    register_monitor("PPO", ppo_monitor)
    from agents import train_ppo
    sys.argv = ["train_ppo.py", "--timesteps", str(ppo_ts)]
    train_ppo.main()

    # 2. DQN heal
    print("\n" + "=" * 60 + "\n[2/4] Train + eval DQN heal module\n" + "=" * 60)
    set_stage("training DQN heal")
    from heal import dqn_heal
    dqn_heal.train(cfg, timesteps=dqn_ts)

    # 3. Real-browser eval
    if not args.no_browser:
        print("\n" + "=" * 60 + "\n[3/4] Real-browser evaluation\n" + "=" * 60)
        from eval import playwright_eval
        if args.quick:
            cfg["eval"]["episodes_per_site"] = 6
        for site in cfg["eval"]["sites"]:
            for strategy in ["static", "dqn", "hybrid", "heuristic"]:
                set_stage(f"eval {site}/{strategy}")
                try:
                    playwright_eval.run(site, strategy, cfg, mutate_mode="mixed",
                                        headed=False)
                except Exception as e:
                    print(f"[warn] eval {site}/{strategy} failed: {e}")
    else:
        print("\n[3/4] skipped browser eval (--no-browser)")

    # 4. Plots
    print("\n" + "=" * 60 + "\n[4/4] Plots\n" + "=" * 60)
    set_stage("generating plots")
    from eval import plots
    plots.main()

    set_stage("idle")
    print("\nDone. See results/ for JSON + PNG, runs/ for TensorBoard logs.")
    if args.dashboard:
        print(f"Dashboard still running at http://localhost:{args.dashboard_port} "
              f"(Ctrl-C to stop)")
        # Keep main thread alive so uvicorn daemon stays up.
        try:
            import time
            while True:
                time.sleep(60)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
