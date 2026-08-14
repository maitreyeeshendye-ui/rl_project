"""
Generate plots from training logs and eval results.

  * learning_curve.png   from models/ppo/monitor.csv (episode returns, moving average)
  * heal_comparison.png  from results/heal_accuracy.json (DQN vs heuristic)
  * eval_comparison.png  from results/eval_*.json (static vs healing across sites)

Usage:
    python eval/plots.py
"""
from __future__ import annotations

import csv
import glob
import json
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # project root on path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import load_config  # noqa: E402
from eval.metrics import moving_average  # noqa: E402


def _read_monitor(path: Path) -> List[float]:
    if not path.exists():
        return []
    returns: List[float] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("r,"):
                continue
            try:
                returns.append(float(line.split(",")[0]))
            except (ValueError, IndexError):
                continue
    return returns


def plot_learning_curve(cfg, results_dir: Path):
    monitor = Path(cfg["ppo"]["checkpoint_dir"]) / "monitor.csv"
    returns = _read_monitor(monitor)
    if not returns:
        print(f"[skip] no monitor data at {monitor}")
        return
    ma = moving_average(returns, window=min(50, len(returns)))
    plt.figure(figsize=(8, 5))
    plt.plot(returns, alpha=0.25, label="episode return")
    if len(ma):
        plt.plot(range(len(returns) - len(ma), len(returns)), ma, linewidth=2,
                 label="moving avg (50)")
    plt.xlabel("episode")
    plt.ylabel("return")
    plt.title("PPO learning curve (DOM simulator)")
    plt.legend()
    plt.grid(alpha=0.3)
    out = results_dir / "learning_curve.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"-> {out}")


def _seed_monitors(algo_dir: Path) -> List[Path]:
    """Return monitor.csv paths for an algo: seed*/monitor.csv if present, else monitor.csv."""
    seed_dirs = sorted(algo_dir.glob("seed*"))
    if seed_dirs:
        return [d / "monitor.csv" for d in seed_dirs if (d / "monitor.csv").exists()]
    mon = algo_dir / "monitor.csv"
    return [mon] if mon.exists() else []


def _resample(curve, n=200):
    """Resample a 1-D curve onto n points over a common [0,1] progress axis."""
    curve = np.asarray(curve, dtype=float)
    if len(curve) < 2:
        return None
    xp = np.linspace(0, 1, len(curve))
    xq = np.linspace(0, 1, n)
    return np.interp(xq, xp, curve)


def plot_algo_comparison(results_dir: Path):
    """Overlay learning curves per algorithm; mean +/- std bands when multiple seeds exist."""
    compare_dir = Path("models/compare")
    if not compare_dir.exists():
        print("[skip] no models/compare (run agents/train_compare.py)")
        return
    colors = {"PPO": "#4b8bf5", "A2C": "#35c26b", "DQN": "#e0883b", "RANDOM": "#999999"}
    order = ["PPO", "A2C", "DQN", "RANDOM"]
    N = 200

    plt.figure(figsize=(9.5, 5.5))
    table_rows = []
    plotted = 0
    for name in order:
        algo_dir = compare_dir / name
        if not algo_dir.exists():
            continue
        monitors = _seed_monitors(algo_dir)
        seed_curves, finals, bests, epi_counts = [], [], [], []
        for mon in monitors:
            returns = _read_monitor(mon)
            if len(returns) < 2:
                continue
            ma = moving_average(returns, window=min(50, len(returns)))
            rs = _resample(ma, N)
            if rs is None:
                continue
            seed_curves.append(rs)
            finals.append(float(np.mean(returns[-50:])))
            bests.append(float(np.max(ma)))
            epi_counts.append(len(returns))
        if not seed_curves:
            continue

        arr = np.vstack(seed_curves)
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        xq = np.linspace(0, 1, N)
        style = "--" if name == "RANDOM" else "-"
        plt.plot(xq, mean, style, linewidth=2, label=f"{name} (n={len(seed_curves)})",
                 color=colors.get(name))
        if len(seed_curves) > 1:
            plt.fill_between(xq, mean - std, mean + std, color=colors.get(name), alpha=0.15)
        plotted += 1

        table_rows.append({
            "algo": name, "seeds": len(seed_curves),
            "final_avg_return_mean": round(float(np.mean(finals)), 2),
            "final_avg_return_std": round(float(np.std(finals)), 2),
            "best_ma_return_mean": round(float(np.mean(bests)), 2),
            "mean_episodes": int(np.mean(epi_counts)),
        })

    if plotted == 0:
        print("[skip] no monitor data under models/compare/*")
        plt.close()
        return

    plt.xlabel("training progress (fraction of run)")
    plt.ylabel("return (moving avg, 50)")
    plt.title("RL algorithm comparison on the DOM simulator (mean ± std over seeds)")
    plt.legend()
    plt.grid(alpha=0.3)
    out = results_dir / "algo_comparison.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"-> {out}")

    with open(results_dir / "algo_comparison.json", "w", encoding="utf-8") as fh:
        json.dump(table_rows, fh, indent=2)
    print(f"-> {results_dir / 'algo_comparison.json'}")
    print("\n  algo    seeds  final(mean±std)   best_mean  episodes")
    for r in table_rows:
        print(f"  {r['algo']:7s} {r['seeds']:5d}  "
              f"{r['final_avg_return_mean']:6.2f}±{r['final_avg_return_std']:<5.2f}  "
              f"{r['best_ma_return_mean']:8.2f}  {r['mean_episodes']:8d}")


def plot_heal_comparison(results_dir: Path):
    path = results_dir / "heal_accuracy.json"
    if not path.exists():
        print(f"[skip] no heal accuracy at {path}")
        return
    data = json.loads(path.read_text())
    labels = ["DQN heal", "Heuristic"]
    vals = [data["dqn_heal_accuracy"], data["heuristic_accuracy"]]
    plt.figure(figsize=(5, 5))
    bars = plt.bar(labels, vals, color=["#3b7dd8", "#999999"])
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center")
    plt.ylim(0, 1.05)
    plt.ylabel("heal accuracy (synthetic)")
    plt.title("Locator healing: learned DQN vs deterministic heuristic")
    plt.grid(axis="y", alpha=0.3)
    out = results_dir / "heal_comparison.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"-> {out}")


def plot_eval_comparison(results_dir: Path):
    files = sorted(glob.glob(str(results_dir / "eval_*.json")))
    if not files:
        print("[skip] no eval_*.json results")
        return
    rows = [json.loads(Path(f).read_text()) for f in files]
    labels = [f"{r['site']}\n{r['strategy']}" for r in rows]
    task = [r.get("task_success_rate", 0.0) for r in rows]
    rec = [0.0 if (r.get("recovery_success_rate") != r.get("recovery_success_rate"))
           else r.get("recovery_success_rate", 0.0) for r in rows]  # nan -> 0

    x = range(len(labels))
    w = 0.38
    plt.figure(figsize=(max(7, len(labels) * 1.6), 5))
    plt.bar([i - w / 2 for i in x], task, width=w, label="task success", color="#3b7dd8")
    plt.bar([i + w / 2 for i in x], rec, width=w, label="recovery success", color="#e0883b")
    plt.xticks(list(x), labels)
    plt.ylim(0, 1.05)
    plt.ylabel("rate")
    plt.title("Real-browser evaluation: static vs healing")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    out = results_dir / "eval_comparison.png"
    plt.savefig(out, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"-> {out}")


def plot_summary(results_dir: Path):
    """One slide-ready 2x2 figure combining the key results."""
    import glob as _glob

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Self-Healing UI Test Automation with RL — Results Summary",
                 fontsize=16, fontweight="bold")

    # (0,0) PPO learning curve
    ax = axes[0, 0]
    returns = _read_monitor(Path("models/ppo/monitor.csv"))
    if returns:
        ma = moving_average(returns, window=min(50, len(returns)))
        ax.plot(returns, alpha=0.2, color="#4b8bf5")
        ax.plot(range(len(returns) - len(ma), len(returns)), ma, linewidth=2, color="#4b8bf5")
    ax.set_title("(a) PPO learns the navigation task")
    ax.set_xlabel("episode"); ax.set_ylabel("return"); ax.grid(alpha=0.3)

    # (0,1) algorithm comparison (mean over seeds)
    ax = axes[0, 1]
    colors = {"PPO": "#4b8bf5", "A2C": "#35c26b", "DQN": "#e0883b", "RANDOM": "#999999"}
    for name in ["PPO", "A2C", "DQN", "RANDOM"]:
        algo_dir = Path("models/compare") / name
        if not algo_dir.exists():
            continue
        curves = []
        for mon in _seed_monitors(algo_dir):
            r = _read_monitor(mon)
            if len(r) < 2:
                continue
            rs = _resample(moving_average(r, window=min(50, len(r))), 200)
            if rs is not None:
                curves.append(rs)
        if curves:
            m = np.vstack(curves).mean(axis=0)
            xq = np.linspace(0, 1, 200)
            ax.plot(xq, m, "--" if name == "RANDOM" else "-", linewidth=2,
                    label=name, color=colors[name])
    ax.set_title("(b) RL algorithm comparison")
    ax.set_xlabel("training progress"); ax.set_ylabel("return (MA 50)")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

    # (1,0) real-browser eval: static vs healing across sites
    ax = axes[1, 0]
    files = sorted(_glob.glob(str(results_dir / "eval_*.json")))
    rows = [json.loads(Path(f).read_text()) for f in files]
    if rows:
        labels = [f"{r['site'][:6]}\n{r['strategy']}" for r in rows]
        task = [r.get("task_success_rate", 0.0) for r in rows]
        rec = [0.0 if r.get("recovery_success_rate") != r.get("recovery_success_rate")
               else r.get("recovery_success_rate", 0.0) for r in rows]
        x = range(len(labels)); w = 0.38
        ax.bar([i - w / 2 for i in x], task, width=w, label="task success", color="#4b8bf5")
        ax.bar([i + w / 2 for i in x], rec, width=w, label="recovery", color="#e0883b")
        ax.set_xticks(list(x)); ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylim(0, 1.05); ax.legend(fontsize=9)
    ax.set_title("(c) Real-browser: static breaks, healing recovers")
    ax.set_ylabel("rate"); ax.grid(axis="y", alpha=0.3)

    # (1,1) heal accuracy: learned vs heuristic
    ax = axes[1, 1]
    hp = results_dir / "heal_accuracy.json"
    if hp.exists():
        d = json.loads(hp.read_text())
        vals = [d["dqn_heal_accuracy"], d["heuristic_accuracy"]]
        bars = ax.bar(["DQN heal", "Heuristic"], vals, color=["#e0883b", "#999999"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center")
        ax.set_ylim(0, 1.08)
    ax.set_title("(d) Locator healing accuracy (synthetic)")
    ax.set_ylabel("accuracy"); ax.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = results_dir / "summary.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}")


def plot_ablation(results_dir: Path):
    """Bar chart comparing success rate and convergence across ablation conditions.

    Reads results/ablation_{condition}_{seed}.json files written by run_ablations.py.
    Groups by condition, computes mean ± std over seeds.
    Also writes results/ablation_table.csv for easy paper table copy-paste.
    """
    import csv as _csv
    files = sorted(results_dir.glob("ablation_*.json"))
    if not files:
        print("[skip] no ablation_*.json files (run scripts/run_ablations.py)")
        return

    from collections import defaultdict
    by_condition = defaultdict(list)
    for f in files:
        # filename: ablation_{condition}_{seed}.json
        stem = f.stem  # e.g. ablation_base_42
        parts = stem.split("_", 2)
        if len(parts) < 3:
            continue
        condition = parts[1]
        try:
            data = json.loads(f.read_text())
            by_condition[condition].append(data)
        except Exception:
            pass

    if not by_condition:
        print("[skip] ablation files present but couldn't parse any")
        return

    # Preferred display order
    order = ["base", "recurrent", "icm", "multitask", "all", "heuristic_only"]
    conditions = [c for c in order if c in by_condition]
    conditions += [c for c in by_condition if c not in order]

    means_sr, stds_sr = [], []
    means_conv, stds_conv = [], []
    table_rows = []

    for cond in conditions:
        records = by_condition[cond]
        sr_vals = [r.get("task_success_rate", 0.0) for r in records if r]
        conv_vals = [r.get("convergence_step", -1) for r in records if r]
        conv_vals = [v for v in conv_vals if v >= 0]
        m_sr = float(np.mean(sr_vals)) if sr_vals else 0.0
        s_sr = float(np.std(sr_vals)) if len(sr_vals) > 1 else 0.0
        m_conv = float(np.mean(conv_vals)) if conv_vals else float("nan")
        s_conv = float(np.std(conv_vals)) if len(conv_vals) > 1 else 0.0
        means_sr.append(m_sr); stds_sr.append(s_sr)
        means_conv.append(m_conv); stds_conv.append(s_conv)
        table_rows.append({
            "condition": cond, "n_seeds": len(records),
            "task_success_mean": round(m_sr, 3), "task_success_std": round(s_sr, 3),
            "convergence_step_mean": round(m_conv, 1) if not np.isnan(m_conv) else "n/a",
        })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Ablation Study — Contribution of Each Component", fontsize=13)

    x = np.arange(len(conditions))
    w = 0.6
    ax1.bar(x, means_sr, width=w, yerr=stds_sr, capsize=4,
            color="#4b8bf5", alpha=0.85, label="mean±std")
    ax1.set_xticks(x); ax1.set_xticklabels(conditions, rotation=20, ha="right", fontsize=9)
    ax1.set_ylim(0, 1.05); ax1.set_ylabel("task success rate"); ax1.set_title("(a) Success Rate")
    ax1.grid(axis="y", alpha=0.3)

    conv_finite = [v if not np.isnan(v) else 0 for v in means_conv]
    conv_err = [s if not np.isnan(means_conv[i]) else 0 for i, s in enumerate(stds_conv)]
    ax2.bar(x, conv_finite, width=w, yerr=conv_err, capsize=4,
            color="#35c26b", alpha=0.85)
    ax2.set_xticks(x); ax2.set_xticklabels(conditions, rotation=20, ha="right", fontsize=9)
    ax2.set_ylabel("convergence step"); ax2.set_title("(b) Convergence Speed (lower = faster)")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_png = results_dir / "ablation_comparison.png"
    fig.savefig(out_png, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out_png}")

    out_csv = results_dir / "ablation_table.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = _csv.DictWriter(fh, fieldnames=list(table_rows[0].keys()))
        writer.writeheader()
        writer.writerows(table_rows)
    print(f"-> {out_csv}")
    print("\n  Ablation table:")
    print(f"  {'condition':20s}  {'seeds':5s}  {'success':8s}  {'±':6s}  conv_step")
    for r in table_rows:
        print(f"  {r['condition']:20s}  {r['n_seeds']:5d}  "
              f"{r['task_success_mean']:8.3f}  {r['task_success_std']:<6.3f}  "
              f"{r['convergence_step_mean']}")


def main():
    cfg = load_config()
    results_dir = Path(cfg["eval"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    plot_learning_curve(cfg, results_dir)
    plot_algo_comparison(results_dir)
    plot_heal_comparison(results_dir)
    plot_eval_comparison(results_dir)
    plot_ablation(results_dir)
    plot_summary(results_dir)


if __name__ == "__main__":
    main()
