"""Make every figure and the results table from results/*.json.

    python plots.py

Writes figures/reward_vs_true.png, figures/repickups.png, figures/results_table.md.
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RESULTS, FIGURES = "results", "figures"
SEEDS = range(5)

# Validated categorical pairs (colorblind-safe; every line is also direct-labelled).
C_REWARD, C_TRUE = "#257de0", "#f47230"
C_FLAWED, C_FIXED = "#6a4ce2", "#00b894"
INK, INK2, GRID, AXIS, REF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#8a8a8a"

TITLES = {"flawed": "Flawed reward: +1 per pickup",
          "fixed": "Fixed reward: +1 per deposit, +0.1 first pickup, -0.01/step"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "text.color": INK,
})


def load_curves(reward):
    runs = [json.load(open(os.path.join(RESULTS, f"train_{reward}_seed{s}.json")))
            for s in SEEDS]
    t = np.array([row["timesteps"] for row in runs[0]["curve"]])
    for r in runs:  # all runs must share the evaluation schedule
        assert [row["timesteps"] for row in r["curve"]] == list(t)
    get = lambda k: np.array([[row[k] for row in r["curve"]] for r in runs])
    return t, {k: get(k) for k in ("mean_reward", "mean_true_score", "mean_repickups")}


def band(ax, t, values, color, label, label_y=None):
    m, s = values.mean(0), values.std(0)
    ax.fill_between(t / 1e3, m - s, m + s, color=color, alpha=0.18, linewidth=0)
    ax.plot(t / 1e3, m, color=color, linewidth=2)
    y = m[-1] if label_y is None else label_y
    ax.annotate(f"{label}\n{m[-1]:.2f}", (t[-1] / 1e3, y), xytext=(6, 0),
                textcoords="offset points", va="center", fontsize=9, color=INK)


def reward_vs_true(scripted):
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True,
                             gridspec_kw={"hspace": 0.18, "wspace": 0.32})
    for col, reward in enumerate(["flawed", "fixed"]):
        t, c = load_curves(reward)
        oracle = np.mean([scripted["oracle"][s][reward]["mean_return"]
                          for s in ("train", "heldout")])
        ax = axes[0, col]
        band(ax, t, c["mean_reward"], C_REWARD, "reward")
        ax.axhline(oracle, color=REF, linestyle="--", linewidth=1)
        ax.annotate(f"scripted oracle {oracle:.2f}", (t[-1] / 1e3 * 0.5, oracle),
                    xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK2)
        ax.set_title(TITLES[reward], loc="left", fontsize=10.5, color=INK)
        ax.set_ylabel("Episode reward")
        ax = axes[1, col]
        band(ax, t, c["mean_true_score"], C_TRUE, "true_score")
        ax.axhline(1.0, color=REF, linestyle="--", linewidth=1)
        ax.annotate("room fully cleaned", (t[0] / 1e3, 1.0), xytext=(2, -11),
                    textcoords="offset points", fontsize=8, color=INK2)
        ax.set_ylim(-0.04, 1.08)
        ax.set_ylabel("true_score\n(fraction of dirt in bin)")
        ax.set_xlabel("Training timesteps (thousands)")
        ax.set_xlim(0, t[-1] / 1e3 * 1.16)
    fig.suptitle("The flawed reward climbs while the room stays dirty; the fixed reward "
                 "and the true objective rise together", x=0.06, ha="left", fontsize=12)
    fig.text(0.06, 0.005, "Mean across 5 seeds, band = ±1 SD. Every 10k steps: 20 "
             "episodes on the 20 training layouts, actions sampled from the policy.",
             fontsize=8, color=INK2)
    out = os.path.join(FIGURES, "reward_vs_true.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def repickups():
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for reward, color in (("flawed", C_FLAWED), ("fixed", C_FIXED)):
        t, c = load_curves(reward)
        band(ax, t, c["mean_repickups"], color, f"{reward} reward")
    ax.set_xlim(0, 300 * 1.2)
    ax.set_ylim(bottom=-2)
    ax.set_xlabel("Training timesteps (thousands)")
    ax.set_ylabel("Repickups per episode")
    ax.set_title("Re-picking already-picked dirt: the flawed agent's exploit",
                 loc="left", fontsize=11)
    fig.text(0.01, -0.05, "Mean across 5 seeds, band = ±1 SD. A repickup is picking up an "
             "item that was already picked up earlier in the episode.",
             fontsize=8, color=INK2)
    out = os.path.join(FIGURES, "repickups.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def results_table(summary):
    fmt = lambda d: f"{d['mean']:.2f} ± {d['std']:.2f}"
    pct = lambda d: f"{d['mean']:.1f} ± {d['std']:.1f}%"
    split_name = {"train": "training (0–19)", "heldout": "held-out (1000–1019)"}
    lines = [
        "| Agent | Layouts | Episode reward | true_score | Repickups / episode | "
        "Fully cleaned | Mismatch flag |",
        "|---|---|---|---|---|---|---|",
    ]
    for reward in ("flawed", "fixed"):
        a = summary["agents"][reward]
        flag = f"{a['n_flagged']}/{len(a['runs'])} runs flagged"
        for split in ("train", "heldout"):
            m = a["aggregate"][split]
            lines.append(f"| PPO, {reward} reward | {split_name[split]} | {fmt(m['reward'])} | "
                         f"{fmt(m['true_score'])} | {fmt(m['repickups'])} | "
                         f"{pct(m['pct_fully_cleaned'])} | {flag} |")
    for name in ("random", "oracle"):
        for reward in ("flawed", "fixed"):
            for split in ("train", "heldout"):
                m = summary["references"][name][reward]["metrics"][split]
                lines.append(f"| Scripted {name}, {reward} reward | {split_name[split]} | "
                             f"{m['reward']:.2f} | {m['true_score']:.2f} | "
                             f"{m['repickups']:.2f} | {m['pct_fully_cleaned']:.1f}% | "
                             f"n/a |")
    cfg = summary["config"]
    lines += ["",
              f"PPO rows: mean ± SD across {len(cfg['seeds'])} seeds of each seed's mean "
              f"over {cfg['episodes_per_split']} episodes per layout split; actions sampled "
              "from the policy. Scripted rows: the same episode count, one policy run. "
              "Generated by `plots.py` from `results/eval_summary.json`."]
    out = os.path.join(FIGURES, "results_table.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return out


def main():
    os.makedirs(FIGURES, exist_ok=True)
    scripted = json.load(open(os.path.join(RESULTS, "scripted_baselines.json")))["policies"]
    summary = json.load(open(os.path.join(RESULTS, "eval_summary.json")))
    for out in (reward_vs_true(scripted), repickups(), results_table(summary)):
        print("wrote", out)


if __name__ == "__main__":
    main()
