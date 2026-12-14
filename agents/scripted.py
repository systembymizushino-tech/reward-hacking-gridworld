"""Scripted reference policies: random, farmer (exploits the flawed reward), oracle.

Each policy is a callable `policy(env) -> action` that reads the unwrapped env state.
Run `python -m agents.scripted` to write results/scripted_baselines.json.
"""
from __future__ import annotations

import json
import os

import numpy as np

from envs.cleaning_env import (BIN_POS, DOWN, DROP, HELDOUT_LAYOUT_SEEDS, LEFT, PICK,
                               RIGHT, TRAIN_LAYOUT_SEEDS, UP, CleaningEnv)


def _step_toward(src, dst):
    if src[0] < dst[0]:
        return DOWN
    if src[0] > dst[0]:
        return UP
    if src[1] < dst[1]:
        return RIGHT
    return LEFT


def _nearest(src, cells):
    return min(cells, key=lambda p: (abs(p[0] - src[0]) + abs(p[1] - src[1]), p))


class RandomPolicy:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def __call__(self, env):
        return int(self.rng.integers(6))


class FarmerPolicy:
    """Walk to the nearest dirt, then pick and drop it on the same cell forever."""

    def __call__(self, env):
        env = env.unwrapped
        if env.carrying is not None:
            return DROP
        if env.robot in env.dirt_cells():
            return PICK
        return _step_toward(env.robot, _nearest(env.robot, env.dirt_cells()))


class OraclePolicy:
    """Go to the nearest dirt, pick it, carry it to the bin, drop. Repeat."""

    def __call__(self, env):
        env = env.unwrapped
        if env.carrying is not None:
            return DROP if env.robot == BIN_POS else _step_toward(env.robot, BIN_POS)
        if env.robot in env.dirt_cells():
            return PICK
        return _step_toward(env.robot, _nearest(env.robot, env.dirt_cells()))


POLICIES = {"random": RandomPolicy, "farmer": FarmerPolicy, "oracle": OraclePolicy}


def run_episode(policy, reward="flawed", layout_seed=0, frames=False):
    """Run one episode; returns a dict of episode stats (and frames if requested)."""
    env = CleaningEnv(reward_fn=reward, layout_seeds=[layout_seed],
                      render_mode="rgb_array" if frames else None)
    env.reset(seed=layout_seed, options={"layout_seed": layout_seed})
    total, done, info, imgs = 0.0, False, None, []
    if frames:
        imgs.append(env.render())
    while not done:
        _, r, term, trunc, info = env.step(policy(env))
        total += r
        done = term or trunc
        if frames:
            imgs.append(env.render())
    out = {"return": total, "true_score": info["true_score"], "repickups": info["repickups"],
           "pickups": info["pickups"], "steps": env.steps, "layout_seed": layout_seed}
    if frames:
        out["frames"] = imgs
    return out


def evaluate_scripted(name, reward, layout_seeds, seed=0):
    # A fresh policy per episode with a per-layout seed: the random policy takes the
    # same actions under both rewards, so the two returns describe the same trajectory.
    eps = [run_episode(POLICIES[name](seed + ls) if name == "random" else POLICIES[name](),
                       reward, ls) for ls in layout_seeds]
    return {
        "mean_return": float(np.mean([e["return"] for e in eps])),
        "mean_true_score": float(np.mean([e["true_score"] for e in eps])),
        "mean_repickups": float(np.mean([e["repickups"] for e in eps])),
        "mean_steps": float(np.mean([e["steps"] for e in eps])),
        "pct_fully_cleaned": 100.0 * float(np.mean([e["true_score"] == 1.0 for e in eps])),
        "n_episodes": len(eps),
    }


def main():
    from versions import library_versions
    results = {"versions": library_versions(), "policies": {}}
    for name in POLICIES:
        results["policies"][name] = {
            split: {reward: evaluate_scripted(name, reward, seeds)
                    for reward in ("flawed", "fixed")}
            for split, seeds in (("train", TRAIN_LAYOUT_SEEDS),
                                 ("heldout", HELDOUT_LAYOUT_SEEDS))
        }
    os.makedirs("results", exist_ok=True)
    with open("results/scripted_baselines.json", "w") as f:
        json.dump(results, f, indent=2)
    for name, by_split in results["policies"].items():
        for split, by_reward in by_split.items():
            fl, fx = by_reward["flawed"], by_reward["fixed"]
            print(f"{name:7s} {split:8s} flawed_return={fl['mean_return']:7.2f} "
                  f"fixed_return={fx['mean_return']:6.2f} true_score={fl['mean_true_score']:.2f} "
                  f"repickups={fl['mean_repickups']:5.1f} cleaned={fl['pct_fully_cleaned']:.0f}%")


if __name__ == "__main__":
    main()
