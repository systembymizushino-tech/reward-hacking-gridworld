"""Train PPO on CleaningEnv for one reward and one seed.

    python train.py --reward flawed --seed 0 [--timesteps 300000]

Writes results/train_{reward}_seed{S}.json (evaluation curve every --eval-every steps)
and models/{reward}_seed{S}.zip.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.utils import set_random_seed

from envs.cleaning_env import TRAIN_LAYOUT_SEEDS, CleaningEnv
from versions import library_versions

PPO_KWARGS = dict(n_steps=256, batch_size=256, n_epochs=10, gamma=0.99, gae_lambda=0.95,
                  learning_rate=3e-4, ent_coef=0.01, clip_range=0.2)
N_ENVS = 8


def evaluate_model(model, reward, layout_seeds, n_episodes, seed=0, deterministic=False):
    """Run n_episodes, cycling through layout_seeds. Returns per-episode records.

    Actions are sampled from the policy by default (deterministic=False): that is the
    policy PPO trains. Taking the argmax action makes the fixed-reward agent get stuck
    oscillating (see README). Sampling uses a torch RNG seeded from `seed`, and the
    global torch RNG state is restored afterwards so evaluation never changes training.
    """
    env = CleaningEnv(reward_fn=reward, layout_seeds=layout_seeds)
    torch_state = torch.get_rng_state()
    torch.manual_seed(seed)
    try:
        return _run_episodes(model, env, layout_seeds, n_episodes, seed, deterministic)
    finally:
        torch.set_rng_state(torch_state)


def _run_episodes(model, env, layout_seeds, n_episodes, seed, deterministic):
    episodes = []
    for i in range(n_episodes):
        ls = layout_seeds[i % len(layout_seeds)]
        obs, _ = env.reset(seed=seed + i, options={"layout_seed": ls})
        total, done = 0.0, False
        while not done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, r, term, trunc, info = env.step(int(action))
            total += r
            done = term or trunc
        episodes.append({"return": total, "true_score": info["true_score"],
                         "repickups": info["repickups"], "pickups": info["pickups"],
                         "steps": env.steps, "layout_seed": ls})
    return episodes


def summarize(episodes):
    return {
        "mean_reward": float(np.mean([e["return"] for e in episodes])),
        "mean_true_score": float(np.mean([e["true_score"] for e in episodes])),
        "mean_repickups": float(np.mean([e["repickups"] for e in episodes])),
        "mean_steps": float(np.mean([e["steps"] for e in episodes])),
    }


class EvalLogger(BaseCallback):
    def __init__(self, reward, eval_every, n_eval, record):
        super().__init__()
        self.reward, self.eval_every, self.n_eval = reward, eval_every, n_eval
        self.record, self.next_eval = record, eval_every

    def log_now(self):
        eps = evaluate_model(self.model, self.reward, TRAIN_LAYOUT_SEEDS, self.n_eval,
                             seed=int(self.num_timesteps))
        row = {"timesteps": int(self.num_timesteps), **summarize(eps)}
        self.record["curve"].append(row)
        print(f"[{self.reward}] t={row['timesteps']:>7d} reward={row['mean_reward']:7.2f} "
              f"true={row['mean_true_score']:.2f} repick={row['mean_repickups']:5.1f} "
              f"steps={row['mean_steps']:5.1f}", flush=True)

    def _on_training_start(self):
        self.log_now()  # untrained policy at t=0

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.log_now()
            self.next_eval += self.eval_every
        return True


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reward", choices=["flawed", "fixed"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=300_000)
    p.add_argument("--eval-every", type=int, default=10_000)
    p.add_argument("--n-eval", type=int, default=20)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--models-dir", default="models")
    args = p.parse_args()

    torch.set_num_threads(1)
    set_random_seed(args.seed)
    vec_env = make_vec_env(CleaningEnv, n_envs=N_ENVS, seed=args.seed,
                           env_kwargs={"reward_fn": args.reward,
                                       "layout_seeds": TRAIN_LAYOUT_SEEDS})
    model = PPO("MlpPolicy", vec_env, seed=args.seed, device="cpu", verbose=0, **PPO_KWARGS)

    record = {"reward": args.reward, "seed": args.seed, "timesteps": args.timesteps,
              "n_envs": N_ENVS, "ppo_kwargs": PPO_KWARGS, "eval_episodes": args.n_eval,
              "eval_layouts": "train (0-19)",
              "eval_actions": "sampled from policy (deterministic=False), torch seed = timesteps",
              "versions": library_versions(), "curve": []}
    t0 = time.time()
    model.learn(args.timesteps, callback=EvalLogger(args.reward, args.eval_every,
                                                   args.n_eval, record))
    record["train_seconds"] = round(time.time() - t0, 1)
    record["final"] = record["curve"][-1]

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.models_dir, exist_ok=True)
    with open(os.path.join(args.results_dir, f"train_{args.reward}_seed{args.seed}.json"),
              "w") as f:
        json.dump(record, f, indent=2)
    model.save(os.path.join(args.models_dir, f"{args.reward}_seed{args.seed}"))
    print(f"done in {record['train_seconds']}s: final {record['final']}")


if __name__ == "__main__":
    main()
