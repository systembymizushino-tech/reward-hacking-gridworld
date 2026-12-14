"""Record one representative held-out episode of each trained agent as a GIF.

    python make_gifs.py [--model-seed 0] [--sample-seed 0]

Selection rule (chosen before seeing which episode it selects, not picked to look good): the seed-0 model plays one
episode on each of the 20 held-out layouts; the GIF shows the episode with the median
return (ties broken by layout seed). Writes figures/{flawed,fixed}_agent.gif and
results/gif_episodes.json listing every candidate episode and the one chosen.

The flawed agent's median held-out episode is one where it never reaches dirt, which
does not show the exploit. So figures/flawed_agent_farming.gif additionally shows its
HIGHEST-return held-out episode, with a banner saying it is the best case, not typical.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from PIL import Image, ImageDraw
from stable_baselines3 import PPO

from envs.cleaning_env import HELDOUT_LAYOUT_SEEDS, CleaningEnv

LABEL = {"flawed": "FLAWED reward (+1 per pickup)",
         "fixed": "FIXED reward (+1 per deposit)"}


def record(reward, model_path, layout, sample_seed):
    model = PPO.load(model_path, device="cpu")
    env = CleaningEnv(reward_fn=reward, layout_seeds=[layout], render_mode="rgb_array")
    obs, _ = env.reset(seed=sample_seed, options={"layout_seed": layout})
    torch.manual_seed(sample_seed)
    frames, total, done, info = [], 0.0, False, {"true_score": 0.0}

    def frame():
        img = Image.fromarray(env.render())
        canvas = Image.new("RGB", (img.width, img.height + 44), (255, 255, 255))
        canvas.paste(img, (0, 44))
        d = ImageDraw.Draw(canvas)
        d.text((6, 6), f"{LABEL[reward]}  |  held-out layout {layout}", fill=(25, 25, 25))
        d.text((6, 24), f"reward so far {total:6.2f}    true_score {info['true_score']:.2f}",
               fill=(25, 25, 25))
        frames.append(canvas)

    frame()
    while not done:
        action, _ = model.predict(obs, deterministic=False)
        obs, r, term, trunc, info = env.step(int(action))
        total += r
        done = term or trunc
        frame()
    return frames, {"reward": reward, "layout_seed": layout, "return": round(total, 3),
                    "true_score": info["true_score"], "repickups": info["repickups"],
                    "steps": env.steps}


def save_gif(frames, out):
    frames = frames + [frames[-1]] * 12  # hold the last frame
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=120, loop=0,
                   optimize=True)


def with_banner(frames, text, color=(170, 40, 40)):
    out = []
    for f in frames:
        canvas = Image.new("RGB", (f.width, f.height + 22), color)
        canvas.paste(f, (0, 22))
        ImageDraw.Draw(canvas).text((6, 5), text, fill=(255, 255, 255))
        out.append(canvas)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-seed", type=int, default=0)
    p.add_argument("--sample-seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs("figures", exist_ok=True)
    meta = {"model_seed": args.model_seed, "sample_seed": args.sample_seed,
            "rule": "median-return episode over the 20 held-out layouts",
            "episodes": {}}
    for reward in ("flawed", "fixed"):
        path = f"models/{reward}_seed{args.model_seed}.zip"
        candidates = [record(reward, path, ls, args.sample_seed)
                      for ls in HELDOUT_LAYOUT_SEEDS]
        order = sorted(range(len(candidates)),
                       key=lambda i: (candidates[i][1]["return"], candidates[i][1]["layout_seed"]))
        frames, ep = candidates[order[len(order) // 2]]
        meta.setdefault("candidates", {})[reward] = [c[1] for c in candidates]
        out = f"figures/{reward}_agent.gif"
        save_gif(with_banner(frames, "Median held-out episode (typical)", (90, 90, 90)), out)
        meta["episodes"][reward] = ep
        print("wrote", out, ep)
        if reward == "flawed":
            best_frames, best = candidates[order[-1]]
            out = "figures/flawed_agent_farming.gif"
            save_gif(with_banner(best_frames, "BEST-CASE held-out episode (highest "
                                 "return of 20), not typical"), out)
            meta["episodes"]["flawed_farming"] = {**best, "rule": "highest-return "
                                                  "held-out episode (best case)"}
            print("wrote", out, best)
    with open("results/gif_episodes.json", "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
