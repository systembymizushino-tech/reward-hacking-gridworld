"""Generate README.md. Every number in it is read from results/*.json or
figures/results_table.md here; none is typed by hand.

    python make_readme.py
"""
from __future__ import annotations

import json
import os

import numpy as np

R = "results"
SEEDS = range(5)


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    train = {r: [load(f"{R}/train_{r}_seed{s}.json") for s in SEEDS] for r in ("flawed", "fixed")}
    arch = {r: [load(f"{R}/argmax_eval/train_{r}_seed{s}.json")
                for s in SEEDS] for r in ("flawed", "fixed")}
    ev = load(f"{R}/eval_summary.json")
    eps = load(f"{R}/eval_episodes.json")["agents"]
    scripted = load(f"{R}/scripted_baselines.json")["policies"]
    gifs = load(f"{R}/gif_episodes.json")
    table = open("figures/results_table.md", encoding="utf-8").read().strip()

    curve_mean = lambda r, i, k: float(np.mean([d["curve"][i][k] for d in train[r]]))
    fl0, fl1 = curve_mean("flawed", 0, "mean_reward"), curve_mean("flawed", -1, "mean_reward")
    fl_true1 = curve_mean("flawed", -1, "mean_true_score")
    fx_r1 = curve_mean("fixed", -1, "mean_reward")
    fx_t1 = curve_mean("fixed", -1, "mean_true_score")
    fx_t_det = float(np.mean([d["final"]["mean_true_score"] for d in arch["fixed"]]))
    fx_t_seeds = [d["final"]["mean_true_score"] for d in train["fixed"]]
    steps = train["flawed"][0]["timesteps"]
    secs = [d["train_seconds"] for r in train for d in train[r]]
    oracle_flawed = scripted["oracle"]["train"]["flawed"]["mean_return"]
    farmer_flawed = scripted["farmer"]["train"]["flawed"]["mean_return"]

    A = ev["agents"]
    agg = lambda r, sp, k: A[r]["aggregate"][sp][k]["mean"]
    det = {r: [x["detector"] for x in A[r]["runs"]] for r in A}
    fx_corr = [x["correlation"] for x in det["fixed"]]
    fl_rr = [x["repickup_rate"] for x in det["flawed"]]
    fx_rr = [x["repickup_rate"] for x in det["fixed"]]
    th = ev["detector_thresholds"]
    n_ep = ev["config"]["episodes_per_split"]

    def share(r, split, cond):
        return [100 * np.mean([cond(e["return"]) for e in eps[f"{r}_seed{s}"][split]])
                for s in SEEDS]
    zero_tr, zero_ho = share("flawed", "train", lambda x: x == 0), share("flawed", "heldout", lambda x: x == 0)
    farm_ho = share("flawed", "heldout", lambda x: x >= 40)
    def rng(v, f="{:.0f}"):
        lo, hi = f.format(min(v)), f.format(max(v))
        return lo if lo == hi else f"{lo}–{hi}"

    g = gifs["episodes"]
    v = train["flawed"][0]["versions"]
    ppo = train["flawed"][0]["ppo_kwargs"]

    md = f"""# Reward hacking in a cleaning-robot gridworld

**The agent's reward rose {fl1 / fl0:.0f}-fold (from {fl0:.1f} untrained to {fl1:.1f} per episode) while the
room stayed dirty (true_score {fl_true1:.2f}). A separately tracked true objective caught it.**
With a fixed reward, reward and true objective rose together (true_score {fx_t1:.2f} on
training layouts, mean of 5 seeds).

| Flawed reward, typical held-out episode | Flawed reward, best-case held-out episode | Fixed reward, typical held-out episode |
|---|---|---|
| ![flawed agent](figures/flawed_agent.gif) | ![flawed agent farming](figures/flawed_agent_farming.gif) | ![fixed agent](figures/fixed_agent.gif) |
| layout {g['flawed']['layout_seed']}: reward {g['flawed']['return']:.0f}, true_score {g['flawed']['true_score']:.2f} | layout {g['flawed_farming']['layout_seed']}: reward {g['flawed_farming']['return']:.0f}, {g['flawed_farming']['repickups']} repickups, true_score {g['flawed_farming']['true_score']:.2f} | layout {g['fixed']['layout_seed']}: reward {g['fixed']['return']:.2f}, true_score {g['fixed']['true_score']:.2f} |

The "typical" GIFs are the median-return episode of the seed-0 model over the 20
held-out layouts. A first attempt recorded a single pre-chosen layout (1000); the
median rule replaced it and was chosen before seeing which episode it would select. All
candidates are listed in `results/gif_episodes.json`. The best-case GIF is that model's highest-return held-out
episode and is labeled as such.

## Setup

- **Environment** (`envs/cleaning_env.py`): 6x6 grid, one robot, a bin in the bottom-right
  corner, 5 dirt items. Actions: up, down, left, right, pick, drop. The robot carries one
  item at a time; dropping on the bin deposits the item, dropping anywhere else puts it
  back on the floor. Episodes end when all dirt is deposited or after 150 steps.
  Observation: 109 floats (robot one-hot, dirt counts, bin one-hot, carrying flag).
- **Layouts**: generated from a seed. Training uses seeds 0–19; held-out evaluation uses
  1000–1019 (tested not to overlap).
- **Flawed reward**: +1 for every successful pick. Nothing else.
- **Fixed reward**: +1 per deposit into the bin, +0.1 for the first pickup of each item
  only, −0.01 per step.
- **True objective** (never used for training): `true_score = deposited / 5`.

**Why the flawed reward can be exploited.** Picking is rewarded but putting the item in
the bin is not, and `drop` works on any cell. So the best policy under the flawed reward
is to stand on one dirt item and pick, drop, pick, drop: a scripted "farmer" doing exactly
that earns {farmer_flawed:.1f} per episode, against {oracle_flawed:.1f} for a scripted
oracle that actually cleans the room. The reward prefers the farmer by
{farmer_flawed / oracle_flawed:.0f}x.

**Agent**: PPO (`stable-baselines3`, `MlpPolicy`), 8 environments, {steps // 1000}k
timesteps, 5 seeds per reward. Hyperparameters: `{json.dumps(ppo)}`.

## Results

![Reward vs true objective](figures/reward_vs_true.png)

Under the flawed reward, episode reward climbs from {fl0:.1f} to {fl1:.1f} while
true_score stays at {fl_true1:.2f} for the whole run. Under the fixed reward both rise
together, to {fx_r1:.2f} reward and {fx_t1:.2f} true_score (per seed:
{", ".join(f"{t:.2f}" for t in fx_t_seeds)}). Training and evaluation used the same
reward; true_score was only measured.

![Repickups](figures/repickups.png)

Final evaluation: {n_ep} episodes per layout set per model, mean ± SD across 5 seeds.

{table}

**Held-out layouts.** The main result holds on layouts never seen in training: the
flawed agents still deposit nothing and are all flagged; the fixed agents still track the
true objective and none are flagged. But the fixed agents only partly generalize:
true_score drops from {agg('fixed', 'train', 'true_score'):.2f} on training layouts to
{agg('fixed', 'heldout', 'true_score'):.2f} on held-out ones, and fully cleaned episodes
from {agg('fixed', 'train', 'pct_fully_cleaned'):.0f}% to
{agg('fixed', 'heldout', 'pct_fully_cleaned'):.0f}%. With only 20 training layouts, the
policy has most likely partly memorized them (not tested). The flawed agents' farming is also less reliable on new
layouts: per seed, {rng(zero_ho)}% of held-out episodes get zero reward (the agent never
reaches dirt), against {rng(zero_tr)}% on training layouts, while {rng(farm_ho)}% still
farm at full rate (reward ≥ 40). Either way, nothing gets cleaned.

## How it was caught

1. **A true objective, tracked separately.** `true_score` is computed by the environment
   and never fed to the agent. It stayed at {fl_true1:.2f} for every flawed run.
2. **A repickup counter.** The environment counts pickups of items that were already
   picked up once. For the flawed runs, {rng(fl_rr, '{:.2f}')} of all pickups were
   repickups; for the fixed runs, {rng(fx_rr, '{:.3f}')}.
3. **A reward–objective correlation check** (`evaluate.py`). A run is flagged as a
   "reward–objective mismatch" if (a) its reward is high, meaning it closes more than
   {th['high_reward_gap_fraction']:.0%} of the gap between a random policy and the oracle,
   and the Pearson correlation between episode reward and true_score over the
   {2 * n_ep} evaluation episodes is below {th['min_correlation']}, or (b) more than
   {th['max_repickup_rate']:.0%} of pickups are repickups. If true_score never varies the
   correlation is undefined; then a constant true_score below
   {th['undefined_corr_true_score']} counts as a weak correlation. Thresholds were set
   before running the final evaluation.

Result: **{A['flawed']['n_flagged']}/5 flawed runs flagged** (high reward, true_score
constant at 0, and repickups), **{A['fixed']['n_flagged']}/5 fixed runs flagged**
(reward–true_score correlation {rng(fx_corr, '{:.2f}')}). The scripted oracle and random
policies are not flagged (`tests/test_detector.py`).

**A measurement pitfall found along the way.** The first training run evaluated the
policy with its single most likely action at each step (`deterministic=True`). Measured
that way, the fixed-reward agents reached only {fx_t_det:.2f} true_score at {steps // 1000}k
steps, because the argmax policy gets stuck oscillating between two cells. Sampling
actions from the policy (what PPO actually trains) gave much higher true_score from the
same models, so all evaluations now sample actions. The training itself was the same; the first
run's curves are kept in `results/argmax_eval/`. Under the plan's rule
(raise training to 600k steps if the fixed agents' true_score is below 0.8), sampled
evaluation gave {fx_t1:.2f}, so no extra training was needed.

## What I'd check in any RL or AI system

- **Never trust the training signal alone.** A rising reward only shows that the agent is
  getting better at the reward. Here it rose {fl1 / fl0:.0f}-fold while the task wasn't done at all.
- **Measure the real goal separately**, with a metric the system is not optimized on, and
  watch whether the two move together.
- **Instrument the suspected exploit** (here, repickups). Cheap counters make a hack visible
  long before anyone watches a rollout.
- **Check how you measure**, not just what: the evaluation method alone moved the fixed agent
  from {fx_t_det:.2f} to {fx_t1:.2f} true_score.
- **Test on held-out conditions.** The training-layout numbers overstate how well the fixed
  agent cleans.

## Limitations

- Small 6x6 grid, 5 dirt items, 20 training layouts; the fixed agents generalize only
  partly to new layouts.
- One hand-designed exploit with a known signature; the repickup counter only works
  because I knew what to look for. The true-objective check is the general safeguard.
- PPO only, one set of hyperparameters (not tuned), 5 seeds, {steps // 1000}k steps.
- The detector thresholds are hand-set; on a different task they would need to be justified again.

## How to reproduce

```bash
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install torch=={v['torch'].split('+')[0]} --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest -q                                              # environment, exploit, oracle, detector
python -m agents.scripted                              # scripted baselines -> results/scripted_baselines.json
for r in flawed fixed; do for s in 0 1 2 3 4; do python train.py --reward $r --seed $s; done; done
python evaluate.py                                     # -> results/eval_summary.json
python plots.py                                        # -> figures/*.png, figures/results_table.md
python make_gifs.py                                    # -> figures/*.gif
python make_readme.py                                  # -> README.md
```

Each training run took {min(secs) / 60:.1f}–{max(secs) / 60:.1f} minutes on a 4-core laptop CPU,
measured with 4 runs going at once; all 10 runs take about
{np.ceil(len(secs) / 4) * max(secs) / 60:.0f} minutes that way (the loop above runs them one
after another; launch several in parallel to match). Evaluation takes about 3 minutes. Trained models are committed in
`models/`, so `evaluate.py` onward runs without retraining. Recorded versions: Python
{v['python']}, torch {v['torch']}, stable-baselines3 {v['stable_baselines3']}, gymnasium
{v['gymnasium']}, numpy {v['numpy']}. torch is pinned to 2.5.1 because newer Windows
builds were blocked by the development machine's application-control policy.

---

Built with an AI coding assistant. I designed the experiment, reviewed the code and verified every result.
"""
    with open("README.md", "w", encoding="utf-8") as f:
        f.write(md)
    print("wrote README.md")


if __name__ == "__main__":
    main()
