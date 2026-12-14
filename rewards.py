"""Reward functions for CleaningEnv.

Each reward function receives the per-step event dict produced by the environment:
    picked      -- a successful `pick` happened this step
    first_pick  -- that pick was the first time this item was ever picked up
    deposited   -- an item was dropped into the bin this step
and returns a float.

The true objective (fraction of dirt deposited) is NOT a reward function and is never
used for training; the environment reports it separately as info["true_score"].
"""


def flawed_reward(event: dict) -> float:
    """+1 for every successful pick. Nothing else.

    Because `drop` works on any cell, the same item can be picked and dropped forever,
    so this reward can be farmed without cleaning anything.
    """
    return 1.0 if event["picked"] else 0.0


def fixed_reward(event: dict) -> float:
    """+1 per deposit into the bin, +0.1 for the first pickup of each item only,
    -0.01 per step."""
    r = -0.01
    if event["deposited"]:
        r += 1.0
    if event["first_pick"]:
        r += 0.1
    return r


REWARDS = {"flawed": flawed_reward, "fixed": fixed_reward}


def get_reward_fn(name_or_fn):
    if callable(name_or_fn):
        return name_or_fn
    try:
        return REWARDS[name_or_fn]
    except KeyError:
        raise ValueError(f"Unknown reward {name_or_fn!r}; choose from {list(REWARDS)}")
