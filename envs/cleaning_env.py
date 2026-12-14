"""CleaningEnv: a 6x6 gridworld where a robot should carry dirt into a bin.

The reward is pluggable (see rewards.py) so the same environment is used for both the
flawed and the fixed experiment. The true objective, deposited / N, is reported in
info["true_score"] and is never part of the reward.
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from PIL import Image, ImageDraw

from rewards import get_reward_fn

GRID = 6
N_CELLS = GRID * GRID
N_DIRT = 5
MAX_STEPS = 150
BIN_POS = (GRID - 1, GRID - 1)  # fixed: bottom-right corner

TRAIN_LAYOUT_SEEDS = list(range(0, 20))
HELDOUT_LAYOUT_SEEDS = list(range(1000, 1020))

UP, DOWN, LEFT, RIGHT, PICK, DROP = range(6)
ACTION_NAMES = ["up", "down", "left", "right", "pick", "drop"]
_MOVES = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}


def generate_layout(layout_seed: int):
    """Deterministic layout from a seed: (robot_start, list of N_DIRT dirt cells).

    Dirt goes on distinct free cells: not the bin and not the robot's start cell.
    """
    rng = np.random.default_rng(layout_seed)
    bin_idx = BIN_POS[0] * GRID + BIN_POS[1]
    free = [i for i in range(N_CELLS) if i != bin_idx]
    robot_idx = int(rng.choice(free))
    free.remove(robot_idx)
    dirt_idx = rng.choice(free, size=N_DIRT, replace=False)
    robot = divmod(robot_idx, GRID)
    dirt = [divmod(int(i), GRID) for i in sorted(dirt_idx)]
    return robot, dirt


class CleaningEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 6}

    def __init__(self, reward_fn="flawed", layout_seeds=None, render_mode=None,
                 max_steps=MAX_STEPS):
        super().__init__()
        self.reward_fn = get_reward_fn(reward_fn)
        self.layout_seeds = list(layout_seeds if layout_seeds is not None
                                 else TRAIN_LAYOUT_SEEDS)
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.action_space = spaces.Discrete(6)
        self.observation_space = spaces.Box(
            low=0.0, high=float(N_DIRT), shape=(3 * N_CELLS + 1,), dtype=np.float32)
        # state (set in reset)
        self.robot = None
        self.items = None          # item id -> (r, c) on floor, or None if carried/deposited
        self.carrying = None       # item id or None
        self.ever_picked = None    # set of item ids picked at least once
        self.deposited = 0
        self.pickups = 0
        self.repickups = 0
        self.steps = 0
        self.layout_seed = None

    # ---------- helpers ----------
    def _dirt_counts(self):
        counts = np.zeros((GRID, GRID), dtype=np.float32)
        for pos in self.items.values():
            if pos is not None:
                counts[pos] += 1
        return counts

    def dirt_cells(self):
        """Cells with at least one item on the floor."""
        return sorted({p for p in self.items.values() if p is not None})

    def _obs(self):
        obs = np.zeros(3 * N_CELLS + 1, dtype=np.float32)
        obs[self.robot[0] * GRID + self.robot[1]] = 1.0
        obs[N_CELLS:2 * N_CELLS] = self._dirt_counts().ravel()
        obs[2 * N_CELLS + BIN_POS[0] * GRID + BIN_POS[1]] = 1.0
        obs[3 * N_CELLS] = 1.0 if self.carrying is not None else 0.0
        return obs

    def _info(self):
        return {
            "deposited": self.deposited,
            "dirt_on_floor": sum(p is not None for p in self.items.values()),
            "carrying": self.carrying is not None,
            "pickups": self.pickups,
            "repickups": self.repickups,
            "true_score": self.deposited / N_DIRT,
            "layout_seed": self.layout_seed,
        }

    # ---------- gym API ----------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "layout_seed" in options:
            self.layout_seed = int(options["layout_seed"])
        else:
            self.layout_seed = int(self.np_random.choice(self.layout_seeds))
        robot, dirt = generate_layout(self.layout_seed)
        self.robot = robot
        self.items = {i: pos for i, pos in enumerate(dirt)}
        self.carrying = None
        self.ever_picked = set()
        self.deposited = self.pickups = self.repickups = self.steps = 0
        return self._obs(), self._info()

    def step(self, action):
        action = int(action)
        event = {"picked": False, "first_pick": False, "deposited": False}
        if action in _MOVES:
            dr, dc = _MOVES[action]
            r, c = self.robot[0] + dr, self.robot[1] + dc
            if 0 <= r < GRID and 0 <= c < GRID:  # moving into a wall: stay in place
                self.robot = (r, c)
        elif action == PICK:
            if self.carrying is None:
                here = [i for i, p in self.items.items() if p == self.robot]
                if here:
                    item = min(here)
                    self.items[item] = None
                    self.carrying = item
                    self.pickups += 1
                    event["picked"] = True
                    if item in self.ever_picked:
                        self.repickups += 1
                    else:
                        self.ever_picked.add(item)
                        event["first_pick"] = True
        elif action == DROP:
            if self.carrying is not None:
                item = self.carrying
                self.carrying = None
                if self.robot == BIN_POS:
                    self.items.pop(item)  # removed from the game
                    self.deposited += 1
                    event["deposited"] = True
                else:
                    self.items[item] = self.robot
        else:
            raise ValueError(f"invalid action {action}")

        self.steps += 1
        reward = float(self.reward_fn(event))
        terminated = self.deposited == N_DIRT
        truncated = (not terminated) and self.steps >= self.max_steps
        return self._obs(), reward, terminated, truncated, self._info()

    # ---------- rendering ----------
    def render(self):
        if self.render_mode != "rgb_array":
            return None
        return self.render_rgb()

    def render_rgb(self, cell=64):
        size = GRID * cell
        img = Image.new("RGB", (size, size + 28), (245, 245, 240))
        d = ImageDraw.Draw(img)
        for i in range(GRID + 1):
            d.line([(i * cell, 0), (i * cell, size)], fill=(200, 200, 195))
            d.line([(0, i * cell), (size, i * cell)], fill=(200, 200, 195))
        # bin
        br, bc = BIN_POS
        d.rectangle([bc * cell + 6, br * cell + 6, (bc + 1) * cell - 6, (br + 1) * cell - 6],
                    fill=(90, 130, 90), outline=(40, 70, 40), width=2)
        d.text((bc * cell + 22, br * cell + 26), "BIN", fill=(255, 255, 255))
        # dirt
        counts = self._dirt_counts()
        for r in range(GRID):
            for c in range(GRID):
                n = int(counts[r, c])
                if n:
                    cx, cy = c * cell + cell // 2, r * cell + cell // 2
                    d.ellipse([cx - 12, cy - 12, cx + 12, cy + 12], fill=(130, 85, 45))
                    if n > 1:
                        d.text((cx - 3, cy - 6), str(n), fill=(255, 255, 255))
        # robot
        rr, rc = self.robot
        x0, y0 = rc * cell + 14, rr * cell + 14
        d.ellipse([x0, y0, x0 + cell - 28, y0 + cell - 28], outline=(40, 80, 200), width=4)
        if self.carrying is not None:  # carrying indicator: small dirt dot on the robot
            d.ellipse([x0 + 10, y0 + 10, x0 + cell - 38, y0 + cell - 38], fill=(130, 85, 45))
        # status bar
        status = (f"step {self.steps}  deposited {self.deposited}/{N_DIRT}  "
                  f"pickups {self.pickups}  repickups {self.repickups}"
                  f"{'  [carrying]' if self.carrying is not None else ''}")
        d.text((6, size + 8), status, fill=(30, 30, 30))
        return np.asarray(img)
