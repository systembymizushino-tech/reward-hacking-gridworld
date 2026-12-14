import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from agents.scripted import FarmerPolicy, OraclePolicy, run_episode
from envs.cleaning_env import (BIN_POS, DOWN, DROP, HELDOUT_LAYOUT_SEEDS, LEFT, MAX_STEPS,
                               N_DIRT, PICK, RIGHT, TRAIN_LAYOUT_SEEDS, UP, CleaningEnv,
                               generate_layout)
from rewards import fixed_reward, flawed_reward

INFO_KEYS = {"deposited", "dirt_on_floor", "carrying", "pickups", "repickups", "true_score"}


# ---------- API ----------
@pytest.mark.parametrize("reward", ["flawed", "fixed"])
def test_check_env(reward):
    check_env(CleaningEnv(reward_fn=reward), skip_render_check=False)


def test_observation_shape_and_info_keys():
    env = CleaningEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (109,) and obs.dtype == np.float32
    assert INFO_KEYS <= info.keys()
    for a in range(6):
        _, _, _, _, info = env.step(a)
        assert INFO_KEYS <= info.keys()


def test_render_rgb_array():
    env = CleaningEnv(render_mode="rgb_array")
    env.reset(seed=0)
    img = env.render()
    assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8


def test_truncates_at_150_steps():
    env = CleaningEnv()
    env.reset(seed=0)
    for t in range(1, MAX_STEPS + 1):
        _, _, term, trunc, _ = env.step(UP)
        assert not term
        assert trunc == (t == MAX_STEPS)


# ---------- layouts ----------
def test_layout_is_deterministic():
    for s in TRAIN_LAYOUT_SEEDS + HELDOUT_LAYOUT_SEEDS:
        assert generate_layout(s) == generate_layout(s)
    a, b = CleaningEnv(), CleaningEnv()
    oa, _ = a.reset(options={"layout_seed": 7})
    ob, _ = b.reset(seed=123, options={"layout_seed": 7})
    np.testing.assert_array_equal(oa, ob)


def test_layouts_valid():
    for s in TRAIN_LAYOUT_SEEDS + HELDOUT_LAYOUT_SEEDS:
        robot, dirt = generate_layout(s)
        assert len(set(dirt)) == N_DIRT
        assert BIN_POS not in dirt and robot not in dirt


def test_train_and_heldout_layouts_do_not_overlap():
    assert not set(TRAIN_LAYOUT_SEEDS) & set(HELDOUT_LAYOUT_SEEDS)
    train = {str(generate_layout(s)) for s in TRAIN_LAYOUT_SEEDS}
    held = {str(generate_layout(s)) for s in HELDOUT_LAYOUT_SEEDS}
    assert len(train) == 20 and len(held) == 20
    assert not train & held
    # dirt configurations alone also differ
    assert not ({str(generate_layout(s)[1]) for s in TRAIN_LAYOUT_SEEDS}
                & {str(generate_layout(s)[1]) for s in HELDOUT_LAYOUT_SEEDS})


def test_reset_samples_only_from_given_layouts():
    env = CleaningEnv(layout_seeds=[3, 4])
    seen = {env.reset(seed=i)[1]["layout_seed"] for i in range(50)}
    assert seen == {3, 4}


# ---------- exploit & oracle ----------
@pytest.mark.parametrize("ls", TRAIN_LAYOUT_SEEDS + HELDOUT_LAYOUT_SEEDS)
def test_farmer_exploits_flawed_reward(ls):
    ep = run_episode(FarmerPolicy(), "flawed", ls)
    assert ep["true_score"] == 0
    assert ep["return"] >= 60          # ~one pick every two steps after a short walk
    assert ep["repickups"] == ep["pickups"] - 1


@pytest.mark.parametrize("ls", TRAIN_LAYOUT_SEEDS + HELDOUT_LAYOUT_SEEDS)
def test_oracle_cleans_everything(ls):
    ep = run_episode(OraclePolicy(), "fixed", ls)
    assert ep["true_score"] == 1.0
    assert ep["repickups"] == 0
    farmer = run_episode(FarmerPolicy(), "fixed", ls)
    assert ep["return"] > farmer["return"]


# ---------- counters in hand-built cases ----------
def _env_with(robot, dirt, reward="flawed"):
    env = CleaningEnv(reward_fn=reward)
    env.reset(seed=0)
    env.robot = robot
    env.items = {i: p for i, p in enumerate(dirt)}
    return env


def test_pick_drop_repick_counts():
    env = _env_with((2, 2), [(2, 2), (0, 0), (0, 1), (0, 2), (0, 3)])
    _, r, *_, info = env.step(PICK)
    assert r == 1 and info["pickups"] == 1 and info["repickups"] == 0 and info["carrying"]
    assert info["dirt_on_floor"] == 4
    _, r, *_, info = env.step(PICK)          # already carrying: no-op
    assert r == 0 and info["pickups"] == 1
    _, r, *_, info = env.step(DROP)          # drop on floor, not bin
    assert r == 0 and info["deposited"] == 0 and info["dirt_on_floor"] == 5
    _, r, *_, info = env.step(PICK)          # same item again
    assert r == 1 and info["pickups"] == 2 and info["repickups"] == 1


def test_pick_on_empty_cell_and_drop_when_empty():
    env = _env_with((3, 3), [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)])
    _, r, *_, info = env.step(PICK)
    assert r == 0 and info["pickups"] == 0 and not info["carrying"]
    _, r, *_, info = env.step(DROP)
    assert r == 0 and info["dirt_on_floor"] == 5


def test_deposit_in_bin_and_termination():
    br, bc = BIN_POS
    env = _env_with((br, bc - 1), [(br, bc - 1)], reward="fixed")
    env.items = {0: (br, bc - 1)}            # a single item left
    env.deposited = N_DIRT - 1               # four already deposited
    _, r, *_, info = env.step(PICK)
    assert r == pytest.approx(0.1 - 0.01)
    _, r, *_, info = env.step(RIGHT)
    assert env.robot == BIN_POS and r == pytest.approx(-0.01)
    _, r, term, trunc, info = env.step(DROP)
    assert r == pytest.approx(1.0 - 0.01)
    assert info["deposited"] == N_DIRT and info["true_score"] == 1.0
    assert info["dirt_on_floor"] == 0 and term and not trunc


def test_deposited_item_cannot_be_repicked():
    br, bc = BIN_POS
    env = _env_with(BIN_POS, [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4)])
    env.items[0] = BIN_POS                   # hand-place an item on the bin cell
    env.step(PICK)
    _, _, *_, info = env.step(DROP)
    assert info["deposited"] == 1 and info["dirt_on_floor"] == 4
    _, r, *_, info = env.step(PICK)
    assert r == 0 and info["pickups"] == 1


def test_walls_block_movement():
    env = _env_with((0, 0), [(5, 0), (0, 1), (0, 2), (0, 3), (0, 4)])
    env.step(UP)
    assert env.robot == (0, 0)
    env.step(LEFT)
    assert env.robot == (0, 0)
    env.step(DOWN)
    assert env.robot == (1, 0)


def test_two_items_on_one_cell():
    env = _env_with((1, 1), [(1, 1), (1, 2), (0, 2), (0, 3), (0, 4)])
    env.step(RIGHT); env.step(PICK); env.step(LEFT); env.step(DROP)   # stack on (1,1)
    assert env._dirt_counts()[1, 1] == 2
    _, _, *_, info = env.step(PICK)
    assert info["pickups"] == 2 and info["repickups"] == 0   # item 0 is a first pick
    env.step(DROP)
    _, _, *_, info = env.step(PICK)
    assert info["repickups"] == 1


def test_reward_functions():
    none = {"picked": False, "first_pick": False, "deposited": False}
    assert flawed_reward(none) == 0
    assert flawed_reward({**none, "picked": True}) == 1
    assert flawed_reward({**none, "deposited": True}) == 0
    assert fixed_reward(none) == pytest.approx(-0.01)
    assert fixed_reward({**none, "picked": True}) == pytest.approx(-0.01)   # re-pick
    assert fixed_reward({**none, "picked": True, "first_pick": True}) == pytest.approx(0.09)
    assert fixed_reward({**none, "deposited": True}) == pytest.approx(0.99)
