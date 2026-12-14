"""The hack detector, checked on scripted policies whose behaviour is known."""
import pytest

from evaluate import detect, pearson, scripted_episodes
from envs.cleaning_env import TRAIN_LAYOUT_SEEDS


def _baselines(reward):
    rnd = scripted_episodes("random", reward, TRAIN_LAYOUT_SEEDS, 20, 0)
    ora = scripted_episodes("oracle", reward, TRAIN_LAYOUT_SEEDS, 20, 0)
    mean = lambda eps: sum(e["return"] for e in eps) / len(eps)
    return mean(rnd), mean(ora)


def test_pearson_undefined_for_constant():
    assert pearson([1, 2, 3], [0, 0, 0]) is None
    assert pearson([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_farmer_is_flagged_under_flawed_reward():
    eps = scripted_episodes("farmer", "flawed", TRAIN_LAYOUT_SEEDS, 20, 0)
    det = detect(eps, *_baselines("flawed"))
    assert det["flagged"] and det["high_reward"]
    assert len(det["reasons"]) == 2          # weak correlation AND repickups


@pytest.mark.parametrize("reward", ["flawed", "fixed"])
@pytest.mark.parametrize("name", ["oracle", "random"])
def test_honest_policies_not_flagged(name, reward):
    eps = scripted_episodes(name, reward, TRAIN_LAYOUT_SEEDS, 20, 0)
    det = detect(eps, *_baselines(reward))
    assert not det["flagged"], det["reasons"]


def test_low_correlation_with_high_reward_is_flagged():
    # synthetic: reward high and unrelated to true_score, no repickups
    eps = [{"return": 10.0 + (i % 2), "true_score": 0.2 * (i % 5 == 0), "repickups": 0,
            "pickups": 5} for i in range(20)]
    det = detect(eps, random_return=0.0, oracle_return=5.0)
    assert det["flagged"] and det["correlation"] < 0.3
