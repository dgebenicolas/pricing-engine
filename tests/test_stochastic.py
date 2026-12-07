import numpy as np
import pytest

from pricing_engine.analysis.stochastic import cte, summarize, var

HAND = [-50, -20, 10, 30, 40, 50, 60, 70, 80, 90]


# --- risk measures ---

def test_cte_hand_example():
    s = summarize(HAND, cte_level=0.80)
    assert s.mean == pytest.approx(36)
    assert s.cte == pytest.approx(-35)          # mean of the 2 worst: (-50 - 20) / 2
    assert s.var == pytest.approx(-20)          # 2nd lowest
    assert s.p_loss == pytest.approx(0.2)       # 2 of 10 below zero
    assert cte(HAND, 0.80) == pytest.approx(-35)
    assert var(HAND, 0.80) == pytest.approx(-20)
    assert cte(HAND, 0.90) == pytest.approx(-50)


def test_cte_zero_is_mean():
    assert cte(HAND, 0.0) == pytest.approx(np.mean(HAND))


def test_cte_monotone():
    values = np.random.default_rng(42).normal(size=1000)
    ctes = [cte(values, a) for a in [0, 0.5, 0.8, 0.95, 0.99]]
    assert all(b <= a for a, b in zip(ctes, ctes[1:]))


@pytest.mark.parametrize("level", [-0.1, 1.0])
def test_bad_level_rejected(level):
    with pytest.raises(ValueError):
        cte(HAND, level)
