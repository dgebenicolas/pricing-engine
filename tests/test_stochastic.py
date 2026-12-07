import numpy as np
import pytest

from pricing_engine.analysis.esg import IndependentLognormal
from pricing_engine.analysis.profit_test import npv
from pricing_engine.analysis.stochastic import (
    cte, run_stochastic, stochastic_table, summarize, var,
)
from pricing_engine.assumptions.basis import Basis
from pricing_engine.config_loader import config_path
from pricing_engine.engine.projection import run
from pricing_engine.engine.reserves import FPTReserve, NetPremiumReserve
from pricing_engine.model_point import ModelPoint
from pricing_engine.products.term_life import TermLife
from pricing_engine.products.whole_life import WholeLife

R = 0.10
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


# --- runner and table: the two validated DHW runs, NPV at r = 10% ---

def basis(name):
    return Basis.from_yaml(config_path(f"bases/{name}.yaml"))


def make_case(product, mp_file, reserve_method, reserve, profit):
    mp = ModelPoint.from_yaml(config_path(f"model_points/{mp_file}.yaml"))
    res, prof = basis(reserve), basis(profit)
    evaluate = lambda b: npv(run(mp, product, reserve_method, res, b), R)
    n_years = len(run(mp, product, reserve_method, res, prof)) - 1   # ledger rows t = 0..n
    return evaluate, prof, n_years


WL = make_case(WholeLife.from_yaml(config_path("products/whole_life_dhw.yaml")),
               "wl_dhw", FPTReserve(), "wl_reserve", "wl_profit")
TERM = make_case(TermLife(), "term_dhw", NetPremiumReserve(), "term_reserve", "term_profit")


def paths(prof, n_years, n, sigma, seed=42):
    return IndependentLognormal(prof.interest.rate, sigma).generate(n, n_years, seed)


@pytest.mark.parametrize("case", [WL, TERM], ids=["whole_life", "term"])
def test_zero_sigma_reproduces_deterministic(case):
    evaluate, prof, n_years = case
    values = run_stochastic(evaluate, prof, paths(prof, n_years, 5, sigma=0.0))
    np.testing.assert_allclose(values, evaluate(prof), rtol=0, atol=1e-9)


def test_exact_mean_whole_life():
    # NPV is linear in each year's rate (reserves, decrements, RDR fixed),
    # so E[NPV] = NPV at the mean rate.
    evaluate, prof, n_years = WL
    values = run_stochastic(evaluate, prof, paths(prof, n_years, 10_000, sigma=0.014))
    se = values.std(ddof=1) / np.sqrt(values.size)
    assert abs(values.mean() - evaluate(prof)) < 3 * se


def test_common_random_numbers():
    evaluate, prof, n_years = TERM
    T = stochastic_table(evaluate, prof, paths(prof, n_years, 200, sigma=0.014),
                         {"mortality": 1.0})
    assert list(T.columns) == ["scenario", "mean", "sd", "p_loss", "var", "cte"]
    assert list(T.scenario) == ["Deterministic base", "Stochastic base", "mortality x1.0"]
    cols = ["mean", "sd", "p_loss", "var", "cte"]
    assert T.loc[2, cols].tolist() == T.loc[1, cols].tolist()
    assert T.loc[0, "mean"] == pytest.approx(74.13, abs=0.01)
    assert T.loc[0, ["sd", "p_loss", "var", "cte"]].isna().all()


def test_nonfinite_rejected():
    evaluate, prof, n_years = TERM
    calls = iter(range(10))
    flaky = lambda b: np.nan if next(calls) % 3 == 0 else evaluate(b)
    with pytest.raises(ValueError, match="4 of 10"):
        run_stochastic(flaky, prof, paths(prof, n_years, 10, sigma=0.014))


def test_interest_stress_rejected():
    evaluate, prof, n_years = TERM
    with pytest.raises(ValueError, match="interest"):
        stochastic_table(evaluate, prof, paths(prof, n_years, 5, sigma=0.014),
                         {"interest": 0.01})
