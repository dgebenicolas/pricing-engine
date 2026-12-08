"""Stochastic profit testing: one profit test per simulated rate path,
then risk measures on the spread of results (DHW Section 15.4).

Values are a metric (e.g. NPV), so higher is better and the "worst"
outcomes are the LOWEST values.

Only the profit basis interest is random. Reserves stay on the reserve
basis and the metric's risk discount rate is fixed: this module just
orchestrates evaluate() and summarises, it does no actuarial maths.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from pricing_engine.analysis.sensitivity import shock
from pricing_engine.assumptions.basis import Basis
from pricing_engine.assumptions.interest import RatesByYear


# --- runner ---

def with_rate_path(basis: Basis, path: ArrayLike) -> Basis:
    """Copy of the basis with its interest replaced by this path's rates
    (FlatRate -> RatesByYear): first rate for year 1, second for year 2, ...
    The stochastic sibling of shock().

    Mortality, lapse and expenses are unchanged. The path must cover the
    projection term: RatesByYear.rates(n) raises if it is shorter than n.
    """
    return replace(basis, interest=RatesByYear(tuple(float(r) for r in path)))


def run_stochastic(
    evaluate: Callable[[Basis], float],
    profit_basis: Basis,
    rate_paths: np.ndarray,
) -> np.ndarray:
    """One metric value per rate path (row of rate_paths).

    evaluate maps a profit basis to a number (e.g. Run.evaluate).
    Raises ValueError if any value is NaN or infinite (e.g. IRR with no root).
    """
    values = np.array([evaluate(with_rate_path(profit_basis, row)) for row in rate_paths],
                      dtype=float)
    bad = int(np.sum(~np.isfinite(values)))
    if bad:
        raise ValueError(f"{bad} of {values.size} paths gave a non-finite metric")
    return values


# --- risk measures ---

def _tail_count(n: int, level: float) -> int:
    """How many values form the worst (1 - level) share: k = max(1, round((1 - level) n)).

    round, not int: (1 - 0.8) * 1000 = 199.99999999999994 in floating point.
    """
    if not 0 <= level < 1:
        raise ValueError("level must satisfy 0 <= level < 1")
    return max(1, round((1 - level) * n))


def var(values: ArrayLike, level: float) -> float:
    """VaR: the k-th lowest value, k = _tail_count(N, level)."""
    v = np.sort(np.asarray(values, dtype=float))
    return float(v[_tail_count(v.size, level) - 1])


def cte(values: ArrayLike, level: float) -> float:
    """CTE: mean of the k lowest values.

    Sample version of DHW Eq. (15.5), CTE_a = E[L | L > Q_a] (Section 15.6.3,
    p. 593), with L a loss; here the metric's worst side is the low end.
    DHW p. 594: N = 1000, a = 0.95 -> average of the 50 worst.
    """
    v = np.sort(np.asarray(values, dtype=float))
    return float(v[:_tail_count(v.size, level)].mean())


@dataclass(frozen=True)
class StochasticSummary:
    n: int
    mean: float
    sd: float
    ci95_low: float
    ci95_high: float
    p_loss: float
    var: float
    cte: float
    cte_level: float


def summarize(values: ArrayLike, cte_level: float = 0.80) -> StochasticSummary:
    """Mean, sd, 95% CI for the mean, P(loss), VaR and CTE of the simulated values.

    CI = mean +/- 1.96 sd / sqrt(N) (DHW Section 15.4, p. 587).
    P(loss) = share of values below zero.
    """
    v = np.asarray(values, dtype=float)
    n = v.size
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    half = 1.96 * sd / np.sqrt(n)
    return StochasticSummary(
        n=n, mean=mean, sd=sd,
        ci95_low=mean - half, ci95_high=mean + half,
        p_loss=float(np.mean(v < 0)),
        var=var(v, cte_level), cte=cte(v, cte_level), cte_level=cte_level,
    )


# --- comparison table: run once (slow), summarise any number of times (fast) ---

def stochastic_values(
    evaluate: Callable[[Basis], float],
    profit_basis: Basis,
    rate_paths: np.ndarray,
    stresses: dict[str, float],
) -> dict[str, np.ndarray]:
    """Metric values per row: "Stochastic base", then one row per stress {field: size}.

    Common random numbers: every row reuses the SAME rate_paths, so
    differences between rows come from the stress, not from new random
    draws. Stresses use shock() (sizes as in sensitivity.py). interest is
    not allowed: the rate paths replace the profit basis interest, so an
    interest shock would be overwritten.
    """
    if "interest" in stresses:
        raise ValueError("interest cannot be a stress: the rate paths replace the "
                         "profit basis interest; use mortality, lapse or expenses")
    values = {"Stochastic base": run_stochastic(evaluate, profit_basis, rate_paths)}
    for field, size in stresses.items():
        values[f"{field} x{size}"] = run_stochastic(
            evaluate, shock(profit_basis, field, size), rate_paths)
    return values


def summary_table(
    deterministic_value: float,
    values: dict[str, np.ndarray],
    cte_level: float = 0.80,
) -> pd.DataFrame:
    """Deterministic row first (value under mean, other columns NaN), then one
    summarised row per entry of values. Cheap: no profit tests are run here."""
    rows = [{"scenario": "Deterministic base", "mean": deterministic_value,
             "sd": np.nan, "p_loss": np.nan, "var": np.nan, "cte": np.nan}]
    for name, v in values.items():
        s = summarize(v, cte_level)
        rows.append({"scenario": name, "mean": s.mean, "sd": s.sd,
                     "p_loss": s.p_loss, "var": s.var, "cte": s.cte})
    return pd.DataFrame(rows)


def stochastic_table(
    evaluate: Callable[[Basis], float],
    profit_basis: Basis,
    rate_paths: np.ndarray,
    stresses: dict[str, float],
    cte_level: float = 0.80,
) -> pd.DataFrame:
    """Deterministic base, stochastic base, then one row per stress (see stochastic_values)."""
    return summary_table(evaluate(profit_basis),
                         stochastic_values(evaluate, profit_basis, rate_paths, stresses),
                         cte_level)


# --- inputs for the fan charts ---

def signature_paths(
    ledger_fn: Callable[[Basis], pd.DataFrame],
    profit_basis: Basis,
    rate_paths: np.ndarray,
) -> np.ndarray:
    """Profit signature per rate path, shape (N, n + 1): columns t = 0..n as in the ledger.

    ledger_fn maps a profit basis to a ledger (e.g. lambda b: run.ledger(profit_basis=b)).
    """
    return np.array([ledger_fn(with_rate_path(profit_basis, p))["signature"].to_numpy()
                     for p in rate_paths])


def percentile_bands(
    values: np.ndarray,
    percentiles: tuple[float, ...] = (5, 25, 50, 75, 95),
    first_t: int = 1,
) -> pd.DataFrame:
    """Percentiles across scenarios for each column (year) of an (N x m) array.

    Columns: t (first_t, first_t + 1, ...), then p5, p25, ... One row per year.
    Rates start at t = 1; signatures start at t = 0.
    """
    q = np.percentile(np.asarray(values, dtype=float), percentiles, axis=0)
    out = pd.DataFrame({f"p{p:g}": row for p, row in zip(percentiles, q)})
    out.insert(0, "t", np.arange(first_t, first_t + out.shape[0]))
    return out
