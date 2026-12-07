"""Stochastic profit testing: one profit test per simulated rate path,
then risk measures on the spread of results (DHW Section 15.4).

Values are a metric (e.g. NPV), so higher is better and the "worst"
outcomes are the LOWEST values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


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
