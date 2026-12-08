"""Economic scenario generator: random paths of annual interest rates.

A generator returns an (N x n) array: row = one scenario, column = one
policy year, entry = the effective rate i_t earned in that year. Later a
row is wrapped into a RatesByYear and swapped into the profit basis.

Generators know nothing about products or the engine. They are pure: the
seed goes in, an array comes out, no global random state is touched.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import ArrayLike

from pricing_engine.assumptions.basis import Basis
from pricing_engine.assumptions.interest import FlatRate


class ScenarioGenerator(Protocol):
    """Anything that can produce yearly rate paths."""

    def generate(self, n_scenarios: int, n_years: int, seed: int | None) -> np.ndarray:
        """Shape (n_scenarios, n_years) of annual effective rates."""
        ...


@dataclass(frozen=True)
class IndependentLognormal:
    """Independent lognormal model (DHW Section 15.4, pp. 585-586).

    1 + i_t ~ LN(mu, sigma), independent across years and scenarios, i.e.
    log(1 + i_t) ~ N(mu, sigma^2).

    mu adjustment: mu = ln(1 + mean_rate) - sigma^2 / 2, so that
    E[1 + i_t] = exp(mu + sigma^2 / 2) = 1 + mean_rate exactly.
    DHW p. 585-586 does the same: mu = 0.074928, sigma = 0.15 gives
    E[R_t] = exp(mu + sigma^2 / 2) = 1.09.
    """

    mean_rate: float
    sigma: float

    def __post_init__(self) -> None:
        if self.sigma < 0:
            raise ValueError("sigma must be >= 0")
        if self.mean_rate <= -1:
            raise ValueError("mean_rate must be > -1")

    @property
    def mu(self) -> float:
        return float(np.log(1 + self.mean_rate) - self.sigma**2 / 2)

    def generate(self, n_scenarios: int, n_years: int, seed: int | None) -> np.ndarray:
        if self.sigma == 0:
            # exp(log(1 + i)) - 1 can be off in the last digit; return i exactly.
            return np.full((n_scenarios, n_years), self.mean_rate, dtype=float)
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n_scenarios, n_years))
        return np.exp(self.mu + self.sigma * z) - 1

    @classmethod
    def from_dict(cls, cfg: dict) -> IndependentLognormal:
        return cls(mean_rate=float(cfg["mean_rate"]), sigma=float(cfg["sigma"]))


def calibrate_lognormal_sigma(rates: ArrayLike) -> float:
    """Sample sd (ddof = 1) of log(1 + i) for historical annual rates."""
    return float(np.std(np.log1p(np.asarray(rates, dtype=float)), ddof=1))


# --- config wiring (same pattern as tornado: plain dict + profit basis in) ---

SCENARIO_MODELS = {"independent_lognormal": IndependentLognormal}


def make_rate_paths(stoch_cfg: dict, profit_basis: Basis, n_years: int) -> np.ndarray:
    """The run YAML's stochastic: block -> (n_scenarios x n_years) rate paths, generated once.

    mean_rate: null means the profit basis rate (needs a FlatRate; a
    year-by-year curve has no single rate, so set mean_rate explicitly).
    seed: null or missing means random.
    n_years is the number of policy years in the base projection, e.g.
    len(run.ledger()) - 1 (the ledger has rows t = 0..n). Extra years are
    harmless: RatesByYear.rates(n) uses only the first n.
    stoch_cfg is copied, never changed.
    """
    params = dict(stoch_cfg)
    model = params.get("model")
    if model not in SCENARIO_MODELS:
        raise ValueError(f"unknown scenario model {model!r}; choose from {list(SCENARIO_MODELS)}")
    if int(params["n_scenarios"]) <= 0:
        raise ValueError("n_scenarios must be > 0")
    if params.get("mean_rate") is None:
        if not isinstance(profit_basis.interest, FlatRate):
            raise ValueError("profit basis has year-by-year rates; set mean_rate explicitly")
        params["mean_rate"] = profit_basis.interest.rate
    generator = SCENARIO_MODELS[model].from_dict(params)
    return generator.generate(int(params["n_scenarios"]), n_years, params.get("seed"))
