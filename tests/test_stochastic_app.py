"""Phase 4: helpers behind the Stochastic tab, and the tab itself."""

import numpy as np
import pandas as pd
import pytest

from pricing_engine.analysis.esg import IndependentLognormal
from pricing_engine.analysis.stochastic import (
    percentile_bands, signature_paths, stochastic_table, stochastic_values, summary_table,
)
from pricing_engine.app.loader import build_run, load_run


def wl_run():
    run = build_run(load_run("wl_dhw"))
    n_years = len(run.ledger()) - 1                     # ledger rows t = 0..n
    return run, n_years


# --- analysis helpers ---

def test_signature_paths_zero_sigma():
    run, n_years = wl_run()
    paths = IndependentLognormal(0.06, 0.0).generate(3, n_years, seed=42)
    sigs = signature_paths(lambda b: run.ledger(profit_basis=b), run.profit_basis, paths)
    expected = run.ledger()["signature"].to_numpy()
    assert sigs.shape == (3, n_years + 1)               # t = 0..n
    np.testing.assert_allclose(sigs, np.tile(expected, (3, 1)), rtol=0, atol=1e-9)


def test_percentile_bands():
    values = np.arange(101.0).reshape(-1, 1)            # one year, values 0..100
    B = percentile_bands(values, first_t=0)
    assert list(B.columns) == ["t", "p5", "p25", "p50", "p75", "p95"]
    assert B.iloc[0].tolist() == [0, 5, 25, 50, 75, 95]
    assert percentile_bands(values).t.tolist() == [1]   # default first_t = 1


def test_split_matches_table():
    run, n_years = wl_run()
    paths = IndependentLognormal(0.06, 0.014).generate(100, n_years, seed=42)
    stresses = {"mortality": 1.1, "expenses": 1.1}
    values = stochastic_values(run.evaluate, run.profit_basis, paths, stresses)
    assert list(values) == ["Stochastic base", "mortality x1.1", "expenses x1.1"]
    split = summary_table(run.evaluate(run.profit_basis), values, 0.80)
    pd.testing.assert_frame_equal(
        split, stochastic_table(run.evaluate, run.profit_basis, paths, stresses, 0.80))
