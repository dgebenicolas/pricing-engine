"""Phase 4: helpers behind the Stochastic tab, and the tab itself."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import pricing_engine.analysis.esg as esg
import pricing_engine.analysis.stochastic as stochastic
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


# --- the Stochastic tab (Streamlit AppTest) ---

APP = str(Path(__file__).parents[1] / "pricing_engine" / "app" / "streamlit_app.py")


def start(preset):
    st.cache_data.clear()                               # no results left over from other tests
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    at.sidebar.selectbox[0].select(preset).run()
    return at


def switch_on(at, preset, n=200):
    at.toggle(key=f"{preset}_st_on").set_value(True).run()
    at.number_input(key=f"{preset}_st_n").set_value(n).run()
    return at


def stoch_table(at):
    return next(d.value for d in at.dataframe if "P(loss)" in d.value.columns)


@pytest.mark.parametrize("preset", ["term_dhw", "wl_dhw"])
def test_stochastic_off_by_default(preset, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("stochastic code ran with the toggle off")
    monkeypatch.setattr(esg, "make_rate_paths", boom)
    monkeypatch.setattr(stochastic, "run_stochastic", boom)
    at = start(preset)
    assert not at.exception and not at.error
    r = build_run(load_run(preset))                     # plain flow: nothing stochastic either
    assert np.isfinite(r.evaluate(r.profit_basis))


def test_stochastic_tab_runs():
    at = switch_on(start("term_dhw"), "term_dhw")
    assert not at.exception and not at.error
    assert list(stoch_table(at).Scenario) == [
        "Deterministic base", "Stochastic base", "mortality x1.1", "expenses x1.1"]


def test_cte_change_does_not_rerun(monkeypatch):
    calls = []
    real = stochastic.stochastic_values
    monkeypatch.setattr(stochastic, "stochastic_values",
                        lambda *a, **kw: calls.append(1) or real(*a, **kw))
    at = switch_on(start("term_dhw"), "term_dhw")
    before = stoch_table(at)
    n_calls = len(calls)
    at.slider(key="term_dhw_st_cte").set_value(0.95).run()
    after = stoch_table(at)
    assert len(calls) == n_calls                        # cached: no new profit tests
    assert not at.exception and not at.error
    assert after.iloc[1, -1] != before.iloc[1, -1]      # CTE column changed
