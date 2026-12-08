"""Phase 3: the optional stochastic: block in run YAMLs, read tornado-style."""

import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from pricing_engine import config_loader
from pricing_engine.analysis.esg import make_rate_paths
from pricing_engine.analysis.stochastic import stochastic_table
from pricing_engine.app.loader import build_run, load_run
from pricing_engine.assumptions.interest import RatesByYear

WL_BLOCK = {
    "model": "independent_lognormal",
    "mean_rate": None,
    "sigma": 0.014,
    "n_scenarios": 1000,
    "seed": 42,
    "cte_level": 0.80,
    "stresses": {"mortality": 1.10, "lapse": 1.10, "expenses": 1.10},
}


@pytest.mark.parametrize("name, value", [("wl_dhw", 2938.26), ("term_dhw", 74.13)])
def test_existing_runs_unchanged(name, value):
    r = build_run(load_run(name))
    assert r.evaluate(r.profit_basis) == pytest.approx(value, abs=0.01)


def test_missing_block_is_empty(tmp_path, monkeypatch):
    # Copy config/ to a temp folder, drop the block from one run there.
    cfg_dir = tmp_path / "config"
    shutil.copytree(config_loader.CONFIG_DIR, cfg_dir)
    run_file = cfg_dir / "runs" / "term_dhw.yaml"
    text = run_file.read_text(encoding="utf-8")
    run_file.write_text(text.split("stochastic:")[0], encoding="utf-8")
    monkeypatch.setattr(config_loader, "CONFIG_DIR", cfg_dir)
    assert load_run("term_dhw")["stochastic"] == {}


def test_stochastic_block_loads():
    assert load_run("wl_dhw")["stochastic"] == WL_BLOCK


# --- make_rate_paths ---

def test_mean_rate_defaults_to_profit_basis():
    cfg = load_run("wl_dhw")
    sc = cfg["stochastic"] | {"sigma": 0.0}
    paths = make_rate_paths(sc, build_run(cfg).profit_basis, 71)
    assert paths.shape == (1000, 71)
    assert np.all(paths == 0.06)                       # wl profit basis rate
    assert cfg["stochastic"]["mean_rate"] is None      # cfg not changed


def test_unknown_model_errors():
    cfg = load_run("wl_dhw")
    sc = cfg["stochastic"] | {"model": "lognormall"}
    with pytest.raises(ValueError, match="independent_lognormal"):
        make_rate_paths(sc, build_run(cfg).profit_basis, 71)


def test_bad_n_scenarios_errors():
    cfg = load_run("wl_dhw")
    sc = cfg["stochastic"] | {"n_scenarios": 0}
    with pytest.raises(ValueError, match="n_scenarios"):
        make_rate_paths(sc, build_run(cfg).profit_basis, 71)


def test_null_mean_needs_flat_rate():
    cfg = load_run("wl_dhw")
    curve = replace(build_run(cfg).profit_basis, interest=RatesByYear((0.05, 0.06)))
    with pytest.raises(ValueError, match="mean_rate"):
        make_rate_paths(cfg["stochastic"], curve, 2)


def test_end_to_end_seeded():
    def flow():
        cfg = load_run("term_dhw")
        cfg["stochastic"]["n_scenarios"] = 200          # keep the suite fast
        run = build_run(cfg)
        sc = cfg["stochastic"]
        n_years = len(run.ledger()) - 1                 # ledger rows t = 0..n
        paths = make_rate_paths(sc, run.profit_basis, n_years)
        return stochastic_table(run.evaluate, run.profit_basis, paths,
                                sc.get("stresses", {}), sc.get("cte_level", 0.80))

    a, b = flow(), flow()
    pd.testing.assert_frame_equal(a, b)
    assert list(a.scenario) == ["Deterministic base", "Stochastic base",
                                "mortality x1.1", "expenses x1.1"]
