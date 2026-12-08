"""Phase 3: the optional stochastic: block in run YAMLs, read tornado-style."""

import shutil

import pytest

from pricing_engine import config_loader
from pricing_engine.app.loader import build_run, load_run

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
