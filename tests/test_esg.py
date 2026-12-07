import numpy as np
import pandas as pd
import pytest

from pricing_engine.analysis.esg import IndependentLognormal, calibrate_lognormal_sigma
from pricing_engine.config_loader import config_path


def test_shape():
    paths = IndependentLognormal(mean_rate=0.05, sigma=0.014).generate(7, 5, seed=42)
    assert paths.shape == (7, 5)


def test_seed_reproducible():
    gen = IndependentLognormal(mean_rate=0.05, sigma=0.014)
    a = gen.generate(10, 4, seed=42)
    b = gen.generate(10, 4, seed=42)
    c = gen.generate(10, 4, seed=43)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_zero_sigma_is_flat():
    paths = IndependentLognormal(mean_rate=0.05, sigma=0.0).generate(6, 3, seed=42)
    assert np.all(paths == 0.05)


@pytest.fixture(scope="module")
def big_run():
    """N = 200 000 one-year rates at mean 5%, sigma 0.014, seed 42."""
    return IndependentLognormal(mean_rate=0.05, sigma=0.014).generate(200_000, 1, seed=42)[:, 0]


def test_mean_matches_formula(big_run):
    # E[1 + i] = exp(mu + sigma^2 / 2) = 1.05 because of the mu adjustment.
    acc = 1 + big_run
    se = acc.std(ddof=1) / np.sqrt(acc.size)
    assert abs(acc.mean() - 1.05) < 4 * se


def test_log_sd_matches_sigma(big_run):
    assert np.log1p(big_run).std(ddof=1) == pytest.approx(0.014, rel=0.01)


def test_calibration_goc():
    data = pd.read_csv(config_path("data/goc_10yr_yields.csv"), comment="#")
    sigma = calibrate_lognormal_sigma(data["yield_pct"].to_numpy() / 100)
    assert sigma == pytest.approx(0.0137, abs=0.0001)


@pytest.mark.parametrize("mean_rate, sigma", [(0.05, -0.01), (-1.0, 0.014)])
def test_bad_parameters_rejected(mean_rate, sigma):
    with pytest.raises(ValueError):
        IndependentLognormal(mean_rate=mean_rate, sigma=sigma)


def test_from_dict():
    gen = IndependentLognormal.from_dict({"mean_rate": 0.05, "sigma": 0.014})
    assert gen == IndependentLognormal(mean_rate=0.05, sigma=0.014)
