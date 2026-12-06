"""DHW gates: the engine must reproduce every value in dhw_reference.yaml.

The reference file is pinned by its SHA-256, so changing a published value
fails test_reference_file_unchanged even if the engine is changed to match.
Every reference entry must also be checked here (test_every_entry_checked).
"""

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from pricing_engine.analysis.profit_test import (
    epv_premiums, irr, npv, profit_margin, solve_premium,
)
from pricing_engine.assumptions.basis import Basis
from pricing_engine.config_loader import config_path
from pricing_engine.engine.projection import run
from pricing_engine.engine.reserves import (
    FPTReserve, NetPremiumReserve, NoReserve, ZeroizedReserve, epv_factors,
)
from pricing_engine.model_point import ModelPoint
from pricing_engine.products.term_life import TermLife
from pricing_engine.products.whole_life import WholeLife

REFERENCE = Path(__file__).with_name("dhw_reference.yaml")
REFERENCE_SHA256 = "eb05e370fae392da45035e31d8e6b003123c13d734543d1f441496535917492d"

REF = yaml.safe_load(REFERENCE.read_text(encoding="utf-8"))
R = 0.10                                                   # risk discount rate, p. 519


def check(key, actual):
    """Engine value(s) vs the published value(s) under `key`."""
    entry = REF[key]
    np.testing.assert_allclose(actual, entry["value"], rtol=0, atol=entry["tol"],
                               err_msg=f"{key} ({entry['source']})")


# --- the reference file itself ---

def test_reference_file_unchanged():
    text = REFERENCE.read_bytes().replace(b"\r\n", b"\n")   # same hash on any checkout
    assert hashlib.sha256(text).hexdigest() == REFERENCE_SHA256, (
        "dhw_reference.yaml changed. Its values are copied from DHW and must not be edited.")


CHECKED = set()                                            # filled by @gate below


def gate(*keys):
    CHECKED.update(keys)
    return lambda f: f


# --- inputs ---

def basis(name):
    return Basis.from_yaml(config_path(f"bases/{name}.yaml"))


def mp(name):
    return ModelPoint.from_yaml(config_path(f"model_points/{name}.yaml"))


TERM_MP = mp("term_dhw")
TERM_RES, TERM_PROF = basis("term_reserve"), basis("term_profit")
WL_MP = mp("wl_dhw")
WL_RES, WL_PROF = basis("wl_reserve"), basis("wl_profit")
WL_PRODUCT = WholeLife.from_yaml(config_path("products/whole_life_dhw.yaml"))


def term_ledger(m=TERM_MP, method=NetPremiumReserve(), reserve_basis=TERM_RES):
    return run(m, TermLife(), method, reserve_basis, TERM_PROF)


@pytest.fixture(scope="module")
def L():
    return term_ledger()


@pytest.fixture(scope="module")
def wl():
    return run(WL_MP, WL_PRODUCT, FPTReserve(), WL_RES, WL_PROF)


@pytest.fixture(scope="module")
def wl_V():
    n = WL_PRODUCT.term(WL_MP, WL_RES.mortality.omega)
    return FPTReserve().reserves(WL_MP, n, WL_RES)


# --- term, Sec. 13.3-13.7 ---

@gate("term_net_premium", "table_13_2_reserves_t0_t9")
def test_term_reserves():
    method = NetPremiumReserve()
    check("term_net_premium", method.net_premiums(TERM_MP, 10, TERM_RES)[0])
    check("table_13_2_reserves_t0_t9", method.reserves(TERM_MP, 10, TERM_RES)[:10])


@gate("table_13_1_profit_t0_t10", "term_npv_no_reserves")
def test_term_without_reserves():
    L0 = term_ledger(method=NoReserve())
    check("table_13_1_profit_t0_t10", L0.profit)
    check("term_npv_no_reserves", npv(L0, R))


@gate("table_13_3_interest_t1_t10", "table_13_3_reserve_cf_t1_t10",
      "table_13_3_profit_t0_t10", "table_13_4_signature_t0_t10")
def test_term_ledger(L):
    check("table_13_3_interest_t1_t10", L.interest[1:])
    check("table_13_3_reserve_cf_t1_t10", L.reserve_cf[1:])
    check("table_13_3_profit_t0_t10", L.profit)
    check("table_13_4_signature_t0_t10", L.signature)


@gate("term_npv", "term_irr", "term_epv_premiums", "term_profit_margin")
def test_term_measures(L):
    check("term_npv", npv(L, R))
    check("term_irr", irr(L))
    check("term_epv_premiums", epv_premiums(L, R))
    check("term_profit_margin", profit_margin(L, R))


@gate("term_premium_for_pm_5pct", "term_pm5_npv", "term_pm5_epv_premiums",
      "term_pm5_irr", "term_pm5_signature_t0_t10")
def test_term_premium_solver():
    P = solve_premium(TERM_MP, term_ledger, lambda led: profit_margin(led, R), 0.05)
    check("term_premium_for_pm_5pct", P)
    L5 = term_ledger(replace(TERM_MP, premium=P))
    check("term_pm5_npv", npv(L5, R))
    check("term_pm5_epv_premiums", epv_premiums(L5, R))
    check("term_pm5_irr", irr(L5))
    check("term_pm5_signature_t0_t10", L5.signature)


@gate("table_13_6_zeroized_reserves_t0_t9", "table_13_7_profit_t0_t10",
      "table_13_7_signature_t0_t10", "zeroized_npv")
def test_term_zeroized():
    check("table_13_6_zeroized_reserves_t0_t9",
          ZeroizedReserve().reserves(TERM_MP, 10, TERM_PROF)[:10])
    LZ = term_ledger(method=ZeroizedReserve(), reserve_basis=TERM_PROF)
    check("table_13_7_profit_t0_t10", LZ.profit)
    check("table_13_7_signature_t0_t10", LZ.signature)
    check("zeroized_npv", npv(LZ, R))


# --- SUSM, Table D.4 ---

@gate("table_d4")
def test_table_d4():
    tol_A, tol_a = REF["table_d4"]["tol"]
    for age, (A, a) in REF["table_d4"]["value"].items():
        A_x, a_x = epv_factors(WL_RES.q(age), 0.05)
        assert A_x == pytest.approx(A, abs=tol_A), f"A_{age} (Table D.4)"
        assert a_x == pytest.approx(a, abs=tol_a), f"a_{age} (Table D.4)"


# --- whole life, Example 13.1 ---

@gate("wl_fpt_premium", "wl_reserve_t3", "wl_reserve_t4", "wl_reserve_t5")
def test_wl_reserves(wl_V):
    check("wl_fpt_premium", FPTReserve().net_premiums(WL_MP, len(wl_V) - 1, WL_RES)[1])
    check("wl_reserve_t3", wl_V[3])
    check("wl_reserve_t4", wl_V[4])
    check("wl_reserve_t5", wl_V[5])


@gate("wl_interest_t4", "wl_p00_age64", "wl_ecv_t5", "wl_reserve_cf_t5",
      "wl_profit_before_div_t5")
def test_wl_worked_values(wl):
    p0d, p0w = WL_PROF.dependent_rates(WL_MP.issue_age, 5)
    check("wl_interest_t4", wl.interest[4])
    check("wl_p00_age64", 1 - p0d[4] - p0w[4])
    check("wl_ecv_t5", wl.esb[5])
    check("wl_reserve_cf_t5", wl.reserve_cf[5])
    check("wl_profit_before_div_t5", wl.profit[5])


@gate("table_13_8_rows")
def test_table_13_8(wl):
    tol = REF["table_13_8_rows"]["tol"]
    columns = ("reserve_bf", "p_less_e", "interest", "edb", "esb", "reserve_cf", "profit")
    for t, row in REF["table_13_8_rows"]["value"].items():
        r = wl.iloc[t]
        engine = dict(r, p_less_e=r.premium - r.expenses)
        for col, published in zip(columns, row):
            if published is not None:                      # "-" in the table
                assert engine[col] == pytest.approx(published, abs=tol), f"Table 13.8 t={t} {col}"


# --- nothing in the reference file goes unchecked ---

def test_every_entry_checked():
    assert CHECKED == set(REF), f"unchecked: {set(REF) - CHECKED}, unknown: {CHECKED - set(REF)}"
