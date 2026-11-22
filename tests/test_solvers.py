"""Conformance suite: every solver in `SOLVERS` must pass these unchanged."""

import numpy as np
import pytest

from arctic.equilibrium import check_equilibrium
from arctic.instances import ANALYTIC_CASES, random_auction
from arctic.solvers import SOLVERS

TOLERANCE = 1e-3
SIZES = [(3, 2), (5, 5), (20, 8), (8, 20), (40, 30)]

every_solver = pytest.mark.parametrize("name", SOLVERS)


def solved(name, auction):
    result = SOLVERS[name](auction)
    if result.status == "failed" and "licen" in result.detail.lower():
        pytest.skip(f"{name} is not licensed on this machine")
    assert result.status == "optimal", result.detail
    return result


@every_solver
@pytest.mark.parametrize("case", ANALYTIC_CASES, ids=lambda case: case.name)
def test_analytic_equilibria(case, name):
    equilibrium = solved(name, case.auction).equilibrium
    assert check_equilibrium(case.auction, equilibrium, TOLERANCE).violations == ()
    np.testing.assert_allclose(
        equilibrium.prices, case.equilibrium.prices, rtol=TOLERANCE
    )


@every_solver
@pytest.mark.parametrize("seed", range(10))
def test_random_auctions(seed, name):
    auction = random_auction(seed, *SIZES[seed % len(SIZES)])
    equilibrium = solved(name, auction).equilibrium
    assert check_equilibrium(auction, equilibrium, TOLERANCE).violations == ()


@every_solver
@pytest.mark.parametrize("money_scale", [1e-6, 1e6])
def test_money_units_do_not_matter(money_scale, name):
    auction = random_auction(2, 20, 8, money_scale=money_scale)
    equilibrium = solved(name, auction).equilibrium
    assert check_equilibrium(auction, equilibrium, TOLERANCE).violations == ()
    reference = solved(name, random_auction(2, 20, 8)).equilibrium
    np.testing.assert_allclose(
        equilibrium.prices, reference.prices * money_scale, rtol=TOLERANCE
    )


@every_solver
def test_timings_are_reported(name):
    result = solved(name, ANALYTIC_CASES[0].auction)
    assert result.build_seconds > 0
    assert result.solve_seconds > 0


@pytest.mark.parametrize("seed", range(10))
def test_solvers_agree_on_prices(seed):
    auction = random_auction(seed, *SIZES[seed % len(SIZES)])
    results = [solver(auction) for solver in SOLVERS.values()]
    prices = [r.equilibrium.prices for r in results if r.equilibrium is not None]
    assert len(prices) >= 2
    for other in prices[1:]:
        np.testing.assert_allclose(other, prices[0], rtol=TOLERANCE)
