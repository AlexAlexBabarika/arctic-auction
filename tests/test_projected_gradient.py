"""Behaviour specific to projected gradient; shared behaviour is in test_solvers."""

import numpy as np
import pytest

from arctic.instances import ANALYTIC_CASES, random_auction
from arctic.market import Equilibrium
from arctic.solvers import proportional_response
from arctic.solvers.projected_gradient import project_rows, solve, spend_bounds


def test_projection_is_the_nearest_allowed_split():
    rng = np.random.default_rng(0)
    points = rng.normal(size=(50, 7))
    allowed = rng.random((50, 7)) < 0.6
    allowed[:, -1] = True
    totals = rng.uniform(0.1, 3.0, 50)
    nearest = project_rows(points, allowed, totals)

    assert np.all(nearest >= 0)
    assert not np.any(nearest[~allowed])
    np.testing.assert_allclose(nearest.sum(axis=1), totals)
    for row, point, allow in zip(nearest, points, allowed):
        shifts = (point - row)[allow & (row > 0)]
        np.testing.assert_allclose(shifts, shifts[0])
        assert np.all(point[allow & (row == 0)] <= shifts[0] + 1e-12)
    again = project_rows(nearest, allowed, totals)
    np.testing.assert_allclose(again, nearest, atol=1e-12)


@pytest.mark.parametrize("case", ANALYTIC_CASES, ids=lambda case: case.name)
def test_equilibrium_spend_is_within_the_bounds(case):
    auction, prices = case.auction, case.equilibrium.prices
    lowest, highest = spend_bounds(
        auction.valuations * auction.supplies, auction.budgets
    )
    spend = prices * auction.supplies
    assert np.all(lowest <= spend * (1 + 1e-12))
    assert np.all(spend <= highest * (1 + 1e-12))


def test_every_kth_iterate_is_recorded_until_one_is_an_equilibrium():
    result = solve(random_auction(2, 20, 8), record_every=10)
    assert result.status == "optimal"
    assert [r.iteration for r in result.trace] == list(
        range(0, result.iterations + 1, 10)
    )
    assert [r.report.is_equilibrium for r in result.trace] == [False] * (
        len(result.trace) - 1
    ) + [True]
    np.testing.assert_array_equal(result.trace[-1].prices, result.equilibrium.prices)
    assert result.projections >= result.iterations


def test_iteration_cap_returns_the_last_iterate_as_inaccurate():
    result = solve(random_auction(4, 40, 30), max_iterations=130, record_every=50)
    assert result.status == "inaccurate"
    assert result.iterations == 130
    assert [r.iteration for r in result.trace] == [0, 50, 100, 130]
    assert "130 iterations" in result.detail


def test_budgets_balance_and_the_objective_only_falls():
    auction = random_auction(4, 40, 30)
    result = solve(auction, max_iterations=300, record_every=1)
    for record in result.trace:
        assert record.report.nonnegativity == 0
        assert record.report.budget_balance < 1e-12
    values = np.array([record.objective for record in result.trace])
    assert np.all(np.diff(values) <= 1e-12 * auction.budgets.sum())


@pytest.mark.parametrize(
    "case", [ANALYTIC_CASES[2], ANALYTIC_CASES[6]], ids=lambda case: case.name
)
def test_it_is_quick_where_proportional_response_is_slow(case):
    slow = proportional_response.solve(case.auction, max_iterations=5000)
    quick = solve(case.auction, record_every=1)
    assert slow.status == "inaccurate"
    assert quick.status == "optimal"
    assert quick.iterations < 20


def test_it_starts_from_another_solvers_outcome():
    auction = random_auction(4, 40, 30)
    rough = proportional_response.solve(auction, max_iterations=2000).equilibrium
    refined = solve(auction, start=rough)
    np.testing.assert_allclose(refined.trace[0].prices, rough.prices, rtol=1e-12)
    assert refined.status == "optimal"
    assert refined.iterations < solve(auction).iterations


def test_a_start_that_breaks_the_budgets_is_moved_onto_them():
    case = ANALYTIC_CASES[4]
    overspent = Equilibrium(
        prices=3 * case.equilibrium.prices,
        allocations=case.equilibrium.allocations,
        unspent=case.equilibrium.unspent,
    )
    result = solve(case.auction, start=overspent)
    assert result.trace[0].report.budget_balance < 1e-12
    assert result.status == "optimal"
    np.testing.assert_allclose(
        result.equilibrium.prices, case.equilibrium.prices, rtol=1e-3
    )
