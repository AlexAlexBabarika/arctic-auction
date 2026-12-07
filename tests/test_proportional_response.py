"""Behaviour specific to proportional response; shared behaviour is in test_solvers."""

import tracemalloc

import numpy as np
import pytest

from arctic.convergence import main
from arctic.instances import ANALYTIC_CASES, random_auction
from arctic.solvers.proportional_response import shmyrev_objective, solve


def test_every_kth_iterate_is_recorded_until_one_is_an_equilibrium():
    result = solve(random_auction(2, 20, 8), record_every=50)
    assert result.status == "optimal"
    assert [r.iteration for r in result.trace] == list(
        range(0, result.iterations + 1, 50)
    )
    assert [r.report.is_equilibrium for r in result.trace] == [False] * (
        len(result.trace) - 1
    ) + [True]
    np.testing.assert_array_equal(result.trace[-1].prices, result.equilibrium.prices)
    assert all(a.seconds < b.seconds for a, b in zip(result.trace, result.trace[1:]))


def test_iteration_cap_returns_the_last_iterate_as_inaccurate():
    result = solve(random_auction(4, 40, 30), max_iterations=130, record_every=50)
    assert result.status == "inaccurate"
    assert result.iterations == 130
    assert [r.iteration for r in result.trace] == [0, 50, 100, 130]
    assert "130 iterations" in result.detail
    np.testing.assert_array_equal(result.trace[-1].prices, result.equilibrium.prices)


def test_only_buyer_optimality_is_ever_violated():
    result = solve(random_auction(4, 40, 30), max_iterations=500, record_every=10)
    for record in result.trace:
        assert record.report.nonnegativity == 0
        assert record.report.market_clearing < 1e-12
        assert record.report.budget_balance < 1e-12
    first, last = result.trace[0].report, result.trace[-1].report
    assert last.buyer_optimality < first.buyer_optimality / 100


@pytest.mark.parametrize("case", ANALYTIC_CASES, ids=lambda case: case.name)
def test_objective_only_falls_and_never_below_its_value_at_the_equilibrium(case):
    result = solve(case.auction, tolerance=0.0, max_iterations=200, record_every=1)
    values = np.array([record.objective for record in result.trace])
    rounding = 1e-12 * case.auction.budgets.sum()
    assert np.all(np.diff(values) <= rounding)
    assert np.all(
        values >= shmyrev_objective(case.auction, case.equilibrium) - rounding
    )
    assert values[-1] == pytest.approx(
        shmyrev_objective(case.auction, result.equilibrium), abs=rounding
    )


def test_objective_is_in_units_of_money():
    plain, scaled = (
        solve(random_auction(2, 20, 8, money_scale=scale), max_iterations=50)
        for scale in (1.0, 1e3)
    )
    np.testing.assert_allclose(
        [record.objective for record in scaled.trace],
        [1e3 * record.objective for record in plain.trace],
        rtol=1e-9,
    )


def peak_memory(iterations):
    auction = random_auction(0, 60, 40)
    tracemalloc.start()
    solve(auction, tolerance=0.0, max_iterations=iterations, record_every=iterations)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def test_memory_does_not_grow_with_the_iteration_count():
    assert peak_memory(5000) <= 1.02 * peak_memory(50)


def test_convergence_report(capsys):
    assert main(["6", "4", "--max-iterations", "200", "--record-every", "20"]) == 0
    output = capsys.readouterr().out
    assert "after 200 iterations" in output
    assert "peak memory" in output
