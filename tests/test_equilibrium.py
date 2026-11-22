import pytest

from arctic.equilibrium import check_equilibrium
from arctic.market import ArcticAuction, Equilibrium


def single(budget, valuation, supply):
    return ArcticAuction(budgets=[budget], valuations=[[valuation]], supplies=[supply])


def report(auction, prices, allocations, unspent, **kwargs):
    return check_equilibrium(
        auction, Equilibrium(prices, allocations, unspent), **kwargs
    )


def test_tied_valuations_admit_several_allocations():
    auction = ArcticAuction(
        budgets=[1, 1], valuations=[[1, 1], [1, 1]], supplies=[1, 1]
    )
    assert report(auction, [1, 1], [[1, 0], [0, 1]], [0, 0]).is_equilibrium
    assert report(auction, [1, 1], [[0.5, 0.5], [0.5, 0.5]], [0, 0]).is_equilibrium
    assert report(auction, [1, 1], [[0.3, 0.7], [0.7, 0.3]], [0, 0]).is_equilibrium


def test_unsold_supply_violates_market_clearing():
    result = report(single(5, 2, 1), [2], [[0.5]], [4])
    assert result.violations == ("market_clearing",)
    assert result.market_clearing == pytest.approx(0.5)


def test_overspending_violates_budget_balance():
    result = report(single(1, 2, 1), [2], [[1]], [0])
    assert result.violations == ("budget_balance",)
    assert result.budget_balance == pytest.approx(1.0)


def test_keeping_money_while_a_good_is_a_bargain_is_not_optimal():
    result = report(single(2, 2, 1), [1], [[1]], [1])
    assert result.violations == ("buyer_optimality",)
    assert result.buyer_optimality == pytest.approx(0.25)


def test_buying_above_valuation_is_not_optimal():
    result = report(single(3, 2, 1), [3], [[1]], [0])
    assert result.violations == ("buyer_optimality",)
    assert result.buyer_optimality == pytest.approx(1 / 3)


def test_buying_a_good_that_is_not_best_value_is_not_optimal():
    auction = ArcticAuction(budgets=[1], valuations=[[4, 1]], supplies=[1, 1])
    result = report(auction, [0.5, 0.5], [[1, 1]], [0])
    assert result.violations == ("buyer_optimality",)
    assert result.buyer_optimality == pytest.approx(0.375)


def test_free_valued_good_is_not_optimal():
    result = report(single(1, 2, 1), [0], [[1]], [1])
    assert "buyer_optimality" in result.violations
    assert result.buyer_optimality == 1.0


def test_negative_quantities_violate_nonnegativity():
    auction = ArcticAuction(budgets=[1, 1], valuations=[[1], [1]], supplies=[1])
    result = report(auction, [1], [[1.5], [-0.5]], [-0.5, 1.5])
    assert "nonnegativity" in result.violations
    assert result.nonnegativity == pytest.approx(0.5)
    assert "nonnegativity" in report(single(1, 2, 1), [-1], [[1]], [2]).violations


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_residuals_do_not_depend_on_units(scale):
    money, quantity = scale, 1 / scale
    auction = ArcticAuction(
        budgets=[1 * money, 10 * money],
        valuations=[[2 * money / quantity], [0.5 * money / quantity]],
        supplies=[quantity],
    )
    price = money / quantity
    exact = report(auction, [price], [[quantity], [0]], [0, 10 * money])
    assert exact.is_equilibrium
    off = report(auction, [price], [[0.9 * quantity], [0]], [0.1 * money, 10 * money])
    assert off.market_clearing == pytest.approx(0.1)
    assert off.buyer_optimality == pytest.approx(0.05)


def test_tolerance_decides_what_counts_as_a_violation():
    auction = single(5, 2, 1)
    nearly = ([2], [[1 - 1e-8]], [3 + 2e-8])
    assert report(auction, *nearly).is_equilibrium
    assert report(auction, *nearly, tolerance=1e-10).violations == ("market_clearing",)


def test_mismatched_dimensions_are_an_error():
    with pytest.raises(ValueError, match="shape"):
        report(single(1, 2, 1), [1, 1], [[1, 1]], [0])
