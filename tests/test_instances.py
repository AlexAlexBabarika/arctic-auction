import numpy as np
import pytest

from arctic.equilibrium import check_equilibrium
from arctic.instances import ANALYTIC_CASES, random_auction


@pytest.mark.parametrize("case", ANALYTIC_CASES, ids=lambda case: case.name)
def test_analytic_cases_are_exact_equilibria(case):
    report = check_equilibrium(case.auction, case.equilibrium, tolerance=1e-12)
    assert report.violations == ()


def test_random_auction_is_reproducible():
    first, again, other = (random_auction(seed, 6, 4) for seed in (7, 7, 8))
    np.testing.assert_array_equal(first.valuations, again.valuations)
    np.testing.assert_array_equal(first.budgets, again.budgets)
    assert not np.array_equal(first.valuations, other.valuations)


def test_random_auction_follows_its_parameters():
    auction = random_auction(0, 30, 20, density=0.2, money_scale=1e3)
    assert (auction.n_buyers, auction.n_goods) == (30, 20)
    assert 0.1 < np.count_nonzero(auction.valuations) / auction.valuations.size < 0.4
    assert auction.budgets.min() >= 200
