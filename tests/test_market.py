import numpy as np
import pytest

from arctic.market import ArcticAuction, Equilibrium


def test_auction_exposes_dimensions():
    auction = ArcticAuction(
        budgets=[1, 2], valuations=[[1, 0, 2], [0, 3, 1]], supplies=[1, 1, 4]
    )
    assert (auction.n_buyers, auction.n_goods) == (2, 3)
    assert auction.valuations.dtype == np.float64


def test_auction_is_isolated_from_its_inputs():
    budgets = np.array([1.0, 2.0])
    auction = ArcticAuction(budgets=budgets, valuations=[[1], [1]], supplies=[1])
    budgets[0] = 99.0
    assert auction.budgets[0] == 1.0
    with pytest.raises(ValueError):
        auction.budgets[0] = 5.0


@pytest.mark.parametrize(
    ("budgets", "valuations", "supplies", "message"),
    [
        ([1, 1], [[1, 1]], [1, 1], "shape"),
        ([1], [1], [1], "2-dimensional"),
        ([], np.empty((0, 1)), [1], "at least one"),
        ([0], [[1]], [1], "budgets must be positive"),
        ([1], [[1]], [-1], "supplies must be positive"),
        ([1], [[-1]], [1], "valuations must be nonnegative"),
        ([np.nan], [[1]], [1], "finite"),
        ([1], [[np.inf]], [1], "finite"),
        ([1, 1], [[1, 1], [0, 0]], [1, 1], "every buyer"),
        ([1, 1], [[1, 0], [1, 0]], [1, 1], "every good"),
    ],
)
def test_auction_rejects_invalid_inputs(budgets, valuations, supplies, message):
    with pytest.raises(ValueError, match=message):
        ArcticAuction(budgets=budgets, valuations=valuations, supplies=supplies)


def test_equilibrium_rejects_inconsistent_or_non_finite_values():
    with pytest.raises(ValueError, match="shape"):
        Equilibrium(prices=[1, 1], allocations=[[1]], unspent=[0])
    with pytest.raises(ValueError, match="finite"):
        Equilibrium(prices=[np.nan], allocations=[[1]], unspent=[0])
