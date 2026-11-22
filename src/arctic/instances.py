"""Auction instances shared by tests and benchmarks."""

from dataclasses import dataclass

import numpy as np

from arctic.market import ArcticAuction, Equilibrium


@dataclass(frozen=True)
class AnalyticCase:
    """An auction with an exact equilibrium. The prices are the unique
    equilibrium prices; the allocation need not be the only one."""

    name: str
    auction: ArcticAuction
    equilibrium: Equilibrium


def _case(name, budgets, valuations, supplies, prices, allocations, unspent):
    return AnalyticCase(
        name,
        ArcticAuction(budgets, valuations, supplies),
        Equilibrium(prices, allocations, unspent),
    )


ANALYTIC_CASES: tuple[AnalyticCase, ...] = (
    _case("low budget", [1], [[2]], [1], [1], [[1]], [0]),
    _case("high budget", [5], [[2]], [1], [2], [[1]], [3]),
    _case("budget exhausted exactly at valuation", [8], [[2]], [4], [2], [[4]], [0]),
    _case("non-unit supply", [3], [[2]], [4], [0.75], [[4]], [0]),
    _case("competing buyers", [1, 3], [[10], [10]], [1], [4], [[0.25], [0.75]], [0, 0]),
    _case("priced-out buyer", [1, 10], [[2], [0.5]], [1], [1], [[1], [0]], [0, 10]),
    _case(
        "tied valuations",
        [1, 1],
        [[1, 1], [1, 1]],
        [1, 1],
        [1, 1],
        [[0.5, 0.5], [0.5, 0.5]],
        [0, 0],
    ),
    _case(
        "budget split across goods", [1], [[4, 1]], [1, 1], [0.8, 0.2], [[1, 1]], [0]
    ),
)


def random_auction(
    seed: int,
    n_buyers: int,
    n_goods: int,
    *,
    density: float = 0.7,
    money_scale: float = 1.0,
) -> ArcticAuction:
    """A reproducible auction in which each buyer values about `density` of the
    goods. Budgets and valuations are of order `money_scale`, supplies of order 1,
    so some buyers are budget-constrained and others keep money."""
    rng = np.random.default_rng(seed)
    shape = (n_buyers, n_goods)
    valuations = rng.uniform(0.1, 2.0, shape) * (rng.random(shape) < density)
    valuations[np.arange(n_buyers), rng.integers(n_goods, size=n_buyers)] += 0.5
    valuations[rng.integers(n_buyers, size=n_goods), np.arange(n_goods)] += 0.5
    return ArcticAuction(
        budgets=rng.uniform(0.2, 3.0, n_buyers) * money_scale,
        valuations=valuations * money_scale,
        supplies=rng.uniform(0.5, 2.0, n_goods),
    )
