"""Solver-independent check that a candidate outcome is an Arctic auction equilibrium."""

from dataclasses import dataclass, fields

import numpy as np

from arctic.market import ArcticAuction, Equilibrium


@dataclass(frozen=True)
class EquilibriumReport:
    """Worst-case relative residuals, each 0 for an exact equilibrium.

    nonnegativity:    most negative price, allocation or unspent amount, relative to
                      the good's highest valuation, its supply, or the buyer's budget.
    market_clearing:  |sum_i x_ij - q_j| / q_j.
    budget_balance:   |sum_j p_j x_ij + s_i - b_i| / b_i.
    buyer_optimality: shortfall of a buyer's utility from the best utility her budget
                      buys at these prices, b_i * max(1, max_j v_ij / p_j), as a
                      fraction of that best utility (1 if it is unbounded).
    """

    nonnegativity: float
    market_clearing: float
    budget_balance: float
    buyer_optimality: float
    tolerance: float

    @property
    def violations(self) -> tuple[str, ...]:
        return tuple(
            f.name
            for f in fields(self)
            if f.name != "tolerance" and getattr(self, f.name) > self.tolerance
        )

    @property
    def is_equilibrium(self) -> bool:
        return not self.violations


def check_equilibrium(
    auction: ArcticAuction, candidate: Equilibrium, tolerance: float = 1e-6
) -> EquilibriumReport:
    """Measure how far `candidate` is from an equilibrium of `auction`.

    Raises ValueError if the candidate's dimensions do not match the auction's.
    """
    b, v, q = auction.budgets, auction.valuations, auction.supplies
    p, x, s = candidate.prices, candidate.allocations, candidate.unspent
    if x.shape != v.shape:
        raise ValueError(f"candidate has shape {x.shape}, auction has shape {v.shape}")

    nonnegativity = max(np.max(-p / v.max(axis=0)), np.max(-x / q), np.max(-s / b), 0.0)
    market_clearing = np.max(np.abs(x.sum(axis=0) - q) / q)
    budget_balance = np.max(np.abs(x @ p + s - b) / b)

    positive = p > 0
    bang_per_buck = np.where(
        positive, v / np.where(positive, p, 1.0), np.where(v > 0, np.inf, 0.0)
    )
    best_utility = b * np.maximum(1.0, bang_per_buck.max(axis=1))
    utility = (v * x).sum(axis=1) + s
    buyer_optimality = max(np.max(1.0 - utility / best_utility), 0.0)

    return EquilibriumReport(
        nonnegativity=float(nonnegativity),
        market_clearing=float(market_clearing),
        budget_balance=float(budget_balance),
        buyer_optimality=float(buyer_optimality),
        tolerance=tolerance,
    )
