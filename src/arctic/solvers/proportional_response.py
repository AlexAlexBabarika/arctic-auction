"""Proportional response dynamics for the quasi-linear market.

Each buyer splits her budget into bids on the goods and money kept. A good's price
is the total bid on it, and each buyer receives the good in proportion to her bid.
She then rebids in proportion to the utility each bid earned, kept money earning
its own amount:

    p_j  = sum_i bid_ij / q_j        x_ij = bid_ij / p_j
    u_i  = sum_j v_ij x_ij + kept_i
    bid_ij <- b_i v_ij x_ij / u_i    kept_i <- b_i kept_i / u_i

Without kept money this is Zhang's dynamics for the linear Fisher market, which
Birnbaum, Devanur and Xiao show to be mirror descent with step 1 on Shmyrev's
convex program. Kept money enters as one more good per buyer whose price is fixed
at 1 (Gao and Kroer, arXiv:2006.06747, section 4). The objective it descends is
`shmyrev_objective`.
"""

import time
from dataclasses import dataclass

import numpy as np
from scipy.special import xlogy

from arctic.equilibrium import EquilibriumReport, check_equilibrium
from arctic.market import ArcticAuction, Equilibrium
from arctic.solvers.base import SolveResult


@dataclass(frozen=True)
class TraceRecord:
    """One recorded iterate: its number, the solve time elapsed when it was
    reached, its prices, the checker's report on it and `shmyrev_objective` there."""

    iteration: int
    seconds: float
    prices: np.ndarray
    report: EquilibriumReport
    objective: float


@dataclass(frozen=True)
class ProportionalResponseResult(SolveResult):
    """A `SolveResult` with the number of iterations run and every recorded
    iterate, the starting point (iteration 0) first and the returned outcome last."""

    iterations: int
    trace: tuple[TraceRecord, ...]


def _bid_gains(worth: np.ndarray) -> np.ndarray:
    valued = worth > 0
    return valued + np.log(worth, out=np.zeros_like(worth), where=valued)


def _objective(gains: np.ndarray, bids: np.ndarray, spend: np.ndarray) -> float:
    return float(xlogy(spend, spend).sum() - np.vdot(gains, bids))


def shmyrev_objective(auction: ArcticAuction, outcome: Equilibrium) -> float:
    """Gao and Kroer's quasi-linear Shmyrev objective (their program (4)) at the
    bids behind `outcome`, bid_ij = p_j x_ij, in units of money:

        sum_j spend_j log spend_j - sum_ij (1 + log(v_ij q_j)) bid_ij,
        spend_j = sum_i bid_ij.

    Equilibria are its minimisers over bids and kept money that exhaust each
    budget, and proportional response is mirror descent on it, so it never
    increases along a run. A bid on a good the buyer does not value counts towards
    the good's spend only.
    """
    bids = outcome.allocations * outcome.prices
    gains = _bid_gains(auction.valuations * auction.supplies)
    return _objective(gains, bids, bids.sum(axis=0))


def solve(
    auction: ArcticAuction,
    *,
    tolerance: float = 1e-8,
    max_iterations: int = 100_000,
    record_every: int = 100,
) -> ProportionalResponseResult:
    """Run proportional response on `auction` from an even split of each budget
    over the goods the buyer values and money kept.

    Every `record_every`-th iterate is checked with `check_equilibrium` and added
    to the trace. The run stops at the first recorded iterate that is an
    equilibrium at `tolerance` ("optimal"), or after `max_iterations`
    ("inaccurate"). Every iterate clears the market and balances budgets by
    construction, so buyer optimality is the residual that moves. Where a buyer
    is indifferent between a good and keeping money, that residual is quadratic
    in the price error, so the default of 1e-8 leaves prices within about 1e-4.

    Working memory is a fixed number of arrays the size of the valuations
    whatever the iteration count; only the trace grows, by one record of
    `n_goods` prices per `record_every` iterations.

    Setting up the bids counts as build time; the iterations, the checks and the
    objective values count as solve time.
    """
    start = time.perf_counter()
    budgets, supplies = auction.budgets, auction.supplies
    worth = auction.valuations * supplies
    valued = worth > 0
    gains = _bid_gains(worth)
    bids = valued * (budgets / (valued.sum(axis=1) + 1))[:, None]
    kept = budgets - bids.sum(axis=1)
    spend = np.empty(auction.n_goods)
    utility = np.empty(auction.n_buyers)
    built = time.perf_counter()

    def record(iteration: int) -> tuple[TraceRecord, Equilibrium]:
        np.sum(bids, axis=0, out=spend)
        outcome = Equilibrium(
            prices=spend / supplies, allocations=bids / spend * supplies, unspent=kept
        )
        report = check_equilibrium(auction, outcome, tolerance)
        objective = _objective(gains, bids, spend)
        seconds = time.perf_counter() - built
        record = TraceRecord(iteration, seconds, outcome.prices, report, objective)
        return record, outcome

    iteration = 0
    latest, outcome = record(iteration)
    trace = [latest]
    while not latest.report.is_equilibrium and iteration < max_iterations:
        for _ in range(min(record_every, max_iterations - iteration)):
            np.sum(bids, axis=0, out=spend)
            bids *= worth
            bids /= spend
            np.sum(bids, axis=1, out=utility)
            utility += kept
            np.divide(budgets, utility, out=utility)
            bids *= utility[:, None]
            kept *= utility
            iteration += 1
        latest, outcome = record(iteration)
        trace.append(latest)

    converged = latest.report.is_equilibrium
    return ProportionalResponseResult(
        equilibrium=outcome,
        status="optimal" if converged else "inaccurate",
        detail=(
            f"buyer optimality {latest.report.buyer_optimality:.1e} "
            f"after {iteration} iterations"
        ),
        build_seconds=built - start,
        solve_seconds=time.perf_counter() - built,
        iterations=iteration,
        trace=tuple(trace),
    )
