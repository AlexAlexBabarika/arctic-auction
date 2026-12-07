"""Projected gradient with line search on the quasi-linear Shmyrev program.

Each buyer splits her budget into bids on the goods she values and money kept, as in
proportional response, and the splits are moved against the gradient of
`shmyrev_objective` and projected back onto the splits that exhaust each budget:

    spend_j = sum_i bid_ij           gradient_ij = log(spend_j / (v_ij q_j))
    (bid_i, kept_i) <- projection of (bid_i - step * gradient_i, kept_i)

Gao and Kroer (arXiv:2006.06747) prove that this converges linearly (Theorems 4
and 6), where proportional response is only known to converge like 1/t. Following
them:

- The term spend_j log spend_j is replaced, outside bounds that the equilibrium
  spend always satisfies (their Lemma 2), by the quadratic that continues it
  smoothly. The minimisers are unchanged and the gradient stays finite when a
  good's spend approaches zero. Inside the bounds the objective is
  `shmyrev_objective` exactly.
- The step comes from their backtracking line search (Appendix A.5, Algorithm 1):
  try the last step, or 1.02 times it if that step was accepted at once, and
  multiply it by 0.8 until the objective lies below its quadratic model.

The work is done in normalised units (unit supplies, mean budget 1), so the steps
do not depend on the units of money or quantity.
"""

import time
from dataclasses import dataclass

import numpy as np
from scipy.special import xlogy

from arctic.equilibrium import check_equilibrium
from arctic.market import ArcticAuction, Equilibrium
from arctic.solvers.base import SolveResult
from arctic.solvers.proportional_response import TraceRecord, shmyrev_objective

INCREASE = 1.02
DECREASE = 0.8
LONGEST_STEP = 1e8
"""The first step tried, and the longest allowed, as a multiple of the step that
needs no line search. The search settles far below it."""


@dataclass(frozen=True)
class ProjectedGradientResult(SolveResult):
    """A `SolveResult` with the number of iterations run, the number of
    projections they took (one per step tried), and every recorded iterate, the
    starting point (iteration 0) first and the returned outcome last."""

    iterations: int
    projections: int
    trace: tuple[TraceRecord, ...]


def project_rows(
    points: np.ndarray, allowed: np.ndarray, totals: np.ndarray
) -> np.ndarray:
    """The nearest point to each row of `points` that is nonnegative, zero where
    not `allowed`, and sums to the row's entry of `totals`. Every row must allow
    some entry and have a positive total."""
    ranked = -np.sort(-np.where(allowed, points, -np.inf), axis=1)
    present = np.isfinite(ranked)
    excess = np.cumsum(np.where(present, ranked, 0.0), axis=1) - totals[:, None]
    counts = np.arange(1, points.shape[1] + 1)
    with np.errstate(invalid="ignore"):
        kept = (present & (ranked * counts > excess)).sum(axis=1)
    shift = excess[np.arange(len(totals)), kept - 1] / kept
    return np.where(allowed, np.maximum(points - shift[:, None], 0.0), 0.0)


def spend_bounds(worth: np.ndarray, budgets: np.ndarray) -> tuple[np.ndarray, ...]:
    """Lower and upper bounds on what is spent on each good at equilibrium, for
    unit supplies (Gao and Kroer, Lemma 2): the largest over buyers of
    v_ij b_i / (sum_k v_ik + b_i), and the largest valuation."""
    share = budgets / (worth.sum(axis=1) + budgets)
    return (worth * share[:, None]).max(axis=0), worth.max(axis=0)


def solve(
    auction: ArcticAuction,
    *,
    start: Equilibrium | None = None,
    tolerance: float = 1e-8,
    max_iterations: int = 100_000,
    record_every: int = 100,
) -> ProjectedGradientResult:
    """Run projected gradient with line search on `auction`.

    It starts from the bids and kept money behind `start` (bid_ij = p_j x_ij),
    moved to the nearest splits that exhaust each budget, so that another
    solver's outcome can be refined; without `start`, from proportional
    response's even split.

    Every `record_every`-th iterate is checked with `check_equilibrium` and added
    to the trace, with its `shmyrev_objective`. The run stops at the first
    recorded iterate that is an equilibrium at `tolerance` ("optimal"), or after
    `max_iterations` ("inaccurate"). Every iterate balances budgets by
    construction, and clears the market unless nothing at all is bid on a good,
    which is then left unsold.

    Each step tried costs one projection: a sort of every buyer's row. A step no
    longer than 1 / L, with L = n_buyers / (smallest lower bound on a good's
    spend) bounding the curvature, is accepted without the test, so the search
    always ends.

    Setting up the bounds and the starting point counts as build time; the
    iterations, the checks and the objective values count as solve time.
    """
    began = time.perf_counter()
    money, supplies = auction.budgets.mean(), auction.supplies
    budgets = auction.budgets / money
    worth = auction.valuations * supplies / money
    n_buyers, n_goods = worth.shape
    valued = worth > 0
    allowed = np.column_stack([valued, np.ones(n_buyers, dtype=bool)])
    log_worth = np.log(worth, out=np.zeros_like(worth), where=valued)
    lowest, highest = spend_bounds(worth, budgets)
    safe_step = lowest.min() / n_buyers
    if start is None:
        splits = allowed * (budgets / allowed.sum(axis=1))[:, None]
    else:
        behind = np.column_stack([start.allocations * start.prices, start.unspent])
        splits = project_rows(behind / money, allowed, budgets)
    gradient = np.zeros_like(splits)
    built = time.perf_counter()

    def curve(spend: np.ndarray) -> np.ndarray:
        inside = np.clip(spend, lowest, highest)
        beyond = spend - inside
        return (
            xlogy(inside, inside)
            + (1 + np.log(inside)) * beyond
            + beyond**2 / (2 * inside)
        )

    def slope(spend: np.ndarray) -> np.ndarray:
        inside = np.clip(spend, lowest, highest)
        return 1 + np.log(inside) + (spend - inside) / inside

    def above_tangent(spend: np.ndarray, change: np.ndarray) -> float:
        """How far the curve at `spend + change` lies above its tangent at
        `spend`, summed over goods. Inside the bounds this is a Kullback-Leibler
        divergence, computed so that it keeps its accuracy when `change` is tiny."""
        moved = spend + change
        within = (
            (spend >= lowest)
            & (spend <= highest)
            & (moved >= lowest)
            & (moved <= highest)
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = change / spend
            divergence = spend * ((1 + ratio) * np.log1p(ratio) - ratio)
        tangent = curve(spend) + slope(spend) * change
        return float(np.where(within, divergence, curve(moved) - tangent).sum())

    def record(iteration: int) -> tuple[TraceRecord, Equilibrium]:
        bids = splits[:, :n_goods]
        spend = bids.sum(axis=0)
        shares = np.divide(bids, spend, out=np.zeros_like(bids), where=spend > 0)
        outcome = Equilibrium(
            prices=spend * money / supplies,
            allocations=shares * supplies,
            unspent=splits[:, n_goods] * money,
        )
        report = check_equilibrium(auction, outcome, tolerance)
        objective = shmyrev_objective(auction, outcome)
        seconds = time.perf_counter() - built
        record = TraceRecord(iteration, seconds, outcome.prices, report, objective)
        return record, outcome

    iteration = projections = 0
    step, shortened = LONGEST_STEP * safe_step, True
    latest, outcome = record(iteration)
    trace = [latest]
    while not latest.report.is_equilibrium and iteration < max_iterations:
        for _ in range(min(record_every, max_iterations - iteration)):
            spend = splits[:, :n_goods].sum(axis=0)
            np.subtract(slope(spend) - 1, log_worth, out=gradient[:, :n_goods])
            gradient[:, :n_goods] *= valued
            if not shortened:
                step = min(INCREASE * step, LONGEST_STEP * safe_step)
            shortened = False
            while True:
                moved = project_rows(splits - step * gradient, allowed, budgets)
                projections += 1
                change = moved - splits
                model = np.vdot(change, change) / (2 * step)
                rise = above_tangent(spend, change[:, :n_goods].sum(axis=0))
                if step <= safe_step or rise <= model:
                    break
                step *= DECREASE
                shortened = True
            splits = moved
            iteration += 1
        latest, outcome = record(iteration)
        trace.append(latest)

    converged = latest.report.is_equilibrium
    return ProjectedGradientResult(
        equilibrium=outcome,
        status="optimal" if converged else "inaccurate",
        detail=(
            f"buyer optimality {latest.report.buyer_optimality:.1e} "
            f"after {iteration} iterations and {projections} projections"
        ),
        build_seconds=built - began,
        solve_seconds=time.perf_counter() - built,
        iterations=iteration,
        projections=projections,
        trace=tuple(trace),
    )
