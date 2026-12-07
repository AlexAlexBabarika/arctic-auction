"""Reference solvers: two convex programs with the Arctic equilibria as optima, in
Gurobi. Both are solved in normalised units (unit supplies, mean budget 1, worth
w_ij = v_ij q_j / money).

"eisenberg-gale", the quasi-linear Eisenberg-Gale program, the same program as
`convex.py` (Vazirani, arXiv:2511.21637, program (1)):

    max   sum_i b_i log(sum_j w_ij x_ij + s_i) - sum_i s_i
    s.t.  sum_i x_ij <= 1,  x >= 0,  s >= 0

"shmyrev", the quasi-linear Shmyrev program (Gao and Kroer, arXiv:2006.06747,
program (4); `shmyrev_objective` in `proportional_response.py`), in the bids that
proportional response and projected gradient move:

    min   sum_j p_j log p_j - sum_ij (1 + log w_ij) bid_ij
    s.t.  p_j = sum_i bid_ij,  sum_j bid_ij + s_i = b_i,  bid >= 0,  s >= 0,
          bid_ij = 0 where w_ij = 0

Neither goes through CVXPY: CVXPY's Gurobi interface has no exponential cone, so it
refuses both. Gurobi's own nonlinear API takes the logarithms directly.
"""

import time
from collections.abc import Callable
from functools import cache

import gurobipy as gp
import numpy as np
from gurobipy import GRB, nlfunc

from arctic.market import ArcticAuction, Equilibrium
from arctic.solvers.base import SolveResult

Reader = Callable[[], tuple[np.ndarray, np.ndarray, np.ndarray]]
"""Reads (prices, allocations, unspent), in normalised units, after `optimize`."""

# OptimalityTarget 1 is the local nonlinear barrier.
#
# Eisenberg-Gale: NLBarCFeasTol (complementarity, default 1e-8) is the only
# tolerance that changes the outcome on random_auction(seed, 100, 400). At the
# default, budget balance reaches 2.1e-6, above the checker's 1e-6. At 1e-9 the worst
# residual over seeds 0 to 9 is 7.0e-7, too close to 1e-6. At 1e-10 it is 2.2e-8,
# for about 4% more solve time (0.56 s against 0.54 s per instance). Tightening the
# primal and dual feasibility tolerances (NLBarPFeasTol, NLBarDFeasTol) to 1e-8
# changed nothing.
#
# Shmyrev: budgets balance and markets clear by construction, so buyer optimality is
# the residual, and again only NLBarCFeasTol matters. Worst over seeds 0 to 9 at
# Gurobi's defaults: 3.4e-8 (20 by 8), 1.4e-7 (40 by 30), 4.7e-7 (400 by 100) and
# 1.5e-6 (100 by 400), above the checker's 1e-6. At 1e-10: 3.3e-10, 1.4e-9, 4.7e-9
# and 1.5e-8, at about 0.6 s per 100 by 400 instance. NLBarDFeasTol 1e-9 changed
# nothing.
#
# A residual of 1e-8 does not mean prices good to 1e-8. Where a buyer is
# indifferent, the residual grows with the square of the price error. Over 96
# random instances the two programs' prices differed by up to 6.8e-6. Against
# outcomes refined to 1e-13, Eisenberg-Gale prices were off by up to 8.6e-6 and
# Shmyrev prices by up to 1.9e-6.
DEFAULTS: dict[str, dict[str, int | float]] = {
    "eisenberg-gale": {"OptimalityTarget": 1, "NLBarCFeasTol": 1e-10},
    "shmyrev": {"OptimalityTarget": 1, "NLBarCFeasTol": 1e-10},
}

# GRB.Status is an instance whose constants live on its class, so read them with
# dir(), not vars().
_STATUS_NAMES = {
    getattr(GRB.Status, name): name for name in dir(GRB.Status) if name.isupper()
}


@cache
def _environment() -> gp.Env:
    """The process's one Gurobi environment, started on first use.

    Starting it checks the licence, which for a WLS licence is a network round
    trip. A failed start raises and is not cached, so the next call retries.
    """
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    return env


def _failure(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def _eisenberg_gale(model: gp.Model, budgets: np.ndarray, worth: np.ndarray) -> Reader:
    n_buyers, n_goods = worth.shape
    x = model.addMVar((n_buyers, n_goods), lb=0.0)
    s = model.addMVar(n_buyers, lb=0.0)
    u = model.addMVar(n_buyers, lb=0.0)
    t = model.addMVar(n_buyers, lb=-GRB.INFINITY)
    model.addConstr(x.sum(axis=0) <= 1)
    model.addConstr(u == (worth * x).sum(axis=1) + s)
    for i in range(n_buyers):
        log_utility = nlfunc.log(u[i].item())
        model.addNLConstr(t[i].item() - log_utility, GRB.LESS_EQUAL, 0.0)
    model.setObjective(budgets @ t - s.sum(), GRB.MAXIMIZE)

    def read() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        allocations, unspent = np.asarray(x.X), np.asarray(s.X)
        utility = (worth * allocations).sum(axis=1) + unspent
        # Gurobi gives no duals (Pi) for nonlinear models, so prices come from the
        # optimality condition p_j >= b_i w_ij / u_i, with equality wherever
        # x_ij > 0.
        prices = (budgets[:, None] * worth / utility[:, None]).max(axis=0)
        return prices, allocations, unspent

    return read


def _shmyrev(model: gp.Model, budgets: np.ndarray, worth: np.ndarray) -> Reader:
    n_buyers, n_goods = worth.shape
    valued = worth > 0
    log_worth = np.log(worth, out=np.zeros_like(worth), where=valued)
    bids = model.addMVar(
        (n_buyers, n_goods), lb=0.0, ub=np.where(valued, GRB.INFINITY, 0.0)
    )
    kept = model.addMVar(n_buyers, lb=0.0)
    # Spend is deliberately unbounded. Gao and Kroer's Lemma 2 bounds it at
    # equilibrium, but a price often sits exactly on the upper bound (the highest
    # valuation, when a buyer who keeps money buys the good), and the barrier
    # converges badly onto it: buyer optimality stalls at 3e-6 on 20 by 8, 40 by 30
    # and 400 by 100 at any tolerance, against 3e-10 to 4e-9 without the bounds.
    spend = model.addMVar(n_goods, lb=0.0)
    entropy = model.addMVar(n_goods, lb=-GRB.INFINITY)
    model.addConstr(bids.sum(axis=1) + kept == budgets)
    model.addConstr(spend == bids.sum(axis=0))
    # p log p as epigraph constraints: as accurate as a nonlinear objective and
    # about 40% faster.
    for j in range(n_goods):
        p = spend[j].item()
        model.addNLConstr(entropy[j].item() - p * nlfunc.log(p), GRB.GREATER_EQUAL, 0.0)
    gains = np.where(valued, 1 + log_worth, 0.0)
    model.setObjective(entropy.sum() - (gains * bids).sum(), GRB.MINIMIZE)

    def read() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        bid, unspent = np.asarray(bids.X), np.asarray(kept.X)
        prices = bid.sum(axis=0)
        shares = np.divide(bid, prices, out=np.zeros_like(bid), where=prices > 0)
        return prices, shares, unspent

    return read


_PROGRAMS: dict[str, Callable[[gp.Model, np.ndarray, np.ndarray], Reader]] = {
    "eisenberg-gale": _eisenberg_gale,
    "shmyrev": _shmyrev,
}
PROGRAMS: tuple[str, ...] = tuple(_PROGRAMS)


def solve(
    auction: ArcticAuction, program: str = "eisenberg-gale", **params: int | float
) -> SolveResult:
    """Solve `auction` with Gurobi's local nonlinear barrier on `program`, one of
    `PROGRAMS`.

    `params` are Gurobi parameters, overriding the program's `DEFAULTS`. Any
    Gurobi error, such as a missing licence or a model too large for the licence
    that ships with gurobipy, gives a "failed" result rather than an exception.

    Both programs are convex, so the local optimum Gurobi finds is the global one.
    The outcome is returned as the solver produced it (allocations and unspent
    money, or bids and kept money), so `check_equilibrium` measures the solver's
    real error.

    Starting the Gurobi environment (the licence check) counts as neither build
    nor solve time. Building the model counts as build time; `optimize` and
    reading the outcome count as solve time.
    """
    if program not in _PROGRAMS:
        return SolveResult(
            equilibrium=None,
            status="failed",
            detail=f"unknown program {program!r}; expected one of {PROGRAMS}",
            build_seconds=0.0,
            solve_seconds=0.0,
        )
    try:
        env = _environment()
    except Exception as error:
        return SolveResult(
            equilibrium=None,
            status="failed",
            # Starting the environment is the licence check. Its errors (no
            # licence, token server unreachable, unauthorised) do not always say
            # "licence", which is what callers key on to skip.
            detail=f"Gurobi licence check failed: {_failure(error)}",
            build_seconds=0.0,
            solve_seconds=0.0,
        )

    start = time.perf_counter()
    modelled = None
    status, detail, equilibrium = "failed", "", None
    money = auction.budgets.mean()
    budgets = auction.budgets / money
    worth = auction.valuations * auction.supplies / money
    try:
        with gp.Model(env=env) as model:
            read = _PROGRAMS[program](model, budgets, worth)
            for name, value in (DEFAULTS[program] | params).items():
                model.setParam(name, value)

            modelled = time.perf_counter()
            model.optimize()

            detail = _STATUS_NAMES.get(model.Status, str(model.Status))
            # Both programs are convex: a local optimum is the global one.
            if model.Status in (GRB.OPTIMAL, GRB.LOCALLY_OPTIMAL):
                status = "optimal"
            elif model.SolCount > 0:
                status = "inaccurate"
            if status != "failed":
                prices, allocations, unspent = read()
                equilibrium = Equilibrium(
                    prices=prices * money / auction.supplies,
                    allocations=allocations * auction.supplies,
                    unspent=unspent * money,
                )
    except Exception as error:
        status, detail, equilibrium = "failed", _failure(error), None

    stop = time.perf_counter()
    if modelled is None:
        modelled = stop
    return SolveResult(
        equilibrium=equilibrium,
        status=status,
        detail=detail,
        build_seconds=modelled - start,
        solve_seconds=stop - modelled,
    )
