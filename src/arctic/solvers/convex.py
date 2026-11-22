"""Reference solver: the quasi-linear Eisenberg-Gale convex program, via CVXPY.

    max   sum_i b_i log(sum_j v_ij x_ij + s_i) - sum_i s_i
    s.t.  sum_i x_ij <= q_j,  x >= 0,  s >= 0

Prices are the duals of the supply constraints (Vazirani, arXiv:2511.21637, program (1)).
"""

import time

import cvxpy as cp

from arctic.market import ArcticAuction, Equilibrium
from arctic.solvers.base import SolveResult


def solve(
    auction: ArcticAuction, backend: str = "CLARABEL", **backend_options
) -> SolveResult:
    """Solve `auction` with the CVXPY solver named `backend`.

    The outcome is returned as the backend produced it (unspent money is the
    solver's variable, not recomputed from budgets), so `check_equilibrium`
    measures the solver's real error. Any backend error, such as a missing
    licence, gives a "failed" result rather than an exception.

    The program is solved in normalised units (unit supplies, mean budget 1),
    so accuracy does not depend on the units of money or quantity.

    Building the CVXPY model and compiling it to the backend's form count as
    build time; everything the backend then does counts as solve time.
    """
    start = time.perf_counter()
    money = auction.budgets.mean()
    b = auction.budgets / money
    v = auction.valuations * auction.supplies / money
    x = cp.Variable(v.shape, nonneg=True)
    s = cp.Variable(b.size, nonneg=True)
    supply = cp.sum(x, axis=0) <= 1
    utility = cp.sum(cp.multiply(v, x), axis=1) + s
    problem = cp.Problem(cp.Maximize(b @ cp.log(utility) - cp.sum(s)), [supply])

    modelled = time.perf_counter()

    status, detail, equilibrium = "failed", "", None
    try:
        problem.solve(solver=backend, **backend_options)
    except Exception as error:
        detail = f"{type(error).__name__}: {error}"
    else:
        detail = problem.status
        if problem.status == cp.OPTIMAL:
            status = "optimal"
        elif problem.status == cp.OPTIMAL_INACCURATE:
            status = "inaccurate"
    if status != "failed":
        equilibrium = Equilibrium(
            prices=supply.dual_value * money / auction.supplies,
            allocations=x.value * auction.supplies,
            unspent=s.value * money,
        )
    compilation = problem.compilation_time or 0.0
    stop = time.perf_counter()
    return SolveResult(
        equilibrium=equilibrium,
        status=status,
        detail=detail,
        build_seconds=modelled - start + compilation,
        solve_seconds=stop - modelled - compilation,
    )
