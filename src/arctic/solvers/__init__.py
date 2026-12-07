"""Equilibrium solvers. `SOLVERS` names every configuration ready to run."""

from functools import partial

from arctic.solvers import convex, gurobi, projected_gradient, proportional_response
from arctic.solvers.base import Solver, SolveResult

SOLVERS: dict[str, Solver] = {
    "convex-clarabel": partial(convex.solve, backend="CLARABEL"),
    "convex-scs": partial(convex.solve, backend="SCS"),
    "convex-mosek": partial(convex.solve, backend="MOSEK"),
    "convex-gurobi": gurobi.solve,
    "shmyrev-gurobi": partial(gurobi.solve, program="shmyrev"),
    "proportional-response": proportional_response.solve,
    "projected-gradient": projected_gradient.solve,
}

__all__ = ["SOLVERS", "SolveResult", "Solver"]
