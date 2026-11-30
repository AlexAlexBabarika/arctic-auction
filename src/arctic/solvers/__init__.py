"""Equilibrium solvers. `SOLVERS` names every configuration ready to run."""

from functools import partial

from arctic.solvers import convex, proportional_response
from arctic.solvers.base import Solver, SolveResult

SOLVERS: dict[str, Solver] = {
    "convex-clarabel": partial(convex.solve, backend="CLARABEL"),
    "convex-scs": partial(convex.solve, backend="SCS"),
    "convex-mosek": partial(convex.solve, backend="MOSEK"),
    "proportional-response": proportional_response.solve,
}

__all__ = ["SOLVERS", "SolveResult", "Solver"]
