"""Equilibrium solvers. `SOLVERS` names every configuration ready to run."""

from functools import partial

from arctic.solvers import convex
from arctic.solvers.base import Solver, SolveResult

SOLVERS: dict[str, Solver] = {
    "convex-clarabel": partial(convex.solve, backend="CLARABEL"),
    "convex-scs": partial(convex.solve, backend="SCS"),
    "convex-mosek": partial(convex.solve, backend="MOSEK"),
}

__all__ = ["SOLVERS", "SolveResult", "Solver"]
