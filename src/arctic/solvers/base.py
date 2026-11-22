"""What every solver shares: the result it returns and the shape it is called by."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from arctic.market import ArcticAuction, Equilibrium


@dataclass(frozen=True)
class SolveResult:
    """Outcome of one solver run.

    status:        "optimal" if the solver met its own stopping criteria,
                   "inaccurate" if it returns a best effort short of them,
                   "failed" if there is no outcome. `equilibrium` is None exactly
                   when the status is "failed". None of this says the outcome is
                   an equilibrium; `check_equilibrium` decides that.
    detail:        free-form explanation from the solver, e.g. an error message.
    build_seconds: wall time preparing the instance for the algorithm (model
                   construction, compilation, preprocessing).
    solve_seconds: wall time of the algorithm itself, through to the outcome.
    """

    equilibrium: Equilibrium | None
    status: Literal["optimal", "inaccurate", "failed"]
    detail: str
    build_seconds: float
    solve_seconds: float


Solver = Callable[[ArcticAuction], SolveResult]
"""A solver never raises on a valid auction; failure is a "failed" result."""
