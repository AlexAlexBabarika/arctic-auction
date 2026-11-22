"""Behaviour specific to the CVXPY solver; shared behaviour is in test_solvers."""

import pytest

from arctic.equilibrium import check_equilibrium
from arctic.instances import ANALYTIC_CASES, random_auction
from arctic.solvers.convex import solve

TIGHT = dict(tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10)
TIGHT_TOLERANCE = 1e-4


@pytest.mark.parametrize("seed", range(10))
def test_backend_options_tighten_the_outcome(seed):
    auction = random_auction(seed, 20, 8)
    result = solve(auction, "CLARABEL", **TIGHT)
    assert result.status == "optimal"
    report = check_equilibrium(auction, result.equilibrium, TIGHT_TOLERANCE)
    assert report.violations == ()


def test_backend_error_is_a_failed_result():
    result = solve(ANALYTIC_CASES[0].auction, "NO_SUCH_BACKEND")
    assert result.status == "failed"
    assert result.equilibrium is None
    assert "NO_SUCH_BACKEND" in result.detail
    assert result.build_seconds >= 0 and result.solve_seconds >= 0
