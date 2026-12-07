"""Behaviour specific to the Gurobi solver; shared behaviour is in test_solvers."""

from functools import partial

import gurobipy as gp
import numpy as np
import pytest

from arctic.equilibrium import check_equilibrium
from arctic.instances import ANALYTIC_CASES, random_auction
from arctic.solvers import SOLVERS, gurobi


def skip_if_unlicensed(*results):
    for result in results:
        if result.status == "failed" and "licen" in result.detail.lower():
            pytest.skip("Gurobi is not licensed for this size on this machine")


def test_registered_as_convex_gurobi():
    assert SOLVERS["convex-gurobi"] is gurobi.solve


def test_shmyrev_registered_as_shmyrev_gurobi():
    solver = SOLVERS["shmyrev-gurobi"]
    assert isinstance(solver, partial)
    assert solver.func is gurobi.solve
    assert solver.keywords == {"program": "shmyrev"}


def test_environment_error_is_a_failed_result(monkeypatch):
    def no_licence():
        raise gp.GurobiError(10009, "No Gurobi license found")

    monkeypatch.setattr(gurobi, "_environment", no_licence)
    result = gurobi.solve(ANALYTIC_CASES[0].auction)
    assert result.status == "failed"
    assert result.equilibrium is None
    assert "license" in result.detail.lower()
    assert result.build_seconds >= 0 and result.solve_seconds >= 0


def test_unreachable_licence_server_is_a_licence_failure(monkeypatch):
    def offline():
        raise gp.GurobiError(10022, "Failed to connect to token.gurobi.com:443")

    monkeypatch.setattr(gurobi, "_environment", offline)
    result = gurobi.solve(ANALYTIC_CASES[0].auction)
    assert result.status == "failed"
    assert "licen" in result.detail.lower()
    assert "token.gurobi.com" in result.detail


def test_detail_names_the_gurobi_status():
    result = gurobi.solve(ANALYTIC_CASES[0].auction)
    skip_if_unlicensed(result)
    assert result.detail == "OPTIMAL"


def test_unknown_parameter_is_a_failed_result():
    result = gurobi.solve(ANALYTIC_CASES[0].auction, NoSuchParameter=1)
    if "licence check" in result.detail:
        pytest.skip("Gurobi is not licensed on this machine")
    assert result.status == "failed"
    assert result.equilibrium is None
    assert "NoSuchParameter" in result.detail


def test_stopped_early_is_never_optimal():
    result = gurobi.solve(random_auction(0, 8, 20), NLBarIterLimit=1)
    skip_if_unlicensed(result)
    assert result.status in ("inaccurate", "failed")
    assert (result.equilibrium is None) == (result.status == "failed")
    assert result.detail == "ITERATION_LIMIT"


def test_locally_optimal_counts_as_optimal():
    result = gurobi.solve(ANALYTIC_CASES[0].auction, program="shmyrev")
    skip_if_unlicensed(result)
    assert result.status == "optimal"
    assert result.detail == "LOCALLY_OPTIMAL"


def test_unknown_program_is_a_failed_result():
    result = gurobi.solve(ANALYTIC_CASES[0].auction, program="no-such-program")
    assert result.status == "failed"
    assert result.equilibrium is None
    assert "no-such-program" in result.detail


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize(
    "size", [(100, 400), (400, 100)], ids=lambda s: "x".join(map(str, s))
)
@pytest.mark.parametrize("program", gurobi.PROGRAMS)
def test_programs_pass_at_1e_6(program, size, seed):
    auction = random_auction(seed, *size)
    result = gurobi.solve(auction, program=program)
    skip_if_unlicensed(result)
    assert result.status == "optimal", result.detail
    assert result.equilibrium is not None
    assert check_equilibrium(auction, result.equilibrium, 1e-6).violations == ()


@pytest.mark.parametrize("seed", range(3))
def test_programs_agree_on_prices(seed):
    auction = random_auction(seed, 100, 400)
    results = [gurobi.solve(auction, program=p) for p in gurobi.PROGRAMS]
    skip_if_unlicensed(*results)
    eisenberg_gale, shmyrev = (r.equilibrium for r in results)
    assert eisenberg_gale is not None and shmyrev is not None
    np.testing.assert_allclose(shmyrev.prices, eisenberg_gale.prices, rtol=1e-6)
