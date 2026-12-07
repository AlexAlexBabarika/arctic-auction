"""The measurements of proportional response against a reference equilibrium."""

import csv

import numpy as np
import pytest

from arctic.convergence import (
    find_reference,
    main,
    parse_sizes,
    stored_outcome,
    tail_rate,
    trace_rows,
)
from arctic.instances import ANALYTIC_CASES, random_auction
from arctic.solvers import convex
from arctic.solvers.base import SolveResult
from arctic.solvers.proportional_response import solve


def store(outcome, folder):
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / "prices.csv", outcome.prices[None], delimiter=",")
    np.savetxt(folder / "allocations.csv", outcome.allocations, delimiter=",")
    np.savetxt(folder / "unspent.csv", outcome.unspent[None], delimiter=",")


@pytest.mark.parametrize("case", ANALYTIC_CASES, ids=lambda case: case.name)
def test_every_iterate_is_within_the_bound_of_an_exact_reference(case):
    result = solve(case.auction, tolerance=0.0, max_iterations=200, record_every=1)
    rows = trace_rows(case.auction, result, case.equilibrium)
    assert rows[0]["bound"] == np.inf
    for row in rows[1:]:
        assert -1e-12 <= row["price_kl"] <= row["gap"] + 1e-12
        assert row["gap"] <= row["bound"] + 1e-12
    assert rows[-1]["gap"] < rows[0]["gap"] / 100
    assert rows[-1]["price_error"] < rows[0]["price_error"] / 10


def test_distances_do_not_depend_on_the_units_of_money():
    def rows(scale):
        auction = random_auction(2, 20, 8, money_scale=scale)
        reference, _, _ = find_reference(auction)
        return trace_rows(auction, solve(auction, max_iterations=50), reference)

    for plain, scaled in zip(rows(1.0), rows(1e3)):
        for measure in ("objective", "gap", "price_kl", "price_error", "bound"):
            assert scaled[measure] == pytest.approx(plain[measure], rel=1e-6, abs=1e-9)


def test_distances_are_left_out_without_a_reference():
    auction = random_auction(2, 20, 8)
    rows = trace_rows(auction, solve(auction, max_iterations=50), None)
    assert set(rows[-1]) == {
        "iteration",
        "seconds",
        "buyer_optimality",
        "objective",
        "bound",
    }


def test_a_stored_outcome_that_passes_is_the_reference(tmp_path):
    case = ANALYTIC_CASES[5]
    store(case.equilibrium, tmp_path)
    reference, source, residual = find_reference(case.auction, tmp_path)
    assert source == "stored"
    assert residual < 1e-12
    np.testing.assert_array_equal(reference.prices, case.equilibrium.prices)
    np.testing.assert_array_equal(reference.unspent, case.equilibrium.unspent)


def test_unspent_money_defaults_to_none(tmp_path):
    case = ANALYTIC_CASES[4]
    store(case.equilibrium, tmp_path)
    (tmp_path / "unspent.csv").unlink()
    np.testing.assert_array_equal(stored_outcome(tmp_path).unspent, [0, 0])


def test_a_stored_outcome_that_fails_gives_way_to_clarabel(tmp_path):
    auction = random_auction(2, 20, 8)
    solved, _, _ = find_reference(auction)
    store(solved, tmp_path)
    np.savetxt(tmp_path / "prices.csv", 2 * solved.prices[None], delimiter=",")
    reference, source, residual = find_reference(auction, tmp_path)
    assert source.startswith("Clarabel (stored off by ")
    assert residual < 1e-8
    np.testing.assert_array_equal(reference.prices, solved.prices)


def test_a_stored_outcome_for_another_auction_gives_way_to_clarabel(tmp_path):
    store(ANALYTIC_CASES[6].equilibrium, tmp_path)
    _, source, _ = find_reference(random_auction(2, 20, 8), tmp_path)
    assert source.startswith("Clarabel (stored unusable: ")


def test_there_is_no_reference_when_nothing_passes(monkeypatch):
    failed = SolveResult(None, "failed", "SolverError", 0.0, 0.0)
    monkeypatch.setattr(convex, "solve", lambda *args, **options: failed)
    assert find_reference(ANALYTIC_CASES[0].auction) == (
        None,
        "none (Clarabel unusable: no outcome)",
        None,
    )


def test_tail_rate_is_the_slope_over_the_last_tenth_of_the_run():
    rows = tuple({"iteration": t, "gap": 5.0 / t} for t in range(1, 1001))
    assert tail_rate(rows, 1e-12) == pytest.approx(-1)
    assert tail_rate(rows, None) is None
    assert tail_rate(rows, 1.0) is None


def test_sizes_are_given_as_buyers_x_goods_or_as_two_numbers():
    assert parse_sizes(["100x400", "400x100"]) == [(100, 400), (400, 100)]
    assert parse_sizes(["100", "400"]) == [(100, 400)]
    with pytest.raises(ValueError):
        parse_sizes(["100"])


def test_sweep_writes_every_recorded_iterate_and_draws_them(tmp_path, capsys):
    table, picture = tmp_path / "runs.csv", tmp_path / "runs.png"
    arguments = ["6x4", "8x5", "--seed", "0", "1", "--tolerance", "0"]
    arguments += ["--max-iterations", "200", "--record-every", "20"]
    assert main([*arguments, "--csv", str(table), "--plot", str(picture)]) == 0

    with table.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 4 * 11
    assert {(row["n_buyers"], row["n_goods"], row["seed"]) for row in rows} == {
        ("6", "4", "0"),
        ("6", "4", "1"),
        ("8", "5", "0"),
        ("8", "5", "1"),
    }
    assert [row["iteration"] for row in rows[:11]] == [
        str(t) for t in range(0, 201, 20)
    ]
    assert all(row["reference"] == "Clarabel" for row in rows)
    assert all(float(row["gap"]) <= float(row["bound"]) for row in rows)
    assert picture.stat().st_size > 0
    summary = capsys.readouterr().out.split("instance ")[-1]
    assert summary.count("inaccurate") == 4
    assert "8x5-density0.7-seed1" in summary


def test_exported_instances_take_stored_outcomes_as_references(tmp_path, capsys):
    assert main(["6x4", "--seed", "3", "--export", str(tmp_path)]) == 0
    folder = tmp_path / "6x4-density0.7-seed3"
    auction = random_auction(3, 6, 4)
    np.testing.assert_array_equal(
        np.loadtxt(folder / "valuations.csv", delimiter=","), auction.valuations
    )
    np.testing.assert_array_equal(
        np.loadtxt(folder / "budgets.csv", delimiter=","), auction.budgets
    )
    np.testing.assert_array_equal(
        np.loadtxt(folder / "supplies.csv", delimiter=","), auction.supplies
    )
    assert "after" not in capsys.readouterr().out

    store(find_reference(auction)[0], folder)
    arguments = ["6x4", "--seed", "3", "--max-iterations", "100"]
    assert main([*arguments, "--references", str(tmp_path)]) == 0
    assert (
        "6x4-density0.7-seed3, reference: stored, residual" in capsys.readouterr().out
    )
