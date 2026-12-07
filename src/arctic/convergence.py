"""Measure proportional response on random auctions: iterations, residuals, memory,
and its distance from a reference equilibrium beside the bound that applies to it.

For each size and seed this prints recorded iterates at roughly geometric spacing,
then the totals. Memory is the peak traced by tracemalloc during the solve, trace
included. `--csv` writes every recorded iterate and `--plot` draws them.

Gao and Kroer (arXiv:2006.06747, Theorem 7) bound iterate t, for unit supplies, by

    KL(p_t || p*)  <=  phi(b_t) - phi*  <=  ||B||_1 log(m + 1) / t,

with phi the objective in `shmyrev_objective`, p* the equilibrium prices, ||B||_1
the total budget and m the number of goods. The three are reported here per unit of
total budget, as "price KL", "gap" and "bound", with prices taken as spend per good
(p_j q_j) so that supplies need not be 1. They need a reference equilibrium: the
outcome stored for the instance under `--references`, or else Clarabel at its
tightest tolerances, and only if `check_equilibrium` passes it at 1e-8. The
reference's own residual is printed with it: a gap or price KL within about 100
times that residual says more about the reference than about the run.

`--export` writes the instances out so that a solver outside this package can
store its outcomes for `--references`.

uv run python -m arctic.convergence 100x400 --seed 0
uv run python -m arctic.convergence 100x100 400x100 --seed 0 1 2 --csv runs.csv --plot runs.png
"""

import argparse
import csv
import sys
import tracemalloc
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path

import numpy as np
from scipy.special import kl_div

from arctic.equilibrium import EquilibriumReport, check_equilibrium
from arctic.instances import random_auction
from arctic.market import ArcticAuction, Equilibrium
from arctic.solvers import convex, proportional_response
from arctic.solvers.proportional_response import (
    ProportionalResponseResult,
    shmyrev_objective,
)

ROWS = 20
OPTIONS = {"tolerance": float, "max_iterations": int, "record_every": int}
REFERENCE_TOLERANCE = 1e-8
CLARABEL_TIGHTEST = {"tol_gap_abs": 1e-12, "tol_gap_rel": 1e-12, "tol_feas": 1e-12}
MEASURES = (
    "iteration",
    "seconds",
    "buyer_optimality",
    "objective",
    "gap",
    "price_kl",
    "price_error",
    "bound",
)
"""One row per recorded iterate. `objective`, `gap`, `price_kl` and `bound` are per
unit of total budget; `price_error` is the largest relative error of a price.
`gap`, `price_kl` and `price_error` are missing when there is no reference."""


@dataclass(frozen=True)
class Measurement:
    """One proportional response run on `random_auction(seed, n_buyers, n_goods,
    density=density)`, with the peak memory of the solve, where the reference
    equilibrium came from (or why there is none), the worst of the reference's
    residuals, and the `MEASURES` of every recorded iterate."""

    n_buyers: int
    n_goods: int
    density: float
    seed: int
    result: ProportionalResponseResult
    peak_bytes: int
    reference: str
    reference_residual: float | None
    rows: tuple[dict[str, float], ...]

    @property
    def name(self) -> str:
        return instance_name(self.n_buyers, self.n_goods, self.density, self.seed)


def instance_name(n_buyers: int, n_goods: int, density: float, seed: int) -> str:
    return f"{n_buyers}x{n_goods}-density{density:g}-seed{seed}"


def worst_residual(report: EquilibriumReport) -> float:
    return max(
        report.nonnegativity,
        report.market_clearing,
        report.budget_balance,
        report.buyer_optimality,
    )


def export(auction: ArcticAuction, folder: Path) -> None:
    """Write `auction` to `folder` as budgets.csv and supplies.csv (one row each)
    and valuations.csv (one row per buyer), for a solver outside this package."""
    folder.mkdir(parents=True, exist_ok=True)
    np.savetxt(folder / "budgets.csv", auction.budgets[None], delimiter=",")
    np.savetxt(folder / "supplies.csv", auction.supplies[None], delimiter=",")
    np.savetxt(folder / "valuations.csv", auction.valuations, delimiter=",")


def stored_outcome(folder: Path) -> Equilibrium:
    """The outcome a solver outside this package left in `folder`: prices.csv,
    allocations.csv and, unless every buyer spends her whole budget, unspent.csv."""
    allocations = np.loadtxt(folder / "allocations.csv", delimiter=",", ndmin=2)
    unspent = folder / "unspent.csv"
    return Equilibrium(
        prices=np.loadtxt(folder / "prices.csv", delimiter=",", ndmin=1),
        allocations=allocations,
        unspent=np.loadtxt(unspent, delimiter=",", ndmin=1)
        if unspent.exists()
        else np.zeros(len(allocations)),
    )


def find_reference(
    auction: ArcticAuction, folder: Path | None = None
) -> tuple[Equilibrium | None, str, float | None]:
    """An equilibrium of `auction` to measure against, where it came from, and the
    worst of its residuals.

    The outcome stored in `folder` is tried first, then Clarabel at its tightest
    tolerances. The first that `check_equilibrium` passes at `REFERENCE_TOLERANCE`
    is used, and its source says if the other was turned down. If neither passes
    there is no reference, and the source says why.
    """

    def candidates():
        if folder is not None and (folder / "prices.csv").exists():
            yield "stored", lambda: stored_outcome(folder)
        yield (
            "Clarabel",
            lambda: convex.solve(auction, "CLARABEL", **CLARABEL_TIGHTEST).equilibrium,
        )

    turned_down = []
    for source, produce in candidates():
        try:
            candidate = produce()
            if candidate is None:
                raise ValueError("no outcome")
            report = check_equilibrium(auction, candidate, REFERENCE_TOLERANCE)
        except (OSError, ValueError) as error:
            turned_down.append(f"{source} unusable: {error}")
            continue
        if report.is_equilibrium:
            notes = f" ({', '.join(turned_down)})" if turned_down else ""
            return candidate, source + notes, worst_residual(report)
        turned_down.append(f"{source} off by {worst_residual(report):.1e}")
    return None, f"none ({', '.join(turned_down)})", None


def trace_rows(
    auction: ArcticAuction,
    result: ProportionalResponseResult,
    reference: Equilibrium | None,
) -> tuple[dict[str, float], ...]:
    """The `MEASURES` of every iterate in the trace of `result`."""
    total = auction.budgets.sum()
    if reference is not None:
        best = shmyrev_objective(auction, reference)
        target = reference.prices * auction.supplies
    rows = []
    for record in result.trace:
        row = {
            "iteration": record.iteration,
            "seconds": record.seconds,
            "buyer_optimality": record.report.buyer_optimality,
            "objective": record.objective / total,
            "bound": np.log(auction.n_goods + 1) / record.iteration
            if record.iteration
            else np.inf,
        }
        if reference is not None:
            spend = record.prices * auction.supplies
            row["gap"] = (record.objective - best) / total
            row["price_kl"] = kl_div(spend, target).sum() / total
            row["price_error"] = np.max(np.abs(spend / target - 1))
        rows.append(row)
    return tuple(rows)


def measure(
    n_buyers: int,
    n_goods: int,
    density: float,
    seed: int,
    references: Path | None = None,
    **options,
) -> Measurement:
    """Run proportional response on one random auction, with `options` passed to
    its `solve`, and compare every recorded iterate with a reference equilibrium
    found by `find_reference` in the instance's folder under `references`."""
    auction = random_auction(seed, n_buyers, n_goods, density=density)
    name = instance_name(n_buyers, n_goods, density, seed)
    reference, source, residual = find_reference(
        auction, references / name if references else None
    )
    tracemalloc.start()
    result = proportional_response.solve(auction, **options)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    rows = trace_rows(auction, result, reference)
    return Measurement(
        n_buyers, n_goods, density, seed, result, peak, source, residual, rows
    )


def tail_rate(
    rows: tuple[dict[str, float], ...], reference_residual: float | None
) -> float | None:
    """The slope of log gap against log iteration over the last tenth of the run,
    by least squares: -1 is the bound's 1/t. Gaps within 100 times the reference's
    own residual are left out, and None means fewer than three iterates remain."""
    if reference_residual is None:
        return None
    last = rows[-1]["iteration"]
    points = [
        (row["iteration"], row["gap"])
        for row in rows
        if row["iteration"] >= max(last / 10, 1)
        and row["gap"] > 100 * reference_residual
    ]
    if len(points) < 3:
        return None
    iterations, gaps = np.log(points).T
    return float(np.polyfit(iterations, gaps, 1)[0])


def report(measurement: Measurement) -> None:
    result, rows = measurement.result, measurement.rows
    referenced = measurement.reference_residual is not None
    residual = f", residual {measurement.reference_residual:.1e}" if referenced else ""
    print(f"{measurement.name}, reference: {measurement.reference}{residual}")
    steps = np.geomspace(1, max(len(rows) - 1, 1), ROWS).round().astype(int)
    columns = ["buyer_optimality"] + ["gap", "price_kl", "bound"] * referenced
    titles = {"buyer_optimality": "buyer optimality", "price_kl": "price KL"}
    header = "".join(f" {titles.get(column, column):>17}" for column in columns)
    print(f"{'iteration':>10} {'seconds':>9}{header}")
    for step in sorted({0, *steps.tolist()} & set(range(len(rows)))):
        row = rows[step]
        values = "".join(f" {row[column]:>17.2e}" for column in columns)
        print(f"{row['iteration']:>10} {row['seconds']:>9.3f}{values}")
    print(f"{result.status}: {result.detail}")
    print(f"solve time {result.solve_seconds:.3f} s, {len(rows)} iterates recorded")
    valuations = measurement.n_buyers * measurement.n_goods * 8
    print(
        f"peak memory {measurement.peak_bytes / 2**20:.2f} MiB, "
        f"{measurement.peak_bytes / valuations:.1f} times the valuations"
    )
    if referenced:
        worst = max(row["gap"] / row["bound"] for row in rows)
        rate = tail_rate(measurement.rows, measurement.reference_residual)
        fitted = "not fitted" if rate is None else f"gap ~ t^{rate:.2f}"
        print(f"largest gap / bound {worst:.3f}, last tenth of the run: {fitted}")


def summarise(measurements: list[Measurement]) -> None:
    print(
        f"{'instance':<32} {'status':>10} {'iterations':>10} {'seconds':>8} "
        f"{'buyer opt':>9} {'gap':>9} {'price KL':>9} {'rate':>6} {'MiB':>7}  reference"
    )
    for measurement in measurements:
        result, last = measurement.result, measurement.rows[-1]
        rate = tail_rate(measurement.rows, measurement.reference_residual)
        distances = "".join(
            f" {last[column]:>9.1e}" if column in last else f" {'-':>9}"
            for column in ("gap", "price_kl")
        )
        print(
            f"{measurement.name:<32} {result.status:>10} {result.iterations:>10} "
            f"{result.solve_seconds:>8.2f} {last['buyer_optimality']:>9.1e}{distances} "
            f"{'-' if rate is None else format(rate, '.2f'):>6} "
            f"{measurement.peak_bytes / 2**20:>7.2f}  {measurement.reference}"
        )


def write_csv(measurements: list[Measurement], path: Path) -> None:
    instance = ("n_buyers", "n_goods", "density", "seed")
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file, [*instance, "reference", "reference_residual", *MEASURES], restval=""
        )
        writer.writeheader()
        for measurement in measurements:
            shared = {field: getattr(measurement, field) for field in instance}
            shared["reference"] = measurement.reference
            if measurement.reference_residual is not None:
                shared["reference_residual"] = measurement.reference_residual
            writer.writerows(shared | row for row in measurement.rows)


def plot(measurements: list[Measurement], path: Path) -> None:
    """Draw every run on log-log axes: on the left its gap (solid) and price KL
    (dashed) with the bound for each number of goods, on the right its buyer
    optimality. Runs without a reference appear on the right only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def positive(rows, column):
        values = np.array([row[column] for row in rows[1:]])
        return np.where(values > 0, values, np.nan)

    figure, (distance, optimality) = plt.subplots(1, 2, figsize=(13, 5.5))
    for index, measurement in enumerate(measurements):
        rows, colour = measurement.rows, f"C{index % 10}"
        iterations = [row["iteration"] for row in rows[1:]]
        optimality.loglog(
            iterations,
            positive(rows, "buyer_optimality"),
            colour,
            label=measurement.name,
        )
        if measurement.reference_residual is not None:
            distance.loglog(iterations, positive(rows, "gap"), colour)
            distance.loglog(iterations, positive(rows, "price_kl"), colour, ls="--")
    recorded = [row["iteration"] for run in measurements for row in run.rows[1:]]
    span = np.array([min(recorded, default=1), max(recorded, default=1)])
    sizes = sorted({measurement.n_goods for measurement in measurements})
    for n_goods, style in zip(sizes, cycle((":", "-."))):
        label = f"bound, {n_goods} goods"
        distance.loglog(span, np.log(n_goods + 1) / span, "k", ls=style, label=label)
    distance.set_title("Gap (solid) and price KL (dashed), per unit of budget")
    optimality.set_title("Buyer optimality residual")
    for axes in (distance, optimality):
        axes.set_xlabel("iteration")
        axes.grid(True, which="major", alpha=0.3)
        axes.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def parse_sizes(sizes: list[str]) -> list[tuple[int, int]]:
    """Sizes as BUYERSxGOODS, or one size as two numbers: 100x400 or 100 400."""
    if len(sizes) == 2 and all(size.isdigit() for size in sizes):
        sizes = ["x".join(sizes)]
    parsed = [tuple(int(part) for part in size.split("x")) for size in sizes]
    if any(len(size) != 2 for size in parsed):
        raise ValueError("each size must be BUYERSxGOODS, for example 100x400")
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("sizes", nargs="+", metavar="BUYERSxGOODS")
    parser.add_argument("--seed", type=int, nargs="+", default=[0])
    parser.add_argument("--density", type=float, default=0.7)
    for name, kind in OPTIONS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind)
    parser.add_argument(
        "--references",
        type=Path,
        metavar="FOLDER",
        help="use the outcomes stored under FOLDER/<instance>/ as references",
    )
    parser.add_argument(
        "--export",
        type=Path,
        metavar="FOLDER",
        help="write each instance to FOLDER/<instance>/ and stop, so that another "
        "solver can store its outcome there for --references",
    )
    parser.add_argument("--csv", type=Path, help="write every recorded iterate here")
    parser.add_argument("--plot", type=Path, help="draw every recorded iterate here")
    args = vars(parser.parse_args(argv))
    options = {name: args[name] for name in OPTIONS if args[name] is not None}
    try:
        sizes = parse_sizes(args["sizes"])
    except ValueError as error:
        parser.error(str(error))
    instances = [
        (*size, args["density"], seed) for size in sizes for seed in args["seed"]
    ]

    if args["export"]:
        for n_buyers, n_goods, density, seed in instances:
            folder = args["export"] / instance_name(n_buyers, n_goods, density, seed)
            export(random_auction(seed, n_buyers, n_goods, density=density), folder)
            print(f"wrote {folder}")
        return 0

    measurements = []
    for instance in instances:
        measurements.append(measure(*instance, args["references"], **options))
        report(measurements[-1])
        print()
    if len(measurements) > 1:
        summarise(measurements)
    if args["csv"]:
        write_csv(measurements, args["csv"])
    if args["plot"]:
        plot(measurements, args["plot"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
