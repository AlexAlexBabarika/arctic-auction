"""Measure proportional response on one random auction: iterations, residuals, memory.

Prints recorded iterates at roughly geometric spacing, then the totals. Memory is
the peak traced by tracemalloc during the solve, trace included.

uv run python -m arctic.convergence 100 400 --seed 0
"""

import argparse
import sys
import tracemalloc

import numpy as np

from arctic.instances import random_auction
from arctic.solvers import proportional_response

ROWS = 20
OPTIONS = {"tolerance": float, "max_iterations": int, "record_every": int}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("n_buyers", type=int)
    parser.add_argument("n_goods", type=int)
    parser.add_argument("--seed", type=int, default=0)
    for name, kind in OPTIONS.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=kind)
    args = vars(parser.parse_args(argv))
    options = {name: args[name] for name in OPTIONS if args[name] is not None}

    auction = random_auction(args["seed"], args["n_buyers"], args["n_goods"])
    tracemalloc.start()
    result = proportional_response.solve(auction, **options)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    trace = result.trace
    steps = np.geomspace(1, max(len(trace) - 1, 1), ROWS).round().astype(int)
    print(f"{'iteration':>10} {'seconds':>9} {'buyer optimality':>17}")
    for step in sorted({0, *steps.tolist()} & set(range(len(trace)))):
        row = trace[step]
        print(
            f"{row.iteration:>10} {row.seconds:>9.3f} "
            f"{row.report.buyer_optimality:>17.2e}"
        )
    print(f"{result.status}: {result.detail}")
    print(f"solve time {result.solve_seconds:.3f} s, {len(trace)} iterates recorded")
    print(
        f"peak memory {peak / 2**20:.2f} MiB, "
        f"{peak / auction.valuations.nbytes:.1f} times the valuations"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
