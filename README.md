# Arctic Auctions

Algorithms for computing equilibrium prices in Arctic auctions, with a benchmark to compare them.

## Setup

```
uv sync
```

## Gurobi licence

gurobipy ships with a size-limited licence, so without a full one `convex-gurobi` and
`shmyrev-gurobi` solve only small auctions and their tests skip on the rest. Academics
get one free:

1. Register at gurobi.com with a university email.
2. On the university network, request an academic WLS licence in the user portal
   (https://portal.gurobi.com).
3. Download `gurobi.lic` and save it as `~/gurobi.lic`. It holds credentials:
   `*.lic` is git-ignored, and it must never be committed.
4. `uv run python -m arctic.environment` should print `[PASS] convex-gurobi` and
   `[PASS] shmyrev-gurobi`.

A WLS licence needs an internet connection while solving. Details:
https://www.gurobi.com/academia/academic-program-and-licenses/ and
https://support.gurobi.com/hc/en-us/articles/25770868793105-FAQs-for-Academic-Licenses

## Check

```
uv run python -m arctic.environment
uv run pytest
```

## Measure

Iterations, residuals and peak memory of proportional response on random auctions
(buyers x goods), and how far each recorded iterate is from a reference equilibrium,
beside the bound of Gao and Kroer's Theorem 7:

```
uv run python -m arctic.convergence 100x400 --seed 0
uv run python -m arctic.convergence 100x100 400x100 --seed 0 1 2 --csv runs.csv --plot runs.png
```

The reference is Clarabel at its tightest tolerances, used only if the equilibrium
checker passes it at 1e-8. To measure against another solver's outcome instead, write
the instances out with `--export FOLDER`, store `prices.csv`, `allocations.csv` and
(if any buyer keeps money) `unspent.csv` in each instance's folder, and pass
`--references FOLDER`.
