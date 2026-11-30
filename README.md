# Arctic Auctions

Algorithms for computing equilibrium prices in Arctic auctions, with a benchmark to compare them.

## Setup

```
uv sync
```

## Check

```
uv run python -m arctic.environment
uv run pytest
```

## Measure

Iterations, residuals and peak memory of proportional response on a random auction
(buyers, then goods):

```
uv run python -m arctic.convergence 100 400 --seed 0
```
