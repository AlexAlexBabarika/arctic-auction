"""The costless Arctic auction: its inputs and a candidate equilibrium.

Buyer i has budget b_i and values good j at v_ij per unit; good j has supply q_j.
Buyers maximise sum_j v_ij x_ij + s_i subject to sum_j p_j x_ij + s_i = b_i, where
s_i is money kept. Valuations are therefore in money units and are not scale-free.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


def _frozen(values: ArrayLike, name: str, ndim: int) -> np.ndarray:
    array = np.array(values, dtype=np.float64)
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional, got shape {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class ArcticAuction:
    """Budgets (n_buyers,), valuations (n_buyers, n_goods), supplies (n_goods,).

    Budgets and supplies are positive, valuations nonnegative; every buyer values
    some good and every good is valued by some buyer. Inputs are copied.
    """

    budgets: np.ndarray
    valuations: np.ndarray
    supplies: np.ndarray

    def __post_init__(self) -> None:
        budgets = _frozen(self.budgets, "budgets", 1)
        valuations = _frozen(self.valuations, "valuations", 2)
        supplies = _frozen(self.supplies, "supplies", 1)
        if valuations.shape != (budgets.size, supplies.size):
            raise ValueError(
                f"valuations must have shape (n_buyers, n_goods) = "
                f"{(budgets.size, supplies.size)}, got {valuations.shape}"
            )
        if valuations.size == 0:
            raise ValueError("an auction needs at least one buyer and one good")
        if np.any(budgets <= 0):
            raise ValueError("budgets must be positive")
        if np.any(supplies <= 0):
            raise ValueError("supplies must be positive")
        if np.any(valuations < 0):
            raise ValueError("valuations must be nonnegative")
        if not np.all(valuations.any(axis=1)):
            raise ValueError("every buyer must value some good")
        if not np.all(valuations.any(axis=0)):
            raise ValueError("every good must be valued by some buyer")
        object.__setattr__(self, "budgets", budgets)
        object.__setattr__(self, "valuations", valuations)
        object.__setattr__(self, "supplies", supplies)

    @property
    def n_buyers(self) -> int:
        return self.budgets.size

    @property
    def n_goods(self) -> int:
        return self.supplies.size


@dataclass(frozen=True, eq=False)
class Equilibrium:
    """A candidate outcome: prices (n_goods,), allocations (n_buyers, n_goods),
    unspent money (n_buyers,). Holds finite numbers only; whether it is actually
    an equilibrium of an auction is decided by `check_equilibrium`."""

    prices: np.ndarray
    allocations: np.ndarray
    unspent: np.ndarray

    def __post_init__(self) -> None:
        prices = _frozen(self.prices, "prices", 1)
        allocations = _frozen(self.allocations, "allocations", 2)
        unspent = _frozen(self.unspent, "unspent", 1)
        if allocations.shape != (unspent.size, prices.size):
            raise ValueError(
                f"allocations must have shape (n_buyers, n_goods) = "
                f"{(unspent.size, prices.size)}, got {allocations.shape}"
            )
        object.__setattr__(self, "prices", prices)
        object.__setattr__(self, "allocations", allocations)
        object.__setattr__(self, "unspent", unspent)
