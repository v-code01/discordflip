"""The discord subspace index, correct and as stumpy computes it, modelled on a distance vector.

Given the per-dimension subsequence-to-neighbour distances D, the discord subspace is the dimensions
sorted by descending distance, `(-D).argsort()`. stumpy instead sorts the reversed array,
`D[::-1].argsort()`, whose entries are positions into `D[::-1]`, and uses them as dimension indices.
The first entry is the position of the smallest value of the reversed array, which is
`ndim-1-argmin(D)`, the mirror of the least anomalous dimension. This module computes both orderings
so the wrong dimensions, and their coincidence only when argmax and argmin are mirror positions, are
exact.
"""
from __future__ import annotations

import numpy as np


def correct_discord_order(D):
    """Dimensions by descending distance: the most anomalous first."""
    return (-D).argsort(kind="mergesort")


def stumpy_discord_order(D):
    """stumpy: argsort of the reversed array, used as dimension indices."""
    return D[::-1].argsort(kind="mergesort")


def discord_subspace(D, k, order_fn):
    """The k+1 dimensions the order selects for a discord."""
    return np.sort(order_fn(D)[: k + 1])


if __name__ == "__main__":
    D = np.array([10.0, 5.0, 8.0])          # dim 0 most anomalous (largest), dim 1 least (smallest)
    print(f"D = {D.tolist()}, argmax {int(D.argmax())} (true top discord), argmin {int(D.argmin())}")
    print(f"correct top discord dim: {int(correct_discord_order(D)[0])}")
    print(f"stumpy  top discord dim: {int(stumpy_discord_order(D)[0])}  (= ndim-1-argmin = {len(D)-1-int(D.argmin())})")
    for k in (0, 1):
        print(f"k={k}: correct subspace {discord_subspace(D, k, correct_discord_order).tolist()}, "
              f"stumpy subspace {discord_subspace(D, k, stumpy_discord_order).tolist()}")
