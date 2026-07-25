"""The consequence, shown through the real stumpy _subspace.

_subspace selects the multi-dimensional subspace for a motif or a discord from the per-dimension
distances. The real discord branch sorts the reversed distance array, so it returns the mirror of the
least anomalous dimension instead of the most anomalous one. Driving the real _subspace on a distance
vector whose largest and smallest are not at mirror positions returns the wrong discord dimensions,
while the motif branch is correct. This module drives the real library function so the dimensions are
its own output.
"""
from __future__ import annotations

import numpy as np
from stumpy import core


def discord_subspace_wrong():
    """The real _subspace discord branch returns the wrong dimensions."""
    D = np.array([10.0, 5.0, 8.0])          # argmax=0 (top discord), argmin=1
    out = {}
    for k in (0, 1):
        got = np.sort(core._subspace(D, k, discords=True)).tolist()
        correct = np.sort((-D).argsort(kind="mergesort")[: k + 1]).tolist()
        out[k] = {"stumpy": got, "correct": correct, "wrong": got != correct}
    out["top_discord"] = {"stumpy": int(core._subspace(D, 0, discords=True)[0]),
                          "correct_argmax": int(D.argmax())}
    return out


def motif_subspace_correct():
    """The real _subspace motif branch (discords=False) returns the smallest-distance dimensions."""
    D = np.array([10.0, 5.0, 8.0])
    got = np.sort(core._subspace(D, 0, discords=False)).tolist()
    return {"stumpy": got, "correct_argmin": [int(D.argmin())], "correct": got == [int(D.argmin())]}


def includes_least_anomalous_dim():
    """For k=1 the discord subspace includes the least anomalous dimension, the opposite of a discord."""
    D = np.array([10.0, 5.0, 8.0])          # least anomalous = dim 1 (distance 5)
    got = set(core._subspace(D, 1, discords=True).tolist())
    return {"subspace": sorted(got), "includes_least_anomalous_dim": int(D.argmin()) in got,
            "least_anomalous_dim": int(D.argmin())}


if __name__ == "__main__":
    d = discord_subspace_wrong()
    for k in (0, 1):
        print(f"k={k}: stumpy discord subspace {d[k]['stumpy']}, correct {d[k]['correct']}  (wrong: {d[k]['wrong']})")
    print(f"top discord dim: stumpy {d['top_discord']['stumpy']}, correct argmax {d['top_discord']['correct_argmax']}")
    m = motif_subspace_correct()
    print(f"motif control (discords=False): {m['stumpy']} == argmin {m['correct_argmin']}: {m['correct']}")
    inc = includes_least_anomalous_dim()
    print(f"k=1 discord subspace {inc['subspace']} includes least-anomalous dim {inc['least_anomalous_dim']}: "
          f"{inc['includes_least_anomalous_dim']}")
