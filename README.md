# discordflip

stumpy's `_subspace` selects the multi-dimensional subspace for a motif or a discord from the
per-dimension subsequence-to-neighbour distances. The discord subspace should be the `k+1` dimensions
with the largest distance, the most anomalous ones. The motif branch sorts the distances ascending
with `D.argsort()` and takes the smallest, which is correct. The discord branch sorts the reversed
array with `D[::-1].argsort()` and uses the result as dimension indices, but those indices are
positions into the reversed array, not into the original. The top index becomes `ndim-1-argmin(D)`,
the mirror of the least anomalous dimension, so `stumpy.subspace(..., discords=True)` returns the most
similar dimensions, the opposite of the intended discord.

## The code

`stumpy`, `stumpy/core.py`, `_subspace`, 1.14.1 and current `main` (byte-identical):

```python
# docstring: "When set to True, this reverses the distance profile to favor discords ..."
if discords:
    sorted_idx = D[::-1].argsort(axis=0, kind="mergesort")   # indices into D[::-1], used as dim indices
else:
    sorted_idx = D.argsort(axis=0, kind="mergesort")         # motif branch, correct
```

`D[::-1].argsort()` ascending puts the smallest value of the reversed array first, whose position is
`ndim-1-argmin(D)`. Used as a dimension index this is the mirror of the least anomalous dimension, not
the most anomalous `argmax(D)`. The correct discord order is `(-D).argsort()`, equivalently
`D.argsort()[::-1]`, the dimensions by descending distance. It is reached through the public
`stumpy.subspace`, `stumpy.mdl`, and `stumpy.maamp_subspace`.

## What it does

Driving the real `_subspace` on `D = [10, 5, 8]` (dimension 0 the most anomalous, dimension 1 the
least):

```
k=0: stumpy discord subspace [1], correct [0]  (wrong: True)
k=1: stumpy discord subspace [0, 1], correct [0, 2]  (wrong: True)
top discord dim: stumpy 1, correct argmax 0
motif control (discords=False): [1] == argmin [1]: True
k=1 discord subspace [0, 1] includes least-anomalous dim 1: True
```

The top discord dimension should be `0`, the one with the largest distance, but the real `_subspace`
returns `1`, the mirror of the smallest-distance dimension; for `k=1` it returns `{0, 1}` where the two
largest-distance dimensions are `{0, 2}`, so it includes dimension `1`, the least anomalous, the exact
opposite of a discord. The base case isolates the fault: the motif branch (`discords=False`) correctly
returns the smallest-distance dimension, so only the reversed-array sort in the discord branch is
wrong. When `argmax(D)` happens to equal `ndim-1-argmin(D)` the buggy branch coincidentally returns the
right dimension, which is why unit tests on symmetric inputs miss it.

## Scope

`discords=True` is not the default, so this does not affect motif discovery. But multi-dimensional
discord discovery, the mSTAMP anomaly-detection workflow, is a first-class documented stumpy use, and
`discords=True` is a documented parameter of `stumpy.subspace`, `stumpy.mdl`, and
`stumpy.maamp_subspace`. When it is used the failure is silent and the result is inverted: the flagged
subspace is the dimensions in which the subsequence is most similar to its neighbour rather than the
dimensions in which it is most anomalous. The error is an integer index permutation, not
floating-point round-off. The fix is one line, `sorted_idx = (-D).argsort(axis=0, kind="mergesort")`.

## Layout

- `excerpt.py`: the motif branch, the discord branch, and the docstring quoted with the flags that
  name the fault (BSD-3).
- `subspace.py`: the correct and the stumpy discord orderings on a distance vector, so the top discord
  is the mirror of the least anomalous dimension and coincides with the truth only for mirror inputs.
- `consequence.py`: the real `_subspace` discord subspace against the correct one, the motif control,
  and the least-anomalous dimension the discord subspace wrongly includes.
- `test_discordflip.py`: the model top discord is `ndim-1-argmin` while the correct one is `argmax`,
  the `k=1` subspace is the wrong pair; the real discord subspace is wrong, the motif control is
  correct, and the discord subspace includes the least anomalous dimension.

## Reproduce

```
python subspace.py
python consequence.py
python test_discordflip.py
```

The discord branch is quoted from current `main`; the dimensions are produced by the real `_subspace`.
The fix is to sort by descending distance, `(-D).argsort(axis=0, kind="mergesort")`, so the discord
subspace is the most anomalous dimensions.
