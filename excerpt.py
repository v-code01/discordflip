"""stumpy's reversed-array discord subspace index, quoted from core.py, with the naming flags.

stumpy 1.14.1 and current main are byte-identical here:
`stumpy/core.py`, `_subspace`, reached by the public `stumpy.subspace`, `stumpy.mdl`, and
`stumpy.maamp_subspace`.

The multi-dimensional subspace for a discord is the set of `k+1` dimensions with the LARGEST
subsequence-to-neighbour distance, so a discord is scored by its most anomalous dimensions. The motif
branch sorts the per-dimension distances ascending with `D.argsort()` and takes the smallest, which
is correct. The discord branch sorts the REVERSED distance array with `D[::-1].argsort()` and uses the
result as dimension indices, but those indices are positions into the reversed array, not into the
original. The top index becomes `ndim-1-argmin(D)`, the mirror of the smallest-distance dimension,
rather than `argmax(D)`, so the discord subspace is the most similar dimensions, the opposite of the
intended most anomalous ones.
"""
from __future__ import annotations

# _subspace docstring (core.py line 3986-3988): discords should favour the largest distances.
#     discords : bool, default False
#         When set to `True`, this reverses the distance profile to favour discords rather
#         than motifs ...
DOCSTRING_DISCORDS_FAVOURS_LARGEST_DISTANCES = True

# _subspace, the motif branch (core.py line 3999): sort ascending and take the smallest. Correct.
#     sorted_idx = D.argsort(axis=0, kind="mergesort")
MOTIF_BRANCH_ARGSORTS_D_DIRECTLY = True

# _subspace, the discord branch (core.py line 3996-3997): sort the reversed array. The returned
# indices are positions in D[::-1], not in D, and are then used directly as dimension indices.
#     if discords:
#         sorted_idx = D[::-1].argsort(axis=0, kind="mergesort")
DISCORD_BRANCH_ARGSORTS_THE_REVERSED_ARRAY = True

# D[::-1].argsort() ascending puts the smallest of the reversed array first, whose position equals
# ndim-1-argmin(D). Used as a dimension index this is the mirror of the least anomalous dimension,
# not the most anomalous argmax(D). The correct discord order is (-D).argsort() (equivalently
# D.argsort()[::-1]), the dimensions by descending distance.
TOP_DISCORD_IS_NDIM_MINUS_ONE_MINUS_ARGMIN_NOT_ARGMAX = True

# Consequence: stumpy.subspace(..., discords=True) returns the wrong dimensions for a
# multi-dimensional discord, silently, on the documented mSTAMP discord (anomaly) discovery workflow;
# for k=0 it returns the mirror of the most similar dimension. The fix is (-D).argsort(axis=0).
SUBSPACE_RETURNS_THE_WRONG_DISCORD_DIMENSIONS = True
