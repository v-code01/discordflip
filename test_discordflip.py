"""Tests: stumpy _subspace discord branch sorts the reversed array, returning the wrong dimensions."""
import numpy as np
from subspace import correct_discord_order, stumpy_discord_order, discord_subspace
from consequence import (discord_subspace_wrong, motif_subspace_correct, includes_least_anomalous_dim)
from excerpt import (DISCORD_BRANCH_ARGSORTS_THE_REVERSED_ARRAY,
                     TOP_DISCORD_IS_NDIM_MINUS_ONE_MINUS_ARGMIN_NOT_ARGMAX,
                     MOTIF_BRANCH_ARGSORTS_D_DIRECTLY)

D = np.array([10.0, 5.0, 8.0])          # argmax=0 (top discord), argmin=1


def test_model_top_discord_is_mirror_of_argmin():
    assert int(stumpy_discord_order(D)[0]) == len(D) - 1 - int(D.argmin())   # = 1, the wrong dim
    assert int(correct_discord_order(D)[0]) == int(D.argmax())               # = 0, the true discord


def test_model_k1_subspace_wrong():
    assert discord_subspace(D, 1, stumpy_discord_order).tolist() == [0, 1]   # wrong pair
    assert discord_subspace(D, 1, correct_discord_order).tolist() == [0, 2]  # two largest distances


def test_real_discord_subspace_wrong():
    d = discord_subspace_wrong()
    assert d[0]["wrong"] is True and d[1]["wrong"] is True
    assert d["top_discord"]["stumpy"] != d["top_discord"]["correct_argmax"]


def test_real_motif_control_correct():
    m = motif_subspace_correct()
    assert m["correct"] is True                                             # discords=False is correct


def test_real_includes_least_anomalous():
    inc = includes_least_anomalous_dim()
    assert inc["includes_least_anomalous_dim"] is True                      # discord includes the motif dim


def test_excerpt_flags():
    assert DISCORD_BRANCH_ARGSORTS_THE_REVERSED_ARRAY is True
    assert TOP_DISCORD_IS_NDIM_MINUS_ONE_MINUS_ARGMIN_NOT_ARGMAX is True
    assert MOTIF_BRANCH_ARGSORTS_D_DIRECTLY is True


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(f"\nall {len(fns)} tests passed")
