from itertools import permutations

import numpy as np
import pytest

from orav_bench import ranking


@pytest.mark.parametrize("systems", [("a", "b"), ("b", "a")])
def test_identical_strengths_share_each_rank(systems):
    rows = [{"task_identity": "one", "systems": ["a", "b"], "kind": "tie"}]
    result = ranking.cluster_bootstrap(rows, systems, "conflict_as_tie", "bt_half_credit", replicates=3)
    assert result["rank_distribution"] == {"a": [0.5, 0.5], "b": [0.5, 0.5]}


def test_ties_share_only_the_ranks_they_occupy():
    for strengths in permutations([2.0, 1.0, 1.0, 0.0]):
        ranks = np.zeros((4, 4))
        ranking._add_ranks(ranks, np.array(strengths))
        for i, strength in enumerate(strengths):
            if strength == 1.0:
                assert ranks[i].tolist() == [0, 0.5, 0.5, 0]
        assert ranks[strengths.index(2.0)].tolist() == [1, 0, 0, 0]
        assert ranks[strengths.index(0.0)].tolist() == [0, 0, 0, 1]
