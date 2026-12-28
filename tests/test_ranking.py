import pytest

from orav_bench import ranking


def test_disconnected_comparisons_do_not_identify_a_ranking():
    systems = ["a", "b", "c", "d"]
    rows = [
        {"task_identity": "one", "systems": pair, "kind": "tie", "winner": "tie"}
        for pair in (["a", "b"], ["c", "d"])
    ]
    rows.append({"task_identity": "one", "systems": ["b", "c"], "kind": "conflict", "winner": None})

    with pytest.raises(ValueError, match="connected"):
        ranking.fit(rows, systems, "conflict_dropped", "bt_half_credit")
    result = ranking.cluster_bootstrap(rows, systems, "conflict_dropped", "bt_half_credit", 3, 0)
    assert result["usable_replicates"] == 0

    # Counting the bridge as a tie connects the two pairs.
    assert ranking.fit(rows, systems, "conflict_as_tie", "bt_half_credit")["comparisons_used"] == 3
    result = ranking.cluster_bootstrap(rows, systems, "conflict_as_tie", "bt_half_credit", 3, 0)
    assert result["usable_replicates"] == 3
