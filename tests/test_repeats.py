import pytest

from fedspeak_bench import repeats


def test_differing_counts_the_places_where_two_runs_part():
    assert repeats.differing("dhn?", "dhn?") == 0
    assert repeats.differing("dhn?", "dnn?") == 1
    assert repeats.differing("dhnn", "hdd?") == 4
    assert repeats.differing("", "") == 0


def test_a_sentence_is_unsettled_when_one_run_among_many_says_otherwise():
    assert repeats.unsettled(["dhn", "dhn", "dhn"]) == 0
    assert repeats.unsettled(["dhn", "dhn", "dhd"]) == 1
    # Two runs that differ from the first on the same sentence count it once.
    assert repeats.unsettled(["dhn", "hhn", "nhn"]) == 1
    assert repeats.unsettled(["dhn", "hhn", "ddn"]) == 2
    # An unreadable reply is an answer like the others.
    assert repeats.unsettled(["d?", "dd"]) == 1


def test_unsettled_is_at_least_the_largest_difference_from_the_first():
    runs = ["dhnndhnn", "dhnndhnd", "hhnndhnn", "dhnndhnn"]
    furthest = max(repeats.differing(runs[0], run) for run in runs[1:])
    assert repeats.unsettled(runs) == 2 and furthest == 1


def test_the_crossed_table_holds_every_pair_and_adds_up():
    table = repeats.crossed("ddhn?n", "dhhnnn")
    assert set(table) == set(repeats.ORDER) == {"d", "h", "n", "?"}
    assert all(set(row) == set(repeats.ORDER) for row in table.values())
    assert table["d"] == {"d": 1, "h": 1, "n": 0, "?": 0}
    assert table["h"]["h"] == 1 and table["n"]["n"] == 2 and table["?"]["n"] == 1
    assert sum(sum(row.values()) for row in table.values()) == 6
    # The diagonal is what did not move.
    assert 6 - sum(table[code][code] for code in table) == repeats.differing("ddhn?n", "dhhnnn")


def test_runs_of_different_lengths_or_a_single_run_are_refused():
    with pytest.raises(ValueError, match="same number of sentences: 3, 2"):
        repeats.differing("dhn", "dh")
    with pytest.raises(ValueError, match="same number of sentences"):
        repeats.unsettled(["dhn", "dhn", "d"])
    with pytest.raises(ValueError, match="at least two"):
        repeats.unsettled(["dhn"])
    with pytest.raises(ValueError, match="same number of sentences"):
        repeats.crossed("d", "")
