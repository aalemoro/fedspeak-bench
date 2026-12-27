import pytest

from fedspeak_bench.labels import DOVISH, HAWKISH, LABELS, NEUTRAL, label_of


def test_the_order_is_the_dataset_s():
    assert LABELS == ("dovish", "hawkish", "neutral")
    assert (label_of(0), label_of(1), label_of(2)) == (DOVISH, HAWKISH, NEUTRAL)


@pytest.mark.parametrize(
    "written, label",
    [
        ("0", DOVISH),
        (" 1 ", HAWKISH),
        ("2", NEUTRAL),
        ("LABEL_0", DOVISH),
        ("label_2", NEUTRAL),
        ("Hawkish", HAWKISH),
        ("NEUTRAL", NEUTRAL),
        (1.0, HAWKISH),
    ],
)
def test_the_ways_a_label_is_written(written, label):
    assert label_of(written) == label


@pytest.mark.parametrize("written", [3, -1, "3", "", "positive", "LABEL_3", 0.5, None, True])
def test_anything_else_is_refused(written):
    with pytest.raises(ValueError, match="not a label"):
        label_of(written)
