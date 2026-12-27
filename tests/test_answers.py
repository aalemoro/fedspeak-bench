"""The rule that reads a reply as a label, on replies written by hand."""

import pytest

from fedspeak_bench.answers import read_label


@pytest.mark.parametrize(
    "reply, label",
    [
        ("HAWKISH", "hawkish"),
        ("dovish", "dovish"),
        ("Neutral.", "neutral"),
        ("  Label: DOVISH  ", "dovish"),
        ("**Hawkish**", "hawkish"),
        ("The sentence is hawkish.", "hawkish"),
        ('"neutral"', "neutral"),
        # The label, then an explanation that names the others.
        ("NEUTRAL\nThe sentence is neither hawkish nor dovish: it reports a vote.", "neutral"),
        ("\n\nDOVISH\n\nIt points to easing, not to a hawkish turn.", "dovish"),
        # Windows line ends.
        ("HAWKISH\r\nPrices are rising.", "hawkish"),
        # No label on the first line, one in the rest.
        ("Here is my classification:\nThis sentence is DOVISH because it points to lower rates.", "dovish"),
        ("Answer:\n\nhawkish", "hawkish"),
        # The same label twice is one label.
        ("Hawkish. Clearly hawkish.", "hawkish"),
        # A label that opens the reply and stands alone decides, whatever follows on the line.
        ("NEUTRAL. The sentence is neither hawkish nor dovish.", "neutral"),
        ("DOVISH: lower rates ahead, not a hawkish turn.", "dovish"),
        ("Hawkish - although some would read it as neutral.", "hawkish"),
        ('"Neutral" (it is neither hawkish nor dovish)', "neutral"),
        ("**DOVISH** rather than hawkish", "dovish"),
        ("1. NEUTRAL, not dovish", "neutral"),
    ],
)
def test_replies_that_give_one_label(reply, label):
    assert read_label(reply) == label


@pytest.mark.parametrize(
    "reply",
    [
        "",
        None,
        "   \n  ",
        "I cannot classify this sentence.",
        "As an AI model, I do not give financial advice.",
        # Two labels where the answer was expected.
        "HAWKISH or NEUTRAL",
        "Neutral to slightly dovish.",
        "NEUTRAL leaning hawkish",
        "It could be dovish, or neutral.",
        # No label on the first line and two in the rest.
        "Let me think.\nIt is not hawkish; I would say dovish.",
        # Label words inside other words do not count.
        "Neutrality is hard to judge here.",
        "A hawkishness score of 3.",
        "1",
    ],
)
def test_replies_that_cannot_be_read(reply):
    assert read_label(reply) is None


def test_negation_is_not_understood():
    # Written down as a limit of the rule, and pinned so that it is not changed by accident.
    assert read_label("Not hawkish.") == "hawkish"
