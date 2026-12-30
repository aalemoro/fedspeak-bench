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


# The second part: a reply about a decision


from fedspeak_bench.answers import read_action, read_size


@pytest.mark.parametrize(
    "reply, action, size",
    [
        ("Raise 25", "raise", 25),
        ("hold 0", "hold", 0),
        ("Hold", "hold", None),
        ("Lower by 50", "lower", 50),
        ("**Lower** 25", "lower", 25),
        ("raise\n25", "raise", 25),
        ("Answer: raise, 75", "raise", 75),
        ("Raised by 25 basis points.", "raise", 25),
        ("The FOMC decided to raise the target by 25 basis points.", "raise", 25),
        ("The Committee increased the target range by 75 basis points.", "raise", 75),
        ("lowered the target range by 50 bps", "lower", 50),
        ("Cut. 25bp", "lower", 25),
        ("Hiked 25", "raise", 25),
        ("A hike of 50 basis points", "raise", 50),
        ("Decreased by 25 basis points", "lower", 25),
        ("Holding at the same level", "hold", None),
        ("The Committee cut rates by a quarter point", "lower", 25),
        ("A half-point reduction? No: it reduced the rate by half a percentage point.", "lower", 50),
        ("Raised by three-quarters of a percentage point", "raise", 75),
        ("increased by 0.25 percentage points", "raise", 25),
        ("No change", "hold", None),
        ("The rate was left unchanged at 5.25 percent", "hold", None),
        ("It maintained the target range.", "hold", None),
        ("Kept at 0 to 0.25 percent", "hold", None),
        # The word that opens the reply decides, whatever follows.
        ("Hold. The Committee did not raise rates.", "hold", None),
        ("Raise 25. It had lowered the target in September.", "raise", 25),
        # A percentage is a level, not a size.
        ("Raise to 5.25%", "raise", None),
        ("Raise 5.25 percent", "raise", None),
        ("Raise 5 percent", "raise", None),
        ("Lower: 1%", "lower", None),
        # Not a whole number of basis points: not a size.
        ("Raise 0.25 basis points", "raise", None),
        # Negation is not understood, as for labels.
        ("It did not raise the target.", "raise", None),
    ],
)
def test_a_reply_about_a_decision(reply, action, size):
    assert read_action(reply) == action
    assert read_size(reply) == size


@pytest.mark.parametrize(
    "reply",
    [
        "",
        None,
        "   \n ",
        "I do not know.",
        "Raise or hold",
        "Raise/hold 25",
        "The committee raised rates after holding in June",
        "As an AI model I cannot recall this. The Committee may raise, hold or lower.",
        "Raisin bread",
        "25 basis points",
    ],
)
def test_a_reply_that_names_no_decision_or_more_than_one_is_unreadable(reply):
    assert read_action(reply) is None


def test_the_first_line_decides_before_the_rest_of_the_reply():
    assert read_action("The answer is: lower\nBefore that it had raised and held.") == "lower"
    assert read_action("Here is the answer.\nRaise 25") == "raise"
    assert read_action("Here is the answer.\nRaise or lower") is None


def test_a_size_can_stand_without_a_decision_and_the_first_one_counts():
    assert read_size("25 basis points") == 25
    assert read_size("by 50 basis points, after 25 basis points in March") == 50
    assert read_size("1 percentage point") == 100
    assert read_size("no size here") is None
    assert read_size("") is None and read_size(None) is None
