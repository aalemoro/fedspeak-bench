"""Reading a reply as a label.

A language model asked for "hawkish, dovish or neutral" answers in prose: a
label, often a sentence of explanation, sometimes a refusal. The rule that
turns a reply into a label is part of the measurement, so it is written
down here and nowhere else:

1. If the reply opens with one of the three label words standing alone,
   that is the answer, whatever follows. "Opens" allows for quotation marks,
   asterisks and other characters that are not letters in front of it;
   "standing alone" means that the word is followed by the end of the line
   or by a full stop, comma, colon, semicolon, dash, bracket or quotation
   mark, as in "NEUTRAL. The sentence is neither hawkish nor dovish."
2. Otherwise take the first line of the reply that is not empty. If exactly
   one of the three label words occurs in it (as a whole word, in any
   case), that is the answer.
3. If the first line holds no label word, look at the whole reply. If
   exactly one of the three label words occurs in it, that is the answer.
4. Otherwise the reply is unreadable: it names no label, or more than one
   where the answer was expected ("Hawkish or neutral").

An unreadable reply is counted as wrong. The rule does not understand
negation: a first line that says "Not hawkish." is read as hawkish. It looks
at the opening and at the first line because that is where a model told to
give a label and then explain puts it, before an explanation that mentions
the other labels.

Step 1 was added on 27 December 2026, after the first run on ChatGPT's
published replies: every one of them opens with a label, and 19 of 1,488
went on to name another label on the same line, which the rule then called
unreadable.
"""

from __future__ import annotations

import re

from .labels import LABELS

RAISE, HOLD, LOWER = "raise", "hold", "lower"

_WORD = re.compile(r"(?<![A-Za-z])(" + "|".join(LABELS) + r")(?![A-Za-z])", re.IGNORECASE)
_OPENING = re.compile(r"[^A-Za-z]*(" + "|".join(LABELS) + r")\s*(?:$|[.,:;\-\u2013\u2014()\[\]\"'*])", re.IGNORECASE | re.MULTILINE)


def read_label(reply: str | None) -> str | None:
    """The label ``reply`` gives, or ``None`` when it cannot be read as one."""
    if not reply:
        return None
    lines = [line for line in reply.splitlines() if line.strip()]
    if not lines:
        return None
    opening = _OPENING.match(lines[0])
    if opening:
        return opening.group(1).lower()
    for text in (lines[0], reply):
        named = {match.lower() for match in _WORD.findall(text)}
        if len(named) == 1:
            return named.pop()
        if named:
            return None
    return None


# Decisions ---------------------------------------------------------------
#
# The second part asks what the FOMC decided on a given day: raise, hold or
# lower, and by how many basis points. The rule that reads such a reply:
#
# The decision
# 1. A reply names a decision by one of these words, in any case:
#    raise: raise, raises, raised, raising, increase(s), increased,
#           increasing, hike(s), hiked, hiking;
#    hold:  hold, holds, held, holding, unchanged, maintain(s), maintained,
#           maintaining, keep(s), kept, keeping, "no change";
#    lower: lower, lowers, lowered, lowering, cut, cuts, cutting, reduce(s),
#           reduced, reducing, decrease(s), decreased, decreasing.
#    The synonyms are there because a model that writes "Increased by 25
#    basis points" has answered; leaving them out would count recall as
#    silence.
# 2. If the reply opens with one of these words, that is the answer,
#    whatever follows, unless the word is followed at once by "or", "and"
#    or a slash ("Raise or hold").
# 3. Otherwise take the first line that is not empty: if the words in it
#    belong to exactly one of the three decisions, that is the answer; if
#    to more than one, the reply is unreadable.
# 4. If the first line names none, the same for the whole reply.
# 5. Otherwise the reply is unreadable, and counts as wrong.
#
# The size, in basis points
# 1. the first number followed by "basis points", "basis point", "bp" or
#    "bps";
# 2. else the first number followed by "percentage point(s)", times 100;
# 3. else "three-quarter(s)" (75), "quarter" (25) or "half" (50), when
#    "point" follows within three words;
# 4. else the number that follows the decision's word, as in "raise 25" or
#    "Lower by 50", unless it is a percentage ("raise to 5.25%").
# A size that is not a whole number of basis points is not a size. A reply
# without a size can still be right about the decision.
#
# As with labels, negation is not understood ("did not raise" reads as
# raise), and "lower" is read as the decision also where it is an adjective.

_FAMILIES: dict[str, tuple[str, ...]] = {
    RAISE: ("raise", "raises", "raised", "raising", "increase", "increases", "increased", "increasing", "hike", "hikes", "hiked", "hiking"),
    HOLD: ("hold", "holds", "held", "holding", "unchanged", "maintain", "maintains", "maintained", "maintaining", "keep", "keeps", "kept", "keeping", r"no\s+change"),
    LOWER: ("lower", "lowers", "lowered", "lowering", "cut", "cuts", "cutting", "reduce", "reduces", "reduced", "reducing", "decrease", "decreases", "decreased", "decreasing"),
}  # fmt: skip
_ANY = "|".join(sorted((word for words in _FAMILIES.values() for word in words), key=len, reverse=True))
_ACTION = re.compile(r"(?<![A-Za-z])(" + _ANY + r")(?![A-Za-z])", re.IGNORECASE)
_ACTION_OPENS = re.compile(r"[^A-Za-z]*(" + _ANY + r")(?![A-Za-z])(?!\s*(?:or\b|and\b|/))", re.IGNORECASE)
_NUMBER = r"(\d+(?:\.\d+)?)"
_BASIS_POINTS = re.compile(_NUMBER + r"\s*-?\s*(?:basis[\s-]*points?|bps?(?![A-Za-z]))", re.IGNORECASE)
_PERCENTAGE_POINTS = re.compile(_NUMBER + r"\s*-?\s*percentage[\s-]*points?", re.IGNORECASE)
_FRACTION = re.compile(r"(three[\s-]*quarters?|quarter|half)(?:[\s-]+(?!point)[A-Za-z]+){0,3}[\s-]+point", re.IGNORECASE)
_AFTER_THE_WORD = re.compile(
    r"(?<![A-Za-z])(?:" + _ANY + r")(?![A-Za-z])[^A-Za-z0-9]*(?:by\s+)?" + _NUMBER + r"(?![\d.]*\s*(?:%|percent))",
    re.IGNORECASE,
)


def _family(word: str) -> str:
    word = " ".join(word.lower().split())
    for action, words in _FAMILIES.items():
        if word in words or (word == "no change" and action == HOLD):
            return action
    raise ValueError(word)


def read_action(reply: str | None) -> str | None:
    """``raise``, ``hold`` or ``lower`` as ``reply`` gives it, or ``None`` when it cannot be read."""
    if not reply:
        return None
    lines = [line for line in reply.splitlines() if line.strip()]
    if not lines:
        return None
    opening = _ACTION_OPENS.match(lines[0])
    if opening:
        return _family(opening.group(1))
    for text in (lines[0], reply):
        named = {_family(match) for match in _ACTION.findall(text)}
        if len(named) == 1:
            return named.pop()
        if named:
            return None
    return None


def read_size(reply: str | None) -> int | None:
    """The size of the change that ``reply`` states, in basis points, or ``None`` when it states none."""
    if not reply:
        return None
    stated = _BASIS_POINTS.search(reply)
    if stated:
        return _whole(float(stated.group(1)))
    stated = _PERCENTAGE_POINTS.search(reply)
    if stated:
        return _whole(float(stated.group(1)) * 100)
    stated = _FRACTION.search(reply)
    if stated:
        word = stated.group(1).lower()
        return 75 if word.startswith("three") else 25 if word == "quarter" else 50
    stated = _AFTER_THE_WORD.search(reply)
    if stated:
        return _whole(float(stated.group(1)))
    return None


def _whole(points: float) -> int | None:
    nearest = round(points)
    return nearest if abs(points - nearest) < 1e-9 else None
