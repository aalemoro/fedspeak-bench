"""Reading a reply as a label.

A language model asked for "hawkish, dovish or neutral" answers in prose: a
label, often a sentence of explanation, sometimes a refusal. The rule that
turns a reply into a label is part of the measurement, so it is written
down here and nowhere else:

1. Take the first line of the reply that is not empty. If exactly one of
   the three label words occurs in it (as a whole word, in any case), that
   is the answer.
2. If the first line holds no label word, look at the whole reply. If
   exactly one of the three label words occurs in it, that is the answer.
3. Otherwise the reply is unreadable: it names no label, or more than one
   where the answer was expected.

An unreadable reply is counted as wrong. The rule does not understand
negation: a first line that says "Not hawkish." is read as hawkish. It asks
for the label on the first line because that is where a model told to give
a label and then explain puts it, and where an explanation that mentions
the other labels has not started yet.
"""

from __future__ import annotations

import re

from .labels import LABELS

_WORD = re.compile(r"(?<![A-Za-z])(" + "|".join(LABELS) + r")(?![A-Za-z])", re.IGNORECASE)


def read_label(reply: str | None) -> str | None:
    """The label ``reply`` gives, or ``None`` when it cannot be read as one."""
    if not reply:
        return None
    lines = [line for line in reply.splitlines() if line.strip()]
    if not lines:
        return None
    for text in (lines[0], reply):
        named = {match.lower() for match in _WORD.findall(text)}
        if len(named) == 1:
            return named.pop()
        if named:
            return None
    return None
