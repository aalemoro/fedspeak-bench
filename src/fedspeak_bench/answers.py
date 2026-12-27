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
