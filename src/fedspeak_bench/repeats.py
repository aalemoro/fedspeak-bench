"""The same sentences answered more than once.

A model asked the same way twice does not have to give the same answers,
even at temperature 0 with a fixed seed: the arithmetic of the machine it
runs on is part of the computation. So a score from one run is one draw.
These functions count, for runs held as strings of answers (one character
a sentence, as in a results file), the sentences on which the runs differ.
"""

from __future__ import annotations

from typing import Sequence

from .results import CODES

#: The characters of an answer, in the order tables show them.
ORDER = tuple(CODES.values())


def differing(first: str, second: str) -> int:
    """How many sentences got another answer in ``second`` than in ``first``."""
    _same_length([first, second])
    return sum(one != other for one, other in zip(first, second))


def unsettled(runs: Sequence[str]) -> int:
    """How many sentences did not get the same answer in every run."""
    _same_length(runs)
    return sum(len(set(answers)) > 1 for answers in zip(*runs))


def crossed(first: str, second: str, order: Sequence[str] = ORDER) -> dict[str, dict[str, int]]:
    """Counts of (answer in ``first``, answer in ``second``), every pair of the characters in ``order`` present."""
    _same_length([first, second])
    table = {one: {other: 0 for other in order} for one in order}
    for one, other in zip(first, second):
        table[one][other] += 1
    return table


def _same_length(runs: Sequence[str]) -> None:
    if len(runs) < 2:
        raise ValueError("at least two runs are needed")
    if len({len(run) for run in runs}) != 1:
        raise ValueError("the runs do not answer the same number of sentences: " + ", ".join(str(len(run)) for run in runs))
