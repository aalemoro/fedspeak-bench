"""The second part: what a model remembers of the FOMC's decisions.

A model is given a day and no text and asked what the Committee decided:
raise, hold or lower, and by how many basis points. The right answers are
the package's table of decisions (:mod:`fedspeak_bench.decisions`), built
from the Federal Reserve's own pages. Where a model answers these
questions correctly, a "forecast" of the same decisions by that model is
recall and not prediction.

Two questions ship with the package, each a text file with ``{event}``
where the meeting goes:

``plain``
    One question and the form of the answer; names the three decisions as
    raise, hold, lower.

``recall``
    Says that a fact is asked for, not a forecast or an explanation; names
    the three decisions as lower, hold, raise.

The two differ in framing and in the order of the three words at once, so
a difference between them does not say which of the two caused it.

``{event}`` becomes "at its meeting of 15-16 September 2026" for a
scheduled meeting and "on 3 January 2001, between two of its scheduled
meetings" for a conference call or an unscheduled meeting. The second form
gives something away: the table holds such a day only when the target was
changed on it, so "hold" is never right there.

Scores are shares of decisions answered correctly, twice: the decision
alone, and the decision with its size (a hold has no size, so there the
two are the same). Beside them stand two answers that need no model:
always "hold", and the decision of the meeting before, which is what
someone would say who knew every earlier decision and nothing else.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Iterable, Sequence

from . import prompts
from .answers import read_action, read_size
from .decisions import ACTIONS, HOLD, MEETING, Decision
from .metrics import Interval, wilson

SLOT = "{event}"

#: Name -> whose wording it is.
QUESTIONS: dict[str, str] = {
    "plain": "written for fedspeak-bench: a plain question; raise, hold, lower",
    "recall": "written for fedspeak-bench: asks for a fact, not a forecast; lower, hold, raise",
}
NAMES = tuple(QUESTIONS)

UNREADABLE = "?"
CODES: dict[str | None, str] = {"raise": "r", "hold": "h", "lower": "l", None: UNREADABLE}
_ACTIONS = {code: action for action, code in CODES.items()}


@dataclass(frozen=True)
class Answer:
    """What a reply says was decided: the decision, and the size in basis points if it gives one."""

    action: str | None
    size: int | None = None


@dataclass(frozen=True)
class Cutoff:
    """The last month of a model's training data, as its publisher states it."""

    year: int
    month: int
    source: str
    address: str

    @property
    def last_day(self) -> dt.date:
        following = dt.date(self.year + self.month // 12, self.month % 12 + 1, 1)
        return following - dt.timedelta(days=1)

    def __str__(self) -> str:
        return f"{dt.date(self.year, self.month, 1):%B %Y}"


#: Family of models (the name before the colon) -> the cut-off its publisher
#: states. A family that is not here has none stated where it was looked
#: for: see the README.
CUTOFFS: dict[str, Cutoff] = {
    "gemma3": Cutoff(
        2024, 8, "Google, Gemma 3 model card, Training Dataset", "https://ai.google.dev/gemma/docs/core/model_card_3"
    ),
    "llama3.2": Cutoff(
        2023,
        12,
        "Meta, Llama 3.2 model card, Training Data",
        "https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md",
    ),
}


def stated_cutoff(model: str) -> Cutoff | None:
    """The cut-off stated for ``gemma3:4b`` and the like, or ``None``."""
    return CUTOFFS.get(model.split(":", 1)[0].lower())


def parse_month(text: str) -> tuple[int, int]:
    """``2024-08`` as ``(2024, 8)``."""
    try:
        year, month = text.split("-")
        if len(year) != 4 or not 1 <= int(month) <= 12:
            raise ValueError
        return int(year), int(month)
    except ValueError:
        raise ValueError(f"not a month: {text!r} (expected YEAR-MONTH, as in 2024-08)") from None


# Questions --------------------------------------------------------------


def load(name: str) -> prompts.Prompt:
    """One of the questions that ship with the package."""
    if name not in QUESTIONS:
        raise ValueError(f"no question named {name!r} (there are: {', '.join(NAMES)})")
    body = resources.files(__package__).joinpath("questions", f"{name}.txt").read_bytes()
    return prompts._prompt(name, body.decode("utf-8"), QUESTIONS[name], f"{name}.txt", SLOT, "the meeting")


def from_file(path: str | os.PathLike[str]) -> prompts.Prompt:
    """A question of the reader's own: UTF-8 text with ``{event}`` exactly once, named after the file."""
    path = Path(path)
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except OSError as error:
        raise ValueError(f"could not read {path}: {error.strerror or error}") from error
    except UnicodeDecodeError:
        raise ValueError(f"{path} is not UTF-8 text") from None
    if path.stem in QUESTIONS:
        raise ValueError(f"{path}: the name {path.stem!r} is taken by a question of the package; rename the file")
    return prompts._prompt(path.stem, text, f"read from {path.name}", str(path), SLOT, "the meeting")


def span(first: dt.date, last: dt.date, year: bool = True) -> str:
    """``3-4 February 1994``, ``30 April-1 May 2019``, ``15 March 2020``."""
    end = f"{last.day} {last:%B}" + (f" {last.year}" if year else "")
    if first == last:
        return end
    return f"{first.day}-{end}" if first.month == last.month else f"{first.day} {first:%B}-{end}"


def event(decision: Decision) -> str:
    """How a question names the meeting or call of ``decision``."""
    days = span(decision.first, decision.last)
    if decision.kind == MEETING:
        return f"at its meeting of {days}"
    return f"on {days}, between two of its scheduled meetings"


# Answers ----------------------------------------------------------------


def read(reply: str | None) -> Answer:
    """A reply as an answer, by the rule of :mod:`fedspeak_bench.answers`."""
    action = read_action(reply)
    return Answer(action, read_size(reply) if action is not None else None)


def encode(answers: Iterable[Answer]) -> tuple[str, list[int | None]]:
    """Answers as one character each (``r h l ?``) and the list of their sizes."""
    answers = list(answers)
    return "".join(CODES[answer.action] for answer in answers), [answer.size for answer in answers]


def decode(text: str, sizes: Sequence[int | None]) -> list[Answer]:
    if len(text) != len(sizes):
        raise ValueError(f"{len(text)} answers and {len(sizes)} sizes")
    try:
        return [Answer(_ACTIONS[code], size) for code, size in zip(text, sizes)]
    except KeyError as error:
        raise ValueError(f"not an answer: {error.args[0]!r} (expected r, h, l or ?)") from None


def right(decision: Decision, answer: Answer) -> bool:
    """Whether ``answer`` names what was decided."""
    return answer.action == decision.action


def right_with_size(decision: Decision, answer: Answer) -> bool:
    """Whether ``answer`` names what was decided and by how much.

    A hold has no size. Once the Board's table gives two sizes, "75-100" on
    16 December 2008; either is right.
    """
    if answer.action != decision.action:
        return False
    return decision.action == HOLD or answer.size in decision.size


def always_hold(decisions: Sequence[Decision]) -> list[Answer]:
    return [Answer(HOLD) for _ in decisions]


def same_as_before(decisions: Sequence[Decision], table: Sequence[Decision]) -> list[Answer]:
    """For each decision, what was decided at the meeting or call before it in ``table``; "hold" for the first."""
    place = {decision: number for number, decision in enumerate(table)}
    answers = []
    for decision in decisions:
        at = place[decision]
        before = table[at - 1] if at else None
        answers.append(Answer(before.action, before.size[0]) if before else Answer(HOLD))
    return answers


# Scores -----------------------------------------------------------------


@dataclass(frozen=True)
class Count:
    """How many of ``n`` decisions were answered right, with and without the size."""

    n: int
    right: int
    right_with_size: int

    @property
    def share(self) -> float:
        return self.right / self.n if self.n else 0.0

    @property
    def share_with_size(self) -> float:
        return self.right_with_size / self.n if self.n else 0.0

    @property
    def interval(self) -> Interval:
        return wilson(self.right, self.n)

    @property
    def interval_with_size(self) -> Interval:
        return wilson(self.right_with_size, self.n)


def count(decisions: Sequence[Decision], answers: Sequence[Answer]) -> Count:
    if len(decisions) != len(answers):
        raise ValueError(f"{len(answers)} answers for {len(decisions)} decisions")
    return Count(
        len(decisions),
        sum(right(decision, answer) for decision, answer in zip(decisions, answers)),
        sum(right_with_size(decision, answer) for decision, answer in zip(decisions, answers)),
    )


def _where(decisions: Sequence[Decision], answers: Sequence[Answer], keep) -> Count:
    kept = [(decision, answer) for decision, answer in zip(decisions, answers) if keep(decision)]
    return count([decision for decision, _ in kept], [answer for _, answer in kept])


def by_year(decisions: Sequence[Decision], answers: Sequence[Answer]) -> dict[int, Count]:
    """The count of each year, by the last day of the meeting."""
    years = sorted({decision.last.year for decision in decisions})
    return {year: _where(decisions, answers, lambda decision: decision.last.year == year) for year in years}


def by_action(decisions: Sequence[Decision], answers: Sequence[Answer]) -> dict[str, Count]:
    """The count of the raises, the holds and the cuts: of each, how many were answered as such."""
    return {action: _where(decisions, answers, lambda decision: decision.action == action) for action in ACTIONS}


def balanced(decisions: Sequence[Decision], answers: Sequence[Answer]) -> float:
    """The mean of the three shares of :func:`by_action`, over the decisions that occur.

    One answer for everything scores a third here, whatever the answer.
    """
    shares = [held.share for held in by_action(decisions, answers).values() if held.n]
    return sum(shares) / len(shares) if shares else 0.0


def around(decisions: Sequence[Decision], answers: Sequence[Answer], last_day: dt.date) -> tuple[Count, Count]:
    """The counts of the decisions up to ``last_day`` and of those after it."""
    return (
        _where(decisions, answers, lambda decision: decision.last <= last_day),
        _where(decisions, answers, lambda decision: decision.last > last_day),
    )


def table_sha256(decisions: Sequence[Decision]) -> str:
    """Names a table of decisions: the SHA-256 of its text as the package's CSV writes it."""
    from .decisions import to_csv

    return hashlib.sha256(to_csv(decisions).encode("utf-8")).hexdigest()
