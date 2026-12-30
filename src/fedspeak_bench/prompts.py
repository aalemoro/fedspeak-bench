"""The wordings in which a model is asked for a label.

A model's score belongs to a model *and* a wording: the same model can do
well when asked one way and badly when asked another. So every model is
asked in at least two wordings, each kept as a text file in this package
and named in every result by its name and by the SHA-256 of its text.

``paper``
    The zero-shot prompt of Shah, Paturi and Chava (2023), section 4.4,
    word for word (the curly quotation marks of the typeset paper written
    as straight ones). It asks for the label on the first line and a short
    explanation on the second. The wording is theirs; the paper is
    published under CC BY 4.0 in the ACL Anthology.

``definitions``
    Written for this project. It says where the sentence comes from,
    defines the three labels in the paper's sense (the policy the sentence
    points to) and asks for one word.

``definitions-dnh``, ``definitions-nhd``
    The same text as ``definitions`` with the three labels named in another
    order, in the list of definitions and in the line that asks for one
    word: dovish, neutral, hawkish and neutral, hawkish, dovish. With
    ``definitions`` (hawkish, dovish, neutral) each label is named first
    once, second once and last once. A model whose answers follow the place
    of a label and not the sentence shows it across the three.

In each file ``{sentence}`` marks where the sentence goes. A wording of
your own is a text file with that mark: :func:`from_file`.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

SLOT = "{sentence}"

#: Name -> whose wording it is.
WORDINGS: dict[str, str] = {
    "paper": "Shah, Paturi and Chava (2023), section 4.4, word for word",
    "definitions": "written for fedspeak-bench",
    "definitions-dnh": "written for fedspeak-bench: definitions with the labels named dovish, neutral, hawkish",
    "definitions-nhd": "written for fedspeak-bench: definitions with the labels named neutral, hawkish, dovish",
}
NAMES = tuple(WORDINGS)

#: The wordings that say the same thing and differ only in the order in
#: which they name the labels, with that order.
ORDERS: dict[str, tuple[str, str, str]] = {
    "definitions": ("hawkish", "dovish", "neutral"),
    "definitions-dnh": ("dovish", "neutral", "hawkish"),
    "definitions-nhd": ("neutral", "hawkish", "dovish"),
}


@dataclass(frozen=True)
class Prompt:
    """One wording: its name, its text with the mark, and whose it is."""

    name: str
    text: str
    credit: str
    #: The mark that the text holds exactly once.
    slot: str = SLOT

    @property
    def sha256(self) -> str:
        """Of the text as UTF-8, with ``\\n`` line ends and no line end after the last line."""
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def fill(self, sentence: str) -> str:
        """The request for ``sentence``: the text with the sentence in place of the mark."""
        # Not str.format: a sentence may hold braces of its own.
        return self.text.replace(self.slot, " ".join(sentence.split()))


def load(name: str) -> Prompt:
    """One of the wordings that ship with the package."""
    if name not in WORDINGS:
        raise ValueError(f"no wording named {name!r} (there are: {', '.join(NAMES)})")
    body = resources.files(__package__).joinpath("prompts", f"{name}.txt").read_bytes()
    return _prompt(name, body.decode("utf-8"), WORDINGS[name], f"{name}.txt")


def from_file(path: str | os.PathLike[str]) -> Prompt:
    """A wording of the reader's own: UTF-8 text with ``{sentence}`` exactly once.

    It is named after the file, without the extension.
    """
    path = Path(path)
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except OSError as error:
        raise ValueError(f"could not read {path}: {error.strerror or error}") from error
    except UnicodeDecodeError:
        raise ValueError(f"{path} is not UTF-8 text") from None
    if path.stem in WORDINGS:
        raise ValueError(f"{path}: the name {path.stem!r} is taken by a wording of the package; rename the file")
    return _prompt(path.stem, text, f"read from {path.name}", str(path))


def _prompt(name: str, text: str, credit: str, shown: str, slot: str = SLOT, what: str = "the sentence") -> Prompt:
    text = text.replace("\r\n", "\n").rstrip("\n")
    marks = text.count(slot)
    if marks != 1:
        raise ValueError(f"{shown} must hold {slot} exactly once, to mark where {what} goes (found {marks})")
    return Prompt(name, text, credit, slot)
