"""Two classifiers that need no model: the floor any model has to clear.

*Majority class* answers with the most frequent label of some labelled
sentences, whatever it is asked.

*Word list* counts the hawkish and the dovish phrases that the tone measure
of `cbdiff <https://github.com/aalemoro/central-bank-diff>`_ finds in the
sentence and answers with the side that has more, or neutral when they are
level, which includes finding nothing. That list was written from the
wording of FOMC statements and ECB decisions; it has never seen these
sentences or their labels.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from .labels import DOVISH, HAWKISH, LABELS, NEUTRAL


@dataclass(frozen=True)
class MajorityClass:
    """Always the same answer."""

    label: str

    @classmethod
    def of(cls, labels: Iterable[str]) -> "MajorityClass":
        """The most frequent of ``labels``; on a tie, the first in the dataset's order."""
        counts = Counter(labels)
        if not counts:
            raise ValueError("no labels to take the majority of")
        unknown = sorted(set(counts) - set(LABELS))
        if unknown:
            raise ValueError(f"not a label: {unknown[0]!r}")
        return cls(max(LABELS, key=lambda label: counts[label]))

    def classify(self, sentence: str) -> str:
        return self.label


class WordList:
    """The side on which cbdiff's tone measure counts more phrases."""

    def __init__(self, lexicon: object | None = None) -> None:
        try:
            import cbdiff
        except ImportError as error:  # pragma: no cover - a declared dependency
            raise RuntimeError(
                "the word-list baseline needs cbdiff: "
                "pip install git+https://github.com/aalemoro/central-bank-diff.git"
            ) from error
        self._count = cbdiff.tone.sentence_hits
        self._split = cbdiff.split_sentences
        self.lexicon = lexicon if lexicon is not None else cbdiff.load_lexicon()

    def phrases(self, sentence: str) -> list[tuple[str, str]]:
        """The phrases counted in ``sentence``, as (direction, phrase), in reading order."""
        return [
            (hit.direction, hit.phrase)
            for part in self._split(sentence)
            for hit in self._count(part, self.lexicon)
        ]

    def classify(self, sentence: str) -> str:
        directions = [direction for direction, _ in self.phrases(sentence)]
        hawkish, dovish = directions.count(HAWKISH), directions.count(DOVISH)
        if hawkish > dovish:
            return HAWKISH
        if dovish > hawkish:
            return DOVISH
        return NEUTRAL


def word_list_identity() -> dict[str, str]:
    """Which word list an installed cbdiff carries: its version and the SHA-256 of the list."""
    from importlib import resources

    import cbdiff

    body = resources.files("cbdiff").joinpath("lexicon.ini").read_bytes()
    # Line endings differ between a checkout on Windows and one elsewhere.
    return {
        "cbdiff": cbdiff.__version__,
        "lexicon_sha256": hashlib.sha256(body.replace(b"\r\n", b"\n")).hexdigest(),
    }
