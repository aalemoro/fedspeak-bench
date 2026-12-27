"""Scores of a three-way classification, with intervals.

An answer is a pair ``(gold, predicted)``. ``predicted`` is ``None`` when
there was no answer that could be read as one of the three labels (a
refusal, an empty reply, two labels at once). Such an answer is never right:
it stays in every denominator, so a classifier cannot raise its score by
answering only the sentences it finds easy.

The F1 figures follow the usual definitions (those of scikit-learn's
``f1_score``): per label, the harmonic mean of precision and recall, 0 when
the label was never predicted or never occurs; *macro* is the plain mean
over the three labels, *weighted* the mean weighted by how often each label
occurs in the gold answers. Shah, Paturi and Chava (2023) report the
weighted figure.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from statistics import NormalDist
from typing import Callable, Iterable, Mapping

from .labels import LABELS

Pair = tuple[str, "str | None"]
Cells = Mapping[Pair, int]


@dataclass(frozen=True)
class LabelScore:
    """How one label was handled."""

    support: int  # gold answers with this label
    predicted: int  # answers that chose this label
    correct: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class Interval:
    low: float
    high: float


@dataclass(frozen=True)
class Score:
    """Everything reported about one classifier on one set of sentences."""

    n: int
    unreadable: int
    accuracy: float
    accuracy_interval: Interval
    macro_f1: float
    macro_f1_interval: Interval
    weighted_f1: float
    weighted_f1_interval: Interval
    by_label: dict[str, LabelScore]
    level: float
    resamples: int
    seed: int


def tally(pairs: Iterable[Pair]) -> Counter[Pair]:
    """Count the pairs, refusing gold answers that are not labels."""
    cells: Counter[Pair] = Counter()
    for gold, predicted in pairs:
        if gold not in LABELS:
            raise ValueError(f"gold answer is not a label: {gold!r}")
        if predicted is not None and predicted not in LABELS:
            raise ValueError(f"prediction is neither a label nor None: {predicted!r}")
        cells[(gold, predicted)] += 1
    if not cells:
        raise ValueError("nothing to score")
    return cells


def accuracy(cells: Cells) -> float:
    total = sum(cells.values())
    return sum(count for (gold, predicted), count in cells.items() if gold == predicted) / total


def label_scores(cells: Cells) -> dict[str, LabelScore]:
    scores = {}
    for label in LABELS:
        support = sum(count for (gold, _), count in cells.items() if gold == label)
        predicted = sum(count for (_, answer), count in cells.items() if answer == label)
        correct = cells.get((label, label), 0)
        precision = correct / predicted if predicted else 0.0
        recall = correct / support if support else 0.0
        f1 = 2 * correct / (support + predicted) if support + predicted else 0.0
        scores[label] = LabelScore(support, predicted, correct, precision, recall, f1)
    return scores


def macro_f1(cells: Cells) -> float:
    scores = label_scores(cells)
    return sum(score.f1 for score in scores.values()) / len(LABELS)


def weighted_f1(cells: Cells) -> float:
    scores = label_scores(cells)
    total = sum(score.support for score in scores.values())
    return sum(score.f1 * score.support for score in scores.values()) / total


def wilson(successes: int, n: int, level: float = 0.95) -> Interval:
    """Wilson score interval for a share of ``successes`` out of ``n``."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must lie between 0 and n")
    z = NormalDist().inv_cdf((1 + level) / 2)
    share = successes / n
    centre = (share + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((share * (1 - share) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    # At 0 and n the bound is the share itself; rounding must not move it.
    low = 0.0 if successes == 0 else max(0.0, centre - half)
    high = 1.0 if successes == n else min(1.0, centre + half)
    return Interval(low, high)


def bootstrap(
    cells: Cells,
    statistic: Callable[[Cells], float],
    *,
    resamples: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> Interval:
    """Percentile interval of ``statistic`` over resamples of the answers.

    The answers are drawn again with replacement, ``resamples`` times, each
    time as many as there are. Only the count of each (gold, predicted) pair
    matters to the statistics here, so the pairs are drawn directly. The same
    seed gives the same interval.
    """
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    kinds = sorted(cells, key=lambda pair: (pair[0], pair[1] or ""))
    weights = [cells[kind] for kind in kinds]
    total = sum(weights)
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        drawn = Counter(rng.choices(kinds, weights=weights, k=total))
        values.append(statistic(drawn))
    values.sort()
    return Interval(_quantile(values, (1 - level) / 2), _quantile(values, (1 + level) / 2))


@dataclass(frozen=True)
class Difference:
    """A statistic of one classifier minus the same statistic of another, on the same sentences."""

    first: float
    second: float
    interval: Interval

    @property
    def value(self) -> float:
        return self.first - self.second

    @property
    def separates(self) -> bool:
        """Whether the interval leaves out 0."""
        return self.interval.low > 0 or self.interval.high < 0


def paired_difference(
    answers: Iterable[tuple[str, "str | None", "str | None"]],
    statistic: Callable[[Cells], float] = weighted_f1,
    *,
    resamples: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> Difference:
    """How far apart two classifiers are on sentences that both answered.

    ``answers`` holds, per sentence, the gold label and the answer of each
    classifier. Two classifiers scored on the same sentences are not two
    independent samples: an easy sentence is easy for both. So the sentences
    are drawn again with replacement, each with both of its answers, and the
    difference of the statistic is recomputed on every draw. An interval
    that contains 0 does not separate the two.
    """
    if resamples < 1:
        raise ValueError("resamples must be at least 1")
    counted: Counter[tuple[str, str | None, str | None]] = Counter(answers)
    first = tally((gold, a) for gold, a, _ in counted.elements())
    second = tally((gold, b) for gold, _, b in counted.elements())
    kinds = sorted(counted, key=lambda triple: (triple[0], triple[1] or "", triple[2] or ""))
    weights = [counted[kind] for kind in kinds]
    total = sum(weights)
    rng = random.Random(seed)
    values = []
    for _ in range(resamples):
        drawn = Counter(rng.choices(kinds, weights=weights, k=total))
        a: Counter[Pair] = Counter()
        b: Counter[Pair] = Counter()
        for (gold, one, other), count in drawn.items():
            a[(gold, one)] += count
            b[(gold, other)] += count
        values.append(statistic(a) - statistic(b))
    values.sort()
    return Difference(
        statistic(first),
        statistic(second),
        Interval(_quantile(values, (1 - level) / 2), _quantile(values, (1 + level) / 2)),
    )


def score(
    pairs: Iterable[Pair],
    *,
    resamples: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> Score:
    """Score a classifier's answers. See the module text for the definitions."""
    cells = tally(pairs)
    n = sum(cells.values())
    right = sum(count for (gold, predicted), count in cells.items() if gold == predicted)
    return Score(
        n=n,
        unreadable=sum(count for (_, predicted), count in cells.items() if predicted is None),
        accuracy=right / n,
        accuracy_interval=wilson(right, n, level),
        macro_f1=macro_f1(cells),
        macro_f1_interval=bootstrap(cells, macro_f1, resamples=resamples, seed=seed, level=level),
        weighted_f1=weighted_f1(cells),
        weighted_f1_interval=bootstrap(cells, weighted_f1, resamples=resamples, seed=seed, level=level),
        by_label=label_scores(cells),
        level=level,
        resamples=resamples,
        seed=seed,
    )


def _quantile(ordered: list[float], q: float) -> float:
    """Quantile by linear interpolation between the two nearest values."""
    position = q * (len(ordered) - 1)
    below = int(position)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (ordered[above] - ordered[below]) * (position - below)
