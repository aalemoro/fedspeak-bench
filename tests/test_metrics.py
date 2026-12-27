"""The scores, on answers small enough to work out by hand.

The accuracy and F1 figures of the fifteen answers below were also computed
with scikit-learn 1.10 (``accuracy_score``, ``f1_score`` with ``average``
set to ``"macro"`` and ``"weighted"``) when these tests were written, and
agree with it to the last digit shown.
"""

import math

import pytest

from fedspeak_bench.metrics import (
    Interval,
    accuracy,
    bootstrap,
    label_scores,
    macro_f1,
    score,
    tally,
    weighted_f1,
    wilson,
)

GOLD = ["dovish"] * 5 + ["hawkish"] * 4 + ["neutral"] * 6
ANSWERS = [
    "dovish", "dovish", "dovish", "neutral", "hawkish",
    "hawkish", "hawkish", "neutral", "dovish",
    "neutral", "neutral", "neutral", "neutral", "hawkish", "dovish",
]  # fmt: skip


def cells(answers):
    return tally(zip(GOLD, answers))


def test_accuracy_and_f1_of_fifteen_answers():
    counted = cells(ANSWERS)
    assert accuracy(counted) == pytest.approx(9 / 15)
    assert macro_f1(counted) == pytest.approx(0.5888888888888889)
    assert weighted_f1(counted) == pytest.approx(0.6)


def test_each_label_has_its_precision_recall_and_f1():
    by_label = label_scores(cells(ANSWERS))
    dovish = by_label["dovish"]
    assert (dovish.support, dovish.predicted, dovish.correct) == (5, 5, 3)
    assert dovish.precision == pytest.approx(0.6)
    assert dovish.recall == pytest.approx(0.6)
    assert by_label["hawkish"].f1 == pytest.approx(0.5)
    assert by_label["neutral"].f1 == pytest.approx(2 / 3)


def test_an_unreadable_answer_is_wrong_and_stays_in_the_count():
    answers = list(ANSWERS)
    answers[0] = None  # was right
    answers[9] = None  # was right
    counted = cells(answers)
    assert sum(counted.values()) == 15
    assert accuracy(counted) == pytest.approx(7 / 15)
    assert macro_f1(counted) == pytest.approx(0.4966329966329966)
    assert weighted_f1(counted) == pytest.approx(0.49966329966329964)
    # The label lost a correct answer and a prediction, not a gold sentence.
    dovish = label_scores(counted)["dovish"]
    assert (dovish.support, dovish.predicted, dovish.correct) == (5, 4, 2)


def test_one_answer_for_everything_scores_zero_on_the_other_labels():
    counted = cells(["neutral"] * 15)
    assert accuracy(counted) == pytest.approx(6 / 15)
    by_label = label_scores(counted)
    assert by_label["dovish"].f1 == 0.0
    assert by_label["hawkish"].precision == 0.0
    assert by_label["neutral"].f1 == pytest.approx(2 * 6 / (6 + 15))
    assert macro_f1(counted) == pytest.approx(0.19047619047619047)
    assert weighted_f1(counted) == pytest.approx(0.22857142857142856)


def test_a_label_that_never_occurs_counts_as_zero_in_the_macro_mean():
    counted = tally([("dovish", "dovish"), ("hawkish", "hawkish")])
    assert macro_f1(counted) == pytest.approx(2 / 3)
    assert weighted_f1(counted) == pytest.approx(1.0)


def test_gold_answers_and_predictions_must_be_labels():
    with pytest.raises(ValueError, match="gold answer"):
        tally([("positive", "dovish")])
    with pytest.raises(ValueError, match="gold answer"):
        tally([(None, "dovish")])
    with pytest.raises(ValueError, match="prediction"):
        tally([("dovish", "Dovish")])
    with pytest.raises(ValueError, match="nothing to score"):
        tally([])


def test_wilson_interval_against_figures_worked_by_hand():
    # 8 of 10 at 95%: centre (0.8 + z²/20) / (1 + z²/10), z = 1.959964.
    interval = wilson(8, 10)
    assert interval.low == pytest.approx(0.4902, abs=5e-5)
    assert interval.high == pytest.approx(0.9433, abs=5e-5)
    half = wilson(248, 496)
    assert half.low == pytest.approx(1 - half.high)
    assert half.high - half.low == pytest.approx(0.0877, abs=5e-5)


def test_wilson_interval_at_the_ends_and_narrower_at_a_lower_level():
    assert wilson(0, 10).low == 0.0
    assert wilson(0, 10).high == pytest.approx(0.2775, abs=5e-5)
    assert wilson(10, 10).high == 1.0
    assert wilson(10, 10).low == pytest.approx(1 - 0.2775, abs=5e-5)
    wide, narrow = wilson(30, 50), wilson(30, 50, level=0.8)
    assert wide.low < narrow.low < 0.6 < narrow.high < wide.high


def test_wilson_refuses_impossible_counts():
    with pytest.raises(ValueError):
        wilson(1, 0)
    with pytest.raises(ValueError):
        wilson(11, 10)
    with pytest.raises(ValueError):
        wilson(-1, 10)


def test_bootstrap_is_repeatable_and_brackets_the_figure():
    counted = cells(ANSWERS)
    first = bootstrap(counted, macro_f1, resamples=400, seed=7)
    again = bootstrap(counted, macro_f1, resamples=400, seed=7)
    other = bootstrap(counted, macro_f1, resamples=400, seed=8)
    assert first == again
    assert first != other
    assert 0.0 <= first.low < macro_f1(counted) < first.high <= 1.0


def test_bootstrap_of_a_certain_result_has_no_width():
    counted = tally([("dovish", "dovish")] * 20)
    assert bootstrap(counted, accuracy, resamples=50) == Interval(1.0, 1.0)


def test_bootstrap_narrows_as_the_sample_grows():
    small = bootstrap(tally(zip(GOLD, ANSWERS)), weighted_f1, resamples=300, seed=1)
    large = bootstrap(tally(zip(GOLD * 40, ANSWERS * 40)), weighted_f1, resamples=300, seed=1)
    assert (large.high - large.low) < (small.high - small.low) / 3


def test_bootstrap_interval_of_accuracy_is_close_to_wilson_on_a_large_sample():
    counted = tally(zip(GOLD * 40, ANSWERS * 40))
    drawn = bootstrap(counted, accuracy, resamples=2000, seed=0)
    exact = wilson(9 * 40, 15 * 40)
    assert drawn.low == pytest.approx(exact.low, abs=0.01)
    assert drawn.high == pytest.approx(exact.high, abs=0.01)


def test_score_puts_it_all_together():
    answers = list(ANSWERS)
    answers[3] = None
    result = score(zip(GOLD, answers), resamples=200, seed=3)
    assert result.n == 15
    assert result.unreadable == 1
    assert result.accuracy == pytest.approx(9 / 15)
    assert result.accuracy_interval == wilson(9, 15)
    assert result.macro_f1_interval.low <= result.macro_f1 <= result.macro_f1_interval.high
    assert result.weighted_f1_interval.low <= result.weighted_f1 <= result.weighted_f1_interval.high
    assert set(result.by_label) == {"dovish", "hawkish", "neutral"}
    assert (result.level, result.resamples, result.seed) == (0.95, 200, 3)
    assert not math.isnan(result.macro_f1)


def test_score_reads_any_iterable_once():
    result = score(iter([("dovish", "dovish"), ("neutral", None)]), resamples=10)
    assert (result.n, result.unreadable) == (2, 1)
