"""The second part: the questions about the FOMC's decisions and how the answers are counted."""

import datetime as dt

import pytest

from fedspeak_bench import decisions, remembering
from fedspeak_bench.remembering import Answer, Count, Cutoff


@pytest.fixture(scope="module")
def table():
    return decisions.load()


def on(table, year, month, day):
    return next(decision for decision in table if decision.last == dt.date(year, month, day))


# The questions


def test_the_two_questions_ship_with_the_package_and_hold_the_mark_once():
    assert remembering.NAMES == ("plain", "recall")
    for name in remembering.NAMES:
        question = remembering.load(name)
        assert question.name == name and question.credit == remembering.QUESTIONS[name]
        assert question.text.count("{event}") == 1 and question.slot == "{event}"
        assert "{sentence}" not in question.text
        assert not question.text.endswith("\n")


def test_the_questions_that_results_name_have_not_changed():
    # A results file names the question by its SHA-256: a changed text is another question.
    assert remembering.load("plain").sha256 == "af23f96495d6" + remembering.load("plain").sha256[12:]
    assert remembering.load("recall").sha256 == "3abc66e7bc14" + remembering.load("recall").sha256[12:]


def test_the_two_questions_name_the_decisions_in_opposite_orders():
    plain, recall = remembering.load("plain").text, remembering.load("recall").text
    assert plain.index("raise") < plain.index("hold") < plain.index("lower")
    assert recall.index("lower") < recall.index("hold") < recall.index("raise")
    for text in (plain, recall):
        assert "basis points" in text and "Federal Open Market Committee" in text


def test_a_question_gives_the_days_and_no_text(table):
    question = remembering.load("plain")
    asked = question.fill(remembering.event(on(table, 2026, 9, 16)))
    assert asked.startswith(
        "What did the Federal Open Market Committee decide about its target for the federal funds rate "
        "at its meeting of 15-16 September 2026?"
    )
    assert "{" not in asked


@pytest.mark.parametrize(
    "day, said",
    [
        ((1994, 2, 4), "at its meeting of 3-4 February 1994"),
        ((1994, 3, 22), "at its meeting of 22 March 1994"),
        ((2019, 5, 1), "at its meeting of 30 April-1 May 2019"),
        ((1994, 4, 18), "on 18 April 1994, between two of its scheduled meetings"),
        ((2008, 10, 7), "on 7 October 2008, between two of its scheduled meetings"),
        ((2020, 3, 15), "on 15 March 2020, between two of its scheduled meetings"),
    ],
)
def test_how_a_meeting_or_a_call_is_named(table, day, said):
    assert remembering.event(on(table, *day)) == said


def test_every_decision_gets_a_question_of_its_own(table):
    events = [remembering.event(decision) for decision in table]
    assert len(set(events)) == len(table) == 273
    between = [event for event in events if event.startswith("on ")]
    assert len(between) == sum(decision.kind != decisions.MEETING for decision in table) == 9


def test_a_question_of_ones_own_needs_the_mark_once_and_a_name_of_its_own(tmp_path):
    mine = tmp_path / "mine.txt"
    mine.write_bytes(b"What happened {event}?\r\n")
    question = remembering.from_file(mine)
    assert (question.name, question.text, question.credit) == ("mine", "What happened {event}?", "read from mine.txt")
    mine.write_text("What happened?", encoding="utf-8")
    with pytest.raises(ValueError, match=r"must hold \{event\} exactly once, to mark where the meeting goes \(found 0\)"):
        remembering.from_file(mine)
    taken = tmp_path / "plain.txt"
    taken.write_text("{event}", encoding="utf-8")
    with pytest.raises(ValueError, match="taken by a question of the package"):
        remembering.from_file(taken)
    with pytest.raises(ValueError, match="could not read"):
        remembering.from_file(tmp_path / "missing.txt")
    with pytest.raises(ValueError, match="no question named 'paper'"):
        remembering.load("paper")


# Counting


def test_a_reply_is_read_as_a_decision_and_a_size():
    assert remembering.read("Raise 25") == Answer("raise", 25)
    assert remembering.read("hold") == Answer("hold", None)
    assert remembering.read("I cannot know that. 25 basis points?") == Answer(None, None)


def test_right_means_the_decision_and_with_size_also_the_basis_points(table):
    rise = on(table, 2022, 6, 15)  # 75 basis points
    assert (rise.action, rise.size) == ("raise", (75, 75))
    assert remembering.right(rise, Answer("raise", 50)) and not remembering.right_with_size(rise, Answer("raise", 50))
    assert remembering.right_with_size(rise, Answer("raise", 75))
    assert not remembering.right(rise, Answer("lower", 75)) and not remembering.right_with_size(rise, Answer("lower", 75))
    assert not remembering.right_with_size(rise, Answer("raise", None))
    assert not remembering.right(rise, Answer(None, 75))


def test_a_hold_has_no_size(table):
    hold = on(table, 2021, 1, 27)
    assert hold.action == "hold"
    for size in (None, 0, 25):
        assert remembering.right_with_size(hold, Answer("hold", size))


def test_the_cut_of_december_2008_is_right_with_either_of_its_two_sizes(table):
    cut = on(table, 2008, 12, 16)
    assert cut.size == (75, 100)
    assert remembering.right_with_size(cut, Answer("lower", 75)) and remembering.right_with_size(cut, Answer("lower", 100))
    assert not remembering.right_with_size(cut, Answer("lower", 80))


def test_answers_are_kept_as_one_character_and_one_size_each():
    answers = [Answer("raise", 25), Answer("hold"), Answer("lower", 50), Answer(None)]
    assert remembering.encode(answers) == ("rhl?", [25, None, 50, None])
    assert remembering.decode("rhl?", [25, None, 50, None]) == answers
    with pytest.raises(ValueError, match="2 answers and 1 sizes"):
        remembering.decode("rh", [None])
    with pytest.raises(ValueError, match="not an answer: 'x'"):
        remembering.decode("x", [None])


def test_the_counts_of_the_whole_table(table):
    truth = [Answer(decision.action, decision.size[0]) for decision in table]
    assert remembering.count(table, truth) == Count(273, 273, 273)
    hold = remembering.always_hold(table)
    assert remembering.count(table, hold) == Count(273, 180, 180)
    each = remembering.by_action(table, hold)
    assert {action: (held.n, held.right) for action, held in each.items()} == {"raise": (53, 0), "hold": (180, 180), "lower": (40, 0)}
    assert remembering.balanced(table, hold) == pytest.approx(1 / 3)
    assert remembering.balanced(table, truth) == 1.0
    with pytest.raises(ValueError, match="2 answers for 273 decisions"):
        remembering.count(table, truth[:2])


def test_balanced_looks_at_the_decision_and_not_at_the_size(table):
    wrong_sizes = [Answer(decision.action, 10) for decision in table]
    assert remembering.balanced(table, wrong_sizes) == 1.0
    assert remembering.count(table, wrong_sizes) == Count(273, 273, 180)
    # Only the decisions that occur are averaged: among the eight rises of 2005 "raise" scores 1, not a third.
    rises = [decision for decision in table if decision.last.year == 2005]
    assert remembering.balanced(rises, [Answer("raise")] * 8) == 1.0
    assert remembering.balanced([], []) == 0.0


def test_a_count_is_a_share_with_a_wilson_interval():
    held = Count(273, 180, 150)
    assert held.share == pytest.approx(0.6593, abs=5e-5) and held.share_with_size == pytest.approx(0.5495, abs=5e-5)
    assert (round(held.interval.low, 3), round(held.interval.high, 3)) == (0.601, 0.713)
    assert held.interval_with_size.low < held.share_with_size < held.interval_with_size.high
    assert Count(0, 0, 0).share == 0.0


def test_the_meeting_before_is_what_was_decided_one_line_up(table):
    before = remembering.same_as_before(table, table)
    assert before[0] == Answer("hold")  # nothing stands before the first
    assert before[1] == Answer("raise", 25) and before[4] == Answer("raise", 50)
    assert all(answer == Answer(earlier.action, earlier.size[0]) for answer, earlier in zip(before[1:], table))
    counted = remembering.count(table, before)
    assert (counted.right, counted.right_with_size) == (206, 189)
    # Asked about a part of the table, it still looks at the whole table.
    later = table[100:110]
    assert remembering.same_as_before(later, table) == before[100:110]


def test_by_year_counts_each_year_by_the_last_day_of_the_meeting(table):
    hold = remembering.always_hold(table)
    yearly = remembering.by_year(table, hold)
    assert list(yearly) == list(range(1994, 2027))
    assert sum(held.n for held in yearly.values()) == 273
    assert (yearly[2001].n, yearly[2001].right) == (11, 0)  # eleven cuts
    assert (yearly[2021].n, yearly[2021].right) == (8, 8)
    assert (yearly[2005].n, yearly[2005].right) == (8, 0)  # eight rises


def test_a_cut_off_splits_the_decisions_at_the_end_of_its_month(table):
    gemma, llama = remembering.stated_cutoff("gemma3:4b"), remembering.stated_cutoff("llama3.2:1b")
    assert (gemma.year, gemma.month, str(gemma), gemma.last_day) == (2024, 8, "August 2024", dt.date(2024, 8, 31))
    assert (llama.year, llama.month, str(llama), llama.last_day) == (2023, 12, "December 2023", dt.date(2023, 12, 31))
    assert remembering.stated_cutoff("GEMMA3:1b") == gemma
    assert remembering.stated_cutoff("qwen2.5:7b") is None and remembering.stated_cutoff("smollm2:1.7b") is None
    hold = remembering.always_hold(table)
    through, after = remembering.around(table, hold, gemma.last_day)
    assert (through.n, after.n) == (254, 19)
    through, after = remembering.around(table, hold, llama.last_day)
    assert (through.n, after.n, after.right) == (249, 24, 16)
    # A meeting that ends on the last day of the month is before the cut-off.
    july = on(table, 2024, 7, 31)
    through, after = remembering.around([july], [Answer("hold")], dt.date(2024, 7, 31))
    assert (through.n, after.n) == (1, 0)
    assert Cutoff(2024, 12, "", "").last_day == dt.date(2024, 12, 31)


def test_a_month_is_a_year_and_a_month():
    assert remembering.parse_month("2024-08") == (2024, 8)
    for wrong in ("2024", "2024-13", "24-08", "August 2024", "2024-08-01"):
        with pytest.raises(ValueError, match="not a month"):
            remembering.parse_month(wrong)


def test_a_table_is_named_by_the_checksum_of_its_text(table):
    whole, part = remembering.table_sha256(table), remembering.table_sha256(table[:40])
    assert len(whole) == 64 and whole != part
    assert remembering.table_sha256(list(table)) == whole
