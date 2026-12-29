"""The FOMC's decisions, read from pages recorded from federalreserve.gov on 29 December 2026."""

import datetime as dt
from collections import Counter
from pathlib import Path

import pytest

from fedspeak_bench import decisions
from fedspeak_bench.decisions import Change, Decision, DecisionError, Meeting

PAGES = Path(__file__).parent / "fixtures" / "www.federalreserve.gov" / "monetarypolicy"
D = dt.date


def page(name):
    return (PAGES / name).read_bytes().decode("utf-8-sig")


def recorded(address):
    assert address.startswith(decisions.SITE)
    return page(address[len(decisions.SITE) :])


@pytest.fixture(scope="module")
def changes():
    return decisions.parse_changes(page("openmarket.htm")) + decisions.parse_changes(page("openmarket_archive.htm"))


@pytest.fixture(scope="module")
def table():
    return decisions.from_pages(recorded)


# The table of changes ------------------------------------------------------


def test_the_two_pages_list_111_changes_from_1990_to_2026(changes):
    assert len(decisions.parse_changes(page("openmarket.htm"))) == 61
    assert len(decisions.parse_changes(page("openmarket_archive.htm"))) == 50
    assert changes[0] == Change(D(2026, 12, 10), 25, 25, "4.00-4.25")
    assert changes[-1] == Change(D(1990, 7, 13), -25, -25, "8.00")
    assert len(set(changes)) == 111


def test_lines_of_every_layout_are_read(changes):
    by_day = {change.day: change for change in changes}
    # Newer tables write 0 for the side that did not move, older ones three dots.
    assert by_day[D(2024, 9, 19)] == Change(D(2024, 9, 19), -50, -50, "4.75-5.00")
    assert by_day[D(2005, 8, 9)] == Change(D(2005, 8, 9), 25, 25, "3.50")
    # Every other line of the older tables carries a class on its <tr>.
    assert D(2008, 10, 29) in by_day and D(2008, 4, 30) in by_day and D(2001, 6, 27) in by_day
    # The day with a footnote mark, and the one change that is a range.
    assert by_day[D(2020, 3, 4)] == Change(D(2020, 3, 4), -50, -50, "1.00-1.25")
    assert by_day[D(2008, 12, 16)] == Change(D(2008, 12, 16), -75, -100, "0-0.25")
    assert by_day[D(2008, 12, 16)].action == "lower" and by_day[D(2022, 6, 16)].action == "raise"


def _ends(level):
    low, _, high = level.partition("-")
    return float(low), float(high or low)


def test_every_level_is_the_one_before_plus_the_change(changes):
    in_order = sorted(changes, key=lambda change: change.day)
    for before, after in zip(in_order, in_order[1:]):
        (low, high), (new_low, new_high) = _ends(before.level), _ends(after.level)
        moved = {round((new_low - low) * 100), round((new_high - high) * 100)}
        # 16 December 2008: from 1.00 to 0-0.25 is "75-100".
        assert moved == {after.least, after.most}, after


HAND = """
<h4 class="borderdash">FOMC's target federal funds rate or range, change (basis points) and level</h4>
<h4>2031</h4>
<table><thead><tr><th>Date</th><th>Increase</th><th>Decrease</th><th>Level (%)</th></tr></thead>
<tbody>
<tr><td>June 12</td><td>25</td><td>0</td><td>4.25-4.50</td></tr>
<tr class="shaded"><td class="bold">March 4<a href="#fn">*</a></td><td>...</td><td>50</td><td>4.00-4.25</td></tr>
</tbody></table>
<h4>2030</h4>
<table><tr><td>January 30</td><td>&nbsp;</td><td>75-100</td><td>4.50&ndash;4.75</td></tr></table>
"""


def test_a_table_written_by_hand(changes):
    assert decisions.parse_changes(HAND.replace("&ndash;", "-")) == [
        Change(D(2031, 6, 12), 25, 25, "4.25-4.50"),
        Change(D(2031, 3, 4), -50, -50, "4.00-4.25"),
        Change(D(2030, 1, 30), -75, -100, "4.50-4.75"),
    ]


@pytest.mark.parametrize(
    "broken, said",
    [
        (HAND.replace("<td>25</td><td>0</td>", "<td>25</td><td>25</td>"), "an increase or a decrease"),
        (HAND.replace("<td>25</td><td>0</td>", "<td>0</td><td>...</td>"), "an increase or a decrease"),
        (HAND.replace("June 12", "Juno 12"), "not a day"),
        (HAND.replace("<td>4.25-4.50</td>", ""), "3 cells"),
        (HAND.replace("4.25-4.50", "about 4"), "not a change and a level"),
        (HAND.replace("<td>25</td>", "<td>a quarter</td>"), "not a change and a level"),
        ("<h4>Open market operations</h4><p>No table.</p>", "no table of changes"),
    ],
)
def test_a_line_that_is_not_understood_is_an_error_not_a_guess(broken, said):
    with pytest.raises(DecisionError, match=said):
        decisions.parse_changes(broken.replace("&ndash;", "-"))


# Meetings ------------------------------------------------------------------


def test_a_year_of_historical_materials():
    year = decisions.parse_history(page("fomchistorical2008.htm"))
    assert len(year) == 14
    assert year[0] == Meeting(D(2008, 1, 9), D(2008, 1, 9), "conference call", statement=False)
    assert year[1] == Meeting(D(2008, 1, 21), D(2008, 1, 21), "conference call", statement=True)
    assert year[2] == Meeting(D(2008, 1, 29), D(2008, 1, 30), "meeting", statement=True)
    assert year[-1] == Meeting(D(2008, 12, 15), D(2008, 12, 16), "meeting", statement=True)
    assert Counter(meeting.kind for meeting in year) == {"meeting": 8, "conference call": 6}


def test_the_ways_a_heading_writes_its_days():
    by_first = lambda name: {meeting.first: meeting for meeting in decisions.parse_history(page(name))}
    # "June 30-July 1 Meeting - 1998" and "April/May 30-1 Meeting - 2019"
    assert by_first("fomchistorical1998.htm")[D(1998, 6, 30)].last == D(1998, 7, 1)
    assert by_first("fomchistorical2019.htm")[D(2019, 4, 30)].last == D(2019, 5, 1)
    assert by_first("fomchistorical1995.htm")[D(1995, 1, 31)].last == D(1995, 2, 1)
    year = by_first("fomchistorical2020.htm")
    assert year[D(2020, 3, 2)].kind == "unscheduled" and year[D(2020, 3, 15)].kind == "unscheduled"
    assert year[D(2020, 3, 17)] == Meeting(D(2020, 3, 17), D(2020, 3, 18), "cancelled")
    assert year[D(2020, 3, 19)].kind == "notation vote"
    assert by_first("fomchistorical2019.htm")[D(2019, 10, 4)].kind == "unscheduled"


def test_the_first_statement_on_the_boards_pages_is_of_february_1994():
    stated = [
        meeting
        for year in range(1990, 1995)
        for meeting in decisions.parse_history(page(f"fomchistorical{year}.htm"))
        if meeting.statement
    ]
    assert stated[0].last == decisions.FIRST == D(1994, 2, 4)


def test_the_calendar_page():
    text = page("fomccalendars.htm")
    assert decisions.calendar_years(text) == [2021, 2022, 2023, 2024, 2025, 2026, 2027]
    calendar = decisions.parse_calendar(text)
    assert len(calendar) == 57
    assert calendar[0] == Meeting(D(2026, 1, 27), D(2026, 1, 28), "meeting", statement=True)
    by_first = {meeting.first: meeting for meeting in calendar}
    assert by_first[D(2026, 12, 8)] == Meeting(D(2026, 12, 8), D(2026, 12, 9), "meeting", statement=True)
    # "Apr/May 30-1", "Jan/Feb 31-1", "Oct/Nov 31-1"
    assert by_first[D(2024, 4, 30)].last == D(2024, 5, 1)
    assert by_first[D(2023, 1, 31)].last == D(2023, 2, 1)
    assert by_first[D(2023, 10, 31)].last == D(2023, 11, 1)
    # The vote of 22 August 2025 on the longer-run goals links a statement of another kind.
    assert by_first[D(2025, 8, 22)] == Meeting(D(2025, 8, 22), D(2025, 8, 22), "notation vote", statement=False)
    # The eight meetings of 2027 are still to come.
    ahead = [meeting for meeting in calendar if not meeting.held]
    assert len(ahead) == 8 and {meeting.first.year for meeting in ahead} == {2027}
    assert all(meeting.held and meeting.statement for meeting in calendar if meeting.kind == "meeting" and meeting.last.year < 2027)


@pytest.mark.parametrize("text", ["Smarch 3 Meeting", "March Meeting", "March 3-2 Meeting", "Ma 3 Meeting"])
def test_days_that_cannot_be_read_are_refused(text):
    with pytest.raises(DecisionError):
        decisions.parse_history(f"<h5>{text} - 2030</h5>")


# From pages to decisions -----------------------------------------------------


def test_the_recorded_pages_give_273_decisions(table):
    assert len(table) == 273
    assert Counter(decision.action for decision in table) == {"hold": 180, "raise": 53, "lower": 40}
    assert Counter(decision.kind for decision in table) == {"meeting": 264, "conference call": 7, "unscheduled": 2}
    assert table[0] == Decision(D(1994, 2, 3), D(1994, 2, 4), "meeting", "raise", (25, 25), "3.25", D(1994, 2, 4))
    assert table[-1] == Decision(D(2026, 12, 8), D(2026, 12, 9), "meeting", "raise", (25, 25), "4.00-4.25", D(2026, 12, 10))
    assert [decision.last for decision in table] == sorted(decision.last for decision in table)


def test_every_change_since_february_1994_belongs_to_one_decision(table, changes):
    listed = [decision.listed for decision in table if decision.listed]
    assert sorted(listed) == sorted(change.day for change in changes if change.day >= decisions.FIRST)
    assert len(listed) == len(set(listed)) == 93
    assert all((decision.listed is None) == (decision.action == "hold") for decision in table)


def test_a_change_is_listed_on_the_day_of_the_meeting_or_up_to_two_days_later(table):
    gaps = Counter((decision.listed - decision.last).days for decision in table if decision.listed)
    assert set(gaps) == {0, 1, 2}
    # Through 2008 the day it was announced; from 2015 the day after the meeting.
    assert all((d.listed - d.last).days == 1 for d in table if d.listed and d.last.year >= 2015 and d.kind == "meeting")
    assert all((d.listed - d.last).days == 0 for d in table if d.listed and d.last.year <= 2008 and d.kind == "meeting")
    (late,) = [decision for decision in table if decision.listed and (decision.listed - decision.last).days == 2]
    assert late == Decision(D(2020, 3, 2), D(2020, 3, 2), "unscheduled", "lower", (50, 50), "1.00-1.25", D(2020, 3, 4))


def test_calls_and_unscheduled_meetings_count_only_when_the_target_moved(table):
    off_calendar = [decision for decision in table if decision.kind != "meeting"]
    assert [decision.last for decision in off_calendar] == [
        D(1994, 4, 18), D(1998, 10, 15), D(2001, 1, 3), D(2001, 4, 18), D(2001, 9, 17),
        D(2008, 1, 21), D(2008, 10, 7), D(2020, 3, 2), D(2020, 3, 15),
    ]  # fmt: skip
    assert all(decision.action == "lower" for decision in off_calendar[1:]) and off_calendar[0].action == "raise"
    days = {decision.last for decision in table}
    # A call with a statement and no change, an unscheduled meeting on repo operations, the cancelled meeting.
    assert not days & {D(2008, 3, 10), D(2019, 10, 4), D(2020, 3, 18), D(2025, 8, 22)}


def test_a_hold_keeps_the_level_of_the_last_change(table):
    by_last = {decision.last: decision for decision in table}
    assert by_last[D(1994, 7, 6)] == Decision(D(1994, 7, 5), D(1994, 7, 6), "meeting", "hold", (0, 0), "4.25")
    assert by_last[D(2008, 9, 16)].level == "2.00" and by_last[D(2008, 9, 16)].action == "hold"
    assert {decision.level for decision in table if 2009 <= decision.last.year <= 2014} == {"0-0.25"}
    assert by_last[D(2015, 12, 16)].level == "0.25-0.50" and by_last[D(2015, 10, 28)].level == "0-0.25"
    assert by_last[D(2026, 10, 28)].level == "3.75-4.00"
    assert by_last[D(2008, 12, 16)].size == (75, 100) and by_last[D(2008, 12, 16)].basis_points == "75-100"


def test_years_as_they_are_remembered(table):
    moves = lambda year: Counter(decision.action for decision in table if decision.last.year == year)
    assert moves(2001) == {"lower": 11}
    assert moves(2005) == {"raise": 8}
    assert moves(2008) == {"lower": 7, "hold": 3}
    assert moves(2022) == {"raise": 7, "hold": 1}
    assert all(moves(year) == {"hold": 8} for year in (2009, 2010, 2011, 2012, 2013, 2014, 2021))


def meeting(first, last=None, kind="meeting", **more):
    return Meeting(D(*first), D(*(last or first)), kind, **more)


def test_decide_on_meetings_and_changes_written_by_hand():
    meetings = [
        meeting((2030, 1, 29), (2030, 1, 30)),
        meeting((2030, 3, 2), kind="unscheduled"),
        meeting((2030, 3, 10), kind="conference call"),
        meeting((2030, 3, 18), (2030, 3, 19), kind="cancelled"),
        meeting((2030, 4, 28), (2030, 4, 29)),
        meeting((2030, 5, 5), kind="notation vote"),
        meeting((2030, 6, 10), (2030, 6, 11)),
        meeting((2030, 7, 29), (2030, 7, 30), held=False),
    ]
    changes = [
        Change(D(2030, 1, 31), 25, 25, "2.00-2.25"),
        Change(D(2030, 3, 4), -50, -50, "1.50-1.75"),
        Change(D(2030, 6, 11), -25, -25, "1.25-1.50"),
    ]
    assert decisions.decide(reversed(meetings), changes, since=D(2030, 1, 1)) == [
        Decision(D(2030, 1, 29), D(2030, 1, 30), "meeting", "raise", (25, 25), "2.00-2.25", D(2030, 1, 31)),
        Decision(D(2030, 3, 2), D(2030, 3, 2), "unscheduled", "lower", (50, 50), "1.50-1.75", D(2030, 3, 4)),
        Decision(D(2030, 4, 28), D(2030, 4, 29), "meeting", "hold", (0, 0), "1.50-1.75"),
        Decision(D(2030, 6, 10), D(2030, 6, 11), "meeting", "lower", (25, 25), "1.25-1.50", D(2030, 6, 11)),
    ]
    assert [one.last for one in decisions.decide(meetings, changes, since=D(2030, 4, 1))] == [D(2030, 4, 29), D(2030, 6, 11)]


def test_a_change_with_no_meeting_near_it_is_refused_unless_it_is_before_the_start():
    meetings = [meeting((2030, 1, 29), (2030, 1, 30)), meeting((2030, 4, 28), (2030, 4, 29))]
    lone = [Change(D(2030, 1, 30), 25, 25, "2.00"), Change(D(2030, 2, 14), -25, -25, "1.75")]
    with pytest.raises(DecisionError, match="2030-02-14 has no meeting or call in the 2 days before it"):
        decisions.decide(meetings, lone, since=D(2030, 1, 1))
    # Before the start it is only the level in force: the April meeting holds at 1.75.
    (april,) = decisions.decide(meetings, lone, since=D(2030, 3, 1))
    assert april == Decision(D(2030, 4, 28), D(2030, 4, 29), "meeting", "hold", (0, 0), "1.75")
    # Three days after a meeting is too far.
    with pytest.raises(DecisionError, match="no meeting or call"):
        decisions.decide(meetings, [Change(D(2030, 2, 2), 25, 25, "2.00")], since=D(2030, 1, 1))


def test_two_changes_cannot_belong_to_one_meeting_and_a_hold_needs_a_level():
    meetings = [meeting((2030, 1, 29), (2030, 1, 30))]
    twice = [Change(D(2030, 1, 30), 25, 25, "2.00"), Change(D(2030, 1, 31), 25, 25, "2.25")]
    with pytest.raises(DecisionError, match="two changes"):
        decisions.decide(meetings, twice, since=D(2030, 1, 1))
    with pytest.raises(DecisionError, match="no level of the target is known"):
        decisions.decide(meetings, [], since=D(2030, 1, 1))


def test_a_change_goes_to_the_later_of_two_gatherings_in_reach():
    meetings = [meeting((2030, 3, 2), kind="conference call"), meeting((2030, 3, 3), kind="conference call")]
    (only,) = decisions.decide(meetings, [Change(D(2030, 3, 4), -50, -50, "1.50")], since=D(2030, 1, 1))
    assert only.last == D(2030, 3, 3)


def test_the_1990s_before_the_first_statement_cannot_be_decided_this_way(changes):
    meetings = [m for year in range(1990, 1995) for m in decisions.parse_history(page(f"fomchistorical{year}.htm"))]
    with pytest.raises(DecisionError, match="1990-07-13 has no meeting or call"):
        decisions.decide(meetings, changes, since=D(1990, 1, 1))
    # The figures of the module's first lines: of the 18 changes before February 1994,
    # 4 are listed at a scheduled meeting, 7 at a conference call, 7 at neither.
    early = [change for change in changes if change.day < decisions.FIRST]
    at = lambda change, kind: any(m.kind == kind and 0 <= (change.day - m.last).days <= decisions.WINDOW for m in meetings)
    at_meeting = [change for change in early if at(change, "meeting")]
    at_call = [change for change in early if at(change, "conference call") and not at(change, "meeting")]
    assert (len(early), len(at_meeting), len(at_call)) == (18, 4, 7)
    assert sorted(change.day for change in early if change not in at_meeting + at_call) == [
        D(1990, 7, 13), D(1990, 10, 29), D(1991, 3, 8), D(1991, 12, 6), D(1991, 12, 20), D(1992, 4, 9), D(1992, 9, 4),
    ]  # fmt: skip


# The table of the package ----------------------------------------------------


def test_the_table_of_the_package_is_what_the_recorded_pages_give(table):
    assert decisions.load() == table
    packaged = Path(decisions.__file__).with_name("decisions.csv").read_bytes()
    assert packaged == decisions.to_csv(table).encode("utf-8")
    assert packaged.startswith(b"first,last,kind,action,basis_points,level,listed\n1994-02-03,1994-02-04,meeting,raise,25,3.25,1994-02-04\n")
    assert b"\r" not in packaged


def test_the_table_comes_back_from_its_text_as_it_went(table):
    assert decisions.from_csv(decisions.to_csv(table)) == table
    assert "2008-12-15,2008-12-16,meeting,lower,75-100,0-0.25,2008-12-16\n" in decisions.to_csv(table)
    assert "1994-07-05,1994-07-06,meeting,hold,0,4.25,\n" in decisions.to_csv(table)


@pytest.mark.parametrize(
    "text, said",
    [
        ("day,action\n", "the first line must be"),
        ("first,last,kind,action,basis_points,level,listed\n1994-02-03,1994-02-04,meeting,rise,25,3.25,\n", "line 2"),
        ("first,last,kind,action,basis_points,level,listed\n1994-02-03,1994-02-04,picnic,raise,25,3.25,\n", "line 2"),
        ("first,last,kind,action,basis_points,level,listed\n1994-02-03,1994-02-31,meeting,raise,25,3.25,\n", "line 2"),
        ("first,last,kind,action,basis_points,level,listed\n1994-02-03,1994-02-04,meeting,raise,a lot,3.25,\n", "line 2"),
        ("first,last,kind,action,basis_points,level,listed\n1994-02-03,1994-02-04,meeting\n", "line 2"),
    ],
)
def test_a_table_that_is_not_one_is_refused(text, said):
    with pytest.raises(DecisionError, match=said):
        decisions.from_csv(text)


def test_which_pages_are_read():
    asked = []

    def get(address):
        asked.append(address)
        return recorded(address)

    decisions.from_pages(get)
    assert asked[:3] == [decisions.CHANGES_URL, decisions.ARCHIVE_URL, decisions.CALENDAR_URL]
    # One page a year from 1994 to the year before the calendar's first.
    assert asked[3:] == [decisions.history_url(year) for year in range(1994, 2021)]
    assert decisions.history_url(2008) == "https://www.federalreserve.gov/monetarypolicy/fomchistorical2008.htm"


def test_a_vote_or_a_cancelled_meeting_never_takes_a_change():
    meetings = [
        meeting((2030, 1, 29), (2030, 1, 30)),
        meeting((2030, 1, 31), kind="notation vote"),
        meeting((2030, 1, 31), kind="cancelled"),
    ]
    (only,) = decisions.decide(meetings, [Change(D(2030, 1, 31), 25, 25, "2.00")], since=D(2030, 1, 1))
    assert (only.last, only.kind, only.action) == (D(2030, 1, 30), "meeting", "raise")


def test_between_two_gatherings_in_reach_the_later_one_takes_the_change_and_the_earlier_holds():
    # An unscheduled meeting, a meeting the next day, and a change listed the day after that.
    meetings = [
        meeting((2030, 1, 29), (2030, 1, 30)),
        meeting((2030, 3, 2), kind="unscheduled"),
        meeting((2030, 3, 3)),
        meeting((2030, 4, 28), (2030, 4, 29)),
    ]
    changes = [Change(D(2030, 1, 30), 25, 25, "2.00"), Change(D(2030, 3, 4), -50, -50, "1.50")]
    made = decisions.decide(meetings, changes, since=D(2030, 1, 1))
    assert [(one.last, one.action, one.level) for one in made] == [
        (D(2030, 1, 30), "raise", "2.00"),
        (D(2030, 3, 3), "lower", "1.50"),
        (D(2030, 4, 29), "hold", "1.50"),
    ]
