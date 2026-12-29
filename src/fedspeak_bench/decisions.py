"""What the FOMC decided, meeting by meeting, read from the Federal Reserve's own pages.

The second part of this project asks a model, with a date and no text, what
the Committee decided. The right answers come from the Board's site:

* the table of changes of the target for the federal funds rate, on the page
  "Open Market Operations" (2003 on) and its archive (1990 to 2002): a day,
  an increase or a decrease in basis points, and the new level;
* the meetings themselves: the page of historical materials of each year
  (through 2020 when this was written) and the calendar page (the last six
  years or so).

A meeting at which the table shows no change is a hold. The table lists the
change of a scheduled meeting under the meeting's last day (through 2008) or
the day after it (2015 on), that of the two conference calls of 2008 under
the day after the call, and once two days later: the unscheduled meeting
that the Board's pages date 2 March 2020, whose cut it lists under 4 March.
So a change belongs to the last meeting or call that ended
on that day or up to two days before it; :func:`decide` refuses to guess
when there is none.

The record starts with the meeting of 3-4 February 1994, the first for which
the Board's pages hold a statement. The archive lists 18 changes before it,
from 1990 to 1993: 4 are listed on the last day of a scheduled meeting or up
to two days later, 7 that close to a conference call, and 7 with no meeting
or call in reach. A question "what was decided at the meeting of this day"
has no answer for those.

Nothing here downloads anything: the functions take the text of a page.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from importlib import resources
from typing import Iterable, Sequence

SITE = "https://www.federalreserve.gov/monetarypolicy/"
CHANGES_URL = SITE + "openmarket.htm"
ARCHIVE_URL = SITE + "openmarket_archive.htm"
CALENDAR_URL = SITE + "fomccalendars.htm"

#: The first meeting for which the Board's pages hold a statement.
FIRST = dt.date(1994, 2, 4)
#: A change is listed at most this many days after the meeting that made it.
WINDOW = 2

RAISE, HOLD, LOWER = "raise", "hold", "lower"
ACTIONS = (RAISE, HOLD, LOWER)

MEETING, CALL, UNSCHEDULED, CANCELLED, NOTATION = "meeting", "conference call", "unscheduled", "cancelled", "notation vote"
#: The kinds of gathering at which the target can be changed.
DECIDING = (MEETING, CALL, UNSCHEDULED)

_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december")  # fmt: skip


class DecisionError(Exception):
    """A page does not hold what this module reads from it."""


def history_url(year: int) -> str:
    """The page of historical materials of one year."""
    return f"{SITE}fomchistorical{year}.htm"


@dataclass(frozen=True)
class Change:
    """One line of the Board's table of changes of the target."""

    day: dt.date
    #: Signed basis points: the smallest and the largest move the line allows.
    #: They differ once, on 16 December 2008 ("75-100": from 1.00 to 0-0.25).
    least: int
    most: int
    #: The new level as the table writes it: ``5.25`` or ``4.00-4.25``.
    level: str

    @property
    def action(self) -> str:
        return RAISE if self.least > 0 else LOWER


@dataclass(frozen=True)
class Meeting:
    """A meeting, call or vote as a page lists it."""

    first: dt.date
    last: dt.date
    kind: str
    #: Whether the page links a statement for it.
    statement: bool = False
    #: False for a meeting of the calendar that is still to come.
    held: bool = True


@dataclass(frozen=True)
class Decision:
    """What was decided at one meeting or call."""

    first: dt.date
    last: dt.date
    kind: str
    action: str
    #: Basis points, unsigned: ``(25, 25)``, ``(0, 0)`` for a hold, ``(75, 100)`` once.
    size: tuple[int, int]
    #: The target after the meeting, as the Board's table writes it.
    level: str
    #: The day under which the Board's table lists the change, if there was one.
    listed: dt.date | None = None

    @property
    def basis_points(self) -> str:
        return str(self.size[0]) if self.size[0] == self.size[1] else f"{self.size[0]}-{self.size[1]}"


# Pages ------------------------------------------------------------------


class _Text(HTMLParser):
    """The headings and the table cells of a page, in order, as ``(tag, text)``."""

    _KEPT = frozenset({"h4", "h5", "td"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found: list[tuple[str, str]] = []
        self._open: str | None = None
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self.found.append(("tr", ""))
        elif tag in self._KEPT and self._open is None:
            self._open, self._parts = tag, []

    def handle_endtag(self, tag: str) -> None:
        if tag == self._open:
            self.found.append((tag, " ".join("".join(self._parts).split())))
            self._open = None

    def handle_data(self, data: str) -> None:
        if self._open is not None:
            self._parts.append(data)


def _read(html: str) -> list[tuple[str, str]]:
    parser = _Text()
    parser.feed(html)
    parser.close()
    return parser.found


_DAY = re.compile(r"([A-Za-z]+) (\d{1,2})\*?$")
_NONE = frozenset({"", "...", "0"})


def parse_changes(html: str) -> list[Change]:
    """The lines of the table of changes on "Open Market Operations" or on its archive, latest first.

    Each year has a heading with the year and a table with four cells a line:
    the day, the increase, the decrease, the level. The side that did not
    move holds ``...`` in the older tables and ``0`` in the newer ones.
    """
    changes: list[Change] = []
    year: int | None = None
    row: list[str] | None = None
    rows: list[tuple[int, list[str]]] = []
    for tag, text in _read(html):
        if tag == "h4":
            year = int(text) if re.fullmatch(r"\d{4}", text) else None
            row = None
        elif tag == "tr":
            row = []
            if year is not None:
                rows.append((year, row))
        elif tag == "td" and row is not None:
            row.append(text)
    for year, cells in rows:
        if not cells:
            continue  # the line of column headings
        if len(cells) != 4:
            raise DecisionError(f"a line of the {year} table has {len(cells)} cells, not 4: {cells}")
        day = _DAY.match(cells[0])
        if not day or day.group(1).lower() not in _MONTHS:
            raise DecisionError(f"not a day in the {year} table: {cells[0]!r}")
        up, down = cells[1] not in _NONE, cells[2] not in _NONE
        if up == down:
            raise DecisionError(f"{cells[0]} {year}: expected an increase or a decrease, found {cells[1]!r} and {cells[2]!r}")
        move = re.fullmatch(r"(\d+)(?:-(\d+))?", cells[1] if up else cells[2])
        if not move or not re.fullmatch(r"\d+(?:\.\d+)?(?:-\d+(?:\.\d+)?)?", cells[3]):
            raise DecisionError(f"{cells[0]} {year}: not a change and a level: {cells[1:]}")
        least, most = int(move.group(1)), int(move.group(2) or move.group(1))
        sign = 1 if up else -1
        when = dt.date(year, _MONTHS.index(day.group(1).lower()) + 1, int(day.group(2)))
        changes.append(Change(when, sign * least, sign * most, cells[3]))
    if not changes:
        raise DecisionError("no table of changes of the target on this page")
    return changes


_HEADING = re.compile(r"([A-Za-z]+(?:/[A-Za-z]+)?) (\d{1,2})(?:-(?:([A-Za-z]+) )?(\d{1,2}))?\*?(.*)$")


def _month(name: str) -> int:
    """``March``, ``Mar`` and ``mar`` are 3; an unknown name is an error."""
    short = name.lower()
    for number, month in enumerate(_MONTHS, 1):
        if len(short) >= 3 and month.startswith(short):
            return number
    raise DecisionError(f"not a month: {name!r}")


def _kind(rest: str) -> str:
    rest = rest.lower()
    for mark, kind in (("cancelled", CANCELLED), ("notation vote", NOTATION), ("unscheduled", UNSCHEDULED), ("conference call", CALL)):
        if mark in rest:
            return kind
    return MEETING


def _dated(text: str, year: int) -> tuple[dt.date, dt.date, str]:
    """``June 30-July 1 Meeting``, ``April/May 30-1 Meeting``, ``March 2 (unscheduled) Meeting`` in ``year``."""
    found = _HEADING.match(text)
    if not found:
        raise DecisionError(f"not the days of a meeting: {text!r}")
    months, day, month_within, to, rest = found.groups()
    start, _, end = months.partition("/")
    first = dt.date(year, _month(start), int(day))
    last = dt.date(year, _month(month_within or end or start), int(to)) if to else first
    if last < first:
        raise DecisionError(f"a meeting that ends before it starts: {text!r}")
    return first, last, _kind(rest)


def parse_history(html: str) -> list[Meeting]:
    """The meetings, calls and votes of a page of historical materials, in the page's order.

    Each has a heading such as ``January 29-30 Meeting - 2008`` or
    ``October 7 Conference Call - 2008``, followed by its links.
    """
    meetings = []
    # The links of a meeting stand between its heading and the next one.
    pieces = re.split(r"<h5[^>]*>(.*?)</h5>", html, flags=re.DOTALL | re.IGNORECASE)
    for heading, body in zip(pieces[1::2], pieces[2::2]):
        text = " ".join(re.sub(r"<[^>]+>", "", heading).split())
        named = re.fullmatch(r"(.+) - (\d{4})", text)
        if not named:
            continue
        first, last, kind = _dated(named.group(1), int(named.group(2)))
        meetings.append(Meeting(first, last, kind, _links_statement(body)))
    if not meetings:
        raise DecisionError("no meeting on this page")
    return meetings


_LINK = re.compile(r"<a\s[^>]*>(.*?)</a>", re.DOTALL | re.IGNORECASE)


def _links_statement(body: str) -> bool:
    return any(re.sub(r"<[^>]+>", "", text).strip().lower().startswith("statement") for text in _LINK.findall(body))


_PANEL = re.compile(r"<h4[^>]*>\s*<a[^>]*>\s*(\d{4}) FOMC Meetings\s*</a>\s*</h4>", re.IGNORECASE)
_ROW = re.compile(
    r'fomc-meeting__month[^>]*>(.*?)</div>\s*<div class="fomc-meeting__date[^>]*>(.*?)</div>(.*?)'
    r'(?=<div class="[^"]*\brow fomc-meeting\b|\Z)',
    re.DOTALL,
)
_POLICY_STATEMENT = re.compile(r"<strong>\s*Statement:\s*</strong>", re.IGNORECASE)


def parse_calendar(html: str) -> list[Meeting]:
    """The meetings of the calendar page, in the page's order, the ones still to come included.

    A year is a panel headed ``2026 FOMC Meetings``; a meeting is a line with
    a month (``January``, ``Apr/May``) and its days (``27-28``, ``17-18*``,
    ``22 (notation vote)``). A meeting that has been held shows its statement
    under the word "Statement:"; one still to come does not.
    """
    meetings = []
    panels = list(_PANEL.finditer(html))
    for panel, following in zip(panels, panels[1:] + [None]):
        year = int(panel.group(1))
        part = html[panel.end() : following.start() if following else len(html)]
        for month, days, rest in _ROW.findall(part):
            month = " ".join(re.sub(r"<[^>]+>", "", month).split())
            days = " ".join(re.sub(r"<[^>]+>", "", days).split())
            first, last, kind = _dated(f"{month} {days}", year)
            stated = bool(_POLICY_STATEMENT.search(rest))
            meetings.append(Meeting(first, last, kind, stated, held=stated or kind != MEETING))
    if not meetings:
        raise DecisionError("no meeting on this page")
    return meetings


def calendar_years(html: str) -> list[int]:
    """The years the calendar page has a panel for."""
    return sorted(int(panel.group(1)) for panel in _PANEL.finditer(html))


# From pages to decisions -----------------------------------------------


def decide(
    meetings: Iterable[Meeting], changes: Iterable[Change], since: dt.date = FIRST
) -> list[Decision]:
    """What was decided at each meeting that ended on ``since`` or later, earliest first.

    A scheduled meeting is a decision whether or not the target moved. A
    conference call or an unscheduled meeting is one only when the table of
    changes lists a change for it. Cancelled meetings and notation votes are
    left out, and so is a meeting of the calendar that has not been held.

    Raises :class:`DecisionError` when a change on or after ``since`` has no
    meeting to belong to, or when two changes claim the same meeting.
    """
    held = sorted(
        {meeting for meeting in meetings if meeting.held and meeting.kind in DECIDING},
        key=lambda meeting: (meeting.last, meeting.first),
    )
    listed = sorted(set(changes), key=lambda change: change.day)
    made: dict[Meeting, Change] = {}
    for change in listed:
        near = [meeting for meeting in held if 0 <= (change.day - meeting.last).days <= WINDOW]
        if not near:
            if change.day >= since:
                raise DecisionError(f"the change listed on {change.day} has no meeting or call in the {WINDOW} days before it")
            continue
        meeting = near[-1]
        if meeting in made:
            raise DecisionError(f"two changes, {made[meeting].day} and {change.day}, for the meeting that ended on {meeting.last}")
        made[meeting] = change

    decisions = []
    for meeting in held:
        if meeting.last < since:
            continue
        change = made.get(meeting)
        if change is None and meeting.kind != MEETING:
            continue
        if change is not None:
            decisions.append(
                Decision(meeting.first, meeting.last, meeting.kind, change.action, (abs(change.least), abs(change.most)), change.level, change.day)
            )
            continue
        # A hold: the target stays where the last change before this meeting put it.
        # (A change listed after this meeting cannot belong to an earlier one:
        # this meeting would be the last in reach of it.)
        before = [earlier for earlier in listed if earlier.day <= meeting.last]
        if not before:
            raise DecisionError(f"no level of the target is known for the meeting that ended on {meeting.last}")
        decisions.append(Decision(meeting.first, meeting.last, meeting.kind, HOLD, (0, 0), before[-1].level))
    return decisions


def from_pages(get) -> list[Decision]:
    """The decisions since :data:`FIRST`, from the pages that ``get(address)`` returns the text of.

    Read: the table of changes and its archive, the calendar, and the page of
    historical materials of every year from 1994 to the year before the
    calendar's first.
    """
    changes = parse_changes(get(CHANGES_URL)) + parse_changes(get(ARCHIVE_URL))
    calendar = get(CALENDAR_URL)
    meetings = parse_calendar(calendar)
    for year in range(FIRST.year, min(calendar_years(calendar))):
        meetings += parse_history(get(history_url(year)))
    return decide(meetings, changes)


# The table that ships with the package ----------------------------------

COLUMNS = ("first", "last", "kind", "action", "basis_points", "level", "listed")


def to_csv(decisions: Sequence[Decision]) -> str:
    """The decisions as the text of the package's ``decisions.csv``."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    for decision in decisions:
        writer.writerow(
            [
                decision.first.isoformat(),
                decision.last.isoformat(),
                decision.kind,
                decision.action,
                decision.basis_points,
                decision.level,
                decision.listed.isoformat() if decision.listed else "",
            ]
        )
    return out.getvalue()


def from_csv(text: str) -> list[Decision]:
    rows = list(csv.reader(io.StringIO(text)))
    if not rows or tuple(rows[0]) != COLUMNS:
        raise DecisionError("not a table of decisions: the first line must be " + ",".join(COLUMNS))
    decisions = []
    for number, row in enumerate(rows[1:], 2):
        try:
            first, last, kind, action, points, level, listed = row
            low, _, high = points.partition("-")
            if action not in ACTIONS or kind not in DECIDING:
                raise ValueError(f"{kind}, {action}")
            decisions.append(
                Decision(
                    dt.date.fromisoformat(first),
                    dt.date.fromisoformat(last),
                    kind,
                    action,
                    (int(low), int(high or low)),
                    level,
                    dt.date.fromisoformat(listed) if listed else None,
                )
            )
        except ValueError as error:
            raise DecisionError(f"line {number} of the table of decisions: {error}") from None
    return decisions


def load() -> list[Decision]:
    """The decisions that ship with the package, earliest first."""
    return from_csv(resources.files(__package__).joinpath("decisions.csv").read_text(encoding="utf-8"))
