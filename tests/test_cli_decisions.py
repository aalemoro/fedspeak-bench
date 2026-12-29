import json
import shutil
from pathlib import Path

import pytest

from fedspeak_bench import decisions
from fedspeak_bench.cli import main

FIXTURES = Path(__file__).parent / "fixtures"


def run(capsys, *args):
    status = main(["decisions", *args])
    captured = capsys.readouterr()
    return status, captured.out, captured.err


def test_the_table_by_year(capsys):
    status, out, err = run(capsys)
    assert (status, err) == (0, "")
    lines = out.splitlines()
    assert lines[0] == (
        "273 decisions of the FOMC on the target for the federal funds rate, 3-4 February 1994 to 8-9 December 2026"
    )
    assert lines[2].split() == ["year", "decisions", "raise", "hold", "lower", "target", "at", "the", "end", "(%)"]
    assert lines[3].split() == ["1994", "9", "6", "3", "0", "5.50"]
    by_year = {line.split()[0]: line.split()[1:] for line in lines[3:36]}
    assert len(by_year) == 33
    assert by_year["2001"] == ["11", "0", "0", "11", "1.75"]
    assert by_year["2008"] == ["10", "0", "3", "7", "0-0.25"]
    assert by_year["2026"] == ["8", "2", "6", "0", "4.00-4.25"]
    assert lines[36].split() == ["all", "273", "53", "180", "40"]
    # The columns of figures add up to the last line.
    for column in range(4):
        assert sum(int(row[column]) for row in by_year.values()) == int(lines[36].split()[column + 1])
    assert "was changed (9 here)." in lines[38]
    assert lines[39].startswith("Source: Board of Governors of the Federal Reserve System")


def test_one_year_one_decision_a_line(capsys):
    status, out, _ = run(capsys, "--year", "2008")
    assert status == 0
    lines = out.splitlines()
    assert lines[0].endswith("21 January 2008 to 15-16 December 2008") and lines[0].startswith("10 decisions")
    cells = lambda line: [cell.strip() for cell in line.split("  ") if cell.strip()]
    assert cells(lines[2]) == ["days", "kind", "decision", "target after (%)", "listed by the Fed under"]
    assert cells(lines[3]) == ["21 January", "conference call", "lower 75", "3.50", "22 January"]
    assert cells(lines[7]) == ["24-25 June", "meeting", "hold", "2.00", "-"]
    assert cells(lines[12]) == ["15-16 December", "meeting", "lower 75-100", "0-0.25", "16 December"]
    assert "(2 here)" in lines[14]


def test_a_meeting_over_two_months_and_a_year_outside_the_table(capsys):
    _, out, _ = run(capsys, "--year", "2019")
    assert "30 April-1 May " in out
    status, out, err = run(capsys, "--year", "1993")
    assert (status, out) == (1, "")
    assert err == "fedspeak-bench: no decision in 1993 (the table runs from 1994 to 2026)\n"


def test_json_holds_every_decision(capsys):
    status, out, _ = run(capsys, "--json")
    document = json.loads(out)
    assert status == 0 and len(document["decisions"]) == 273
    assert document["decisions"][0] == {
        "first": "1994-02-03", "last": "1994-02-04", "kind": "meeting", "action": "raise",
        "basis_points": 25, "level": "3.25", "listed": "1994-02-04",
    }  # fmt: skip
    by_last = {decision["last"]: decision for decision in document["decisions"]}
    assert by_last["2008-12-16"]["basis_points"] == [75, 100]
    assert by_last["2026-10-28"] == {
        "first": "2026-10-27", "last": "2026-10-28", "kind": "meeting", "action": "hold",
        "basis_points": 0, "level": "3.75-4.00", "listed": None,
    }  # fmt: skip
    assert document["pages"][0] == decisions.CHANGES_URL and "rebuilt" not in document
    _, out, _ = run(capsys, "--json", "--year", "2020")
    assert [decision["kind"] for decision in json.loads(out)["decisions"]][:3] == ["meeting", "unscheduled", "unscheduled"]


def test_rebuilding_from_the_recorded_pages_gives_the_table_of_the_package(capsys):
    status, out, err = run(capsys, "--rebuild", "--offline", "--cache-dir", str(FIXTURES))
    assert (status, err) == (0, "")
    assert out.splitlines()[-1] == "Read again from the Federal Reserve's pages: the same 273 decisions as in the package."
    assert out.splitlines()[0].startswith("273 decisions")


def test_offline_without_the_pages_says_which_page_is_missing(tmp_path, capsys):
    status, out, err = run(capsys, "--rebuild", "--offline", "--cache-dir", str(tmp_path))
    assert (status, out) == (1, "")
    assert "openmarket.htm is not in the cache" in err


def test_pages_that_give_another_table_fail_and_say_what_differs(tmp_path, capsys):
    pages = tmp_path / "www.federalreserve.gov"
    shutil.copytree(FIXTURES / "www.federalreserve.gov", pages)
    changed = pages / "monetarypolicy" / "openmarket.htm"
    text = changed.read_bytes().decode("utf-8-sig")
    # As if the Board's table had listed the rise of December 2026 as 50 basis points.
    start = text.index("December 10")
    edited = text[:start] + text[start:].replace('nowrap="nowrap">25<', 'nowrap="nowrap">50<', 1)
    assert edited != text
    changed.write_bytes(edited.encode("utf-8"))
    status, out, err = run(capsys, "--rebuild", "--offline", "--cache-dir", str(tmp_path))
    assert (status, out) == (1, "")
    assert "the pages give another table than the package's (273 decisions against 273)" in err
    assert "only on the pages:   8-9 December 2026, raise 50, 4.00-4.25" in err
    assert "only in the package: 8-9 December 2026, raise 25, 4.00-4.25" in err
