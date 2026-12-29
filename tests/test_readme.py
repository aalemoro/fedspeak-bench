"""The outputs shown in the README are what the commands print.

A block is checked when the line before it says so:

    <!-- checked: offline -->   needs no network; checked by every test run
    <!-- checked: live -->      downloads the dataset; checked when
                                FEDSPEAK_BENCH_LIVE=1 (the Live data workflow)
"""

import os
import re
import shlex
from pathlib import Path

import pytest

from fedspeak_bench.cli import main

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")
BLOCK = re.compile(r"<!-- checked: (offline|live) -->\n```console\n(.*?)\n```", re.DOTALL)
LIVE = os.environ.get("FEDSPEAK_BENCH_LIVE") == "1"


def blocks():
    found = []
    for kind, body in BLOCK.findall(README):
        command, _, expected = body.partition("\n")
        assert command.startswith("$ fedspeak-bench "), command
        found.append(pytest.param(kind, command[2:], expected, id=command[2:]))
    return found


def test_the_readme_has_checked_blocks_of_both_kinds():
    kinds = [kind for kind, _ in BLOCK.findall(README)]
    assert kinds.count("offline") >= 2
    assert kinds.count("live") >= 2


def test_every_shown_output_is_checked():
    # A console block that shows output (more than commands) carries the marker.
    for match in re.finditer(r"(?:(<!-- checked: \w+ -->)\n)?```console\n(.*?)\n```", README, re.DOTALL):
        marker, body = match.groups()
        has_output = any(not line.startswith("$ ") for line in body.splitlines())
        assert marker or not has_output, f"unchecked output after: {body.splitlines()[0]}"


@pytest.mark.parametrize("kind, command, expected", blocks())
def test_block(kind, command, expected, capsys, monkeypatch):
    if kind == "live" and not LIVE:
        pytest.skip("needs the dataset: set FEDSPEAK_BENCH_LIVE=1")
    monkeypatch.chdir(ROOT)
    assert main(shlex.split(command)[1:]) == 0
    assert capsys.readouterr().out.rstrip("\n") == expected.rstrip("\n")


def test_the_readme_ends_as_agreed_and_names_its_parts():
    assert README.rstrip().endswith("Built with AI assistance.")
    for heading in (
        "## Try it", "## Status", "## Install", "## Quick start", "## Commands", "## How it works",
        "## Limitations", "## Data sources and licences", "## References", "## Development", "## Licence",
    ):  # fmt: skip
        assert f"\n{heading}\n" in README, heading
    assert (ROOT / "docs" / "logo.svg").is_file()
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License\n\nCopyright (c) 2026 Alessandro Gaudio")


def test_every_option_of_the_command_is_in_the_readme():
    from fedspeak_bench.cli import _parser

    commands = _parser()._subparsers._group_actions[0].choices
    for name, parser in commands.items():
        assert f"`fedspeak-bench {name}`" in README
        for action in parser._actions:
            for option in action.option_strings:
                if option.startswith("--") and option != "--help":
                    assert f"`{option}" in README, f"{name} {option}"


def _anchor(heading):
    """The anchor GitHub gives a heading: lower case, punctuation dropped, spaces as hyphens."""
    text = re.sub(r"`", "", heading).strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def test_links_inside_the_page_and_into_the_repository_lead_somewhere():
    anchors = {_anchor(heading) for heading in re.findall(r"^#{1,6} (.+)$", README, re.MULTILINE)}
    targets = re.findall(r"\]\(([^)\s]+)\)", README) + re.findall(r'(?:src|href)="([^"]+)"', README)
    inside = [target[1:] for target in targets if target.startswith("#")]
    assert len(inside) >= 5
    for anchor in inside:
        assert anchor in anchors, f"no heading for #{anchor}"
    local = [target for target in targets if not target.startswith(("#", "http://", "https://"))]
    assert len(local) >= 5
    for target in local:
        assert (ROOT / target.split("#")[0]).exists(), f"no such file: {target}"
