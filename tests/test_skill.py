"""The Agent Skill in ``skills/fedspeak-bench``: the format of the open specification, and commands that exist."""

import re
import shlex
from pathlib import Path

import pytest

from fedspeak_bench.cli import _parser, main

SKILL = Path(__file__).resolve().parent.parent / "skills" / "fedspeak-bench"
TEXT = (SKILL / "SKILL.md").read_text(encoding="utf-8")


def frontmatter():
    assert TEXT.startswith("---\n")
    head, _, body = TEXT[4:].partition("\n---\n")
    fields: dict[str, object] = {}
    inside = None
    for line in head.splitlines():
        if line.startswith("  ") and inside:
            key, _, value = line.strip().partition(": ")
            fields[inside][key] = value.strip('"')
            continue
        key, _, value = line.partition(":")
        inside = key if not value.strip() else None
        fields[key] = {} if inside else value.strip()
    return fields, body


def test_the_frontmatter_follows_the_specification():
    # agentskills.io/specification, read on 31 December 2026.
    fields, body = frontmatter()
    name = fields["name"]
    assert 1 <= len(name) <= 64 and re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name)
    assert name == SKILL.name  # must match the parent directory
    assert 1 <= len(fields["description"]) <= 1024
    assert "Use when" in fields["description"]  # what it does, and when to use it
    assert 1 <= len(fields["compatibility"]) <= 500
    assert set(fields) <= {"name", "description", "license", "compatibility", "metadata", "allowed-tools"}
    assert all(isinstance(value, str) for value in fields["metadata"].values())
    assert len(TEXT.splitlines()) < 500 and body.strip().startswith("# fedspeak-bench")


def commands():
    """Every `fedspeak-bench ...` the skill shows, in a code span or a code block, up to a pipe."""
    found = []
    for line in re.findall(r"`(fedspeak-bench [^`]+)`", TEXT) + re.findall(r"^(fedspeak-bench .+)$", TEXT, re.MULTILINE):
        found.append(line.split(" | ")[0].strip())
    return sorted(set(found))


def test_the_skill_shows_commands():
    assert len(commands()) >= 12
    assert "fedspeak-bench recalled --json" in commands() and "fedspeak-bench mcp" in commands()


@pytest.mark.parametrize("command", commands())
def test_a_command_of_the_skill_is_one_the_tool_has(command, capsys, tmp_path, monkeypatch):
    arguments = shlex.split(command)[1:]
    if arguments == ["--version"]:
        with pytest.raises(SystemExit) as stopped:
            main(arguments)
        assert stopped.value.code == 0
        return
    parsed = _parser().parse_args(arguments)  # an option the tool does not have stops here
    needs_more = parsed.command in {"read", "recall", "mcp"} or getattr(parsed, "file", None) is not None
    if needs_more:
        return  # a model, a client or the user's own file: parsed, not run
    monkeypatch.chdir(tmp_path)
    assert main(arguments) == 0
    assert capsys.readouterr().out


def test_the_figures_the_skill_quotes_are_the_package_s(capsys):
    import json

    assert main(["recalled", "--json"]) == 0
    table = json.loads(capsys.readouterr().out)["tables"][0]
    assert table["decisions"]["n"] == 273 and "record of 273 decisions since February 1994" in TEXT
    holds = next(row for row in table["rows"] if row["answers"] == 'always "hold"')
    assert holds["score"]["decision"]["right"] == 180 and "gets 180 of 273 right" in TEXT
    assert main(["leaderboard", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["tables"][0]
    assert rows["sentences"]["n"] == 496 and "496 sentences" in TEXT
