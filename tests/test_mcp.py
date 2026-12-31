"""The read-only operations for an agent: the functions, and the server that offers them over stdio."""

import asyncio
import json
import sys

import pytest

from fedspeak_bench import mcp_server
from fedspeak_bench.cli import main


def printed(capsys, *arguments):
    assert main(list(arguments)) == 0
    return json.loads(capsys.readouterr().out)


# The functions: they need no SDK ----------------------------------------


def test_the_scores_by_wording_are_the_command_s(capsys):
    expected = printed(capsys, "leaderboard", "--by-wording", "--json")
    given = mcp_server.leaderboard()
    assert given["tables"] == expected["tables"] and given["statistic"] == "weighted F1"
    assert "not investment advice" in given["note"]


def test_every_line_keeps_its_figures_and_loses_what_only_reproduces_it(capsys):
    expected = printed(capsys, "leaderboard", "--json")["tables"][0]["rows"]
    rows = mcp_server.leaderboard(by_wording=False)["tables"][0]["rows"]
    assert len(rows) == len(expected) == 34
    for row, full in zip(rows, expected):
        assert row["rank"] == full["rank"] and row["classifier"]["name"] == full["classifier"]["name"]
        assert "digest" not in row["classifier"] and "file" not in row
        assert row["classifier"].get("wording") == (full["classifier"].get("prompt") or {}).get("name")
        for key in ("accuracy", "accuracy_interval", "weighted_f1", "weighted_f1_interval", "macro_f1", "unreadable", "n"):
            assert row["score"][key] == full["score"][key]
        assert row["score"]["answered"] == {label: full["score"]["by_label"][label]["answered"] for label in ("dovish", "hawkish", "neutral")}
        if "against_word_list" in full:
            assert row["against_word_list"] == {key: full["against_word_list"][key] for key in ("difference", "interval", "separates")}
        else:
            assert "against_word_list" not in row


def test_the_answers_about_decisions_are_the_command_s(capsys):
    expected = printed(capsys, "recalled", "--json")["tables"][0]
    for by_year in (False, True):
        table = mcp_server.recalled(by_year=by_year)["tables"][0]
        assert table["decisions"] == expected["decisions"] and len(table["rows"]) == len(expected["rows"]) == 18
        for row, full in zip(table["rows"], expected["rows"]):
            score = dict(full["score"])
            if not by_year:
                score.pop("by_year")
            assert row["rank"] == full["rank"] and row["answers"] == full["answers"] and row["score"] == score
            if "classifier" in full:
                assert row["classifier"]["name"] == full["classifier"]["name"]
                assert row["classifier"]["question"] == full["classifier"]["prompt"]["name"]
                assert row["cutoff"] == full["cutoff"]
            else:
                assert "classifier" not in row


def test_a_year_of_decisions_and_the_count_of_every_year(capsys):
    year = mcp_server.decisions(2008)
    assert year["decisions"] == printed(capsys, "decisions", "--year", "2008", "--json")["decisions"]
    assert len(year["decisions"]) == 10 and year["year"] == 2008

    every = mcp_server.decisions()
    assert (every["decisions"], every["raise"], every["hold"], every["lower"]) == (273, 53, 180, 40)
    assert (every["first"], every["last"]) == ("1994-02-03", "2026-12-09")
    assert [one["year"] for one in every["years"]] == list(range(1994, 2027))
    assert sum(one["decisions"] for one in every["years"]) == 273
    assert next(one for one in every["years"] if one["year"] == 2008) == {
        "year": 2008, "decisions": 10, "raise": 0, "hold": 3, "lower": 7, "target_at_the_end": "0-0.25",
    }  # fmt: skip

    with pytest.raises(ValueError, match="no decision in 1900: the table runs from 1994 to 2026"):
        mcp_server.decisions(1900)


def test_one_sentence_through_the_word_list():
    hawkish = mcp_server.classify("Inflation remains elevated and the Committee expects further increases in the target range.")
    assert hawkish["label"] == "hawkish"
    assert {"direction": "hawkish", "phrase": "inflation ... elevated"} in hawkish["phrases"]
    assert set(hawkish["word_list"]) == {"cbdiff", "lexicon_sha256"}

    nothing = mcp_server.classify("  The Committee met\n on Tuesday. ")
    assert nothing["label"] == "neutral" and nothing["phrases"] == []
    assert "neutral also means that no phrase was found" in nothing["note"]

    with pytest.raises(ValueError, match="an empty sentence"):
        mcp_server.classify("  \n ")


def test_without_the_sdk_the_command_says_what_to_install(monkeypatch, capsys):
    def missing():
        raise ImportError("No module named 'mcp'")

    monkeypatch.setattr(mcp_server, "build", missing)
    assert main(["mcp"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert 'pip install "fedspeak-bench[mcp] @ git+https://github.com/aalemoro/fedspeak-bench.git"' in captured.err
    assert "Python 3.11 or later" in captured.err


# The server, started as a client would start it --------------------------


def talk(conversation):
    """Start `python -m fedspeak_bench mcp` and hand a connected client to ``conversation``."""
    pytest.importorskip("mcp", reason='the server needs the extra: pip install -e ".[mcp]"')
    from mcp import Client, StdioServerParameters

    async def run():
        server = StdioServerParameters(command=sys.executable, args=["-m", "fedspeak_bench", "mcp"])
        async with Client(server) as client:
            return await conversation(client)

    return asyncio.run(run())


def test_the_server_offers_four_tools_that_only_read():
    async def conversation(client):
        return client.server_info, client.instructions, (await client.list_tools()).tools

    info, instructions, tools = talk(conversation)
    assert info.name == "fedspeak-bench" and info.version
    assert "not investment advice" in instructions
    assert [tool.name for tool in tools] == ["leaderboard", "recalled", "decisions", "classify"]
    for tool in tools:
        hints = tool.annotations
        assert (hints.read_only_hint, hints.destructive_hint, hints.open_world_hint) == (True, False, False), tool.name
        assert tool.description and tool.output_schema, tool.name
    arguments = {tool.name: sorted(tool.input_schema["properties"]) for tool in tools}
    assert arguments == {"leaderboard": ["by_wording"], "recalled": ["by_year"], "decisions": ["year"], "classify": ["sentence"]}
    assert next(tool for tool in tools if tool.name == "classify").input_schema["required"] == ["sentence"]


def test_what_the_server_answers_is_what_the_functions_return():
    sentence = "The Committee decided to lower the target range."

    async def conversation(client):
        return [
            await client.call_tool("leaderboard", {}),
            await client.call_tool("leaderboard", {"by_wording": False}),
            await client.call_tool("recalled", {}),
            await client.call_tool("decisions", {"year": 2022}),
            await client.call_tool("decisions", {}),
            await client.call_tool("classify", {"sentence": sentence}),
        ]

    answers = talk(conversation)
    expected = [
        mcp_server.leaderboard(),
        mcp_server.leaderboard(by_wording=False),
        mcp_server.recalled(),
        mcp_server.decisions(2022),
        mcp_server.decisions(),
        mcp_server.classify(sentence),
    ]
    for answer, wanted in zip(answers, expected):
        assert answer.is_error is False
        assert answer.structured_content == wanted
        # The same document as text, for a client that reads only that.
        assert json.loads(answer.content[0].text) == wanted
    assert answers[5].structured_content["label"] == "dovish"


def test_a_refusal_reaches_the_client_in_words():
    async def conversation(client):
        return [
            await client.call_tool("decisions", {"year": 1900}),
            await client.call_tool("classify", {"sentence": "   "}),
            await client.call_tool("decisions", {"year": "soon"}),
        ]

    outside, empty, wrong = talk(conversation)
    assert outside.is_error and "no decision in 1900: the table runs from 1994 to 2026" in outside.content[0].text
    assert empty.is_error and "an empty sentence" in empty.content[0].text
    assert wrong.is_error and "year" in wrong.content[0].text


def test_the_snippets_of_the_readme_start_the_command_that_exists():
    import re
    from pathlib import Path

    from fedspeak_bench.cli import _parser

    readme = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")
    section = readme.split("\n## Use it from an AI agent\n")[1].split("\n## ")[0]
    assert _parser().parse_args(["mcp"]).command == "mcp"

    (config,) = re.findall(r"```json\n(.*?)\n```", section, re.DOTALL)
    server = json.loads(config)["mcpServers"]["fedspeak-bench"]
    assert [server["command"], *server["args"]] == ["fedspeak-bench", "mcp"]

    (table,) = re.findall(r"```toml\n(.*?)\n```", section, re.DOTALL)
    if sys.version_info >= (3, 11):
        import tomllib

        server = tomllib.loads(table)["mcp_servers"]["fedspeak-bench"]
        assert [server["command"], *server["args"]] == ["fedspeak-bench", "mcp"]

    for line in ("claude mcp add --transport stdio fedspeak-bench -- fedspeak-bench mcp", "codex mcp add fedspeak-bench -- fedspeak-bench mcp"):
        assert f"$ {line}\n" in section
    # The tools the section lists are the tools the server has.
    assert re.findall(r"^\| `(\w+)` \|", section, re.MULTILINE) == [tool.__name__ for tool in mcp_server.TOOLS]
