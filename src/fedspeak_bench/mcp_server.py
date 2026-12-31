"""The read-only operations for an AI agent: ``fedspeak-bench mcp``.

A Model Context Protocol server over stdio, built with the official Python
SDK (the extra ``fedspeak-bench[mcp]``; the SDK needs Python 3.11 or later).
It offers four tools, each marked read-only:

``leaderboard``
    The reading scores: weighted F1 of each classifier in each wording, or
    every recorded line with its intervals.
``recalled``
    What the recorded models answered about the FOMC's decisions.
``decisions``
    The FOMC's decisions themselves: a year meeting by meeting, or the
    count of raises, holds and cuts of every year.
``classify``
    The label the word-list baseline gives one sentence, with the phrases
    it counted.

The first three return what the commands of the same names print with
``--json``, with the bulkiest parts left out so that an answer stays a few
thousand tokens. Nothing is downloaded, no model is asked and nothing is
written: the results and the table of decisions ship with the package.

The tools are plain functions of this module, so they can be called and
tested without the SDK; :func:`build` wraps them in a server.
"""

from __future__ import annotations

import argparse
import functools
import json
from typing import Any

from . import __version__, cli
from . import decisions as record
from .baselines import WordList, word_list_identity
from .labels import LABELS

INSTRUCTIONS = (
    "fedspeak-bench is a small benchmark of what language models make of central-bank language. "
    "Reading: sentences of the Federal Reserve labelled hawkish, dovish or neutral by people "
    "(Shah, Paturi and Chava 2023), scored by weighted F1 beside two baselines that need no model. "
    "Remembering: what a model answers when asked what the FOMC decided at a meeting, given the day and no text. "
    "These tools read recorded results; they run no model and download nothing. "
    "The models recorded are small open ones run on a CPU, so the figures say nothing about large or hosted models. "
    "Research and education only; not investment advice."
)

_NOTE = "Research and education only; not investment advice."


def _document(text: str) -> dict[str, Any]:
    return json.loads(text)


def _slim(classifier: dict[str, Any]) -> dict[str, Any]:
    """A classifier without what only matters for reproducing it (digest, format, the server, the options)."""
    kept = {key: classifier[key] for key in ("kind", "name", "parameter_size", "quantization", "cbdiff", "label") if key in classifier}
    if classifier.get("prompt"):
        kept["wording"] = classifier["prompt"]["name"]
    return kept


def leaderboard(by_wording: bool = True) -> dict[str, Any]:
    """Reading scores on the labelled sentences of the Federal Reserve (weighted F1).

    With by_wording true (the default): one line a classifier, its score in each prompt wording it was asked in,
    the mean and the range; best mean first. With by_wording false: every recorded line (a model in one wording,
    or a baseline) with accuracy, weighted F1, their 95% intervals, the paired difference from the word-list
    baseline with its interval and whether that interval excludes zero, and how often each label was answered.
    """
    asked = argparse.Namespace(results=None, recompute=False, json=True, cache_dir=None, offline=True, refresh=False)
    document = _document(cli._leaderboard(argparse.Namespace(**vars(asked), by_wording=by_wording)))
    document.pop("results", None)
    if not by_wording:
        for table in document["tables"]:
            for row in table["rows"]:
                row.pop("file", None)
                row["classifier"] = _slim(row["classifier"])
                by_label = row["score"].pop("by_label", None) or {}
                if all(label in by_label for label in LABELS):
                    row["score"]["answered"] = {label: by_label[label]["answered"] for label in LABELS}
                if "against_word_list" in row:
                    against = row["against_word_list"]
                    row["against_word_list"] = {key: against[key] for key in ("difference", "interval", "separates")}
    document["note"] = _NOTE
    return document


def recalled(by_year: bool = False) -> dict[str, Any]:
    """What the recorded models answered when asked what the FOMC decided at each meeting, given the day and no text.

    One line for each model in each question, and for two answers that need no model (always "hold", and the
    decision of the meeting before): decisions answered right with a 95% interval, right with the size in basis
    points, the balanced share over raises, holds and cuts, what was answered, unreadable replies, and the counts
    before and after the training cut-off the model's publisher states. Most decisions right first.
    With by_year true, each line also has its right answers year by year.
    """
    document = _document(cli._recalled(argparse.Namespace(results=None, by_year=False, json=True)))
    document.pop("results", None)
    for table in document["tables"]:
        for row in table["rows"]:
            row.pop("file", None)
            if "classifier" in row:
                row["classifier"] = _slim(row["classifier"])
                row["classifier"]["question"] = row["classifier"].pop("wording", None)
            if not by_year:
                row["score"].pop("by_year", None)
    document["note"] = _NOTE
    return document


def decisions(year: int | None = None) -> dict[str, Any]:
    """The FOMC's decisions on the target for the federal funds rate, from the Federal Reserve's own pages.

    With a year: every decision of that year (the days of the meeting, its kind, raise, hold or lower, the basis
    points, the target afterwards). Without: the count of raises, holds and cuts of each year since 1994 and the
    target at the end of the year. A decision is every scheduled meeting, and every conference call or
    unscheduled meeting at which the target was changed.
    """
    table = record.load()
    if year is not None:
        chosen = [decision for decision in table if decision.last.year == year]
        if not chosen:
            years = sorted({decision.last.year for decision in table})
            raise ValueError(f"no decision in {year}: the table runs from {years[0]} to {years[-1]}")
        return {
            "source": "Board of Governors of the Federal Reserve System",
            "year": year,
            "decisions": [cli._decision_json(decision) for decision in chosen],
        }
    years = []
    for one in sorted({decision.last.year for decision in table}):
        members = [decision for decision in table if decision.last.year == one]
        years.append(
            {
                "year": one,
                "decisions": len(members),
                **{action: sum(decision.action == action for decision in members) for action in record.ACTIONS},
                "target_at_the_end": members[-1].level,
            }
        )
    return {
        "source": "Board of Governors of the Federal Reserve System",
        "first": table[0].first.isoformat(),
        "last": table[-1].last.isoformat(),
        "decisions": len(table),
        **{action: sum(decision.action == action for decision in table) for action in record.ACTIONS},
        "years": years,
    }


def classify(sentence: str) -> dict[str, Any]:
    """The label the word-list baseline gives one sentence of central-bank language: hawkish, dovish or neutral.

    The baseline is cbdiff's list of phrases (a term such as "inflation" with a modifier such as "elevated"); it
    answers with the side that has more phrases and neutral when they are level, which includes finding none.
    It is a baseline, not a judgment: on the benchmark's test sentences its weighted F1 is about 0.61, it finds
    no phrase in most sentences, and it does not understand negation.
    """
    text = " ".join(sentence.split())
    if not text:
        raise ValueError("an empty sentence")
    words = WordList()
    phrases = words.phrases(text)
    return {
        "label": words.classify(text),
        "phrases": [{"direction": direction, "phrase": phrase} for direction, phrase in phrases],
        "word_list": word_list_identity(),
        "note": "A word-list baseline: neutral also means that no phrase was found. " + _NOTE,
    }


#: The tools, in the order a client lists them.
TOOLS = (leaderboard, recalled, decisions, classify)


def build():
    """The server. Needs the SDK: ``pip install "fedspeak-bench[mcp]"``."""
    from mcp.server import MCPServer
    from mcp.types import ToolAnnotations

    server = MCPServer("fedspeak-bench", instructions=INSTRUCTIONS, version=__version__)
    # Every tool reads what ships with the package and reaches nothing outside this machine.
    reads = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)
    for function in TOOLS:
        server.tool(annotations=reads)(_anticipating(function))
    return server


def _anticipating(function):
    """``function`` as a tool: what it refuses (a year outside the table, an empty sentence) reaches the client in words."""
    from mcp.server.mcpserver.exceptions import ToolError

    @functools.wraps(function)
    def tool(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return function(*args, **kwargs)
        except ValueError as error:
            raise ToolError(str(error)) from None

    return tool


def main() -> None:
    """Serve over stdio until the client closes the stream."""
    build().run()


if __name__ == "__main__":
    main()
