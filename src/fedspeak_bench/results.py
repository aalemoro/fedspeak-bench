"""Results as small files.

One file holds what one classifier answered on one set of sentences: which
model it was (name, digest, quantisation), how it was asked (the wording's
name and SHA-256, temperature, seed, limit of tokens), its answers, and the
score of those answers. The answers are one character per sentence, in the
order of the dataset's file: ``d`` dovish, ``h`` hawkish, ``n`` neutral,
``?`` a reply that could not be read as a label. They are the classifier's
answers and nothing of the dataset: no sentence, no human label. Whoever
downloads the dataset can score them again; ``fedspeak-bench leaderboard
--recompute`` does.

The files are JSON, written by ``fedspeak-bench read --save DIR`` and
``fedspeak-bench baselines --save DIR``. The ones in this package's
``results`` folder are what ``fedspeak-bench leaderboard`` shows.
"""

from __future__ import annotations

import json
import os
import re
from importlib import resources
from pathlib import Path
from typing import Iterable, Sequence

from .labels import DOVISH, HAWKISH, NEUTRAL

SCHEMA = 1
TASK = "reading"
#: The second part: what a model answered about the FOMC's decisions. Such a
#: file has ``decisions`` where a reading file has ``sentences``, one
#: character a decision (``r`` raise, ``h`` hold, ``l`` lower, ``?``
#: unreadable) and, beside them, the size each reply gave in basis points.
REMEMBERING = "remembering"
TASKS = (TASK, REMEMBERING)
#: Where the package keeps the files of each task, under ``results``.
_FOLDERS = {TASK: (), REMEMBERING: ("recall",)}
UNREADABLE = "?"
CODES: dict[str | None, str] = {DOVISH: "d", HAWKISH: "h", NEUTRAL: "n", None: UNREADABLE}
_LABELS = {code: label for label, code in CODES.items()}


class ResultError(Exception):
    """A results file is not what this module writes."""


def encode(answers: Iterable[str | None]) -> str:
    """Answers as one character each."""
    try:
        return "".join(CODES[answer] for answer in answers)
    except KeyError as error:
        raise ValueError(f"not a label: {error.args[0]!r}") from None


def decode(text: str) -> list[str | None]:
    """The answers a string of characters stands for."""
    try:
        return [_LABELS[code] for code in text]
    except KeyError as error:
        raise ValueError(f"not an answer: {error.args[0]!r} (expected d, h, n or ?)") from None


def file_name(document: dict[str, object]) -> str:
    """``qwen2.5-0.5b__paper__test.json``: classifier, wording if any, sentences.

    For the second part, ``qwen2.5-0.5b__plain__decisions.json``.
    """
    classifier = document["classifier"]
    parts = [_slug(str(classifier["name"]))]
    prompt = classifier.get("prompt")
    if prompt:
        parts.append(_slug(str(prompt["name"])))
    if document.get("task") == REMEMBERING:
        asked = document["decisions"]
        which = "decisions" + (f"-first-{asked['n']}" if asked.get("of") and asked["of"] != asked["n"] else "")
        return "__".join([*parts, which]) + ".json"
    sentences = document["sentences"]
    which = _slug(str(sentences.get("split") or sentences.get("file") or "sentences"))
    if sentences.get("of") and sentences["of"] != sentences["n"]:
        which += f"-first-{sentences['n']}"
    parts.append(which)
    return "__".join(parts) + ".json"


def classifier_name(classifier: dict[str, object]) -> str:
    """A classifier as the tables name it: a model by its name, a baseline with what tells it apart."""
    name = str(classifier["name"])
    if classifier["kind"] == "baseline":
        if classifier.get("cbdiff"):
            return f"{name} (cbdiff {classifier['cbdiff']})"
        if classifier.get("label"):
            return f"{name} ({classifier['label']})"
    return name


def write(directory: str | os.PathLike[str], document: dict[str, object]) -> Path:
    """Write ``document`` into ``directory`` under its own name; return the path."""
    check(document)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / file_name(document)
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    return path


def read(path: str | os.PathLike[str]) -> dict[str, object]:
    path = Path(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ResultError(f"could not read {path}: {error.strerror or error}") from error
    except ValueError as error:
        raise ResultError(f"{path} is not JSON: {error}") from error
    try:
        check(document)
    except ResultError as error:
        raise ResultError(f"{path}: {error}") from None
    return document


def load_all(directory: str | os.PathLike[str] | None = None, task: str | None = TASK) -> list[dict[str, object]]:
    """Every results file of ``directory`` for ``task``, by file name; by default the ones in the package.

    With ``task=None``, the files of a folder whatever their task.
    """
    if directory is None:
        folder = resources.files(__package__).joinpath("results", *_FOLDERS[task or TASK])
        names = sorted(entry.name for entry in folder.iterdir() if entry.name.endswith(".json")) if folder.is_dir() else []
        documents = []
        for name in names:
            try:
                document = json.loads(folder.joinpath(name).read_text(encoding="utf-8"))
                check(document)
            except (ValueError, ResultError) as error:
                raise ResultError(f"{name}: {error}") from None
            if task is None or document["task"] == task:
                documents.append(document)
        return documents
    directory = Path(directory)
    if not directory.is_dir():
        raise ResultError(f"no such folder: {directory}")
    return [
        document
        for document in (read(path) for path in sorted(directory.glob("*.json")))
        if task is None or document["task"] == task
    ]


def check(document: object) -> None:
    """Raise ``ResultError`` unless ``document`` has the parts every reader relies on."""
    if not isinstance(document, dict):
        raise ResultError("not a results file: the JSON is not an object")
    if document.get("schema") != SCHEMA:
        raise ResultError(f"schema {document.get('schema')!r}, and this version reads schema {SCHEMA}")
    if document.get("task") not in TASKS:
        raise ResultError(f"task {document.get('task')!r}, expected one of: {', '.join(TASKS)}")
    if document["task"] == REMEMBERING:
        _check_remembering(document)
        return
    for part in ("classifier", "sentences", "score"):
        if not isinstance(document.get(part), dict):
            raise ResultError(f"no '{part}'")
    classifier, sentences, score = document["classifier"], document["sentences"], document["score"]
    if classifier.get("kind") not in ("model", "baseline") or not classifier.get("name"):
        raise ResultError("the classifier needs a kind (model or baseline) and a name")
    answers = document.get("answers")
    if not isinstance(answers, str):
        raise ResultError("no 'answers'")
    try:
        decode(answers)
    except ValueError as error:
        raise ResultError(str(error)) from None
    if sentences.get("n") != len(answers) or score.get("n") != len(answers):
        raise ResultError(
            f"{len(answers)} answers for {sentences.get('n')!r} sentences and a score over {score.get('n')!r}"
        )
    if score.get("unreadable") != answers.count(UNREADABLE):
        raise ResultError(
            f"the score counts {score.get('unreadable')!r} unreadable answers, the answers hold {answers.count(UNREADABLE)}"
        )
    for figure in ("accuracy", "macro_f1", "weighted_f1"):
        interval = score.get(f"{figure}_interval")
        if not isinstance(score.get(figure), (int, float)) or not _is_interval(interval):
            raise ResultError(f"the score has no '{figure}' with its interval")


def _check_remembering(document: dict[str, object]) -> None:
    for part in ("classifier", "decisions", "score"):
        if not isinstance(document.get(part), dict):
            raise ResultError(f"no '{part}'")
    classifier, asked, score = document["classifier"], document["decisions"], document["score"]
    if classifier.get("kind") != "model" or not classifier.get("name"):
        raise ResultError("the classifier needs the kind model and a name")
    answers, sizes = document.get("answers"), document.get("sizes")
    if not isinstance(answers, str) or set(answers) - set("rhl" + UNREADABLE):
        raise ResultError("no 'answers' made of r, h, l and ?")
    if not isinstance(sizes, list) or len(sizes) != len(answers):
        raise ResultError("'sizes' must hold one size, or null, for each answer")
    if any(size is not None and (isinstance(size, bool) or not isinstance(size, int)) for size in sizes):
        raise ResultError("a size is a whole number of basis points, or null")
    if asked.get("n") != len(answers) or score.get("n") != len(answers):
        raise ResultError(f"{len(answers)} answers for {asked.get('n')!r} decisions and a score over {score.get('n')!r}")
    if not isinstance(asked.get("sha256"), str):
        raise ResultError("the decisions are not named by the SHA-256 of their table")
    if score.get("unreadable") != answers.count(UNREADABLE):
        raise ResultError(
            f"the score counts {score.get('unreadable')!r} unreadable answers, the answers hold {answers.count(UNREADABLE)}"
        )
    for figure in ("decision", "decision_and_size"):
        held = score.get(figure)
        if not isinstance(held, dict) or not isinstance(held.get("right"), int) or not _is_interval(held.get("interval")):
            raise ResultError(f"the score has no '{figure}' with its count and interval")


def _is_interval(value: object) -> bool:
    return isinstance(value, Sequence) and len(value) == 2 and all(isinstance(end, (int, float)) for end in value)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._]+", "-", text).strip("-").lower() or "unnamed"
