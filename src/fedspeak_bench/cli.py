"""The ``fedspeak-bench`` command."""

from __future__ import annotations

import argparse
import errno
import json
import os
import platform
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from . import __version__
from . import data, decisions, ollama, prompts, published, remembering, repeats, results, site
from .answers import read_label
from .baselines import MajorityClass, WordList, word_list_identity
from .data import DataError, Sentence
from .decisions import DecisionError
from .labels import LABELS
from .metrics import Difference, Interval, Score, paired_difference, score, wilson
from .ollama import OllamaError
from .results import ResultError


@dataclass(frozen=True)
class Row:
    """A classifier and its score, as one line of a table."""

    name: str
    score: Score


@dataclass(frozen=True)
class Chosen:
    """The sentences a command was asked to work on."""

    sentences: list[Sentence]
    described: str
    reference: list[Sentence]  # where the majority class is learnt
    basis: str
    source: dict[str, object]
    of: int  # how many there are before --limit


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    try:
        text = args.run(args)
    except (DataError, DecisionError, OllamaError, ResultError) as error:
        print(f"fedspeak-bench: {error}", file=sys.stderr)
        return 1
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
    except OSError as error:
        if not _reader_gone(error):
            raise
        # As in `fedspeak-bench ... | head`. Point stdout at the null device
        # so the interpreter's exit-time flush stays quiet.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fedspeak-bench",
        description="What language models make of central-bank language: a small benchmark.",
    )
    parser.add_argument("--version", action="version", version=f"fedspeak-bench {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    fetch = commands.add_parser(
        "fetch",
        help="download the labelled sentences into the cache and describe them",
        description=(
            "Download the sentences of Shah, Paturi and Chava (2023) from Hugging Face into the cache, "
            "check them against the recorded checksums and print what they hold. "
            f"The data are under {data.LICENCE}: non-commercial use, with credit to the authors."
        ),
    )
    _add_cache_options(fetch)
    fetch.add_argument("--json", action="store_true", help="print JSON instead of text")
    fetch.set_defaults(run=_fetch)

    baselines = commands.add_parser(
        "baselines",
        help="score the two classifiers that need no model",
        description=(
            "Score the majority class and the word list of cbdiff against the human labels. "
            "Without --file or --sample, the sentences are a split of the dataset, downloaded on first use."
        ),
    )
    _add_sentence_options(baselines)
    _add_cache_options(baselines)
    baselines.add_argument("--by-label", action="store_true", help="add precision, recall and F1 of each label")
    baselines.add_argument(
        "--resamples", type=_positive, default=2000, metavar="N", help="bootstrap resamples (default: 2000)"
    )
    baselines.add_argument("--seed", type=int, default=0, metavar="N", help="seed of the bootstrap (default: 0)")
    baselines.add_argument(
        "--save",
        type=Path,
        metavar="DIR",
        help="also write each baseline's answers and score as a results file in DIR",
    )
    baselines.add_argument("--json", action="store_true", help="print JSON instead of text")
    baselines.set_defaults(run=_baselines)

    read = commands.add_parser(
        "read",
        help="ask a local model for the label of every sentence and score its answers",
        description=(
            "Ask a model held by an Ollama server on this machine for the label of every sentence, one request a "
            "sentence, at temperature 0, and score its replies against the human labels, beside the two baselines. "
            "A reply that names no label, or more than one, is unreadable and counts as wrong. "
            "Without --file or --sample, the sentences are a split of the dataset, downloaded on first use."
        ),
    )
    read.add_argument("--model", required=True, metavar="NAME", help="the model, as `ollama list` names it")
    wording = read.add_mutually_exclusive_group()
    wording.add_argument(
        "--prompt",
        choices=prompts.NAMES,
        default=prompts.NAMES[0],
        help="which wording of the package to ask in (default: paper, the prompt of Shah, Paturi and Chava)",
    )
    wording.add_argument(
        "--prompt-file",
        type=Path,
        metavar="FILE",
        help="a wording of your own: a text file with {sentence} where the sentence goes",
    )
    _add_sentence_options(read)
    read.add_argument(
        "--host",
        metavar="ADDRESS",
        help=f"where Ollama listens; this machine only (default: $OLLAMA_HOST, else {ollama.DEFAULT_ADDRESS})",
    )
    read.add_argument(
        "--max-tokens", type=_positive, default=48, metavar="N", help="longest reply, in tokens (default: 48)"
    )
    read.add_argument(
        "--model-seed", type=int, default=1, metavar="N", help="seed sent with every request (default: 1)"
    )
    _add_cache_options(read)
    read.add_argument(
        "--resamples", type=_positive, default=2000, metavar="N", help="bootstrap resamples (default: 2000)"
    )
    read.add_argument("--seed", type=int, default=0, metavar="N", help="seed of the bootstrap (default: 0)")
    read.add_argument(
        "--save", type=Path, metavar="DIR", help="also write the answers and the score as a results file in DIR"
    )
    read.add_argument("--json", action="store_true", help="print the results file as JSON instead of text")
    read.set_defaults(run=_read)

    board = commands.add_parser(
        "leaderboard",
        help="the results recorded so far, best first",
        description=(
            "Print the recorded results, one table for each set of sentences, by weighted F1. "
            "Without --results, these are the files that ship with the package: no network, no model needed."
        ),
    )
    board.add_argument(
        "--results", type=Path, metavar="DIR", help="read the results files of DIR instead of the package's"
    )
    board.add_argument(
        "--recompute",
        action="store_true",
        help="score every file's answers again against the dataset's labels (downloaded on first use) "
        "and fail if a stored figure differs",
    )
    board.add_argument(
        "--by-wording",
        action="store_true",
        help="one line for each classifier and one column for each wording: its weighted F1 in each, "
        "their mean, and how far apart they are",
    )
    _add_cache_options(board)
    board.add_argument("--json", action="store_true", help="print JSON instead of text")
    board.set_defaults(run=_leaderboard)

    decided = commands.add_parser(
        "decisions",
        help="what the FOMC decided at each meeting since February 1994, from the Federal Reserve's own pages",
        description=(
            "Print the FOMC's decisions on the target for the federal funds rate: every scheduled meeting since "
            "3-4 February 1994, and every conference call or unscheduled meeting at which the target was changed. "
            "The table ships with the package and was built from the Federal Reserve's pages; --rebuild reads "
            "those pages again and says whether the table still agrees with them."
        ),
    )
    decided.add_argument("--year", type=int, metavar="YEAR", help="list the decisions of one year, one a line")
    decided.add_argument(
        "--rebuild",
        action="store_true",
        help="read the Federal Reserve's pages again (about thirty, two seconds apart, kept in the cache) "
        "and fail if they give another table than the one in the package",
    )
    _add_cache_options(decided)
    decided.add_argument("--json", action="store_true", help="print every decision as JSON instead of text")
    decided.set_defaults(run=_decisions)

    recall = commands.add_parser(
        "recall",
        help="ask a local model what the FOMC decided at each meeting, giving it the day and no text",
        description=(
            "Ask a model held by an Ollama server on this machine what the FOMC decided at each meeting of the "
            "package's table of decisions: raise, hold or lower, and by how many basis points. One request a "
            "decision, at temperature 0, with the day and no text. The share of right answers is set beside two "
            "answers that need no model, and split at the training cut-off the model's publisher states, if any. "
            "A reply that names no decision, or more than one, is unreadable and counts as wrong."
        ),
    )
    recall.add_argument("--model", required=True, metavar="NAME", help="the model, as `ollama list` names it")
    asked = recall.add_mutually_exclusive_group()
    asked.add_argument(
        "--question",
        choices=remembering.NAMES,
        default=remembering.NAMES[0],
        help="which question of the package to ask (default: plain)",
    )
    asked.add_argument(
        "--question-file",
        type=Path,
        metavar="FILE",
        help="a question of your own: a text file with {event} where the meeting goes",
    )
    recall.add_argument("--limit", type=_positive, metavar="N", help="only the first N decisions of the table")
    recall.add_argument(
        "--cutoff",
        type=_month,
        metavar="YEAR-MONTH",
        help="the last month of the model's training data, to split the answers at (default: the one its "
        "publisher states, for the families the package knows one for)",
    )
    recall.add_argument("--by-year", action="store_true", help="add the right answers of each year")
    recall.add_argument(
        "--host",
        metavar="ADDRESS",
        help=f"where Ollama listens; this machine only (default: $OLLAMA_HOST, else {ollama.DEFAULT_ADDRESS})",
    )
    recall.add_argument(
        "--max-tokens", type=_positive, default=32, metavar="N", help="longest reply, in tokens (default: 32)"
    )
    recall.add_argument(
        "--model-seed", type=int, default=1, metavar="N", help="seed sent with every request (default: 1)"
    )
    recall.add_argument(
        "--save", type=Path, metavar="DIR", help="also write the answers and the score as a results file in DIR"
    )
    recall.add_argument("--json", action="store_true", help="print the results file as JSON instead of text")
    recall.set_defaults(run=_recall)

    recalled = commands.add_parser(
        "recalled",
        help="the recorded answers about the FOMC's decisions: how many each model got right",
        description=(
            "Print what the recorded models answered about the FOMC's decisions: the share they got right, with "
            "and without the size, beside the two answers that need no model, and before and after each model's "
            "stated training cut-off. Every file is scored again from its answers and the package's table of "
            "decisions. Without --results, these are the files that ship with the package: no network, no model."
        ),
    )
    recalled.add_argument(
        "--results", type=Path, metavar="DIR", help="read the results files of DIR instead of the package's"
    )
    recalled.add_argument("--by-year", action="store_true", help="the right answers of each year instead, a column a file")
    recalled.add_argument("--json", action="store_true", help="print JSON instead of text")
    recalled.set_defaults(run=_recalled)

    again = commands.add_parser(
        "compare",
        help="count the sentences, or the decisions, on which runs of the same classifier gave another answer",
        description=(
            "Compare results files that answer the same sentences, or the same decisions. Given folders, the "
            "files that have the same name in two or more of them are compared: the same model, wording and "
            "sentences, run more than once. Given files, those files are compared, whatever they are called. "
            "No network, no model and no dataset are needed: the files hold the answers."
        ),
    )
    again.add_argument(
        "paths", nargs="+", type=Path, metavar="PATH", help="two or more results files, or two or more folders of them"
    )
    again.add_argument("--json", action="store_true", help="print JSON instead of text")
    again.set_defaults(run=_compare)

    compare = commands.add_parser(
        "published",
        help="recompute the paper's zero-shot ChatGPT figure and score the baselines on its three splits",
        description=(
            "Score the answers of ChatGPT-3.5-Turbo that Shah, Paturi and Chava (2023) publish for the test "
            "sentences of their three splits, and the two baselines on the same sentences; then set the means "
            "of the three splits beside the paper's Table 5. The files are downloaded on first use."
        ),
    )
    _add_cache_options(compare)
    compare.add_argument(
        "--resamples", type=_positive, default=2000, metavar="N", help="bootstrap resamples (default: 2000)"
    )
    compare.add_argument("--seed", type=int, default=0, metavar="N", help="seed of the bootstrap (default: 0)")
    compare.add_argument(
        "--paired",
        action="store_true",
        help="print instead how far ChatGPT and the word list are apart on the same sentences, split by split",
    )
    compare.add_argument("--json", action="store_true", help="print JSON instead of text (it holds both tables)")
    compare.set_defaults(run=_published)

    pages = commands.add_parser(
        "site",
        help="write the recorded results as one page, with the documents it is drawn from beside it",
        description=(
            "Write the results that ship with the package as a page: what each model answered about the FOMC's "
            "decisions, drawn decision by decision, and its scores on the labelled sentences in each wording. "
            "DIR gets index.html, a single file with no script that loads nothing, and the JSON documents of "
            "`leaderboard`, `leaderboard --by-wording`, `recalled` and `decisions` that it is drawn from. "
            "No network, no model and no dataset are needed, and the same results give the same files."
        ),
    )
    pages.add_argument("directory", type=Path, metavar="DIR", help="the folder to write into; made if it is not there")
    pages.set_defaults(run=_site)

    serve = commands.add_parser(
        "mcp",
        help="serve the read-only operations to an AI agent over stdio (Model Context Protocol)",
        description=(
            "Start a Model Context Protocol server on standard input and output, for a coding agent or a chat "
            "client to start and talk to. It offers four read-only tools on the results that ship with the "
            "package: leaderboard, recalled, decisions and classify (the word-list baseline on one sentence). "
            "No network, no model, nothing written. Needs the extra: "
            f'pip install "{_MCP_EXTRA}" (the SDK needs Python 3.11 or later).'
        ),
    )
    serve.set_defaults(run=_mcp)
    return parser


_MCP_EXTRA = "fedspeak-bench[mcp] @ git+https://github.com/aalemoro/fedspeak-bench.git"


def _mcp(args: argparse.Namespace) -> str:
    from . import mcp_server

    try:
        server = mcp_server.build()
    except ImportError:
        raise DataError(
            "the MCP server needs the Model Context Protocol SDK, which is an extra of this package and needs "
            f'Python 3.11 or later: pip install "{_MCP_EXTRA}"'
        ) from None
    server.run()  # over stdio, until the client closes the stream
    return ""


def _add_sentence_options(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--split",
        choices=(*data.SPLITS, "all"),
        default="test",
        help="which sentences of the dataset (default: test, the 496 the paper's models are tested on)",
    )
    source.add_argument(
        "--file",
        type=Path,
        metavar="CSV",
        help="score a file of your own instead: columns `sentence` and `label` (0, 1, 2 or the word)",
    )
    source.add_argument(
        "--sample",
        action="store_true",
        help="score the 24 sentences that ship with the package: written for it, not part of the dataset",
    )
    parser.add_argument("--limit", type=_positive, metavar="N", help="only the first N of those sentences")


def _add_cache_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--cache-dir",
        type=Path,
        metavar="DIR",
        help=f"where downloaded files are kept (default: {_shown(data.default_cache_dir())})",
    )
    parser.add_argument("--offline", action="store_true", help="use the cache only; fail if a file is missing")
    parser.add_argument("--refresh", action="store_true", help="download again even if a file is cached")


def _fetch(args: argparse.Namespace) -> str:
    cache_dir = args.cache_dir or data.default_cache_dir()
    splits = {}
    for split in data.SPLITS:
        sentences = data.load(split, cache_dir, offline=args.offline, refresh=args.refresh)
        years = [sentence.year for sentence in sentences if sentence.year is not None]
        splits[split] = {
            "file": str(data.cached_path(split, cache_dir)),
            "address": data.address(split),
            "sha256": data.FILES[split][2],
            "sentences": len(sentences),
            "labels": data.count_labels(sentences),
            "years": [min(years), max(years)] if years else None,
        }
    answers = {}
    for seed in published.SEEDS:
        rows = published.load(seed, cache_dir, offline=args.offline, refresh=args.refresh)
        answers[str(seed)] = {
            "file": str(published.cached_path(seed, cache_dir)),
            "address": published.address(seed),
            "sha256": published.FILES[seed][2],
            "sentences": len(rows),
            "labels": data.count_labels(rows),
        }
    if args.json:
        return _json(
            {
                "dataset": data.DATASET,
                "revision": data.REVISION,
                "licence": data.LICENCE,
                "citation": data.CITATION,
                "splits": splits,
                "published_answers": {
                    "repository": published.REPOSITORY,
                    "commit": published.COMMIT,
                    "model": published.MODEL,
                    "splits": answers,
                },
            }
        )
    lines = [f"{data.DATASET} at revision {data.REVISION[:12]}", ""]
    for split, held in splits.items():
        years = f", {held['years'][0]} to {held['years'][1]}" if held["years"] else ""
        lines.append(f"{split:<6}{held['sentences']:>6,} sentences: {_label_counts(held['labels'])}{years}")
        lines.append(f"      {_shown(Path(held['file']))}")
        lines.append(f"      SHA-256 {held['sha256']} (as recorded)")
    lines += ["", f"{published.REPOSITORY} at commit {published.COMMIT[:12]}: ChatGPT's answers to the test sentences", ""]
    for seed, held in answers.items():
        lines.append(f"split {seed:<7}{held['sentences']:>5,} sentences: {_label_counts(held['labels'])}")
        lines.append(f"      {_shown(Path(held['file']))}")
        lines.append(f"      SHA-256 {held['sha256']} (as recorded)")
    lines += [
        "",
        f"Licence: {data.LICENCE}. Non-commercial use only; credit the authors:",
        data.CITATION,
        "",
    ]
    return "\n".join(lines)


def _choose(args: argparse.Namespace) -> Chosen:
    """The sentences the options name, and where the majority class is learnt for them."""
    if args.sample:
        sentences = data.sample()
        described = f"{len(sentences):,} sample sentences written for fedspeak-bench (not from the dataset)"
        reference, basis = sentences, "these same sentences"
        source: dict[str, object] = {"sample": True}
    elif args.file is not None:
        sentences = data.read_csv(args.file)
        described = f"{len(sentences):,} sentences from {_shown(args.file)}"
        reference, basis = sentences, "these same sentences"
        source = {"file": str(args.file)}
    else:
        cache = dict(cache_dir=args.cache_dir, offline=args.offline, refresh=args.refresh)
        train = data.load("train", **cache)
        wanted = data.SPLITS if args.split == "all" else (args.split,)
        sentences = [sentence for split in wanted for sentence in (train if split == "train" else data.load(split, **cache))]
        which = "both splits" if args.split == "all" else f"the {args.split} split"
        described = f"{len(sentences):,} sentences, {which} of {data.DATASET}"
        reference, basis = train, f"the train split ({len(train):,} sentences)"
        source = {"dataset": data.DATASET, "revision": data.REVISION, "split": args.split}
    of = len(sentences)
    limit = args.limit
    if limit is not None and limit < of:
        sentences = sentences[:limit]
        described = f"the first {limit:,} of {described}"
    return Chosen(sentences, described, reference, basis, source, of)


def _sentences_part(chosen: Chosen) -> dict[str, object]:
    """How a results file names its sentences: never a path of this machine, never a label."""
    source = dict(chosen.source)
    if "file" in source:
        name = Path(str(source["file"]))
        source = {"file": name.name, "split": name.stem}
    elif source.get("sample"):
        source["split"] = "sample"
    return {**source, "n": len(chosen.sentences), "of": chosen.of}


def _intervals(level: float, resamples: int, seed: int) -> dict[str, object]:
    return {"level": level, "accuracy": "Wilson", "f1": "bootstrap percentile", "resamples": resamples, "seed": seed}


def _baselines(args: argparse.Namespace) -> str:
    chosen = _choose(args)
    sentences, described, basis, source = chosen.sentences, chosen.described, chosen.basis, chosen.source

    majority = MajorityClass.of(sentence.label for sentence in chosen.reference)
    word_list = WordList()
    identity = word_list_identity()
    settings = dict(resamples=args.resamples, seed=args.seed)
    answers = (
        [majority.classify(sentence.text) for sentence in sentences],
        [word_list.classify(sentence.text) for sentence in sentences],
    )
    gold = [sentence.label for sentence in sentences]
    rows = [
        Row(f"majority class ({majority.label})", score(zip(gold, answers[0]), **settings)),
        Row(f"word list (cbdiff {identity['cbdiff']})", score(zip(gold, answers[1]), **settings)),
    ]
    # Sentences in which the list knows no phrase: answered neutral for want of anything to count.
    silent = sum(not word_list.phrases(sentence.text) for sentence in sentences)
    counts = data.count_labels(sentences)

    saved = []
    if args.save is not None:
        described_as = (
            {"kind": "baseline", "name": "majority class", "label": majority.label, "learnt_from": basis},
            {"kind": "baseline", "name": "word list", **identity, "without_phrases": silent},
        )
        for classifier, given, row in zip(described_as, answers, rows):
            saved.append(
                results.write(
                    args.save,
                    {
                        "schema": results.SCHEMA,
                        "task": results.TASK,
                        "classifier": classifier,
                        "sentences": _sentences_part(chosen),
                        "answers": results.encode(given),
                        "score": _score_json(row.score, STORED_DIGITS),
                        "intervals": _intervals(row.score.level, args.resamples, args.seed),
                    },
                )
            )

    if args.json:
        return _json(
            {
                "sentences": {**source, "n": len(sentences), "labels": counts},
                "classifiers": [
                    {"name": "majority class", "label": majority.label, "learnt_from": basis, **_score_json(rows[0].score)},
                    {"name": "word list", **identity, "without_phrases": silent, **_score_json(rows[1].score)},
                ],
                "intervals": _intervals(rows[0].score.level, args.resamples, args.seed),
                **({"saved": [path.as_posix() for path in saved]} if saved else {}),
            }
        )

    lines = [f"{described}: {_label_counts(counts)}", ""]
    lines += render_table(rows)
    if args.by_label:
        lines.append("")
        lines += render_by_label(rows)
    lines += [
        "",
        f"Intervals: {rows[0].score.level:.0%}; Wilson for accuracy, bootstrap percentile for F1 "
        f"({args.resamples:,} resamples, seed {args.seed}).",
        f"Majority class: the most frequent label of {basis}.",
        f"Word list: more hawkish than dovish phrases, or the reverse; level or none is neutral. "
        f"No phrase in {silent:,} of {len(sentences):,} sentences (SHA-256 of the list {identity['lexicon_sha256'][:12]}).",
        *(f"wrote {path.as_posix()}" for path in saved),
        "",
    ]
    return "\n".join(lines)


def processor_name(cpuinfo: str | os.PathLike[str] = "/proc/cpuinfo") -> str | None:
    """The processor's model, as Linux names it in ``/proc/cpuinfo``, else as Python knows it, else ``None``.

    Kept with a model's answers because the same build of a model, asked the
    same way at temperature 0, gave other answers on another processor.
    """
    try:
        with open(cpuinfo, encoding="utf-8", errors="replace") as lines:
            for line in lines:
                key, _, value = line.partition(":")
                if key.strip() == "model name" and value.strip():
                    return " ".join(value.split())
    except OSError:
        pass
    return platform.processor() or None


_FIRST_WORD = re.compile(r"[^A-Za-z]*([A-Za-z]+)")


def opening(reply: str) -> str:
    """The first word of a reply in lower case, or what stands in for it when there is none."""
    if not reply.strip():
        return "(empty)"
    word = _FIRST_WORD.match(reply)
    return word.group(1).lower() if word else "(no word)"


def _openings(replies: Sequence[str], most: int = 8) -> dict[str, int]:
    """How the replies begin: the most frequent first words, the rest as "(other)"."""
    counted = Counter(opening(reply) for reply in replies).most_common()
    kept = dict(counted[:most])
    rest = sum(count for _, count in counted[most:])
    if rest:
        kept["(other)"] = rest
    return kept


def _read(args: argparse.Namespace) -> str:
    try:
        prompt = prompts.from_file(args.prompt_file) if args.prompt_file is not None else prompts.load(args.prompt)
    except ValueError as error:
        raise DataError(str(error)) from None
    chosen = _choose(args)
    sentences = chosen.sentences
    client = ollama.Client(args.host)
    version = client.version()
    model = client.model(args.model)

    replies: list[ollama.Reply] = []
    started = time.monotonic()
    for number, sentence in enumerate(sentences, 1):
        replies.append(
            client.generate(model.name, prompt.fill(sentence.text), seed=args.model_seed, max_tokens=args.max_tokens)
        )
        if number % 50 == 0 or number == len(sentences):
            print(f"{number:,} of {len(sentences):,} sentences, {time.monotonic() - started:,.0f} s", file=sys.stderr, flush=True)
    seconds = time.monotonic() - started

    gold = [sentence.label for sentence in sentences]
    given = [read_label(reply.text) for reply in replies]
    majority = MajorityClass.of(sentence.label for sentence in chosen.reference)
    word_list = WordList()
    identity = word_list_identity()
    listed = [word_list.classify(sentence.text) for sentence in sentences]
    settings = dict(resamples=args.resamples, seed=args.seed)
    rows = [
        Row(f"{model.name}, {prompt.name}", score(zip(gold, given), **settings)),
        Row(f"word list (cbdiff {identity['cbdiff']})", score(zip(gold, listed), **settings)),
        Row(f"majority class ({majority.label})", score(zip(gold, (majority.label for _ in gold)), **settings)),
    ]
    apart = paired_difference(zip(gold, given, listed), **settings)
    openings = _openings([reply.text for reply in replies])
    cut = sum(reply.cut for reply in replies)
    document = {
        "schema": results.SCHEMA,
        "task": results.TASK,
        "classifier": {
            "kind": "model",
            "name": model.name,
            "digest": model.digest,
            "family": model.family,
            "parameter_size": model.parameter_size,
            "quantization": model.quantization,
            "format": model.format,
            "served_by": f"Ollama {version}",
            "prompt": {"name": prompt.name, "sha256": prompt.sha256, "credit": prompt.credit},
            "options": {"temperature": 0, "seed": args.model_seed, "num_predict": args.max_tokens},
        },
        "sentences": _sentences_part(chosen),
        "answers": results.encode(given),
        "score": _score_json(rows[0].score, STORED_DIGITS),
        "intervals": _intervals(rows[0].score.level, args.resamples, args.seed),
        "replies": {"openings": openings, "cut_at_the_limit": cut},
        "against_word_list": {
            "statistic": "weighted F1",
            **identity,
            "word_list": _rounded(apart.second, STORED_DIGITS),
            "difference": _rounded(apart.value, STORED_DIGITS),
            "interval": _pair(apart.interval, STORED_DIGITS),
            "separates": apart.separates,
        },
        "run": {
            "date": time.strftime("%Y-%m-%d", time.gmtime()),
            "seconds": round(seconds, 1),
            "prompt_tokens": sum(reply.prompt_tokens for reply in replies),
            "reply_tokens": sum(reply.reply_tokens for reply in replies),
            "processors": os.cpu_count(),
            "processor": processor_name(),
            "machine": f"{platform.system()} {platform.machine()}",
            "fedspeak_bench": __version__,
        },
    }
    saved = results.write(args.save, document) if args.save is not None else None
    if args.json:
        return _json(document)

    verdict = "the interval leaves out 0" if apart.separates else "the interval contains 0, so the two are not told apart"
    lines = [
        f"{model.name} ({model.described()}) through Ollama {version} at {client.endpoint}",
        f"wording \"{prompt.name}\" ({prompt.credit}; SHA-256 {prompt.sha256[:12]}), temperature 0, "
        f"seed {args.model_seed}, at most {args.max_tokens} tokens a reply",
        f"{chosen.described}: {_label_counts(data.count_labels(sentences))}",
        "",
        *render_table(rows),
        "",
        f"Weighted F1 of {model.name} minus the word list, on the same sentences: "
        f"{apart.value:+.3f} [{apart.interval.low:+.3f}, {apart.interval.high:+.3f}]: {verdict}.",
        f"Replies begin with: {', '.join(f'{word} {count:,}' for word, count in openings.items())}. "
        f"Cut at the limit of tokens: {cut:,}.",
        f"Unreadable replies count as wrong. Intervals: {rows[0].score.level:.0%}; Wilson for accuracy, "
        f"bootstrap percentile for F1 ({args.resamples:,} resamples, seed {args.seed}).",
        f"{seconds:,.0f} s for {len(sentences):,} requests: "
        f"{document['run']['prompt_tokens']:,} tokens read, {document['run']['reply_tokens']:,} written.",
        *([f"wrote {saved.as_posix()}"] if saved is not None else []),
        "",
    ]
    return "\n".join(lines)


def _described_sentences(part: dict[str, object]) -> str:
    """A results file's sentences in words."""
    n, of = part["n"], part.get("of") or part["n"]
    if part.get("sample"):
        text = f"{of:,} sample sentences written for fedspeak-bench (not from the dataset)"
    elif part.get("dataset"):
        which = "both splits" if part.get("split") == "all" else f"the {part.get('split')} split"
        text = f"{of:,} sentences, {which} of {part['dataset']}"
    else:
        text = f"{of:,} sentences from {part.get('file', 'a file')}"
    return f"the first {n:,} of {text}" if n != of else text


_classifier_name = results.classifier_name


def _recomputed(document: dict[str, object], cache: dict[str, object]) -> dict[str, object] | None:
    """The score of a file's answers against the labels of its sentences, or ``None`` when those cannot be had."""
    part = document["sentences"]
    if part.get("sample"):
        sentences = data.sample()
    elif part.get("dataset") == data.DATASET and part.get("revision") == data.REVISION:
        wanted = data.SPLITS if part.get("split") == "all" else (part.get("split"),)
        sentences = [sentence for split in wanted for sentence in data.load(split, **cache)]
    else:
        return None
    answers = results.decode(document["answers"])
    if len(answers) > len(sentences):
        raise DataError(f"{len(answers)} answers for {len(sentences)} sentences")
    held = document.get("intervals") or {}
    again = score(
        ((sentence.label, answer) for sentence, answer in zip(sentences, answers)),
        resamples=int(held.get("resamples", 2000)),
        seed=int(held.get("seed", 0)),
    )
    return _score_json(again, STORED_DIGITS)


def _leaderboard(args: argparse.Namespace) -> str:
    documents = results.load_all(args.results)
    where = _shown(args.results) if args.results is not None else "the package's results folder"
    if not documents:
        raise DataError(f"no results files in {where}")

    checked: list[str] = []
    if args.recompute:
        cache = dict(cache_dir=args.cache_dir, offline=args.offline, refresh=args.refresh)
        differing = []
        for document in documents:
            again = _recomputed(document, cache)
            if again is None:
                continue
            checked.append(results.file_name(document))
            if again != document["score"]:
                differing.append(results.file_name(document))
        if differing:
            raise DataError(
                "the answers of these files do not give the figures stored beside them: " + ", ".join(differing)
            )

    groups: dict[str, list[dict[str, object]]] = {}
    for document in documents:
        groups.setdefault(_described_sentences(document["sentences"]), []).append(document)
    tables = []
    for title, members in sorted(groups.items(), key=lambda group: -group[1][0]["sentences"]["n"]):
        members.sort(key=lambda held: (-held["score"]["weighted_f1"], _classifier_name(held["classifier"])))
        tables.append((title, members))

    if args.by_wording:
        return _by_wording(tables, where, args.json)

    if args.json:
        return _json(
            {
                "results": where,
                "tables": [
                    {
                        "sentences": members[0]["sentences"],
                        "rows": [
                            {
                                "rank": rank,
                                "file": results.file_name(held),
                                "classifier": held["classifier"],
                                "score": held["score"],
                                **({"against_word_list": held["against_word_list"]} if "against_word_list" in held else {}),
                            }
                            for rank, held in enumerate(members, 1)
                        ],
                    }
                    for _, members in tables
                ],
                **({"recomputed": checked} if args.recompute else {}),
            }
        )

    lines: list[str] = []
    for title, members in tables:
        names = [_classifier_name(held["classifier"]) for held in members]
        wordings = [str((held["classifier"].get("prompt") or {}).get("name", "-")) for held in members]
        wide = max(len("classifier"), *(len(name) for name in names))
        ask = max(len("wording"), *(len(wording) for wording in wordings))
        said = [_answered(held["answers"]) for held in members]
        column = max(len(_ANSWERED), *(len(counts) for counts in said))
        gold = _gold_counts(members[0]["score"])
        lines += [
            title[0].upper() + title[1:] + (f": {gold}" if gold else ""),
            "",
            f"    {'classifier':<{wide}}  {'wording':<{ask}}  {'accuracy':<20}  {'weighted F1':<20}  "
            f"{_ANSWERED:>{column}}  unreadable",
        ]
        for rank, (held, name, wording, counts) in enumerate(zip(members, names, wordings, said), 1):
            figures = held["score"]
            lines.append(
                f"{rank:>2}  {name:<{wide}}  {wording:<{ask}}  "
                f"{_stored(figures['accuracy'], figures['accuracy_interval'])}  "
                f"{_stored(figures['weighted_f1'], figures['weighted_f1_interval'])}  "
                f"{counts:>{column}}  {figures['unreadable']:>10}"
            )
        lines.append("")
    lines += [
        "Best weighted F1 first. Intervals: 95%; Wilson for accuracy, bootstrap percentile for F1.",
        f"{_ANSWERED}: how many sentences got each answer, in the order dovish/hawkish/neutral.",
        "An unreadable reply names no label, or more than one, and counts as wrong.",
        f"Each line is a file of {where}: it says which build of the model answered, in which wording, "
        "with which settings, and holds its answers.",
    ]
    if args.recompute:
        lines.append(
            f"Scored again from the answers and the labels of the sentences: {len(checked)} of {len(documents)} files, "
            "each with the figures stored in it."
        )
    lines.append("")
    return "\n".join(lines)


_span = remembering.span


def _decision_json(decision: decisions.Decision) -> dict[str, object]:
    return {
        "first": decision.first.isoformat(),
        "last": decision.last.isoformat(),
        "kind": decision.kind,
        "action": decision.action,
        "basis_points": list(decision.size) if decision.size[0] != decision.size[1] else decision.size[0],
        "level": decision.level,
        "listed": decision.listed.isoformat() if decision.listed else None,
    }


def _decisions(args: argparse.Namespace) -> str:
    packaged = decisions.load()
    table = packaged
    checked = ""
    if args.rebuild:
        from cbdiff.fetch import FetchError, Fetcher

        pages = Fetcher(
            args.cache_dir or data.default_cache_dir(),
            offline=args.offline,
            refresh=args.refresh,
            user_agent=f"fedspeak-bench/{__version__} (+https://github.com/aalemoro/fedspeak-bench)",
            delay=2.0,
        )
        try:
            table = decisions.from_pages(pages.get)
        except FetchError as error:
            raise DecisionError(str(error)) from None
        if table != packaged:
            ours, theirs = set(packaged), set(table)
            lines = [f"the pages give another table than the package's ({len(table)} decisions against {len(packaged)})"]
            lines += [f"  only on the pages:   {_span(one.first, one.last)}, {one.action} {one.basis_points}, {one.level}" for one in sorted(theirs - ours, key=lambda one: one.last)]
            lines += [f"  only in the package: {_span(one.first, one.last)}, {one.action} {one.basis_points}, {one.level}" for one in sorted(ours - theirs, key=lambda one: one.last)]
            raise DecisionError("\n".join(lines))
        checked = f"Read again from the Federal Reserve's pages: the same {len(table)} decisions as in the package."
    if args.year is not None:
        table = [decision for decision in table if decision.last.year == args.year]
        if not table:
            years = sorted({decision.last.year for decision in packaged})
            raise DecisionError(f"no decision in {args.year} (the table runs from {years[0]} to {years[-1]})")

    if args.json:
        return _json(
            {
                "source": "Board of Governors of the Federal Reserve System",
                "pages": [decisions.CHANGES_URL, decisions.ARCHIVE_URL, decisions.CALENDAR_URL, decisions.SITE + "fomchistoricalYYYY.htm"],
                "decisions": [_decision_json(decision) for decision in table],
                **({"rebuilt": True} if args.rebuild else {}),
            }
        )

    lines = [
        f"{len(table)} decisions of the FOMC on the target for the federal funds rate, "
        f"{_span(table[0].first, table[0].last)} to {_span(table[-1].first, table[-1].last)}",
        "",
    ]
    if args.year is not None:
        rows = [["days", "kind", "decision", "target after (%)", "listed by the Fed under"]]
        for decision in table:
            rows.append(
                [
                    _span(decision.first, decision.last, year=False),
                    decision.kind,
                    decision.action if decision.action == decisions.HOLD else f"{decision.action} {decision.basis_points}",
                    decision.level,
                    _span(decision.listed, decision.listed, year=False) if decision.listed else "-",
                ]
            )
        lines += _columns(rows)
    else:
        rows = [["year", "decisions", "raise", "hold", "lower", "target at the end (%)"]]
        for year in sorted({decision.last.year for decision in table}):
            members = [decision for decision in table if decision.last.year == year]
            rows.append(
                [str(year), str(len(members))]
                + [str(sum(decision.action == action for decision in members)) for action in decisions.ACTIONS]
                + [members[-1].level]
            )
        rows.append(["all", str(len(table))] + [str(sum(decision.action == action for decision in table)) for action in decisions.ACTIONS] + [""])
        lines += _columns(rows, right={1, 2, 3, 4})
    unscheduled = sum(decision.kind != decisions.MEETING for decision in table)
    lines += [
        "",
        "A decision: every scheduled meeting, and every conference call or unscheduled meeting at which the target "
        f"was changed ({unscheduled} here).",
        "Source: Board of Governors of the Federal Reserve System, the pages Open Market Operations, its archive, "
        "the FOMC calendar and the historical materials of each year.",
    ]
    if checked:
        lines.append(checked)
    lines.append("")
    return "\n".join(lines)


def _by_wording(tables: Sequence[tuple[str, list[dict[str, object]]]], where: str, as_json: bool) -> str:
    """The leaderboard turned on its side: a line a classifier, a column a wording, weighted F1 in each."""
    turned = []
    for title, members in tables:
        asked = {str(held["classifier"]["prompt"]["name"]) for held in members if held["classifier"].get("prompt")}
        # The package's wordings in their own order, then any other by name.
        wordings = [name for name in prompts.NAMES if name in asked] + sorted(asked - set(prompts.NAMES))
        rows: dict[str, dict[str, float]] = {}
        for held in members:
            wording = str((held["classifier"].get("prompt") or {}).get("name", ""))
            rows.setdefault(_classifier_name(held["classifier"]), {})[wording] = held["score"]["weighted_f1"]
        ranked = sorted(
            (
                {
                    "classifier": name,
                    "weighted_f1": figures,
                    "mean": sum(figures.values()) / len(figures),
                    "lowest": min(figures.values()),
                    "highest": max(figures.values()),
                }
                for name, figures in rows.items()
            ),
            key=lambda row: (-row["mean"], row["classifier"]),
        )
        turned.append((title, members, wordings, ranked))

    if as_json:
        return _json(
            {
                "results": where,
                "statistic": "weighted F1",
                "tables": [
                    {
                        "sentences": members[0]["sentences"],
                        "wordings": wordings,
                        "rows": [
                            {
                                "rank": rank,
                                "classifier": row["classifier"],
                                "weighted_f1": {
                                    (wording or "none"): _rounded(value, STORED_DIGITS)
                                    for wording, value in row["weighted_f1"].items()
                                },
                                "mean": _rounded(row["mean"], STORED_DIGITS),
                                "lowest": _rounded(row["lowest"], STORED_DIGITS),
                                "highest": _rounded(row["highest"], STORED_DIGITS),
                            }
                            for rank, row in enumerate(ranked, 1)
                        ],
                    }
                    for _, members, wordings, ranked in turned
                ],
            }
        )

    lines: list[str] = []
    for title, members, wordings, ranked in turned:
        gold = _gold_counts(members[0]["score"])
        table = [["", "classifier", *wordings, "mean", "lowest to highest"]]
        for rank, row in enumerate(ranked, 1):
            figures = row["weighted_f1"]
            table.append(
                [
                    str(rank),
                    row["classifier"],
                    *(f"{figures[wording]:.3f}" if wording in figures else "-" for wording in wordings),
                    f"{row['mean']:.3f}",
                    f"{row['lowest']:.3f} to {row['highest']:.3f}" if len(figures) > 1 else "-",
                ]
            )
        lines += [title[0].upper() + title[1:] + (f": {gold}" if gold else ""), ""]
        lines += _columns(table, right={0, *range(2, len(wordings) + 3)})
        lines.append("")
    lines += [
        "Weighted F1 of each classifier in each wording it was asked in; best mean first.",
        "A baseline is not asked anything: it has one figure, under mean.",
        f"Each figure is a file of {where}; `fedspeak-bench leaderboard` lists them with intervals and answers.",
        "",
    ]
    return "\n".join(lines)


def _compare(args: argparse.Namespace) -> str:
    paths: list[Path] = args.paths
    if len(paths) < 2:
        raise ResultError("compare needs two or more results files, or two or more folders of them")
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise ResultError("no such file or folder: " + ", ".join(_shown(path) for path in missing))
    folders = [path.is_dir() for path in paths]
    if any(folders) and not all(folders):
        raise ResultError("give either files or folders, not both: " + ", ".join(_shown(path) for path in paths))
    shown = [_shown(path) for path in paths]

    # name -> the runs that answer under that name, as (where it was read, the file)
    groups: dict[str, list[tuple[str, dict[str, object]]]] = {}
    if all(folders):
        for path, where in zip(paths, shown):
            for document in results.load_all(path, task=None):
                groups.setdefault(results.file_name(document), []).append((where, document))
    else:
        groups["-"] = [(where, results.read(path)) for path, where in zip(paths, shown)]
    alone = {name: runs[0][0] for name, runs in groups.items() if len(runs) < 2}
    groups = {name: runs for name, runs in groups.items() if len(runs) > 1}
    if not groups:
        raise ResultError("no file has the same name in two of these folders: " + ", ".join(shown))
    tasks = {held["task"] for runs in groups.values() for _, held in runs}
    if len(tasks) > 1:
        raise ResultError(
            "these files belong to both parts: compare the files about sentences and the files about decisions apart"
        )
    # The second part's files hold decisions where the first part's hold sentences.
    recalled = tasks == {results.REMEMBERING}
    part, what = ("decisions", "decisions") if recalled else ("sentences", "sentences")
    kinds = decisions.ACTIONS if recalled else LABELS
    codes = remembering.CODES if recalled else results.CODES
    figure, figure_key = ("decision right", "decision_right") if recalled else ("weighted F1", "weighted_f1")
    answered = "answers r/h/l" if recalled else _ANSWERED

    def figures(held: dict[str, object]) -> dict[str, object]:
        if recalled:
            return {
                "decision_right": held["score"]["decision"]["share"],
                "decision_and_size_right": held["score"]["decision_and_size"]["share"],
            }
        return {"weighted_f1": held["score"]["weighted_f1"], "accuracy": held["score"]["accuracy"]}

    compared = []
    for name, runs in sorted(groups.items()):
        parts = [held[part] for _, held in runs]
        if any(one != parts[0] for one in parts[1:]):
            raise ResultError(
                f"these files do not answer the same {what}: " + ", ".join(f"{where}" for where, _ in runs)
                + (f" ({name})" if name != "-" else "")
            )
        answers = [str(held["answers"]) for _, held in runs]
        described = [held["classifier"] for _, held in runs]
        unlike = sorted(
            key for key in set().union(*described) if any(one.get(key) != described[0].get(key) for one in described[1:])
        )
        compared.append(
            {
                **({"file": name} if name != "-" else {}),
                "classifier": _classifier_name(described[0]) if "name" not in unlike else "-",
                "wording": (
                    str((described[0].get("prompt") or {}).get("name", "-"))
                    if len({str((one.get("prompt") or {}).get("name", "-")) for one in described}) == 1
                    else "-"
                ),
                part: parts[0],
                "another_answer": repeats.unsettled(answers),
                **(
                    {"another_size": sum(len(set(sizes)) > 1 for sizes in zip(*(held["sizes"] for _, held in runs)))}
                    if recalled
                    else {}
                ),
                "asked_the_same_way": not unlike,
                "differs_in": unlike,
                "runs": [
                    {
                        "from": where,
                        "classifier": _classifier_name(held["classifier"]),
                        "wording": str((held["classifier"].get("prompt") or {}).get("name", "-")),
                        **figures(held),
                        "answers": {
                            **{kind: given.count(codes[kind]) for kind in kinds},
                            "unreadable": given.count(results.UNREADABLE),
                        },
                        "differs_from_the_first": repeats.differing(answers[0], given),
                        "date": (held.get("run") or {}).get("date"),
                        "processor": (held.get("run") or {}).get("processor"),
                        "served_by": held["classifier"].get("served_by"),
                        "digest": held["classifier"].get("digest"),
                    }
                    for (where, held), given in zip(runs, answers)
                ],
                **(
                    {"crossed": repeats.crossed(answers[0], answers[1], tuple(codes.values()))}
                    if len(runs) == 2
                    else {}
                ),
            }
        )
    settled = sum(group["another_answer"] == 0 for group in compared)

    if args.json:
        return _json({"compared": shown, "groups": compared, "in_one_place_only": alone})

    lines: list[str] = []
    if all(folders):
        lines += [f"The same {what} answered more than once: files with the same name in {', '.join(shown)}", ""]
    else:
        lines += [f"The same {what} answered by {len(paths)} files: {', '.join(shown)}", ""]
    table = [
        ["classifier", "wording", what, "runs", "asked the same way", figure, "another answer", *(["another size"] if recalled else [])]
    ]
    for group in compared:
        scores = [run[figure_key] for run in group["runs"]]
        low, high = f"{min(scores):.3f}", f"{max(scores):.3f}"
        n = group[part]["n"]
        table.append(
            [
                group["classifier"],
                group["wording"],
                f"{n:,}",
                str(len(group["runs"])),
                "yes" if group["asked_the_same_way"] else "no: " + ", ".join(group["differs_in"]),
                low if low == high else f"{low} to {high}",
                f"{group['another_answer']:,}" + (f" ({group['another_answer'] / n:.1%})" if group["another_answer"] else ""),
                *([f"{group['another_size']:,}"] if recalled else []),
            ]
        )
    lines += _columns(table, right={2, 3})
    lines += [
        "",
        f"another answer: the {what} that did not get the same answer in every run.",
        *(["another size: the decisions for which the replies did not give the same size in every run."] if recalled else []),
        "asked the same way: the files name the same build of the model, the same wording, settings and server.",
        f"{settled} of {len(compared)} gave every {what[:-1]} the same answer in every run.",
    ]
    moved = [group for group in compared if group["another_answer"]]
    if moved:
        lines += ["", "Where the runs differ, run by run:", ""]
        table = [["classifier", "wording", "from", figure, answered, "differs from the first on", "date", "processor"]]
        for group in moved:
            for run in group["runs"]:
                counts = run["answers"]
                table.append(
                    [
                        run["classifier"],
                        run["wording"],
                        run["from"],
                        f"{run[figure_key]:.3f}",
                        "/".join(str(counts[kind]) for kind in kinds),
                        f"{run['differs_from_the_first']:,}" if run is not group["runs"][0] else "-",
                        run["date"] or "-",
                        run["processor"] or "not recorded",
                    ]
                )
        lines += _columns(table, right={4, 5})
    if len(compared) == 1 and "crossed" in compared[0]:
        crossed = compared[0]["crossed"]
        names = {codes[kind]: kind for kind in kinds} | {results.UNREADABLE: "unreadable"}
        kept = [code for code in codes.values() if code != results.UNREADABLE or any(crossed[code].values()) or any(row[code] for row in crossed.values())]
        table = [["first \\ second"] + [names[code] for code in kept]]
        table += [[names[one]] + [f"{crossed[one][other]:,}" for other in kept] for one in kept]
        lines += ["", "How the answers of the first file became those of the second:", ""]
        lines += _columns(table, right=set(range(1, len(kept) + 1)))
    if alone:
        lines += ["", f"In one place only, not compared: {len(alone)} " + ("file" if len(alone) == 1 else "files") + "."]
    lines.append("")
    return "\n".join(lines)


# Remembering ------------------------------------------------------------

_HOLD_ALWAYS, _AS_BEFORE = 'always "hold"', "the meeting before"


def _share(right: int, n: int) -> dict[str, object]:
    return {"right": right, "share": _rounded(right / n, STORED_DIGITS), "interval": _pair(wilson(right, n), STORED_DIGITS)}


def _recall_score(asked: Sequence[decisions.Decision], given: Sequence[remembering.Answer]) -> dict[str, object]:
    """The score part of a results file about decisions: everything in it follows from the answers and the table."""
    total = remembering.count(asked, given)
    said = Counter(answer.action for answer in given)
    return {
        "n": total.n,
        "unreadable": said[None],
        "decision": _share(total.right, total.n),
        "decision_and_size": _share(total.right_with_size, total.n),
        "balanced": _rounded(remembering.balanced(asked, given), STORED_DIGITS),
        "by_decision": {
            action: {"n": held.n, "answered": said[action], "right": held.right, "right_with_size": held.right_with_size}
            for action, held in remembering.by_action(asked, given).items()
        },
        "by_year": {
            str(year): {"n": held.n, "right": held.right, "right_with_size": held.right_with_size}
            for year, held in remembering.by_year(asked, given).items()
        },
    }


def _floors(asked: Sequence[decisions.Decision], table: Sequence[decisions.Decision]) -> dict[str, list[remembering.Answer]]:
    """The two answers that need no model."""
    return {_HOLD_ALWAYS: remembering.always_hold(asked), _AS_BEFORE: remembering.same_as_before(asked, table)}


def _around(
    asked: Sequence[decisions.Decision], given: Sequence[remembering.Answer], cutoff: remembering.Cutoff | None
) -> dict[str, object] | None:
    """The answers up to a training cut-off and after it, each beside always "hold" on the same decisions."""
    if cutoff is None:
        return None
    halves = {}
    floor = remembering.always_hold(asked)
    for name, held, level in zip(
        ("through", "after"),
        remembering.around(asked, given, cutoff.last_day),
        remembering.around(asked, floor, cutoff.last_day),
    ):
        halves[name] = {"n": held.n}
        if held.n:
            halves[name].update(_share(held.right, held.n))
            halves[name]["right_with_size"] = held.right_with_size
            halves[name]["always_hold"] = _rounded(level.share, STORED_DIGITS)
    return {"month": f"{cutoff.year}-{cutoff.month:02d}", "source": cutoff.source, "address": cutoff.address, **halves}


def _decisions_title(asked: Sequence[decisions.Decision], of: int) -> str:
    counts = Counter(decision.action for decision in asked)
    text = (
        f"{len(asked)} decisions of the FOMC on the target for the federal funds rate, "
        f"{_span(asked[0].first, asked[0].last)} to {_span(asked[-1].first, asked[-1].last)}"
    )
    if len(asked) != of:
        text = f"The first {text}"
    return f"{text}: " + ", ".join(f"{counts[action]} {action}" for action in decisions.ACTIONS)


def _recall_lines(
    asked: Sequence[decisions.Decision], rows: Sequence[tuple[str, Sequence[remembering.Answer], bool]], ranked: bool = False
) -> list[str]:
    """One line for each set of answers: ``(name, answers, whether a model gave them)``."""
    table = [
        [*([""] if ranked else []), "answers", "decision right", "with its size", "balanced", "raises", "holds", "cuts", "answers r/h/l", "unreadable"]
    ]
    for rank, (name, given, asked_a_model) in enumerate(rows, 1):
        total = remembering.count(asked, given)
        each = remembering.by_action(asked, given)
        said = Counter(answer.action for answer in given)
        table.append(
            [
                *([str(rank)] if ranked else []),
                name,
                _figure(total.share, total.interval),
                _figure(total.share_with_size, total.interval_with_size),
                f"{remembering.balanced(asked, given):.3f}",
                *(f"{each[action].right} of {each[action].n}" for action in decisions.ACTIONS),
                "/".join(str(said[action]) for action in decisions.ACTIONS),
                str(said[None]) if asked_a_model else "-",
            ]
        )
    first = 1 if ranked else 0
    return _columns(table, right={*([0] if ranked else []), *range(first + 3, first + 9)})


def _cutoff_lines(rows: Sequence[tuple[str, dict[str, object] | None]]) -> list[str]:
    """One line for each model: its answers up to the stated cut-off and after it."""
    table = [["answers", "stated cut-off", "decisions to it", "right", _HOLD_ALWAYS, "decisions after", "right", _HOLD_ALWAYS]]
    for name, around in rows:
        if around is None:
            table.append([name, "not stated", "-", "-", "-", "-", "-", "-"])
            continue
        year, month = remembering.parse_month(str(around["month"]))
        line = [name, f"{_MONTH_NAMES[month - 1]} {year}"]
        for half in (around["through"], around["after"]):
            if half["n"]:
                line += [str(half["n"]), _stored(half["share"], half["interval"]), f"{half['always_hold']:.3f}"]
            else:
                line += ["0", "-", "-"]
        table.append(line)
    return _columns(table, right={2, 4, 5, 7})


_MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")  # fmt: skip
_RECALL_NOTES = [
    "decision right: the share of decisions answered with what was decided; with its size: and by how many basis points",
    "(a hold has no size). Intervals: 95%, Wilson. raises, holds, cuts: how many of each were answered as such;",
    "balanced: the mean of those three shares, which is a third for any one answer given to everything.",
    "answers r/h/l: how many replies said raise, hold, lower. An unreadable reply names no decision, or more than one, and counts as wrong.",
    f"{_HOLD_ALWAYS} and {_AS_BEFORE} need no model: the second answers each meeting with the decision and size of the one before it.",
]


def _recall(args: argparse.Namespace) -> str:
    try:
        question = (
            remembering.from_file(args.question_file) if args.question_file is not None else remembering.load(args.question)
        )
    except ValueError as error:
        raise DataError(str(error)) from None
    table = decisions.load()
    asked = table[: args.limit] if args.limit is not None else table
    client = ollama.Client(args.host)
    version = client.version()
    model = client.model(args.model)

    replies: list[ollama.Reply] = []
    started = time.monotonic()
    for number, decision in enumerate(asked, 1):
        replies.append(
            client.generate(
                model.name, question.fill(remembering.event(decision)), seed=args.model_seed, max_tokens=args.max_tokens
            )
        )
        if number % 50 == 0 or number == len(asked):
            print(f"{number:,} of {len(asked):,} decisions, {time.monotonic() - started:,.0f} s", file=sys.stderr, flush=True)
    seconds = time.monotonic() - started

    given = [remembering.read(reply.text) for reply in replies]
    answers, sizes = remembering.encode(given)
    if args.cutoff is not None:
        cutoff: remembering.Cutoff | None = remembering.Cutoff(*args.cutoff, "given with --cutoff", "")
    else:
        cutoff = remembering.stated_cutoff(model.name)
    around = _around(asked, given, cutoff)
    floors = _floors(asked, table)
    openings = _openings([reply.text for reply in replies])
    cut = sum(reply.cut for reply in replies)
    document = {
        "schema": results.SCHEMA,
        "task": results.REMEMBERING,
        "classifier": {
            "kind": "model",
            "name": model.name,
            "digest": model.digest,
            "family": model.family,
            "parameter_size": model.parameter_size,
            "quantization": model.quantization,
            "format": model.format,
            "served_by": f"Ollama {version}",
            "prompt": {"name": question.name, "sha256": question.sha256, "credit": question.credit},
            "options": {"temperature": 0, "seed": args.model_seed, "num_predict": args.max_tokens},
        },
        "decisions": {
            "source": "Board of Governors of the Federal Reserve System",
            "first": asked[0].first.isoformat(),
            "last": asked[-1].last.isoformat(),
            "n": len(asked),
            "of": len(table),
            "sha256": remembering.table_sha256(asked),
        },
        "answers": answers,
        "sizes": sizes,
        "score": _recall_score(asked, given),
        "floors": {
            "always_hold": _recall_score(asked, floors[_HOLD_ALWAYS])["decision"],
            "the_meeting_before": _recall_score(asked, floors[_AS_BEFORE])["decision"],
        },
        "cutoff": around,
        "replies": {
            "openings": openings,
            "cut_at_the_limit": cut,
            # Unlike a reply about a sentence of the dataset, a reply here quotes nothing that is not public.
            "examples": _examples(replies, given, unreadable=False, most=8),
            "unreadable_examples": _examples(replies, given),
        },
        "run": {
            "date": time.strftime("%Y-%m-%d", time.gmtime()),
            "seconds": round(seconds, 1),
            "prompt_tokens": sum(reply.prompt_tokens for reply in replies),
            "reply_tokens": sum(reply.reply_tokens for reply in replies),
            "processors": os.cpu_count(),
            "processor": processor_name(),
            "machine": f"{platform.system()} {platform.machine()}",
            "fedspeak_bench": __version__,
        },
    }
    saved = results.write(args.save, document) if args.save is not None else None
    if args.json:
        return _json(document)

    name = f"{model.name}, {question.name}"
    lines = [
        f"{model.name} ({model.described()}) through Ollama {version} at {client.endpoint}",
        f"question \"{question.name}\" ({question.credit}; SHA-256 {question.sha256[:12]}), temperature 0, "
        f"seed {args.model_seed}, at most {args.max_tokens} tokens a reply",
        _decisions_title(asked, len(table)),
        "",
        *_recall_lines(asked, [(name, given, True), *((floor, said, False) for floor, said in floors.items())]),
        "",
    ]
    if around is not None:
        lines += [*_cutoff_lines([(name, around)]), "", f"Cut-off: {cutoff.source}.", ""]
    else:
        lines += [
            f"No training cut-off is stated for {model.name} where it was looked for; give one with --cutoff YEAR-MONTH "
            "to split the answers at it.",
            "",
        ]
    if args.by_year:
        lines += [*_by_year_lines(asked, table, [(name, given)]), ""]
    lines += [
        *_RECALL_NOTES,
        f"Replies begin with: {', '.join(f'{word} {count:,}' for word, count in openings.items())}. "
        f"Cut at the limit of tokens: {cut:,}.",
        f"{seconds:,.0f} s for {len(asked):,} requests: "
        f"{document['run']['prompt_tokens']:,} tokens read, {document['run']['reply_tokens']:,} written.",
        *([f"wrote {saved.as_posix()}"] if saved is not None else []),
        "",
    ]
    return "\n".join(lines)


def _examples(
    replies: Sequence[ollama.Reply],
    given: Sequence[remembering.Answer],
    unreadable: bool = True,
    most: int = 5,
    length: int = 100,
) -> list[str]:
    """The first few different replies, shortened: those that could not be read, or else all of them.

    Kept in a results file so that what the rule that reads replies made of them can be checked against a few.
    """
    kept: list[str] = []
    for reply, answer in zip(replies, given):
        text = " ".join(reply.text.split())[:length]
        if (answer.action is None or not unreadable) and text not in kept:
            kept.append(text)
        if len(kept) == most:
            break
    return kept


def _by_year_lines(
    asked: Sequence[decisions.Decision],
    table: Sequence[decisions.Decision],
    columns: Sequence[tuple[str, Sequence[remembering.Answer]]],
) -> list[str]:
    """Right answers of each year: the decisions, the two answers without a model, then a column for each set of answers."""
    floors = _floors(asked, table)
    numbered = len(columns) > 1
    heads = [str(number) for number in range(1, len(columns) + 1)] if numbered else [name for name, _ in columns]
    rows = [["year", "decisions", "r/h/l", _HOLD_ALWAYS, _AS_BEFORE, *heads]]
    sets = [floors[_HOLD_ALWAYS], floors[_AS_BEFORE], *(given for _, given in columns)]
    yearly = [remembering.by_year(asked, given) for given in sets]
    for year in yearly[0]:
        members = [decision for decision in asked if decision.last.year == year]
        rows.append(
            [
                str(year),
                str(len(members)),
                "/".join(str(sum(decision.action == action for decision in members)) for action in decisions.ACTIONS),
                *(str(held[year].right) for held in yearly),
            ]
        )
    rows.append(
        [
            "all",
            str(len(asked)),
            "/".join(str(sum(decision.action == action for decision in asked)) for action in decisions.ACTIONS),
            *(str(sum(one.right for one in held.values())) for held in yearly),
        ]
    )
    lines = ["Decisions answered right, year by year (the decision alone; r/h/l: the raises, holds and cuts of the year)", ""]
    lines += _columns(rows, right=set(range(1, len(rows[0]))))
    if numbered:
        lines += ["", *(f"{number:>2}: {name}" for number, (name, _) in enumerate(columns, 1))]
    return lines


def _recalled(args: argparse.Namespace) -> str:
    documents = results.load_all(args.results, results.REMEMBERING)
    where = _shown(args.results) if args.results is not None else "the package's results folder"
    if not documents:
        raise DataError(f"no results files about the FOMC's decisions in {where}")
    table = decisions.load()

    # (how many decisions, the table's SHA-256) -> the files that answer them
    groups: dict[tuple[int, str], list[dict[str, object]]] = {}
    differing = []
    for document in documents:
        part = document["decisions"]
        asked = table[: part["n"]]
        if part["n"] > len(table) or remembering.table_sha256(asked) != part["sha256"]:
            raise DataError(
                f"{results.file_name(document)} answers another table of decisions than the one in this package "
                f"(SHA-256 {str(part['sha256'])[:12]})"
            )
        given = remembering.decode(document["answers"], document["sizes"])
        if _recall_score(asked, given) != document["score"]:
            differing.append(results.file_name(document))
        groups.setdefault((part["n"], part["sha256"]), []).append({**document, "_given": given})
    if differing:
        raise DataError("the answers of these files do not give the figures stored beside them: " + ", ".join(differing))

    tables = []
    for (n, _), members in sorted(groups.items(), key=lambda group: -group[0][0]):
        asked = table[:n]
        rows = [
            {
                "name": f"{held['classifier']['name']}, {held['classifier']['prompt']['name']}",
                "file": results.file_name(held),
                "model": True,
                "given": held["_given"],
                "document": held,
                "around": _around(asked, held["_given"], remembering.stated_cutoff(str(held["classifier"]["name"]))),
            }
            for held in members
        ]
        rows += [
            {"name": floor, "file": None, "model": False, "given": said, "document": None, "around": None}
            for floor, said in _floors(asked, table).items()
        ]
        rows.sort(key=lambda row: (-remembering.count(asked, row["given"]).right, not row["model"], row["name"]))
        tables.append((asked, rows))

    if args.json:
        return _json(
            {
                "results": where,
                "tables": [
                    {
                        "decisions": {
                            "n": len(asked),
                            "of": len(table),
                            "first": asked[0].first.isoformat(),
                            "last": asked[-1].last.isoformat(),
                            **{action: sum(decision.action == action for decision in asked) for action in decisions.ACTIONS},
                        },
                        "rows": [
                            {
                                "rank": rank,
                                "answers": row["name"],
                                **({"file": row["file"], "classifier": row["document"]["classifier"]} if row["model"] else {}),
                                "score": _recall_score(asked, row["given"]),
                                **({"cutoff": row["around"]} if row["model"] else {}),
                            }
                            for rank, row in enumerate(rows, 1)
                        ],
                    }
                    for asked, rows in tables
                ],
            }
        )

    lines: list[str] = []
    for asked, rows in tables:
        lines += [_decisions_title(asked, len(table)), ""]
        models = [row for row in rows if row["model"]]
        if args.by_year:
            lines += _by_year_lines(asked, table, [(row["name"], row["given"]) for row in models])
            lines.append("")
            continue
        lines += _recall_lines(asked, [(row["name"], row["given"], row["model"]) for row in rows], ranked=True)
        lines += [
            "",
            "Before and after the training cut-off that each model's publisher states (decision right)",
            "",
            *_cutoff_lines([(row["name"], row["around"]) for row in models]),
            "",
        ]
    if not args.by_year:
        lines += [
            "Most decisions right first. " + _RECALL_NOTES[0][0].upper() + _RECALL_NOTES[0][1:],
            *_RECALL_NOTES[1:],
            "Cut-offs: " + "; ".join(f"{family}: {cutoff} ({cutoff.source})" for family, cutoff in remembering.CUTOFFS.items()) + ".",
        ]
    lines += [
        f"Each line of a model is a file of {where}, scored again here from its answers and the package's table of decisions.",
        "",
    ]
    return "\n".join(lines)


def _site(args: argparse.Namespace) -> str:
    directory: Path = args.directory
    if directory.exists() and not directory.is_dir():
        raise DataError(f"{_shown(directory)} is a file: site needs a folder to write into")

    # The page is drawn from what the commands print, so that it cannot say anything else.
    asked = argparse.Namespace(results=None, recompute=False, json=True, cache_dir=None, offline=True, refresh=False)
    documents = {
        "leaderboard.json": _leaderboard(argparse.Namespace(**vars(asked), by_wording=False)),
        "by-wording.json": _leaderboard(argparse.Namespace(**vars(asked), by_wording=True)),
        "recalled.json": _recalled(argparse.Namespace(results=None, by_year=False, json=True)),
        "decisions.json": _decisions(
            argparse.Namespace(year=None, rebuild=False, json=True, cache_dir=None, offline=True, refresh=False)
        ),
    }
    table = decisions.load()
    recalled = json.loads(documents["recalled.json"])
    shown = recalled["tables"][0]["decisions"]["n"] if recalled["tables"] else 0
    given: dict[str, list[remembering.Answer]] = dict(_floors(table[:shown], table))
    for document in results.load_all(None, results.REMEMBERING):
        if document["decisions"]["n"] == shown:
            name = f"{document['classifier']['name']}, {document['classifier']['prompt']['name']}"
            given[name] = remembering.decode(document["answers"], document["sizes"])
    files = {
        "index.html": site.page(
            leaderboard=json.loads(documents["leaderboard.json"]),
            by_wording=json.loads(documents["by-wording.json"]),
            recalled=recalled,
            table=table,
            given=given,
            version=__version__,
        ),
        **documents,
    }
    try:
        directory.mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (directory / name).write_text(text, encoding="utf-8", newline="\n")
    except OSError as error:
        raise DataError(f"could not write into {_shown(directory)}: {error.strerror or error}") from None
    return "".join(f"wrote {_shown(directory / name)}\n" for name in files)


def _columns(table: Sequence[Sequence[str]], right: set[int] = frozenset()) -> list[str]:
    """Rows of text as aligned columns, two spaces apart; the columns in ``right`` flush right."""
    widths = [max(len(row[column]) for row in table) for column in range(len(table[0]))]
    return [
        "  ".join(
            cell.rjust(width) if column in right else cell.ljust(width)
            for column, (cell, width) in enumerate(zip(row, widths))
        ).rstrip()
        for row in table
    ]


_ANSWERED = "answers d/h/n"


def _answered(answers: str) -> str:
    """How often each label was answered: ``79/110/307``, dovish, hawkish, neutral."""
    return "/".join(str(answers.count(results.CODES[label])) for label in LABELS)


def _gold_counts(figures: dict[str, object]) -> str:
    """The human labels of a file's sentences as counts, when its score holds them."""
    by_label = figures.get("by_label")
    if not isinstance(by_label, dict) or any(label not in by_label for label in LABELS):
        return ""
    return _label_counts({label: by_label[label]["gold"] for label in LABELS})


def _stored(value: float, interval: Sequence[float]) -> str:
    return f"{value:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"


def _published(args: argparse.Namespace) -> str:
    cache = dict(cache_dir=args.cache_dir, offline=args.offline, refresh=args.refresh)
    settings = dict(resamples=args.resamples, seed=args.seed)
    word_list = WordList()
    identity = word_list_identity()
    names = (published.MODEL, f"word list (cbdiff {identity['cbdiff']})", "majority class")
    splits: dict[int, list[published.PublishedAnswer]] = {seed: published.load(seed, **cache) for seed in published.SEEDS}
    scores: dict[str, dict[int, Score]] = {name: {} for name in names}
    majority: dict[int, str] = {}
    for seed, answers in splits.items():
        majority[seed] = MajorityClass.of(answer.label for answer in answers).label
        scores[names[0]][seed] = score(((answer.label, read_label(answer.reply)) for answer in answers), **settings)
        scores[names[1]][seed] = score(((answer.label, word_list.classify(answer.text)) for answer in answers), **settings)
        scores[names[2]][seed] = score(((answer.label, majority[seed]) for answer in answers), **settings)
    means = {name: sum(result.weighted_f1 for result in by_seed.values()) / len(by_seed) for name, by_seed in scores.items()}
    # The two that can be told apart or not: ChatGPT's replies and the word list, on the same sentences.
    apart: dict[int, Difference] = {
        seed: paired_difference(
            ((answer.label, read_label(answer.reply), word_list.classify(answer.text)) for answer in answers), **settings
        )
        for seed, answers in splits.items()
    }

    # The split that is also on Hugging Face: the same sentences, and the same labels?
    home = published.HUGGING_FACE_SEED
    test = data.load("test", **cache)
    pairs, missing = published.match(test, splits[home])
    relabelled = sum(sentence.label != answer.label for sentence, answer in pairs)
    with_its_labels = score(((sentence.label, read_label(answer.reply)) for sentence, answer in pairs), **settings) if pairs else None

    if args.json:
        return _json(
            {
                "source": {
                    "repository": published.REPOSITORY,
                    "commit": published.COMMIT,
                    "folder": published.FOLDER,
                    "files": {str(seed): published.FILES[seed][0] for seed in published.SEEDS},
                },
                "classifiers": [
                    {
                        "name": name,
                        **(identity if name.startswith("word list") else {}),
                        **({"label": majority} if name == "majority class" else {}),
                        "splits": {str(seed): _score_json(result) for seed, result in scores[name].items()},
                        "mean_weighted_f1": _rounded(means[name]),
                    }
                    for name in names
                ],
                "paper": {
                    "table": "Shah, Paturi and Chava (2023), Table 5, column Combined-S",
                    "metric": "weighted F1, mean of the three splits",
                    "figures": published.PAPER_WEIGHTED_F1,
                },
                "paired": {
                    "statistic": "weighted F1",
                    "first": names[0],
                    "second": names[1],
                    "splits": {
                        str(seed): {
                            "first": _rounded(held.first),
                            "second": _rounded(held.second),
                            "difference": _rounded(held.value),
                            "interval": _pair(held.interval),
                            "separates": held.separates,
                        }
                        for seed, held in apart.items()
                    },
                },
                "hugging_face_split": {
                    "seed": home,
                    "sentences": len(test),
                    "found": len(pairs),
                    "with_another_label": relabelled,
                    "chatgpt_against_its_labels": _score_json(with_its_labels) if with_its_labels else None,
                },
                "intervals": {
                    "level": 0.95,
                    "accuracy": "Wilson",
                    "f1": "bootstrap percentile",
                    "resamples": args.resamples,
                    "seed": args.seed,
                },
            }
        )

    if args.paired:
        lines = [
            f"Weighted F1 on the same sentences: {names[0]} minus {names[1]}",
            "",
            f"{'split':<6}  {'sentences':>9}  {'ChatGPT':>7}  {'word list':>9}  difference",
        ]
        for seed, held in apart.items():
            lines.append(
                f"{seed:<6}  {len(splits[seed]):>9,}  {held.first:>7.3f}  {held.second:>9.3f}  "
                f"{held.value:+.3f} [{held.interval.low:+.3f}, {held.interval.high:+.3f}]"
            )
        separated = sum(held.separates for held in apart.values())
        lines += [
            "",
            f"Both answer the same sentences, so the sentences are drawn again with both answers "
            f"({args.resamples:,} resamples, seed {args.seed}); the intervals are 95% percentile intervals.",
            f"An interval that contains 0 does not separate the two: {separated} of {len(apart)} splits separate them.",
            "",
        ]
        return "\n".join(lines)

    shown = {names[2]: f"majority class ({', '.join(sorted(set(majority.values())))})"}
    width = max(len(shown.get(name, name)) for name in names)
    lines = [
        "The test sentences of the paper's three splits, with ChatGPT's answers as its authors publish them",
        f"({published.REPOSITORY} at {published.COMMIT[:12]}, {published.FOLDER}/)",
        "",
        f"{'classifier':<{width}}  {'split':<6}  {'sentences':>9}  {'accuracy':<20}  {'weighted F1':<20}  unreadable",
    ]
    for name in names:
        for seed, result in scores[name].items():
            lines.append(
                f"{shown.get(name, name):<{width}}  {seed:<6}  {result.n:>9,}  "
                f"{_figure(result.accuracy, result.accuracy_interval)}  "
                f"{_figure(result.weighted_f1, result.weighted_f1_interval)}  {result.unreadable:>10}"
            )
    paper = published.PAPER_WEIGHTED_F1
    table = [
        (shown[names[2]], means[names[2]], None),
        ("rule-based", None, paper["rule-based"]),
        (names[0], means[names[0]], paper[published.MODEL]),
        (names[1], means[names[1]], None),
        ("RoBERTa-large, fine-tuned", None, paper["RoBERTa-large, fine-tuned"]),
    ]
    width = max(len("weighted F1, mean of the three splits"), *(len(name) for name, _, _ in table))
    lines += ["", f"{'weighted F1, mean of the three splits':<{width}}  {'here':>6}  {'paper':>6}"]
    for name, here, there in table:
        lines.append(
            f"{name:<{width}}  {(f'{here:.4f}' if here is not None else '-'):>6}  "
            f"{(f'{there:.4f}' if there is not None else '-'):>6}"
        )
    lines += [
        "",
        "Paper: Shah, Paturi and Chava (2023), Table 5, column Combined-S.",
        f"Split {home} is the one on Hugging Face: {len(pairs):,} of its {len(test):,} test sentences are in the "
        f"published file, {relabelled:,} of them with another label there.",
    ]
    if with_its_labels is not None and relabelled:
        lines.append(
            f"Against the Hugging Face labels, ChatGPT's answers on split {home} score "
            f"{_figure(with_its_labels.weighted_f1, with_its_labels.weighted_f1_interval)}."
        )
    lines += [
        f"Intervals: 95%; Wilson for accuracy, bootstrap percentile for F1 ({args.resamples:,} resamples, seed {args.seed}).",
        "Majority class: the most frequent label of each split's own test sentences.",
        "",
    ]
    return "\n".join(lines)


def render_table(rows: Sequence[Row]) -> list[str]:
    """One line per classifier: accuracy, macro F1, weighted F1, unreadable answers."""
    width = max(len("classifier"), *(len(row.name) for row in rows))
    lines = [f"{'classifier':<{width}}  {'accuracy':<20}  {'macro F1':<20}  {'weighted F1':<20}  unreadable"]
    for row in rows:
        result = row.score
        lines.append(
            f"{row.name:<{width}}  "
            f"{_figure(result.accuracy, result.accuracy_interval)}  "
            f"{_figure(result.macro_f1, result.macro_f1_interval)}  "
            f"{_figure(result.weighted_f1, result.weighted_f1_interval)}  "
            f"{result.unreadable:>10}"
        )
    return lines


def render_by_label(rows: Sequence[Row]) -> list[str]:
    """Per classifier and label: gold sentences, answers, precision, recall, F1."""
    width = max(len("classifier"), *(len(row.name) for row in rows))
    lines = [f"{'classifier':<{width}}  {'label':<8}  {'gold':>5}  {'answered':>8}  {'precision':>9}  {'recall':>6}  {'F1':>5}"]
    for row in rows:
        for label in LABELS:
            held = row.score.by_label[label]
            lines.append(
                f"{row.name:<{width}}  {label:<8}  {held.support:>5}  {held.predicted:>8}  "
                f"{held.precision:>9.3f}  {held.recall:>6.3f}  {held.f1:>5.3f}"
            )
    return lines


def _figure(value: float, interval: Interval) -> str:
    return f"{value:.3f} [{interval.low:.3f}, {interval.high:.3f}]"


def _label_counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{counts[label]:,} {label}" for label in LABELS)


#: Decimals of a figure in a results file. Six, where the commands' own JSON has four: a figure kept in a
#: file is printed again later to three decimals, and rounding twice must not move the last one.
STORED_DIGITS = 6


def _score_json(result: Score, digits: int = 4) -> dict[str, object]:
    return {
        "n": result.n,
        "unreadable": result.unreadable,
        "accuracy": _rounded(result.accuracy, digits),
        "accuracy_interval": _pair(result.accuracy_interval, digits),
        "macro_f1": _rounded(result.macro_f1, digits),
        "macro_f1_interval": _pair(result.macro_f1_interval, digits),
        "weighted_f1": _rounded(result.weighted_f1, digits),
        "weighted_f1_interval": _pair(result.weighted_f1_interval, digits),
        "by_label": {
            label: {
                "gold": held.support,
                "answered": held.predicted,
                "correct": held.correct,
                "precision": _rounded(held.precision, digits),
                "recall": _rounded(held.recall, digits),
                "f1": _rounded(held.f1, digits),
            }
            for label, held in result.by_label.items()
        },
    }


def _pair(interval: Interval, digits: int = 4) -> list[float]:
    return [_rounded(interval.low, digits), _rounded(interval.high, digits)]


def _rounded(value: float, digits: int = 4) -> float:
    return round(value, digits)


def _json(document: object) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


def _month(text: str) -> tuple[int, int]:
    try:
        return remembering.parse_month(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _positive(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _shown(path: Path) -> str:
    """A path as the reader would type it: with ``~`` for the home directory and ``/`` between parts."""
    try:
        return "~/" + path.relative_to(Path.home()).as_posix()
    except ValueError:
        return path.as_posix()


def _reader_gone(error: OSError, platform: str = sys.platform) -> bool:
    """Whether a failed write means that whoever read the output closed the pipe.

    Elsewhere that is a ``BrokenPipeError``; Windows reports it as an invalid
    argument.
    """
    return isinstance(error, BrokenPipeError) or (platform == "win32" and error.errno == errno.EINVAL)


if __name__ == "__main__":
    raise SystemExit(main())
