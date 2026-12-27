"""The ``fedspeak-bench`` command."""

from __future__ import annotations

import argparse
import errno
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from . import __version__
from . import data
from .baselines import MajorityClass, WordList, word_list_identity
from .data import DataError, Sentence
from .labels import LABELS
from .metrics import Interval, Score, score


@dataclass(frozen=True)
class Row:
    """A classifier and its score, as one line of a table."""

    name: str
    score: Score


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 2
    try:
        text = args.run(args)
    except DataError as error:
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
    source = baselines.add_mutually_exclusive_group()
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
    _add_cache_options(baselines)
    baselines.add_argument("--by-label", action="store_true", help="add precision, recall and F1 of each label")
    baselines.add_argument(
        "--resamples", type=_positive, default=2000, metavar="N", help="bootstrap resamples (default: 2000)"
    )
    baselines.add_argument("--seed", type=int, default=0, metavar="N", help="seed of the bootstrap (default: 0)")
    baselines.add_argument("--json", action="store_true", help="print JSON instead of text")
    baselines.set_defaults(run=_baselines)
    return parser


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
    if args.json:
        return _json(
            {
                "dataset": data.DATASET,
                "revision": data.REVISION,
                "licence": data.LICENCE,
                "citation": data.CITATION,
                "splits": splits,
            }
        )
    lines = [f"{data.DATASET} at revision {data.REVISION[:12]}", ""]
    for split, held in splits.items():
        years = f", {held['years'][0]} to {held['years'][1]}" if held["years"] else ""
        lines.append(f"{split:<6}{held['sentences']:>6,} sentences: {_label_counts(held['labels'])}{years}")
        lines.append(f"      {_shown(Path(held['file']))}")
        lines.append(f"      SHA-256 {held['sha256']} (as recorded)")
    lines += [
        "",
        f"Licence: {data.LICENCE}. Non-commercial use only; credit the authors:",
        data.CITATION,
        "",
    ]
    return "\n".join(lines)


def _baselines(args: argparse.Namespace) -> str:
    if args.sample:
        sentences = data.sample()
        described = f"{len(sentences):,} sample sentences written for fedspeak-bench (not from the dataset)"
        reference, basis = sentences, "these same sentences"
        source = {"sample": True}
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

    majority = MajorityClass.of(sentence.label for sentence in reference)
    word_list = WordList()
    identity = word_list_identity()
    settings = dict(resamples=args.resamples, seed=args.seed)
    rows = [
        Row(
            f"majority class ({majority.label})",
            score(((sentence.label, majority.classify(sentence.text)) for sentence in sentences), **settings),
        ),
        Row(
            f"word list (cbdiff {identity['cbdiff']})",
            score(((sentence.label, word_list.classify(sentence.text)) for sentence in sentences), **settings),
        ),
    ]
    # Sentences in which the list knows no phrase: answered neutral for want of anything to count.
    silent = sum(not word_list.phrases(sentence.text) for sentence in sentences)
    counts = data.count_labels(sentences)

    if args.json:
        return _json(
            {
                "sentences": {**source, "n": len(sentences), "labels": counts},
                "classifiers": [
                    {"name": "majority class", "label": majority.label, "learnt_from": basis, **_score_json(rows[0].score)},
                    {"name": "word list", **identity, "without_phrases": silent, **_score_json(rows[1].score)},
                ],
                "intervals": {
                    "level": rows[0].score.level,
                    "accuracy": "Wilson",
                    "f1": "bootstrap percentile",
                    "resamples": args.resamples,
                    "seed": args.seed,
                },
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


def _score_json(result: Score) -> dict[str, object]:
    return {
        "n": result.n,
        "unreadable": result.unreadable,
        "accuracy": _rounded(result.accuracy),
        "accuracy_interval": _pair(result.accuracy_interval),
        "macro_f1": _rounded(result.macro_f1),
        "macro_f1_interval": _pair(result.macro_f1_interval),
        "weighted_f1": _rounded(result.weighted_f1),
        "weighted_f1_interval": _pair(result.weighted_f1_interval),
        "by_label": {
            label: {
                "gold": held.support,
                "answered": held.predicted,
                "correct": held.correct,
                "precision": _rounded(held.precision),
                "recall": _rounded(held.recall),
                "f1": _rounded(held.f1),
            }
            for label, held in result.by_label.items()
        },
    }


def _pair(interval: Interval) -> list[float]:
    return [_rounded(interval.low), _rounded(interval.high)]


def _rounded(value: float) -> float:
    return round(value, 4)


def _json(document: object) -> str:
    return json.dumps(document, indent=2, ensure_ascii=False) + "\n"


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
