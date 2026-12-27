"""What the paper's authors publish beyond the dataset: ChatGPT's answers.

Shah, Paturi and Chava (2023) asked ChatGPT-3.5-Turbo, without examples, to
label every test sentence of each of their three random splits, and keep
its replies in their repository on GitHub
(``llm_prompt_test_labels/chatgpt_lab-manual-split-combine_<seed>.csv`` for
the "Combined-S" data): one row per test sentence with the human label, the
sentence and the reply.

These files do two things here. They let one published figure be recomputed
instead of copied: the weighted F1 of zero-shot ChatGPT, 0.5868 as a mean of
the three splits in the paper's Table 5. And, because each file carries the
test sentences of its split with their labels, they let the baselines be
scored on the same three splits and averaged the way the paper averages.

Like the dataset, the files are downloaded on first use at one fixed commit,
checked against recorded checksums and never stored in this repository.
"""

from __future__ import annotations

import csv
import io
import os
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

from . import data
from .data import DataError, Opener, Sentence
from .labels import label_of

REPOSITORY = "gtfintechlab/fomc-hawkish-dovish"
COMMIT = "98646987452b326507479cf641571b33814bb73f"
FOLDER = "llm_prompt_test_labels"
MODEL = "ChatGPT-3.5-Turbo, zero-shot"

#: Seed of the split -> (file name, rows, SHA-256), as listed on 27 December 2026.
FILES: dict[int, tuple[str, int, str]] = {
    5768: (
        "chatgpt_lab-manual-split-combine_5768.csv",
        496,
        "af18836a0aa6d55496d9e7bb7a4867c4562180bd6c28d2c8bb44f56edf3e6e5d",
    ),
    78516: (
        "chatgpt_lab-manual-split-combine_78516.csv",
        496,
        "85ef13aa2d93e4769f7b5b610561374a1583046a1735b2edede6726c1ad1c883",
    ),
    944601: (
        "chatgpt_lab-manual-split-combine_944601.csv",
        496,
        "55a29e96a287112ff87b4115ad55474d6a99b7b000d1dbcc9c9129f99fd13f08",
    ),
}
SEEDS = tuple(FILES)

#: The split that the Hugging Face dataset holds as train.csv and test.csv.
HUGGING_FACE_SEED = 944601

#: Weighted F1 in Table 5 of the paper, column "Combined-S": means of the three splits.
PAPER_WEIGHTED_F1 = {
    "rule-based": 0.5165,
    MODEL: 0.5868,
    "RoBERTa-large, fine-tuned": 0.7113,
}


@dataclass(frozen=True)
class PublishedAnswer:
    """One row of a published file: a test sentence, its human label, ChatGPT's reply."""

    seed: int
    row: int
    text: str
    label: str
    reply: str


def address(seed: int) -> str:
    """Where the file of the split ``seed`` is downloaded from."""
    return f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{FOLDER}/{_file(seed)[0]}"


def cached_path(seed: int, cache_dir: str | os.PathLike[str]) -> Path:
    """Where it is kept: ``<cache>/<repository>/<commit>/<folder>/<name>``."""
    return Path(cache_dir) / REPOSITORY / COMMIT / FOLDER / _file(seed)[0]


def load(
    seed: int,
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    offline: bool = False,
    refresh: bool = False,
    opener: Opener | None = None,
) -> list[PublishedAnswer]:
    """The rows of the split ``seed``, in the order of the file."""
    _, expected, digest = _file(seed)
    path = cached_path(seed, data.default_cache_dir() if cache_dir is None else cache_dir)
    data.fetch_file(address(seed), path, digest, offline=offline, refresh=refresh, opener=opener)
    answers = parse(path.read_bytes().decode("utf-8-sig"), seed, str(path))
    if len(answers) != expected:
        raise DataError(f"{path} has {len(answers)} rows, expected {expected}")
    return answers


def parse(text: str, seed: int, name: str = "the file") -> list[PublishedAnswer]:
    """Read a file with the columns ``true_label``, ``original_sent`` and ``text_output``."""
    reader = csv.DictReader(io.StringIO(text, newline=""))
    columns = reader.fieldnames or []
    for needed in ("true_label", "original_sent", "text_output"):
        if needed not in columns:
            raise DataError(f"{name} has no column '{needed}' (columns: {', '.join(columns) or 'none'})")
    answers = []
    for row, fields in enumerate(reader):
        try:
            label = label_of(fields["true_label"])
        except ValueError as error:
            raise DataError(f"{name}, row {row + 1}: {error}") from error
        answers.append(PublishedAnswer(seed, row, (fields["original_sent"] or "").strip(), label, fields["text_output"] or ""))
    if not answers:
        raise DataError(f"{name} has no rows")
    return answers


def match(
    sentences: list[Sentence], answers: list[PublishedAnswer]
) -> tuple[list[tuple[Sentence, PublishedAnswer]], list[Sentence]]:
    """Pair each sentence with the published row that holds the same text.

    Texts are compared with runs of white space taken as one space. A text
    that occurs twice on both sides is paired in the order of the files.
    Returns the pairs and the sentences for which no row was found.
    """
    waiting: dict[str, deque[PublishedAnswer]] = defaultdict(deque)
    for answer in answers:
        waiting[_plain(answer.text)].append(answer)
    pairs, missing = [], []
    for sentence in sentences:
        rows = waiting.get(_plain(sentence.text))
        if rows:
            pairs.append((sentence, rows.popleft()))
        else:
            missing.append(sentence)
    return pairs, missing


def _plain(text: str) -> str:
    return " ".join(text.split())


def _file(seed: int) -> tuple[str, int, str]:
    try:
        return FILES[seed]
    except KeyError:
        raise DataError(f"no split with seed {seed!r} (there are: {', '.join(map(str, FILES))})") from None
