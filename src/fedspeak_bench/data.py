"""The labelled sentences, read from where their authors publish them.

The sentences are those of Shah, Paturi and Chava (2023), "Trillion Dollar
Words: A New Financial Dataset, Task & Market Analysis" (ACL 2023): 2,480
sentences from FOMC meeting minutes, press conferences and speeches of 1996
to 2022, each labelled dovish, hawkish or neutral by two annotators. The
authors publish them under CC BY-NC 4.0 as the Hugging Face dataset
``gtfintechlab/fomc_communication``: a ``train.csv`` of 1,984 rows and a
``test.csv`` of 496 rows, the split of seed 944601 of the paper's
"Combined-S" data.

Nothing of the dataset is stored in this repository. The two files are
downloaded on first use at one fixed revision, checked against the SHA-256
recorded here and kept in a cache directory on the reader's machine.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from . import __version__
from .labels import label_of

DATASET = "gtfintechlab/fomc_communication"
REVISION = "6b0283f55f0005a6d38d49f271d795c21fccc1a3"
HOME = f"https://huggingface.co/datasets/{DATASET}"
LICENCE = "CC BY-NC 4.0"
CITATION = (
    "Shah, Agam, Suvan Paturi, and Sudheer Chava (2023). Trillion Dollar Words: A New Financial "
    "Dataset, Task & Market Analysis. Proceedings of the 61st Annual Meeting of the Association for "
    "Computational Linguistics (Volume 1: Long Papers), 6664-6679. doi:10.18653/v1/2023.acl-long.368"
)

#: Split name -> (file name, rows, SHA-256), as listed on 27 December 2026.
FILES: dict[str, tuple[str, int, str]] = {
    "train": ("train.csv", 1984, "3c9ec066b7bbdedc60d553b48e74ae6ca36715b5de2f9000a82e76e909bd76b7"),
    "test": ("test.csv", 496, "c4b6a660a3cd67f940f59b1b77fc4d2f1b99e56c94eaf54b9298a37647ecfbac"),
}
SPLITS = tuple(FILES)
COLUMNS = ("index", "sentence", "year", "label", "orig_index")

Opener = Callable[[str], bytes]


class DataError(Exception):
    """The sentences could not be had, or are not what was expected."""


@dataclass(frozen=True)
class Sentence:
    """One labelled sentence.

    ``split`` and ``row`` (the position in its file, from 0) identify it. The
    files' own ``index`` column does not: it restarts for each of the three
    kinds of document, so the same number occurs up to three times.
    """

    split: str
    row: int
    text: str
    label: str
    year: int | None

    @property
    def id(self) -> str:
        return f"{self.split}:{self.row}"


def default_cache_dir() -> Path:
    """``$FEDSPEAK_BENCH_CACHE_DIR``, else ``$XDG_CACHE_HOME/fedspeak-bench``, else ``~/.cache/fedspeak-bench``."""
    chosen = os.environ.get("FEDSPEAK_BENCH_CACHE_DIR")
    if chosen:
        return Path(chosen)
    base = os.environ.get("XDG_CACHE_HOME")
    if base:
        return Path(base) / "fedspeak-bench"
    return Path.home() / ".cache" / "fedspeak-bench"


def address(split: str) -> str:
    """Where the file of ``split`` is downloaded from."""
    return f"{HOME}/resolve/{REVISION}/{_file(split)[0]}"


def cached_path(split: str, cache_dir: str | os.PathLike[str]) -> Path:
    """Where the file of ``split`` is kept: ``<cache>/<dataset>/<revision>/<name>``."""
    return Path(cache_dir) / DATASET / REVISION / _file(split)[0]


def fetch(
    split: str,
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    offline: bool = False,
    refresh: bool = False,
    opener: Opener | None = None,
) -> Path:
    """The path of the file of ``split`` in the cache, downloading it if needed.

    A file whose SHA-256 is not the recorded one is never kept, and a cached
    file that no longer matches is refused: the scores are only comparable
    when everybody reads the same rows.
    """
    name, _, digest = _file(split)
    path = cached_path(split, default_cache_dir() if cache_dir is None else cache_dir)
    return fetch_file(address(split), path, digest, offline=offline, refresh=refresh, opener=opener)


def fetch_file(
    url: str,
    path: Path,
    digest: str,
    *,
    offline: bool = False,
    refresh: bool = False,
    opener: Opener | None = None,
) -> Path:
    """``path``, after downloading ``url`` to it unless it is there already.

    The file is kept only if its SHA-256 is ``digest``; a file at ``path``
    with another checksum is refused.
    """
    if path.exists() and not refresh:
        found = hashlib.sha256(path.read_bytes()).hexdigest()
        if found != digest:
            raise DataError(
                f"{path} is not the file this version was written for "
                f"(SHA-256 {found[:16]}..., expected {digest[:16]}...). Delete it, or run with --refresh."
            )
        return path
    if offline:
        raise DataError(
            f"{path.name} is not in the cache at {path.parent} (run `fedspeak-bench fetch` once, online)"
        )
    try:
        body = (opener or _download)(url)
    except OSError as error:
        raise DataError(f"could not download {url}: {error}") from error
    found = hashlib.sha256(body).hexdigest()
    if found != digest:
        raise DataError(
            f"{url} returned {len(body)} bytes with SHA-256 {found[:16]}..., expected {digest[:16]}.... Nothing was kept."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_bytes(body)
    partial.replace(path)
    return path


def load(
    split: str,
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    offline: bool = False,
    refresh: bool = False,
    opener: Opener | None = None,
) -> list[Sentence]:
    """The sentences of ``split`` ("train" or "test"), in the order of the file."""
    path = fetch(split, cache_dir, offline=offline, refresh=refresh, opener=opener)
    sentences = read_csv(path, split)
    expected = _file(split)[1]
    if len(sentences) != expected:
        raise DataError(f"{path} has {len(sentences)} rows, expected {expected}")
    return sentences


def read_csv(path: str | os.PathLike[str], split: str | None = None) -> list[Sentence]:
    """Read a file in the dataset's format: at least the columns ``sentence`` and ``label``.

    ``label`` is 0, 1 or 2 (dovish, hawkish, neutral) or the word itself;
    ``year`` is optional. ``split`` names the rows; by default it is the
    file's name without its extension.
    """
    path = Path(path)
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except OSError as error:
        raise DataError(f"could not read {path}: {error.strerror or error}") from error
    except UnicodeDecodeError as error:
        raise DataError(f"{path} is not UTF-8 text") from error
    return parse_csv(text, split or path.stem, str(path))


def parse_csv(text: str, split: str, name: str = "the file") -> list[Sentence]:
    reader = csv.DictReader(io.StringIO(text, newline=""))
    columns = reader.fieldnames or []
    for needed in ("sentence", "label"):
        if needed not in columns:
            raise DataError(f"{name} has no column '{needed}' (columns: {', '.join(columns) or 'none'})")
    sentences = []
    for row, fields in enumerate(reader):
        line = f"{name}, row {row + 1}"
        sentence = (fields["sentence"] or "").strip()
        if not sentence:
            raise DataError(f"{line}: empty sentence")
        try:
            label = label_of(fields["label"])
        except ValueError as error:
            raise DataError(f"{line}: {error}") from error
        year = (fields.get("year") or "").strip()
        if year and not year.isdigit():
            raise DataError(f"{line}: year is not a number: {year!r}")
        sentences.append(Sentence(split, row, sentence, label, int(year) if year else None))
    if not sentences:
        raise DataError(f"{name} has no rows")
    return sentences


def sample() -> list[Sentence]:
    """The 24 sentences that ship with the package, to try the commands without the dataset.

    They were written for this project in the manner of FOMC communications
    and labelled by the paper's definitions. They are not part of the
    dataset, and a score on them says nothing about a classifier.
    """
    from importlib import resources

    text = resources.files(__package__).joinpath("sample.csv").read_bytes().decode("utf-8")
    return parse_csv(text, "sample", "sample.csv")


def count_labels(sentences: Iterable[Sentence]) -> dict[str, int]:
    """How many sentences carry each label, in the labels' own order."""
    from .labels import LABELS

    counts = dict.fromkeys(LABELS, 0)
    for sentence in sentences:
        counts[sentence.label] += 1
    return counts


def _file(split: str) -> tuple[str, int, str]:
    try:
        return FILES[split]
    except KeyError:
        raise DataError(f"no split named {split!r} (there are: {', '.join(FILES)})") from None


#: Seconds to wait before the second and the third attempt of a download.
PAUSES = (2.0, 6.0)
#: Statuses that say "not now" and not "no": too many requests, or the server's own trouble.
_PASSING = frozenset({429, 500, 502, 503, 504})


def _download(url: str) -> bytes:
    """The body at ``url``. A refusal that may pass is tried again, twice, after a pause."""
    request = urllib.request.Request(
        url, headers={"User-Agent": f"fedspeak-bench/{__version__} (+https://github.com/aalemoro/fedspeak-bench)"}
    )
    for pause in (*PAUSES, None):
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                return reply.read()
        except urllib.error.HTTPError as error:
            if pause is None or error.code not in _PASSING:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if pause is None:
                raise
        time.sleep(pause)
    raise AssertionError("unreachable")  # pragma: no cover
