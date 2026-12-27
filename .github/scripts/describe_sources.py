"""Print what the dataset's two homes hold today.

The benchmark reads the sentences of Shah, Paturi and Chava (2023) where
their authors publish them: a dataset on Hugging Face and a repository on
GitHub. This script lists the files of both, with sizes and SHA-256, and for
every CSV file its columns, its number of rows and how often each label and
each year occurs. It prints no sentence: the data are under CC BY-NC 4.0 and
this log is public.

Run by the "Live data" workflow. Standard library only.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import sys
import urllib.request
from collections import Counter

HF_DATASET = "gtfintechlab/fomc_communication"
GITHUB_REPOSITORY = "gtfintechlab/fomc-hawkish-dovish"
AGENT = "fedspeak-bench live check (https://github.com/aalemoro/fedspeak-bench)"


def get(url: str, token: str | None = None) -> bytes:
    headers = {"User-Agent": AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as reply:
        return reply.read()


def describe_csv(name: str, body: bytes) -> None:
    text = body.decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    header, rows = rows[0], rows[1:]
    print(f"    columns: {header}")
    print(f"    rows: {len(rows)}")
    for position, column in enumerate(header):
        values = [row[position] for row in rows if position < len(row)]
        distinct = Counter(values)
        if len(distinct) <= 40:
            print(f"    {column or '(unnamed)'}: {dict(sorted(distinct.items()))}")
        else:
            lengths = sorted(len(value) for value in values)
            numeric = all(value.strip().lstrip("-").isdigit() for value in values)
            span = f", from {min(map(int, values))} to {max(map(int, values))}" if numeric else ""
            print(
                f"    {column or '(unnamed)'}: {len(distinct)} distinct values{span}; "
                f"length in characters {lengths[0]} to {lengths[-1]}, median {lengths[len(lengths) // 2]}"
            )
            if not numeric:
                # How the values begin, which tells a reply ("HAWKISH ...") from a sentence.
                openings = Counter(value.split()[0].strip(".,:;") if value.split() else "" for value in values)
                print(f"      first words: {dict(openings.most_common(12))}")
                print(f"      values of more than one line: {sum(chr(10) in value.strip() for value in values)}")


def hugging_face() -> None:
    print(f"== Hugging Face dataset {HF_DATASET}")
    info = json.loads(get(f"https://huggingface.co/api/datasets/{HF_DATASET}"))
    revision = info["sha"]
    print(f"revision: {revision}")
    print(f"last modified: {info.get('lastModified')}")
    print(f"card data: {json.dumps(info.get('cardData'), sort_keys=True)}")
    for sibling in info["siblings"]:
        name = sibling["rfilename"]
        body = get(f"https://huggingface.co/datasets/{HF_DATASET}/resolve/{revision}/{name}")
        print(f"  {hashlib.sha256(body).hexdigest()}  {len(body)} bytes  {name}")
        if name.endswith(".csv"):
            describe_csv(name, body)


def github() -> None:
    print(f"== GitHub repository {GITHUB_REPOSITORY}")
    token = os.environ.get("GITHUB_TOKEN")
    repository = json.loads(get(f"https://api.github.com/repos/{GITHUB_REPOSITORY}", token))
    branch = repository["default_branch"]
    print(f"default branch: {branch}; licence: {(repository.get('license') or {}).get('spdx_id')}")
    commit = json.loads(get(f"https://api.github.com/repos/{GITHUB_REPOSITORY}/commits/{branch}", token))
    print(f"head: {commit['sha']} of {commit['commit']['committer']['date']}")
    tree = json.loads(
        get(f"https://api.github.com/repos/{GITHUB_REPOSITORY}/git/trees/{commit['sha']}?recursive=1", token)
    )
    print(f"truncated listing: {tree.get('truncated')}")
    folders = Counter()
    for entry in tree["tree"]:
        if entry["type"] != "blob":
            continue
        folders[entry["path"].rsplit("/", 1)[0] if "/" in entry["path"] else "."] += 1
        if entry["path"].startswith(("training_data/", "look_ahead_bias/", "llm_prompt_test_labels/")):
            print(f"  {entry['size']:>9} bytes  {entry['path']}")
        # The answers of ChatGPT that the authors publish for the split-and-combined test sentences.
        if entry["path"].startswith("llm_prompt_test_labels/") and "split-combine" in entry["path"]:
            body = get(f"https://raw.githubusercontent.com/{GITHUB_REPOSITORY}/{commit['sha']}/{entry['path']}", token)
            print(f"  {hashlib.sha256(body).hexdigest()}  {len(body)} bytes  {entry['path']}")
            describe_csv(entry["path"], body)
    print("files per folder:")
    for folder, count in sorted(folders.items()):
        print(f"  {count:>5}  {folder}")


def main() -> int:
    failed = 0
    for source in (hugging_face, github):
        try:
            source()
        except Exception as error:  # report every source, then fail
            failed += 1
            print(f"::error::{source.__name__}: {type(error).__name__}: {error}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
