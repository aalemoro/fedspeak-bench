"""Check what `fedspeak-bench site DIR` wrote: a whole page that loads nothing, and the documents beside it.

Run by the workflows after the command:

    python .github/scripts/check_page.py site

It prints the page's title, how many charts, tables and lines it holds, its
size and the start of its SHA-256, which is the same wherever the same
results are written. It fails when the page is not a complete document,
closes an element out of order, holds an element or an attribute that
would make a browser fetch something, has a link that leads nowhere, has
no chart or no table, or when a document beside it is not JSON.
"""

from __future__ import annotations

import hashlib
import json
import sys
from html.parser import HTMLParser
from pathlib import Path

_VOID = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"})
_FETCHING_TAGS = frozenset({"script", "img", "iframe", "object", "embed", "video", "audio", "source", "base", "form"})
_FETCHING_ATTRIBUTES = frozenset({"src", "srcset", "poster", "data", "background", "action", "ping"})


class _Page(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.problems: list[str] = []
        self.title = ""
        self.style = ""
        self.charts = self.tables = self.lines = self.links_out = 0
        self.ids: set[str] = set()
        self.anchors: set[str] = set()
        self.files: set[str] = set()
        self._open: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if tag in _FETCHING_TAGS:
            self.problems.append(f"<{tag}> in the page")
        for name in attributes:
            if name in _FETCHING_ATTRIBUTES or name.startswith("on"):
                self.problems.append(f"<{tag} {name}=...> in the page")
        if "id" in attributes:
            self.ids.add(attributes["id"] or "")
        if tag == "svg" and "chart" in classes:
            self.charts += 1
        if tag == "table":
            self.tables += 1
        if tag == "tr" and "tbody" in self._open:
            self.lines += 1
        href = attributes.get("href")
        if href is not None:
            if tag == "link":
                # The tab's icon, and only as a drawing held in the page itself.
                if attributes.get("rel") != "icon" or not href.startswith("data:image/svg+xml,"):
                    self.problems.append(f"<link rel={attributes.get('rel')!r}> to {href[:40]!r}")
            elif tag != "a":
                self.problems.append(f"<{tag} href=...> in the page")
            elif href.startswith("#"):
                self.anchors.add(href[1:])
            elif href.startswith("https://"):
                self.links_out += 1
            elif ":" in href or href.startswith("/") or "\\" in href:
                self.problems.append(f"a link to {href!r}")
            else:
                self.files.add(href)
        if tag not in _VOID:
            self._open.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self._open or self._open[-1] != tag:
            self.problems.append(f"</{tag}> closes <{self._open[-1] if self._open else 'nothing'}>")
            return
        self._open.pop()

    def handle_data(self, data: str) -> None:
        if self._open[-2:] == ["head", "title"]:
            self.title += data
        if self._open and self._open[-1] == "style":
            self.style += data

    def close(self) -> None:
        super().close()
        if self._open:
            self.problems.append(f"<{self._open[-1]}> is never closed")


def check(directory: Path) -> list[str]:
    """What is wrong with the site in ``directory``; nothing when it is as it should be."""
    path = directory / "index.html"
    if not path.is_file():
        return [f"{path}: not there"]
    data = path.read_bytes()
    if b"\r" in data:
        return [f"{path}: line ends are not the same on every system"]
    text = data.decode("utf-8")
    page = _Page()
    page.feed(text)
    page.close()
    problems = page.problems
    if not text.startswith("<!DOCTYPE html>\n") or not text.endswith("</html>\n"):
        problems.append("not a whole document")
    if "url(" in page.style or "@import" in page.style:
        problems.append("the styles refer to another file")
    if not page.charts:
        problems.append("no chart")
    if not page.tables or not page.lines:
        problems.append("no table, or a table with no line")
    for anchor in sorted(page.anchors - page.ids):
        problems.append(f"a link to #{anchor}, which is not in the page")
    for name in sorted(page.files):
        beside = directory / name
        if not beside.is_file():
            problems.append(f"a link to {name!r}, which is not there")
            continue
        try:
            json.loads(beside.read_bytes().decode("utf-8"))
        except ValueError as error:
            problems.append(f"{name} is not JSON: {error}")
    if not problems:
        print(
            f"{path.as_posix()}: {page.title.strip()!r}, {page.charts} charts, {page.tables} tables with "
            f"{page.lines} lines, {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()[:16]}, "
            f"{len(page.files)} documents beside it, {page.links_out} links out, nothing loaded"
        )
    return [f"{path.as_posix()}: {problem}" for problem in problems]


def main(arguments: list[str]) -> int:
    if len(arguments) != 1:
        sys.stderr.write("usage: python .github/scripts/check_page.py DIRECTORY\n")
        return 2
    problems = check(Path(arguments[0]))
    for problem in problems:
        print(problem)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
