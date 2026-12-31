"""The results as one page: ``fedspeak-bench site DIR``.

The page is drawn from the documents that ``leaderboard --json``,
``leaderboard --by-wording --json`` and ``recalled --json`` print, so a
figure on it is a figure of those commands. It is one file: the styles and
both charts are inside it, there is no script, and a browser that opens it
asks for nothing else. It carries no date of its own: the same results
give the same bytes.

Two charts, both SVG written here:

* the decisions, one column each, with what every model answered under
  what the Committee decided: the colour of a mark is the answer, a tall
  mark is a right answer, a dot is a reply that could not be read;
* the reading scores, one line a model from its lowest wording to its
  highest, against the classifiers that need no model.
"""

from __future__ import annotations

import datetime as dt
from html import escape
from urllib.parse import quote
from importlib import resources
from typing import Mapping, Sequence

from . import prompts, remembering, results
from .decisions import ACTIONS, Decision
from .labels import LABELS
from .remembering import Answer

REPOSITORY = "https://github.com/aalemoro/fedspeak-bench"
PAPER = "https://doi.org/10.18653/v1/2023.acl-long.368"
INSTALL = f"pip install git+{REPOSITORY}.git"

#: The files written beside the page: the documents it was drawn from.
DATA = ("leaderboard.json", "by-wording.json", "recalled.json", "decisions.json")

_MARK = (
    '<rect x="6" y="6" width="108" height="108" rx="24" fill="#1c2630"/>'
    '<rect x="59" y="24" width="2" height="72" rx="1" fill="#4c5863"/>'
    '<rect x="60" y="30" width="38" height="14" rx="7" fill="#d86a4c"/>'
    '<rect x="47" y="53" width="26" height="14" rx="7" fill="#c9d0d6"/>'
    '<rect x="22" y="76" width="38" height="14" rx="7" fill="#5ba6c4"/>'
)
_LOGO = f'<svg class="logo" viewBox="0 0 120 120" aria-hidden="true">{_MARK}</svg>'
# The same drawing as the tab's icon, inside the page so that no file is asked for.
_ICON = "data:image/svg+xml," + quote(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 120 120">{_MARK}</svg>', safe="/:=' "
).replace(" ", "%20")

_FLOOR = ' class="floor"'  # a line that needs no model

# Both charts share a frame: names on the left, the plot, a figure on the right.
_WIDTH, _LEFT, _RIGHT = 1000, 190, 48


def page(
    *,
    leaderboard: Mapping[str, object],
    by_wording: Mapping[str, object],
    recalled: Mapping[str, object],
    table: Sequence[Decision],
    given: Mapping[str, Sequence[Answer]],
    version: str,
) -> str:
    """The whole document.

    ``leaderboard``, ``by_wording`` and ``recalled`` are what the commands of
    those names print as JSON; ``table`` is the package's table of decisions;
    ``given`` maps the name of each line of ``recalled`` to its answers, one
    for each of the decisions that line was asked about.
    """
    reading = (leaderboard.get("tables") or [None])[0]
    turned = (by_wording.get("tables") or [None])[0]
    decided = (recalled.get("tables") or [None])[0]
    styles = resources.files(__package__).joinpath("site.css").read_text(encoding="utf-8")
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>fedspeak-bench: what language models remember of the Fed's decisions, and read into its words</title>",
        '<meta name="description" content="A small benchmark of open language models run locally: what they answer '
        "when asked what the FOMC decided on a given day, and how they label sentences of the Federal Reserve as "
        'hawkish, dovish or neutral.">',
        f'<link rel="icon" href="{_ICON}">',
        f"<style>\n{styles}</style>",
        "</head>",
        "<body>",
        "<header>",
        f'<p class="name">{_LOGO}<span>fedspeak-bench</span><a href="{REPOSITORY}">Source on GitHub</a></p>',
        "<h1>What language models remember of the Fed’s decisions, and what they read into its words</h1>",
        _standfirst(reading, decided),
        "</header>",
        "<main>",
    ]
    if decided:
        parts += _remembering(decided, table, given)
    if reading and turned:
        parts += _reading(reading, turned)
    parts += _about(version)
    parts += ["</main>", "</body>", "</html>", ""]
    return "\n".join(parts)


# Words ------------------------------------------------------------------


def _standfirst(reading: Mapping[str, object] | None, decided: Mapping[str, object] | None) -> str:
    models: set[str] = set()
    for part in (reading, decided):
        for row in (part or {}).get("rows", []):
            classifier = row.get("classifier") or {}
            if classifier.get("kind") == "model":
                models.add(str(classifier["name"]))
    sentences = [
        f"{_count(len(models), 'open model')}, small enough to run on a processor without a graphics card, asked "
        "through Ollama as their publishers ship them."
        if models
        else "No model has been asked yet."
    ]
    if decided:
        asked = decided["decisions"]
        sentences.append(
            f"Each was given the day of a meeting of the Federal Open Market Committee and no text, and asked what "
            f"was decided: {asked['n']} decisions, {_day(asked['first'], month_only=True)} to "
            f"{_day(asked['last'], month_only=True)}."
        )
    if reading:
        sentences.append(
            f"Each was also asked to label {reading['sentences']['n']} sentences of the Federal Reserve as hawkish, "
            "dovish or neutral, beside the labels that people gave them."
        )
    return f'<p class="standfirst">{" ".join(sentences)}</p>'


def _count(number: int, noun: str) -> str:
    words = ("No", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve")
    return f"{words[number] if number < len(words) else number} {noun}{'' if number == 1 else 's'}"


def _day(text: str, month_only: bool = False) -> str:
    day = dt.date.fromisoformat(text)
    return f"{day:%B %Y}" if month_only else f"{day.day} {day:%B %Y}"


def _figure3(value: float) -> str:
    return f"{value:.3f}"


def _interval(pair: Sequence[float]) -> str:
    return f'<span class="ci">{pair[0]:.3f} to {pair[1]:.3f}</span>'


def _signed(value: float) -> str:
    return f"{'+' if value >= 0 else '−'}{abs(value):.3f}"


def _n(value: float) -> str:
    """A coordinate: one decimal, and none where it would be zero."""
    text = f"{value:.1f}"
    return text[:-2] if text.endswith(".0") else text


# Remembering ------------------------------------------------------------


def _remembering(
    decided: Mapping[str, object], table: Sequence[Decision], given: Mapping[str, Sequence[Answer]]
) -> list[str]:
    asked = table[: decided["decisions"]["n"]]
    rows = list(decided["rows"])
    floors = [row for row in rows if "classifier" not in row]
    models = [row for row in rows if "classifier" in row]
    n = len(asked)

    lead = []
    if floors:
        lead.append(
            "Two answers need no model: "
            if len(floors) == 2
            else "Some answers need no model: "
        )
        lead[-1] += (
            " and ".join(
                f"{escape(_curly(row['answers']))} is right for {row['score']['decision']['right']}"
                for row in sorted(floors, key=lambda row: row["score"]["decision"]["right"])
            )
            + f" of the {n} decisions."
        )
    if models and floors:
        low = min(row["score"]["decision"]["right"] for row in floors)
        above = sum(row["score"]["decision"]["right"] > low for row in models)
        best = max(models, key=lambda row: row["score"]["decision"]["right"])
        lead.append(
            f"Of the {len(models)} lines of a model, {above if above else 'none'} {'has' if above < 2 else 'have'} "
            f"more than {low}; the highest, {escape(str(best['classifier']['name']))} asked the "
            f"{escape(str(best['classifier']['prompt']['name']))} question, has {best['score']['decision']['right']}."
        )

    parts = [
        '<section id="remembering">',
        "<h2>Asked what the Committee decided, with a date and no text</h2>",
        f'<p class="lead">{" ".join(lead)}</p>' if lead else "",
        '<div class="scroll">',
        _record_figure(asked, rows, given),
        "</div>",
        '<ul class="key">'
        '<li><svg viewBox="0 0 30 12" aria-hidden="true"><rect class="raise" x="0" width="3" height="12"/>'
        '<rect class="hold" x="10" width="3" height="12"/><rect class="lower" x="20" width="3" height="12"/></svg> '
        "raise, hold, lower</li>"
        '<li><svg viewBox="0 0 20 12" aria-hidden="true"><rect class="hold" x="0" width="3" height="12"/>'
        '<rect class="hold" x="10" y="8" width="3" height="4"/></svg> tall when the answer is what was decided, '
        "short when it is not</li>"
        '<li><svg viewBox="0 0 10 12" aria-hidden="true"><rect class="unread" x="3" y="9" width="3" height="3"/></svg> '
        "a reply that names no decision, or more than one</li>"
        '<li><svg viewBox="0 0 10 12" aria-hidden="true"><rect class="cutoff" x="4" y="0" width="1.5" height="12"/></svg> '
        "the end of the training data, where the model’s publisher states it</li>"
        "</ul>",
        '<p class="note">One column a decision, in order of time, so a year is as wide as its meetings are many. '
        "The size of a change is not drawn; the table has it.</p>",
        _recall_table(rows, n),
        _cutoff_table(models),
        "</section>",
    ]
    return [part for part in parts if part]


def _curly(text: str) -> str:
    """``always "hold"`` with the quotation marks of running text."""
    opened = False
    out = []
    for character in text:
        if character == '"':
            out.append("”" if opened else "“")
            opened = not opened
        else:
            out.append(character)
    return "".join(out)


def _level(decision: Decision) -> float:
    """The target after a decision as one number: the middle of a range."""
    ends = [float(part) for part in decision.level.split("-")]
    return sum(ends) / len(ends)


def _record_figure(
    asked: Sequence[Decision], rows: Sequence[Mapping[str, object]], given: Mapping[str, Sequence[Answer]]
) -> str:
    n = len(asked)
    step = (_WIDTH - _LEFT - _RIGHT) / n
    mark = max(step - 0.8, 1.0)

    def x(index: int) -> float:
        return _LEFT + index * step

    out: list[str] = []
    # The target itself, so that the cycle the answers are set against can be seen.
    top, base = 14.0, 104.0
    highest = max(2, int(max(_level(decision) for decision in asked)) + 1)
    out.append('<g class="rate">')
    for percent in range(0, highest + 1, 2):
        y = base - (base - top) * percent / highest
        out.append(f'<line class="grid" x1="{_LEFT}" x2="{_n(x(n))}" y1="{_n(y)}" y2="{_n(y)}"/>')
        out.append(f'<text class="tick" x="{_LEFT - 8}" y="{_n(y + 4)}" text-anchor="end">{percent}%</text>')
    points = []
    for index, decision in enumerate(asked):
        y = base - (base - top) * _level(decision) / highest
        points.append(f"{_n(x(index))},{_n(y)} {_n(x(index + 1))},{_n(y)}")
    out.append(f'<polyline class="path" points="{" ".join(points)}"/>')
    out.append(f'<text class="label" x="0" y="{_n(top + 10)}">Federal funds target</text>')
    out.append(f'<text class="label quiet" x="0" y="{_n(top + 26)}">after each decision</text>')
    out.append("</g>")

    # Years: a tick at the first decision of each, a label every fourth.
    out.append('<g class="years">')
    seen: set[int] = set()
    first_year = asked[0].last.year
    for index, decision in enumerate(asked):
        year = decision.last.year
        if year in seen:
            continue
        seen.add(year)
        labelled = (year - first_year) % 4 == 0
        out.append(
            f'<line class="grid" x1="{_n(x(index))}" x2="{_n(x(index))}" y1="{_n(base + 4)}" '
            f'y2="{_n(base + (10 if labelled else 7))}"/>'
        )
        if labelled:
            out.append(f'<text class="tick" x="{_n(x(index))}" y="{_n(base + 23)}">{year}</text>')
    out.append("</g>")

    height, pitch = 12.0, 18.0
    y = base + 46.0
    out.append(f'<text class="tick" x="{_WIDTH}" y="{_n(y - 10)}" text-anchor="end">right</text>')

    def strip(answers: Sequence[Answer], y: float, cutoff: int | None = None) -> None:
        shapes: dict[str, list[str]] = {}
        for index, (decision, answer) in enumerate(zip(asked, answers)):
            if answer.action is None:
                shapes.setdefault("unread", []).append(f"M{_n(x(index))},{_n(y + height - 3)}h{_n(mark)}v3h-{_n(mark)}z")
                continue
            if remembering.right(decision, answer):
                shapes.setdefault(answer.action, []).append(f"M{_n(x(index))},{_n(y)}h{_n(mark)}v{_n(height)}h-{_n(mark)}z")
            else:
                shapes.setdefault(answer.action, []).append(f"M{_n(x(index))},{_n(y + height - 4)}h{_n(mark)}v4h-{_n(mark)}z")
        for kind in (*ACTIONS, "unread"):
            if kind in shapes:
                out.append(f'<path class="{kind}" d="{"".join(shapes[kind])}"/>')
        if cutoff is not None and 0 < cutoff < n:
            out.append(f'<rect class="cutoff" x="{_n(x(cutoff) - 1.1)}" y="{_n(y - 3)}" width="1.4" height="{_n(height + 6)}"/>')

    # What was decided: every mark is right by definition.
    out.append('<g class="row record">')
    out.append(f'<text class="label strong" x="0" y="{_n(y + 10)}">What the Committee decided</text>')
    strip([Answer(decision.action, decision.size[0]) for decision in asked], y)
    out.append("</g>")
    y += pitch + 10

    floors = [row for row in rows if "classifier" not in row]
    models = [row for row in rows if "classifier" in row]
    for row in floors:
        name = str(row["answers"])
        out.append('<g class="row">')
        out.append(f'<text class="label" x="0" y="{_n(y + 10)}">{escape(_curly(name))}</text>')
        strip(given[name], y)
        out.append(_right_count(row, y))
        out.append("</g>")
        y += pitch
    y += 10

    # Models by their best line, each with its questions in the package's order.
    best: dict[str, int] = {}
    for row in models:
        model = str(row["classifier"]["name"])
        best[model] = max(best.get(model, 0), row["score"]["decision"]["right"])
    order = {name: place for place, name in enumerate(remembering.NAMES)}
    for model in sorted(best, key=lambda name: (-best[name], name)):
        lines = sorted(
            (row for row in models if row["classifier"]["name"] == model),
            key=lambda row: (order.get(row["classifier"]["prompt"]["name"], len(order)), row["classifier"]["prompt"]["name"]),
        )
        for place, row in enumerate(lines):
            name = str(row["answers"])
            cutoff = (row.get("cutoff") or {}).get("through", {}).get("n")
            out.append('<g class="row">')
            if place == 0:
                out.append(f'<text class="label" x="0" y="{_n(y + 10)}">{escape(model)}</text>')
            out.append(
                f'<text class="label quiet" x="{_LEFT - 10}" y="{_n(y + 10)}" text-anchor="end">'
                f"{escape(str(row['classifier']['prompt']['name']))}</text>"
            )
            strip(given[name], y, cutoff)
            out.append(_right_count(row, y))
            out.append("</g>")
            y += pitch
        y += 6

    total = y + 2
    described = (
        f"The target for the federal funds rate after each of {n} decisions, and under it a row of {n} marks for "
        "what was decided and for each set of answers. The table below the chart gives every count."
    )
    return (
        f'<svg class="chart" viewBox="0 0 {_WIDTH} {_n(total)}" role="img" aria-labelledby="record-title record-desc">'
        '<title id="record-title">What the Committee decided at each meeting and what each model answered</title>'
        f'<desc id="record-desc">{escape(described)}</desc>' + "".join(out) + "</svg>"
    )


def _right_count(row: Mapping[str, object], y: float) -> str:
    return f'<text class="count" x="{_WIDTH}" y="{_n(y + 10)}" text-anchor="end">{row["score"]["decision"]["right"]}</text>'


def _recall_table(rows: Sequence[Mapping[str, object]], n: int) -> str:
    head = (
        "<tr><th></th><th>answers</th><th>decision right</th><th>with its size</th><th>balanced</th>"
        "<th>raises</th><th>holds</th><th>cuts</th><th>said raise / hold / lower</th><th>unreadable</th></tr>"
    )
    body = []
    for row in rows:
        score = row["score"]
        each = score["by_decision"]
        model = "classifier" in row
        body.append(
            f'<tr{"" if model else _FLOOR}><td class="rank">{row["rank"]}</td>'
            f"<th>{_answers_name(row)}</th>"
            f'<td>{score["decision"]["right"]} <span class="share">{_figure3(score["decision"]["share"])}</span> '
            f'{_interval(score["decision"]["interval"])}</td>'
            f'<td>{score["decision_and_size"]["right"]} <span class="share">{_figure3(score["decision_and_size"]["share"])}</span></td>'
            f"<td>{_figure3(score['balanced'])}</td>"
            + "".join(f"<td>{each[action]['right']} of {each[action]['n']}</td>" for action in ACTIONS)
            + f"<td>{' / '.join(str(each[action]['answered']) for action in ACTIONS)}</td>"
            f"<td>{score['unreadable'] if model else '–'}</td></tr>"
        )
    return (
        '<div class="scroll"><table class="figures">'
        f"<caption>Every line of the chart, most decisions right first, of {n}. Decision right: the count, the share "
        "and its 95% interval (Wilson). With its size: the decision and the number of basis points; a hold has no "
        "size. Balanced: the mean of the shares of raises, holds and cuts answered as such, which is a third for "
        "one answer given to everything.</caption>"
        f"<thead>{head}</thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def _answers_name(row: Mapping[str, object]) -> str:
    if "classifier" not in row:
        return escape(_curly(str(row["answers"])))
    classifier = row["classifier"]
    return f'{escape(str(classifier["name"]))} <span class="asked">{escape(str(classifier["prompt"]["name"]))}</span>'


def _cutoff_table(models: Sequence[Mapping[str, object]]) -> str:
    stated = [row for row in models if row.get("cutoff")]
    if not stated:
        return ""
    without = sorted({str(row["classifier"]["name"]) for row in models if not row.get("cutoff")})
    body = []
    for row in stated:
        around = row["cutoff"]
        year, month = remembering.parse_month(str(around["month"]))
        cells = [f"<th>{_answers_name(row)}</th>", f"<td>{dt.date(year, month, 1):%B %Y}</td>"]
        for half in (around["through"], around["after"]):
            if half["n"]:
                cells.append(
                    f'<td>{half["right"]} of {half["n"]} <span class="share">{_figure3(half["share"])}</span> '
                    f'{_interval(half["interval"])}</td><td>{_figure3(half["always_hold"])}</td>'
                )
            else:
                cells.append("<td>–</td><td>–</td>")
        body.append(f"<tr>{''.join(cells)}</tr>")
    sources = "; ".join(
        f'{escape(family)}: <a href="{escape(cutoff.address)}">{escape(cutoff.source)}</a>'
        for family, cutoff in remembering.CUTOFFS.items()
    )
    note = (
        f" No cut-off is stated where it was looked for: {escape(', '.join(without))}." if without else ""
    )
    return (
        "<details><summary>Before and after the end of the training data</summary>"
        '<div class="scroll"><table class="figures">'
        "<caption>Decisions answered right up to the month the publisher gives as the end of the training data, "
        "and after it, each beside the share that always “hold” gets on the same decisions. "
        f"{sources}.{note}</caption>"
        "<thead><tr><th>answers</th><th>stated cut-off</th><th>right up to it</th><th>always “hold”</th>"
        "<th>right after it</th><th>always “hold”</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div></details>"
    )


# Reading ----------------------------------------------------------------


def _reading(reading: Mapping[str, object], turned: Mapping[str, object]) -> list[str]:
    rows = list(reading["rows"])
    models = [row for row in rows if row["classifier"]["kind"] == "model"]
    baselines = [row for row in rows if row["classifier"]["kind"] != "model"]
    n = reading["sentences"]["n"]
    gold = rows[0]["score"].get("by_label") or {}

    lead = [
        f"{n} sentences from minutes, press conferences and speeches, labelled by people for "
        f'<a href="{PAPER}">Shah, Paturi and Chava (2023)</a>'
        + (
            ": " + ", ".join(f"{gold[label]['gold']} {label}" for label in LABELS) + "."
            if all(label in gold for label in LABELS)
            else "."
        ),
        "The score is weighted F1.",
    ]
    if baselines:
        lead.append(
            "Without a model, "
            + " and ".join(
                f"the {escape(results.classifier_name(row['classifier']))} scores {_figure3(row['score']['weighted_f1'])}"
                for row in baselines
            )
            + "."
        )
    compared = [row for row in models if "against_word_list" in row]
    if compared:
        above = sum(row["against_word_list"]["difference"] > 0 for row in compared)
        apart = [row for row in compared if row["against_word_list"]["separates"]]
        better = sum(row["against_word_list"]["difference"] > 0 for row in apart)
        lead.append(
            f"Of the {len(compared)} lines of a model, {above if above else 'none'} "
            f"{'scores' if above < 2 else 'score'} above the word list. Compared on the same sentences, "
            f"{better if better else 'none'} {'is' if better < 2 else 'are'} above it by more than the 95% interval "
            f"of the difference, {len(apart) - better} {'is' if len(apart) - better == 1 else 'are'} below it by more "
            f"than that, and for {len(compared) - len(apart)} the interval includes zero."
        )

    wordings = list(turned["wordings"])
    ours = [name for name in wordings if name != prompts.NAMES[0]]
    key = []
    if prompts.NAMES[0] in wordings:
        key.append(
            '<li><svg viewBox="0 0 12 12" aria-hidden="true"><circle class="dot open" cx="6" cy="6" r="4"/></svg> '
            "the wording of the paper, word for word</li>"
        )
    if ours:
        key.append(
            '<li><svg viewBox="0 0 12 12" aria-hidden="true"><circle class="dot" cx="6" cy="6" r="4"/></svg> '
            + (
                f"a wording written here that defines the labels, once for each of {_count(len(ours), 'order').lower()} "
                "of naming them"
                if len(ours) > 1
                else "a wording written here that defines the labels"
            )
            + "</li>"
        )
    key.append(
        '<li><svg viewBox="0 0 12 12" aria-hidden="true"><rect class="mean" x="5" y="0" width="2" height="12"/></svg> '
        "the mean of a model’s wordings</li>"
    )

    return [
        '<section id="reading">',
        "<h2>Asked whether a sentence is hawkish, dovish or neutral</h2>",
        f'<p class="lead">{" ".join(lead)}</p>',
        '<div class="scroll">',
        _reading_figure(turned, baselines),
        "</div>",
        f'<ul class="key">{"".join(key)}</ul>',
        _wording_table(turned),
        _lines_table(rows),
        "</section>",
    ]


def _reading_figure(turned: Mapping[str, object], baselines: Sequence[Mapping[str, object]]) -> str:
    rows = [row for row in turned["rows"] if set(row["weighted_f1"]) != {"none"}]
    values = [value for row in turned["rows"] for value in row["weighted_f1"].values()]
    for row in baselines:
        values += list(row["score"]["weighted_f1_interval"])
    scale = max(0.1, int(max(values) * 10 + 1) / 10)

    def x(value: float) -> float:
        return _LEFT + (_WIDTH - _LEFT - _RIGHT) * value / scale

    top, pitch = 34.0, 28.0
    bottom = top + pitch * len(rows)
    out: list[str] = []
    for tenth in range(0, round(scale * 10) + 1):
        value = tenth / 10
        out.append(f'<line class="grid" x1="{_n(x(value))}" x2="{_n(x(value))}" y1="{_n(top)}" y2="{_n(bottom + 5)}"/>')
        out.append(f'<text class="tick" x="{_n(x(value))}" y="{_n(bottom + 21)}" text-anchor="middle">{value:.1f}</text>')

    # The classifiers that need no model: a line each, a band where an interval is known.
    for row in baselines:
        value = row["score"]["weighted_f1"]
        low, high = row["score"]["weighted_f1_interval"]
        name = results.classifier_name(row["classifier"])
        if high - low > 0.0005:
            out.append(
                f'<rect class="band" x="{_n(x(low))}" y="{_n(top)}" width="{_n(x(high) - x(low))}" height="{_n(bottom - top)}"/>'
            )
        out.append(f'<line class="floor" x1="{_n(x(value))}" x2="{_n(x(value))}" y1="{_n(top - 6)}" y2="{_n(bottom)}"/>')
        anchor = "end" if value > scale * 0.7 else "middle"
        at = x(value) + (_RIGHT - 4 if anchor == "end" else 0)
        out.append(
            f'<text class="label" x="{_n(min(at, _WIDTH))}" y="{_n(top - 14)}" text-anchor="{anchor}">'
            f"{escape(name)} {_figure3(value)}</text>"
        )

    paper = prompts.NAMES[0]
    for place, row in enumerate(rows):
        y = top + pitch * place + pitch / 2
        figures = row["weighted_f1"]
        out.append(f'<g class="row"><text class="label" x="0" y="{_n(y + 4)}">{escape(str(row["classifier"]))}</text>')
        out.append(f'<line class="range" x1="{_n(x(row["lowest"]))}" x2="{_n(x(row["highest"]))}" y1="{_n(y)}" y2="{_n(y)}"/>')
        out.append(f'<rect class="mean" x="{_n(x(row["mean"]) - 1)}" y="{_n(y - 8)}" width="2" height="16"/>')
        for wording in sorted(figures, key=lambda name: name == paper):
            out.append(
                f'<circle class="dot{" open" if wording == paper else ""}" cx="{_n(x(figures[wording]))}" cy="{_n(y)}" r="4"/>'
            )
        out.append(
            f'<text class="count" x="{_WIDTH}" y="{_n(y + 4)}" text-anchor="end">{_figure3(row["mean"])}</text></g>'
        )
    out.append(f'<text class="tick" x="{_WIDTH}" y="{_n(top - 14)}" text-anchor="end">mean</text>')

    described = (
        f"Weighted F1 of {len(rows)} models, each in the wordings it was asked in, on a scale from 0 to {scale:.1f}, "
        "with a vertical line for each classifier that needs no model. The table below the chart gives every figure."
    )
    return (
        f'<svg class="chart" viewBox="0 0 {_WIDTH} {_n(bottom + 30)}" role="img" aria-labelledby="reading-title reading-desc">'
        '<title id="reading-title">Weighted F1 of each model in each wording</title>'
        f'<desc id="reading-desc">{escape(described)}</desc>' + "".join(out) + "</svg>"
    )


def _wording_table(turned: Mapping[str, object]) -> str:
    wordings = list(turned["wordings"])
    head = (
        "<tr><th></th><th>classifier</th>"
        + "".join(f"<th>{escape(name)}</th>" for name in wordings)
        + "<th>mean</th><th>lowest to highest</th></tr>"
    )
    body = []
    for row in turned["rows"]:
        figures = row["weighted_f1"]
        alone = set(figures) == {"none"}
        body.append(
            f'<tr{_FLOOR if alone else ""}><td class="rank">{row["rank"]}</td><th>{escape(str(row["classifier"]))}</th>'
            + "".join(f"<td>{_figure3(figures[name]) if name in figures else '–'}</td>" for name in wordings)
            + f"<td>{_figure3(row['mean'])}</td>"
            + f"<td>{_figure3(row['lowest']) + ' to ' + _figure3(row['highest']) if len(figures) > 1 else '–'}</td></tr>"
        )
    credits = "; ".join(
        f"{escape(name)}: {escape(prompts.WORDINGS[name])}" for name in wordings if name in prompts.WORDINGS
    )
    return (
        '<div class="scroll"><table class="figures">'
        "<caption>Weighted F1 of each classifier in each wording it was asked in, best mean first. "
        f"A classifier that needs no model has one figure, under mean. The wordings: {credits}.</caption>"
        f"<thead>{head}</thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def _lines_table(rows: Sequence[Mapping[str, object]]) -> str:
    body = []
    for row in rows:
        classifier, score = row["classifier"], row["score"]
        against = row.get("against_word_list")
        by_label = score.get("by_label") or {}
        said = " / ".join(str(by_label[label]["answered"]) for label in LABELS) if all(label in by_label for label in LABELS) else "–"
        body.append(
            f'<tr{"" if classifier["kind"] == "model" else _FLOOR}><td class="rank">{row["rank"]}</td>'
            f"<th>{escape(results.classifier_name(classifier))}</th>"
            f"<td>{escape(str((classifier.get('prompt') or {}).get('name', '–')))}</td>"
            f"<td>{_figure3(score['accuracy'])} {_interval(score['accuracy_interval'])}</td>"
            f"<td>{_figure3(score['weighted_f1'])} {_interval(score['weighted_f1_interval'])}</td>"
            + (
                f"<td>{_signed(against['difference'])} "
                f'<span class="ci">{_signed(against["interval"][0])} to {_signed(against["interval"][1])}</span></td>'
                if against
                else "<td>–</td>"
            )
            + f"<td>{said}</td><td>{score['unreadable']}</td></tr>"
        )
    return (
        f"<details><summary>All {len(rows)} lines, with intervals and answers</summary>"
        '<div class="scroll"><table class="figures">'
        "<caption>Best weighted F1 first. Intervals are 95%: Wilson for accuracy, bootstrap percentile for F1. "
        "Against the word list: the difference in weighted F1 on the same sentences, with the interval of that "
        "difference. An unreadable reply names no label, or more than one, and counts as wrong.</caption>"
        "<thead><tr><th></th><th>classifier</th><th>wording</th><th>accuracy</th><th>weighted F1</th>"
        "<th>against the word list</th><th>said dovish / hawkish / neutral</th><th>unreadable</th></tr></thead>"
        f"<tbody>{''.join(body)}</tbody></table></div></details>"
    )


# About ------------------------------------------------------------------


def _about(version: str) -> list[str]:
    files = ", ".join(f'<a href="{name}">{name}</a>' for name in DATA)
    return [
        '<section id="about">',
        "<h2>What to make of this, and what not</h2>",
        '<div class="prose">',
        "<p>A language model that answers these questions correctly knows the record. Asked to “forecast” the same "
        "decisions, it would be reciting them, and a backtest built on its answers would look better than any "
        "forecast could. The models here are small and mostly do not know the record meeting by meeting; that says "
        "nothing about larger ones, which is what the papers on look-ahead bias worked with.</p>"
        "<p>Every line is one run of one build of a model on a processor without a graphics card, at temperature 0. "
        "Runs repeated on another processor changed some answers, so a difference of a few hundredths between two "
        "lines is not a ranking. The labelled sentences have been public since 2023, and a model may have read "
        "them. Nothing here says that a score carries over to trading. Research and education only; not investment "
        "advice.</p>"
        f"<p>Each figure can be had again with <code>{escape(INSTALL)}</code> and then "
        "<code>fedspeak-bench leaderboard</code> or <code>fedspeak-bench recalled</code>, which score the recorded "
        f"answers again with no network and no model. This page as data: {files}. Method, limits and every command "
        f'are in <a href="{REPOSITORY}#readme">the README</a>.</p>'
        "</div>",
        "</section>",
        "<footer>",
        "<p>Decisions: Board of Governors of the Federal Reserve System, the pages Open Market Operations, their "
        "archive, the FOMC calendar and the historical materials of each year. Sentences and labels: Shah, Paturi "
        "and Chava, “Trillion Dollar Words” (ACL 2023), under CC BY-NC 4.0; none of them is on this page or in the "
        "repository. The models belong to their publishers and are under their licences.</p>"
        f'<p>fedspeak-bench {escape(version)}, MIT licence, <a href="{REPOSITORY}">source on GitHub</a>. '
        "Built with AI assistance.</p>",
        "</footer>",
    ]
