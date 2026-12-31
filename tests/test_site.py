"""The page written by ``fedspeak-bench site``: its figures are the commands' figures, and it loads nothing."""

import copy
import json
import re
from html.parser import HTMLParser

import pytest

from fedspeak_bench import decisions, remembering, results, site
from fedspeak_bench.cli import _shown, main

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"}


class Node:
    def __init__(self, tag, attributes, parent=None):
        self.tag, self.attributes, self.parent = tag, attributes, parent
        self.children, self.parts = [], []

    @property
    def classes(self):
        return (self.attributes.get("class") or "").split()

    def all(self, tag, cls=None):
        found = []
        for child in self.children:
            if child.tag == tag and (cls is None or cls in child.classes):
                found.append(child)
            found += child.all(tag, cls)
        return found

    def one(self, tag, cls=None):
        (found,) = self.all(tag, cls)
        return found

    @property
    def text(self):
        return " ".join("".join(part if isinstance(part, str) else " " + part.text + " " for part in self.parts).split())


class Tree(HTMLParser):
    """The page as a tree; an element closed out of order is an error, as it is not for a browser."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("document", {})
        self.at = self.root

    def handle_starttag(self, tag, attrs):
        node = Node(tag, dict(attrs), self.at)
        self.at.children.append(node)
        self.at.parts.append(node)
        if tag not in VOID:
            self.at = node

    def handle_endtag(self, tag):
        assert self.at.tag == tag, f"</{tag}> closes <{self.at.tag}>"
        self.at = self.at.parent

    def handle_data(self, data):
        self.at.parts.append(data)


def read(text):
    tree = Tree()
    tree.feed(text)
    tree.close()
    assert tree.at is tree.root, f"<{tree.at.tag}> is never closed"
    return tree.root


def printed(capsys, *arguments):
    assert main(list(arguments)) == 0
    return capsys.readouterr().out


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    folder = tmp_path_factory.mktemp("site")
    assert main(["site", str(folder)]) == 0
    return folder


@pytest.fixture(scope="module")
def page(written):
    return read((written / "index.html").read_text(encoding="utf-8"))


def test_the_command_says_what_it_wrote(tmp_path, capsys):
    folder = tmp_path / "not" / "there" / "yet"
    assert printed(capsys, "site", str(folder)).splitlines() == [
        f"wrote {_shown(folder / name)}" for name in ("index.html", *site.DATA)
    ]
    assert sorted(path.name for path in folder.iterdir()) == sorted(["index.html", *site.DATA])


def test_the_documents_beside_the_page_are_what_the_commands_print(written, capsys):
    for name, command in {
        "leaderboard.json": ["leaderboard", "--json"],
        "by-wording.json": ["leaderboard", "--by-wording", "--json"],
        "recalled.json": ["recalled", "--json"],
        "decisions.json": ["decisions", "--json"],
    }.items():
        assert (written / name).read_text(encoding="utf-8") == printed(capsys, *command), name


def test_the_same_results_give_the_same_bytes(written, tmp_path):
    assert main(["site", str(tmp_path)]) == 0
    for name in ("index.html", *site.DATA):
        again = (tmp_path / name).read_bytes()
        assert again == (written / name).read_bytes(), name
        assert b"\r" not in again, name


def test_a_file_where_the_folder_should_be_is_refused(tmp_path, capsys):
    path = tmp_path / "site"
    path.write_text("in the way")
    assert main(["site", str(path)]) == 1
    assert "is a file: site needs a folder to write into" in capsys.readouterr().err
    assert path.read_text() == "in the way"


def test_the_page_is_a_whole_document_that_loads_nothing(written, page):
    text = (written / "index.html").read_text(encoding="utf-8")
    assert text.startswith("<!DOCTYPE html>\n") and text.endswith("</html>\n")
    for tag in ("script", "img", "iframe", "object", "embed", "video", "audio", "source", "base", "form"):
        assert page.all(tag) == [], tag
    # The one link element is the tab's icon, and that is inside the page.
    assert [link.attributes["href"].split(",")[0] for link in page.all("link")] == ["data:image/svg+xml"]
    style = page.one("style").text
    assert "url(" not in style and "@import" not in style
    for node in page.all("a"):
        href = node.attributes["href"]
        assert href.startswith("https://") or href in site.DATA, href
    for name in re.findall(r"\s(on\w+|src|srcset|poster|background|action|ping)=", text):
        raise AssertionError(f"{name}= in the page")


def test_the_table_by_wording_is_the_command_s(page, capsys):
    turned = json.loads(printed(capsys, "leaderboard", "--by-wording", "--json"))["tables"][0]
    by_wording = next(one for one in page.all("table", "figures") if one.one("thead").text.startswith("classifier paper"))
    rows = by_wording.one("tbody").all("tr")
    assert len(rows) == len(turned["rows"]) == 10
    for row, expected in zip(rows, turned["rows"]):
        cells = [cell.text for cell in row.children]
        assert cells[0] == str(expected["rank"]) and cells[1] == expected["classifier"]
        figures = expected["weighted_f1"]
        assert cells[2:-2] == [f"{figures[name]:.3f}" if name in figures else "–" for name in turned["wordings"]]
        assert cells[-2] == f"{expected['mean']:.3f}"


def test_every_line_of_the_leaderboard_is_in_the_page_with_its_interval(page, capsys):
    rows = json.loads(printed(capsys, "leaderboard", "--json"))["tables"][0]["rows"]
    table = next(one for one in page.all("table", "figures") if "against the word list" in one.one("thead").text)
    lines = table.one("tbody").all("tr")
    assert len(lines) == len(rows) == 34
    for line, expected in zip(lines, rows):
        cells = [cell.text for cell in line.children]
        score = expected["score"]
        low, high = score["weighted_f1_interval"]
        assert cells[4] == f"{score['weighted_f1']:.3f} {low:.3f} to {high:.3f}"
        assert cells[6] == " / ".join(str(score["by_label"][label]["answered"]) for label in ("dovish", "hawkish", "neutral"))
        if "against_word_list" in expected:
            assert cells[5].startswith(("+", "−")) and f"{abs(expected['against_word_list']['difference']):.3f}" in cells[5]
        else:
            assert cells[5] == "–"


def marks(path):
    """How many marks a path draws, and how many of them at each height."""
    heights = re.findall(r"M[\d.]+,[\d.]+h[\d.]+v([\d.]+)h-[\d.]+z", path.attributes["d"])
    assert len(heights) == path.attributes["d"].count("M")
    return heights


def test_the_chart_of_decisions_draws_every_answer_and_counts_the_right_ones(page, capsys):
    recalled = json.loads(printed(capsys, "recalled", "--json"))["tables"][0]
    table = decisions.load()
    chart = page.all("section")[0].one("svg", "chart")
    rows = chart.all("g", "row")
    record, others = rows[0], rows[1:]
    assert "record" in record.classes and len(others) == len(recalled["rows"]) == 18

    # What was decided: one tall mark a decision, in the three colours.
    drawn = {path.attributes["class"]: marks(path) for path in record.all("path")}
    assert {name: len(found) for name, found in drawn.items()} == {"raise": 53, "hold": 180, "lower": 40}
    assert {height for found in drawn.values() for height in found} == {"12"}

    by_right: dict[int, int] = {}
    for row in others:
        heights = [height for path in row.all("path") for height in marks(path)]
        assert len(heights) == len(table) == 273
        right = int(row.one("text", "count").text)
        assert heights.count("12") == right  # a tall mark is a right answer, and only that
        unread = [path for path in row.all("path") if path.attributes["class"] == "unread"]
        assert heights.count("3") == sum(len(marks(path)) for path in unread)
        by_right[right] = by_right.get(right, 0) + 1
    expected: dict[int, int] = {}
    for row in recalled["rows"]:
        expected[row["score"]["decision"]["right"]] = expected.get(row["score"]["decision"]["right"], 0) + 1
    assert by_right == expected


def test_a_row_of_the_chart_is_what_that_model_answered(page):
    documents = {
        (held["classifier"]["name"], held["classifier"]["prompt"]["name"]): held
        for held in results.load_all(None, "remembering")
    }
    chart = page.all("section")[0].one("svg", "chart")
    model = None
    seen = 0
    for row in chart.all("g", "row")[3:]:
        labels = [text for text in row.all("text", "label")]
        if len(labels) == 2:
            model = labels[0].text
        question = labels[-1].text
        held = documents[(model, question)]
        drawn = {path.attributes["class"]: len(marks(path)) for path in row.all("path")}
        said = {"raise": held["answers"].count("r"), "hold": held["answers"].count("h"), "lower": held["answers"].count("l"), "unread": held["answers"].count("?")}
        assert drawn == {name: count for name, count in said.items() if count}, (model, question)
        # The end of the training data is marked where the publisher states one, and nowhere else.
        assert len(row.all("rect", "cutoff")) == (1 if remembering.stated_cutoff(model) else 0), model
        seen += 1
    assert seen == len(documents) == 16


def test_the_table_of_decisions_is_the_command_s(page, capsys):
    recalled = json.loads(printed(capsys, "recalled", "--json"))["tables"][0]
    table = next(one for one in page.all("table", "figures") if "decision right" in one.one("thead").text)
    lines = table.one("tbody").all("tr")
    assert len(lines) == len(recalled["rows"])
    for line, expected in zip(lines, recalled["rows"]):
        cells = [cell.text for cell in line.children]
        score = expected["score"]
        low, high = score["decision"]["interval"]
        assert cells[0] == str(expected["rank"])
        assert cells[2] == f"{score['decision']['right']} {score['decision']['share']:.3f} {low:.3f} to {high:.3f}"
        assert cells[3] == f"{score['decision_and_size']['right']} {score['decision_and_size']['share']:.3f}"
        assert cells[4] == f"{score['balanced']:.3f}"
        assert cells[5:8] == [f"{score['by_decision'][action]['right']} of {score['by_decision'][action]['n']}" for action in ("raise", "hold", "lower")]
        assert cells[9] == (str(score["unreadable"]) if "classifier" in expected else "–")
        assert ("floor" in line.classes) == ("classifier" not in expected)


def test_the_sentences_above_the_charts_count_what_the_tables_hold(page, capsys):
    reading, remembered = (section.one("p", "lead").text for section in page.all("section")[1::-1])
    rows = json.loads(printed(capsys, "leaderboard", "--json"))["tables"][0]["rows"]
    compared = [row["against_word_list"] for row in rows if "against_word_list" in row]
    above = sum(one["difference"] > 0 for one in compared)
    apart = [one for one in compared if one["separates"]]
    assert (len(compared), above, len(apart), sum(one["difference"] > 0 for one in apart)) == (32, 2, 26, 0)
    assert "Of the 32 lines of a model, 2 score above the word list." in reading
    assert "none is above it by more than the 95% interval of the difference, 26 are below it by more than that, and for 6 the interval includes zero." in reading
    assert "the word list (cbdiff 0.1.0) scores 0.608 and the majority class (neutral) scores 0.331" in reading
    assert remembered == (
        "Two answers need no model: always “hold” is right for 180 and the meeting before is right for 206 of the "
        "273 decisions. Of the 16 lines of a model, none has more than 180; the highest, gemma3:1b asked the plain "
        "question, has 180."
    )


def arguments(capsys):
    table = decisions.load()
    recalled = json.loads(printed(capsys, "recalled", "--json"))
    given = {
        'always "hold"': remembering.always_hold(table),
        "the meeting before": remembering.same_as_before(table, table),
    }
    for held in results.load_all(None, "remembering"):
        given[f"{held['classifier']['name']}, {held['classifier']['prompt']['name']}"] = remembering.decode(held["answers"], held["sizes"])
    return dict(
        leaderboard=json.loads(printed(capsys, "leaderboard", "--json")),
        by_wording=json.loads(printed(capsys, "leaderboard", "--by-wording", "--json")),
        recalled=recalled,
        table=table,
        given=given,
        version="0.0.0",
    )


def test_names_from_results_files_are_written_as_text(capsys):
    held = arguments(capsys)
    nasty = '<script>alert("x")</script> & co'
    held = copy.deepcopy(held)
    for row in held["leaderboard"]["tables"][0]["rows"]:
        if row["classifier"]["name"] == "gemma3:4b":
            row["classifier"]["name"] = nasty
    for row in held["by_wording"]["tables"][0]["rows"]:
        if row["classifier"] == "gemma3:4b":
            row["classifier"] = nasty
    for row in held["recalled"]["tables"][0]["rows"]:
        if row.get("classifier", {}).get("name") == "gemma3:4b":
            row["classifier"]["name"] = nasty
    text = site.page(**held)
    assert "<script" not in text
    assert "&lt;script&gt;alert(&quot;x&quot;)&lt;/script&gt; &amp; co" in text
    assert read(text).all("script") == []


def test_a_page_with_no_results_is_still_a_page(capsys):
    text = site.page(leaderboard={"tables": []}, by_wording={"tables": []}, recalled={"tables": []}, table=decisions.load(), given={}, version="0.0.0")
    page = read(text)
    assert [section.attributes["id"] for section in page.all("section")] == ["about"]
    assert "No model has been asked yet." in page.one("p", "standfirst").text


def test_the_page_carries_no_date_of_its_own_and_says_what_it_must(page):
    text = page.one("body").text
    assert "not investment advice" in text
    assert "CC BY-NC 4.0" in text and "Board of Governors of the Federal Reserve System" in text
    assert text.rstrip().endswith("Built with AI assistance.")
    assert page.one("html").attributes == {"lang": "en"}
    assert len(page.all("h1")) == 1 and [title.text for title in page.all("h2")] == [
        "Asked what the Committee decided, with a date and no text",
        "Asked whether a sentence is hawkish, dovish or neutral",
        "What to make of this, and what not",
    ]
    for chart in page.all("svg", "chart"):
        assert chart.attributes["role"] == "img" and chart.all("title") and chart.all("desc")


def test_the_chart_of_reading_puts_each_score_where_the_scale_says(page, capsys):
    turned = json.loads(printed(capsys, "leaderboard", "--by-wording", "--json"))["tables"][0]
    models = [row for row in turned["rows"] if set(row["weighted_f1"]) != {"none"}]
    chart = page.all("section")[1].one("svg", "chart")
    rows = chart.all("g", "row")
    assert [row.one("text", "label").text for row in rows] == [row["classifier"] for row in models]
    ticks = {tick.text: float(tick.attributes["x"]) for tick in chart.all("text", "tick") if re.fullmatch(r"\d\.\d", tick.text)}
    zero, unit = ticks["0.0"], (ticks["0.5"] - ticks["0.0"]) / 0.5

    def at(value):
        return pytest.approx(zero + unit * value, abs=0.2)

    for row, expected in zip(rows, models):
        dots = row.all("circle", "dot")
        figures = expected["weighted_f1"]
        assert len(dots) == len(figures) == 4
        # One open dot, at the score in the paper's wording; the others at the other scores.
        (paper,) = [dot for dot in dots if "open" in dot.classes]
        assert float(paper.attributes["cx"]) == at(figures["paper"])
        assert sorted(float(dot.attributes["cx"]) for dot in dots) == [at(value) for value in sorted(figures.values())]
        assert float(row.one("rect", "mean").attributes["x"]) + 1 == at(expected["mean"])
        line = row.one("line", "range")
        assert (float(line.attributes["x1"]), float(line.attributes["x2"])) == (at(expected["lowest"]), at(expected["highest"]))
        assert row.one("text", "count").text == f"{expected['mean']:.3f}"
    # A line for each classifier that needs no model, at its score.
    floors = [row for row in turned["rows"] if set(row["weighted_f1"]) == {"none"}]
    assert sorted(float(line.attributes["x1"]) for line in chart.all("line", "floor")) == [at(row["mean"]) for row in sorted(floors, key=lambda row: row["mean"])]


def test_the_line_of_the_target_follows_the_table(page):
    table = decisions.load()
    chart = page.all("section")[0].one("svg", "chart")
    points = [tuple(float(part) for part in point.split(",")) for point in chart.one("polyline", "path").attributes["points"].split()]
    assert len(points) == 2 * len(table)
    ticks = {tick.text: float(tick.attributes["y"]) - 4 for tick in chart.all("text", "tick") if tick.text.endswith("%")}
    zero, unit = ticks["0%"], (ticks["0%"] - ticks["6%"]) / 6
    for decision, (left, right) in zip(table, zip(points[::2], points[1::2])):
        assert left[1] == right[1] == pytest.approx(zero - unit * site._level(decision), abs=0.2)
        assert right[0] > left[0]
    assert site._level(table[-1]) == 4.125 and site._level(table[0]) == 3.25


def test_the_lines_that_need_no_model_are_set_apart_in_every_table(page):
    for table in page.all("table", "figures"):
        for line in table.one("tbody").all("tr"):
            name = line.one("th").text
            needs_none = name.startswith(("word list", "majority class", "always", "the meeting before"))
            assert ("floor" in line.classes) == needs_none, name
