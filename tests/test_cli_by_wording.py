import json

import pytest

from fedspeak_bench import results
from fedspeak_bench.cli import _shown, main


def held(name, wording, f1, kind="model", answers="ddhhnnnn", **more):
    classifier = {"kind": kind, "name": name, **more}
    if wording:
        classifier["prompt"] = {"name": wording, "sha256": "cd" * 32}
    return {
        "schema": 1,
        "task": "reading",
        "classifier": classifier,
        "sentences": {"dataset": "gtfintechlab/fomc_communication", "revision": "6b0283f", "split": "test", "n": 8, "of": 8},
        "answers": answers,
        "score": {
            "n": 8, "unreadable": 0,
            "accuracy": 0.5, "accuracy_interval": [0.15, 0.85],
            "macro_f1": 0.4, "macro_f1_interval": [0.1, 0.8],
            "weighted_f1": f1, "weighted_f1_interval": [0.1, 0.8],
            "by_label": {
                "dovish": {"gold": 2}, "hawkish": {"gold": 3}, "neutral": {"gold": 3},
            },
        },
    }


@pytest.fixture
def folder(tmp_path):
    for document in (
        held("small:1b", "paper", 0.2),
        held("small:1b", "definitions", 0.5),
        held("small:1b", "definitions-nhd", 0.35),
        held("large:7b", "definitions", 0.6),
        held("large:7b", "paper", 0.62),
        held("large:7b", "my-own", 0.1),
        held("word list", "", 0.45, kind="baseline", cbdiff="0.1.0"),
        held("steady:2b", "paper", 0.44),
    ):
        results.write(tmp_path, document)
    return tmp_path


def test_a_line_a_classifier_and_a_column_a_wording(folder, capsys):
    assert main(["leaderboard", "--results", str(folder), "--by-wording"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "8 sentences, the test split of gtfintechlab/fomc_communication: 2 dovish, 3 hawkish, 3 neutral"
    # The package's wordings in the package's order, then a wording of the reader's own.
    assert lines[2].split() == ["classifier", "paper", "definitions", "definitions-nhd", "my-own", "mean", "lowest", "to", "highest"]
    rows = [line.split() for line in lines[3:7]]
    assert rows[0] == ["1", "word", "list", "(cbdiff", "0.1.0)", "-", "-", "-", "-", "0.450", "-"]
    assert rows[1] == ["2", "large:7b", "0.620", "0.600", "-", "0.100", "0.440", "0.100", "to", "0.620"]
    assert rows[2] == ["3", "steady:2b", "0.440", "-", "-", "-", "0.440", "-"]
    assert rows[3] == ["4", "small:1b", "0.200", "0.500", "0.350", "-", "0.350", "0.200", "to", "0.500"]
    assert lines[7] == ""
    assert lines[8] == "Weighted F1 of each classifier in each wording it was asked in; best mean first."
    assert f"Each figure is a file of {_shown(folder)};" in lines[10]


def test_the_columns_line_up_under_their_headings(folder, capsys):
    main(["leaderboard", "--results", str(folder), "--by-wording"])
    lines = capsys.readouterr().out.splitlines()
    heading = lines[2]
    for name in ("paper", "definitions ", "mean"):
        end = heading.index(name) + len(name.rstrip())
        # Figures are flush right under the heading: the column ends where its heading ends.
        assert lines[4][end - 5 : end] in ("0.620", "0.600", "0.440")


def test_json_names_the_wordings_and_gives_a_baseline_one_figure(folder, capsys):
    assert main(["leaderboard", "--results", str(folder), "--by-wording", "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["statistic"] == "weighted F1"
    (table,) = document["tables"]
    assert table["wordings"] == ["paper", "definitions", "definitions-nhd", "my-own"]
    assert [row["classifier"] for row in table["rows"]] == ["word list (cbdiff 0.1.0)", "large:7b", "steady:2b", "small:1b"]
    assert table["rows"][0]["weighted_f1"] == {"none": 0.45}
    large = table["rows"][1]
    assert large["weighted_f1"] == {"definitions": 0.6, "paper": 0.62, "my-own": 0.1}
    assert large["mean"] == pytest.approx(0.44) and (large["lowest"], large["highest"]) == (0.1, 0.62)


def test_the_packaged_results_have_a_line_for_every_model_and_baseline(capsys):
    assert main(["leaderboard", "--by-wording", "--json"]) == 0
    by_wording = json.loads(capsys.readouterr().out)["tables"][0]
    assert main(["leaderboard", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)["tables"][0]
    # Every file of the leaderboard is one figure of the turned table, and the other way round.
    figures = sum(len(row["weighted_f1"]) for row in by_wording["rows"])
    assert figures == len(listed["rows"])
    for row in listed["rows"]:
        wording = (row["classifier"].get("prompt") or {}).get("name", "none")
        match = [turned for turned in by_wording["rows"] if turned["weighted_f1"].get(wording) == row["score"]["weighted_f1"]]
        assert match, row["file"]
