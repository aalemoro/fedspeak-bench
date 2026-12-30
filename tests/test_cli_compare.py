import json

import pytest

from fedspeak_bench import results
from fedspeak_bench.cli import _shown, main


def held(answers, name="qwen2.5:0.5b", wording="definitions", f1=0.45, digest="ab" * 32, processor=None, n=None, **sentences):
    n = len(answers) if n is None else n
    part = {"dataset": "gtfintechlab/fomc_communication", "revision": "6b0283f", "split": "test", "n": n, "of": n}
    part.update(sentences)
    return {
        "schema": 1,
        "task": "reading",
        "classifier": {
            "kind": "model", "name": name, "digest": digest, "served_by": "Ollama 0.40.26",
            "prompt": {"name": wording, "sha256": "cd" * 32}, "options": {"temperature": 0, "seed": 1, "num_predict": 48},
        },
        "sentences": part,
        "answers": answers,
        "score": {
            "n": n, "unreadable": answers.count("?"),
            "accuracy": 0.5, "accuracy_interval": [0.15, 0.85],
            "macro_f1": 0.4, "macro_f1_interval": [0.1, 0.8],
            "weighted_f1": f1, "weighted_f1_interval": [0.1, 0.8],
        },
        "run": {"date": "2026-12-29", **({"processor": processor} if processor else {})},
    }


@pytest.fixture
def folders(tmp_path):
    first, second, third = tmp_path / "first", tmp_path / "second", tmp_path / "third"
    results.write(first, held("ddhhnnnn", f1=0.5))
    results.write(second, held("ddhhnnnd", f1=0.4375, processor="Some Processor 9000"))
    results.write(third, held("hdhhnnnn", f1=0.5, processor="Another Processor"))
    results.write(first, held("hhhhhhhh", name="llama3.2:1b", f1=0.09))
    results.write(second, held("hhhhhhhh", name="llama3.2:1b", f1=0.09))
    results.write(first, held("nnnnnnnn", name="smollm2:1.7b"))
    return first, second, third


def lines_of(capsys):
    captured = capsys.readouterr()
    assert captured.err == ""
    return captured.out.splitlines()


def test_folders_are_compared_file_name_by_file_name(folders, capsys):
    first, second, third = folders
    assert main(["compare", str(first), str(second), str(third)]) == 0
    lines = lines_of(capsys)
    assert lines[0] == (
        "The same sentences answered more than once: files with the same name in "
        f"{_shown(first)}, {_shown(second)}, {_shown(third)}"
    )
    assert lines[2].split() == "classifier wording sentences runs asked the same way weighted F1 another answer".split()
    assert lines[3].split() == ["llama3.2:1b", "definitions", "8", "2", "yes", "0.090", "0"]
    assert lines[4].split() == ["qwen2.5:0.5b", "definitions", "8", "3", "yes", "0.438", "to", "0.500", "2", "(25.0%)"]
    assert "1 of 2 gave every sentence the same answer in every run." in lines
    assert "In one place only, not compared: 1 file." in lines


def test_where_runs_differ_they_are_listed_one_by_one_with_what_ran_them(folders, capsys):
    first, second, third = folders
    main(["compare", str(first), str(second), str(third)])
    lines = lines_of(capsys)
    start = lines.index("Where the runs differ, run by run:") + 2
    assert lines[start].split()[:3] == ["classifier", "wording", "from"]
    rows = [line.split("  ") for line in lines[start + 1 : start + 4]]
    rows = [[cell.strip() for cell in row if cell.strip()] for row in rows]
    assert rows[0] == ["qwen2.5:0.5b", "definitions", _shown(first), "0.500", "2/2/4", "-", "2026-12-29", "not recorded"]
    assert rows[1] == ["qwen2.5:0.5b", "definitions", _shown(second), "0.438", "3/2/3", "1", "2026-12-29", "Some Processor 9000"]
    assert rows[2] == ["qwen2.5:0.5b", "definitions", _shown(third), "0.500", "1/3/4", "1", "2026-12-29", "Another Processor"]
    # The model that agreed with itself is not listed again.
    assert not any(line.startswith("llama3.2:1b") for line in lines[start:])
    # Three runs: no table of first against second.
    assert not any("first \\ second" in line for line in lines)


def test_two_files_are_compared_whatever_they_are_called(tmp_path, capsys):
    one = results.write(tmp_path / "a", held("ddhhnn?n", wording="paper", f1=0.6))
    other = results.write(tmp_path / "b", held("dhhhnnnn", wording="definitions", f1=0.5))
    assert one.name != other.name
    assert main(["compare", str(one), str(other)]) == 0
    lines = lines_of(capsys)
    assert lines[0] == f"The same sentences answered by 2 files: {_shown(one)}, {_shown(other)}"
    assert lines[3].split() == ["qwen2.5:0.5b", "-", "8", "2", "no:", "prompt", "0.500", "to", "0.600", "2", "(25.0%)"]
    start = lines.index("How the answers of the first file became those of the second:") + 2
    assert lines[start].split() == ["first", "\\", "second", "dovish", "hawkish", "neutral", "unreadable"]
    assert [line.split() for line in lines[start + 1 : start + 5]] == [
        ["dovish", "1", "1", "0", "0"],
        ["hawkish", "0", "2", "0", "0"],
        ["neutral", "0", "0", "3", "0"],
        ["unreadable", "0", "0", "1", "0"],
    ]


def test_the_unreadable_line_is_left_out_when_no_reply_was_unreadable(tmp_path, capsys):
    one = results.write(tmp_path / "a", held("ddhhnnnn"))
    other = results.write(tmp_path / "b", held("ddhhnnnn"))
    assert main(["compare", str(one), str(other)]) == 0
    lines = lines_of(capsys)
    assert "1 of 1 gave every sentence the same answer in every run." in lines
    assert "Where the runs differ, run by run:" not in lines
    start = lines.index("How the answers of the first file became those of the second:") + 2
    assert lines[start].split() == ["first", "\\", "second", "dovish", "hawkish", "neutral"]
    assert len([line for line in lines[start + 1 :] if line]) == 3


def test_another_build_of_the_model_is_not_the_same_way_of_asking(tmp_path, capsys):
    results.write(tmp_path / "a", held("ddhhnnnn"))
    results.write(tmp_path / "b", held("ddhhnnnn", digest="ef" * 32))
    assert main(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    assert lines_of(capsys)[3].split() == ["qwen2.5:0.5b", "definitions", "8", "2", "no:", "digest", "0.450", "0"]


def test_json_holds_every_run_and_the_table_of_two(folders, tmp_path, capsys):
    first, second, third = folders
    assert main(["compare", str(first), str(second), str(third), "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["compared"] == [_shown(first), _shown(second), _shown(third)]
    assert document["in_one_place_only"] == {"smollm2-1.7b__definitions__test.json": _shown(first)}
    by_file = {group["file"]: group for group in document["groups"]}
    assert set(by_file) == {"llama3.2-1b__definitions__test.json", "qwen2.5-0.5b__definitions__test.json"}
    moved = by_file["qwen2.5-0.5b__definitions__test.json"]
    assert moved["another_answer"] == 2 and moved["asked_the_same_way"] is True and moved["differs_in"] == []
    assert [run["differs_from_the_first"] for run in moved["runs"]] == [0, 1, 1]
    assert [run["processor"] for run in moved["runs"]] == [None, "Some Processor 9000", "Another Processor"]
    assert moved["runs"][1]["answers"] == {"dovish": 3, "hawkish": 2, "neutral": 3, "unreadable": 0}
    assert "crossed" not in moved
    still = by_file["llama3.2-1b__definitions__test.json"]
    assert still["another_answer"] == 0 and still["crossed"]["h"]["h"] == 8


def test_what_cannot_be_compared_is_refused_in_words(folders, tmp_path, capsys):
    first, second, _ = folders
    file = next(first.glob("qwen*.json"))
    assert main(["compare", str(first), str(file)]) == 1
    assert "either files or folders, not both" in capsys.readouterr().err
    assert main(["compare", str(first)]) == 1
    assert "two or more" in capsys.readouterr().err
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["compare", str(first), str(empty)]) == 1
    assert "no file has the same name in two of these folders" in capsys.readouterr().err
    assert main(["compare", str(first), str(tmp_path / "missing")]) == 1
    assert f"no such file or folder: {_shown(tmp_path / 'missing')}" in capsys.readouterr().err


def test_files_about_other_sentences_are_not_compared(tmp_path, capsys):
    one = results.write(tmp_path / "a", held("ddhhnnnn"))
    other = results.write(tmp_path / "b", held("ddhhnnnn", split="train"))
    assert main(["compare", str(one), str(other)]) == 1
    assert "do not answer the same sentences" in capsys.readouterr().err
    shorter = results.write(tmp_path / "c", held("ddhh", of=8))
    assert main(["compare", str(one), str(shorter)]) == 1
    assert "do not answer the same sentences" in capsys.readouterr().err


def test_the_repeats_kept_in_the_repository_repeat_files_of_the_package():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    packaged = {results.file_name(document): document for task in results.TASKS for document in results.load_all(task=task)}
    folders = sorted(path for path in (root / "repeats").iterdir() if path.is_dir())
    assert len(folders) >= 3
    listed = (root / "repeats" / "README.md").read_text(encoding="utf-8")
    for folder in folders:
        assert folder.name.isdigit() and f"actions/runs/{folder.name}" in listed
        for path in sorted(folder.glob("*.json")):
            document = results.read(path)
            assert path.name == results.file_name(document)
            # Asked the same way as the file of the package it repeats, about the same sentences or decisions.
            assert document["classifier"] == packaged[path.name]["classifier"], path
            part = "decisions" if document["task"] == results.REMEMBERING else "sentences"
            assert document[part] == packaged[path.name][part], path
            assert f"`repeats/{folder.name}`" in listed
