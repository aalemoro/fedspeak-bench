"""The command, on the hand-written sample and on stand-ins for the published files."""

import json
from pathlib import Path

import pytest

from fedspeak_bench import __version__, data
from fedspeak_bench.cli import _reader_gone, main

SAMPLE = str(Path(__file__).resolve().parent.parent / "src" / "fedspeak_bench" / "sample.csv")


def run(capsys, *arguments):
    status = main(list(arguments))
    captured = capsys.readouterr()
    return status, captured.out, captured.err


def test_baselines_on_a_file(capsys):
    status, out, err = run(capsys, "baselines", "--file", SAMPLE, "--resamples", "200")
    assert (status, err) == (0, "")
    lines = out.splitlines()
    assert lines[0].endswith("sample.csv: 8 dovish, 6 hawkish, 10 neutral")
    assert lines[0].startswith("24 sentences from ")
    assert lines[2].split() == ["classifier", "accuracy", "macro", "F1", "weighted", "F1", "unreadable"]
    assert lines[3].startswith("majority class (neutral)  0.417 [0.245, 0.612]  0.196 [")
    assert lines[4].startswith(f"word list (cbdiff ")
    assert lines[3].endswith(" 0") and lines[4].endswith(" 0")
    assert "Majority class: the most frequent label of these same sentences." in lines
    assert any(line.startswith("Intervals: 95%; Wilson for accuracy") and "200 resamples, seed 0" in line for line in lines)
    # Nine of the 24 sample sentences hold no phrase the list knows.
    assert lines[-1].startswith(
        "Word list: more hawkish than dovish phrases, or the reverse; level or none is neutral. "
        "No phrase in 9 of 24 sentences (SHA-256 of the list "
    )


def test_columns_line_up(capsys):
    _, out, _ = run(capsys, "baselines", "--file", SAMPLE, "--resamples", "50")
    header, first, second = out.splitlines()[2:5]
    for title in ("accuracy", "macro F1", "weighted F1"):
        column = header.index(title)
        assert first[column - 2 : column] == "  " and first[column].isdigit()
        assert second[column - 2 : column] == "  " and second[column].isdigit()
    assert len(header) == len(first) == len(second)


def test_by_label_adds_a_line_per_classifier_and_label(capsys):
    _, out, _ = run(capsys, "baselines", "--file", SAMPLE, "--by-label", "--resamples", "50")
    lines = out.splitlines()
    table = lines[lines.index("") + 1 :]
    start = next(i for i, line in enumerate(lines) if line.split()[:2] == ["classifier", "label"])
    assert lines[start].split() == ["classifier", "label", "gold", "answered", "precision", "recall", "F1"]
    rows = [line.split() for line in lines[start + 1 : start + 7]]
    assert [row[-6] for row in rows] == ["dovish", "hawkish", "neutral"] * 2
    # The majority class answers neutral 24 times and is right on the 10 neutral sentences.
    assert rows[2][-5:] == ["10", "24", "0.417", "1.000", "0.588"]
    assert rows[0][-5:] == ["8", "0", "0.000", "0.000", "0.000"]
    assert table


def test_the_same_seed_gives_the_same_output_and_another_seed_other_intervals(capsys):
    _, first, _ = run(capsys, "baselines", "--file", SAMPLE, "--resamples", "100", "--seed", "4")
    _, again, _ = run(capsys, "baselines", "--file", SAMPLE, "--resamples", "100", "--seed", "4")
    _, other, _ = run(capsys, "baselines", "--file", SAMPLE, "--resamples", "100", "--seed", "5")
    assert first == again
    assert first != other
    assert "(100 resamples, seed 4)" in first


def test_baselines_as_json(capsys):
    status, out, _ = run(capsys, "baselines", "--file", SAMPLE, "--json", "--resamples", "100")
    document = json.loads(out)
    assert status == 0
    assert document["sentences"] == {"file": SAMPLE, "n": 24, "labels": {"dovish": 8, "hawkish": 6, "neutral": 10}}
    majority, word_list = document["classifiers"]
    assert majority["name"] == "majority class"
    assert (majority["label"], majority["learnt_from"]) == ("neutral", "these same sentences")
    assert majority["accuracy"] == 0.4167
    assert majority["accuracy_interval"] == [0.2447, 0.6117]
    assert majority["by_label"]["neutral"] == {
        "gold": 10, "answered": 24, "correct": 10, "precision": 0.4167, "recall": 1.0, "f1": 0.5882,
    }  # fmt: skip
    assert word_list["name"] == "word list"
    assert len(word_list["lexicon_sha256"]) == 64
    assert word_list["unreadable"] == 0
    assert word_list["without_phrases"] == 9
    assert word_list["macro_f1_interval"][0] <= word_list["macro_f1"] <= word_list["macro_f1_interval"][1]
    assert document["intervals"] == {
        "level": 0.95, "accuracy": "Wilson", "f1": "bootstrap percentile", "resamples": 100, "seed": 0,
    }  # fmt: skip


def test_baselines_on_the_test_split_take_the_majority_from_the_train_split(capsys, tmp_path, published):
    status, out, _ = run(capsys, "baselines", "--cache-dir", str(tmp_path), "--resamples", "50")
    lines = out.splitlines()
    assert status == 0
    assert lines[0] == "2 sentences, the test split of gtfintechlab/fomc_communication: 0 dovish, 1 hawkish, 1 neutral"
    assert lines[3].startswith("majority class (neutral)  0.500 ")
    assert "Majority class: the most frequent label of the train split (4 sentences)." in lines
    assert sorted(published.asked) == sorted([data.address("train"), data.address("test")])


def test_baselines_on_the_train_split_and_on_both(capsys, tmp_path, published):
    _, train, _ = run(capsys, "baselines", "--split", "train", "--cache-dir", str(tmp_path), "--resamples", "50")
    _, both, _ = run(capsys, "baselines", "--split", "all", "--cache-dir", str(tmp_path), "--resamples", "50")
    assert train.startswith("4 sentences, the train split of gtfintechlab/fomc_communication: 1 dovish, 1 hawkish, 2 neutral")
    assert both.startswith("6 sentences, both splits of gtfintechlab/fomc_communication: 1 dovish, 2 hawkish, 3 neutral")
    # Each file was downloaded once for the two commands.
    assert len(published.asked) == 2


def test_json_names_the_dataset_revision_and_split(capsys, tmp_path, published):
    _, out, _ = run(capsys, "baselines", "--cache-dir", str(tmp_path), "--json", "--resamples", "20")
    document = json.loads(out)
    assert document["sentences"] == {
        "dataset": "gtfintechlab/fomc_communication",
        "revision": data.REVISION,
        "split": "test",
        "n": 2,
        "labels": {"dovish": 0, "hawkish": 1, "neutral": 1},
    }
    assert document["classifiers"][0]["learnt_from"] == "the train split (4 sentences)"


def test_fetch_describes_what_it_holds(capsys, tmp_path, published):
    status, out, err = run(capsys, "fetch", "--cache-dir", str(tmp_path))
    lines = out.splitlines()
    assert (status, err) == (0, "")
    assert lines[0] == f"gtfintechlab/fomc_communication at revision {data.REVISION[:12]}"
    assert lines[2] == "train      4 sentences: 1 dovish, 1 hawkish, 2 neutral, 1998 to 2019"
    # Shown with a tilde where the temporary directory lies under the home directory, as on Windows.
    assert Path(lines[3].strip()).expanduser() == data.cached_path("train", tmp_path)
    assert lines[3].endswith(f"/gtfintechlab/fomc_communication/{data.REVISION}/train.csv")
    assert lines[4].strip() == f"SHA-256 {data.FILES['train'][2]} (as recorded)"
    assert lines[5] == "test       2 sentences: 0 dovish, 1 hawkish, 1 neutral, 2010 to 2022"
    assert "Licence: CC BY-NC 4.0. Non-commercial use only; credit the authors:" in lines
    assert lines[-1].startswith("Shah, Agam, Suvan Paturi, and Sudheer Chava (2023). Trillion Dollar Words")
    middle = lines.index("gtfintechlab/fomc-hawkish-dovish at commit 98646987452b: ChatGPT's answers to the test sentences")
    assert lines[middle + 2] == "split 5768       3 sentences: 1 dovish, 1 hawkish, 1 neutral"
    assert lines[middle + 3].endswith("/llm_prompt_test_labels/chatgpt_lab-manual-split-combine_5768.csv")
    assert lines[middle + 8] == "split 944601     2 sentences: 1 dovish, 1 hawkish, 0 neutral"
    assert len(published.asked) == 5


def test_fetch_as_json(capsys, tmp_path, published):
    _, out, _ = run(capsys, "fetch", "--cache-dir", str(tmp_path), "--json")
    document = json.loads(out)
    assert document["licence"] == "CC BY-NC 4.0"
    assert document["revision"] == data.REVISION
    assert document["splits"]["test"]["sentences"] == 2
    assert document["splits"]["test"]["address"] == data.address("test")
    assert document["splits"]["train"]["years"] == [1998, 2019]
    assert "10.18653/v1/2023.acl-long.368" in document["citation"]
    answers = document["published_answers"]
    assert (answers["repository"], answers["model"]) == ("gtfintechlab/fomc-hawkish-dovish", "ChatGPT-3.5-Turbo, zero-shot")
    assert answers["splits"]["78516"]["sentences"] == 2
    assert answers["splits"]["78516"]["address"].startswith(
        "https://raw.githubusercontent.com/gtfintechlab/fomc-hawkish-dovish/98646987452b326507479cf641571b33814bb73f/"
    )


def test_offline_without_a_cache_fails_with_what_to_do(capsys, tmp_path, published):
    status, out, err = run(capsys, "baselines", "--offline", "--cache-dir", str(tmp_path))
    assert (status, out) == (1, "")
    assert err.startswith("fedspeak-bench: train.csv is not in the cache at ")
    assert "run `fedspeak-bench fetch` once, online" in err
    assert published.asked == []


def test_a_file_that_is_not_there_or_not_in_the_format(capsys, tmp_path):
    status, _, err = run(capsys, "baselines", "--file", str(tmp_path / "absent.csv"))
    assert status == 1 and "could not read" in err
    other = tmp_path / "other.csv"
    other.write_text("text,tone\nRates rose.,up\n", encoding="utf-8")
    status, _, err = run(capsys, "baselines", "--file", str(other))
    assert status == 1 and "has no column 'sentence'" in err


def test_usage_errors(capsys):
    with pytest.raises(SystemExit) as raised:
        main(["baselines", "--file", SAMPLE, "--split", "train"])
    assert raised.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["baselines", "--resamples", "0"])
    assert "must be at least 1" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["baselines", "--split", "validation"])
    capsys.readouterr()


def test_the_sample_that_ships_with_the_package(capsys):
    status, out, err = run(capsys, "baselines", "--sample", "--resamples", "200")
    _, from_file, _ = run(capsys, "baselines", "--file", SAMPLE, "--resamples", "200")
    assert (status, err) == (0, "")
    assert out.splitlines()[0] == (
        "24 sample sentences written for fedspeak-bench (not from the dataset): 8 dovish, 6 hawkish, 10 neutral"
    )
    # The same sentences as the file in the source tree, so the same scores.
    assert out.splitlines()[1:] == from_file.splitlines()[1:]
    _, document, _ = run(capsys, "baselines", "--sample", "--json", "--resamples", "20")
    assert json.loads(document)["sentences"] == {
        "sample": True, "n": 24, "labels": {"dovish": 8, "hawkish": 6, "neutral": 10},
    }  # fmt: skip
    with pytest.raises(SystemExit):
        main(["baselines", "--sample", "--split", "train"])
    capsys.readouterr()


def test_fetch_shows_a_path_under_the_home_directory_with_a_tilde(capsys, tmp_path, published, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("FEDSPEAK_BENCH_CACHE_DIR", raising=False)
    _, out, _ = run(capsys, "fetch")
    assert out.splitlines()[3].strip() == (
        f"~/.cache/fedspeak-bench/gtfintechlab/fomc_communication/{data.REVISION}/train.csv"
    )
    assert (tmp_path / ".cache" / "fedspeak-bench").is_dir()


def test_no_command_prints_the_help(capsys):
    status, out, _ = run(capsys)
    assert status == 2
    assert "fetch" in out and "baselines" in out


def test_version(capsys):
    with pytest.raises(SystemExit) as raised:
        main(["--version"])
    assert raised.value.code == 0
    assert capsys.readouterr().out == f"fedspeak-bench {__version__}\n"


def test_a_closed_pipe_is_recognised_on_every_system():
    import errno

    assert _reader_gone(BrokenPipeError())
    assert _reader_gone(OSError(errno.EINVAL, "Invalid argument"), platform="win32")
    assert not _reader_gone(OSError(errno.EINVAL, "Invalid argument"), platform="linux")
    assert not _reader_gone(OSError(errno.ENOSPC, "No space left"), platform="win32")
