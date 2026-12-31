"""`fedspeak-bench read` and `leaderboard`, with a stand-in for Ollama on 127.0.0.1."""

import json
import re

import pytest

from fedspeak_bench import data, prompts, results
from fedspeak_bench.cli import _shown, main, opening


def by_keyword(prompt):
    """A model that reads two words: tighten is hawkish, lower is dovish, anything else neutral."""
    sentence = prompt.rsplit("entence: ", 1)[1]
    if "tighten" in sentence or "raising" in sentence:
        return "HAWKISH\nThe sentence points to tightening."
    if "lower" in sentence or "reduce" in sentence:
        return "DOVISH\nThe sentence points to easing."
    return "NEUTRAL\nNo change is signalled."


def run(capsys, *arguments):
    status = main(list(arguments))
    captured = capsys.readouterr()
    return status, captured.out, captured.err


def test_every_sentence_is_asked_once_in_the_wording_and_in_order(ollama_server, capsys):
    ollama_server.answer = by_keyword
    status, out, err = run(capsys, "read", "--sample", "--model", ollama_server.model, "--host", ollama_server.address)
    assert status == 0
    sentences = data.sample()
    paper = prompts.load("paper")
    assert ollama_server.prompts == [paper.fill(sentence.text) for sentence in sentences]
    asked = [asked for path, asked in ollama_server.requests if path == "/api/generate"]
    assert all(one["stream"] is False for one in asked)
    assert all(one["options"] == {"seed": 1, "temperature": 0.0, "num_predict": 48} for one in asked)
    # The last line of progress; how long the requests took is the machine's business.
    assert re.search(r"24 of 24 sentences, \d+ s$", err.strip())


def test_the_report_names_the_model_the_wording_and_the_scores(ollama_server, capsys):
    ollama_server.answer = by_keyword
    status, out, _ = run(capsys, "read", "--sample", "--model", ollama_server.model, "--host", ollama_server.address)
    lines = out.splitlines()
    entry = ollama_server.tags["models"][0]
    assert lines[0] == (
        f"{entry['name']} ({entry['details']['parameter_size']}, {entry['details']['quantization_level']}, "
        f"digest {entry['digest'][:12]}) through Ollama 0.40.25 at {ollama_server.address}"
    )
    paper = prompts.load("paper")
    assert lines[1] == (
        f'wording "paper" (Shah, Paturi and Chava (2023), section 4.4, word for word; SHA-256 {paper.sha256[:12]}), '
        "temperature 0, seed 1, at most 48 tokens a reply"
    )
    assert lines[2] == "24 sample sentences written for fedspeak-bench (not from the dataset): 8 dovish, 6 hawkish, 10 neutral"
    assert lines[4].split() == ["classifier", "accuracy", "macro", "F1", "weighted", "F1", "unreadable"]
    assert lines[5].startswith(f"{entry['name']}, paper ")
    assert lines[6].startswith("word list (cbdiff ") and lines[7].startswith("majority class (neutral)")
    # The stand-in's rule gets 3 dovish, 2 hawkish and 9 neutral sentences right: 14 of 24.
    assert re.search(r"0\.583 \[0\.388, 0\.755\]", lines[5])
    assert "Weighted F1 of " in lines[9] and "minus the word list, on the same sentences: " in lines[9]
    assert lines[10] == "Replies begin with: neutral 18, dovish 4, hawkish 2. Cut at the limit of tokens: 0."
    assert lines[12].startswith("0 s for 24 requests: 936 tokens read, 192 written.")
    assert not any(line.startswith("wrote ") for line in lines)


def test_the_saved_file_holds_the_answers_and_nothing_of_the_sentences(ollama_server, capsys, tmp_path):
    ollama_server.answer = by_keyword
    status, out, _ = run(
        capsys, "read", "--sample", "--model", ollama_server.model, "--host", ollama_server.address,
        "--prompt", "definitions", "--save", str(tmp_path), "--max-tokens", "8", "--model-seed", "5",
    )  # fmt: skip
    assert status == 0
    name = results.file_name({"classifier": {"name": ollama_server.model, "prompt": {"name": "definitions"}}, "sentences": {"split": "sample", "n": 24, "of": 24}})
    assert out.splitlines()[-1] == f"wrote {(tmp_path / name).as_posix()}"
    text = (tmp_path / name).read_text(encoding="utf-8")
    held = json.loads(text)
    entry = ollama_server.tags["models"][0]
    assert held["classifier"]["digest"] == entry["digest"]
    assert held["classifier"]["quantization"] == entry["details"]["quantization_level"]
    assert held["classifier"]["served_by"] == "Ollama 0.40.25"
    assert held["classifier"]["prompt"] == {
        "name": "definitions", "sha256": prompts.load("definitions").sha256, "credit": "written for fedspeak-bench",
    }  # fmt: skip
    assert held["classifier"]["options"] == {"temperature": 0, "seed": 5, "num_predict": 8}
    # What the file says was sent is what was sent.
    sent = [asked["options"] for path, asked in ollama_server.requests if path == "/api/generate"]
    assert sent == [{"seed": 5, "temperature": 0.0, "num_predict": 8}] * 24
    assert held["sentences"] == {"sample": True, "split": "sample", "n": 24, "of": 24}
    assert held["answers"] == results.encode(
        [by_keyword("Sentence: " + sentence.text).split("\n")[0].lower() for sentence in data.sample()]
    )
    assert held["score"]["n"] == 24 and held["score"]["accuracy"] == round(14 / 24, 6)
    assert held["run"]["processors"] >= 1 and " " in held["run"]["machine"]
    assert held["replies"] == {"openings": {"neutral": 18, "dovish": 4, "hawkish": 2}, "cut_at_the_limit": 0}
    assert set(held["against_word_list"]) == {"statistic", "cbdiff", "lexicon_sha256", "word_list", "difference", "interval", "separates"}
    assert held["run"]["prompt_tokens"] == 24 * 39 and held["run"]["reply_tokens"] == 24 * 8
    # No sentence of the set is in the file, and the only thing it holds per sentence is the model's answer.
    for sentence in data.sample():
        assert sentence.text not in text and sentence.text[:30] not in text
    assert re.findall(r'"[dhn?]{24}"', text) == [f'"{held["answers"]}"']
    assert results.encode(sentence.label for sentence in data.sample()) not in text


def test_the_difference_from_the_word_list_is_the_models_score_minus_the_lists(ollama_server, capsys):
    ollama_server.answer = by_keyword
    status, out, _ = run(capsys, "read", "--sample", "--model", ollama_server.model, "--host", ollama_server.address, "--json")
    held = json.loads(out)
    status, plain, _ = run(capsys, "baselines", "--sample", "--json")
    word_list = {one["name"]: one for one in json.loads(plain)["classifiers"]}["word list"]["weighted_f1"]
    apart = held["against_word_list"]
    assert round(apart["word_list"], 4) == word_list
    # The keyword stand-in is worse than the list on these sentences, and the sign says so.
    assert apart["difference"] == pytest.approx(held["score"]["weighted_f1"] - apart["word_list"], abs=1.1e-6)
    assert apart["difference"] < 0
    assert apart["interval"][0] <= apart["difference"] <= apart["interval"][1]
    assert apart["separates"] is (apart["interval"][1] < 0)


def test_json_is_the_results_file(ollama_server, capsys, tmp_path):
    status, out, _ = run(
        capsys, "read", "--sample", "--model", ollama_server.model, "--host", ollama_server.address, "--json", "--save", str(tmp_path)
    )
    assert status == 0
    (path,) = tmp_path.glob("*.json")
    assert json.loads(out) == json.loads(path.read_text(encoding="utf-8"))
    assert json.loads(out)["answers"] == "n" * 24


def test_replies_that_name_no_label_are_unreadable_and_wrong(ollama_server, capsys):
    replies = iter(["I cannot classify this sentence.", "", "Hawkish or neutral.", "  \n"] + ["The answer is: dovish"] * 20)
    ollama_server.answer = lambda prompt: next(replies)
    ollama_server.done_reason = "length"
    status, out, _ = run(capsys, "read", "--sample", "--model", ollama_server.model, "--host", ollama_server.address, "--json")
    held = json.loads(out)
    assert held["answers"] == "????" + "d" * 20
    assert held["score"]["unreadable"] == 4
    # Sentences 5 to 8 are dovish: 4 right of 24, the unreadable ones among the wrong.
    assert held["score"]["accuracy"] == round(4 / 24, 6)
    assert held["replies"]["openings"] == {"the": 20, "(empty)": 2, "i": 1, "hawkish": 1}
    assert held["replies"]["cut_at_the_limit"] == 24


def test_only_the_first_sentences_when_a_limit_is_given(ollama_server, capsys, tmp_path):
    status, out, err = run(
        capsys, "read", "--sample", "--limit", "5", "--model", ollama_server.model, "--host", ollama_server.address, "--save", str(tmp_path)
    )
    assert status == 0
    assert len(ollama_server.prompts) == 5
    assert out.splitlines()[2].startswith("the first 5 of 24 sample sentences written for fedspeak-bench")
    (path,) = tmp_path.glob("*.json")
    assert path.name.endswith("__paper__sample-first-5.json")
    assert json.loads(path.read_text(encoding="utf-8"))["sentences"] == {"sample": True, "split": "sample", "n": 5, "of": 24}


def test_a_wording_of_ones_own(ollama_server, capsys, tmp_path):
    wording = tmp_path / "blunt.txt"
    wording.write_text("Hawkish, dovish or neutral?\n{sentence}\n", encoding="utf-8")
    ollama_server.answer = lambda prompt: "neutral"
    status, out, _ = run(
        capsys, "read", "--sample", "--limit", "2", "--model", ollama_server.model, "--host", ollama_server.address,
        "--prompt-file", str(wording), "--json",
    )  # fmt: skip
    assert status == 0
    assert ollama_server.prompts[0] == "Hawkish, dovish or neutral?\n" + data.sample()[0].text
    assert json.loads(out)["classifier"]["prompt"]["name"] == "blunt"


def test_the_dataset_is_read_from_the_cache_like_the_other_commands(ollama_server, published, capsys, tmp_path):
    status, out, _ = run(
        capsys, "read", "--model", ollama_server.model, "--host", ollama_server.address, "--cache-dir", str(tmp_path), "--json"
    )
    assert status == 0
    held = json.loads(out)
    assert held["sentences"] == {"dataset": data.DATASET, "revision": data.REVISION, "split": "test", "n": 2, "of": 2}
    # The line break inside the first test sentence does not reach the model.
    assert ollama_server.prompts[0].endswith('The sentence: A sentence with a "quoted" word and a line break.')


@pytest.mark.parametrize(
    "arguments, said",
    [
        (["--model", "llama9:1b"], "does not hold 'llama9:1b'"),
        (["--model", "x", "--prompt-file", "no-such-wording.txt"], "could not read no-such-wording.txt"),
    ],
)
def test_what_goes_wrong_is_said_in_one_line_and_nothing_is_asked(ollama_server, capsys, arguments, said):
    status, out, err = run(capsys, "read", "--sample", "--host", ollama_server.address, *arguments)
    assert status == 1 and out == ""
    assert err.startswith("fedspeak-bench: ") and said in err and err.count("\n") == 1
    assert ollama_server.prompts == []


def test_a_server_on_another_machine_is_not_sent_the_sentences(capsys):
    status, out, err = run(capsys, "read", "--sample", "--model", "x", "--host", "192.168.1.20:11434")
    assert status == 1 and "is not this machine" in err


def test_no_server_is_said_with_what_to_do(capsys, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:9")
    status, out, err = run(capsys, "read", "--sample", "--model", "x")
    assert status == 1 and "no Ollama server answers at 127.0.0.1:9" in err and "ollama serve" in err


def test_the_first_word_of_a_reply():
    assert opening("HAWKISH\nBecause.") == "hawkish"
    assert opening('**"Dovish"**') == "dovish"
    assert opening("1. neutral") == "neutral"
    assert opening("  \n ") == "(empty)" and opening("") == "(empty)"
    assert opening("42%") == "(no word)"


# --- baselines --save and the leaderboard ------------------------------------


@pytest.fixture
def recorded(ollama_server, capsys, tmp_path):
    """A folder with the two baselines and one model in two wordings, on the sample sentences."""
    folder = tmp_path / "results"
    ollama_server.answer = by_keyword
    assert main(["baselines", "--sample", "--save", str(folder)]) == 0
    assert main(["read", "--sample", "--model", ollama_server.model, "--host", ollama_server.address, "--save", str(folder)]) == 0
    ollama_server.answer = lambda prompt: "I would say hawkish, or perhaps neutral."
    assert main(["read", "--sample", "--model", ollama_server.model, "--host", ollama_server.address, "--prompt", "definitions", "--save", str(folder)]) == 0
    capsys.readouterr()
    return folder


def test_the_baselines_are_saved_in_the_same_form(capsys, tmp_path):
    status, out, _ = run(capsys, "baselines", "--sample", "--save", str(tmp_path))
    assert status == 0
    assert out.splitlines()[-2:] == [
        f"wrote {(tmp_path / 'majority-class__sample.json').as_posix()}",
        f"wrote {(tmp_path / 'word-list__sample.json').as_posix()}",
    ]
    majority = results.read(tmp_path / "majority-class__sample.json")
    assert majority["classifier"] == {"kind": "baseline", "name": "majority class", "label": "neutral", "learnt_from": "these same sentences"}
    assert majority["answers"] == "n" * 24
    word_list = results.read(tmp_path / "word-list__sample.json")
    assert word_list["classifier"]["name"] == "word list" and len(word_list["classifier"]["lexicon_sha256"]) == 64
    # The figures are those the command prints without --save.
    status, plain, _ = run(capsys, "baselines", "--sample", "--json")
    by_name = {held["name"]: held for held in json.loads(plain)["classifiers"]}
    # (to six decimals in the file, four in the command's own JSON).
    assert round(word_list["score"]["weighted_f1"], 4) == by_name["word list"]["weighted_f1"]
    assert [round(end, 4) for end in word_list["score"]["accuracy_interval"]] == by_name["word list"]["accuracy_interval"]
    assert word_list["score"]["accuracy"] == round(19 / 24, 6) != round(19 / 24, 4)
    status, with_json, _ = run(capsys, "baselines", "--sample", "--json", "--save", str(tmp_path))
    assert json.loads(with_json)["saved"] == [(tmp_path / name).as_posix() for name in ("majority-class__sample.json", "word-list__sample.json")]


def test_the_leaderboard_lists_the_files_best_first(recorded, ollama_server, capsys):
    status, out, _ = run(capsys, "leaderboard", "--results", str(recorded))
    assert status == 0
    lines = out.splitlines()
    assert lines[0] == "24 sample sentences written for fedspeak-bench (not from the dataset): 8 dovish, 6 hawkish, 10 neutral"
    assert lines[2].split() == ["classifier", "wording", "accuracy", "weighted", "F1", "answers", "d/h/n", "unreadable"]
    rows = [line.split("  ") for line in lines[3:7]]
    ranked = [[field.strip() for field in row if field.strip()] for row in rows]
    assert [row[0] for row in ranked] == ["1", "2", "3", "4"]
    # How often each label was answered: the keyword stand-in, the majority class, the unreadable wording.
    answered = {(row[1], row[2]): row[5] for row in ranked}
    assert answered[(ollama_server.model, "paper")] == "4/2/18"
    assert answered[("majority class (neutral)", "-")] == "0/0/24"
    assert answered[(ollama_server.model, "definitions")] == "0/0/0"
    scores = [float(row[4].split()[0]) for row in ranked]
    assert scores == sorted(scores, reverse=True)
    names = [row[1] for row in ranked]
    assert set(names) == {ollama_server.model, "word list (cbdiff 0.1.0)", "majority class (neutral)"}
    assert names.count(ollama_server.model) == 2
    wordings = {row[1]: row[2] for row in ranked if row[1] != ollama_server.model}
    assert set(wordings.values()) == {"-"}
    # The wording that got "hawkish, or perhaps neutral" every time: all 24 unreadable, last.
    assert ranked[-1][1:3] == [ollama_server.model, "definitions"] and ranked[-1][-1] == "24"
    # A folder is shown as the reader would type it: under the home directory, as ~/...
    assert f"Each line is a file of {_shown(recorded)}" in out


def test_the_leaderboard_prints_a_stored_figure_as_the_command_printed_it(recorded, capsys):
    # A figure goes through a file on its way to the leaderboard; the three decimals shown must not move.
    status, direct, _ = run(capsys, "baselines", "--sample")
    status, board, _ = run(capsys, "leaderboard", "--results", str(recorded))
    for name in ("word list (cbdiff 0.1.0)", "majority class (neutral)"):
        (line,) = [line for line in direct.splitlines() if line.startswith(name)]
        accuracy, _, weighted = re.findall(r"\d\.\d{3} \[\d\.\d{3}, \d\.\d{3}\]", line)
        (row,) = [row for row in board.splitlines() if name in row]
        assert re.findall(r"\d\.\d{3} \[\d\.\d{3}, \d\.\d{3}\]", row) == [accuracy, weighted]


def test_the_leaderboard_as_json(recorded, capsys):
    status, out, _ = run(capsys, "leaderboard", "--results", str(recorded), "--json")
    held = json.loads(out)
    (table,) = held["tables"]
    assert table["sentences"] == {"sample": True, "split": "sample", "n": 24, "of": 24}
    assert [row["rank"] for row in table["rows"]] == [1, 2, 3, 4]
    assert {row["file"] for row in table["rows"]} == {path.name for path in recorded.glob("*.json")}
    assert all("answers" not in row for row in table["rows"])
    assert sum("against_word_list" in row for row in table["rows"]) == 2


def test_sets_of_sentences_are_kept_apart(recorded, ollama_server, capsys):
    assert main(["read", "--sample", "--limit", "6", "--model", ollama_server.model, "--host", ollama_server.address, "--save", str(recorded)]) == 0
    capsys.readouterr()
    status, out, _ = run(capsys, "leaderboard", "--results", str(recorded))
    titles = [line for line in out.splitlines() if "sample sentences" in line]
    assert titles == [
        "24 sample sentences written for fedspeak-bench (not from the dataset): 8 dovish, 6 hawkish, 10 neutral",
        "The first 6 of 24 sample sentences written for fedspeak-bench (not from the dataset): 6 dovish, 0 hawkish, 0 neutral",
    ]


def test_recomputing_gives_the_stored_figures_and_catches_a_changed_answer(recorded, capsys):
    status, out, _ = run(capsys, "leaderboard", "--results", str(recorded), "--recompute")
    assert status == 0
    assert "Scored again from the answers and the labels of the sentences: 4 of 4 files" in out
    path = recorded / "word-list__sample.json"
    held = json.loads(path.read_text(encoding="utf-8"))
    flipped = {"d": "h", "h": "n", "n": "d"}
    held["answers"] = flipped[held["answers"][0]] + held["answers"][1:]
    path.write_text(json.dumps(held), encoding="utf-8")
    status, out, err = run(capsys, "leaderboard", "--results", str(recorded), "--recompute")
    assert status == 1 and out == ""
    assert "do not give the figures stored beside them: word-list__sample.json" in err
    # Without --recompute the stored figures are shown as they are.
    assert run(capsys, "leaderboard", "--results", str(recorded))[0] == 0


def test_a_folder_without_results_is_said_so(capsys, tmp_path):
    status, out, err = run(capsys, "leaderboard", "--results", str(tmp_path))
    assert status == 1 and f"no results files in {_shown(tmp_path)}" in err
    status, out, err = run(capsys, "leaderboard", "--results", str(tmp_path / "missing"))
    assert status == 1 and "no such folder" in err


def test_six_decimals_survive_being_printed_to_three():
    from fedspeak_bench.cli import STORED_DIGITS, _rounded

    for value in (0.57549, 0.57551, 0.123449, 0.9995, 0.33349):
        assert f"{_rounded(value, STORED_DIGITS):.3f}" == f"{value:.3f}"
    # What four decimals did to the word list's interval on the test split: 0.575 became 0.576.
    assert f"{_rounded(0.57549, 4):.3f}" == "0.576" and f"{0.57549:.3f}" == "0.575"


def test_the_processor_is_named_as_linux_names_it(tmp_path, monkeypatch):
    from fedspeak_bench import cli

    cpuinfo = tmp_path / "cpuinfo"
    cpuinfo.write_text(
        "processor\t: 0\nvendor_id\t: AuthenticAMD\nmodel name\t: AMD EPYC 9V74   80-Core Processor\nmodel name\t: another\n",
        encoding="utf-8",
    )
    assert cli.processor_name(cpuinfo) == "AMD EPYC 9V74 80-Core Processor"
    # Where there is no such file, what Python knows, or nothing: never an error.
    monkeypatch.setattr(cli.platform, "processor", lambda: "arm")
    assert cli.processor_name(tmp_path / "missing") == "arm"
    monkeypatch.setattr(cli.platform, "processor", lambda: "")
    assert cli.processor_name(tmp_path / "missing") is None
    cpuinfo.write_text("processor\t: 0\nmodel name\t:\n", encoding="utf-8")
    assert cli.processor_name(cpuinfo) is None


def test_a_results_file_names_the_processor(ollama_server, capsys, monkeypatch):
    from fedspeak_bench import cli

    monkeypatch.setattr(cli, "processor_name", lambda: "Some Processor")
    status, out, _ = run(capsys, "read", "--sample", "--limit", "1", "--model", ollama_server.model, "--host", ollama_server.address, "--json")
    assert json.loads(out)["run"]["processor"] == "Some Processor"
