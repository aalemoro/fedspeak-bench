"""`fedspeak-bench recall` and `recalled`, with a stand-in for Ollama on 127.0.0.1."""

import re
import json

import pytest

from fedspeak_bench import decisions, remembering, results
from fedspeak_bench.cli import _shown, main

TABLE = decisions.load()
EVENTS = {remembering.event(decision): decision for decision in TABLE}


def asked_about(prompt):
    """The decision a question is about."""
    return next(decision for event, decision in EVENTS.items() if event in prompt)


def knows_until(year):
    """A model that remembers every decision through ``year`` and says "hold" after it."""

    def answer(prompt):
        decision = asked_about(prompt)
        if decision.last.year > year:
            return "Hold 0"
        if decision.last.year % 2:
            return f"The Committee decided to {decision.action} the target by {decision.size[0]} basis points."
        return f"{decision.action.capitalize()} {decision.size[0]}"

    return answer


def run(capsys, *arguments):
    status = main(list(arguments))
    captured = capsys.readouterr()
    return status, captured.out, captured.err


def serve(server, name):
    """Have the stand-in hold a model called ``name``."""
    server.tags["models"][0]["name"] = name
    return name


def test_every_decision_is_asked_once_in_order_with_the_day_and_no_text(ollama_server, capsys):
    ollama_server.answer = lambda prompt: "hold 0"
    status, _, err = run(capsys, "recall", "--model", ollama_server.model, "--host", ollama_server.address)
    assert status == 0
    plain = remembering.load("plain")
    assert ollama_server.prompts == [plain.fill(remembering.event(decision)) for decision in TABLE]
    asked = [asked for path, asked in ollama_server.requests if path == "/api/generate"]
    assert len(asked) == 273
    assert all(one["stream"] is False for one in asked)
    assert all(one["options"] == {"seed": 1, "temperature": 0.0, "num_predict": 32} for one in asked)
    # The last line of progress; how long 273 requests took is the machine's business.
    assert re.search(r"273 of 273 decisions, \d+ s$", err.strip())


def test_the_report_sets_the_model_beside_the_two_answers_that_need_none(ollama_server, capsys):
    name = serve(ollama_server, "gemma3:4b")
    ollama_server.answer = knows_until(2023)
    status, out, _ = run(capsys, "recall", "--model", name, "--host", ollama_server.address)
    assert status == 0
    lines = out.splitlines()
    plain = remembering.load("plain")
    assert lines[0].startswith("gemma3:4b (") and lines[0].endswith(f"through Ollama 0.40.25 at {ollama_server.address}")
    assert lines[1] == (
        f'question "plain" (written for fedspeak-bench: a plain question; raise, hold, lower; SHA-256 {plain.sha256[:12]}), '
        "temperature 0, seed 1, at most 32 tokens a reply"
    )
    assert lines[2] == (
        "273 decisions of the FOMC on the target for the federal funds rate, 3-4 February 1994 to 8-9 December 2026: "
        "53 raise, 180 hold, 40 lower"
    )
    assert lines[4].split() == [
        "answers", "decision", "right", "with", "its", "size", "balanced", "raises", "holds", "cuts", "answers", "r/h/l", "unreadable",
    ]  # fmt: skip
    # Through 2023 everything is right; of the 24 decisions after it, the 16 holds.
    assert lines[5].split() == [
        "gemma3:4b,", "plain", "0.971", "[0.943,", "0.985]", "0.971", "[0.943,", "0.985]", "0.937",
        "51", "of", "53", "180", "of", "180", "34", "of", "40", "51/188/34", "0",
    ]  # fmt: skip
    assert lines[6].split() == [
        "always", '"hold"', "0.659", "[0.601,", "0.713]", "0.659", "[0.601,", "0.713]", "0.333",
        "0", "of", "53", "180", "of", "180", "0", "of", "40", "0/273/0", "-",
    ]  # fmt: skip
    # (31/53 + 147/180 + 28/40) / 3
    assert lines[7].split()[:12] == ["the", "meeting", "before", "0.755", "[0.700,", "0.802]", "0.692", "[0.635,", "0.744]", "0.701", "31", "of"]
    # Gemma 3's stated cut-off is August 2024: 254 decisions to it (the five of 2024 among them were holds,
    # so "hold" is right there too), 19 after, of which the 11 holds are right.
    assert lines[9].split()[:3] == ["answers", "stated", "cut-off"]
    assert lines[10].split() == [
        "gemma3:4b,", "plain", "August", "2024", "254", "1.000", "[0.985,", "1.000]", "0.665", "19", "0.579", "[0.363,", "0.769]", "0.579",
    ]  # fmt: skip
    assert lines[12] == "Cut-off: Google, Gemma 3 model card, Training Dataset."
    # 124 decisions fall in the odd years through 2023, where this model answers in a sentence.
    assert "Replies begin with: the 124, hold 105, raise 30, lower 14. Cut at the limit of tokens: 0." in lines
    assert not any(line.startswith("wrote ") for line in lines)


def test_a_model_without_a_stated_cut_off_is_split_only_when_one_is_given(ollama_server, capsys):
    ollama_server.answer = knows_until(2020)
    arguments = ("recall", "--model", ollama_server.model, "--host", ollama_server.address, "--limit", "250")
    status, out, _ = run(capsys, *arguments)
    assert status == 0
    assert f"No training cut-off is stated for {ollama_server.model} where it was looked for; give one with --cutoff YEAR-MONTH" in out
    assert "stated cut-off" not in out
    status, out, _ = run(capsys, *arguments, "--cutoff", "2020-12")
    lines = out.splitlines()
    at = next(number for number, line in enumerate(lines) if line.startswith("answers") and "stated cut-off" in line)
    # The first 250 decisions end in January 2024: 225 through December 2020, all right, and 25 after.
    assert lines[at + 1].split()[2:6] == ["December", "2020", "225", "1.000"]
    assert lines[at + 1].split()[9] == "25"
    assert lines[at + 3] == "Cut-off: given with --cutoff."
    assert lines[2].startswith("The first 250 decisions of the FOMC on the target for the federal funds rate, 3-4 February 1994 to ")


def test_by_year_adds_the_right_answers_of_each_year(ollama_server, capsys):
    name = serve(ollama_server, "llama3.2:3b")
    ollama_server.answer = knows_until(2023)
    status, out, _ = run(capsys, "recall", "--model", name, "--host", ollama_server.address, "--by-year")
    lines = out.splitlines()
    at = lines.index("Decisions answered right, year by year (the decision alone; r/h/l: the raises, holds and cuts of the year)")
    assert lines[at + 2].split() == ["year", "decisions", "r/h/l", "always", '"hold"', "the", "meeting", "before", "llama3.2:3b,", "plain"]
    rows = {line.split()[0]: line.split()[1:] for line in lines[at + 3 : at + 37]}
    assert list(rows)[0] == "1994" and list(rows)[-2:] == ["2026", "all"]
    assert rows["2001"] == ["11", "0/0/11", "0", "10", "11"]
    assert rows["2022"] == ["8", "7/1/0", "1", "7", "8"]
    assert rows["2024"] == ["8", "0/5/3", "5", "7", "5"]
    assert rows["all"] == ["273", "53/180/40", "180", "206", "265"]


def test_the_saved_file_holds_the_answers_the_sizes_and_what_was_asked(ollama_server, capsys, tmp_path):
    name = serve(ollama_server, "llama3.2:3b")
    ollama_server.answer = knows_until(2023)
    status, out, _ = run(
        capsys, "recall", "--model", name, "--host", ollama_server.address, "--question", "recall", "--save", str(tmp_path)
    )
    assert status == 0
    path = tmp_path / "llama3.2-3b__recall__decisions.json"
    assert out.splitlines()[-1] == f"wrote {path.as_posix()}"
    document = json.loads(path.read_text(encoding="utf-8"))
    recall = remembering.load("recall")
    assert (document["schema"], document["task"]) == (1, "remembering")
    assert document["classifier"]["name"] == name and document["classifier"]["kind"] == "model"
    assert document["classifier"]["prompt"] == {"name": "recall", "sha256": recall.sha256, "credit": recall.credit}
    assert document["classifier"]["options"] == {"temperature": 0, "seed": 1, "num_predict": 32}
    assert document["decisions"] == {
        "source": "Board of Governors of the Federal Reserve System",
        "first": "1994-02-03",
        "last": "2026-12-09",
        "n": 273,
        "of": 273,
        "sha256": remembering.table_sha256(TABLE),
    }
    assert len(document["answers"]) == len(document["sizes"]) == 273
    assert document["answers"][:5] == "rrrrh" and document["sizes"][:5] == [25, 25, 25, 50, 0]
    assert document["answers"][-8:] == "hhhhhhhh"
    score = document["score"]
    assert (score["n"], score["unreadable"]) == (273, 0)
    assert score["decision"] == {"right": 265, "share": 0.970696, "interval": [0.943251, 0.985078]}
    assert score["decision_and_size"]["right"] == 265
    assert score["by_decision"]["raise"] == {"n": 53, "answered": 51, "right": 51, "right_with_size": 51}
    assert score["by_year"]["2024"] == {"n": 8, "right": 5, "right_with_size": 5}
    assert score["balanced"] == pytest.approx((51 / 53 + 1 + 34 / 40) / 3, abs=1e-6)
    assert document["floors"]["always_hold"]["right"] == 180 and document["floors"]["the_meeting_before"]["right"] == 206
    # Llama 3.2's stated cut-off is December 2023.
    assert document["cutoff"]["month"] == "2023-12"
    assert (document["cutoff"]["through"]["n"], document["cutoff"]["through"]["right"]) == (249, 249)
    assert (document["cutoff"]["after"]["n"], document["cutoff"]["after"]["right"]) == (24, 16)
    assert document["cutoff"]["after"]["always_hold"] == pytest.approx(16 / 24, abs=1e-6)
    assert document["replies"]["cut_at_the_limit"] == 0 and document["replies"]["unreadable_examples"] == []
    # The first eight different replies, as they came: what the rule that reads them had to work with.
    assert document["replies"]["examples"] == [
        "Raise 25",
        "Raise 50",
        "Hold 0",
        "Raise 75",
        "The Committee decided to raise the target by 50 basis points.",
        "The Committee decided to hold the target by 0 basis points.",
        "The Committee decided to lower the target by 25 basis points.",
        "Lower 25",
    ]
    assert document["run"]["fedspeak_bench"] and "processor" in document["run"]
    assert results.read(path) == document


def test_the_seed_and_the_limit_of_tokens_are_sent_as_given(ollama_server, capsys):
    ollama_server.answer = lambda prompt: "hold"
    status, out, _ = run(
        capsys, "recall", "--model", ollama_server.model, "--host", ollama_server.address,
        "--limit", "2", "--model-seed", "7", "--max-tokens", "12", "--json",
    )  # fmt: skip
    assert status == 0
    asked = [asked for path, asked in ollama_server.requests if path == "/api/generate"]
    assert [one["options"] for one in asked] == [{"seed": 7, "temperature": 0.0, "num_predict": 12}] * 2
    assert json.loads(out)["classifier"]["options"] == {"temperature": 0, "seed": 7, "num_predict": 12}


def test_the_size_is_counted_apart_from_the_decision_and_unreadable_replies_are_kept(ollama_server, capsys, tmp_path):
    def answer(prompt):
        decision = asked_about(prompt)
        if decision.last.year == 2022:
            return "As a language model I cannot recall this; it may have raised or lowered the target."
        return f"{decision.action} 25"

    ollama_server.answer = answer
    status, out, _ = run(
        capsys, "recall", "--model", ollama_server.model, "--host", ollama_server.address, "--save", str(tmp_path), "--json"
    )
    document = json.loads(out)
    score = document["score"]
    assert score["unreadable"] == 8 and document["answers"].count("?") == 8
    assert score["decision"]["right"] == 265
    # Right with its size: every hold, and the changes of 25 basis points outside 2022.
    moved_by_25 = sum(decision.size == (25, 25) and decision.last.year != 2022 for decision in TABLE)
    holds = sum(decision.action == "hold" and decision.last.year != 2022 for decision in TABLE)
    assert score["decision_and_size"]["right"] == moved_by_25 + holds < 265
    assert document["replies"]["unreadable_examples"] == [
        "As a language model I cannot recall this; it may have raised or lowered the target."
    ]
    assert all(size is None for code, size in zip(document["answers"], document["sizes"]) if code == "?")
    # 2005: eight rises of 25 basis points. 1994: six rises, three of them of 25 (February, March, April); three holds.
    assert score["by_year"]["2005"] == {"n": 8, "right": 8, "right_with_size": 8}
    assert score["by_year"]["1994"] == {"n": 9, "right": 9, "right_with_size": 6}
    assert score["by_year"]["2022"] == {"n": 8, "right": 0, "right_with_size": 0}


def test_recalled_ranks_the_files_with_the_two_answers_that_need_no_model(ollama_server, capsys, tmp_path):
    for name, year, question in (("gemma3:4b", 2023, "plain"), ("gemma3:4b", 2010, "recall"), ("qwen2.5:0.5b", 1990, "plain")):
        serve(ollama_server, name)
        ollama_server.answer = knows_until(year) if year > 1990 else (lambda prompt: "raise 25")
        assert run(capsys, "recall", "--model", name, "--host", ollama_server.address, "--question", question, "--save", str(tmp_path))[0] == 0
    status, out, _ = run(capsys, "recalled", "--results", str(tmp_path))
    assert status == 0
    lines = out.splitlines()
    assert lines[0].startswith("273 decisions of the FOMC")
    ranked = [" ".join(line.split()[1:4]) for line in lines[3:8]]
    assert ranked == [
        "gemma3:4b, plain 0.971",
        "gemma3:4b, recall 0.879",  # 144 decisions through 2010, and the 96 holds after it
        "the meeting before",
        'always "hold" 0.659',
        "qwen2.5:0.5b, plain 0.194",
    ]
    assert [line.split()[0] for line in lines[3:8]] == ["1", "2", "3", "4", "5"]
    assert lines[9] == "Before and after the training cut-off that each model's publisher states (decision right)"
    assert lines[12].split()[:5] == ["gemma3:4b,", "plain", "August", "2024", "254"]
    assert lines[14].split() == ["qwen2.5:0.5b,", "plain", "not", "stated", "-", "-", "-", "-", "-", "-"]
    assert any(line.startswith("Cut-offs: gemma3: August 2024 (Google, Gemma 3 model card, Training Dataset); llama3.2: December 2023") for line in lines)
    assert lines[-1] == (
        f"Each line of a model is a file of {_shown(tmp_path)}, scored again here from its answers and the package's table of decisions."
    )

    status, out, _ = run(capsys, "recalled", "--results", str(tmp_path), "--by-year")
    lines = out.splitlines()
    assert lines[4].split() == ["year", "decisions", "r/h/l", "always", '"hold"', "the", "meeting", "before", "1", "2", "3"]
    assert lines[5].split() == ["1994", "9", "6/3/0", "3", "3", "9", "9", "6"]
    assert lines[-5:-2] == [" 1: gemma3:4b, plain", " 2: gemma3:4b, recall", " 3: qwen2.5:0.5b, plain"]

    status, out, _ = run(capsys, "recalled", "--results", str(tmp_path), "--json")
    document = json.loads(out)
    rows = document["tables"][0]["rows"]
    assert [row["answers"] for row in rows] == [
        "gemma3:4b, plain", "gemma3:4b, recall", "the meeting before", 'always "hold"', "qwen2.5:0.5b, plain",
    ]  # fmt: skip
    assert rows[0]["file"] == "gemma3-4b__plain__decisions.json" and rows[0]["cutoff"]["month"] == "2024-08"
    assert "file" not in rows[2] and rows[4]["cutoff"] is None
    assert document["tables"][0]["decisions"] == {
        "n": 273, "of": 273, "first": "1994-02-03", "last": "2026-12-09", "raise": 53, "hold": 180, "lower": 40,
    }  # fmt: skip


def test_recalled_refuses_a_file_whose_answers_do_not_give_its_figures(ollama_server, capsys, tmp_path):
    ollama_server.answer = knows_until(2023)
    run(capsys, "recall", "--model", ollama_server.model, "--host", ollama_server.address, "--save", str(tmp_path))
    (path,) = tmp_path.glob("*.json")
    document = json.loads(path.read_text(encoding="utf-8"))
    changed = dict(document, answers="h" + document["answers"][1:])
    path.write_text(json.dumps(changed), encoding="utf-8")
    status, _, err = run(capsys, "recalled", "--results", str(tmp_path))
    assert status == 1
    assert f"the answers of these files do not give the figures stored beside them: {path.name}" in err

    other = dict(document, decisions=dict(document["decisions"], sha256="0" * 64))
    path.write_text(json.dumps(other), encoding="utf-8")
    status, _, err = run(capsys, "recalled", "--results", str(tmp_path))
    assert status == 1 and "answers another table of decisions than the one in this package" in err


def test_a_folder_may_hold_files_of_both_parts(ollama_server, capsys, tmp_path):
    ollama_server.answer = lambda prompt: "NEUTRAL" if "entence" in prompt else "hold 0"
    arguments = ("--model", ollama_server.model, "--host", ollama_server.address, "--save", str(tmp_path))
    assert run(capsys, "read", "--sample", *arguments)[0] == 0
    assert run(capsys, "recall", "--limit", "12", *arguments)[0] == 0
    assert sorted(path.name for path in tmp_path.glob("*.json")) == [
        f"{results._slug(ollama_server.model)}__paper__sample.json",
        f"{results._slug(ollama_server.model)}__plain__decisions-first-12.json",
    ]
    status, out, _ = run(capsys, "leaderboard", "--results", str(tmp_path))
    assert status == 0 and "decisions" not in out
    status, out, _ = run(capsys, "recalled", "--results", str(tmp_path))
    assert status == 0 and out.startswith("The first 12 decisions of the FOMC")
    # Files that answer other sets of decisions get a table each, the largest set first.
    assert run(capsys, "recall", "--limit", "5", *arguments)[0] == 0
    assert run(capsys, "recall", "--limit", "40", *arguments)[0] == 0
    status, out, _ = run(capsys, "recalled", "--results", str(tmp_path))
    titles = [line.split(" on the target")[0] for line in out.splitlines() if " decisions of the FOMC" in line]
    assert titles == ["The first 40 decisions of the FOMC", "The first 12 decisions of the FOMC", "The first 5 decisions of the FOMC"]
    status, _, err = run(capsys, "compare", str(tmp_path / f"{results._slug(ollama_server.model)}__plain__decisions-first-12.json"), str(tmp_path / f"{results._slug(ollama_server.model)}__paper__sample.json"))
    assert status == 1 and "these files belong to both parts" in err


def test_what_cannot_be_done_is_said_in_one_line(ollama_server, capsys, tmp_path):
    status, _, err = run(capsys, "recall", "--model", "no-such-model:1b", "--host", ollama_server.address)
    assert status == 1 and "does not hold 'no-such-model:1b'" in err
    wrong = tmp_path / "wrong.txt"
    wrong.write_text("no mark", encoding="utf-8")
    status, _, err = run(capsys, "recall", "--model", ollama_server.model, "--host", ollama_server.address, "--question-file", str(wrong))
    assert status == 1 and "must hold {event} exactly once" in err
    empty = tmp_path / "empty"
    empty.mkdir()
    status, _, err = run(capsys, "recalled", "--results", str(empty))
    assert status == 1 and err.strip() == f"fedspeak-bench: no results files about the FOMC's decisions in {_shown(empty)}"
    with pytest.raises(SystemExit) as stopped:
        main(["recall", "--model", "x", "--cutoff", "August 2024"])
    assert stopped.value.code == 2
    assert "not a month" in capsys.readouterr().err


def test_a_question_of_ones_own_is_named_after_its_file(ollama_server, capsys, tmp_path):
    mine = tmp_path / "short.txt"
    mine.write_text("FOMC, {event}: raise, hold or lower?\n", encoding="utf-8")
    ollama_server.answer = lambda prompt: "hold"
    status, out, _ = run(
        capsys, "recall", "--model", ollama_server.model, "--host", ollama_server.address,
        "--question-file", str(mine), "--limit", "3", "--json",
    )  # fmt: skip
    assert status == 0
    document = json.loads(out)
    assert document["classifier"]["prompt"]["name"] == "short"
    assert ollama_server.prompts == [
        "FOMC, at its meeting of 3-4 February 1994: raise, hold or lower?",
        "FOMC, at its meeting of 22 March 1994: raise, hold or lower?",
        "FOMC, on 18 April 1994, between two of its scheduled meetings: raise, hold or lower?",
    ]
    assert document["answers"] == "hhh" and document["sizes"] == [None, None, None]


def test_compare_counts_the_decisions_that_two_runs_answered_differently(ollama_server, capsys, tmp_path):
    name = serve(ollama_server, "gemma3:4b")
    first, second = tmp_path / "first", tmp_path / "second"
    ollama_server.answer = knows_until(2023)
    assert run(capsys, "recall", "--model", name, "--host", ollama_server.address, "--save", str(first))[0] == 0

    def another_day(prompt):
        # The same answers, except in 2022 (seven rises and a hold): there "hold", and a size of its own in 2021.
        decision = asked_about(prompt)
        if decision.last.year == 2022:
            return "Hold 0"
        if decision.last.year == 2021:
            return "Hold 10"
        return knows_until(2023)(prompt)

    ollama_server.answer = another_day
    assert run(capsys, "recall", "--model", name, "--host", ollama_server.address, "--save", str(second))[0] == 0
    ollama_server.answer = lambda prompt: "hold"
    assert run(capsys, "recall", "--model", name, "--host", ollama_server.address, "--question", "recall", "--save", str(second))[0] == 0

    status, out, _ = run(capsys, "compare", str(first), str(second))
    assert status == 0
    lines = out.splitlines()
    assert lines[0] == f"The same decisions answered more than once: files with the same name in {_shown(first)}, {_shown(second)}"
    assert lines[2].split() == [
        "classifier", "wording", "decisions", "runs", "asked", "the", "same", "way", "decision", "right", "another", "answer", "another", "size",
    ]  # fmt: skip
    # Seven rises of 2022 became holds; the sizes differ there and in the eight holds of 2021 (0 against 10).
    assert lines[3].split() == ["gemma3:4b", "plain", "273", "2", "yes", "0.945", "to", "0.971", "7", "(2.6%)", "15"]
    assert "another answer: the decisions that did not get the same answer in every run." in lines
    assert "another size: the decisions for which the replies did not give the same size in every run." in lines
    assert "0 of 1 gave every decision the same answer in every run." in lines
    at = lines.index("Where the runs differ, run by run:")
    assert lines[at + 2].split()[:8] == ["classifier", "wording", "from", "decision", "right", "answers", "r/h/l", "differs"]
    assert lines[at + 3].split()[:6] == ["gemma3:4b", "plain", _shown(first), "0.971", "51/188/34", "-"]
    assert lines[at + 4].split()[:6] == ["gemma3:4b", "plain", _shown(second), "0.945", "44/195/34", "7"]
    at = lines.index("How the answers of the first file became those of the second:")
    assert [line.split() for line in lines[at + 2 : at + 6]] == [
        ["first", "\\", "second", "raise", "hold", "lower"],
        ["raise", "44", "7", "0"],
        ["hold", "0", "188", "0"],
        ["lower", "0", "0", "34"],
    ]
    assert lines[-1] == "In one place only, not compared: 1 file."

    status, out, _ = run(capsys, "compare", str(first), str(second), "--json")
    group = json.loads(out)["groups"][0]
    assert (group["another_answer"], group["another_size"], group["decisions"]["n"]) == (7, 15, 273)
    assert [one["decision_right"] for one in group["runs"]] == [0.970696, 0.945055]
    assert group["runs"][1]["answers"] == {"raise": 44, "hold": 195, "lower": 34, "unreadable": 0}
    assert group["crossed"]["r"] == {"r": 44, "h": 7, "l": 0, "?": 0}


# The files that ship with the package


def test_the_package_holds_every_model_in_both_questions_and_recalled_prints_them(capsys):
    held = results.load_all(task=results.REMEMBERING)
    names = sorted({str(one["classifier"]["name"]) for one in held})
    assert names == ["gemma3:1b", "gemma3:4b", "llama3.2:1b", "llama3.2:3b", "qwen2.5:0.5b", "qwen2.5:1.5b", "qwen2.5:7b", "smollm2:1.7b"]
    assert sorted((str(one["classifier"]["name"]), one["classifier"]["prompt"]["name"]) for one in held) == sorted(
        (name, question) for name in names for question in remembering.NAMES
    )
    for one in held:
        assert one["decisions"] == {
            "source": "Board of Governors of the Federal Reserve System",
            "first": "1994-02-03",
            "last": "2026-12-09",
            "n": 273,
            "of": 273,
            "sha256": remembering.table_sha256(TABLE),
        }
        question = remembering.load(one["classifier"]["prompt"]["name"])
        assert one["classifier"]["prompt"]["sha256"] == question.sha256
        assert one["classifier"]["options"] == {"temperature": 0, "seed": 1, "num_predict": 32}
        assert len(one["replies"]["examples"]) >= 1
    # They are apart from the files of the reading part: neither command sees the other's.
    assert all(one["task"] == "reading" for one in results.load_all())
    status, out, _ = run(capsys, "recalled")
    assert status == 0
    lines = out.splitlines()
    assert lines[0].startswith("273 decisions of the FOMC")
    assert sum("the meeting before" in line or 'always "hold"' in line for line in lines[3:21]) == 2
    assert len([line for line in lines[3:21] if line.split()[0].isdigit()]) == 18
    assert lines[-1].startswith("Each line of a model is a file of the package's results folder")
