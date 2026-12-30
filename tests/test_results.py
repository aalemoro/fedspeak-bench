import json

import pytest

from fedspeak_bench import results
from fedspeak_bench.results import ResultError


def document(**changes):
    held = {
        "schema": 1,
        "task": "reading",
        "classifier": {"kind": "model", "name": "qwen2.5:0.5b", "prompt": {"name": "paper", "sha256": "ab" * 32}},
        "sentences": {"dataset": "gtfintechlab/fomc_communication", "revision": "6b0283f", "split": "test", "n": 4, "of": 4},
        "answers": "dhn?",
        "score": {
            "n": 4,
            "unreadable": 1,
            "accuracy": 0.5,
            "accuracy_interval": [0.15, 0.85],
            "macro_f1": 0.4,
            "macro_f1_interval": [0.1, 0.8],
            "weighted_f1": 0.45,
            "weighted_f1_interval": [0.1, 0.8],
        },
    }
    held.update(changes)
    return held


def test_answers_are_one_character_each_and_come_back_as_they_went():
    answers = ["dovish", "hawkish", "neutral", None, "neutral"]
    assert results.encode(answers) == "dhn?n"
    assert results.decode("dhn?n") == answers
    assert results.encode([]) == "" and results.decode("") == []


def test_what_is_not_a_label_or_an_answer_is_refused():
    with pytest.raises(ValueError, match="not a label: 'bullish'"):
        results.encode(["hawkish", "bullish"])
    with pytest.raises(ValueError, match="not an answer: 'x'"):
        results.decode("dhx")


@pytest.mark.parametrize(
    "classifier, sentences, name",
    [
        ({"name": "qwen2.5:0.5b", "prompt": {"name": "paper"}}, {"split": "test", "n": 496, "of": 496}, "qwen2.5-0.5b__paper__test.json"),
        ({"name": "llama3.2:3b", "prompt": {"name": "definitions"}}, {"split": "test", "n": 50, "of": 496}, "llama3.2-3b__definitions__test-first-50.json"),
        ({"name": "word list"}, {"split": "all", "n": 2480, "of": 2480}, "word-list__all.json"),
        ({"name": "majority class"}, {"sample": True, "split": "sample", "n": 24, "of": 24}, "majority-class__sample.json"),
        ({"name": "hf.co/Someone/Model-GGUF:Q4_K_M", "prompt": {"name": "My Wording"}}, {"file": "mine.csv", "split": "mine", "n": 3}, "hf.co-someone-model-gguf-q4_k_m__my-wording__mine.json"),
    ],
)
def test_a_file_is_named_after_the_classifier_the_wording_and_the_sentences(classifier, sentences, name):
    assert results.file_name({"classifier": classifier, "sentences": sentences}) == name


def test_a_file_written_is_read_back_the_same(tmp_path):
    path = results.write(tmp_path / "new" / "folder", document())
    assert path.name == "qwen2.5-0.5b__paper__test.json"
    assert results.read(path) == document()
    assert path.read_bytes().endswith(b"}\n") and b"\r" not in path.read_bytes()
    assert results.load_all(tmp_path / "new" / "folder") == [document()]


@pytest.mark.parametrize(
    "changes, said",
    [
        ({"schema": 2}, "schema 2"),
        ({"task": "forecasting"}, "task 'forecasting'"),
        ({"classifier": {"kind": "oracle", "name": "x"}}, "kind"),
        ({"classifier": {"kind": "model"}}, "name"),
        ({"answers": "dhnx"}, "not an answer: 'x'"),
        ({"answers": "dhn"}, "3 answers for 4 sentences"),
        ({"answers": "dhnn"}, "counts 1 unreadable answers, the answers hold 0"),
        ({"score": {"n": 4, "unreadable": 1, "accuracy": 0.5}}, "no 'accuracy' with its interval"),
        ({"sentences": None}, "no 'sentences'"),
    ],
)
def test_a_file_that_does_not_hold_together_is_refused(tmp_path, changes, said):
    with pytest.raises(ResultError, match=said):
        results.check(document(**changes))
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(document(**changes)), encoding="utf-8")
    with pytest.raises(ResultError, match="broken.json"):
        results.read(path)


def test_what_is_not_a_results_file_is_said_in_words(tmp_path):
    with pytest.raises(ResultError, match="no such folder"):
        results.load_all(tmp_path / "missing")
    (tmp_path / "text.json").write_text("not json", encoding="utf-8")
    with pytest.raises(ResultError, match="is not JSON"):
        results.read(tmp_path / "text.json")
    with pytest.raises(ResultError, match="could not read"):
        results.read(tmp_path / "missing.json")
    with pytest.raises(ResultError, match="not an object"):
        results.check(["a", "list"])


def test_the_results_that_ship_with_the_package_all_hold_together():
    for held in results.load_all():
        results.check(held)
        assert held["sentences"]["n"] == len(held["answers"])


# The second part: a file about decisions


def remembered(**changes):
    held = {
        "schema": 1,
        "task": "remembering",
        "classifier": {"kind": "model", "name": "qwen2.5:0.5b", "prompt": {"name": "plain", "sha256": "ab" * 32}},
        "decisions": {"n": 4, "of": 273, "sha256": "cd" * 32},
        "answers": "rh?l",
        "sizes": [25, None, None, 50],
        "score": {
            "n": 4,
            "unreadable": 1,
            "decision": {"right": 2, "share": 0.5, "interval": [0.15, 0.85]},
            "decision_and_size": {"right": 1, "share": 0.25, "interval": [0.05, 0.7]},
        },
    }
    held.update(changes)
    return held


def test_a_file_about_decisions_is_named_and_read_back(tmp_path):
    path = results.write(tmp_path, remembered())
    assert path.name == "qwen2.5-0.5b__plain__decisions-first-4.json"
    assert results.read(path) == remembered()
    whole = remembered(decisions={"n": 4, "of": 4, "sha256": "cd" * 32})
    assert results.file_name(whole) == "qwen2.5-0.5b__plain__decisions.json"
    # Each task reads its own files of a folder that holds both.
    results.write(tmp_path, document())
    assert results.load_all(tmp_path) == [document()]
    assert results.load_all(tmp_path, results.REMEMBERING) == [remembered()]


@pytest.mark.parametrize(
    "changes, said",
    [
        ({"answers": "rhxl"}, "no 'answers' made of r, h, l and ?"),
        ({"answers": "dhn?"}, "no 'answers' made of r, h, l and ?"),
        ({"sizes": [25, None, None]}, "'sizes' must hold one size, or null, for each answer"),
        ({"sizes": None}, "'sizes' must hold one size, or null, for each answer"),
        ({"sizes": [25, None, None, 0.5]}, "a size is a whole number of basis points, or null"),
        ({"sizes": [25, None, None, True]}, "a size is a whole number of basis points, or null"),
        ({"decisions": {"n": 5, "of": 273, "sha256": "cd" * 32}}, "4 answers for 5 decisions and a score over 4"),
        ({"decisions": {"n": 4, "of": 273}}, "the decisions are not named by the SHA-256 of their table"),
        ({"decisions": None}, "no 'decisions'"),
        ({"classifier": {"kind": "baseline", "name": "always hold"}}, "the classifier needs the kind model and a name"),
        ({"score": {"n": 4, "unreadable": 0, "decision": {}, "decision_and_size": {}}}, "the score counts 0 unreadable answers, the answers hold 1"),
        (
            {"score": {"n": 4, "unreadable": 1, "decision": {"right": 2, "interval": [0.1, 0.9]}}},
            "the score has no 'decision_and_size' with its count and interval",
        ),
        (
            {"score": {"n": 4, "unreadable": 1, "decision": {"right": 2}, "decision_and_size": {"right": 1, "interval": [0, 1]}}},
            "the score has no 'decision' with its count and interval",
        ),
    ],
)
def test_a_file_about_decisions_that_does_not_hold_together_is_refused(changes, said):
    with pytest.raises(results.ResultError) as refused:
        results.check(remembered(**changes))
    assert said in str(refused.value)
