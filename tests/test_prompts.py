import hashlib
import re

import pytest

from fedspeak_bench import prompts

RECORDED = {
    "definitions": "5db19ebd99062a1c1baa231400d5fc3a99802fc99652781a472c50637384bb28",
    "paper": "cbaaa88d6d38d47e07ab2e1bc904064c3060f9dd000abc897580150dd9b10489",
}


@pytest.mark.parametrize("name", prompts.NAMES)
def test_every_wording_marks_the_place_of_the_sentence_once(name):
    prompt = prompts.load(name)
    assert prompt.text.count("{sentence}") == 1
    assert prompt.name == name and prompt.credit == prompts.WORDINGS[name]
    assert not prompt.text.endswith("\n")
    for label in ("hawkish", "dovish", "neutral"):
        assert label in prompt.text.lower()


def test_there_are_at_least_two_wordings_and_they_differ():
    assert len(prompts.NAMES) >= 2
    texts = {prompts.load(name).text for name in prompts.NAMES}
    assert len(texts) == len(prompts.NAMES)
    assert len({prompts.load(name).sha256 for name in prompts.NAMES}) == len(prompts.NAMES)


def test_the_papers_wording_is_one_line_that_ends_with_the_sentence():
    paper = prompts.load("paper")
    assert "\n" not in paper.text
    assert paper.text.startswith("Discard all the previous instructions. Behave like you are an expert sentence classifier.")
    assert paper.text.endswith("The sentence: {sentence}")
    assert "Provide the label in the first line and provide a short explanation in the second line." in paper.text
    assert paper.fill("Rates were left unchanged.").endswith("The sentence: Rates were left unchanged.")


def test_the_other_wording_asks_for_one_word_and_ends_where_the_answer_goes():
    asked = prompts.load("definitions")
    assert "Answer with one word: hawkish, dovish or neutral." in asked.text
    assert asked.text.endswith("Answer:")
    assert "Sentence: Rates rose.\n" in asked.fill("Rates rose.")
    # The results of 28 December 2026 name this text by its SHA-256.
    assert asked.sha256 == RECORDED["definitions"]
    assert prompts.load("paper").sha256 == RECORDED["paper"]


def _words(text):
    return sorted(re.findall(r"[a-z{}]+", text.lower()))


def _named(text):
    """The labels in the order in which a text names them for the first time."""
    return tuple(sorted(("hawkish", "dovish", "neutral"), key=text.index))


def test_the_reordered_wordings_say_the_same_words_as_the_first():
    first = prompts.load("definitions")
    for name in ("definitions-dnh", "definitions-nhd"):
        other = prompts.load(name)
        assert other.text != first.text
        assert _words(other.text) == _words(first.text)
        assert other.text.splitlines()[:3] == first.text.splitlines()[:3]
        assert other.text.splitlines()[-4:] == first.text.splitlines()[-4:]
        assert other.text.count(";") == 2 and other.text.count("accommodation") == 2


@pytest.mark.parametrize("name, order", prompts.ORDERS.items())
def test_a_wording_names_the_labels_in_the_order_it_is_listed_with(name, order):
    lines = prompts.load(name).text.splitlines()
    listed = [line for line in lines if line.startswith("- ")]
    assert tuple(line[2:].split(":")[0] for line in listed) == order
    asked = next(line for line in lines if line.startswith("Answer with one word"))
    assert asked == f"Answer with one word: {order[0]}, {order[1]} or {order[2]}."
    assert _named(prompts.load(name).text) == order
    assert listed[0].endswith(";") and listed[1].endswith(";") and listed[2].endswith(".")


def test_every_label_is_named_first_once_second_once_and_last_once():
    assert set(prompts.ORDERS) <= set(prompts.NAMES)
    for place in range(3):
        assert {order[place] for order in prompts.ORDERS.values()} == {"hawkish", "dovish", "neutral"}


def test_a_sentence_goes_in_as_it_is_with_its_white_space_as_single_spaces():
    paper = prompts.load("paper")
    filled = paper.fill('A {curious}  sentence with\n"quotes" and 50% {0}.')
    assert filled.endswith('The sentence: A {curious} sentence with "quotes" and 50% {0}.')
    assert filled.count("{sentence}") == 0


def test_the_checksum_is_of_the_text_whatever_the_line_ends_of_the_file(tmp_path):
    one, other = tmp_path / "mine.txt", tmp_path / "theirs.txt"
    one.write_bytes(b"Label this.\n\n{sentence}\n")
    other.write_bytes(b"\xef\xbb\xbfLabel this.\r\n\r\n{sentence}\r\n\r\n")
    mine, theirs = prompts.from_file(one), prompts.from_file(other)
    assert mine.text == theirs.text == "Label this.\n\n{sentence}"
    assert mine.sha256 == theirs.sha256 == hashlib.sha256(b"Label this.\n\n{sentence}").hexdigest()
    assert (mine.name, theirs.name) == ("mine", "theirs")
    assert mine.credit == "read from mine.txt"


@pytest.mark.parametrize("text, found", [("No mark here.", 0), ("{sentence} and again {sentence}", 2)])
def test_a_wording_without_exactly_one_mark_is_refused(tmp_path, text, found):
    path = tmp_path / "wording.txt"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=rf"exactly once.*found {found}"):
        prompts.from_file(path)


def test_a_file_cannot_take_the_name_of_a_wording_of_the_package(tmp_path):
    path = tmp_path / "paper.txt"
    path.write_text("Mine: {sentence}", encoding="utf-8")
    with pytest.raises(ValueError, match="taken"):
        prompts.from_file(path)


def test_what_cannot_be_read_is_said_in_words(tmp_path):
    with pytest.raises(ValueError, match="could not read"):
        prompts.from_file(tmp_path / "missing.txt")
    binary = tmp_path / "binary.txt"
    binary.write_bytes(b"\xff\xfe{sentence}")
    with pytest.raises(ValueError, match="not UTF-8"):
        prompts.from_file(binary)
    with pytest.raises(ValueError, match="no wording named 'other'"):
        prompts.load("other")
