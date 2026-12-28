import hashlib

import pytest

from fedspeak_bench import prompts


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
