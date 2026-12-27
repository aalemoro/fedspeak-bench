import pytest

from fedspeak_bench.baselines import MajorityClass, WordList, word_list_identity


def test_majority_class_answers_the_most_frequent_label_to_everything():
    majority = MajorityClass.of(["neutral", "dovish", "neutral", "hawkish"])
    assert majority.label == "neutral"
    assert majority.classify("Inflation is far too high.") == "neutral"


def test_a_tie_goes_to_the_first_label_in_the_dataset_s_order():
    assert MajorityClass.of(["neutral", "hawkish"]).label == "hawkish"
    assert MajorityClass.of(["hawkish", "dovish", "neutral"]).label == "dovish"


def test_majority_class_needs_labels():
    with pytest.raises(ValueError, match="no labels"):
        MajorityClass.of([])
    with pytest.raises(ValueError, match="not a label"):
        MajorityClass.of(["neutral", "positive"])


@pytest.fixture(scope="module")
def word_list():
    return WordList()


@pytest.mark.parametrize(
    "sentence, label",
    [
        ("Inflation remains elevated.", "hawkish"),
        ("The Committee decided to lower the target range for the federal funds rate.", "dovish"),
        # One phrase on each side: level.
        ("Upside risks to inflation had increased; however, economic activity had weakened.", "neutral"),
        # Nothing the list knows.
        ("The staff presented a review of the balance sheet.", "neutral"),
        ("", "neutral"),
    ],
)
def test_the_side_with_more_phrases_wins_and_level_is_neutral(word_list, sentence, label):
    assert word_list.classify(sentence) == label


def test_the_phrases_behind_an_answer_can_be_read(word_list):
    phrases = word_list.phrases("Job gains have slowed, and inflation remains elevated.")
    assert phrases == [("dovish", "job gains ... slowed"), ("hawkish", "inflation ... elevated")]


def test_a_text_of_several_sentences_is_counted_sentence_by_sentence(word_list):
    text = "Inflation remains elevated. Wage growth is strong. Economic activity has weakened."
    assert [direction for direction, _ in word_list.phrases(text)] == ["hawkish", "hawkish", "dovish"]
    assert word_list.classify(text) == "hawkish"


def test_the_word_list_is_named_by_version_and_checksum():
    identity = word_list_identity()
    assert identity["cbdiff"]
    assert len(identity["lexicon_sha256"]) == 64
    # The commit named in pyproject.toml carries this list.
    assert identity["lexicon_sha256"] == "f4b1a2f18e3be7f48f4ae57c5092ff938becde6bf6946f1ef08b3d176397007f"
