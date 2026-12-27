"""ChatGPT's published answers, on stand-in files written for these tests."""

import json

import pytest
from conftest import ANSWERS

from fedspeak_bench import data
from fedspeak_bench import published as answers
from fedspeak_bench.cli import main
from fedspeak_bench.data import DataError


def test_the_recorded_files_are_the_three_splits_of_the_paper():
    assert answers.SEEDS == (5768, 78516, 944601)
    assert answers.HUGGING_FACE_SEED == 944601
    assert all(rows == 496 and len(digest) == 64 for _, rows, digest in answers.FILES.values())
    assert answers.address(5768) == (
        "https://raw.githubusercontent.com/gtfintechlab/fomc-hawkish-dovish/"
        "98646987452b326507479cf641571b33814bb73f/llm_prompt_test_labels/chatgpt_lab-manual-split-combine_5768.csv"
    )
    with pytest.raises(DataError, match="no split with seed 1"):
        answers.address(1)


def test_the_paper_s_figures_are_those_of_its_table_5():
    assert answers.PAPER_WEIGHTED_F1 == {
        "rule-based": 0.5165,
        "ChatGPT-3.5-Turbo, zero-shot": 0.5868,
        "RoBERTa-large, fine-tuned": 0.7113,
    }


def test_rows_are_read_with_label_sentence_and_reply():
    rows = answers.parse(ANSWERS[5768].decode(), 5768)
    assert [row.label for row in rows] == ["hawkish", "dovish", "neutral"]
    assert rows[0].text == "Price pressures are building and policy will need to tighten."
    assert rows[0].reply == "HAWKISH\nIt points to tightening."
    assert (rows[2].seed, rows[2].row) == (5768, 2)


@pytest.mark.parametrize(
    "text, message",
    [
        ("label,sentence,reply\n1,x,y\n", "no column 'true_label'"),
        ("true_label,original_sent\n1,x\n", "no column 'text_output'"),
        ("true_label,original_sent,text_output\n7,x,y\n", "row 1: not a label: '7'"),
        ("true_label,original_sent,text_output\n", "has no rows"),
    ],
)
def test_a_file_in_another_shape_is_refused(text, message):
    with pytest.raises(DataError) as raised:
        answers.parse(text, 5768, "answers.csv")
    assert message in str(raised.value)


def test_a_file_is_downloaded_once_checked_and_cached(tmp_path, published):
    first = answers.load(78516, tmp_path)
    again = answers.load(78516, tmp_path, offline=True)
    assert first == again and len(first) == 2
    assert published.asked == [answers.address(78516)]
    assert answers.cached_path(78516, tmp_path).read_bytes() == ANSWERS[78516]
    published.bodies[answers.address(5768)] = ANSWERS[5768] + b"2,One more.,NEUTRAL\n"
    with pytest.raises(DataError, match="Nothing was kept"):
        answers.load(5768, tmp_path)


def test_sentences_are_matched_by_text_whatever_the_order_and_the_spacing(tmp_path, published):
    test = data.load("test", tmp_path)
    pairs, missing = answers.match(test, answers.load(944601, tmp_path))
    assert missing == []
    assert [(sentence.id, answer.row) for sentence, answer in pairs] == [("test:0", 1), ("test:1", 0)]
    # "Rates   were left unchanged." in the published file, single spaces in the dataset.
    assert pairs[1][1].text != pairs[1][0].text
    # Both sentences carry another label in the published file.
    assert [(sentence.label, answer.label) for sentence, answer in pairs] == [("hawkish", "neutral"), ("neutral", "dovish")]


def test_a_text_that_occurs_twice_is_paired_in_order_and_an_unknown_one_is_reported():
    sentences = data.parse_csv("sentence,label\nSame words.,0\nSame words.,1\nOnly here.,2\n", "test")
    rows = answers.parse(
        "true_label,original_sent,text_output\n1,Same words.,HAWKISH\n0,Same words.,DOVISH\n2,Only there.,NEUTRAL\n", 1
    )
    pairs, missing = answers.match(sentences, rows)
    assert [(sentence.row, answer.row) for sentence, answer in pairs] == [(0, 0), (1, 1)]
    assert [sentence.text for sentence in missing] == ["Only here."]


def run(capsys, *arguments):
    status = main(list(arguments))
    captured = capsys.readouterr()
    return status, captured.out, captured.err


def test_the_command_scores_the_three_splits_and_sets_the_means_beside_the_paper(capsys, tmp_path, published):
    status, out, err = run(capsys, "published", "--cache-dir", str(tmp_path), "--resamples", "50")
    lines = out.splitlines()
    assert (status, err) == (0, "")
    assert lines[1] == "(gtfintechlab/fomc-hawkish-dovish at 98646987452b, llm_prompt_test_labels/)"
    assert lines[3].split() == ["classifier", "split", "sentences", "accuracy", "weighted", "F1", "unreadable"]
    # ChatGPT on 5768: two of three right; on 78516 one reply is not a label; on 944601 both wrong
    # against the file's own labels and both right against the labels of the dataset.
    assert lines[6].startswith("ChatGPT-3.5-Turbo, zero-shot      944601          2  0.000 [0.000, 0.658]  0.000 [")
    assert lines[4].startswith("ChatGPT-3.5-Turbo, zero-shot      5768            3  0.667 [0.208, 0.939]  0.556 [")
    assert lines[5].startswith("ChatGPT-3.5-Turbo, zero-shot      78516           2  0.500 ") and lines[5].endswith(" 1")
    assert [line.split()[-1] for line in lines[4:13]] == ["0", "1", "0", "0", "0", "0", "0", "0", "0"]
    table = lines[lines.index("") + 1 :]
    start = next(i for i, line in enumerate(lines) if line.startswith("weighted F1, mean of the three splits"))
    assert lines[start].split()[-2:] == ["here", "paper"]
    assert [line.split()[-2:] for line in lines[start + 1 : start + 6]] == [
        ["0.2778", "-"],
        ["-", "0.5165"],
        ["0.3519", "0.5868"],
        ["0.4074", "-"],
        ["-", "0.7113"],
    ]
    assert (
        "Split 944601 is the one on Hugging Face: 2 of its 2 test sentences are in the published file, "
        "2 of them with another label there." in lines
    )
    assert "Against the Hugging Face labels, ChatGPT's answers on split 944601 score 1.000 [1.000, 1.000]." in lines
    assert table


def test_the_command_as_json(capsys, tmp_path, published):
    _, out, _ = run(capsys, "published", "--cache-dir", str(tmp_path), "--json", "--resamples", "20")
    document = json.loads(out)
    assert document["source"]["commit"] == answers.COMMIT
    chatgpt, word_list, majority = document["classifiers"]
    assert chatgpt["name"] == "ChatGPT-3.5-Turbo, zero-shot"
    assert chatgpt["splits"]["78516"]["unreadable"] == 1
    assert chatgpt["mean_weighted_f1"] == 0.3519
    assert word_list["mean_weighted_f1"] == 0.4074
    assert majority["mean_weighted_f1"] == 0.2778
    assert len(word_list["lexicon_sha256"]) == 64
    assert majority["label"] == {"5768": "dovish", "78516": "hawkish", "944601": "dovish"}
    assert document["paper"]["figures"]["RoBERTa-large, fine-tuned"] == 0.7113
    assert document["hugging_face_split"] == {
        "seed": 944601,
        "sentences": 2,
        "found": 2,
        "with_another_label": 2,
        "chatgpt_against_its_labels": document["hugging_face_split"]["chatgpt_against_its_labels"],
    }
    assert document["hugging_face_split"]["chatgpt_against_its_labels"]["accuracy"] == 1.0


def test_offline_without_the_files_fails_with_what_to_do(capsys, tmp_path, published):
    status, out, err = run(capsys, "published", "--offline", "--cache-dir", str(tmp_path))
    assert (status, out) == (1, "")
    assert "is not in the cache" in err and "fedspeak-bench fetch" in err
    assert published.asked == []


def test_paired_prints_how_far_apart_the_two_are_split_by_split(capsys, tmp_path, published):
    status, out, _ = run(capsys, "published", "--paired", "--cache-dir", str(tmp_path), "--resamples", "50")
    lines = out.splitlines()
    assert status == 0
    assert lines[0] == "Weighted F1 on the same sentences: ChatGPT-3.5-Turbo, zero-shot minus word list (cbdiff 0.1.0)"
    assert lines[2].split() == ["split", "sentences", "ChatGPT", "word", "list", "difference"]
    # 0.556 against 0.556, 0.500 against 0.333, 0.000 against 0.333.
    assert [line.split()[:5] for line in lines[3:6]] == [
        ["5768", "3", "0.556", "0.556", "+0.000"],
        ["78516", "2", "0.500", "0.333", "+0.167"],
        ["944601", "2", "0.000", "0.333", "-0.333"],
    ]
    assert all(line.split()[5].startswith("[") and line.endswith("]") for line in lines[3:6])
    assert lines[-1].startswith("An interval that contains 0 does not separate the two: ")
    assert "(50 resamples, seed 0)" in lines[-2]


def test_the_json_holds_the_paired_table_too(capsys, tmp_path, published):
    _, out, _ = run(capsys, "published", "--cache-dir", str(tmp_path), "--json", "--resamples", "20")
    paired = json.loads(out)["paired"]
    assert (paired["statistic"], paired["first"]) == ("weighted F1", "ChatGPT-3.5-Turbo, zero-shot")
    assert paired["second"].startswith("word list")
    assert paired["splits"]["78516"]["difference"] == 0.1667
    assert paired["splits"]["944601"]["first"] == 0.0
    assert set(paired["splits"]["5768"]) == {"first", "second", "difference", "interval", "separates"}
