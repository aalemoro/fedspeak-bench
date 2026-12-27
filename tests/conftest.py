"""Stand-ins for the published files, with rows written for these tests."""

import hashlib

import pytest

from fedspeak_bench import data

TRAIN = (
    "index,sentence,year,label,orig_index\n"
    '0,"Inflation has eased, and a lower rate may soon be appropriate.",2019,0,0\n'
    "1,Price pressures are building and policy will need to tighten.,2005,1,1\n"
    "2,The staff reviewed market developments.,1998,2,2\n"
    "0,The vote was unanimous.,2001,2,0\n"
).encode()
TEST = (
    "\ufeffindex,sentence,year,label,orig_index\r\n"
    '7,"A sentence with a ""quoted"" word\nand a line break.",2022,1,7\r\n'
    "8,Rates were left unchanged.,2010,2,8\r\n"
).encode()
# Stand-ins for the files of ChatGPT's answers, one per split. The split
# 944601 holds the two sentences of TEST in the other order, and both with
# another label than TEST gives them: neutral where TEST says hawkish, dovish
# where it says neutral.
ANSWERS = {
    5768: (
        "true_label,original_sent,text_output\n"
        '1,Price pressures are building and policy will need to tighten.,"HAWKISH\nIt points to tightening."\n'
        '0,"Inflation has eased, and a lower rate may soon be appropriate.","NEUTRAL\nNeither hawkish nor dovish."\n'
        '2,The vote was unanimous.,"NEUTRAL\nIt reports a vote."\n'
    ).encode(),
    78516: (
        "true_label,original_sent,text_output\n"
        "2,The staff reviewed market developments.,I cannot classify this sentence.\n"
        '1,Price pressures are building and policy will need to tighten.,"HAWKISH\nTightening ahead."\n'
    ).encode(),
    944601: (
        "true_label,original_sent,text_output\n"
        '0,Rates   were left unchanged.,"NEUTRAL\nNo change is signalled."\n'
        '2,"A sentence with a ""quoted"" word\nand a line break.","HAWKISH\nIt points to tightening."\n'
    ).encode(),
}
ANSWER_ROWS = {5768: 3, 78516: 2, 944601: 2}


@pytest.fixture
def published(monkeypatch):
    """The files as a download would return them; ``asked`` lists the addresses requested."""
    from fedspeak_bench import published as answers

    files = {
        "train": ("train.csv", 4, hashlib.sha256(TRAIN).hexdigest()),
        "test": ("test.csv", 2, hashlib.sha256(TEST).hexdigest()),
    }
    monkeypatch.setattr(data, "FILES", files)
    bodies = {data.address("train"): TRAIN, data.address("test"): TEST}
    monkeypatch.setattr(
        answers,
        "FILES",
        {
            seed: (answers.FILES[seed][0], ANSWER_ROWS[seed], hashlib.sha256(body).hexdigest())
            for seed, body in ANSWERS.items()
        },
    )
    bodies.update({answers.address(seed): body for seed, body in ANSWERS.items()})
    asked = []

    def opener(url):
        asked.append(url)
        return bodies[url]

    opener.asked = asked
    opener.bodies = bodies
    # Commands download through this function.
    monkeypatch.setattr(data, "_download", opener)
    return opener
