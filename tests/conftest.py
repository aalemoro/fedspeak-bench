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


@pytest.fixture
def published(monkeypatch):
    """The two files as a download would return them; ``asked`` lists the addresses requested."""
    files = {
        "train": ("train.csv", 4, hashlib.sha256(TRAIN).hexdigest()),
        "test": ("test.csv", 2, hashlib.sha256(TEST).hexdigest()),
    }
    monkeypatch.setattr(data, "FILES", files)
    bodies = {data.address("train"): TRAIN, data.address("test"): TEST}
    asked = []

    def opener(url):
        asked.append(url)
        return bodies[url]

    opener.asked = asked
    opener.bodies = bodies
    # Commands download through this function.
    monkeypatch.setattr(data, "_download", opener)
    return opener
