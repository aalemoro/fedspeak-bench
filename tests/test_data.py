"""Reading and fetching the sentences, without the network.

The rows used here were written for these tests. No row of the dataset is
in this repository.
"""

import pytest
from conftest import TEST, TRAIN

from fedspeak_bench import data
from fedspeak_bench.data import DataError

def test_rows_become_sentences_with_their_label_and_year():
    sentences = data.parse_csv(TRAIN.decode(), "train")
    assert [sentence.label for sentence in sentences] == ["dovish", "hawkish", "neutral", "neutral"]
    assert sentences[0].text == "Inflation has eased, and a lower rate may soon be appropriate."
    assert sentences[1].year == 2005
    assert data.count_labels(sentences) == {"dovish": 1, "hawkish": 1, "neutral": 2}


def test_a_sentence_is_named_by_its_split_and_row_not_by_the_index_column():
    sentences = data.parse_csv(TRAIN.decode(), "train")
    # The index column says 0 twice; the rows are 0 and 3.
    assert [sentence.id for sentence in sentences] == ["train:0", "train:1", "train:2", "train:3"]


def test_quotes_line_breaks_and_a_byte_order_mark_are_read(tmp_path):
    path = tmp_path / "test.csv"
    path.write_bytes(TEST)
    first, second = data.read_csv(path)
    assert first.text == 'A sentence with a "quoted" word\nand a line break.'
    assert (first.split, first.label, first.year) == ("test", "hawkish", 2022)
    assert second.id == "test:1"


def test_labels_may_be_words_and_the_year_may_be_missing():
    sentences = data.parse_csv("sentence,label\nRates rose.,Hawkish\nNothing changed.,neutral\n", "mine")
    assert [(sentence.label, sentence.year) for sentence in sentences] == [("hawkish", None), ("neutral", None)]


@pytest.mark.parametrize(
    "text, message",
    [
        ("text,label\nRates rose.,1\n", "no column 'sentence'"),
        ("sentence,sentiment\nRates rose.,1\n", "no column 'label'"),
        ("sentence,label\nRates rose.,5\n", "row 1: not a label: '5'"),
        ("sentence,label\nRates rose.,1\n ,2\n", "row 2: empty sentence"),
        ("sentence,label,year\nRates rose.,1,last year\n", "row 1: year is not a number"),
        ("sentence,label\n", "has no rows"),
        ("", "no column 'sentence' (columns: none)"),
    ],
)
def test_a_file_in_another_shape_is_refused_with_the_place(text, message):
    with pytest.raises(DataError) as raised:
        data.parse_csv(text, "mine", "mine.csv")
    assert message in str(raised.value)
    assert "mine.csv" in str(raised.value)


def test_a_file_that_cannot_be_read_is_a_data_error(tmp_path):
    with pytest.raises(DataError, match="could not read"):
        data.read_csv(tmp_path / "absent.csv")
    binary = tmp_path / "binary.csv"
    binary.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(DataError, match="not UTF-8"):
        data.read_csv(binary)


def test_the_address_and_the_cache_path_carry_the_revision(tmp_path):
    assert data.address("test") == (
        f"https://huggingface.co/datasets/gtfintechlab/fomc_communication/resolve/{data.REVISION}/test.csv"
    )
    assert data.cached_path("train", tmp_path) == (
        tmp_path / "gtfintechlab" / "fomc_communication" / data.REVISION / "train.csv"
    )
    with pytest.raises(DataError, match="no split named 'validation'"):
        data.address("validation")


def test_the_recorded_files_are_the_two_of_27_december_2026():
    assert data.FILES["train"][:2] == ("train.csv", 1984)
    assert data.FILES["test"][:2] == ("test.csv", 496)
    assert all(len(digest) == 64 for _, _, digest in data.FILES.values())


def test_a_file_is_downloaded_once_and_then_read_from_the_cache(tmp_path, published):
    first = data.load("train", tmp_path, opener=published)
    again = data.load("train", tmp_path, opener=published)
    assert first == again
    assert len(first) == 4
    assert published.asked == [data.address("train")]
    assert data.cached_path("train", tmp_path).read_bytes() == TRAIN


def test_refresh_downloads_again(tmp_path, published):
    data.fetch("test", tmp_path, opener=published)
    data.fetch("test", tmp_path, opener=published, refresh=True)
    assert published.asked == [data.address("test")] * 2


def test_offline_reads_the_cache_and_never_asks(tmp_path, published):
    with pytest.raises(DataError, match="not in the cache"):
        data.fetch("test", tmp_path, offline=True, opener=published)
    assert published.asked == []
    data.fetch("test", tmp_path, opener=published)
    assert data.fetch("test", tmp_path, offline=True, opener=published).name == "test.csv"
    assert len(published.asked) == 1


def test_a_download_with_another_checksum_is_not_kept(tmp_path, published):
    published.bodies[data.address("test")] = TEST + b"9,One more row.,2011,2,9\r\n"
    with pytest.raises(DataError, match="Nothing was kept"):
        data.fetch("test", tmp_path, opener=published)
    assert not data.cached_path("test", tmp_path).exists()
    assert list(tmp_path.rglob("*.part")) == []


def test_a_cached_file_that_was_changed_is_refused(tmp_path, published):
    path = data.fetch("test", tmp_path, opener=published)
    path.write_bytes(TEST.replace(b"unchanged", b"raised"))
    with pytest.raises(DataError, match="not the file this version was written for"):
        data.load("test", tmp_path, opener=published)
    # Asking for it again replaces it.
    assert len(data.load("test", tmp_path, opener=published, refresh=True)) == 2


def test_a_failed_download_is_a_data_error(tmp_path, published):
    def unreachable(url):
        raise OSError("no route to host")

    with pytest.raises(DataError, match="could not download .* no route to host"):
        data.fetch("train", tmp_path, opener=unreachable)


def test_the_row_count_is_checked_too(tmp_path, published, monkeypatch):
    name, _, digest = data.FILES["test"]
    monkeypatch.setitem(data.FILES, "test", (name, 3, digest))
    with pytest.raises(DataError, match="has 2 rows, expected 3"):
        data.load("test", tmp_path, opener=published)


def test_the_default_cache_directory_follows_the_environment(monkeypatch, tmp_path):
    monkeypatch.setenv("FEDSPEAK_BENCH_CACHE_DIR", str(tmp_path / "chosen"))
    assert data.default_cache_dir() == tmp_path / "chosen"
    monkeypatch.delenv("FEDSPEAK_BENCH_CACHE_DIR")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert data.default_cache_dir() == tmp_path / "xdg" / "fedspeak-bench"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert data.default_cache_dir().parts[-2:] == (".cache", "fedspeak-bench")


def test_the_sample_is_24_sentences_of_this_project_s_own():
    sentences = data.sample()
    assert len(sentences) == 24
    assert data.count_labels(sentences) == {"dovish": 8, "hawkish": 6, "neutral": 10}
    assert all(sentence.split == "sample" and sentence.year for sentence in sentences)
    assert len({sentence.text for sentence in sentences}) == 24


# --- The download itself: a refusal that may pass is tried again -------------


class _Body:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self.body


def _refusal(code):
    import urllib.error

    return urllib.error.HTTPError("https://example.org/file.csv", code, "Backend.max_conn reached", {}, None)


@pytest.fixture
def network(monkeypatch):
    """``urlopen`` replaced by a list of outcomes, taken in order; pauses are recorded, not slept."""
    outcomes, asked, pauses = [], [], []

    def urlopen(request, timeout):
        asked.append((request.full_url, request.get_header("User-agent"), timeout))
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _Body(outcome)

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(data.time, "sleep", pauses.append)
    urlopen.outcomes, urlopen.asked, urlopen.pauses = outcomes, asked, pauses
    return urlopen


def test_a_download_that_is_refused_for_now_is_tried_again(network):
    # What raw.githubusercontent.com answered one job of seventeen on 28 December 2026.
    network.outcomes += [_refusal(503), b"the file"]
    assert data._download("https://example.org/file.csv") == b"the file"
    assert len(network.asked) == 2 and network.pauses == [2.0]
    assert network.asked[0][1].startswith("fedspeak-bench/") and network.asked[0][2] == 60


def test_three_attempts_and_then_the_refusal_is_the_answer(network):
    import urllib.error

    network.outcomes += [_refusal(503), _refusal(429), _refusal(503), b"never reached"]
    with pytest.raises(urllib.error.HTTPError) as raised:
        data._download("https://example.org/file.csv")
    assert raised.value.code == 503
    assert len(network.asked) == 3 and network.pauses == [2.0, 6.0]


def test_a_plain_no_is_not_asked_twice(network):
    import urllib.error

    network.outcomes += [_refusal(404), b"never reached"]
    with pytest.raises(urllib.error.HTTPError):
        data._download("https://example.org/file.csv")
    assert len(network.asked) == 1 and network.pauses == []


def test_a_connection_that_fails_is_tried_again_too(network):
    import urllib.error

    network.outcomes += [urllib.error.URLError("connection reset"), TimeoutError("timed out"), b"the file"]
    assert data._download("https://example.org/file.csv") == b"the file"
    assert network.pauses == [2.0, 6.0]


def test_a_download_that_keeps_failing_is_a_data_error_with_the_reason(network, tmp_path):
    network.outcomes += [_refusal(503)] * 3
    with pytest.raises(DataError, match="could not download .*: HTTP Error 503"):
        data.fetch("test", tmp_path)
    assert not any(tmp_path.rglob("*.csv"))
