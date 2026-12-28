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


# --- A stand-in for Ollama -------------------------------------------------

import json
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RECORDED = Path(__file__).parent / "fixtures" / "ollama"


class _StandIn(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):
        # http.server looks up the name of its own address here, which can
        # take seconds on a machine without a resolver. Not needed.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]


class OllamaStandIn:
    """Answers ``/api/version``, ``/api/tags`` and ``/api/generate`` on 127.0.0.1 the way Ollama does.

    The first two return the recorded answers. An answer to
    ``/api/generate`` is the recorded one with ``response`` replaced by what
    ``answer(prompt)`` returns; a model that is not in the recorded
    ``/api/tags`` gets Ollama's own 404. ``requests`` lists what was asked.
    """

    def __init__(self):
        self.requests: list[tuple[str, dict | None]] = []
        self.answer = lambda prompt: "NEUTRAL\nNo change is signalled."
        self.done_reason = "stop"
        self.tags = json.loads((RECORDED / "tags.json").read_text(encoding="utf-8"))
        self._generate = json.loads((RECORDED / "generate.json").read_text(encoding="utf-8"))
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, status, document):
                body = json.dumps(document).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                stand_in.requests.append((self.path, None))
                if self.path == "/api/version":
                    self._send(200, json.loads((RECORDED / "version.json").read_text(encoding="utf-8")))
                elif self.path == "/api/tags":
                    self._send(200, stand_in.tags)
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stand_in.requests.append((self.path, asked))
                if self.path != "/api/generate":
                    self._send(404, {"error": "not found"})
                elif asked["model"] not in {entry["name"] for entry in stand_in.tags["models"]}:
                    self._send(404, {"error": f"model '{asked['model']}' not found"})
                else:
                    self._send(
                        200,
                        {
                            **stand_in._generate,
                            "model": asked["model"],
                            "response": stand_in.answer(asked["prompt"]),
                            "done_reason": stand_in.done_reason,
                        },
                    )

        self._server = _StandIn(("127.0.0.1", 0), Handler)
        self.address = f"127.0.0.1:{self._server.server_address[1]}"
        self.model = self.tags["models"][0]["name"]
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self._thread.start()

    @property
    def prompts(self) -> list[str]:
        return [asked["prompt"] for path, asked in self.requests if path == "/api/generate"]

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


@pytest.fixture
def ollama_server(monkeypatch):
    # A proxy in the environment must not be asked for a local address.
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    server = OllamaStandIn()
    yield server
    server.close()
