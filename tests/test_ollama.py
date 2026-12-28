import json
import socket

import pytest

from fedspeak_bench import ollama
from fedspeak_bench.ollama import Client, Endpoint, OllamaError


@pytest.mark.parametrize(
    "address, host, port",
    [
        ("127.0.0.1:11434", "127.0.0.1", 11434),
        ("localhost", "localhost", 11434),
        ("LOCALHOST:8080", "localhost", 8080),
        ("http://127.0.0.1:11500/", "127.0.0.1", 11500),
        ("127.5.6.7", "127.5.6.7", 11434),
        ("0.0.0.0:11434", "127.0.0.1", 11434),
        ("[::1]:11434", "::1", 11434),
        ("http://[::1]", "::1", 11434),
        (" 127.0.0.1 ", "127.0.0.1", 11434),
    ],
)
def test_addresses_of_this_machine(address, host, port):
    endpoint = Endpoint.parse(address)
    assert (endpoint.host, endpoint.port) == (host, port)


def test_an_address_is_written_back_as_a_host_and_a_port():
    assert str(Endpoint.parse("localhost")) == "localhost:11434"
    assert Endpoint.parse("[::1]:1").base == "http://[::1]:1"


@pytest.mark.parametrize("address", ["192.168.1.20:11434", "ollama.example.com", "10.0.0.1", "example.com:11434", "::1:11434"])
def test_another_machine_is_refused(address):
    with pytest.raises(OllamaError, match="not this machine|not a host"):
        Endpoint.parse(address)


@pytest.mark.parametrize(
    "address", ["", "127.0.0.1:0", "127.0.0.1:99999", "127.0.0.1:port", "127.0.0.1/api", "user@127.0.0.1", "127.0.0.1?x=1", "[::1]x"]
)
def test_what_is_not_a_host_and_a_port_is_refused(address):
    with pytest.raises(OllamaError):
        Endpoint.parse(address)


def test_https_is_refused_with_the_reason():
    with pytest.raises(OllamaError, match="plain HTTP"):
        Endpoint.parse("https://127.0.0.1:11434")


def test_the_address_comes_from_the_environment_when_none_is_given():
    assert ollama.default_address({}) == "127.0.0.1:11434"
    assert ollama.default_address({"OLLAMA_HOST": " localhost:11500 "}) == "localhost:11500"
    assert ollama.default_address({"OLLAMA_HOST": ""}) == "127.0.0.1:11434"


def test_version_and_models_as_the_server_gives_them(ollama_server):
    client = Client(ollama_server.address)
    assert client.version() == "0.40.25"
    recorded = ollama_server.tags["models"]
    models = client.models()
    assert [model.name for model in models] == [entry["name"] for entry in recorded]
    first, entry = models[0], recorded[0]
    assert first.digest == entry["digest"] and len(first.digest) == 64
    assert first.size == entry["size"]
    assert first.family == entry["details"]["family"]
    assert first.parameter_size == entry["details"]["parameter_size"]
    assert first.quantization == entry["details"]["quantization_level"]
    assert first.format == entry["details"]["format"]
    assert first.described() == f"{first.parameter_size}, {first.quantization}, digest {first.digest[:12]}"


def test_a_model_is_found_by_its_name_and_a_name_without_a_tag_means_latest(ollama_server):
    client = Client(ollama_server.address)
    assert client.model(ollama_server.model).name == ollama_server.model
    ollama_server.tags = {"models": [{"name": "mine:latest", "digest": "ab" * 32}, {"name": "mine:small", "digest": "cd" * 32}]}
    assert client.model("mine").name == "mine:latest"
    assert client.model("mine:small").digest == "cd" * 32
    # What the server leaves out is left out, not invented.
    assert client.model("mine").described() == "digest abababababab"
    assert client.model("mine").quantization is None


def test_a_model_the_server_does_not_hold_is_named_with_what_to_do(ollama_server):
    with pytest.raises(OllamaError) as raised:
        Client(ollama_server.address).model("llama9:1b")
    message = str(raised.value)
    assert "does not hold 'llama9:1b'" in message
    assert f"it holds: {ollama_server.model}" in message
    assert "ollama pull llama9:1b" in message


def test_one_request_asks_for_one_whole_answer_with_the_settings(ollama_server):
    ollama_server.answer = lambda prompt: "HAWKISH\nIt points to tightening."
    reply = Client(ollama_server.address).generate(ollama_server.model, "Label this.", seed=7, max_tokens=12)
    path, asked = ollama_server.requests[-1]
    assert path == "/api/generate"
    assert asked == {
        "model": ollama_server.model,
        "prompt": "Label this.",
        "stream": False,
        "options": {"seed": 7, "temperature": 0.0, "num_predict": 12},
    }
    assert reply.text == "HAWKISH\nIt points to tightening."
    # The counts and the time are those of the recorded answer.
    assert (reply.prompt_tokens, reply.reply_tokens) == (39, 8)
    assert reply.seconds == pytest.approx(0.638803873)
    assert reply.done_reason == "stop" and not reply.cut


def test_an_answer_that_stopped_at_the_limit_says_so(ollama_server):
    ollama_server.done_reason = "length"
    assert Client(ollama_server.address).generate(ollama_server.model, "x").cut


def test_the_servers_own_words_when_it_refuses(ollama_server):
    with pytest.raises(OllamaError, match="refused /api/generate: model 'no-such-model:1b' not found"):
        Client(ollama_server.address).generate("no-such-model:1b", "x")


def test_the_recorded_refusal_is_what_the_stand_in_sends():
    recorded = json.loads((__import__("pathlib").Path(__file__).parent / "fixtures" / "ollama" / "generate-unknown-model.json").read_text())
    assert recorded == {"error": "model 'no-such-model:1b' not found"}


def test_nothing_listening_is_said_with_the_address_and_what_to_do():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    with pytest.raises(OllamaError) as raised:
        Client(f"127.0.0.1:{port}").version()
    assert f"no Ollama server answers at 127.0.0.1:{port}" in str(raised.value)
    assert "ollama serve" in str(raised.value)


def test_an_answer_that_is_not_json_is_refused(ollama_server, monkeypatch):
    client = Client(ollama_server.address)

    class Page:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"<html>not Ollama</html>"

    monkeypatch.setattr(client._opener, "open", lambda request, timeout: Page())
    with pytest.raises(OllamaError, match="not JSON"):
        client.version()


def test_a_server_that_takes_too_long_is_said_so(ollama_server, monkeypatch):
    client = Client(ollama_server.address, timeout=3)

    def slow(request, timeout):
        raise TimeoutError("timed out")

    monkeypatch.setattr(client._opener, "open", slow)
    with pytest.raises(OllamaError, match=r"did not answer /api/version within 3 s"):
        client.version()
