"""A small client for a local Ollama server.

Only what the benchmark needs: the server's version, the models it holds
and one answer to one prompt, over Ollama's HTTP API with the standard
library. The server has to be on this machine. The sentences are under
CC BY-NC 4.0 and the benchmark is about local models, so an address that
is not a loopback address is refused instead of being sent the sentences.

Requests go straight to the server: a proxy configured in the environment
is not used for them.
"""

from __future__ import annotations

import ipaddress
import json
import os
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass

DEFAULT_PORT = 11434
DEFAULT_ADDRESS = f"127.0.0.1:{DEFAULT_PORT}"


class OllamaError(Exception):
    """The server could not be asked, or refused."""


@dataclass(frozen=True)
class Endpoint:
    """A loopback host and a port."""

    host: str
    port: int

    @classmethod
    def parse(cls, address: str) -> "Endpoint":
        """Read ``127.0.0.1:11434``, ``localhost``, ``http://[::1]:11434`` and the like.

        ``0.0.0.0``, which Ollama accepts as an address to listen on, is read
        as 127.0.0.1. Anything that is not this machine is refused.
        """
        text = address.strip()
        if text.startswith("https://"):
            raise OllamaError(f"{address!r}: a local Ollama server speaks plain HTTP")
        if text.startswith("http://"):
            text = text[len("http://") :]
        text = text.rstrip("/")
        if not text or any(mark in text for mark in "/?#@"):
            raise OllamaError(f"not a host and a port: {address!r}")
        host, port = text, str(DEFAULT_PORT)
        if text.startswith("["):
            host, _, rest = text[1:].partition("]")
            if rest.startswith(":"):
                port = rest[1:]
            elif rest:
                raise OllamaError(f"not a host and a port: {address!r}")
        elif text.count(":") == 1:
            host, _, port = text.partition(":")
        if not port.isdigit() or not 0 < int(port) < 65536:
            raise OllamaError(f"not a port: {port!r} in {address!r}")
        host = host.lower()
        if host == "0.0.0.0":
            host = "127.0.0.1"
        if host != "localhost":
            try:
                local = ipaddress.ip_address(host).is_loopback
            except ValueError:
                local = False
            if not local:
                raise OllamaError(
                    f"{address!r} is not this machine: fedspeak-bench sends the sentences only to a local server "
                    "(localhost, 127.0.0.1 or ::1)"
                )
        return cls(host, int(port))

    @property
    def base(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}"

    def __str__(self) -> str:
        return self.base[len("http://") :]


@dataclass(frozen=True)
class Model:
    """A model the server holds, as ``/api/tags`` describes it."""

    name: str
    digest: str
    size: int | None
    family: str | None
    parameter_size: str | None
    quantization: str | None
    format: str | None

    def described(self) -> str:
        """``494.03M, Q4_K_M, digest 005f95c74751``, with what the server told."""
        parts = [part for part in (self.parameter_size, self.quantization) if part]
        parts.append(f"digest {self.digest[:12]}" if self.digest else "no digest")
        return ", ".join(parts)


@dataclass(frozen=True)
class Reply:
    """One answer of a model."""

    text: str
    done_reason: str | None
    prompt_tokens: int
    reply_tokens: int
    seconds: float

    @property
    def cut(self) -> bool:
        """Whether the answer stopped at the limit of tokens instead of ending by itself."""
        return self.done_reason == "length"


def default_address(environment: "os._Environ[str] | dict[str, str] | None" = None) -> str:
    """``$OLLAMA_HOST`` when it is set, else 127.0.0.1:11434."""
    environment = os.environ if environment is None else environment
    return environment.get("OLLAMA_HOST", "").strip() or DEFAULT_ADDRESS


class Client:
    """Asks one local server."""

    def __init__(self, address: str | None = None, *, timeout: float = 600.0) -> None:
        self.endpoint = Endpoint.parse(default_address() if address is None else address)
        self.timeout = timeout
        # No proxy: the server is on this machine.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def version(self) -> str:
        """The server's version, as ``/api/version`` gives it."""
        return str(self._ask("/api/version").get("version", "")) or "unknown"

    def models(self) -> list[Model]:
        """The models the server holds, in the order of ``/api/tags``."""
        held = self._ask("/api/tags").get("models")
        if not isinstance(held, list):
            raise OllamaError(f"{self.endpoint} answered /api/tags without a list of models")
        return [_model(entry) for entry in held if isinstance(entry, dict) and entry.get("name")]

    def model(self, name: str) -> Model:
        """The model called ``name``, or ``name:latest`` when ``name`` has no tag."""
        held = self.models()
        wanted = {name} if ":" in name else {name, f"{name}:latest"}
        for model in held:
            if model.name in wanted:
                return model
        there = ", ".join(model.name for model in held) or "none"
        raise OllamaError(
            f"the server at {self.endpoint} does not hold {name!r} (it holds: {there}). Get it with: ollama pull {name}"
        )

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        seed: int = 1,
        temperature: float = 0.0,
        max_tokens: int = 48,
    ) -> Reply:
        """One answer to ``prompt``, not streamed, through the model's own chat template."""
        answer = self._ask(
            "/api/generate",
            {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"seed": seed, "temperature": temperature, "num_predict": max_tokens},
            },
        )
        return Reply(
            text=str(answer.get("response") or ""),
            done_reason=answer.get("done_reason"),
            prompt_tokens=_count(answer.get("prompt_eval_count")),
            reply_tokens=_count(answer.get("eval_count")),
            seconds=_count(answer.get("total_duration")) / 1e9,
        )

    def _ask(self, path: str, body: dict[str, object] | None = None) -> dict[str, object]:
        request = urllib.request.Request(
            self.endpoint.base + path,
            data=None if body is None else json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"} if body is not None else {},
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as reply:
                raw = reply.read()
        except urllib.error.HTTPError as error:
            # Ollama explains itself in a JSON body: {"error": "model 'x' not found"}.
            raise OllamaError(f"Ollama at {self.endpoint} refused {path}: {_explained(error)}") from error
        except (socket.timeout, TimeoutError) as error:
            raise OllamaError(f"Ollama at {self.endpoint} did not answer {path} within {self.timeout:g} s") from error
        except (urllib.error.URLError, ConnectionError, OSError) as error:
            reason = getattr(error, "reason", error)
            if isinstance(reason, (socket.timeout, TimeoutError)):
                raise OllamaError(
                    f"Ollama at {self.endpoint} did not answer {path} within {self.timeout:g} s"
                ) from error
            raise OllamaError(
                f"no Ollama server answers at {self.endpoint} ({reason}). Start it with: ollama serve"
            ) from error
        try:
            answer = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise OllamaError(f"{self.endpoint} answered {path} with something that is not JSON") from error
        if not isinstance(answer, dict):
            raise OllamaError(f"{self.endpoint} answered {path} with JSON that is not an object")
        return answer


def _model(entry: dict[str, object]) -> Model:
    details = entry.get("details")
    details = details if isinstance(details, dict) else {}
    size = entry.get("size")
    return Model(
        name=str(entry["name"]),
        digest=str(entry.get("digest") or ""),
        size=size if isinstance(size, int) and not isinstance(size, bool) else None,
        family=_text(details.get("family")),
        parameter_size=_text(details.get("parameter_size")),
        quantization=_text(details.get("quantization_level")),
        format=_text(details.get("format")),
    )


def _text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _explained(error: urllib.error.HTTPError) -> str:
    try:
        said = json.loads(error.read().decode("utf-8")).get("error")
    except (UnicodeDecodeError, ValueError, AttributeError, OSError):
        said = None
    return str(said) if said else f"HTTP {error.code}"
