# Answers of an Ollama server

What the stand-in server of the tests (`tests/conftest.py`) sends back.

| File | Request | Where it comes from |
| --- | --- | --- |
| `version.json` | `GET /api/version` | Recorded from Ollama 0.40.25 on a GitHub-hosted Linux runner, 22 December 2026 |
| `generate.json` | `POST /api/generate` | Recorded the same day: `smollm2:135m` asked for the capital of France, with its token counts and its durations in nanoseconds |
| `generate-unknown-model.json` | `POST /api/generate` | Recorded on 23 December 2026: the body sent with status 404 for a model the server does not hold |
| `tags.json` | `GET /api/tags` | Written by hand in the shape the Ollama documentation gives, with a digest of zeros, until an answer of a real server replaces it |

The three recorded files were taken byte for byte by the `Record Ollama` workflow of [Vigil](https://github.com/aalemoro/Vigil), a project of the same author. None of them holds anything of the dataset.
