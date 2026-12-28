# Answers of an Ollama server

What the stand-in server of the tests (`tests/conftest.py`) sends back.

| File | Request | Where it comes from |
| --- | --- | --- |
| `version.json` | `GET /api/version` | Recorded from Ollama 0.40.25 on a GitHub-hosted Linux runner, 22 December 2026 |
| `generate.json` | `POST /api/generate` | Recorded the same day: `smollm2:135m` asked for the capital of France, with its token counts and its durations in nanoseconds |
| `generate-unknown-model.json` | `POST /api/generate` | Recorded on 23 December 2026: the body sent with status 404 for a model the server does not hold |
| `tags.json` | `GET /api/tags` | Recorded from Ollama 0.40.26 on 28 December 2026 by the `Models` workflow of this repository ([run 52234467206](https://github.com/aalemoro/fedspeak-bench/actions/runs/52234467206), job "qwen2.5:0.5b, definitions"): the server holds one model, `qwen2.5:0.5b`. SHA-256 `5b2d40073821…`, as the job printed it |

The first three files were taken byte for byte by the `Record Ollama` workflow of Vigil, another project of the same author, from an earlier version of the server; the tests take the version number from `version.json` and the model from `tags.json`, and do not need the two to come from one server. Beside the fields the documentation lists, the real `/api/tags` answer has `context_length`, `embedding_length` and `runner` under `details`, and a list of `capabilities`; the client reads none of them. No file here holds anything of the dataset.
