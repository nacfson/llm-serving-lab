# Playground

A minimal local web UI for trying out whichever OpenAI-compatible engine is running (`vLLM`, `SGLang`, `llama.cpp`). Spec: [`docs/spec/spec.md`](../docs/spec/spec.md).

- Python 3.9+ standard library only. No `pip install`, Node or build step.
- Binds to `127.0.0.1` only.
- Talks to the engine over HTTP only. It never touches `engines/`, Docker or `engines/.env`.

## Run

1. Start one engine (see [`engines/README.md`](../engines/README.md)), e.g.:
   ```bash
   docker compose --env-file engines/.env -f engines/vllm/docker-compose.yml up -d
   ```
2. Start the playground:
   ```bash
   python3 playground/server.py                       # engine at http://127.0.0.1:8000
   python3 playground/server.py --engine-url http://127.0.0.1:8001 --port 7861
   ```
3. Open <http://127.0.0.1:7860>.

The engine URL is fixed when the server starts and can't be changed from the browser. The model is whatever the engine reports first in `GET /v1/models`. If you restart or switch engines, click **Refresh**.

## Modes

| Mode | Endpoint | Use with |
| --- | --- | --- |
| Chat | `/v1/chat/completions` | Instruct models, e.g. `Qwen/Qwen2.5-3B-Instruct` |
| Complete | `/v1/completions` | Base models, e.g. `Qwen/Qwen2.5-3B` |

## Telemetry

- **TTFT**: time from sending the request to the first non-empty token, measured in the browser (so it includes proxy overhead). Only shown when streaming.
- **Speed**:
  - Streaming: `(completion_tokens - 1) / (last token time - first token time)`.
  - Non-streaming: `completion_tokens / total time`.
  - Shown with a `~` when the engine didn't report usage; the number is then based on streamed chunks and is only an estimate.
- **Tokens**: `prompt_tokens / completion_tokens` as reported by the engine. When streaming, the request sets `stream_options.include_usage`.

## Stop sequences

Separate stop sequences with commas. Escapes: `\n` is a newline, `\t` a tab, `\,` a literal comma, `\\` a backslash. Example: `\n\n, User:`.
