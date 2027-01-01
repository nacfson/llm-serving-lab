# Specification: Local LLM Playground (`playground/`)

## 1. Purpose
Provide a minimal, private, local web playground for interactively testing any running OpenAI-compatible inference engine (`vLLM`, `SGLang`, `llama.cpp`, etc.) and tuning generation parameters (temperature, top-p, max tokens, etc.) without coupling UI logic to the serving or benchmarking codebase.

---

## 2. Architectural Principles & Isolation Boundary

- **Thin HTTP Wrapper Only:** `playground/` must never import from `engines/` or `bench/`, must never read `engines/.env`, and must never invoke `docker` or manage engine lifecycles.
- **Single Contract:** All communication with the inference engine happens strictly over local HTTP against a single engine base URL fixed at server startup (`--engine-url`, default: `http://127.0.0.1:8000`) using standard OpenAI-compatible endpoints:
  - `GET /v1/models`
  - `POST /v1/chat/completions`
  - `POST /v1/completions`
- **Zero External Dependencies:**
  - **Backend (`playground/server.py`):** Python 3 standard library only (`http.server`, `urllib.request`, `json`). Serves static assets and acts as a thin local reverse proxy (only the routes listed in §4, forwarded to `{engine-url}/v1/*`) to avoid browser CORS issues and support SSE streaming cleanly.
  - **Frontend (`playground/static/`):** Vanilla HTML, CSS, and JavaScript (no Node.js, no `npm`, no build/bundler step).

### Planned Directory Layout
```text
playground/
├── server.py          # Local static file server + thin HTTP/SSE proxy
├── static/
│   ├── index.html     # 2-column HF Playground-style layout
│   ├── style.css      # Minimal neutral styling
│   └── app.js         # In-memory state, SSE streaming, raw view toggle
└── README.md          # Usage and configuration notes
```

---

## 3. UI & Functional Requirements

### 3.1 Top Bar
- **Connection & Model Status:** Displays the engine base URL (read-only) and the single served model (auto-discovered via `GET /v1/models`) with a **Refresh** button.
- **Endpoint Mode Selector:**
  - **Chat** (`POST /v1/chat/completions`) — for instruction/chat models (e.g., `Qwen/Qwen2.5-3B-Instruct`).
  - **Complete** (`POST /v1/completions`) — for raw pre-trained base models (e.g., `Qwen/Qwen2.5-3B`).
- **Top-Right `Raw` Toggle Button:**
  - Switches between the **polished chat/output view** and the **Raw Observation view**.
  - In Raw Observation view, displays:
    - Exact outgoing JSON request payload
    - Raw SSE stream chunks (or raw JSON response when streaming is off)
    - Raw timing and usage metadata

### 3.2 Main Workspace (Left Column)
- **Chat Mode:** Clean conversation thread (`user` / `assistant` messages) with live streaming output, **Clear**, and **Stop** (abort in-flight request) buttons.
- **Complete Mode:** Single-prompt raw text completion area: the prompt is echoed and the live streaming continuation is appended after it. **Clear** and **Stop** are available here too.
- **Composer:** Prompt textarea (`Enter` to submit, `Shift+Enter` for newline).
- **Per-Request Telemetry Footer:**
  - `TTFT` (ms): browser-measured time from request start to the first non-empty token (streaming only).
  - `Speed` (tokens/sec): streaming `(completion_tokens - 1) / (last token - first token)`; non-streaming `completion_tokens / total time`. Marked `~` (estimate from chunk count) when the engine reports no usage.
  - `Tokens` (`prompt_tokens` / `completion_tokens`, when reported by the engine). Streaming requests set `stream_options: {"include_usage": true}` so engines report usage.

### 3.3 Configuration Sidebar (Right Column — Hugging Face Playground Style)
- **System Prompt:** Multi-line textarea (applied in `Chat` mode only; omitted if empty).
- **Core Parameters (Slider + Synchronized Numeric Input):**
  - `Temperature`: `0.0` – `2.0` (step `0.05`, default `0.7`)
  - `Max Tokens`: `1` – `4096` (step `1`, default `512`)
  - `Top-P`: `0.05` – `1.0` (step `0.05`, default `0.95`; `0` is rejected by vLLM)
- **Stream Toggle:** Boolean toggle (default `true`).
- **Advanced Section (Collapsible):**
  - `Seed`: optional integer (empty = unset)
  - `Stop Sequences`: comma-separated list (optional; escapes `\n`, `\t`, `\,`, `\\`)
  - `Frequency Penalty`: `-2.0` – `2.0` (step `0.1`, default `0.0`)
  - `Presence Penalty`: `-2.0` – `2.0` (step `0.1`, default `0.0`)
- **Reset Defaults** button.

---

## 4. Local Proxy API Contract (`playground/server.py`)

| Playground Route | Proxies To | Notes |
| --- | --- | --- |
| `GET /` and `GET /static/*` | Local static files | Serves `playground/static/` |
| `GET /api/config` | — (local) | Returns `{"engine_url": ...}` for read-only display |
| `GET /api/models` | `GET {target}/v1/models` | Returns engine's model list JSON |
| `POST /api/chat/completions` | `POST {target}/v1/chat/completions` | Streams SSE chunks directly when `"stream": true` |
| `POST /api/completions` | `POST {target}/v1/completions` | Streams SSE chunks directly when `"stream": true` |

- Target engine URL is configured only via CLI flag (`--engine-url`, default `http://127.0.0.1:8000`) at startup; it cannot be changed from the browser.
- The `model` field sent upstream is the single model ID returned by `GET /api/models`.
- Playground server binds strictly to `127.0.0.1` (default port `7860`) so it is never exposed to the public network.
- Uses `ThreadingHTTPServer` so a long-running stream never blocks other requests (e.g. Refresh).
- Streams SSE line by line without buffering. When the browser disconnects (Stop), the proxy closes its upstream connection so the engine stops generating.
- Engine HTTP errors are passed through with the original status and body; an unreachable engine returns `502`, a timeout `504`, all as OpenAI-style `{"error": {"message": ...}}`.
- Request hardening: `Host` header must be `127.0.0.1:<port>` or `localhost:<port>` (DNS-rebinding protection); `POST` requires `Content-Type: application/json` (cross-origin pages cannot skip the CORS preflight, which is never answered); body capped at 1 MiB; static paths are confined to `playground/static/`.

---

## 5. Error Handling & Safety
- Surface engine HTTP errors (e.g., `404` model not found, `400` missing chat template on base model, connection refused) clearly in both the polished UI and Raw view.
- Support client-side abort (`AbortController`) to cancel long generations cleanly.
- Keep all state in memory; nothing is persisted to disk or browser storage.

---

## 6. Out of Scope (Current Phase)
- Starting, stopping, or switching Docker containers from the UI.
- Editing `engines/.env` or engine launch flags from the UI.
- Changing the target engine URL or selecting among multiple models from the UI.
- Reasoning-model output handling (e.g., `reasoning_content`).
- Multi-user authentication, public hosting, or database-backed chat history.
- Automated benchmark execution (handled separately in `bench/`).
