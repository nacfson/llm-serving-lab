# Inference Engines

Every engine profile extends `engines/base.yml` and follows the same local serving contract so you can swap engines 1:1 without changing clients or benchmarks:

- **Shared template:** `engines/base.yml` (`127.0.0.1:8000`, NVIDIA GPU reservation, `ipc: host`, `/v1/models` healthcheck)
- **API endpoint:** `http://127.0.0.1:8000/v1/chat/completions` (`stream: true`)
- **Readiness check:** `GET http://127.0.0.1:8000/v1/models`
- **Lifecycle rule:** Run **one** engine at a time so GPU VRAM and port `8000` never collide.

## Host Prerequisites (Linux + NVIDIA GPU)

1. NVIDIA GPU driver (`nvidia-smi` works)
2. Docker Engine + Docker Compose plugin (`docker compose version`)
3. NVIDIA Container Toolkit (`nvidia-ctk` configured for Docker so `--gpus all` works)

## Quick Start

1. Copy the shared config:
   ```bash
   cp engines/.env.example engines/.env
   ```

2. Start one engine (example: `vllm`):
   ```bash
   docker compose --env-file engines/.env -f engines/vllm/docker-compose.yml up -d
   ```

3. Verify readiness:
   ```bash
   curl -s http://127.0.0.1:8000/v1/models
   ```

4. Stop it before switching to another engine (`sglang` or `llama-cpp`):
   ```bash
   docker compose --env-file engines/.env -f engines/vllm/docker-compose.yml down
   ```

> **Note for `llama-cpp`:** Place your `.gguf` model file inside `models/gguf/` (matching `GGUF_MODEL_FILE` in `engines/.env`) before starting.
