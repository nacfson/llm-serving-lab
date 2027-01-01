# Specification: JSON-Driven Benchmark Score System (`bench/`)

## 1. Goal
Provide a minimal, zero-dependency Python stdlib benchmark runner whose entire benchmark structure (target engine, model, decoding parameters, workload scenarios, and reported metrics) is controlled by editing **one JSON file**.

## 2. Design Principles
- **Single-File Replaceable Config:** Changing scenarios, concurrency, prompts, endpoints, or tracked metrics requires editing only one JSON file (default: `bench/benchmark.json`)—no code changes.
- **Zero External Dependencies:** Python 3 stdlib only (`urllib.request`, `http.client`, `concurrent.futures`, `json`, `statistics`, `subprocess`, `argparse`).
- **Real Measurements Only:** Streams SSE chunks (`stream: true`, `stream_options: {"include_usage": true}`) to measure genuine TTFT and TPOT. Never commit synthetic/mock outputs under `bench/results/`.
- **Self-Contained Output:** Each run saves one JSON file (`bench/results/<timestamp>_<engine>.json`) pairing the exact input config with the measured scenario scores and host metadata.

## 3. Single-File JSON Schema

```json
{
  "run": {
    "engine": "vllm",
    "base_url": "http://127.0.0.1:8000",
    "endpoint": "/v1/completions",
    "model": "Qwen/Qwen2.5-3B",
    "quantization": "bitsandbytes-4bit",
    "timeout_s": 120
  },
  "decode": {
    "temperature": 0.0,
    "max_tokens": 128,
    "stream": true,
    "warmup_requests": 2
  },
  "scenarios": [
    {
      "name": "single_baseline",
      "concurrency": 1,
      "requests": 5,
      "prompt": "Pareto analysis is a formal technique useful where many possible courses of action are competing for attention. In essence,"
    }
  ],
  "metrics": [
    "ttft_ms",
    "tpot_ms",
    "e2e_ms",
    "output_tok_s",
    "req_s",
    "vram_mib",
    "error_rate"
  ]
}
```

### Extensibility Rules
- **`scenarios`**: Add, remove, or reorder scenario objects. Each scenario supports:
  - `name` (string): Scenario label.
  - `concurrency` (int >= 1): Number of parallel worker threads.
  - `requests` (int >= 1): Total measured requests in the scenario.
  - `prompt` (string) *or* `prompts` (list of strings, cycled round-robin) *or* `prefix` + `suffixes` (for shared-prefix caching tests).
  - Optional per-scenario overrides: `max_tokens`, `temperature`, `endpoint`.
- **`metrics`**: Subset of supported metric keys to compute and display:
  - `ttft_ms` — Time to First Token (`p50`, `p95`, `p99`, `mean`).
  - `tpot_ms` — Time Per Output Token (`p50`, `p95`, `p99`, `mean`).
  - `e2e_ms` — End-to-End request latency (`p50`, `p95`, `p99`, `mean`).
  - `output_tok_s` — System-wide output tokens per second (`total_completion_tokens / scenario_wall_s`).
  - `req_s` — Completed requests per second (`ok_requests / scenario_wall_s`).
  - `vram_mib` — GPU memory sampled via `nvidia-smi` (`idle_mib`, `peak_mib`; `null` if unavailable).
  - `error_rate` — Fraction of failed/timed-out requests (`0.0` to `1.0`).

## 4. CLI Contract

```bash
python3 bench/run.py --config bench/benchmark.json
python3 bench/run.py --config bench/benchmark.json --output bench/results/custom.json
python3 bench/run.py --config bench/benchmark.json --no-save
```
