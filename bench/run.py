#!/usr/bin/env python3
"""JSON-driven, zero-dependency LLM serving benchmark runner.

Reads a single JSON config file, executes the configured HTTP/SSE workload
scenarios, and dispatches metric calculation to bench/metrics.py based solely
on the metric names listed in the JSON file.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import http.client
import json
import pathlib
import platform
import sys
import time
import urllib.parse
from typing import Any

try:
    from bench.metrics import (
        SUPPORTED_METRICS,
        RequestSample,
        VramMonitor,
        compute_metrics,
    )
except ImportError:
    from metrics import (  # type: ignore[no-redef]
        SUPPORTED_METRICS,
        RequestSample,
        VramMonitor,
        compute_metrics,
    )

SUPPORTED_ENDPOINTS = ("/v1/completions", "/v1/chat/completions")


def load_and_validate_config(path: pathlib.Path) -> dict[str, Any]:
    """Load and validate the single-file benchmark JSON configuration."""
    with path.open("r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    if not isinstance(cfg, dict):
        raise ValueError("Benchmark config root must be a JSON object.")

    run = cfg.get("run")
    if not isinstance(run, dict):
        raise ValueError("Missing or invalid 'run' object in config.")
    for key in ("engine", "base_url", "endpoint", "model"):
        if not run.get(key) or not isinstance(run[key], str):
            raise ValueError(f"run.{key} must be a non-empty string.")
    if run["endpoint"] not in SUPPORTED_ENDPOINTS:
        raise ValueError(
            f"run.endpoint '{run['endpoint']}' not supported. "
            f"Choose one of: {', '.join(SUPPORTED_ENDPOINTS)}"
        )

    decode = cfg.get("decode", {})
    if not isinstance(decode, dict):
        raise ValueError("'decode' must be a JSON object.")

    scenarios = cfg.get("scenarios")
    if not isinstance(scenarios, list) or not scenarios:
        raise ValueError("'scenarios' must be a non-empty JSON list.")
    for idx, sc in enumerate(scenarios):
        if not isinstance(sc, dict):
            raise ValueError(f"scenarios[{idx}] must be an object.")
        if not sc.get("name") or not isinstance(sc["name"], str):
            raise ValueError(f"scenarios[{idx}].name must be a non-empty string.")
        if int(sc.get("concurrency", 0)) < 1:
            raise ValueError(f"scenarios[{idx}].concurrency must be >= 1.")
        if int(sc.get("requests", 0)) < 1:
            raise ValueError(f"scenarios[{idx}].requests must be >= 1.")
        has_prompt = isinstance(sc.get("prompt"), str) and bool(sc["prompt"])
        has_prompts = isinstance(sc.get("prompts"), list) and len(sc["prompts"]) > 0
        has_prefix = (
            isinstance(sc.get("prefix"), str)
            and isinstance(sc.get("suffixes"), list)
            and len(sc["suffixes"]) > 0
        )
        if not (has_prompt or has_prompts or has_prefix):
            raise ValueError(
                f"scenarios[{idx}] must specify 'prompt', 'prompts', or 'prefix'+'suffixes'."
            )
        if "endpoint" in sc and sc["endpoint"] not in SUPPORTED_ENDPOINTS:
            raise ValueError(
                f"scenarios[{idx}].endpoint '{sc['endpoint']}' not supported."
            )

    metrics = cfg.get("metrics")
    if not isinstance(metrics, list) or not metrics:
        raise ValueError("'metrics' must be a non-empty list of metric names.")
    unknown = [m for m in metrics if m not in SUPPORTED_METRICS]
    if unknown:
        raise ValueError(
            f"Unsupported metrics: {', '.join(unknown)}. "
            f"Supported: {', '.join(SUPPORTED_METRICS)}"
        )

    return cfg


def resolve_prompts(scenario: dict[str, Any]) -> list[str]:
    """Expand a scenario's prompt definition into a list of length scenario['requests']."""
    count = int(scenario["requests"])
    if "prefix" in scenario and "suffixes" in scenario:
        prefix = str(scenario["prefix"])
        suffixes = [str(s) for s in scenario["suffixes"]]
        return [prefix + suffixes[i % len(suffixes)] for i in range(count)]
    if "prompts" in scenario:
        prompts = [str(p) for p in scenario["prompts"]]
        return [prompts[i % len(prompts)] for i in range(count)]
    prompt = str(scenario["prompt"])
    return [prompt] * count


def _open_connection(base_url: str, timeout_s: float) -> tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlparse(base_url)
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    if scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=timeout_s)
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout_s)
    return conn, prefix


def check_endpoint_models(base_url: str, timeout_s: float) -> list[str]:
    """Query GET /v1/models and return list of served model IDs."""
    conn, prefix = _open_connection(base_url, timeout_s)
    try:
        conn.request("GET", f"{prefix}/v1/models")
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"GET /v1/models failed ({resp.status}): {body[:300]}")
        data = json.loads(body)
        return [item["id"] for item in data.get("data", []) if "id" in item]
    finally:
        conn.close()


def build_payload(
    endpoint: str,
    model: str,
    prompt: str,
    temperature: float,
    max_tokens: int,
    stream: bool,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}

    if endpoint == "/v1/completions":
        payload["prompt"] = prompt
    else:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        payload["messages"] = messages
    return payload


def _extract_chunk_text(chunk: dict[str, Any], endpoint: str) -> str:
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    first = choices[0]
    if endpoint == "/v1/completions":
        return first.get("text") or ""
    delta = first.get("delta") or {}
    return delta.get("content") or ""


def send_single_request(
    base_url: str,
    endpoint: str,
    payload: dict[str, Any],
    timeout_s: float,
) -> RequestSample:
    """Execute one HTTP (streaming or non-streaming) generation request."""
    stream = bool(payload.get("stream", True))
    body_bytes = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}

    t0 = time.perf_counter()
    conn, prefix = _open_connection(base_url, timeout_s)
    try:
        conn.request("POST", f"{prefix}{endpoint}", body=body_bytes, headers=headers)
        resp = conn.getresponse()

        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            e2e_ms = (time.perf_counter() - t0) * 1000.0
            return RequestSample(
                ok=False,
                e2e_ms=e2e_ms,
                error=f"HTTP {resp.status}: {err_body[:200]}",
            )

        if not stream:
            raw = resp.read().decode("utf-8", errors="replace")
            t_end = time.perf_counter()
            e2e_ms = (t_end - t0) * 1000.0
            data = json.loads(raw)
            usage = data.get("usage") or {}
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            completion_tokens = int(usage.get("completion_tokens") or 0)
            tpot_ms = (e2e_ms / completion_tokens) if completion_tokens > 0 else None
            return RequestSample(
                ok=True,
                e2e_ms=e2e_ms,
                ttft_ms=None,
                tpot_ms=tpot_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
            )

        first_token_t: float | None = None
        last_token_t: float | None = None
        chunk_count = 0
        prompt_tokens = 0
        completion_tokens = 0

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            usage = chunk.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    prompt_tokens = int(usage["prompt_tokens"])
                if usage.get("completion_tokens") is not None:
                    completion_tokens = int(usage["completion_tokens"])

            text = _extract_chunk_text(chunk, endpoint)
            if text:
                now = time.perf_counter()
                if first_token_t is None:
                    first_token_t = now
                last_token_t = now
                chunk_count += 1

        t_end = time.perf_counter()
        e2e_ms = (t_end - t0) * 1000.0
        if completion_tokens == 0:
            completion_tokens = chunk_count

        ttft_ms = ((first_token_t - t0) * 1000.0) if first_token_t is not None else None
        tpot_ms: float | None = None
        if first_token_t is not None and last_token_t is not None and completion_tokens > 1:
            tpot_ms = ((last_token_t - first_token_t) * 1000.0) / (completion_tokens - 1)

        return RequestSample(
            ok=True,
            e2e_ms=e2e_ms,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )
    except Exception as exc:
        e2e_ms = (time.perf_counter() - t0) * 1000.0
        return RequestSample(ok=False, e2e_ms=e2e_ms, error=str(exc))
    finally:
        conn.close()


def run_benchmark(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run all configured scenarios against the live inference server."""
    run_cfg = cfg["run"]
    decode_cfg = cfg.get("decode", {})
    requested_metrics = cfg["metrics"]

    base_url = run_cfg["base_url"]
    default_endpoint = run_cfg["endpoint"]
    timeout_s = float(run_cfg.get("timeout_s", 120))

    served_models = check_endpoint_models(base_url, timeout_s)
    model = run_cfg["model"]
    if model == "auto":
        if not served_models:
            raise RuntimeError("Server returned no models from /v1/models.")
        model = served_models[0]
    elif served_models and model not in served_models:
        raise RuntimeError(
            f"Configured model '{model}' not served by {base_url}. "
            f"Available: {', '.join(served_models)}"
        )

    default_temp = float(decode_cfg.get("temperature", 0.0))
    default_max_tokens = int(decode_cfg.get("max_tokens", 128))
    default_stream = bool(decode_cfg.get("stream", True))
    default_system = decode_cfg.get("system_prompt")
    warmup_count = int(decode_cfg.get("warmup_requests", 0))

    if warmup_count > 0:
        first_prompt = resolve_prompts(cfg["scenarios"][0])[0]
        warmup_payload = build_payload(
            endpoint=default_endpoint,
            model=model,
            prompt=first_prompt,
            temperature=default_temp,
            max_tokens=min(default_max_tokens, 32),
            stream=default_stream,
            system_prompt=default_system,
        )
        for _ in range(warmup_count):
            send_single_request(base_url, default_endpoint, warmup_payload, timeout_s)

    scenario_results: list[dict[str, Any]] = []
    for scenario in cfg["scenarios"]:
        name = scenario["name"]
        concurrency = int(scenario["concurrency"])
        prompts = resolve_prompts(scenario)
        endpoint = scenario.get("endpoint", default_endpoint)
        temperature = float(scenario.get("temperature", default_temp))
        max_tokens = int(scenario.get("max_tokens", default_max_tokens))
        system_prompt = scenario.get("system_prompt", default_system)

        payloads = [
            build_payload(
                endpoint=endpoint,
                model=model,
                prompt=p,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=default_stream,
                system_prompt=system_prompt,
            )
            for p in prompts
        ]

        monitor = VramMonitor() if "vram_mib" in requested_metrics else None
        if monitor is not None:
            monitor.start()

        t_start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futures = [
                pool.submit(send_single_request, base_url, endpoint, pl, timeout_s)
                for pl in payloads
            ]
            samples = [f.result() for f in futures]
        wall_s = time.perf_counter() - t_start

        vram_stats = monitor.stop() if monitor is not None else None
        metrics_out = compute_metrics(requested_metrics, samples, wall_s, vram_stats)
        errors = [s.error for s in samples if not s.ok and s.error]

        scenario_results.append(
            {
                "name": name,
                "concurrency": concurrency,
                "requests": len(samples),
                "ok_requests": sum(1 for s in samples if s.ok),
                "wall_s": round(wall_s, 3),
                "total_prompt_tokens": sum(s.prompt_tokens for s in samples if s.ok),
                "total_completion_tokens": sum(s.completion_tokens for s in samples if s.ok),
                "metrics": metrics_out,
                "errors": errors[:5],
            }
        )

    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "served_models": served_models,
        },
        "config": cfg,
        "scenarios": scenario_results,
    }


def format_summary_table(report: dict[str, Any]) -> str:
    """Format a compact terminal summary for the benchmark report."""
    run_cfg = report["config"]["run"]
    requested_metrics = report["config"]["metrics"]
    lines = [
        f"Engine: {run_cfg['engine']} | Model: {run_cfg['model']} "
        f"| Quant: {run_cfg.get('quantization', 'unspecified')} "
        f"| Endpoint: {run_cfg['endpoint']}",
        "-" * 78,
    ]
    for sc in report["scenarios"]:
        lines.append(
            f"[{sc['name']}] concurrency={sc['concurrency']} "
            f"ok={sc['ok_requests']}/{sc['requests']} "
            f"wall={sc['wall_s']}s "
            f"tokens={sc['total_completion_tokens']}"
        )
        m = sc["metrics"]
        for key in requested_metrics:
            val = m.get(key)
            if isinstance(val, dict) and "p50" in val:
                lines.append(
                    f"  {key:<14} p50={val['p50']}  p95={val['p95']}  "
                    f"p99={val['p99']}  mean={val['mean']}"
                )
            elif isinstance(val, dict) and "peak_mib" in val:
                lines.append(
                    f"  {key:<14} idle={val['idle_mib']} MiB  peak={val['peak_mib']} MiB"
                )
            else:
                lines.append(f"  {key:<14} {val}")
        if sc["errors"]:
            lines.append(f"  errors         {sc['errors'][0]}")
    return "\n".join(lines)


def default_output_path(engine: str, results_dir: pathlib.Path) -> pathlib.Path:
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe_engine = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in engine)
    return results_dir / f"{stamp}_{safe_engine}.json"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run JSON-configured LLM serving benchmarks."
    )
    parser.add_argument(
        "--config",
        type=pathlib.Path,
        default=pathlib.Path("bench/benchmark.json"),
        help="Path to single-file benchmark JSON config (default: bench/benchmark.json).",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Optional explicit path for result JSON (default: bench/results/<timestamp>_<engine>.json).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Print summary only without writing a result JSON file.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        cfg = load_and_validate_config(args.config)
        report = run_benchmark(cfg)
    except Exception as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 1

    print(format_summary_table(report))

    if not args.no_save:
        out_path = args.output or default_output_path(
            cfg["run"]["engine"], pathlib.Path("bench/results")
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
            fh.write("\n")
        print(f"\nSaved result JSON: {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
