"""Metric registry, latency statistics, and GPU VRAM sampler for bench/."""

from __future__ import annotations

import math
import subprocess
import threading
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class RequestSample:
    """Raw per-request measurements collected by the runner."""

    ok: bool
    e2e_ms: float
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None


@dataclass
class ScenarioContext:
    """Aggregated raw inputs passed to every metric calculator."""

    samples: list[RequestSample]
    wall_s: float
    vram_stats: dict[str, int] | None = None

    @property
    def ok_samples(self) -> list[RequestSample]:
        return [s for s in self.samples if s.ok]


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile (0-100) for a non-empty list."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + (ordered[hi] - ordered[lo]) * frac


def summarize_distribution(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "p50": round(percentile(values, 50), 2),
        "p95": round(percentile(values, 95), 2),
        "p99": round(percentile(values, 99), 2),
        "mean": round(sum(values) / len(values), 2),
    }


def query_vram_mib() -> int | None:
    """Return total used GPU memory in MiB on GPU 0 via nvidia-smi, or None."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        first_line = proc.stdout.strip().splitlines()[0].strip()
        return int(first_line)
    except Exception:
        return None


class VramMonitor:
    """Background sampler tracking idle and peak GPU VRAM during a scenario."""

    def __init__(self, interval_s: float = 0.25) -> None:
        self.interval_s = interval_s
        self.idle_mib: int | None = None
        self.peak_mib: int | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.idle_mib = query_vram_mib()
        self.peak_mib = self.idle_mib
        if self.idle_mib is None:
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            val = query_vram_mib()
            if val is not None and (self.peak_mib is None or val > self.peak_mib):
                self.peak_mib = val

    def stop(self) -> dict[str, int] | None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self.idle_mib is None:
            return None
        return {
            "idle_mib": self.idle_mib,
            "peak_mib": self.peak_mib if self.peak_mib is not None else self.idle_mib,
        }


# --- Individual metric calculators ---


def calc_ttft_ms(ctx: ScenarioContext) -> dict[str, float] | None:
    return summarize_distribution(
        [s.ttft_ms for s in ctx.ok_samples if s.ttft_ms is not None]
    )


def calc_tpot_ms(ctx: ScenarioContext) -> dict[str, float] | None:
    return summarize_distribution(
        [s.tpot_ms for s in ctx.ok_samples if s.tpot_ms is not None]
    )


def calc_e2e_ms(ctx: ScenarioContext) -> dict[str, float] | None:
    return summarize_distribution([s.e2e_ms for s in ctx.ok_samples])


def calc_output_tok_s(ctx: ScenarioContext) -> float:
    total_tokens = sum(s.completion_tokens for s in ctx.ok_samples)
    return round(total_tokens / ctx.wall_s, 2) if ctx.wall_s > 0 else 0.0


def calc_req_s(ctx: ScenarioContext) -> float:
    return round(len(ctx.ok_samples) / ctx.wall_s, 3) if ctx.wall_s > 0 else 0.0


def calc_vram_mib(ctx: ScenarioContext) -> dict[str, int] | None:
    return ctx.vram_stats


def calc_error_rate(ctx: ScenarioContext) -> float:
    total = len(ctx.samples)
    if total == 0:
        return 0.0
    errors = total - len(ctx.ok_samples)
    return round(errors / total, 4)


MetricFn = Callable[[ScenarioContext], Any]

METRIC_REGISTRY: dict[str, MetricFn] = {
    "ttft_ms": calc_ttft_ms,
    "tpot_ms": calc_tpot_ms,
    "e2e_ms": calc_e2e_ms,
    "output_tok_s": calc_output_tok_s,
    "req_s": calc_req_s,
    "vram_mib": calc_vram_mib,
    "error_rate": calc_error_rate,
}

SUPPORTED_METRICS: tuple[str, ...] = tuple(METRIC_REGISTRY.keys())


def compute_metrics(
    requested_metrics: list[str],
    samples: list[RequestSample],
    wall_s: float,
    vram_stats: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Dispatch only the metric functions selected in the JSON config."""
    ctx = ScenarioContext(samples=samples, wall_s=wall_s, vram_stats=vram_stats)
    return {name: METRIC_REGISTRY[name](ctx) for name in requested_metrics}
