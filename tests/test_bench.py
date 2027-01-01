"""Offline unit tests for the JSON-driven benchmark runner (bench/run.py)."""

from __future__ import annotations

import http.server
import json
import pathlib
import sys
import tempfile
import threading
import time
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bench import run as bench_run


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    model_id = "Qwen/Qwen2.5-3B"
    fail_next = False

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            body = json.dumps({"data": [{"id": self.model_id}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.__class__.fail_next:
            self.__class__.fail_next = False
            err = json.dumps({"error": {"message": "simulated failure"}}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)
            return

        stream = bool(payload.get("stream", False))
        is_chat = self.path == "/v1/chat/completions"

        if not stream:
            choice = (
                {"index": 0, "message": {"role": "assistant", "content": "hello world"}}
                if is_chat
                else {"index": 0, "text": "hello world"}
            )
            body = json.dumps(
                {
                    "id": "cmpl-test",
                    "model": self.model_id,
                    "choices": [choice],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 4},
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        tokens = [" the", " Pareto", " principle", "."]
        for tok in tokens:
            time.sleep(0.005)
            choice = (
                {"index": 0, "delta": {"content": tok}}
                if is_chat
                else {"index": 0, "text": tok}
            )
            chunk = {"id": "cmpl-stream", "choices": [choice]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.flush()

        usage_chunk = {
            "id": "cmpl-stream",
            "choices": [],
            "usage": {"prompt_tokens": 12, "completion_tokens": len(tokens)},
        }
        self.wfile.write(f"data: {json.dumps(usage_chunk)}\n\n".encode("utf-8"))
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TestBenchRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_default_benchmark_json_is_valid(self) -> None:
        cfg = bench_run.load_and_validate_config(REPO_ROOT / "bench" / "benchmark.json")
        self.assertEqual(cfg["run"]["engine"], "vllm")
        self.assertEqual(cfg["run"]["endpoint"], "/v1/completions")
        self.assertEqual(cfg["run"]["model"], "Qwen/Qwen2.5-3B")

    def test_validation_rejects_unknown_metric(self) -> None:
        bad = {
            "run": {
                "engine": "vllm",
                "base_url": self.base_url,
                "endpoint": "/v1/completions",
                "model": "Qwen/Qwen2.5-3B",
            },
            "scenarios": [{"name": "s1", "concurrency": 1, "requests": 1, "prompt": "hi"}],
            "metrics": ["ttft_ms", "made_up_metric"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "bad.json"
            p.write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaises(ValueError):
                bench_run.load_and_validate_config(p)

    def test_resolve_prompts_modes(self) -> None:
        self.assertEqual(
            bench_run.resolve_prompts({"requests": 2, "prompt": "abc"}),
            ["abc", "abc"],
        )
        self.assertEqual(
            bench_run.resolve_prompts({"requests": 3, "prompts": ["a", "b"]}),
            ["a", "b", "a"],
        )
        self.assertEqual(
            bench_run.resolve_prompts(
                {"requests": 3, "prefix": "CTX: ", "suffixes": ["q1", "q2"]}
            ),
            ["CTX: q1", "CTX: q2", "CTX: q1"],
        )

    def test_replaceable_json_controls_scenarios_and_metrics(self) -> None:
        cfg = {
            "run": {
                "engine": "vllm",
                "base_url": self.base_url,
                "endpoint": "/v1/completions",
                "model": "Qwen/Qwen2.5-3B",
                "quantization": "bitsandbytes-4bit",
                "timeout_s": 10,
            },
            "decode": {
                "temperature": 0.0,
                "max_tokens": 16,
                "stream": True,
                "warmup_requests": 1,
            },
            "scenarios": [
                {
                    "name": "s1_single",
                    "concurrency": 1,
                    "requests": 2,
                    "prompt": "Pareto analysis is",
                },
                {
                    "name": "s2_prefix",
                    "concurrency": 2,
                    "requests": 2,
                    "prefix": "Long shared context. ",
                    "suffixes": ["Question A?", "Question B?"],
                    "endpoint": "/v1/chat/completions",
                },
            ],
            "metrics": ["ttft_ms", "tpot_ms", "output_tok_s", "error_rate"],
        }
        report = bench_run.run_benchmark(cfg)
        self.assertEqual(len(report["scenarios"]), 2)

        for sc in report["scenarios"]:
            self.assertEqual(sc["ok_requests"], 2)
            self.assertEqual(
                list(sc["metrics"].keys()),
                ["ttft_ms", "tpot_ms", "output_tok_s", "error_rate"],
            )
            self.assertIsNotNone(sc["metrics"]["ttft_ms"])
            self.assertIsNotNone(sc["metrics"]["tpot_ms"])
            self.assertGreater(sc["metrics"]["output_tok_s"], 0)
            self.assertEqual(sc["metrics"]["error_rate"], 0.0)

    def test_non_streaming_and_error_rate(self) -> None:
        _MockOpenAIHandler.fail_next = True
        cfg = {
            "run": {
                "engine": "vllm",
                "base_url": self.base_url,
                "endpoint": "/v1/completions",
                "model": "auto",
                "timeout_s": 10,
            },
            "decode": {"temperature": 0.0, "max_tokens": 16, "stream": False, "warmup_requests": 0},
            "scenarios": [{"name": "err_check", "concurrency": 1, "requests": 2, "prompt": "hi"}],
            "metrics": ["e2e_ms", "req_s", "error_rate"],
        }
        report = bench_run.run_benchmark(cfg)
        sc = report["scenarios"][0]
        self.assertEqual(sc["ok_requests"], 1)
        self.assertEqual(sc["metrics"]["error_rate"], 0.5)
        self.assertIsNotNone(sc["metrics"]["e2e_ms"])
        self.assertEqual(len(sc["errors"]), 1)

    def test_cli_writes_result_json(self) -> None:
        cfg = {
            "run": {
                "engine": "vllm",
                "base_url": self.base_url,
                "endpoint": "/v1/completions",
                "model": "Qwen/Qwen2.5-3B",
            },
            "decode": {"temperature": 0.0, "max_tokens": 8, "stream": True, "warmup_requests": 0},
            "scenarios": [{"name": "cli_test", "concurrency": 1, "requests": 1, "prompt": "hi"}],
            "metrics": ["ttft_ms", "e2e_ms"],
        }
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = pathlib.Path(tmp) / "bench.json"
            out_path = pathlib.Path(tmp) / "out.json"
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            rc = bench_run.main(["--config", str(cfg_path), "--output", str(out_path)])
            self.assertEqual(rc, 0)
            saved = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["config"]["run"]["engine"], "vllm")
            self.assertEqual(saved["scenarios"][0]["name"], "cli_test")


if __name__ == "__main__":
    unittest.main()
