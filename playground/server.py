#!/usr/bin/env python3
"""Local LLM Playground server.

Serves the static UI and acts as a thin proxy to one OpenAI-compatible
inference engine. Python 3 standard library only. Binds to 127.0.0.1.

    python3 playground/server.py [--engine-url http://127.0.0.1:8000] [--port 7860]
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import urllib.error
import urllib.parse
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

BIND_HOST = "127.0.0.1"
DEFAULT_ENGINE_URL = "http://127.0.0.1:8000"
DEFAULT_PORT = 7860
STATIC_DIR = (Path(__file__).resolve().parent / "static").resolve()
MAX_BODY_BYTES = 1 * 1024 * 1024
UPSTREAM_TIMEOUT_S = 600

# Only these routes are forwarded upstream; everything else is 404.
POST_ROUTES = {
    "/api/chat/completions": "/v1/chat/completions",
    "/api/completions": "/v1/completions",
}

mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")


class PlaygroundHandler(BaseHTTPRequestHandler):
    server_version = "LLMPlayground/0.1"

    # Configured in main().
    engine_url: str = DEFAULT_ENGINE_URL
    allowed_hosts: frozenset[str] = frozenset()

    # ----------------------------------------------------------------- routing

    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        if not self._check_host():
            return
        path = urllib.parse.urlsplit(self.path).path
        if path == "/":
            self._serve_static("index.html")
        elif path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
        elif path == "/api/config":
            self._send_json(HTTPStatus.OK, {"engine_url": self.engine_url})
        elif path == "/api/models":
            self._proxy("GET", "/v1/models", None, stream=False)
        else:
            self._send_error_json(HTTPStatus.NOT_FOUND, f"No route for GET {path}")

    def do_POST(self) -> None:  # noqa: N802
        if not self._check_host():
            return
        path = urllib.parse.urlsplit(self.path).path
        upstream_path = POST_ROUTES.get(path)
        if upstream_path is None:
            self._send_error_json(HTTPStatus.NOT_FOUND, f"No route for POST {path}")
            return

        # Requiring JSON forces a CORS preflight for cross-origin pages, which
        # this server never answers, so other sites cannot drive the proxy.
        ctype = self.headers.get("Content-Type", "")
        if not ctype.lower().startswith("application/json"):
            self._send_error_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Content-Type must be application/json")
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = -1
        if length <= 0:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Missing or invalid Content-Length")
            return
        if length > MAX_BODY_BYTES:
            self._send_error_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body too large")
            return

        body = self.rfile.read(length)
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid JSON body: {exc}")
            return
        if not isinstance(payload, dict):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "JSON body must be an object")
            return

        self._proxy("POST", upstream_path, body, stream=payload.get("stream") is True)

    # ------------------------------------------------------------------- proxy

    def _proxy(self, method: str, upstream_path: str, body: bytes | None, *, stream: bool) -> None:
        url = self.engine_url + upstream_path
        headers = {"Accept": "text/event-stream" if stream else "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=body, method=method, headers=headers)

        try:
            resp = urllib.request.urlopen(req, timeout=UPSTREAM_TIMEOUT_S)
        except urllib.error.HTTPError as exc:
            # Pass engine errors (400, 404, ...) through unchanged.
            data = exc.read()
            self._send_bytes(exc.code, data, exc.headers.get("Content-Type") or "application/json")
            return
        except TimeoutError:
            self._send_error_json(HTTPStatus.GATEWAY_TIMEOUT, f"Engine at {self.engine_url} timed out")
            return
        except (urllib.error.URLError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            self._send_error_json(HTTPStatus.BAD_GATEWAY, f"Engine unreachable at {self.engine_url}: {reason}")
            return

        with resp:
            ctype = resp.headers.get("Content-Type") or "application/json"
            if stream and ctype.lower().startswith("text/event-stream"):
                self._relay_stream(resp)
                return
            try:
                data = resp.read()
            except OSError as exc:
                self._send_error_json(HTTPStatus.BAD_GATEWAY, f"Error reading engine response: {exc}")
                return
            self._send_bytes(resp.status, data, ctype)

    def _relay_stream(self, resp) -> None:
        """Forward SSE line by line. If the browser disconnects (Stop), closing
        the upstream response drops the engine connection so generation stops."""
        self.close_connection = True
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        try:
            while True:
                line = resp.readline()
                if not line:
                    break
                self.wfile.write(line)
        except (BrokenPipeError, ConnectionResetError):
            self.log_message("client disconnected; closing upstream stream")
        except OSError as exc:
            self.log_message("upstream stream error: %s", exc)
        finally:
            resp.close()

    # ----------------------------------------------------------------- helpers

    def _check_host(self) -> bool:
        # Reject unexpected Host headers (DNS-rebinding protection).
        host = (self.headers.get("Host") or "").lower()
        if host in self.allowed_hosts:
            return True
        self._send_error_json(HTTPStatus.FORBIDDEN, f"Host not allowed: {host or '(missing)'}")
        return False

    def _serve_static(self, rel: str) -> None:
        rel = urllib.parse.unquote(rel)
        target = (STATIC_DIR / rel).resolve()
        if not target.is_relative_to(STATIC_DIR) or not target.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, "Not found")
            return
        ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        if ctype.startswith("text/"):
            ctype += "; charset=utf-8"
        self._send_bytes(HTTPStatus.OK, target.read_bytes(), ctype)

    def _send_bytes(self, status: int, data: bytes, ctype: str) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            self.log_message("client disconnected before response was sent")

    def _send_json(self, status: int, obj: object) -> None:
        self._send_bytes(status, json.dumps(obj).encode("utf-8"), "application/json")

    def _send_error_json(self, status: int, message: str) -> None:
        self._send_json(status, {"error": {"message": message, "type": "playground_error", "code": int(status)}})

    def log_message(self, format: str, *args) -> None:  # noqa: A002 (stdlib signature)
        sys.stderr.write(f"[playground] {self.address_string()} - {format % args}\n")


def normalize_engine_url(raw: str) -> str:
    parts = urllib.parse.urlsplit(raw.strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise argparse.ArgumentTypeError(f"invalid engine URL: {raw!r} (expected http(s)://host:port)")
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/"), "", ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local LLM Playground (binds to 127.0.0.1 only)")
    parser.add_argument(
        "--engine-url",
        type=normalize_engine_url,
        default=DEFAULT_ENGINE_URL,
        help=f"OpenAI-compatible engine base URL, without /v1 (default: {DEFAULT_ENGINE_URL})",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"listen port (default: {DEFAULT_PORT})")
    args = parser.parse_args(argv)

    PlaygroundHandler.engine_url = args.engine_url
    PlaygroundHandler.allowed_hosts = frozenset({f"127.0.0.1:{args.port}", f"localhost:{args.port}"})

    httpd = ThreadingHTTPServer((BIND_HOST, args.port), PlaygroundHandler)
    httpd.daemon_threads = True
    print(f"Playground: http://{BIND_HOST}:{args.port}  ->  engine {args.engine_url}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
