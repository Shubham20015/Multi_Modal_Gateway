#!/usr/bin/env python3
"""Configurable fake LLM upstream for load and chaos tests (GW-407).

Serves an OpenAI-shaped ``/chat/completions`` endpoint with optional latency
and random failures. Standard library only, so it runs anywhere k6 runs.

Example::

    python loadtest/fake_upstream.py --port 9101 --latency-ms 120 --failure-rate 0.02
"""

from __future__ import annotations

import argparse
import json
import random
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

__all__ = ["FakeUpstream", "make_handler"]

_STATE_LOCK = Lock()


class FakeUpstream:
    """Configuration shared by every request handler."""

    def __init__(self, *, latency_ms: int = 0, failure_rate: float = 0.0) -> None:
        if latency_ms < 0:
            raise ValueError("latency_ms must be non-negative")
        if not 0.0 <= failure_rate <= 1.0:
            raise ValueError("failure_rate must be between 0 and 1")
        self.latency_ms = latency_ms
        self.failure_rate = failure_rate
        self.requests = 0

    def record_request(self) -> int:
        with _STATE_LOCK:
            self.requests += 1
            return self.requests


def make_handler(upstream: FakeUpstream) -> type[BaseHTTPRequestHandler]:
    """Build a handler bound to one :class:`FakeUpstream` configuration."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            if self.path.rstrip("/") == "/health":
                self._json(200, {"status": "ok", "requests": upstream.requests})
                return
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            length = int(self.headers.get("content-length", "0") or 0)
            if length:
                self.rfile.read(length)
            upstream.record_request()

            if upstream.latency_ms:
                time.sleep(upstream.latency_ms / 1000.0)
            if upstream.failure_rate and random.random() < upstream.failure_rate:
                self._json(
                    503,
                    {"error": {"message": "scripted upstream failure", "type": "server_error"}},
                )
                return

            model = "fake-model"
            self._json(
                200,
                {
                    "id": "chatcmpl-fake",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "fake upstream reply"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
                },
            )

        def _json(self, status: int, payload: dict[str, object]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9101)
    parser.add_argument("--latency-ms", type=int, default=0)
    parser.add_argument("--failure-rate", type=float, default=0.0)
    args = parser.parse_args()

    upstream = FakeUpstream(latency_ms=args.latency_ms, failure_rate=args.failure_rate)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(upstream))
    print(f"fake upstream on http://{args.host}:{args.port} (latency={args.latency_ms}ms)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
