#!/usr/bin/env python3
"""Tiny OpenAI-compatible mock upstream for the README local demo."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def build_handler(status_code: int, content: str) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            try:
                body: dict[str, Any] = json.loads(raw_body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                body = {}

            if self.path != "/chat/completions":
                self._send_json(404, {"error": {"message": "not found"}})
                return
            if status_code != 200:
                self._send_json(
                    status_code,
                    {
                        "error": {
                            "message": f"mock upstream configured to return {status_code}"
                        }
                    },
                )
                return

            self._send_json(
                200,
                {
                    "id": "chatcmpl-demo",
                    "object": "chat.completion",
                    "model": body.get("model", "deepseek-chat"),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 7,
                        "total_tokens": 18,
                    },
                },
            )

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=9001)
    parser.add_argument("--status", type=int, default=200)
    parser.add_argument("--content", default="hello from mock upstream")
    args = parser.parse_args()

    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port),
        build_handler(args.status, args.content),
    )
    print(
        f"mock upstream listening on http://127.0.0.1:{args.port} "
        f"(status={args.status})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
