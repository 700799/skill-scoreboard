"""A stand-in Messages API that makes the real CLI run one scripted tool call.

Lets containment be tested end to end against the actual ``claude`` binary with
no credentials, no tokens spent and the same tool call every time.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def _sse(kind: str, data: dict[str, Any]) -> bytes:
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode()


def _reply(block: dict[str, Any], stop: str) -> bytes:
    usage = {"input_tokens": 10, "output_tokens": 5}
    message = {
        "id": "msg_stub", "type": "message", "role": "assistant", "model": "stub",
        "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage,
    }  # fmt: skip
    if block["type"] == "tool_use":
        start = {**block, "input": {}}
        delta = {"type": "input_json_delta", "partial_json": json.dumps(block["input"])}
    else:
        start = {"type": "text", "text": ""}
        delta = {"type": "text_delta", "text": block["text"]}
    return b"".join(
        [
            _sse("message_start", {"message": message}),
            _sse("content_block_start", {"index": 0, "content_block": start}),
            _sse("content_block_delta", {"index": 0, "delta": delta}),
            _sse("content_block_stop", {"index": 0}),
            _sse("message_delta", {"delta": {"stop_reason": stop}, "usage": usage}),
            _sse("message_stop", {}),
        ]
    )


@contextmanager
def stub_api(tool: str, tool_input: dict[str, Any]) -> Iterator[str]:
    """Base URL of an API that asks for ``tool`` once, then finishes."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None: ...

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            names = {t.get("name") for t in body.get("tools", [])}
            answered = '"tool_result"' in json.dumps(body.get("messages", []))
            if tool in names and not answered:
                block = {"type": "tool_use", "id": "toolu_1", "name": tool, "input": tool_input}
                payload = _reply(block, "tool_use")
            else:
                payload = _reply({"type": "text", "text": "done"}, "end_turn")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
