"""Stand-ins for services outside the rehearsal, so that it needs no API key or egress.

- Two OpenAI-compatible LLM providers: /groq/... and /openai/...
- POST /mode/NAME/MODE    how provider NAME behaves from now on (MODES); resets its counter
- GET  /calls             calls per provider since then
- POST /alerts/NAME       an alert channel: keeps what Alertmanager sends
- GET  /alerts/NAME       what the channel received
- POST /broken            an alert channel that no longer exists
"""

import json
import time
from collections import Counter, defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ERRORS = {"down": 503, "limited": 429, "refused": 401, "invalid": 400}
MODES = {"ok", "hang", *ERRORS}
modes: dict[str, str] = defaultdict(lambda: "ok")
calls: Counter[str] = Counter()
alerts: dict[str, list[object]] = defaultdict(list)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        kind, _, name = self.path.strip("/").partition("/")
        self._answer(200, {"calls": calls, "alerts": alerts[name]}[kind])

    def do_POST(self) -> None:
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        parts = self.path.strip("/").split("/")
        if parts[0] == "mode":
            assert parts[2] in MODES
            modes[parts[1]] = parts[2]
            calls[parts[1]] = 0
            self._answer(200, {})
        elif parts[0] == "broken":
            self._send(404, "text/plain", b"no_service")  # as Slack for a deleted webhook
        elif parts[0] == "alerts":
            alerts[parts[1]].append(json.loads(raw))
            self._send(200, "text/plain", b"ok")  # as Slack does; anything else is sent again
        else:
            self._complete(parts[0], json.loads(raw))

    def _complete(self, provider: str, request: dict) -> None:
        calls[provider] += 1
        mode = modes[provider]
        if mode in ERRORS:
            self._answer(ERRORS[mode], {"error": {"message": f"stub is {mode}", "type": mode}})
            return
        if mode == "hang":
            time.sleep(90)  # longer than any client waits
            return
        if "SLOW-ANSWER" in request["messages"][-1]["content"]:
            time.sleep(6)  # lets the drill stop the API while a query is in flight
        message = {"role": "assistant", "content": "Stub answer [1]."}
        usage = {"prompt_tokens": 1000, "completion_tokens": 100, "total_tokens": 1100}
        self._answer(
            200,
            {
                "id": "stub",
                "object": "chat.completion",
                "created": 0,
                "model": request["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": usage,
            },
        )

    def _answer(self, status: int, content: object) -> None:
        self._send(status, "application/json", json.dumps(content).encode())

    def _send(self, status: int, content_type: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args: object) -> None:
        pass


ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()  # noqa: S104
