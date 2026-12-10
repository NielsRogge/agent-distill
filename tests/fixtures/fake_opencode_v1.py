"""A stand-in for `opencode serve` (1.x) in tests: the routes the 1.2.4 adapter uses, behind the same basic auth.

    fake_opencode_v1.py serve --hostname 127.0.0.1 --port 0

Prints `opencode server listening on http://127.0.0.1:<port>` like OpenCode, answers only requests carrying the
`opencode:$OPENCODE_SERVER_PASSWORD` basic auth (401 otherwise), and plays back one episode from the JSON file
`$FAKE_OPENCODE_CASE` ({"messages": [...], "structured": ..., "events": [...]}). It writes its environment, working
directory and arguments to `$FAKE_OPENCODE_REPORT`.
"""

from __future__ import annotations

import base64
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PASSWORD = os.environ.get("OPENCODE_SERVER_PASSWORD", "")
EXPECTED = "Basic " + base64.b64encode(f"opencode:{PASSWORD}".encode()).decode()
CASE = json.loads(open(os.environ["FAKE_OPENCODE_CASE"]).read()) if os.environ.get("FAKE_OPENCODE_CASE") else {}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def _send(self, status: int, body: object = None, content_type: str = "application/json") -> None:
        data = (json.dumps(body) if content_type == "application/json" else str(body or "")).encode()
        self.send_response(status)
        self.send_header("content-type", content_type)
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _authorized(self) -> bool:
        if PASSWORD and self.headers.get("authorization") == EXPECTED:
            return True
        self._send(401, {"error": "unauthorized"})
        return False

    def do_GET(self) -> None:
        if not self._authorized():
            return
        if self.path == "/global/health":
            self._send(200, {"healthy": True, "version": "1.2.4"})
        elif self.path == "/event":
            events = [{"type": "server.connected", "properties": {}}, *CASE.get("events", [])]
            body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
            self._send(200, body, "text/event-stream")
        elif self.path.endswith("/message"):
            self._send(200, CASE.get("messages", []))
        else:
            self._send(404, {"path": self.path})

    def do_POST(self) -> None:
        if not self._authorized():
            return
        length = int(self.headers.get("content-length") or 0)
        if length:
            self.rfile.read(length)
        if self.path == "/session":
            self._send(200, {"id": "ses_test"})
        elif self.path.endswith("/message"):
            structured = CASE.get("structured")
            self._send(200, {"info": {"structured": structured} if structured is not None else {}})
        else:
            self._send(200, True)


def main() -> None:
    port = int(sys.argv[sys.argv.index("--port") + 1])
    if os.environ.get("FAKE_OPENCODE_REPORT"):
        report = {"env": dict(os.environ), "cwd": os.getcwd(), "argv": sys.argv, "uid": os.getuid()}
        with open(os.environ["FAKE_OPENCODE_REPORT"], "w") as handle:
            json.dump(report, handle)
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"opencode server listening on http://127.0.0.1:{server.server_address[1]}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
