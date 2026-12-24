"""Optional read-only local MoE sidecar (never on the market-data tick path)."""
from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Awaitable, Callable
from urllib.parse import urlparse

from moe_runtime import FreeMoERouter


class SidecarServer(ThreadingHTTPServer):
    """HTTP server bound to a dedicated loop so router clients stay loop-affine."""

    def __init__(self, *args, startup: Callable[[], Awaitable[None]] | None = None,
                 cleanup: Callable[[], Awaitable[None]] | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.startup = startup
        self.cleanup = cleanup
        self.loop: asyncio.AbstractEventLoop | None = None
        self.loop_thread: threading.Thread | None = None

    def start(self) -> None:
        if self.loop is not None:
            return
        self.loop = asyncio.new_event_loop()

        def run_loop() -> None:
            asyncio.set_event_loop(self.loop)
            if self.startup is not None:
                self.loop.run_until_complete(self.startup())
            self.loop.run_forever()

        self.loop_thread = threading.Thread(target=run_loop, name="moe-sidecar-loop", daemon=True)
        self.loop_thread.start()

    def close(self) -> None:
        if self.loop is not None and self.loop_thread is not None and self.loop_thread.is_alive():
            if self.cleanup is not None:
                asyncio.run_coroutine_threadsafe(self.cleanup(), self.loop).result(timeout=2)
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.loop_thread.join(timeout=2)
            self.loop.close()
            self.loop = None
        self.server_close()


class SidecarHandler(BaseHTTPRequestHandler):
    router: FreeMoERouter
    server: SidecarServer
    server_version = "crypto-bot-moe-sidecar/1.0"

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 (http.server API)
        if urlparse(self.path).path == "/healthz":
            self._send(200, {"status": "ok", "health": self.router.health_state()})
        else:
            self._send(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/v1/intent":
            self._send(404, {"error": "not_found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            packet = json.loads(self.rfile.read(length))
            loop = self.server.loop
            if loop is None:
                intent = asyncio.run(self.router.decide_intent(packet))
            else:
                future: asyncio.Future = asyncio.run_coroutine_threadsafe(
                    self.router.decide_intent(packet), loop
                )
                intent = future.result(timeout=5.0)
            self._send(200, intent)
        except Exception as error:
            self._send(422, {"error": type(error).__name__})

    def log_message(self, fmt: str, *args: Any) -> None:
        return


def create_server(router: FreeMoERouter, host: str = "127.0.0.1", port: int = 8765,
                  *, startup: Callable[[], Awaitable[None]] | None = None,
                  cleanup: Callable[[], Awaitable[None]] | None = None) -> SidecarServer:
    handler = type("BoundSidecarHandler", (SidecarHandler,), {"router": router})
    server = SidecarServer((host, port), handler, startup=startup, cleanup=cleanup)
    server.start()
    return server
