"""Per-request API server timing, loaded by start_1p1d_epic.sh with API_TIMING=1.

The engine's own latency starts at render, so the time a request spends in the API server before
that (accept, body, parsing) and after it (response build and send) shows only as the gap between
the proxy's round trip and the engine's e2e. One line per HTTP request closes that gap: absolute
receive time (to line up with the proxy's prefill_send / decode_send by X-Request-Id) and the
offsets of body read, response start, first and last body chunk.
"""

import os
import time


class ApiTiming:
    """Pure ASGI middleware: wraps receive and send, never touches the payload."""

    def __init__(self, app):
        self.app = app
        self.pid = os.getpid()

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        t0 = time.time()
        marks = {}
        rid = next((v.decode() for k, v in scope["headers"] if k == b"x-request-id"), "-")

        async def timed_receive():
            message = await receive()
            if message["type"] == "http.request" and not message.get("more_body"):
                marks.setdefault("body", time.time())
            return message

        async def timed_send(message):
            if message["type"] == "http.response.start":
                marks["start"] = time.time()
            elif message["type"] == "http.response.body":
                marks.setdefault("first", time.time())
                if not message.get("more_body"):
                    marks["end"] = time.time()
            await send(message)

        try:
            await self.app(scope, timed_receive, timed_send)
        finally:
            ms = " ".join(f"{k}_ms={(v - t0) * 1e3:.1f}" for k, v in marks.items())
            print(f"PERF API req_id={rid} pid={self.pid} path={scope['path']} recv={t0:.6f} {ms}", flush=True)
