# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Session-affinity HTTP proxy for a data-parallel vLLM server.

Each data-parallel rank keeps its own prefix cache, so the turns of one agentic
session must reach the same rank. The proxy pins every session (the
``X-Dynamo-Session-ID`` header that aiperf sends) to one rank and sends a
subagent (``X-Dynamo-Parent-Session-ID``) to its parent's rank, by adding the
``X-Data-Parallel-Rank`` header; ``X-Correlation-ID`` stands in for a missing
session header. A new session goes to the rank with the fewest in-flight
requests, then the fewest recently active sessions, then round robin. Requests
without either header pass through unchanged. No existing client routes
sessions to data-parallel ranks, hence this proxy.

    python session_proxy.py --port 8001 --upstream-port 8000 --dp 8
"""

import argparse
import asyncio
import time
from collections import OrderedDict

HOP = {
    b"connection",
    b"keep-alive",
    b"proxy-connection",
    b"te",
    b"trailer",
    b"upgrade",
    b"x-data-parallel-rank",
}
# Sessions remembered, the least recently used forgotten first (a forgotten
# session that returns is placed again).
MAX_SESSIONS = 1 << 16


class Router:
    def __init__(self, dp: int, active_s: float):
        self.dp = dp
        self.active_s = active_s
        # Session -> (rank, root session), least recently used first.
        self.sessions: OrderedDict[str, tuple[int, str]] = OrderedDict()
        # Root session -> (time of its last request, rank), for the root
        # sessions active in the last active_s seconds.
        self.last_seen: dict[str, tuple[float, int]] = {}
        self.inflight = [0] * dp
        self.rr = 0

    def pick(self, sid: str, parent: str | None) -> tuple[int, str]:
        """The rank and root session of session ``sid``."""
        if sid not in self.sessions:
            if parent in self.sessions:
                self.sessions[sid] = self.sessions[parent]
            else:
                self.sessions[sid] = (self.place(), sid)
            if len(self.sessions) > MAX_SESSIONS:
                self.sessions.popitem(last=False)
        self.sessions.move_to_end(sid)
        return self.sessions[sid]

    def place(self) -> int:
        """The rank of a new root session."""
        now = time.time()
        active = [0] * self.dp
        for root, (t, rank) in list(self.last_seen.items()):
            if now - t <= self.active_s:
                active[rank] += 1
            else:
                del self.last_seen[root]
        order = [(self.rr + i) % self.dp for i in range(self.dp)]
        rank = min(order, key=lambda r: (self.inflight[r], active[r]))
        self.rr = (rank + 1) % self.dp
        return rank


async def read_body(reader, headers):
    if b"chunked" in headers.get(b"transfer-encoding", b"").lower():
        parts = []
        while True:
            size = int((await reader.readuntil(b"\r\n")).split(b";")[0], 16)
            if size == 0:
                while await reader.readuntil(b"\r\n") != b"\r\n":
                    pass
                return b"".join(parts)
            parts.append(await reader.readexactly(size))
            await reader.readexactly(2)
    n = int(headers.get(b"content-length", b"0") or 0)
    return await reader.readexactly(n) if n else b""


async def handle(args, router, creader, cwriter):
    try:
        head = await asyncio.wait_for(creader.readuntil(b"\r\n\r\n"), args.idle_s)
        request_line, *lines = head[:-4].split(b"\r\n")
        pairs = [
            (k.strip(), v.strip()) for k, _, v in (ln.partition(b":") for ln in lines)
        ]
        headers = {k.lower(): v for k, v in pairs}
        body = await read_body(creader, headers)

        sid = (
            headers.get(b"x-dynamo-session-id")
            or headers.get(b"x-correlation-id")
            or b""
        ).decode()
        parent = (headers.get(b"x-dynamo-parent-session-id") or b"").decode() or None
        rank, root = router.pick(sid, parent) if sid else (None, None)

        out = [request_line]
        out += [
            k + b": " + v
            for k, v in pairs
            if k.lower() not in HOP | {b"transfer-encoding", b"content-length"}
        ]
        out.append(b"Content-Length: " + str(len(body)).encode())
        if rank is not None:
            out.append(b"X-Data-Parallel-Rank: " + str(rank).encode())
            router.last_seen[root] = (time.time(), rank)
        out.append(b"Connection: close")

        ureader, uwriter = await asyncio.open_connection(
            args.upstream_host, args.upstream_port, limit=1 << 22
        )
        if rank is not None:
            router.inflight[rank] += 1
        try:
            uwriter.write(b"\r\n".join(out) + b"\r\n\r\n" + body)
            await uwriter.drain()
            while chunk := await ureader.read(1 << 16):
                cwriter.write(chunk)
                await cwriter.drain()
        finally:
            if rank is not None:
                router.inflight[rank] -= 1
            uwriter.close()
    except (
        TimeoutError,
        asyncio.IncompleteReadError,
        asyncio.LimitOverrunError,
        ConnectionError,
    ):
        pass
    finally:
        cwriter.close()


async def main(args):
    router = Router(args.dp, args.active_s)
    server = await asyncio.start_server(
        lambda r, w: handle(args, router, r, w),
        args.host,
        args.port,
        limit=1 << 24,
        backlog=1024,
    )
    print(
        f"session proxy :{args.port} -> {args.upstream_host}:{args.upstream_port}, "
        f"dp={args.dp}",
        flush=True,
    )
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--upstream-host", default="127.0.0.1")
    p.add_argument("--upstream-port", type=int, default=8000)
    p.add_argument(
        "--dp", type=int, default=8, help="data-parallel ranks of the server"
    )
    p.add_argument(
        "--active-s",
        type=float,
        default=300.0,
        help="a session counts as active this long after its last request",
    )
    p.add_argument(
        "--idle-s",
        type=float,
        default=900.0,
        help="close a client connection idle this long",
    )
    asyncio.run(main(p.parse_args()))
