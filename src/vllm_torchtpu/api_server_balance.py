# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Spread requests evenly over the API server processes
(``VLLM_TPU_API_SERVER_BALANCE=1``).

With ``--api-server-count N`` vLLM binds one listening socket and every API
server process accepts from it. Linux wakes the waiting processes of a shared
accept queue unevenly, so a few servers take most new connections, and a
kept-alive connection then sends all its later requests to the server that
accepted it; an HTTP client pool that hands out its first idle connection
concentrates them further. Each server renders and tokenizes its requests on
its own pool, so the busiest servers queue while the others idle.

With the variable set, each API server listens on its own socket bound to
the same address with ``SO_REUSEPORT`` (the kernel then spreads new
connections over the servers by a hash of the client address and port), and
every response carries ``Connection: close``, so each request opens a new
connection and is placed independently.
"""

from __future__ import annotations

import multiprocessing
import socket
import sys

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_ENTRY = "vllm.entrypoints.launchers.api_server.entry"


class CloseConnectionMiddleware:
    """ASGI middleware: mark every HTTP response ``Connection: close``."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_closing(message):
            if message["type"] == "http.response.start":
                headers = [
                    (k, v)
                    for k, v in message.get("headers", ())
                    if k.lower() != b"connection"
                ]
                headers.append((b"connection", b"close"))
                message = {**message, "headers": headers}
            await send(message)

        return await self.app(scope, receive, send_closing)


def own_listening_socket(shared: socket.socket) -> socket.socket:
    """A socket of this process's own, bound with ``SO_REUSEPORT`` to the
    shared socket's address."""
    own = socket.socket(shared.family, socket.SOCK_STREAM)
    own.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    own.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    own.bind(shared.getsockname())
    return own


def install_if_enabled() -> None:
    """Wrap the API server entry's ``build_app`` and ``build_and_serve``.

    The API server process imports the entry module before it builds the
    config that activates the platform; engine cores and workers never do,
    and are left alone. An API server process without it raises. A single
    API server (its socket has no ``SO_REUSEPORT``) keeps the shared socket:
    there is nothing to spread.
    """
    if not envs.VLLM_TPU_API_SERVER_BALANCE:
        return
    entry = sys.modules.get(_ENTRY)
    if entry is None:
        # vLLM names its API server processes ApiServer_<i>; one that does not
        # have the entry module loaded cannot be patched, and a switch that is
        # set must not run unapplied.
        if multiprocessing.current_process().name.startswith("ApiServer"):
            raise RuntimeError(
                f"VLLM_TPU_API_SERVER_BALANCE: {_ENTRY} is not loaded in this "
                "API server process; this vLLM serves from elsewhere: unset it"
            )
        return
    if getattr(entry, "_tpu_api_server_balance", False):
        return
    build_app, build_and_serve = entry.build_app, entry.build_and_serve
    # build_and_serve calls build_app: close connections only on a server that
    # took its own socket.
    own_socket = False

    def build_app_closing(*args, **kwargs):
        app = build_app(*args, **kwargs)
        if own_socket:
            # build_app may already have built the middleware stack, after
            # which Starlette refuses add_middleware; wrap the built stack.
            app.middleware_stack = CloseConnectionMiddleware(
                app.middleware_stack or app.build_middleware_stack()
            )
        return app

    async def build_and_serve_own_socket(engine_client, listen_address, sock, *a, **kw):
        nonlocal own_socket
        if (
            sock is not None
            and sock.family in (socket.AF_INET, socket.AF_INET6)
            and sock.getsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT)
        ):
            sock = own_listening_socket(sock)
            own_socket = True
            logger.info(
                "VLLM_TPU_API_SERVER_BALANCE: listening on an own SO_REUSEPORT "
                "socket at %s; every response closes its connection",
                sock.getsockname(),
            )
        return await build_and_serve(engine_client, listen_address, sock, *a, **kw)

    entry.build_app = build_app_closing
    entry.build_and_serve = build_and_serve_own_socket
    entry._tpu_api_server_balance = True
