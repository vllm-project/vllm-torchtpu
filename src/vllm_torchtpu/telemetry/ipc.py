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
"""Token-scoped `/dev/shm` IPC helpers for host-side agentic telemetry."""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import re
import secrets
import socket
import tempfile
import threading
from collections.abc import Mapping
from typing import Any

from vllm_torchtpu import envs

SERVER_TOKEN_ENV = "VLLM_TPU_AGENTIC_SERVER_TOKEN"
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

_token_lock = threading.Lock()
_server_token: str | None = None

_cleanup_lock = threading.Lock()
_owned_paths: set[str] = set()
_atexit_registered = False


def sanitize_token(value: str) -> str:
    """Return a filesystem-safe identifier fragment."""
    cleaned = _SAFE_NAME_RE.sub("_", value.strip())
    return cleaned.strip("._") or "default"


def resolve_replica_id(explicit: str | None = None) -> str:
    """Return the configured logical replica ID, defaulting to the hostname."""
    if explicit:
        return str(explicit)
    configured = envs.VLLM_TPU_REPLICA_ID
    if configured:
        return str(configured)
    try:
        return socket.gethostname() or "unknown"
    except OSError:
        return "unknown"


def ensure_server_token() -> str:
    """Return the per-server IPC token, generating and exporting it once.

    Child processes (EngineCore, TPUWorker, Ray workers) inherit the token
    through ``VLLM_TPU_AGENTIC_SERVER_TOKEN`` without relying on ``/proc``
    ancestry heuristics, so the scheme works when the API server is PID 1
    and isolates sibling servers that share a launcher parent.
    """
    global _server_token
    env_tok = envs.VLLM_TPU_AGENTIC_SERVER_TOKEN
    if env_tok:
        with _token_lock:
            _server_token = env_tok
        return env_tok
    with _token_lock:
        if _server_token:
            return _server_token
        tok = secrets.token_hex(16)
        _server_token = tok
        os.environ[SERVER_TOKEN_ENV] = tok
        return tok


def reset_server_token_for_tests(token: str | None = None) -> None:
    """Reset the cached server token (for unit tests)."""
    global _server_token
    with _token_lock:
        _server_token = token
        if token is None:
            os.environ.pop(SERVER_TOKEN_ENV, None)
        else:
            os.environ[SERVER_TOKEN_ENV] = token


def shm_dir() -> str:
    """Return ``/dev/shm`` when writable, otherwise the system temp dir."""
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK | os.X_OK):
        return "/dev/shm"
    return tempfile.gettempdir()


def scoped_prefix(kind: str, replica_id: str, server_token: str) -> str:
    """Build a filename prefix scoped to one server instance and replica."""
    safe_kind = sanitize_token(kind)
    safe_rep = sanitize_token(replica_id)
    safe_tok = sanitize_token(server_token)
    return f".vllm_tpu_agentic_{safe_kind}_{safe_rep}_{safe_tok}"


def _cleanup_owned_paths() -> None:
    with _cleanup_lock:
        paths = list(_owned_paths)
        _owned_paths.clear()
    for path in paths:
        with contextlib.suppress(OSError):
            os.unlink(path)


def ensure_cleanup_registered() -> None:
    """Register the process-exit `/dev/shm` cleanup handler once."""
    global _atexit_registered
    with _cleanup_lock:
        if not _atexit_registered:
            atexit.register(_cleanup_owned_paths)
            _atexit_registered = True


def register_owned_path(path: str) -> None:
    """Track a process-owned IPC file for best-effort removal at exit."""
    with _cleanup_lock:
        _owned_paths.add(path)
    ensure_cleanup_registered()


def atomic_write_json(path: str, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` to ``path`` via a same-directory temp file + rename."""
    directory = os.path.dirname(path) or "."
    tmp_path = os.path.join(
        directory,
        f".tmp_{os.path.basename(path)}_{os.getpid()}_{threading.get_ident()}",
    )
    data = json.dumps(dict(payload), separators=(",", ":"))
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(data)
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_path)
        raise
    register_owned_path(path)


def read_json_file(path: str) -> dict[str, Any] | None:
    """Read a JSON object from ``path``, returning ``None`` on error."""
    try:
        with open(path, encoding="utf-8") as f:
            parsed = json.load(f)
        return parsed if isinstance(parsed, dict) else None
    except (OSError, ValueError):
        return None


def is_pid_alive(pid: int) -> bool:
    """Return True if ``pid`` is a live non-zombie process on this host."""
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            stat_text = f.read()
        rparen = stat_text.rfind(")")
        if rparen != -1:
            fields = stat_text[rparen + 2 :].split()
            if fields and fields[0] == "Z":
                return False
    except OSError:
        pass
    return True
