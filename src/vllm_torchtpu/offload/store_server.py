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
"""Out-of-process Raiden host stores for partitioned offload.

The native ``KVCacheStore`` allows one store per OS process: a second one in
the same process never opens its controller port (TPU probe j-b81fd0dd).
Partitioned offload (``kv_offload_partitioned``, N > 1) needs N target stores
and, with a drafter, N draft stores. Each store therefore runs in its own
*store-server* process, and the engine core talks to it through a
`RemoteRaidenManager`, which has the `RaidenOffloadingManager` calls that
`PartitionedRaidenManager`, `PairedRaidenManager`, the staged row scheduler
and the offload connector make.

- The server builds the same `RaidenOffloadingManager` (same kwargs: port,
  job name, world size, registry, pool group, namespace), so the workers
  register with the same controller address as with in-process stores, and
  the store joins the same registry.
- Transport: a duplex `multiprocessing` pipe, one per server, one request
  in flight at a time from the scheduler thread. Calls without a result
  (submits, touch, request lifecycle) are one-way; a failure of one marks
  the server broken and fails the next call. Polls (and event drains) can be
  started on every server before any is collected (`begin`), so a step pays
  about one round trip for all 2N polls, not 2N.
- Prefix lookups: `prefetch_lookups` runs a request's whole prefix walk in
  one round trip (stopping at the first miss, as the scheduler's walk does);
  the scheduler's per-key `lookup` calls are then answered from that batch
  until any call that can change an answer.
- Idle skip: every reply carries whether the server could report anything
  on a poll (jobs in flight, loads queued, finished jobs not yet taken);
  sending a job sets it locally. A poll (or a started poll) of a server with
  nothing is answered ``[]`` without a round trip, so a step's poll cost
  grows with the busy servers, not with 2N. Completions only exist for jobs
  the server holds, so an idle server has nothing to report; as a guard,
  every ``TPU_RAIDEN_STORE_SERVER_SWEEP_POLLS`` skipped polls one goes
  through anyway. A skipped poll still does a cheap local liveness check
  (``Process.is_alive()``, no RPC) and raises `StoreServerError` at once if
  the idle server died, instead of waiting for a job sent to it or the
  sweep.
- Lifecycle: the servers start together (forkserver by default), the engine
  waits for every server to report its store up, and any server that dies,
  or any call that fails in a server, raises `StoreServerError` in the
  engine core. There is no fallback to an in-process store.
"""

from __future__ import annotations

import collections
import contextlib
import importlib
import multiprocessing
import os
import pickle
import threading
import time
import traceback
import weakref
import zlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

# The store manager the server builds by default.
DEFAULT_FACTORY = "vllm_torchtpu.offload.raiden_store:RaidenOffloadingManager"

# Calls that cannot change a lookup answer: they keep the prefetched lookups.
_LOOKUP_SAFE = frozenset(
    {
        "lookup",
        "lookup_many",
        "get_load_source",
        "count_resident_prefix",
        "keys_to_store",
        "explain_missing",
        "touch",
        "refresh_resident",
        "on_new_request",
        "stats",
        "inflight_contains",
        "inflight_snapshot",
        "is_job_launched",
        "take_events",
        "enable_loss_trace",
        "ping",
    }
)


_NONE = object()


class StoreServerError(RuntimeError):
    """A store server died, could not start, or failed a call."""


@dataclass
class StoreServerConfig:
    """What one store server builds: ``factory(**kwargs)``, then ``attrs``
    set on the manager. ``name`` (the store's job name) labels logs and
    errors. ``debug`` enables the `debug_call` RPC (tests drive fake stores
    with it)."""

    name: str
    kwargs: dict[str, Any]
    attrs: dict[str, Any] = field(default_factory=dict)
    factory: str = DEFAULT_FACTORY
    debug: bool = False


def _resolve(path: str) -> Any:
    module, _, attr = path.partition(":")
    obj: Any = importlib.import_module(module)
    for part in attr.split("."):
        obj = getattr(obj, part)
    return obj


def _ctx(req_id: str) -> Any:
    from vllm.v1.kv_offload.base import ReqContext

    return ReqContext(req_id=req_id)


def _pack_exc(exc: BaseException) -> tuple[str, str, bytes | None]:
    text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    try:
        blob = pickle.dumps(exc)
        pickle.loads(blob)
    except Exception:
        blob = None
    return f"{type(exc).__name__}: {exc}", text, blob


# -- server side ---------------------------------------------------------------


class _Server:
    """The request loop of one store server."""

    def __init__(self, manager: Any, debug: bool):
        self.m = manager
        self.debug = debug

    def dispatch(self, name: str, args: tuple) -> Any:
        m = self.m
        if name == "lookup":
            key, rid = args
            return m.lookup(key, _ctx(rid))
        if name == "lookup_many":
            from vllm.v1.kv_offload.base import LookupResult

            keys, rid = args
            ctx = _ctx(rid)
            out = []
            for key in keys:
                result = m.lookup(key, ctx)
                out.append(result)
                if result == LookupResult.MISS:
                    break
            return out
        if name == "get_load_source":
            key, rid = args
            return m.get_load_source(key, _ctx(rid))
        if name in ("touch", "prepare_load", "prepare_store", "complete_load"):
            keys, rid = args
            return getattr(m, name)(keys, _ctx(rid))
        if name == "complete_store":
            keys, rid, extra = args
            return m.complete_store(keys, _ctx(rid), *extra)
        if name in ("on_new_request", "on_request_finished"):
            (rid,) = args
            return getattr(m, name)(_ctx(rid))
        if name == "on_schedule_end":
            from vllm.v1.kv_offload.base import ScheduleEndContext

            new, preempted = args
            return m.on_schedule_end(ScheduleEndContext(new, preempted))
        if name == "submit_load_job":
            job_id, keys, blocks, req_id, pinned, host_block_ids = args
            return m.submit_load_job(
                job_id,
                keys,
                blocks,
                req_id,
                pinned=pinned,
                host_block_ids=host_block_ids,
            )
        if name == "stats":
            stats = getattr(m, "_stats", None)
            return None if stats is None else dict(stats)
        if name == "stats_clear":
            if getattr(m, "_stats", None) is not None:
                m._stats.clear()
            return None
        if name == "inflight_contains":
            return [k in m._inflight_store_keys for k in args[0]]
        if name == "inflight_snapshot":
            return set(m._inflight_store_keys)
        if name == "inflight_discard":
            m._inflight_store_keys.difference_update(args[0])
            return None
        if name == "ping":
            return os.getpid()
        if name == "debug_call":
            if not self.debug:
                raise PermissionError("debug_call needs StoreServerConfig.debug")
            path, call_args, call_kwargs = args
            if ":" in path:
                # "module:function": function(manager, *args, **kwargs).
                return _resolve(path)(m, *call_args, **call_kwargs)
            obj = m
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj(*call_args, **call_kwargs) if callable(obj) else obj
        if name in _PLAIN_CALLS:
            return getattr(m, name)(*args)
        raise AttributeError(f"store server: no call {name!r}")

    def pending(self) -> bool:
        """Whether a poll could report anything: jobs in flight (admissions,
        paced store pieces), loads queued for room, or finished jobs not yet
        taken (a job can finish at submit, e.g. an unpinned load)."""
        m = self.m
        return bool(
            m.has_pending_work()
            or getattr(m, "_finished", None)
            or getattr(m, "_queued_loads", None)
        )


# Calls forwarded as ``manager.name(*args)``.
_PLAIN_CALLS = frozenset(
    {
        "count_resident_prefix",
        "keys_to_store",
        "refresh_resident",
        "explain_missing",
        "take_events",
        "has_pending_work",
        "reset_cache",
        "enable_loss_trace",
        "submit_store_job",
        "is_job_launched",
        "abandon_load",
        "on_store_job_cancelled",
        "poll_finished_jobs",
        "drain_jobs",
        "shutdown",
    }
)


def serve(conn: Any, config: StoreServerConfig) -> None:
    """Store-server process entry: build the manager, report ready, then
    answer requests until the pipe closes or ``_exit`` arrives.

    Request: ``(name, args, oneway)``. Reply (not sent for one-way calls):
    ``("ok", result, pending)`` or ``("error", (summary, traceback, pickled
    exception or None), pending)``, where ``pending`` is the manager's
    `has_pending_work` after the call. After a failed one-way call every
    later call answers with that failure."""
    try:
        manager = _resolve(config.factory)(**config.kwargs)
        for attr, value in config.attrs.items():
            setattr(manager, attr, value)
    except BaseException as exc:  # noqa: BLE001 - reported to the engine
        try:
            conn.send(("error", _pack_exc(exc), False))
        finally:
            conn.close()
        return
    server = _Server(manager, config.debug)
    conn.send(("ready", os.getpid(), False))
    broken: tuple | None = None
    while True:
        try:
            name, args, oneway = conn.recv()
        except (EOFError, OSError):
            # The engine core is gone: stop with it.
            break
        if name == "_exit":
            conn.send(("ok", None, False))
            break
        if broken is not None:
            if not oneway:
                conn.send(("error", broken, False))
            continue
        try:
            result = server.dispatch(name, args)
            if not oneway:
                conn.send(("ok", result, server.pending()))
        except BaseException as exc:  # noqa: BLE001 - reported to the engine
            packed = _pack_exc(exc)
            if oneway:
                broken = (
                    f"one-way {name} failed earlier: {packed[0]}",
                    packed[1],
                    None,
                )
            else:
                conn.send(("error", packed, server.pending()))
    conn.close()
    # Skip the native store's teardown at interpreter exit: it can hang
    # (kvbench j-91c6ab6b), and a store server that outlives its engine
    # would keep the controller port.
    import logging
    import sys

    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


# -- engine side -------------------------------------------------------------


class _RemoteStats(collections.Counter):
    """A snapshot of the server manager's ``_stats``; `clear` clears the
    server's too."""

    def __init__(self, proxy: RemoteRaidenManager, data: dict):
        super().__init__(data)
        self._proxy = proxy

    def clear(self) -> None:
        super().clear()
        self._proxy._send("stats_clear", ())


class _RemoteKeySet:
    """``_inflight_store_keys`` of the server manager: membership and
    `difference_update` go to the server; set operations take a snapshot."""

    def __init__(self, proxy: RemoteRaidenManager):
        self._proxy = proxy

    def __contains__(self, key: Any) -> bool:
        return self._proxy._call("inflight_contains", ([key],))[0]

    def contains_many(self, keys: Sequence[Any]) -> list[bool]:
        return self._proxy._call("inflight_contains", (list(keys),))

    def snapshot(self) -> set:
        return self._proxy._call("inflight_snapshot", ())

    def difference_update(self, keys: Iterable[Any]) -> None:
        self._proxy._send("inflight_discard", (list(keys),))

    def __iter__(self):
        return iter(self.snapshot())

    def __len__(self) -> int:
        return len(self.snapshot())

    def __or__(self, other: Any) -> set:
        return self.snapshot() | set(other)

    __ror__ = __or__


def _start_method() -> str:
    from vllm_torchtpu import envs

    return envs.TPU_RAIDEN_STORE_SERVER_START


def _context(method: str):
    ctx = multiprocessing.get_context(method)
    if method == "forkserver":
        # Children fork from a server that imported the store code once.
        ctx.set_forkserver_preload([__name__, "vllm_torchtpu.offload.raiden_store"])
    return ctx


def _finalize(proc: Any, conn: Any) -> None:
    with contextlib.suppress(Exception):
        conn.close()
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        if proc.is_alive():
            proc.kill()


class RemoteRaidenManager:
    """A `RaidenOffloadingManager` running in a store-server process (see
    the module doc). Same calls; arguments and results are pickled; a
    request context crosses as its ``req_id`` (all the store manager reads).
    """

    # Read by PartitionedRaidenManager / PartitionedStagedScheduler: polls
    # can be started on every remote manager before any is collected.
    remote = True

    def __init__(self, config: StoreServerConfig, *, method: str | None = None):
        self.config = config
        self.name = config.name
        method = method or _start_method()
        ctx = _context(method)
        self._conn, child = ctx.Pipe(duplex=True)
        self._proc = ctx.Process(
            target=serve,
            args=(child, config),
            name=f"raiden-store-{config.name}",
            daemon=True,
        )
        self._proc.start()
        child.close()
        self._finalizer = weakref.finalize(self, _finalize, self._proc, self._conn)
        self._lock = threading.RLock()
        self._ready = False
        self._closed = False
        self.pid: int | None = None
        self._pending = False
        # Idle skip: a poll of a server with nothing in flight (`_pending`
        # False) returns [] without a round trip; every `sweep_polls`
        # skipped polls one goes through anyway (0: never).
        from vllm_torchtpu import envs

        self.sweep_polls = envs.TPU_RAIDEN_STORE_SERVER_SWEEP_POLLS
        # Staggered by name, so the servers' sweeps fall on different steps.
        self._skipped_polls = zlib.crc32(config.name.encode()) % max(
            self.sweep_polls, 1
        )
        self._begun_skipped = False
        self.poll_rpcs = 0  # polls that went to the server (stats, tests)
        # Started but not yet collected requests (names, in order), and the
        # replies of collected ones a caller has not taken yet.
        self._begun: collections.deque[str] = collections.deque()
        self._stash: dict[str, collections.deque] = collections.defaultdict(
            collections.deque
        )
        # (req_id, key) -> LookupResult from prefetch_lookups.
        self._lookups: dict[tuple[str, Any], Any] = {}
        self._inflight_store_keys = _RemoteKeySet(self)

    # -- lifecycle ---------------------------------------------------------

    def _dead(self, what: str) -> StoreServerError:
        self._closed = True
        code = self._proc.exitcode
        return StoreServerError(
            f"Raiden store server {self.name!r} (pid {self._proc.pid}) {what}"
            f"{'' if code is None else f' (exit code {code})'}; the engine "
            "cannot continue without its host store"
        )

    def _recv(self, deadline: float | None = None) -> tuple:
        conn = self._conn
        while True:
            try:
                if conn.poll(1.0):
                    return conn.recv()
            except (EOFError, OSError) as exc:
                raise self._dead(f"closed its pipe ({type(exc).__name__})") from exc
            if not self._proc.is_alive():
                # A reply may have landed just before it exited.
                try:
                    if conn.poll(0):
                        return conn.recv()
                except (EOFError, OSError):
                    pass
                raise self._dead("died")
            if deadline is not None and time.monotonic() > deadline:
                raise StoreServerError(
                    f"Raiden store server {self.name!r} (pid {self._proc.pid}) "
                    "not up in time (TPU_RAIDEN_STORE_SERVER_READY_TIMEOUT_S)"
                )

    def wait_ready(self, timeout_s: float = 0) -> None:
        """Block until the server's store is up (its construction blocks
        until its workers register); raise if it fails or dies first."""
        if self._ready:
            return
        deadline = time.monotonic() + timeout_s if timeout_s > 0 else None
        status, payload, _ = self._recv(deadline)
        if status != "ready":
            summary, text, _ = payload
            self._closed = True
            raise StoreServerError(
                f"Raiden store server {self.name!r} failed to start: {summary}\n"
                f"--- server traceback ---\n{text}"
            )
        self.pid = payload
        self._ready = True

    def is_alive(self) -> bool:
        return self._proc.is_alive()

    def shutdown(self) -> None:
        """Shut the store manager down (drains its jobs), then stop the
        server."""
        if self._closed:
            return
        try:
            self._call("shutdown", ())
            with self._lock:
                self._conn.send(("_exit", (), False))
                self._recv(time.monotonic() + 10)
        finally:
            self._closed = True
            self._proc.join(10)
            self._finalizer()

    def kill(self) -> None:
        """Tests: kill the server without a shutdown."""
        self._proc.kill()
        self._proc.join(10)

    # -- transport ---------------------------------------------------------

    def _check(self) -> None:
        if self._closed:
            raise StoreServerError(f"Raiden store server {self.name!r} is closed")
        if not self._ready:
            self.wait_ready()

    def _put(self, name: str, args: tuple, oneway: bool) -> None:
        if name == "poll_finished_jobs":
            self.poll_rpcs += 1
        try:
            self._conn.send((name, args, oneway))
        except (BrokenPipeError, EOFError, OSError) as exc:
            raise self._dead(f"refused {name} ({type(exc).__name__})") from exc

    def _take(self, name: str) -> Any:
        status, payload, pending = self._recv()
        self._pending = pending
        if status == "ok":
            return payload
        summary, text, blob = payload
        cause = StoreServerError(
            f"Raiden store server {self.name!r}: {name} failed: {summary}\n"
            f"--- server traceback ---\n{text}"
        )
        if blob is not None:
            try:
                exc = pickle.loads(blob)
            except Exception:
                exc = None
            if isinstance(exc, BaseException):
                raise exc from cause
        raise cause

    def _drain_begun(self) -> None:
        while self._begun:
            self._drain_one()

    def _call(self, name: str, args: tuple) -> Any:
        with self._lock:
            self._check()
            if name not in _LOOKUP_SAFE:
                self._lookups.clear()
            self._drain_begun()
            self._put(name, args, False)
            return self._take(name)

    def _send(self, name: str, args: tuple) -> None:
        with self._lock:
            self._check()
            if name not in _LOOKUP_SAFE:
                self._lookups.clear()
            self._put(name, args, True)

    def begin(self, name: str) -> None:
        """Start ``name`` (``poll_finished_jobs`` or ``take_events``)
        without waiting; the next such call collects its reply. A poll of
        an idle server is skipped (see `_skip_poll`)."""
        with self._lock:
            if name == "poll_finished_jobs" and self._skip_poll():
                # The matching poll_finished_jobs answers [] without
                # counting toward the sweep again.
                self._begun_skipped = True
                return
            self._check()
            if name not in _LOOKUP_SAFE:
                self._lookups.clear()
            self._put(name, (), False)
            self._begun.append(name)

    def begin_call(self, name: str, args: tuple) -> None:
        """Start an arbitrary RPC ``name(*args)`` without waiting; collect its
        reply via `collect_call(name)`. Used by `PartitionedRaidenManager` to
        pipeline parallel probes (`count_resident_prefix`, `keys_to_store`)
        across all partition store servers in one round trip."""
        with self._lock:
            self._check()
            if name not in _LOOKUP_SAFE:
                self._lookups.clear()
            self._put(name, args, False)
            self._begun.append(name)

    def collect_call(self, name: str) -> Any:
        """Collect the reply of a pipelined `begin_call(name, ...)`."""
        return self._collect(name)

    def poll_begin(self) -> None:
        self.begin("poll_finished_jobs")

    def _skip_poll(self) -> bool:
        """Idle skip for the next poll; counts toward the sweep. A poll
        already started (or stashed) is never skipped. A skip answers []
        without a round trip, so it also does a local liveness check (no
        RPC, the same `Process.is_alive()` a sweep poll's round trip would
        eventually fail on) and raises the usual engine error at once if
        the idle server already died, instead of waiting up to
        `sweep_polls` skipped polls for the sweep to notice."""
        if (
            self._pending
            or "poll_finished_jobs" in self._begun
            or self._stash.get("poll_finished_jobs")
        ):
            return False
        if self.sweep_polls and self._skipped_polls + 1 >= self.sweep_polls:
            self._skipped_polls = 0
            return False
        self._skipped_polls += 1
        if not self._proc.is_alive():
            raise self._dead("died")
        return True

    def _collect(self, name: str) -> Any:
        with self._lock:
            if self._stash.get(name) or name in self._begun:
                while not self._stash.get(name):
                    self._drain_one()
                status, value = self._stash[name].popleft()
                if status == "error":
                    raise value
                return value
        return self._call(name, ())

    def _drain_one(self) -> None:
        name = self._begun.popleft()
        try:
            self._stash[name].append(("ok", self._take(name)))
        except StoreServerError:
            raise
        except BaseException as exc:  # noqa: BLE001 - re-raised on take
            self._stash[name].append(("error", exc))

    # -- lookups -----------------------------------------------------------

    def prefetch_lookups(self, req_id: str, keys: Sequence[Any]) -> None:
        """Run ``lookup`` over ``keys`` in order (up to the first miss) in
        one round trip; the next per-key lookups of ``req_id`` read the
        answers until a call that can change one."""
        keys = list(keys)
        if not keys:
            return
        results = self._call("lookup_many", (keys, req_id))
        with self._lock:
            for key, result in zip(keys, results):
                self._lookups[(req_id, key)] = result

    def lookup(self, key: Any, req_context: Any) -> Any:
        rid = req_context.req_id
        with self._lock:
            hit = self._lookups.pop((rid, key), _NONE)
        if hit is not _NONE:
            return hit
        return self._call("lookup", (key, rid))

    def get_load_source(self, key: Any, req_context: Any) -> Any:
        return self._call("get_load_source", (key, req_context.req_id))

    def count_resident_prefix(self, keys: Iterable[Any]) -> int:
        return self._call("count_resident_prefix", (list(keys),))

    def keys_to_store(self, keys: Sequence[Any]) -> set:
        return self._call("keys_to_store", (list(keys),))

    def refresh_resident(
        self,
        keys: Sequence[Any],
        skip_leading_absent: bool = False,
        host_start_idx: int = 0,
    ) -> int:
        if skip_leading_absent or host_start_idx:
            return self._call(
                "refresh_resident",
                (list(keys), bool(skip_leading_absent), int(host_start_idx)),
            )
        return self._call("refresh_resident", (list(keys),))

    def explain_missing(self, key: Any) -> Any:
        return self._call("explain_missing", (key,))

    def touch(self, keys: Iterable[Any], req_context: Any) -> None:
        self._send("touch", (list(keys), req_context.req_id))

    # -- load / store preparation -------------------------------------------

    def prepare_load(self, keys: Iterable[Any], req_context: Any) -> Any:
        return self._call("prepare_load", (list(keys), req_context.req_id))

    def complete_load(self, keys: Iterable[Any], req_context: Any) -> None:
        self._send("complete_load", (list(keys), req_context.req_id))

    def prepare_store(self, keys: Iterable[Any], req_context: Any) -> Any:
        return self._call("prepare_store", (list(keys), req_context.req_id))

    def complete_store(
        self, keys: Iterable[Any], req_context: Any, *extra: Any
    ) -> None:
        self._send("complete_store", (list(keys), req_context.req_id, extra))

    # -- request lifecycle and housekeeping ------------------------------------

    def on_new_request(self, req_context: Any) -> Any:
        # The Raiden manager keeps no per-request policy: it always answers a
        # default context, so the call need not wait.
        from vllm.v1.kv_offload.base import RequestOffloadingContext

        self._send("on_new_request", (req_context.req_id,))
        return RequestOffloadingContext()

    def on_request_finished(self, req_context: Any) -> None:
        self._send("on_request_finished", (req_context.req_id,))

    def on_schedule_end(self, context: Any) -> None:
        with self._lock:
            self._lookups.clear()
        self._send(
            "on_schedule_end",
            (list(context.new_req_ids), list(context.preempted_req_ids)),
        )

    def take_events(self) -> list:
        return self._collect("take_events")

    def has_pending_work(self) -> bool:
        # The server's answer after the last reply, or True once a job was
        # sent since (a job finishes only through a poll, which replies).
        return self._pending

    def reset_cache(self) -> None:
        self._call("reset_cache", ())

    def get_stats(self) -> None:
        return None

    def enable_loss_trace(self) -> None:
        self._send("enable_loss_trace", ())

    @property
    def _stats(self) -> _RemoteStats | None:
        data = self._call("stats", ())
        return None if data is None else _RemoteStats(self, data)

    # -- jobs ------------------------------------------------------------------

    def submit_store_job(
        self, job_id: int, keys: list[Any], device_block_ids: list[int]
    ) -> None:
        self._pending = True
        self._send("submit_store_job", (job_id, list(keys), list(device_block_ids)))

    def submit_load_job(
        self,
        job_id: int,
        keys: list[Any],
        device_block_ids: list[int],
        req_id: str,
        pinned: bool = True,
        host_block_ids: Sequence[int] | None = None,
    ) -> None:
        self._pending = True
        self._send(
            "submit_load_job",
            (
                job_id,
                list(keys),
                list(device_block_ids),
                req_id,
                pinned,
                None if host_block_ids is None else list(host_block_ids),
            ),
        )

    def is_job_launched(self, job_id: int) -> bool:
        return self._call("is_job_launched", (job_id,))

    def abandon_load(self, keys: list[Any]) -> None:
        self._pending = True
        self._send("abandon_load", (list(keys),))

    def on_store_job_cancelled(self, keys: list[Any]) -> None:
        self._pending = True
        self._send("on_store_job_cancelled", (list(keys),))

    def poll_finished_jobs(self) -> list:
        with self._lock:
            if self._begun_skipped:
                self._begun_skipped = False
                return []
            if self._skip_poll():
                return []
        return self._collect("poll_finished_jobs")

    def drain_jobs(self, job_ids: set[int]) -> list:
        return self._call("drain_jobs", (set(job_ids),))

    # -- tests -------------------------------------------------------------------

    def ping(self) -> int:
        return self._call("ping", ())

    def debug_call(self, path: str, *args: Any, **kwargs: Any) -> Any:
        """Call (or read) ``path`` (dotted, from the manager; or
        ``module:function``, called with the manager first) in the server;
        needs ``config.debug``."""
        return self._call("debug_call", (path, args, kwargs))


def start_store_servers(
    configs: Sequence[StoreServerConfig],
    *,
    method: str | None = None,
    timeout_s: float | None = None,
) -> list[RemoteRaidenManager]:
    """Start one store server per config, all at once, and wait until every
    store is up. If any fails or dies, stop the others and raise."""
    if timeout_s is None:
        from vllm_torchtpu import envs

        timeout_s = envs.TPU_RAIDEN_STORE_SERVER_READY_TIMEOUT_S
    t0 = time.monotonic()
    proxies: list[RemoteRaidenManager] = []
    try:
        for config in configs:
            proxies.append(RemoteRaidenManager(config, method=method))
        deadline = t0 + timeout_s if timeout_s else None
        for proxy in proxies:
            left = 0.0 if deadline is None else max(deadline - time.monotonic(), 0.001)
            proxy.wait_ready(left)
    except BaseException:
        for proxy in proxies:
            proxy._closed = True
            proxy._finalizer()
        raise
    logger.info(
        "TPURaidenOffloadingConnector: %d store servers up in %.1f s (%s): %s",
        len(proxies),
        time.monotonic() - t0,
        method or _start_method(),
        ", ".join(f"{p.name} pid {p.pid}" for p in proxies),
    )
    return proxies
