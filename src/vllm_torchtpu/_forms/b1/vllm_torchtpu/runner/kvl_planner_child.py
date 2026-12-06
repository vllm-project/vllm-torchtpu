# SPDX-License-Identifier: Apache-2.0
"""Repack planner process of one staged PD consumer rank (q38 r3 LANDOFF).

Started by ``kvl_offthread.Planner`` as ``python -I kvl_planner_child.py``.
It reads frames from stdin and writes frames to stdout; each frame is an
8-byte little-endian length and a pickle. The first frame is
``("init", modules, state, parent_pid)``: ``modules`` lists ``(name, path)`` of
``pd_route``, ``pd_shared_compressed`` and ``pd_staging`` under the names the
worker imported them by, ``state`` the pickled static geometry of the
worker's ``StagedConsumer``. The modules are loaded by path with
``vllm_torchtpu`` stubbed out (a module without ``__path__``), so their
``envs`` and logger imports take the environment fallbacks and nothing from
the plugin, vLLM or a TPU runtime is imported.

Requests and answers:

- ``("plan", seq, uuid, pages, skip, first, zero_end, tables, num_tokens)``,
  where ``pages`` is the reservation's page lists by owner or ``("take",
  owners, counts, take)``: the reserved pages as one array, cut per owner in
  order (``owners`` None: the previous request's names) -> a ``("plan",
  seq, uuid, skip, zero_end, draft_rows, passes, chunks, plan_ns)`` frame
  whose ``chunks`` describe each chunk's items: ``("a", shape, dtype)`` for
  an array, whose bytes follow the frame in item order, or ``("o", value)``.
  ``draft_rows`` is None when ``indices`` reported none.
- A plan that raises -> ``("error", seq, uuid, traceback)``.
- ``("ping", token)`` -> ``("pong", token)``.

End of stdin (the worker closed the pipe or exited) ends the process.
"""

import importlib.util
import os
import pickle
import struct
import sys
import time
import traceback
import types

_HDR = struct.Struct("<Q")
_AFFINITY_EVERY_S = 2.0


def _read_exact(fd: int, n: int) -> bytes:
    parts, got = [], 0
    while got < n:
        b = os.read(fd, n - got)
        if not b:
            raise EOFError
        parts.append(b)
        got += len(b)
    return b"".join(parts)


def _write_all(fd: int, data) -> None:
    view = memoryview(data).cast("B")
    while len(view):
        view = view[os.write(fd, view) :]


def _send(fd: int, msg, arrays=()) -> None:
    head = pickle.dumps(msg, protocol=5)
    _write_all(fd, _HDR.pack(len(head)) + head)
    for a in arrays:
        if a.nbytes:
            _write_all(fd, a)


def _load(modules):
    """Loads the planner modules by path under the worker's names."""
    stubs = {"vllm_torchtpu"}
    for name, _ in modules:
        parts = name.split(".")
        stubs.update(".".join(parts[:i]) for i in range(1, len(parts)))
    for name in sorted(stubs, key=len):
        sys.modules.setdefault(name, types.ModuleType(name))
    loaded = {}
    for name, path in modules:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None, path
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        if "." in name:
            parent, _, leaf = name.rpartition(".")
            setattr(sys.modules[parent], leaf, module)
        spec.loader.exec_module(module)
        loaded[name] = module
    return loaded


def _follow_affinity(parent_pid: int) -> None:
    """Runs on the CPUs the worker runs on (it is pinned after warmup)."""
    try:
        cpus = os.sched_getaffinity(parent_pid)
        if cpus != os.sched_getaffinity(0):
            os.sched_setaffinity(0, cpus)
    except OSError:
        pass


def _encode(msg_head, planned, np):
    arrays = []

    def item(v):
        if isinstance(v, np.ndarray):
            a = np.ascontiguousarray(v)
            arrays.append(a)
            return ("a", a.shape, a.dtype.str)
        return ("o", v)

    chunks = [tuple(item(v) for v in chunk) for chunk in planned.plan.chunks]
    rows = planned.draft_rows if isinstance(planned.draft_rows, tuple) else None
    return msg_head + (
        planned.skip,
        planned.zero_end,
        rows,
        planned.plan.passes,
        chunks,
    ), arrays


def main() -> int:
    rfd = sys.stdin.fileno()
    # Results go out on the original stdout only; anything printed lands on stderr.
    wfd = os.dup(sys.stdout.fileno())
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    try:
        n = _HDR.unpack(_read_exact(rfd, _HDR.size))[0]
        kind, modules, state, parent_pid = pickle.loads(_read_exact(rfd, n))
    except EOFError:
        return 0
    assert kind == "init", kind
    loaded = _load(modules)
    st = loaded[modules[-1][0]]
    import numpy as np

    consumer = object.__new__(st.StagedConsumer)
    consumer.__dict__.update(pickle.loads(state))
    _follow_affinity(parent_pid)
    checked = time.monotonic()
    owners_seen = None
    while True:
        try:
            n = _HDR.unpack(_read_exact(rfd, _HDR.size))[0]
            msg = pickle.loads(_read_exact(rfd, n))
        except EOFError:
            return 0
        if msg[0] == "ping":
            _send(wfd, ("pong", msg[1]))
            continue
        _, seq, uuid, pages, skip, first, zero_end, tables, num_tokens = msg
        if isinstance(pages, tuple):
            _, owners, counts, take = pages
            if owners is not None:
                owners_seen = owners
            flat, pages, cursor = take.tolist(), {}, 0
            for name, count in zip(owners_seen, counts):
                pages[name] = flat[cursor : cursor + count]
                cursor += count
        now = time.monotonic()
        if now - checked >= _AFFINITY_EVERY_S:
            checked = now
            _follow_affinity(parent_pid)
        t0 = time.perf_counter_ns()
        try:
            planned = consumer.plan_snapshot(
                pages, skip, first, zero_end, tables, num_tokens
            )
        except Exception:  # the worker plans this load inline
            _send(wfd, ("error", seq, uuid, traceback.format_exc()))
            continue
        head, arrays = _encode(("plan", seq, uuid), planned, np)
        _send(wfd, head + (time.perf_counter_ns() - t0,), arrays)


if __name__ == "__main__":
    sys.exit(main())
