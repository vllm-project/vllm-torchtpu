# SPDX-License-Identifier: Apache-2.0
"""Repack planning in a planner process from the reservation on, and the late
rank's poll defer (q38 r3 LANDOFF).

``VLLM_TPU_KVL_OFFTHREAD=1`` (default off) needs ``VLLM_TPU_KVL_INWAIT=1``
(``kvl_inwait``: its refusals and its submit-first order stay) and acts on
every rank of a staged consumer:

- **Planner process.** At engage the rank starts one child process
  (``kvl_planner_child.py``, its own interpreter, so no GIL is shared with the
  worker's main thread) holding a copy of the consumer's static staging
  geometry. The child follows the worker's CPU affinity.
- **Snapshot at reserve.** When ``reserve`` gives a load its staging pages
  (``_stage3_reserve_destination`` or ``_stage3_reserve_destination_reduced``),
  the main thread takes the plan's inputs: the reservation's page map, its
  ``skips`` entry, its ``draft_zero_end``, its ``draft_cached_start`` (q38
  DKV-E, QWEN4_EXP_PD_DRAFT_CACHE; 0 with the flag off), a copy of the
  destination tables and the token count, and queues them. A sender thread
  pickles and writes them to the child, which plans them
  (``StagedConsumer.plan_snapshot``, the calls ``plan_repack`` makes) and
  writes the index vectors and the plan's ``draft_cached`` count back; a reader
  thread reads them into numpy arrays with ``readv`` (the copy runs outside
  the GIL). The per-load DKV-E state (``draft_cached``, ``last_draft_cached``)
  is never part of the child's static copy; it reaches the child only in the
  snapshot (BENLPORT DKV-E fix).
- **Validity key.** A plan keeps the page map object of the reservation it was
  made for. At the named step it is used only if that very object is still
  ``reservations[uuid]``, the load's tables and token count equal the
  snapshot's, and its ``draft_cached_start`` still equals the snapshot's.
  ``reserve`` writes the ``skips``, draft-zero and draft-cached entries
  together with a new page map and ``release`` drops them together, so the
  object's identity carries them too. An admission restore puts back the same objects
  (``_stage3_admission_snapshot`` copies the maps shallowly), so a plan made
  before it stays valid; a released, cancelled, rolled-back or re-reserved
  load holds another object or none, and its plan is dropped.
- **Hand-off.** ``repack_landed`` pops the plan and checks the key, then
  dispatches the device repack from it as before. A load without a valid plan
  plans inline; nothing waits for the child. The first ``VERIFY_FIRST`` plans
  are also planned inline and compared; a difference turns the planner off.
- **Poll defer.** With QWEN4_EXP_PD_EARLY_POLL on a sharded consumer, a rank
  whose previous-results copy has already landed when it reaches the early
  poll skips that step's Raiden poll (``_poll_finished``, rank-local there)
  and polls at its next step whose copy is still pending, after at most
  ``DEFER_MAX`` skipped steps in a row.
- **Failure.** If the child exits, stops answering for ``STUCK_S`` or a thread
  fails, the rank logs it once and plans as ``kvl_inwait`` does (in its host
  waits, else inline). Nothing on the main thread waits on the child or its
  pipes.

The same as with ``kvl_inwait`` alone: every collective and its order on every
rank, every device program and its inputs (a plan is the same function of the
same inputs). What differs: where and when a plan is computed, and, with the
poll defer, the step in which a late rank reports a landing (the scheduler
names that load up to ``DEFER_MAX`` steps later).
"""

import collections
import contextlib
import fcntl
import io
import os
import pathlib
import pickle
import struct
import subprocess
import sys
import threading
import time
from collections import deque

import numpy as np

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENABLED = envs.VLLM_TPU_KVL_OFFTHREAD
DEFER_MAX = 4
VERIFY_FIRST = 3
STUCK_S = 30.0
MAX_QUEUED = 512
MAX_ERRORS = 8
CHILD = pathlib.Path(__file__).with_name("kvl_planner_child.py")
_HDR = struct.Struct("<Q")
# Per-load state of a consumer, never sent to the planner.
_PER_LOAD = frozenset(
    {
        "reservations",
        "skips",
        "tokens",
        "draft_zero",
        # q38 DKV-E per-load state (BENLPORT fix): the child gets each load's
        # draft_cached_start in its snapshot, never a stale copy of these.
        "draft_cached",
        "last_draft_cached",
        "quarantine",
        "free",
        "last_draft_rows",
        "draft_counters",
        "_draft_logged",
        "_verify_seen",
        "_verify_main_total",
        "_packed_ops",
        "_packed_ok",
        "_take_crcs",
        "_last_take_crc",
        "_free_keys",
        "_free_hash",
    }
)
_SAFE_ROOTS = frozenset(
    {
        "builtins",
        "copyreg",
        "collections",
        "numpy",
        "_codecs",
        "torch",
        "enum",
        "dataclasses",
        "functools",
        "types",
    }
)

_Job = collections.namedtuple(
    "_Job", "seq pages skips zero_end tables num_tokens cached_until"
)


def _staging_modules(staging) -> list[tuple[str, str]]:
    """(name, path) of the planner's modules, under the worker's names."""
    st = sys.modules[type(staging).__module__]
    return [
        (m.__name__, str(m.__file__))
        for m in (st.pd_route, st.pd_shared_compressed, st)
    ]


def _widen_pipe(fd: int) -> int:
    """Raises the result pipe's capacity to the system's limit, so the reader
    thread wakes about once per plan instead of once per 64 KiB (each wake
    takes the GIL). Returns the capacity in bytes (0 if unknown)."""
    try:
        with open("/proc/sys/fs/pipe-max-size") as f:
            limit = int(f.read())
        return fcntl.fcntl(fd, fcntl.F_SETPIPE_SZ, limit)
    except (OSError, ValueError, AttributeError):
        try:
            return fcntl.fcntl(fd, fcntl.F_GETPIPE_SZ)
        except (OSError, AttributeError):
            return 0


def geometry_state(staging, modules) -> tuple[bytes, list[str]]:
    """The consumer's static attributes the child can unpickle (classes only
    from the planner modules, numpy, torch and the standard library), and the
    names of the attributes left out."""
    import torch

    allowed = {name for name, _ in modules}

    class _Check(pickle.Unpickler):
        def find_class(self, module, name):
            if module not in allowed and module.split(".")[0] not in _SAFE_ROOTS:
                raise pickle.UnpicklingError(module)
            return super().find_class(module, name)

    keep, left = {}, []
    for key, value in staging.__dict__.items():
        if key in _PER_LOAD or callable(value) or isinstance(value, torch.Tensor):
            left.append(key)
            continue
        try:
            data = pickle.dumps(value, protocol=5)
            _Check(io.BytesIO(data)).load()
        except Exception:
            left.append(key)
            continue
        keep[key] = value
    return pickle.dumps(keep, protocol=5), sorted(left)


def same_plan(a, b) -> bool:
    """Exact equality of two ``PlannedRepack``s (arrays by dtype, shape and
    values; everything else by ``==``)."""
    import dataclasses

    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (
            isinstance(a, np.ndarray)
            and isinstance(b, np.ndarray)
            and a.dtype == b.dtype
            and a.shape == b.shape
            and np.array_equal(a, b)
        )
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        return type(a) is type(b) and all(
            same_plan(getattr(a, f.name), getattr(b, f.name))
            for f in dataclasses.fields(a)
        )
    if isinstance(a, (list, tuple)):
        return (
            isinstance(b, (list, tuple))
            and len(a) == len(b)
            and all(same_plan(x, y) for x, y in zip(a, b))
        )
    return a is b or a == b


class Planner:
    """One rank's planner process and the worker-side state of its plans.

    ``reserved``, ``take``, ``sweep`` and ``check`` run on the main thread; the
    sender and reader threads touch only ``_sendq``, ``results``, ``_sent`` and
    the counters they own."""

    def __init__(self, staging, rank: int = -1, tp_rank: int = -1) -> None:
        # q38 DKV-E (BENLPORT fix): refuse to start, never plan silently, when the
        # staged consumer cannot carry the producer's draft end into a snapshot
        # plan (kvl_inwait._engage_offthread then plans in host waits and inline).
        import inspect

        if not callable(getattr(staging, "draft_cached_start", None)) or (
            "draft_cached_until"
            not in inspect.signature(staging.plan_snapshot).parameters
        ):
            raise ValueError(
                "VLLM_TPU_KVL_OFFTHREAD refused: the staged consumer's plan_snapshot "
                "does not take draft_cached_until (q38 DKV-E, QWEN4_EXP_PD_DRAFT_CACHE)"
            )
        self.staging = staging
        self.rank, self.tp_rank = rank, tp_rank
        self.st = sys.modules[type(staging).__module__]
        self.seq = 0
        self.jobs: dict = {}  # uuid -> _Job, main thread only
        self.results: dict = {}  # uuid -> (seq, PlannedRepack), written by the reader
        self._sent: deque = deque()  # (seq, monotonic submit time) not answered yet
        self._sendq: deque = deque()
        self._cv = threading.Condition()
        self._closing = False
        self.dead: str | None = None
        self._dead_logged = False
        self.ready = False
        self.c = dict.fromkeys(
            (
                "submitted",
                "answered",
                "errors",
                "used",
                "late",
                "stale",
                "nojob",
                "dropped",
                "verified",
                "plan_ns",
                "plan_max_ns",
            ),
            0,
        )
        modules = _staging_modules(staging)
        # QWEN4_EXP_PD_FAST_ADMIT is cached on first use; the child gets the value.
        staging._fast()
        state, self.left_out = geometry_state(staging, modules)
        env = dict(os.environ)
        env.update(
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            JAX_PLATFORMS="cpu",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
        )
        self.proc = subprocess.Popen(
            [sys.executable, "-I", str(CHILD)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
            close_fds=True,
        )
        stdin, stdout = self.proc.stdin, self.proc.stdout
        assert stdin is not None and stdout is not None
        self._wfd = stdin.fileno()
        self._rfd = stdout.fileno()
        self.pipe_bytes = _widen_pipe(self._rfd)
        self._submit(("init", modules, state, os.getpid()))
        self._submit(("ping", 0))
        self._threads = [
            threading.Thread(
                target=self._sender, name="kvl-offthread-send", daemon=True
            ),
            threading.Thread(
                target=self._reader, name="kvl-offthread-read", daemon=True
            ),
        ]
        for t in self._threads:
            t.start()

    # --- main thread -------------------------------------------------------

    def live(self) -> bool:
        if self.dead is not None:
            if not self._dead_logged:
                self._dead_logged = True
                logger.warning(
                    "q38 KVL_OFFTHREAD rank=%d tp_rank=%d planner down (%s): "
                    "planning in host waits and inline from here on",
                    self.rank,
                    self.tp_rank,
                    self.dead,
                )
            return False
        return True

    def reserved(self, req_meta) -> None:
        """The load ``req_meta`` was just given staging pages: snapshot its
        plan's inputs and queue them for the child."""
        if not self.live():
            return
        staging = self.staging
        uuid = int(req_meta.uuid)
        pages = staging.reservations.get(uuid)
        if pages is None:
            return
        job = self.jobs.get(uuid)
        if job is not None and job.pages is pages:
            return  # reserve found the load already holding these pages
        if len(self._sendq) >= MAX_QUEUED:
            self.c["dropped"] += 1
            return
        num_tokens = int(req_meta.num_tokens)
        skips = staging.skips.get(uuid, (0, None))
        zero_end = staging.draft_zero_end(uuid, num_tokens)
        # q38 DKV-E (BENLPORT fix): the producer's published draft end, fixed at
        # reserve like draft_zero_end; 0 with QWEN4_EXP_PD_DRAFT_CACHE off.
        cached_until = int(staging.draft_cached_start(uuid))
        tables = [list(table) for table in req_meta.group_block_ids]
        self.seq += 1
        self.jobs[uuid] = _Job(
            self.seq, pages, skips, zero_end, tables, num_tokens, cached_until
        )
        self._sent.append((self.seq, time.monotonic()))
        self.c["submitted"] += 1
        self._submit(
            (
                "plan",
                self.seq,
                uuid,
                pages,
                skips[0],
                skips[1],
                zero_end,
                tables,
                num_tokens,
                cached_until,
            )
        )

    def has_job(self, uuid) -> bool:
        return self.dead is None and uuid in self.jobs

    def take(self, pending):
        """The named step's plan for ``pending`` (``_pending_repacks`` entry:
        uuid, tables, tokens) if the child made one for this very reservation,
        else None (the caller plans inline)."""
        uuid, tables, num_tokens = pending
        job = self.jobs.pop(uuid, None)
        if job is None:
            self.c["nojob"] += 1
            return None
        if self.dead is not None:
            self.results.pop(uuid, None)
            self.c["late"] += 1
            return None
        res = self.results.pop(uuid, None)
        if res is None or res[0] != job.seq:
            self.c["late"] += 1
            return None
        staging = self.staging
        if not (
            staging.reservations.get(uuid) is job.pages
            and num_tokens == job.num_tokens
            and tables == job.tables
            # q38 DKV-E (BENLPORT fix): a plan made for another draft end is stale.
            and int(staging.draft_cached_start(uuid)) == job.cached_until
        ):
            self.c["stale"] += 1
            return None
        planned = res[1]
        if self.c["verified"] < VERIFY_FIRST and self.live():
            self.c["verified"] += 1
            inline = staging.plan_repack_ahead(uuid, tables, num_tokens)
            same = same_plan(planned, inline)
            logger.info(
                "q38 KVL_OFFTHREAD rank=%d tp_rank=%d check %d/%d uuid=%d tokens=%d "
                "chunks=%d same=%d",
                self.rank,
                self.tp_rank,
                self.c["verified"],
                VERIFY_FIRST,
                uuid,
                num_tokens,
                len(inline.plan.chunks),
                int(same),
            )
            if not same:
                self._die("the planner's plan differs from the inline plan")
                return inline
        self.c["used"] += 1
        return planned

    def sweep(self) -> None:
        """Drops plans of loads that no longer hold the reservation they were
        made for (released, cancelled or re-reserved), and declares the child
        dead when it has left a request unanswered for ``STUCK_S``."""
        reservations = self.staging.reservations
        for uuid in [
            u for u, j in self.jobs.items() if reservations.get(u) is not j.pages
        ]:
            del self.jobs[uuid]
        for uuid in [u for u in list(self.results) if u not in self.jobs]:
            self.results.pop(uuid, None)
        if self.dead is None:
            sent = self._sent
            if sent and time.monotonic() - sent[0][1] > STUCK_S:
                self._die(f"request {sent[0][0]} unanswered for {STUCK_S:.0f} s")
            elif self.proc.poll() is not None:
                self._die(f"planner process exited with {self.proc.returncode}")
        self.live()

    def close(self) -> None:
        with self._cv:
            self._closing = True
            self._cv.notify()
        with contextlib.suppress(OSError):
            self.proc.kill()

    # --- sender and reader threads -----------------------------------------

    def _submit(self, msg) -> None:
        with self._cv:
            self._sendq.append(msg)
            self._cv.notify()

    def _die(self, reason: str) -> None:
        if self.dead is None:
            self.dead = reason
        with contextlib.suppress(OSError):
            self.proc.kill()

    def _sender(self) -> None:
        try:
            while self.dead is None:
                with self._cv:
                    while not self._sendq and not self._closing:
                        self._cv.wait()
                    if not self._sendq:
                        return
                    msg = self._sendq.popleft()
                data = pickle.dumps(msg, protocol=5)
                view = memoryview(_HDR.pack(len(data)) + data)
                while len(view):
                    view = view[os.write(self._wfd, view) :]
        except Exception as exc:  # pylint: disable=broad-except
            self._die(f"sender: {type(exc).__name__}: {exc}")

    def _read_exact(self, n: int) -> bytes:
        parts, got = [], 0
        while got < n:
            b = os.read(self._rfd, n - got)
            if not b:
                raise EOFError("planner pipe closed")
            parts.append(b)
            got += len(b)
        return b"".join(parts)

    def _read_into(self, a: np.ndarray) -> None:
        view = memoryview(a).cast("B")
        got = 0
        while got < len(view):
            k = os.readv(self._rfd, [view[got:]])
            if not k:
                raise EOFError("planner pipe closed")
            got += k

    def _answered(self, seq: int) -> None:
        sent = self._sent
        while sent and sent[0][0] <= seq:
            sent.popleft()

    def _reader(self) -> None:
        st = self.st
        try:
            while self.dead is None:
                n = _HDR.unpack(self._read_exact(_HDR.size))[0]
                msg = pickle.loads(self._read_exact(n))
                kind = msg[0]
                if kind == "pong":
                    self.ready = True
                    continue
                if kind == "error":
                    _, seq, uuid, tb = msg
                    self._answered(seq)
                    self.c["errors"] += 1
                    if self.c["errors"] == 1:
                        logger.warning(
                            "q38 KVL_OFFTHREAD rank=%d planner failed on uuid=%d "
                            "(planned inline):\n%s",
                            self.rank,
                            uuid,
                            tb,
                        )
                    if self.c["errors"] >= MAX_ERRORS:
                        self._die(f"{self.c['errors']} plans failed in the planner")
                    continue
                _, seq, uuid, skip, zero_end, rows, passes, descs, draft_cached, plan_ns = msg
                chunks = []
                for desc in descs:
                    values = []
                    for item in desc:
                        if item[0] == "a":
                            a = np.empty(item[1], dtype=np.dtype(item[2]))
                            if a.nbytes:
                                self._read_into(a)
                            values.append(a)
                        else:
                            values.append(item[1])
                    chunks.append(tuple(values))
                planned = st.PlannedRepack(
                    plan=st.RepackPlan(passes=passes, chunks=chunks),
                    skip=skip,
                    zero_end=zero_end,
                    draft_rows=st._ROWS_UNSET if rows is None else rows,
                    # q38 DKV-E counters (BENLPORT fix): the child's planning call's
                    # last_draft_cached, as plan_repack_ahead returns it inline.
                    draft_cached=int(draft_cached),
                )
                self.results[uuid] = (seq, planned)
                self._answered(seq)
                self.c["answered"] += 1
                self.c["plan_ns"] += plan_ns
                self.c["plan_max_ns"] = max(self.c["plan_max_ns"], plan_ns)
        except Exception as exc:  # pylint: disable=broad-except
            self._die(f"reader: {type(exc).__name__}: {exc}")

    def stats_line(self, defer: dict) -> str:
        c = self.c
        dead = "0" if self.dead is None else repr(self.dead)
        mean = c["plan_ns"] / max(1, c["answered"]) / 1e6
        return (
            f"q38 KVL_OFFTHREAD rank={self.rank} tp_rank={self.tp_rank} "
            f"pid={os.getpid()} child={self.proc.pid} ready={int(self.ready)} "
            f"pipe_kib={self.pipe_bytes >> 10} "
            f"submitted={c['submitted']} "
            f"answered={c['answered']} errors={c['errors']} used={c['used']} "
            f"late={c['late']} stale={c['stale']} nojob={c['nojob']} "
            f"dropped={c['dropped']} verified={c['verified']} "
            f"child_plan_ms_mean={mean:.3f} "
            f"child_plan_ms_max={c['plan_max_ns'] / 1e6:.3f} jobs={len(self.jobs)} "
            f"results={len(self.results)} polls_deferred={defer['deferred']} "
            f"defer_cap_hits={defer['cap_hits']} dead={dead}"
        )


class PollDefer:
    """The late rank's Raiden poll defer: at most ``DEFER_MAX`` skipped polls
    in a row, then a poll whatever the copy's state."""

    def __init__(self) -> None:
        self.run = 0
        self.skip = False
        self.c = dict(deferred=0, cap_hits=0)

    def point(self, copy_landed: bool) -> bool:
        """The early poll of a step: True when this step's poll is skipped."""
        if copy_landed and self.run < DEFER_MAX:
            self.run += 1
            self.skip = True
            self.c["deferred"] += 1
        else:
            if copy_landed:
                self.c["cap_hits"] += 1
            self.run = 0
            self.skip = False
        return self.skip

    def consume(self) -> bool:
        """``_poll_finished``: whether to skip it (one poll per point)."""
        skip, self.skip = self.skip, False
        return skip
