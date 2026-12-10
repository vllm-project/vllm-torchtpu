# SPDX-License-Identifier: Apache-2.0
"""q38 W0: a host record of the last served program steps, written out when
serving stalls (runner/w0_step.py, stall_watchdog.py).

On while the stall watchdog is on (``VLLM_TPU_STALL_WATCHDOG_S`` > 0). A
stalled step leaves the device unreadable, so each record holds what the host
had when the step was dispatched:

- the step: wall time, program (label, model tag, rows), the core's flag,
  the program's served count, the live count, request ids, the host contexts
  (``input_batch.num_computed_tokens_cpu``, which count the step before's
  drafts as accepted under async scheduling);
- every KV cache group's CPU block table rows of the live requests, each row
  cut to the longest row's block count (``input_batch.block_table``; the
  device fill lays the QSA owners' tables from their upload);
- the program's reset-flag buffers (``Program.reset_flags``, its scratch):
  each whole buffer copied to the host without blocking at the step's entry
  (before its dispatch, so the copy follows the previous call), kept as
  words 0 and 16 (``flags_entry``, the words the cores poll) and every other
  nonzero word up to ``ENTRY_NONZERO`` of them (``flags_entry_nonzero``,
  [word, value]); and the first ``FLAG_WORDS`` copied after its dispatch
  (``flags``). Each is read at the stall with a timeout. These copies are not
  ordered after the step on the device: they can land while a call runs.
- at the stall, the last record's flag buffers copied again (``flags_stall``,
  ``flags_stall_nonzero``, the same words as at entry): the protocol words
  of the stalled call as the device holds them then. The copy is issued and
  read in a thread joined with the timeout, so a copy that never lands does
  not hold the dump.

- after the step's MTP draft step 0 is dispatched (spec_decode/eagle3.py,
  steps the W0 dispatcher took), host copies of the selection rows it read
  from the target's sink (the draft's ``_selection_rows``, one row per
  request, VLLM_TPU_QSA_DRAFT_SHARED_SELECTION) and of the sink row index
  each request read (``last_token_indices``); at the stall each request's
  ``draft`` entry is [row, row // ``SINK_BLOCK_ROWS``, selected entries >= 0,
  their min, their max, a digest of the row]. These copies wait for draft
  step 0 on the device, and a host copy that has not landed holds whatever
  its buffer held: an event recorded after them (``TpuEvent``, all pending
  host copies) is queried at the stall, and a step whose copies are still
  pending reads ``draft`` "not landed". The post-dispatch flag copies carry
  the same check (``flags_landed``).

Raiden stage-3 landings are taken from the KV connector's log events
(``raiden_stage3_receiver_complete``, ``Raiden Stage 3 reshard``) with their
times, by a handler on the ``vllm`` logger.

At a stall the watchdog's hook writes the whole record as JSON to
``$CDK_OUTPUT_DIR`` (or /tmp) and logs the last ``LOG_STEPS`` steps and the
landings of the last ``LOG_LANDING_S`` seconds as ``q38 W0 RING`` lines, so
the record reaches the job's log even when the pod is killed after it.
"""

from __future__ import annotations

import collections
import json
import logging
import os
import threading
import time
from typing import Any

import numpy as np
import torch

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

RING_STEPS = 32
LANDING_EVENTS = 1024
LOG_STEPS = 4
LOG_LANDING_S = 120.0
FLAG_WORDS = 64
ENTRY_WORDS = (0, 16)
ENTRY_NONZERO = 64
READ_TIMEOUT_S = 2.0
SINK_BLOCK_ROWS = 16
LANDING_MARKS = ("raiden_stage3_receiver_complete", "Raiden Stage 3 reshard")
CONNECTOR_LOGGER = "kv_transfer.tpu_connector"

RING: StepRing | None = None


class _Landings(logging.Handler):
    """Keeps the KV connector's stage-3 landing events with their times."""

    def __init__(self, ring: StepRing) -> None:
        super().__init__(level=logging.INFO)
        self.ring = ring

    def emit(self, record: logging.LogRecord) -> None:
        if CONNECTOR_LOGGER not in record.name:
            return
        try:
            text = record.getMessage()
        except Exception:  # noqa: BLE001 - a log record, never the serving path
            return
        if any(m in text for m in LANDING_MARKS):
            self.ring.landings.append((record.created, text[:400]))


def block_tables(runner: Any, n: int) -> dict[int, np.ndarray]:
    """Every KV cache group's CPU block table rows of the first ``n``
    requests, cut to the longest of their rows."""
    out = {}
    for g, b in enumerate(runner.input_batch.block_table.block_tables):
        width = int(np.max(b.num_blocks_per_row[:n])) if n else 0
        out[g] = np.array(b.get_numpy_array()[:n, :width], copy=True)
    return out


def _first(a: np.ndarray) -> list:
    return a[:FLAG_WORDS].tolist()


def _entry_words(a: np.ndarray) -> list:
    return [int(a[i]) for i in ENTRY_WORDS if i < a.shape[0]]


def _nonzero(a: np.ndarray) -> list:
    at = [int(i) for i in np.flatnonzero(a) if int(i) not in ENTRY_WORDS]
    return [[i, int(a[i])] for i in at[:ENTRY_NONZERO]]


def _read_now(t: Any, view) -> Any:
    """``view`` of a host copy of device tensor ``t`` issued now, or why not,
    without waiting past ``READ_TIMEOUT_S``."""
    box: list = []

    def read():
        box.append(view(np.asarray(t.to("cpu", copy=True)).reshape(-1)))

    th = threading.Thread(target=read, daemon=True)
    th.start()
    th.join(READ_TIMEOUT_S)
    return box[0] if box else f"not read in {READ_TIMEOUT_S} s"


def _copy_event() -> Any:
    """An event over the host copies pending now, or None off TPU."""
    try:
        from torch_tpu._internal.stream.streams import TpuEvent

        return TpuEvent().record()
    except Exception:  # noqa: BLE001 - no TPU device (tests, CPU hosts)
        return None


def _landed(ev: Any) -> Any:
    """Whether the copies an event covers have landed; None without one."""
    if ev is None:
        return None
    try:
        return bool(ev.query())
    except Exception as e:  # noqa: BLE001 - a stall dump, never the serving path
        return f"query failed: {e}"


def _summary(x: Any) -> Any:
    return x.tolist() if isinstance(x, np.ndarray) and x.ndim == 1 else x


def _read(t: Any, view=_first) -> Any:
    """``view`` of ``t``'s words, or why not, without waiting past
    ``READ_TIMEOUT_S`` on a copy the device never finished; a tensor still on
    the device (no copy issued) is not read."""
    if getattr(t, "device", None) is not None and t.device.type != "cpu":
        return "not copied"
    box: list = []

    def read():
        box.append(view(np.asarray(t).reshape(-1)))

    th = threading.Thread(target=read, daemon=True)
    th.start()
    th.join(READ_TIMEOUT_S)
    return box[0] if box else f"not read in {READ_TIMEOUT_S} s"


def _draft_entries(rows: np.ndarray, sel: np.ndarray) -> list:
    """Each request's draft entry from the sink row indices and the rows."""
    import hashlib

    out = []
    for i in range(min(rows.shape[0], sel.shape[0])):
        r = int(rows[i])
        ok = sel[i][sel[i] >= 0]
        out.append(
            [
                r,
                r // SINK_BLOCK_ROWS,
                int(ok.shape[0]),
                int(ok.min()) if ok.shape[0] else None,
                int(ok.max()) if ok.shape[0] else None,
                hashlib.blake2b(sel[i].tobytes(), digest_size=8).hexdigest(),
            ]
        )
    return out


def _selection_carry(drafter: Any) -> Any:
    """The draft's carried selection rows (the first draft module holding
    ``_selection_rows``), found once; None without a shared selection."""
    got = drafter.__dict__.get("_w0_ring_carry", False)
    if got is False:
        got = next(
            (
                m._selection_rows
                for m in drafter.draft_model.modules()
                if isinstance(getattr(m, "_selection_rows", None), torch.Tensor)
            ),
            None,
        )
        drafter._w0_ring_carry = got
    return got


class StepRing:
    """The last ``RING_STEPS`` served program steps on this rank."""

    def __init__(self, rank: int, steps: int = RING_STEPS) -> None:
        self.rank = rank
        self.steps: collections.deque = collections.deque(maxlen=steps)
        self.landings: collections.deque = collections.deque(maxlen=LANDING_EVENTS)
        self.dumps = 0
        # The record whose draft step 0 has not been taken yet.
        self.open: dict | None = None

    def record(self, w0: Any, d: Any, declined: str | None = None) -> None:
        runner = w0._runner
        flags = {}
        for name, *_ in w0.program.reset_flags or ():
            t = w0.ops.scratch.get(name)
            if t is not None:
                flags[name] = t
        self.steps.append(
            {
                "t": time.time(),
                "program": w0.label or "one",
                "tag": w0.tag,
                "rows": w0._rows(runner),
                "flag": None if d.flag is None else list(d.flag),
                "served": int(w0.served),
                "live": int(d.num_reqs),
                "req_ids": list(d.req_ids),
                "ctx": [int(c) for c in d.ctx],
                "block_tables": block_tables(runner, int(d.num_reqs)),
                "flags_entry": {
                    n: t.to("cpu", non_blocking=True, copy=True)
                    for n, t in flags.items()
                },
                "flags": flags,
                "flags_dev": dict(flags),
                # The operand guard's reading of this step (w0_guard), and
                # why it left the step to stock; None where it did not run.
                "guard": None if w0.guard is None else w0.guard.last,
                "declined": declined,
            }
        )
        self.open = self.steps[-1]
        if w0.guard is not None:
            w0.guard.last = None

    def after_draft(self, drafter: Any, num_reqs: int, rows: torch.Tensor) -> None:
        """Issues the host copies of the selection rows draft step 0 read and
        of their sink row indices, onto the step's record."""
        rec, self.open = self.open, None
        carry = _selection_carry(drafter)
        if rec is None or carry is None:
            return
        n = int(num_reqs)
        rec["draft_n"] = n
        rec["draft_rows"] = rows[:n].to("cpu", non_blocking=True, copy=True)
        rec["draft_sel"] = carry[:n].to("cpu", non_blocking=True, copy=True)
        rec["draft_event"] = _copy_event()

    def after_dispatch(self) -> None:
        """Issues the host copies of the last record's flag words (after the
        step model call, so they follow the step on the device)."""
        if self.steps:
            rec = self.steps[-1]
            rec["flags"] = {
                n: t.to("cpu", non_blocking=True, copy=True)
                for n, t in rec["flags"].items()
            }
            rec["flags_event"] = _copy_event()

    def snapshot(self) -> dict:
        steps = []
        recs = list(self.steps)
        for k, rec in enumerate(recs):
            r = dict(rec)
            dev = r.pop("flags_dev", {})
            r["flags_landed"] = _landed(r.pop("flags_event", None))
            if k == len(recs) - 1:
                r["flags_stall"] = {
                    n: _read_now(t, _entry_words) for n, t in dev.items()
                }
                r["flags_stall_nonzero"] = {
                    n: _read_now(t, _nonzero) for n, t in dev.items()
                }
            r["block_tables"] = {
                str(g): a.tolist() for g, a in rec["block_tables"].items()
            }
            r["flags_entry"] = {
                n: _read(t, _entry_words) for n, t in rec["flags_entry"].items()
            }
            r["flags_entry_nonzero"] = {
                n: _read(t, _nonzero) for n, t in rec["flags_entry"].items()
            }
            r["flags"] = {n: _read(t) for n, t in rec["flags"].items()}
            landed = _landed(r.pop("draft_event", None))
            if "draft_rows" in rec and landed is False:
                for key in ("draft_rows", "draft_sel"):
                    r.pop(key)
                r["draft"] = "not landed"
            elif "draft_rows" in rec:
                rows = _read(rec["draft_rows"], lambda a: a)
                sel = _read(rec["draft_sel"], lambda a: a)
                for key in ("draft_rows", "draft_sel"):
                    r.pop(key)
                r["draft"] = (
                    _draft_entries(rows, sel.reshape(len(rows), -1))
                    if isinstance(rows, np.ndarray) and isinstance(sel, np.ndarray)
                    else {"rows": _summary(rows), "sel": _summary(sel)}
                )
            steps.append(r)
        return {
            "rank": self.rank,
            "steps": steps,
            "landings": [list(x) for x in list(self.landings)],
        }

    def dump(self, idle: float) -> str:
        """Writes the record and logs its tail; returns the file path."""
        self.dumps += 1
        snap = self.snapshot()
        snap["idle_s"] = idle
        snap["t_dump"] = time.time()
        root = os.environ.get("CDK_OUTPUT_DIR") or "/tmp"
        path = os.path.join(
            root, f"w0-ring-rank{self.rank}-{int(snap['t_dump'])}-{self.dumps}.json"
        )
        try:
            with open(path, "w") as fh:
                json.dump(snap, fh)
        except OSError as e:
            path = f"not written ({e})"
        cut = snap["t_dump"] - LOG_LANDING_S
        landings = [x for x in snap["landings"] if x[0] >= cut]
        logger.warning(
            "q38 W0 RING (rank %d): stall %.0f s; %d steps recorded, file %s; "
            "landings in the last %.0f s: %s",
            self.rank,
            idle,
            len(snap["steps"]),
            path,
            LOG_LANDING_S,
            json.dumps(landings),
        )
        for rec in snap["steps"][-LOG_STEPS:]:
            logger.warning("q38 W0 RING step (rank %d): %s", self.rank, json.dumps(rec))
        return path


def install(rank: int) -> StepRing | None:
    """The process's ring, made once while the stall watchdog is on, with its
    landing handler and the watchdog's stall hook; None otherwise."""
    global RING
    from vllm_torchtpu import stall_watchdog

    if RING is not None or stall_watchdog._seconds() <= 0:
        return RING
    RING = StepRing(rank)
    logging.getLogger("vllm").addHandler(_Landings(RING))
    stall_watchdog.on_stall(RING.dump)
    logger.info(
        "q38 W0 RING on (rank %d): the last %d served program steps and stage-3 "
        "landings, written out at a stall",
        rank,
        RING_STEPS,
    )
    return RING
