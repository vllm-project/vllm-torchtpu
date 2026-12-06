# SPDX-License-Identifier: Apache-2.0
"""Per-step records of rank 0's model steps (VLLM_TPU_STEP_RECORD=N).

One record an execute_model call: its start on the host clock, the requests
and tokens it scheduled, the padded token bucket of its first forward, what
the decode megakernel adapter did with it (``mk``, a decline reason, or
``-`` without the adapter), and the tokens the step emitted, known once its
sampled tokens land (-1 when nothing reported them). Rank 0 logs N records
at a time as one STEPREC line:

    STEPREC first=<index> t0_ns=<wall clock of the first start> <rec> ...

each <rec> ``dt_us,reqs,tokens,bucket,code,emitted``, with dt_us the start
since the previous record's (0 for a line's first). N records are logged once
each has its emitted count or ran no forward, or at the latest when N more
have started. Host-side only; with N=0 (the default) every call returns at
once.
"""

import collections
import time
from typing import Any

from vllm_torchtpu import mk_envs as envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_EVERY = envs.VLLM_TPU_STEP_RECORD
_on = False
# Records not logged yet, oldest first: [start_ns, reqs, tokens, bucket,
# code, emitted]; _index is the first one's step index.
_recs: collections.deque = collections.deque()
_index = 0
_cur: list[Any] | None = None
# The record each in-flight sampled-token copy belongs to, by the id of the
# runner's object holding the copy.
_pending: dict[int, list[Any]] = {}
# perf_counter_ns to wall-clock ns, taken once.
_wall_offset = time.time_ns() - time.perf_counter_ns()


def set_rank(rank: int) -> None:
    """Records on rank 0 only: every rank runs the same steps."""
    global _on
    _on = bool(_EVERY) and rank == 0


def enabled() -> bool:
    return _on


def begin() -> None:
    global _cur
    if not _on:
        return
    _cur = [time.perf_counter_ns(), 0, 0, 0, "-", -1]
    _recs.append(_cur)
    if len(_recs) >= 2 * _EVERY:
        _report()


def note(reqs: int, tokens: int, bucket: int) -> None:
    """The step's first forward: scheduled requests and tokens, its bucket."""
    if _cur is None or _cur[3]:
        return
    _cur[1], _cur[2], _cur[3] = int(reqs), int(tokens), int(bucket)


def code(c: str) -> None:
    """What the megakernel adapter did with the current step."""
    if _cur is not None:
        _cur[4] = c


def pending(key: Any) -> None:
    """The current step's sampled tokens are in flight in `key`."""
    if _cur is not None:
        _pending[id(key)] = _cur


def emitted(key: Any, n: int) -> None:
    """The step whose copy `key` held emitted `n` tokens."""
    if not _on:
        return
    rec = _pending.pop(id(key), None)
    if rec is not None:
        rec[5] = int(n)
    # (steps emit in order, so the batch's last record is the last to land)
    if len(_recs) > _EVERY:
        last = _recs[_EVERY - 1]
        if last[5] >= 0 or not last[3]:
            _report()


def _report() -> None:
    global _index
    parts = []
    t0 = prev = _recs[0][0]
    n = min(_EVERY, len(_recs))
    for _ in range(n):
        r = _recs.popleft()
        parts.append(f"{(r[0] - prev) // 1000},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]}")
        prev = r[0]
    logger.info(
        "STEPREC first=%d t0_ns=%d %s", _index, t0 + _wall_offset, " ".join(parts)
    )
    _index += n
