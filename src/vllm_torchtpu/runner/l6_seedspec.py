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
"""Speculative block-edge GDN/Mamba seed copies without blocking copy waits.

Controlled by ``VLLM_TPU_L6_SEED_SPEC=1`` (default off, host-only, excluded
from the compile cache key).

``TPUModelRunner._collect_mamba_state_seed_copies`` positions every request
optimistically assuming all drafts from the previous step were accepted. When
a request's ``end_position`` lies within ``drafts`` tokens past a state-column
edge, the true state column depends on the rejected count, so the stock path
blocks on ``previous.wait_for_copy()`` before staging seed copies.

In the canonical decode case (recorded column ``prev == low = (end - drafts) //
col_stride``, all-accepted column ``high == low + 1``, read offsets enabled,
and checkpoint window > 1), every TP rank makes the same decision using shared
host metadata alone:

* Keep the all-accepted position so the collector stages the same seed copy
  ``(low, low + 1)`` and read-offset reset that the stock path stages when the
  request crosses.
* Record the request as pending and resolve its true column at the top of the
  next collector call (when ``previous`` is a newer results object and the
  earlier D2H copy has already landed).

If the request crossed, the device effects match stock identically. If it
stayed in ``low``, the only extra device effects land on ``block(low + 1)``,
which is checkpoint slot 1 of the live group and is overwritten by either a
subsequent forward write (before any read offset can point to it) or the real
future crossing seed copy before being read.
"""

from __future__ import annotations

import time
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_INVALID = -1  # tpu_runner_async_output.INVALID_TOKEN_ID
_LOGGED = [False]

STATS: dict[str, int] = {
    "spec": 0,
    "cross": 0,
    "stay": 0,
    "rwait": 0,
    "rwait_us": 0,
    "rsync": 0,
    "drop": 0,
    "late": 0,
}


class _Pending:
    __slots__ = ("results", "row", "drafts", "end", "low", "high", "stride")

    def __init__(
        self,
        results: Any,
        row: int,
        drafts: int,
        end: int,
        low: int,
        high: int,
        stride: int,
    ) -> None:
        self.results = results
        self.row = row
        self.drafts = drafts
        self.end = end
        self.low = low
        self.high = high
        self.stride = stride


def _pending(runner: Any) -> dict[str, _Pending]:
    p = runner.__dict__.get("_seedspec_pending")
    if p is None:
        p = runner._seedspec_pending = {}
    return p


def on() -> bool:
    return bool(envs.VLLM_TPU_L6_SEED_SPEC)


def edge(
    runner: Any,
    req_id: str,
    previous: Any,
    previous_row: int | None,
    drafts: int,
    end_position: int,
    col_stride: int,
) -> bool:
    """Return True to stage a canonical block-edge seed speculatively without
    waiting on ``previous.wait_for_copy()``, or False for the stock wait."""
    if not on():
        return False
    if getattr(previous, "copy_state", None) is None:
        return False
    if previous_row is None or drafts <= 0:
        return False
    if getattr(previous, "num_chunks", 1) != 1:
        return False
    if runner.mamba_slot_read_offsets is None or runner._mamba_ckpt_window <= 1:
        return False
    high = end_position // col_stride
    low = (end_position - drafts) // col_stride
    if high != low + 1 or low < 0:
        return False
    if runner._mamba_state_pos.get(req_id) != low:
        return False
    pend = _pending(runner)
    if req_id in pend:
        return False
    pend[req_id] = _Pending(
        previous,
        int(previous_row),
        int(drafts),
        int(end_position),
        low,
        high,
        int(col_stride),
    )
    STATS["spec"] += 1
    if not _LOGGED[0]:
        _LOGGED[0] = True
        logger.info(
            "L6 SEEDSPEC (VLLM_TPU_L6_SEED_SPEC): block-edge GDN seed staged "
            "without copy wait, crossing resolved on next step "
            "(first: column %d -> %d, stride %d)",
            low,
            high,
            col_stride,
        )
    return True


def _resolve_one(runner: Any, req_id: str, p: _Pending) -> None:
    copy_state = getattr(p.results, "copy_state", None)
    waited = copy_state is not None and not getattr(copy_state, "completed", False)
    t0 = time.perf_counter_ns() if waited else 0
    sampled = p.results.wait_for_copy()
    if waited:
        STATS["rwait"] += 1
        STATS["rwait_us"] += (time.perf_counter_ns() - t0) // 1000
    accepted = int((sampled[p.row] != _INVALID).sum().item())
    rejected = max(0, p.drafts + 1 - accepted)
    col = (p.end - rejected) // p.stride
    runner._mamba_state_pos[req_id] = col
    STATS["cross" if col == p.high else "stay"] += 1


def resolve(runner: Any, previous: Any) -> None:
    """Resolve pending requests whose results belong to an earlier step."""
    pend = runner.__dict__.get("_seedspec_pending")
    if not pend:
        return
    live = runner.requests
    for req_id in list(pend):
        p = pend[req_id]
        if p.results is previous:
            continue
        del pend[req_id]
        if req_id not in live or runner._mamba_state_pos.get(req_id) != p.high:
            STATS["drop"] += 1
            continue
        _resolve_one(runner, req_id, p)


def settle(runner: Any, req_id: str, previous: Any) -> None:
    """Settle a pending entry left in place for ``req_id`` by waiting on its copy."""
    pend = runner.__dict__.get("_seedspec_pending")
    if not pend or req_id not in pend:
        return
    p = pend.pop(req_id)
    STATS["rsync" if p.results is previous else "late"] += 1
    if req_id in runner.requests and runner._mamba_state_pos.get(req_id) == p.high:
        _resolve_one(runner, req_id, p)


def _reset_for_tests() -> None:
    _LOGGED[0] = False
    for k in STATS:
        STATS[k] = 0
