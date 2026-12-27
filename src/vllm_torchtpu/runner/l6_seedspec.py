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
"""Speculative block-edge GDN seed staging for async spec decode.

Enabled once at runner init via ``additional_config["tpu_l6_seed_spec"] = True``.
When a request crosses ``low -> low + 1`` within a single block edge, ``edge()``
stages the seed copy without waiting on the previous step's D2H copy and
records a pending entry that ``resolve()`` or ``settle()`` reconciles once the
copy lands. Host-only; excluded from the compile cache key.
"""

from __future__ import annotations

import time
from typing import Any

from vllm_torchtpu.logger import init_logger
from vllm_torchtpu.runner.tpu_runner_async_output import INVALID_TOKEN_ID

logger = init_logger(__name__)

STATS_EVERY = 2000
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


def rejected_drafts(sampled: Any, row: int, drafts: int) -> int:
    """Count rejected drafts from a host sampling row padded with INVALID_TOKEN_ID."""
    accepted = int((sampled[row] != INVALID_TOKEN_ID).sum().item())
    return max(0, drafts + 1 - accepted)


def log_stats() -> str:
    """Log current speculative seed-copy counters and return the summary line."""
    line = (
        f"L6 SEEDSPEC stats: spec={STATS['spec']} cross={STATS['cross']} "
        f"stay={STATS['stay']} rwait={STATS['rwait']} "
        f"rwait_us={STATS['rwait_us']} rsync={STATS['rsync']} "
        f"drop={STATS['drop']} late={STATS['late']}"
    )
    logger.info("%s", line)
    return line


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
    if not runner._l6_seed_spec:
        return False
    if previous is None or previous.copy_state is None:
        return False
    if previous_row is None or drafts <= 0:
        return False
    if len(previous.copy_state.chunks_cpu) != 1:
        return False
    if runner.mamba_slot_read_offsets is None or runner._mamba_ckpt_window <= 1:
        return False
    high = end_position // col_stride
    low = (end_position - drafts) // col_stride
    if high != low + 1 or low < 0:
        return False
    if runner._mamba_state_pos.get(req_id) != low:
        return False
    pend = runner._seedspec_pending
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
            "L6 SEEDSPEC (tpu_l6_seed_spec): block-edge GDN seed staged "
            "without copy wait, crossing resolved on next step "
            "(first: column %d -> %d, stride %d)",
            low,
            high,
            col_stride,
        )
    elif STATS["spec"] % STATS_EVERY == 0:
        log_stats()
    return True


def _resolve_one(runner: Any, req_id: str, p: _Pending) -> None:
    copy_state = p.results.copy_state
    waited = copy_state is not None and not copy_state.completed
    t0 = time.perf_counter_ns() if waited else 0
    sampled = p.results.wait_for_copy()
    if waited:
        STATS["rwait"] += 1
        STATS["rwait_us"] += (time.perf_counter_ns() - t0) // 1000
    rejected = rejected_drafts(sampled, p.row, p.drafts)
    col = (p.end - rejected) // p.stride
    runner._mamba_state_pos[req_id] = col
    STATS["cross" if col == p.high else "stay"] += 1


def resolve(runner: Any, previous: Any) -> None:
    """Resolve pending requests whose results belong to an earlier step."""
    pend = runner._seedspec_pending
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
    pend = runner._seedspec_pending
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
