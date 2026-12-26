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
"""High-concurrency decode host-cycle optimizations (VLLM_TPU_HD_*).

Every key is default-OFF, host-only, and excluded from the compile cache key;
no device program, collective, or scheduler decision changes.

* ``VLLM_TPU_HD_STAGE_CPU=1``: keeps CPU samples only in
  ``RunnerStageTiming.stage``, avoiding per-stage ``TpuEvent`` creation,
  recording, and polling overhead on the serving thread.
* ``VLLM_TPU_HD_REQVEC=1``: replaces per-request Python loops in input
  preparation, async token substitution index building, rejected-count index
  building, and previous-results commit with bitwise-identical numpy operations
  when the step schedules at least ``REQVEC_MIN_REQS`` requests (below that
  threshold the Python loop is faster than numpy dispatch overhead).
"""

from __future__ import annotations

import os

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

STATS_EVERY = 2000
# Below this request count, numpy dispatch overhead exceeds the Python loop.
REQVEC_MIN_REQS = 48


def stage_cpu_enabled() -> bool:
    return bool(envs.VLLM_TPU_HD_STAGE_CPU)


def reqvec_enabled() -> bool:
    return bool(envs.VLLM_TPU_HD_REQVEC)


def any_enabled() -> bool:
    return stage_cpu_enabled() or reqvec_enabled()


class _State:
    def __init__(self) -> None:
        self.steps = 0
        self.engaged = False
        self.rank = -1
        self.tp_rank = -1
        self.counts: dict[str, int] = {}


_S = _State()


def _tp_rank() -> int:
    from vllm.distributed import parallel_state

    if not parallel_state.model_parallel_is_initialized():
        return -1
    return int(parallel_state.get_tensor_model_parallel_rank())


def set_rank(rank: int) -> None:
    _S.rank = int(rank)


def step() -> None:
    """Advance the worker step counter at ``execute_model`` entry; no-op if off."""
    if not any_enabled():
        return
    _S.steps += 1
    members = tuple(
        name
        for name, is_on in (
            ("stage_cpu", stage_cpu_enabled()),
            ("reqvec", reqvec_enabled()),
        )
        if is_on
    )
    if not _S.engaged:
        _S.engaged = True
        _S.tp_rank = _tp_rank()
        logger.info(
            "HOSTDIET engaged rank=%d tp_rank=%d pid=%d members=%s",
            _S.rank,
            _S.tp_rank,
            os.getpid(),
            ",".join(members) or "-",
        )
    if _S.steps % STATS_EVERY == 0:
        logger.info(
            "HOSTDIET rank=%d tp_rank=%d pid=%d steps=%d members=%s %s",
            _S.rank,
            _S.tp_rank,
            os.getpid(),
            _S.steps,
            ",".join(members) or "-",
            " ".join(f"{k}={v}" for k, v in sorted(_S.counts.items())) or "-",
        )


def count(name: str) -> None:
    _S.counts[name] = _S.counts.get(name, 0) + 1


def _reset_for_tests() -> None:
    global _S
    _S = _State()
