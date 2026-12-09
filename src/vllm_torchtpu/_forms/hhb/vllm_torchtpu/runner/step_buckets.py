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
"""Per-rank counts of model steps by padded token bucket.

``VLLM_TPU_LOG_STEP_BUCKETS=N`` (0, the default, is off): ``count`` adds one
step to its padded token bucket and every N steps the rank logs the cumulative
counts, so a log shows which compiled token buckets a run exercised. Host-side
only; the key is read once per process, and with N=0 every call returns at once.
"""

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


class _State:
    every: int | None = None
    steps = 0
    counts: dict[int, int] = {}


def count(num_tokens_padded: int) -> None:
    every = _State.every
    if every is None:
        every = _State.every = envs.VLLM_TPU_LOG_STEP_BUCKETS
    if not every:
        return
    n = int(num_tokens_padded)
    _State.counts[n] = _State.counts.get(n, 0) + 1
    _State.steps += 1
    if _State.steps % every == 0:
        logger.info(
            "STEPBUCKETS steps=%d %s",
            _State.steps,
            " ".join(f"{k}:{v}" for k, v in sorted(_State.counts.items())),
        )


def _reset_for_tests() -> None:
    _State.every = None
    _State.steps = 0
    _State.counts = {}
