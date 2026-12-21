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
"""Finished requests deallocated after the next step is sent.

When a request finishes, vLLM's scheduler removes it in `update_from_output`
and drops its last reference there, so CPython deallocates it on the spot. Its
prompt and token lists hold one int object per token: freeing a 131k-token
request takes ~2 ms of the engine loop between taking a step's output and
sending the next step, which every data-parallel rank's workers wait for.

`install` wraps the scheduler's `_free_blocks`; it is inert until an executor
that releases calls `enable`. From then on each request the scheduler removes
is kept until the executor calls `release`, right after it sends a step, so
the deallocation runs while the engine core waits for the workers' output.
Nothing about a request's state, outputs or KV blocks changes, only when its
memory is returned.
"""

from typing import Any

from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_enabled = False
_held: list[Any] = []


def install() -> None:
    """Wrap `Scheduler._free_blocks` to keep freed requests once enabled."""
    from vllm.v1.core.sched.scheduler import Scheduler

    original = Scheduler._free_blocks
    if getattr(original, "_tpu_finished_release", False):
        return

    def _free_blocks(self, request) -> None:
        if _enabled:
            _held.append(request)
        original(self, request)

    _free_blocks._tpu_finished_release = True  # type: ignore[attr-defined]
    Scheduler._free_blocks = _free_blocks  # type: ignore[method-assign]


def enable() -> None:
    """Start keeping freed requests; the caller must `release` them."""
    global _enabled
    _enabled = True
    logger.info("Finished requests are deallocated after the next step is sent.")


def release() -> None:
    """Drop the kept requests; call once a step has been sent."""
    _held.clear()
