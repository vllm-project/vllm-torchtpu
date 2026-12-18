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
"""VLLM_TPU_ENGINE_GC_FREEZE: collect and freeze the engine core's heap once
per step, while the next step runs on the device.

A request in the engine core keeps its tokens in Python lists of ints
(``prompt_token_ids``, ``_all_token_ids``), and the cyclic GC visits every item
of a list each time it collects the list's generation. With prompts of 100K
tokens, a pass that meets a few hundred young requests, or a full pass over the
live ones, holds the engine thread for 100-170 ms: longer than a prefill step,
so the device runs dry behind it.

With the flag on, under async scheduling, each ``update_from_output()``
first collects the young generations, which then hold only what was allocated
since the previous step, and freezes the survivors (``gc.freeze``). Later
passes never traverse a long-lived request again. The step being reported has
just finished and, while requests keep the batch queue full, the next one is
already queued, so this usually runs while the device is busy. Frozen objects
are still freed by reference counting, but an object that outlives a step and
later becomes part of a garbage cycle is never collected: the flag can leak
memory, and ``frozen_objects`` in the periodic log line shows it as growth.
Only PrefixAwareScheduler and PrefillSpacingScheduler apply it.
"""

from __future__ import annotations

import gc

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_LOG_EVERY = 10000


class StepGcFreeze:
    def __init__(self, async_scheduling: bool) -> None:
        self.enabled = envs.VLLM_TPU_ENGINE_GC_FREEZE and async_scheduling
        self._steps = 0
        if self.enabled:
            logger.info("VLLM_TPU_ENGINE_GC_FREEZE: on (collect + freeze per step)")
        elif envs.VLLM_TPU_ENGINE_GC_FREEZE:
            logger.warning(
                "VLLM_TPU_ENGINE_GC_FREEZE needs async scheduling (a sync step "
                "has no device work to hide the collection behind); it is off."
            )

    def step(self) -> None:
        if not self.enabled:
            return
        gc.collect(1)
        gc.freeze()
        self._steps += 1
        if self._steps % _LOG_EVERY == 0:
            logger.info(
                "VLLM_TPU_ENGINE_GC_FREEZE: steps=%d frozen_objects=%d",
                self._steps,
                gc.get_freeze_count(),
            )
