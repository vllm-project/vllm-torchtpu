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
"""Complete finished async KV loads on the scheduler at the start of a step.

A Raiden offload load is reported finished by the store to the scheduler,
which today ships it to the workers in the next step's connector metadata;
every worker echoes it in that step's result, and only then is the request
released from ``WAITING_FOR_REMOTE_KVS``. Under a pipeline that echo rides a
step through every stage and behind every step in flight. The echo copies
the scheduler's job ids and checks nothing on the workers, so the store's
report is the only evidence that every worker's copy landed, with or
without it.

With ``TPU_RAIDEN_SCHEDULER_COMPLETION`` the engine core calls its KV
connector's ``poll_and_complete_transfers`` at the start of every
``schedule()``. The Raiden offload connector, alone or as a
TPUMultiConnector child, then completes finished jobs on the scheduler, and
a request whose load landed is scheduled in that same step. Failed loads
still go through the worker echo, and transfers between engines keep their
per-rank worker reports.
"""

from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)


def complete_loads_at_schedule_start(scheduler: Any) -> bool:
    """Have ``scheduler`` call its connector's
    ``poll_and_complete_transfers`` before each ``schedule()``. False, and
    the scheduler unchanged, when the connector has no such method or, for a
    multi-connector, no child that completes loads on the scheduler."""
    connector = getattr(scheduler, "connector", None)
    poll = getattr(connector, "poll_and_complete_transfers", None)
    if poll is None or not getattr(connector, "completes_loads_on_scheduler", True):
        return False
    schedule = scheduler.schedule

    def schedule_after_poll(*args: Any, **kwargs: Any) -> Any:
        poll(scheduler)
        return schedule(*args, **kwargs)

    scheduler.schedule = schedule_after_poll
    return True


def patch_engine_core_for_scheduler_completion(vllm_config: Any) -> None:
    """Have every engine core complete finished KV loads at the start of each
    step when ``TPU_RAIDEN_SCHEDULER_COMPLETION`` is set. Installed from the
    platform's config check (in-process engines) and from the engine-core
    process entry point; idempotent."""
    if vllm_config is None or not envs.TPU_RAIDEN_SCHEDULER_COMPLETION:
        return
    from vllm.v1.engine.core import EngineCore

    if getattr(EngineCore, "_tpu_raiden_completion_patch", False):
        return
    orig_init = EngineCore.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        if complete_loads_at_schedule_start(self.scheduler):
            logger.info(
                "TPU_RAIDEN_SCHEDULER_COMPLETION: finished KV loads complete on "
                "the scheduler at the start of each step."
            )
        else:
            logger.warning(
                "TPU_RAIDEN_SCHEDULER_COMPLETION is off: the KV connector %s "
                "cannot complete loads on the scheduler.",
                type(getattr(self.scheduler, "connector", None)).__name__,
            )

    EngineCore.__init__ = __init__
    EngineCore._tpu_raiden_completion_patch = True
