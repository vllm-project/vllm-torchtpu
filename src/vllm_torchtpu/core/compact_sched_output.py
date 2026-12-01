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
"""TPU_COMPACT_SCHED_OUTPUT: send only the output-token tail of a request
that was not scheduled in the previous step.

For every scheduled request that the previous step did not schedule,
`Scheduler._make_cached_request_data` (model runner v1) puts
`req.all_token_ids.copy()` into `CachedRequestData.all_token_ids`: the whole
prompt plus outputs as a Python list. With a prefill-spacing scheduler a
long prompt's chunks are never scheduled back to back (decode steps run in
between), so each chunk after the first ships the full context, e.g. ~184K
ints (~0.8 MB pickled). The engine core copies and pickles it (~5 ms) and
every worker unpickles it on its main thread (~10 ms, 17-21 ms traced),
right before the chunk, with the device idle.

The only reader is the worker's `GPUModelRunner._update_states`, and only
under async scheduling for a request with outputs:
`all_token_ids[req_id][-num_output_tokens:]`. With the flag on the scheduler
sends exactly that slice (`[]` when the request has no outputs yet), and
skips the full copy. The worker's state is bit-identical. The scheduler's
own `Request` is untouched; no KV connector reads this field.
Off: nothing is patched.
"""

from __future__ import annotations

import itertools

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

_logged = False


def output_tail(token_ids, num_output_tokens: int) -> list[int]:
    """The part of `token_ids` the worker reads: the last `num_output_tokens`."""
    if num_output_tokens <= 0:
        return []
    return list(token_ids[-num_output_tokens:])


def _log_first(num_reqs: int, full: int, sent: int) -> None:
    global _logged
    if _logged:
        return
    _logged = True
    logger.info(
        "TPU_COMPACT_SCHED_OUTPUT: first trim, %d request(s) not scheduled in "
        "the previous step send %d output-tail tokens instead of %d "
        "all_token_ids.",
        num_reqs,
        sent,
        full,
    )


def install_compact_sched_output() -> None:
    if not envs.TPU_COMPACT_SCHED_OUTPUT:
        return

    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler, "_tpu_compact_sched_output", False):
        return
    orig = Scheduler._make_cached_request_data

    def _make_cached_request_data(
        self,
        running_reqs,
        resumed_reqs,
        num_scheduled_tokens,
        spec_decode_tokens,
        req_to_new_blocks,
    ):
        if self.use_v2_model_runner:
            return orig(
                self,
                running_reqs,
                resumed_reqs,
                num_scheduled_tokens,
                spec_decode_tokens,
                req_to_new_blocks,
            )
        prev = self.prev_step_scheduled_req_ids
        missing = {
            req.request_id: req
            for req in itertools.chain(running_reqs, resumed_reqs)
            if req.request_id not in prev
        }
        if not missing:
            return orig(
                self,
                running_reqs,
                resumed_reqs,
                num_scheduled_tokens,
                spec_decode_tokens,
                req_to_new_blocks,
            )
        # Mark them scheduled so the original skips the full-list copy, then
        # fill in the tail it would have been sliced to.
        prev.update(missing)
        try:
            data = orig(
                self,
                running_reqs,
                resumed_reqs,
                num_scheduled_tokens,
                spec_decode_tokens,
                req_to_new_blocks,
            )
        finally:
            prev.difference_update(missing)
        full = sent = 0
        for idx, req_id in enumerate(data.req_ids):
            req = missing.get(req_id)
            if req is None:
                continue
            tail = output_tail(req.all_token_ids, data.num_output_tokens[idx])
            data.all_token_ids[req_id] = tail
            full += len(req.all_token_ids)
            sent += len(tail)
        if not _logged:
            _log_first(len(missing), full, sent)
        return data

    Scheduler._make_cached_request_data = _make_cached_request_data
    Scheduler._tpu_compact_sched_output = True
    logger.info(
        "TPU_COMPACT_SCHED_OUTPUT: requests not scheduled in the previous step "
        "send only their output-token tail to the workers."
    )
