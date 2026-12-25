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
"""Prefill-only MTP drafter support under PP last-stage async output.

Gated by ``VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER`` (default off).

``pp_last_async_output.decide`` turns the last stage's unwaited return off
whenever a speculative config is set ("speculative decoding"), because a
verifying drafter takes its drafts from host tokens after the wait. A
pipeline producer's prefill-only MTP drafter never verifies: it seeds on the
just-sampled device tokens (``handoff_seed_tokens``), and the pipeline
executor never takes its drafts. Yet with the flag off every such prefill
runs without PP last async output, and its drafts come back through a
blocking host copy.

With the flag on, three things change:

1. ``pp_last_async_output.decide`` admits a runner whose drafter is a
   prefill-only MTP producer (the runner's ``_mtp_prefill_only``). A verifying
   drafter is still refused.
2. Under PP last async output, ``sample_tokens`` asks the drafter for its
   device drafts (``return_device=True``), so the drafter's graph is not
   forced through a blocking host copy. The drafter's graph is unchanged;
   only the moment it is enqueued moves.
3. Copy-gate fencing: the sampled-token copy's ready event
   (``AsyncTPUCopyState.copy_ready_event``) is the copy gate. The worker's
   output thread replies with a step's tokens only after it, and a
   register-ahead consumer may pull the step's pages as soon as the first
   token is out. ``fence_pending_device_work`` re-records the event, which
   covers only work enqueued before it (a deferred PyTorch TPU eager graph is
   not). So the runner (a) fences whenever the producer registers ahead (every
   pipeline producer, otherwise by ``TPU_RAIDEN_STAGE3_REGISTER_AHEAD``: a
   superset of the connector's rule, so it can over-fence by one event record
   but never under-fence), with or without a drafter; and (b) enqueues without
   waiting the drafter's graph and every root registered for the step
   (``register_root``; cleared at ``execute_model`` start), and only then
   re-records the gate before the unwaited return. Drafts come back as the
   drafter's bucketed per-chunk ``[p, K]`` tensors (no slice or cat to the
   real request count in ``Eagle3Proposer.propose``) and are enqueued one
   ``synchronize_tensors`` call per chunk in chunk order, matching the graphs
   the synchronous path's per-chunk ``.cpu()`` materializes; registered roots
   follow in one further call. So the flag adds no device program of a new
   shape.

Host-side only: no traced program reads the flag, so it is excluded from the
compile cache key (``tpu_compiler._TPU_COMPILE_ENV_IGNORED``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from vllm_torchtpu import envs
from vllm_torchtpu.logger import init_logger

logger = init_logger(__name__)

ENV = "VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER"

# Engagement markers: one line when the runner's decision is made, then one at
# the first gate re-arm of the process and every REPORT_EVERY re-arms after it.
REPORT_EVERY = 4096
_COUNT = {"fences": 0, "roots": 0}
_DECISION = {"logged": False}


def enabled() -> bool:
    return bool(envs.VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER)


def registers_ahead(
    *,
    is_kv_producer: bool,
    pipeline_parallel_size: int,
    register_ahead_flag: bool,
) -> bool:
    """Whether this producer's Stage-3 send can be pulled before its finish.

    Every pipeline producer registers ahead; non-pipeline producers follow
    ``TPU_RAIDEN_STAGE3_REGISTER_AHEAD``.
    """
    return bool(is_kv_producer) and (
        int(pipeline_parallel_size) > 1 or bool(register_ahead_flag)
    )


def register_root(runner: Any, tensor: Any) -> None:
    """Record a device tensor whose pending graph writes KV pages of the
    current step, so the copy-gate fence enqueues it."""
    if tensor is None:
        return
    runner.__dict__.setdefault("_copygate_roots", []).append(tensor)


def take_roots(runner: Any) -> list[Any]:
    roots = runner.__dict__.get("_copygate_roots") or []
    runner.__dict__["_copygate_roots"] = []
    return list(roots)


def fence(
    copy_state: Any,
    drafts: Sequence[Any],
    roots: Sequence[Any],
    *,
    synchronize: Callable[[list[Any]], None],
    skip_dispatch: bool = False,
    skip_fence: bool = False,
) -> None:
    """Enqueue the drafter's graph one bucketed draft chunk per call (in chunk
    order), then every registered root in one call, then re-arm the copy gate
    behind them."""
    draft_list = [d for d in drafts if d is not None]
    root_list = [r for r in roots if r is not None]
    if not skip_dispatch:
        for chunk in draft_list:
            synchronize([chunk])
        if root_list:
            synchronize(root_list)
    if not skip_fence:
        copy_state.fence_pending_device_work()
    _note(0 if skip_dispatch else len(draft_list) + len(root_list), not skip_fence)


def _note(nroots: int, fenced: bool) -> None:
    _COUNT["roots"] += nroots
    if not fenced:
        return
    _COUNT["fences"] += 1
    n = _COUNT["fences"]
    if n == 1 or n % REPORT_EVERY == 0:
        logger.info(
            "PP last async prefill drafter copy-gate fence (%s=%s): "
            "%d gate re-arm(s), %d root(s) enqueued in this process so far",
            ENV,
            envs.VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER,
            n,
            _COUNT["roots"],
        )


def note_decision(
    on: bool,
    reason: str,
    *,
    is_last_stage: bool,
    prefill_only_drafter: bool,
) -> None:
    """Log the one-time engagement decision on the ranks that sample and draft
    (the last stage of a prefill-only MTP producer)."""
    if _DECISION["logged"] or not (is_last_stage and prefill_only_drafter):
        return
    _DECISION["logged"] = True
    if on:
        logger.info(
            "PP last async prefill drafter on: prefill-only drafter admitted "
            "under PP last async output (%s=%s)",
            ENV,
            envs.VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER,
        )
    else:
        logger.info(
            "PP last async prefill drafter NOT engaged: PP last async output "
            "is off (%s) (%s=%s)",
            reason,
            ENV,
            envs.VLLM_TPU_PP_LAST_ASYNC_PREFILL_DRAFTER,
        )
